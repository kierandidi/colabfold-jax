"""RoseTTAFold3's formal charges at a declared bond: atomworks 3.0.4's link chemistry, on CCD graphs.

atomworks 3.0.4 is what `pip install rc-foundry` (1.0.0, `atomworks[ml]>=3.0.2,<3.1`) installs, so it is the stock
reference. Its io/utils/link_chemistry.py differs from 3.1.0's only in polymer-bond inference (3.1.0's
MULTIVALENT_VALENCES / _available_valence, an adjacency cache) and in _rebalance_terminal_heteroatoms' double-bond
pre-filter, which selects the same atoms; none of that changes a charge set here (all cases measured under both).

rf3 builds its input with atomworks (io/tools/inference.py components_to_atom_array): every component from its CCD
entry WITH hydrogens, the declared bonds added as single covalent bonds, then
infer_bonds_from_residue_names(sanitize=True) -> io/utils/link_chemistry.py resolve_link_chemistry, which turns the
two reactants into a linked product. Only the formal charges it leaves reach the model (ref_charge; the hydrogens are
removed afterwards and the leaving atoms are dropped by our own ccd_leaving_atoms), so that is what this returns.

The phases, in atomworks' order and with its rules (each function names its counterpart):
  1. each unit of link order removes one CCD leaving group of the linked atom (_remove_ccd_leaving_atoms);
  2. a leaving group that took a double bond with it gives the order back to a terminal O/S/N of the same residue,
     which loses a hydrogen or its -1 (_restore_leaving_bond_orders_or_raise; a bonded cacodylate's O2 reads 0);
  3. an over-valent atom is repaired: a terminal P/S=O becomes P/S-O(-), a linked terminal O/S/N passes its double
     bond to a sibling, a hydrogen is displaced, a C=O under attack becomes C-O(-) (_resolve_overvalent_atoms);
  4. a fixed table of charge transitions -- no `degree - valence` rule (apply_link_product_charges), so an
     N-glycosylated Asn ND2 that gave up a hydrogen stays 0, and a heavy-atom-only ligand carbon stays 0;
  5. a charged amide nitrogen is neutralised (_normalize_linked_amides);
  6. a product with no radical-free valence is REFUSED (_validate_link_valence), as atomworks refuses it.
A metal coordination bond (`metalc`) takes no part: link_chemistry._get_inter_residue_bonds drops
BondType.COORDINATION, so the caller passes covalent links only.
"""

from __future__ import annotations

import dataclasses

import numpy as np

# atomworks.constants
_DEFAULT_VALENCE = {'H': 1, 'C': 4, 'N': 3, 'O': 2, 'F': 1, 'Cl': 1, 'Br': 1, 'B': 3}
_HYDROGEN = ('H', 'H2', 'D', 'T')
# link_chemistry._LINK_PRODUCT_CHARGES
_LINK_PRODUCT_CHARGES = {
    ('B', 0, 4): -1, ('C', 1, 4): 0, ('N', 0, 4): 1, ('O', -1, 2): 0, ('O', 0, 1): -1,
    ('P', 0, 4): 1, ('S', 0, 3): 1, ('SE', 0, 1): -1, ('SE', 0, 3): 1,
}
_ORDER = {'SING': 1, 'DOUB': 2, 'TRIP': 3, 'QUAD': 4}
SINGLE, DOUBLE = 'single', 'double'      # biotite's SINGLE / DOUBLE: not aromatic


@dataclasses.dataclass
class Residue:
  """One residue's CCD graph, all atoms (hydrogens and leaving atoms included), in CCD order."""
  code: str
  names: list
  elements: list           # upper case, as biotite writes an element
  charges: list
  leaving: list
  bonds: list              # (i, j, order, aromatic), CCD order
  finite: bool             # atomworks' coordinates: a CCD ligand has its ideal ones, a sequence residue NaN
  polymer_atoms: tuple = ()   # the atoms a polymer link forms on (N of a non-first residue, C of a non-last)


def residue_from_ccd(code, entry, *, finite, polymer_atoms=()):
  names = list(entry['_chem_comp_atom.atom_id'])
  elements = [str(e).upper() for e in entry['_chem_comp_atom.type_symbol']]
  charges = []
  for c in entry.get('_chem_comp_atom.charge', ['0'] * len(names)):
    try:
      charges.append(int(float(c)))
    except ValueError:
      charges.append(0)               # parse_ccd_cif unknown_charge_policy="zero"
  leaving = [str(f).upper() == 'Y' for f in entry.get('_chem_comp_atom.pdbx_leaving_atom_flag', ['N'] * len(names))]
  index = {n: k for k, n in enumerate(names)}
  aromatic = entry.get('_chem_comp_bond.pdbx_aromatic_flag', ['N'] * len(entry.get('_chem_comp_bond.atom_id_1', ())))
  bonds = []
  for a, b, o, ar in zip(entry.get('_chem_comp_bond.atom_id_1', ()), entry.get('_chem_comp_bond.atom_id_2', ()),
                         entry.get('_chem_comp_bond.value_order', ()), aromatic):
    if a in index and b in index:
      bonds.append((index[a], index[b], _ORDER.get(str(o).upper(), 1), str(ar).upper() == 'Y'))
  return Residue(code, names, elements, charges, leaving, bonds, finite, tuple(polymer_atoms))


def _leaving_groups(res):
  """link_chemistry._leaving_groups_from_topology: atom name -> the groups that disconnect when that atom goes and
  whose heavy atoms are all leaving (an all-hydrogen group: all of it leaving), each sorted, ordered by min index."""
  nbrs = [[] for _ in res.names]
  for i, j, _, _ in res.bonds:
    nbrs[i].append(j)
    nbrs[j].append(i)
  out = {}
  for a in range(len(res.names)):
    unvisited = list(dict.fromkeys(nbrs[a]))
    comps = []
    while unvisited:
      start = unvisited.pop()
      seen = {a, start}
      queue, comp = [start], []
      while queue:
        n = queue.pop(0)
        comp.append(n)
        for m in nbrs[n]:
          if m not in seen:
            seen.add(m)
            queue.append(m)
      comps.append(comp)
      unvisited = [u for u in unvisited if u not in comp]
    groups = []
    for comp in comps:
      heavy = [x for x in comp if res.elements[x] != 'H']
      if all(res.leaving[x] for x in (heavy or comp)):
        groups.append(sorted(comp))
    if groups:
      out[a] = [tuple(g) for g in sorted(groups, key=min)]
  return out


def _valid_valence(element, charge, valence, cache):
  """link_chemistry._is_valid_rdkit_valence: RDKit takes [XHn+c] with no radical."""
  key = (element, charge, valence)
  if key not in cache:
    from rdkit import Chem, rdBase
    spec = ('%+d' % charge) if charge else ''
    with rdBase.BlockLogs():
      mol = Chem.MolFromSmiles('[%sH%d%s]' % (element.title(), valence, spec))
    cache[key] = mol is not None and mol.GetAtomWithIdx(0).GetNumRadicalElectrons() == 0
  return cache[key]


class _Graph:
  """The linked structure: every residue's atoms, one global index each; bonds keyed by atom pair."""

  def __init__(self, residues, links):
    self.res, self.name, self.element, self.charge, self.finite = [], [], [], [], []
    self.offset = []
    for r, res in enumerate(residues):
      self.offset.append(len(self.name))
      for k, n in enumerate(res.names):
        self.res.append(r)
        self.name.append(n)
        self.element.append(res.elements[k])
        self.charge.append(res.charges[k])
        self.finite.append(res.finite)
    self.residues = residues
    self.alive = [True] * len(self.name)
    self.bonds = {}          # (lo, hi) -> [order, type] ; type in SINGLE, DOUBLE, 'aromatic', or 'other'
    self.order = []          # insertion order of the bond keys (biotite's bond list order, for neighbour order)
    for r, res in enumerate(residues):
      o = self.offset[r]
      for i, j, order, arom in res.bonds:
        self._add(o + i, o + j, order, 'aromatic' if arom else _type(order))
    self.inter = []
    for (ra, a), (rb, b), order in links:
      ia, ib = self.offset[ra] + a, self.offset[rb] + b
      if (min(ia, ib), max(ia, ib)) in self.bonds:
        continue              # biotite's BondList keeps one bond per atom pair
      self._add(ia, ib, order, _type(order))
      self.inter.append((ia, ib, order))

  def _add(self, a, b, order, typ):
    key = (min(a, b), max(a, b))
    if key not in self.bonds:
      self.order.append(key)
    self.bonds[key] = [order, typ]

  def remove_bond(self, a, b):
    self.bonds.pop((min(a, b), max(a, b)), None)

  def set_bond(self, a, b, order):
    self.bonds[(min(a, b), max(a, b))] = [order, _type(order)]

  def neighbours(self, a):
    """(neighbour, order, type) in bond-list order, as biotite's get_bonds returns them."""
    out = []
    for key in self.order:
      if key in self.bonds and a in key and self.alive[key[0]] and self.alive[key[1]]:
        other = key[1] if key[0] == a else key[0]
        out.append((other, self.bonds[key][0], self.bonds[key][1]))
    return out

  def degree(self, a):
    return sum(o for _, o, _ in self.neighbours(a))

  def hydrogens(self, a):
    return [n for n, _, _ in self.neighbours(a) if self.element[n] in _HYDROGEN]

  def displace_hydrogens(self, a, count, removed):
    """link_chemistry._displace_hydrogens, explicit hydrogens (no nhyd): unresolved (NaN) ones first."""
    hs = self.hydrogens(a)
    hs = [h for h in hs if not self.finite[h]] + [h for h in hs if self.finite[h]]
    hs = hs[:max(count, 0)]
    for h in hs:
      self.remove_bond(a, h)
      removed.add(h)
    return len(hs)

  def overvalent(self, a, degree):
    expected = _DEFAULT_VALENCE.get(self.element[a])
    if expected is not None and self.element[a] != 'C':
      expected += self.charge[a]
    return expected is not None and degree[a] > expected

  def degrees(self):
    return [self.degree(a) if self.alive[a] else 0 for a in range(len(self.name))]


def _type(order):
  return {1: SINGLE, 2: DOUBLE}.get(order, 'other')


def _remove_leaving(g, groups_of):
  """link_chemistry._remove_ccd_leaving_atoms (no input coordinates: nothing is preserved)."""
  linked = sorted({x for a, b, _ in g.inter for x in (a, b)})
  displaceable = {}
  for a, b, o in g.inter:
    displaceable[a] = displaceable.get(a, 0) + o
    displaceable[b] = displaceable.get(b, 0) + o
  polymer_link = set()
  for a, b, _ in g.inter:
    pa = g.residues[g.res[a]].polymer_atoms
    pb = g.residues[g.res[b]].polymer_atoms
    if pa and pb and g.name[a] in pa and g.name[b] in pb:
      polymer_link.update((a, b))
  linked_names = {}
  for a in linked:
    linked_names.setdefault(g.res[a], set()).add(g.name[a])
  leaving = set()
  for a in linked:
    r = g.res[a]
    groups = groups_of[r].get(a - g.offset[r], ())
    if not groups:
      continue
    removable = [grp for grp in groups if linked_names[r].isdisjoint(g.residues[r].names[k] for k in grp)]
    budget = max(0, int(displaceable[a]))
    for grp in removable[:budget]:
      leaving.update(g.offset[r] + k for k in grp)
  for x in leaving:
    g.alive[x] = False


def _leaving_bond_order(g, groups_of, a):
  """link_chemistry.get_leaving_atom_bond_type -> its order: the first non-single CCD bond to a leaving atom."""
  r = g.res[a]
  local = a - g.offset[r]
  groups = groups_of[r].get(local)
  if not groups:
    return 0
  members = {k for grp in groups for k in grp}
  res = g.residues[r]
  for i, j, order, arom in res.bonds:
    if local in (i, j):
      other = j if i == local else i
      if other in members and (order != 1 or arom):
        return order
  return 0


def _restore_bond_orders(g, groups_of, cache):
  """link_chemistry._restore_leaving_bond_orders_or_raise."""
  gained = {}
  for a, b, o in g.inter:
    gained[a] = gained.get(a, 0) + o
    gained[b] = gained.get(b, 0) + o
  degree = g.degrees()
  removed = set()
  for a in sorted(gained):
    lost = _leaving_bond_order(g, groups_of, a)
    if lost <= gained[a]:
      continue
    r = g.res[a]
    res = g.residues[r]
    local = a - g.offset[r]
    expected = sum(o for i, j, o, _ in res.bonds if local in (i, j))
    for _ in range(min(lost - gained[a], expected - degree[a])):
      cands = []
      for n, _, typ in g.neighbours(a):
        if typ != SINGLE or g.res[n] != r or g.element[n] not in ('O', 'S', 'N'):
          continue
        heavy = [m for m, _, _ in g.neighbours(n) if g.element[m] not in _HYDROGEN]
        has_h = bool(g.hydrogens(n))
        charge = 0 if g.charge[n] == -1 else g.charge[n]
        valence = degree[n] + 1 - int(has_h)
        if heavy == [a] and (has_h or g.charge[n] == -1) and _valid_valence(g.element[n], charge, valence, cache):
          cands.append(((g.element[n], charge, valence), n, has_h, charge))
      where = '%s/%s' % (res.code, g.name[a])
      if not cands:
        raise ValueError('rosettafold3 (atomworks link chemistry): unsupported bond-order rearrangement at ' + where)
      if len({c[0] for c in cands}) != 1:
        raise ValueError('rosettafold3 (atomworks link chemistry): ambiguous bond-order rearrangement at ' + where)
      _, n, has_h, charge = min(cands, key=lambda c: c[2])
      if has_h:
        g.displace_hydrogens(n, 1, removed)
      g.set_bond(a, n, 2)
      g.charge[n] = charge
      degree[a] += 1
      degree[n] += 1 - int(has_h)
    if degree[a] < expected:
      raise ValueError('rosettafold3 (atomworks link chemistry): unsupported bond-order rearrangement at %s/%s: '
                       'the job must state the product bond orders' % (res.code, g.name[a]))
  for x in removed:
    g.alive[x] = False


def _lower_multiple_bond(g, a, degree, require_overvalent_partner, impacted):
  """link_chemistry._lower_multiple_bond. Its second product (a donor's hydrogen moving to the pi partner) needs
  atomworks' implicit-hydrogen counts (nhyd), which a CCD component with explicit hydrogens does not carry: as there,
  it never applies."""
  for n, order, _ in g.neighbours(a):
    over = g.overvalent(n, degree)
    if order <= 1 or g.element[n] not in ('C', 'N') or g.res[n] != g.res[a] or (require_overvalent_partner and not over):
      continue
    if not over:
      continue                 # (the donor-transfer product: nhyd only)
    g.set_bond(a, n, order - 1)
    degree[a] -= 1
    degree[n] -= 1
    impacted.update((a, n))
    return True
  return False


def _fix_overvalent_carbon(g, a, degree, removed, impacted):
  """link_chemistry._maybe_fix_overvalent_carbon."""
  nbrs = g.neighbours(a)
  if g.displace_hydrogens(a, 1, removed):
    degree[a] -= 1
    return []
  own = [g.res[n] == g.res[a] for n, _, _ in nbrs]
  has_carbonyl = any(o and g.element[n] == 'O' and t == DOUBLE for (n, _, t), o in zip(nbrs, own))
  if has_carbonyl and any(not o for o in own):
    for (n, _, t), o in zip(nbrs, own):
      if not (o and t == SINGLE):
        continue
      heavy = [m for m, _, _ in g.neighbours(n) if g.element[m] not in _HYDROGEN]
      if g.element[n] == 'N' and not g.finite[n] and len(heavy) == 1:
        return [n] + g.hydrogens(n)
  for n, _, t in nbrs:
    if g.element[n] == 'O' and t == DOUBLE:
      g.set_bond(a, n, 1)
      g.charge[n] = -1
      degree[a] -= 1
      degree[n] -= 1
      impacted.add(n)
      return []
  _lower_multiple_bond(g, a, degree, False, impacted)
  return []


def _valence_ok(g, a, cache):
  return _valid_valence(g.element[a], g.charge[a], g.degree(a), cache)


def _rebalance_terminal(g, impacted, degree, removed, cache):
  """link_chemistry._rebalance_terminal_heteroatoms (3.0.4: every impacted atom with a bad valence is looked at; 3.1.0
  only those that may carry a double bond, which reaches the same products)."""
  for a in sorted(impacted):
    el = g.element[a]
    if _valence_ok(g, a, cache) or el not in ('P', 'S', 'O', 'N'):
      continue
    nbrs = g.neighbours(a)
    if el in ('P', 'S'):
      cands = []
      for o, _, t in nbrs:
        if t != DOUBLE or g.element[o] != 'O':
          continue
        covalent = [m for m, _, _ in g.neighbours(o)]
        if g.res[o] == g.res[a] and covalent == [a] and _valid_valence(el, g.charge[a], degree[a] - 1, cache):
          cands.append((0, o))
      if cands:
        _, o = min(cands)
        g.set_bond(a, o, 1)
        g.charge[o] = -1
        degree[a] -= 1
        degree[o] -= 1
        impacted.add(o)
      continue
    cands = []
    for c, _, t in nbrs:
      if t != DOUBLE or g.res[c] != g.res[a]:
        continue
      for s, _, st in g.neighbours(c):
        if st != SINGLE or g.res[s] != g.res[a] or g.element[s] != el:
          continue
        heavy = [m for m, _, _ in g.neighbours(s) if g.element[m] not in _HYDROGEN]
        if heavy != [c]:
          continue
        n_h = len(g.hydrogens(s))
        has_h = bool(n_h)
        charge = 0 if g.charge[s] == -1 else g.charge[s]
        if _valid_valence(el, charge, degree[s] + 1 - int(has_h), cache):
          cands.append((0, (g.charge[s], 0, n_h), c, s, has_h, charge))
    if not cands or len({c[1] for c in cands}) != 1:
      continue
    _, _, c, s, has_h, charge = cands[0]
    if has_h:
      g.displace_hydrogens(s, 1, removed)
    g.set_bond(a, c, 1)
    g.set_bond(c, s, 2)
    g.charge[s] = charge
    degree[a] -= 1
    degree[s] += 1 - int(has_h)
    impacted.add(s)


def _resolve_overvalent(g, cache):
  """link_chemistry._resolve_overvalent_atoms; returns the impacted atoms."""
  inter_atoms = sorted({x for a, b, _ in g.inter for x in (a, b)})
  impacted = set(inter_atoms)
  carbons = [a for a in inter_atoms if g.element[a] == 'C']
  others = [a for a in inter_atoms if g.element[a] != 'C']
  degree = g.degrees()
  removed = set()
  for a in carbons:
    if g.overvalent(a, degree):
      _lower_multiple_bond(g, a, degree, True, impacted)
  _rebalance_terminal(g, impacted, degree, removed, cache)
  for a in carbons + others:
    if a in removed:
      continue
    el = g.element[a]
    if el == 'S' and degree[a] == 3 and g.displace_hydrogens(a, 1, removed):
      degree[a] -= 1
      continue
    if not g.overvalent(a, degree):
      continue
    gone = []
    if el == 'C':
      gone = _fix_overvalent_carbon(g, a, degree, removed, impacted)
    elif el in ('N', 'O'):
      g.displace_hydrogens(a, int(degree[a] - _DEFAULT_VALENCE[el] - g.charge[a]), removed)
    for x in gone:
      for m, _, _ in g.neighbours(x):
        g.remove_bond(x, m)
      removed.add(x)
    degree = g.degrees()
  for x in removed:
    g.alive[x] = False
  return {a for a in impacted if g.alive[a]}


def _apply_charges(g, impacted):
  """link_chemistry.apply_link_product_charges."""
  inter = {x for a, b, _ in g.inter for x in (a, b) if g.alive[a] and g.alive[b]}
  for a in sorted(impacted):
    deg = g.degree(a)
    if deg == 1 and a in inter and len(g.residues[g.res[a]].names) > 1:
      own = [n for n, _, _ in g.neighbours(a) if g.res[n] == g.res[a]]
      if not own:
        raise ValueError('rosettafold3 (atomworks link chemistry): %s/%s has a declared bond but no bond within its '
                         'residue' % (g.residues[g.res[a]].code, g.name[a]))
    key = (g.element[a], g.charge[a], deg)
    if key in _LINK_PRODUCT_CHARGES:
      g.charge[a] = _LINK_PRODUCT_CHARGES[key]
    elif key == ('O', 0, 3) and not any(g.element[n] == 'O' for n, _, _ in g.neighbours(a)):
      g.charge[a] = 1


def _normalise_amides(g, impacted):
  """link_chemistry._normalize_linked_amides."""
  removed = set()
  for a in sorted(impacted):
    if g.element[a] != 'N' or g.charge[a] != 1:
      continue
    amide = False
    for c, _, _ in g.neighbours(a):
      if g.element[c] == 'C' and any(g.element[o] == 'O' and t == DOUBLE for o, _, t in g.neighbours(c)):
        amide = True
    if not amide:
      continue
    if not g.displace_hydrogens(a, 1, removed):
      raise ValueError('rosettafold3 (atomworks link chemistry): cannot neutralise the amide nitrogen %s/%s'
                       % (g.residues[g.res[a]].code, g.name[a]))
    g.charge[a] -= 1
  for x in removed:
    g.alive[x] = False


def _validate(g, impacted, cache):
  """link_chemistry._validate_link_valence (explicit hydrogens, no nhyd: an under-valent atom that implicit
  hydrogens could complete passes)."""
  for a in sorted(impacted):
    if not g.alive[a]:
      continue
    if _valence_ok(g, a, cache):
      continue
    deg = g.degree(a)
    if any(_valid_valence(g.element[a], g.charge[a], deg + n_h, cache) for n_h in range(1, 5)):
      continue
    raise ValueError('rosettafold3 refuses this bond, as atomworks does: unresolved link valence at %s/%s '
                     '(element=%s, charge=%d, bond-order sum=%d)' % (g.residues[g.res[a]].code, g.name[a],
                                                                     g.element[a], g.charge[a], deg))


def infer_link_order(a, b, cache=None):
  """link_chemistry.infer_link_order for a declared bond whose order is '?' or '.' (bonds.py: 'sing'..'quad' are
  kept, '?', '.' and '' inferred, anything else refused). a, b: (Residue, atom name) on two residues.

  The higher of the two partners' CCD leaving-bond types (single if neither has one), capped, for a partner whose
  start is not single, by its capacity: max(its CCD valence, RDKit's default) minus its retained heavy-atom bonds,
  raised to the order if RDKit takes the product's valence. Raises where atomworks raises (no capacity left)."""
  from rdkit import Chem
  cache = {} if cache is None else cache
  partners = []
  for res, name in (a, b):
    if name not in res.names:
      raise ValueError('Cannot infer link order: missing CCD atom %s/%s' % (res.code, name))
    partners.append((res, res.names.index(name)))
  order = 1
  for res, i in partners:          # get_leaving_atom_bond_type, as a biotite BondType value
    groups = _leaving_groups(res).get(i)
    members = {k for grp in groups for k in grp} if groups else set()
    for x, y, o, arom in res.bonds:
      if i in (x, y) and (y if x == i else x) in members and (o != 1 or arom):
        order = max(order, o + 4 if arom else o)   # AROMATIC_SINGLE.. are 5.., as atomworks' int(bond_type) reads them
        break
  for res, i in partners:
    if order == 1:
      continue
    groups = _leaving_groups(res).get(i)
    leaving = {k for grp in groups for k in grp} if groups else set()
    total = retained = 0
    for x, y, o, arom in res.bonds:
      if i not in (x, y):
        continue
      total += o
      other = y if x == i else x
      if res.elements[other] not in _HYDROGEN and other not in leaving:
        retained += o
    element = res.elements[i]
    capacity = max(total, Chem.GetPeriodicTable().GetDefaultValence(element.title())) - retained
    if capacity < order and _valid_valence(element, res.charges[i], retained + order, cache):
      capacity = order
    order = min(order, capacity)
  if order < 1:
    raise ValueError('Cannot infer link order for %s/%s - %s/%s: retained heavy-atom bonds leave no valence; provide '
                     'explicit product connectivity' % (a[0].code, a[1], b[0].code, b[1]))
  return order


def link_product_charges(residues, links):
  """Formal charges after atomworks' link chemistry.

  residues: Residue graphs (each residue a declared bond or a polymer link touches).
  links: ((residue, atom), (residue, atom), order) inter-residue bonds -- declared covalent bonds and the polymer links
    of those residues; a pair given twice (either way round) is one bond.
  Returns {(residue, atom name): charge} for every atom whose charge changed, and raises where atomworks raises.
  """
  g = _Graph(residues, links)
  cache = {}
  groups_of = [_leaving_groups(r) for r in residues]
  before = list(g.charge)
  _remove_leaving(g, groups_of)
  _restore_bond_orders(g, groups_of, cache)
  impacted = _resolve_overvalent(g, cache)
  _apply_charges(g, impacted)
  _normalise_amides(g, impacted)
  _validate(g, impacted, cache)
  return {(g.res[a], g.name[a]): g.charge[a] for a in range(len(g.name))
          if g.alive[a] and g.charge[a] != before[a]}
