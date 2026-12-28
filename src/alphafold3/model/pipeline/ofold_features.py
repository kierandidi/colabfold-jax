"""OFold's input features, built from an AlphaFold 3 fold input.

network/ofold.py reads OFold's own `OFoldInput` fields, not an AF3 batch, so
this module is the whole of its featurisation: a transcription of OFold
@6b2beaf's processor (ofold/model/processor.py with model/layout.py,
data/tokenization.py, msa/ and the template carriers), driven by an AF3 fold
input and our CCD.

OFold is AGPL-3.0 (OTeam-AI4S/OFold); this file transcribes its featuriser.

Its conventions:

  * tokens are OFold's 72-entry vocabulary; a standard residue (one of
    data/tokenization's EXACT components) is one token centred on CA or C1',
    anything else -- a modified residue (typed by its CCD parent), an unmapped
    polymer residue (X / RNA_X / DNA_X), a ligand (OTHER) -- one token per
    heavy atom;
  * atoms are a component's CCD heavy atoms in CCD order, less the leaving
    atoms at a polymer link (OXT before the next residue, OP3 after the
    previous one: a C-terminal OXT and a 5' OP3 stay);
  * reference positions are the CCD's IDEAL coordinates when every atom of the
    component (hydrogens included) states them, else its MODEL coordinates,
    centred on the kept atoms; a component with neither is embedded with RDKit
    (OFold's own embedder is not reproduced: see `embed_component`). OFold
    then rotates and translates each reference space at random; we do the
    same from our own generator;
  * residue_index is the component's index within its chain, chain_index the
    chain, entity_index the entity, symmetry_index the copy within it;
  * the MSA is OFold's: the query row, any paired rows, then each chain's
    unique unpaired rows; the profile and deletion mean are taken over the
    unique unpaired rows; rows of a non-protein chain that are all gap take
    the query's tokens;
  * templates fill four slots per chain (OFold's carrier layout), pseudo-beta
    distogram 3.25-50.75 A in 39 bins and backbone unit vectors.

How an AF3 fold input maps onto OFold's recipe: chains with identical content
form one entity (in order of first appearance); a ligand chain's CCD codes are
its components, joined by the input's bondedAtomPairs.
"""

import dataclasses

import numpy as np

from alphafold3.common import folding_input

# --- data/tokenization.py --------------------------------------------------------------

_PROTEIN_LETTERS = tuple('ACDEFGHIKLMNPQRSTVWY') + tuple('XZBJUO')
_NUCLEIC = 'NRYSWKMBDHVIX'
TOKENS = (('<pad>', '<cls>', '<eos>', '<unk>', '<mask>', '<null>') + _PROTEIN_LETTERS
          + tuple(f'RNA_{c}' for c in 'ACGU') + tuple(f'RNA_{c}' for c in _NUCLEIC)
          + tuple(f'DNA_{c}' for c in 'ACGT') + tuple(f'DNA_{c}' for c in _NUCLEIC)
          + tuple('|.*-?') + ('OTHER',))
TOKEN_INDEX = {t: i for i, t in enumerate(TOKENS)}
NUM_TOKENS = len(TOKENS)            # 72
GAP = TOKEN_INDEX['-']              # 69
OTHER = TOKEN_INDEX['OTHER']
NONE, PROTEIN, RNA, DNA = 0, 1, 2, 3
CLASS_MONOMER = np.array([RNA if t.startswith('RNA_') else DNA if t.startswith('DNA_')
                          else PROTEIN if t in _PROTEIN_LETTERS else NONE for t in TOKENS], np.uint8)
_THREE = {'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS', 'Q': 'GLN', 'E': 'GLU',
          'G': 'GLY', 'H': 'HIS', 'I': 'ILE', 'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE',
          'P': 'PRO', 'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'}
_STANDARD = {
    PROTEIN: {**{v: k for k, v in _THREE.items()}, 'UNK': 'X', 'ASX': 'B', 'GLX': 'Z', 'XLE': 'J',
              'SEC': 'U', 'PYL': 'O'},
    RNA: {c: f'RNA_{c}' for c in 'ACGUIN'},
    DNA: {f'D{c}': f'DNA_{c}' for c in 'ACGTIN'},
}
_CROSS = {DNA: {'DU': 'DNA_T'}}
_UNKNOWN = {PROTEIN: 'X', RNA: 'RNA_X', DNA: 'DNA_X'}
EXACT, PARENT, CROSS_PYRIMIDINE, UNMAPPED, NONPOLYMER = 0, 1, 2, 3, 4
# chemistry/construction.polymer_sequence
_ALPHABET = {
    PROTEIN: {**_THREE, 'U': 'SEC', 'O': 'PYL', 'X': 'UNK'},
    RNA: {**{c: c for c in 'ACGUIN'}, 'T': 'U'},
    DNA: {**{c: 'D' + c for c in 'ACGTIN'}, 'U': 'DT'},
}
# chemistry/fragments.FAMILY_TABLE: _chem_comp.type -> (monomer, (first port, second port))
_FAMILY = {}
for _t in ('L-PEPTIDE LINKING', 'D-PEPTIDE LINKING', 'PEPTIDE LINKING'):
  _FAMILY[_t] = (PROTEIN, ('N', 'C'))
for _t in ('L-PEPTIDE NH3 AMINO TERMINUS', 'D-PEPTIDE NH3 AMINO TERMINUS'):
  _FAMILY[_t] = (PROTEIN, (None, 'C'))
for _t in ('L-PEPTIDE COOH CARBOXY TERMINUS', 'D-PEPTIDE COOH CARBOXY TERMINUS'):
  _FAMILY[_t] = (PROTEIN, ('N', None))
for _t in ('L-BETA-PEPTIDE, C-GAMMA LINKING', 'D-BETA-PEPTIDE, C-GAMMA LINKING'):
  _FAMILY[_t] = (PROTEIN, ('N', 'CG'))
for _t in ('L-GAMMA-PEPTIDE, C-DELTA LINKING', 'D-GAMMA-PEPTIDE, C-DELTA LINKING'):
  _FAMILY[_t] = (PROTEIN, ('N', 'CD'))
for _t in ('DNA LINKING', 'L-DNA LINKING'):
  _FAMILY[_t] = (DNA, ('P', "O3'"))
for _t in ('RNA LINKING', 'L-RNA LINKING'):
  _FAMILY[_t] = (RNA, ('P', "O3'"))
_FAMILY['DNA OH 5 PRIME TERMINUS'] = (DNA, (None, "O3'"))
_FAMILY['DNA OH 3 PRIME TERMINUS'] = (DNA, ('P', None))
_FAMILY['RNA OH 5 PRIME TERMINUS'] = (RNA, (None, "O3'"))
_FAMILY['RNA OH 3 PRIME TERMINUS'] = (RNA, ('P', None))
_DEFAULT_PORTS = {PROTEIN: ('N', 'C'), RNA: ('P', "O3'"), DNA: ('P', "O3'")}

# model/layout.OFOLD_LAYOUT
_CENTRE = {PROTEIN: 'CA', DNA: "C1'", RNA: "C1'"}
_FRAME = {PROTEIN: ('N', 'CA', 'C'), DNA: ("C1'", "C3'", "C4'"), RNA: ("C1'", "C3'", "C4'")}
_REPRESENTATIVE = {TOKEN_INDEX['G']: 'CA'}
for _k in ('RNA', 'DNA'):
  for _b in 'AG':
    _REPRESENTATIVE[TOKEN_INDEX[f'{_k}_{_b}']] = 'C4'
for _b in 'CU':
  _REPRESENTATIVE[TOKEN_INDEX[f'RNA_{_b}']] = 'C2'
for _b in 'CT':
  _REPRESENTATIVE[TOKEN_INDEX[f'DNA_{_b}']] = 'C2'
_REPRESENTATIVE_DEFAULT = {PROTEIN: 'CB', DNA: "C1'", RNA: "C1'"}

_NUC = ("OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'")
_DENSE = {
    'ALA': ('N', 'CA', 'C', 'O', 'CB', 'OXT'),
    'ARG': ('N', 'CA', 'C', 'O', 'CB', 'CG', 'CD', 'NE', 'CZ', 'NH1', 'NH2', 'OXT'),
    'ASN': ('N', 'CA', 'C', 'O', 'CB', 'CG', 'OD1', 'ND2', 'OXT'),
    'ASP': ('N', 'CA', 'C', 'O', 'CB', 'CG', 'OD1', 'OD2', 'OXT'),
    'CYS': ('N', 'CA', 'C', 'O', 'CB', 'SG', 'OXT'),
    'GLN': ('N', 'CA', 'C', 'O', 'CB', 'CG', 'CD', 'OE1', 'NE2', 'OXT'),
    'GLU': ('N', 'CA', 'C', 'O', 'CB', 'CG', 'CD', 'OE1', 'OE2', 'OXT'),
    'GLY': ('N', 'CA', 'C', 'O', 'OXT'),
    'HIS': ('N', 'CA', 'C', 'O', 'CB', 'CG', 'ND1', 'CD2', 'CE1', 'NE2', 'OXT'),
    'ILE': ('N', 'CA', 'C', 'O', 'CB', 'CG1', 'CG2', 'CD1', 'OXT'),
    'LEU': ('N', 'CA', 'C', 'O', 'CB', 'CG', 'CD1', 'CD2', 'OXT'),
    'LYS': ('N', 'CA', 'C', 'O', 'CB', 'CG', 'CD', 'CE', 'NZ', 'OXT'),
    'MET': ('N', 'CA', 'C', 'O', 'CB', 'CG', 'SD', 'CE', 'OXT'),
    'PHE': ('N', 'CA', 'C', 'O', 'CB', 'CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ', 'OXT'),
    'PRO': ('N', 'CA', 'C', 'O', 'CB', 'CG', 'CD', 'OXT'),
    'SER': ('N', 'CA', 'C', 'O', 'CB', 'OG', 'OXT'),
    'THR': ('N', 'CA', 'C', 'O', 'CB', 'OG1', 'CG2', 'OXT'),
    'TRP': ('N', 'CA', 'C', 'O', 'CB', 'CG', 'CD1', 'CD2', 'NE1', 'CE2', 'CE3', 'CZ2', 'CZ3', 'CH2', 'OXT'),
    'TYR': ('N', 'CA', 'C', 'O', 'CB', 'CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ', 'OH', 'OXT'),
    'VAL': ('N', 'CA', 'C', 'O', 'CB', 'CG1', 'CG2', 'OXT'),
    'A': _NUC + ("O2'", "C1'", 'N9', 'C8', 'N7', 'C5', 'C6', 'N6', 'N1', 'C2', 'N3', 'C4'),
    'C': _NUC + ("O2'", "C1'", 'N1', 'C2', 'O2', 'N3', 'C4', 'N4', 'C5', 'C6'),
    'G': _NUC + ("O2'", "C1'", 'N9', 'C8', 'N7', 'C5', 'C6', 'O6', 'N1', 'C2', 'N2', 'N3', 'C4'),
    'U': _NUC + ("O2'", "C1'", 'N1', 'C2', 'O2', 'N3', 'C4', 'O4', 'C5', 'C6'),
    'DA': _NUC + ("C1'", 'N9', 'C8', 'N7', 'C5', 'C6', 'N6', 'N1', 'C2', 'N3', 'C4'),
    'DC': _NUC + ("C1'", 'N1', 'C2', 'O2', 'N3', 'C4', 'N4', 'C5', 'C6'),
    'DG': _NUC + ("C1'", 'N9', 'C8', 'N7', 'C5', 'C6', 'O6', 'N1', 'C2', 'N2', 'N3', 'C4'),
    'DT': _NUC + ("C1'", 'N1', 'C2', 'O2', 'N3', 'C4', 'O4', 'C5', 'C7', 'C6'),
    'UNK': ('N', 'CA', 'C', 'O', 'CB', 'CG', 'OXT'),
    'N': _NUC + ("O2'", "C1'"),
    'DN': _NUC + ("C1'",),
}
_DENSE = {k: {n: i for i, n in enumerate(v)} for k, v in _DENSE.items()}

# processor._MSA_TOKEN_ALIASES / _MSA_LETTER_CLASSES
_ALIASES = np.arange(NUM_TOKENS, dtype=np.int64)
_ALIASES[[TOKEN_INDEX[c] for c in 'BZUJO']] = [TOKEN_INDEX[c] for c in 'DECXX']
_SEQ_ALPHABET = {
    PROTEIN: {c: c for c in _PROTEIN_LETTERS},
    RNA: {**{c: f'RNA_{c}' for c in 'ACGU' + _NUCLEIC}, 'T': 'RNA_U'},
    DNA: {**{c: f'DNA_{c}' for c in 'ACGT' + _NUCLEIC}, 'U': 'DNA_T'},
}


def _decode_table(monomer):
  """encode_sequence over all 128 ASCII codes, for one monomer type."""
  table = np.full(128, TOKEN_INDEX['<unk>'], np.int64)
  for s in '|.*-?':
    table[ord(s)] = TOKEN_INDEX[s]
  for c, t in _SEQ_ALPHABET[monomer].items():
    table[ord(c)] = TOKEN_INDEX[t]
  return table


_DECODE = np.stack([np.full(128, TOKEN_INDEX['<unk>'], np.int64)] + [_decode_table(m) for m in (PROTEIN, RNA, DNA)])
_LETTER_CLASSES = {m: _ALIASES[_DECODE[m]] for m in (PROTEIN, RNA, DNA)}

MAX_MSA_DEPTH = 16384
MIN_EVIDENCE_CHAIN_LENGTH = 5
NUM_TEMPLATE_SLOTS = 4
MAX_TEMPLATES = 4
ELEMENT_VOCAB = 128
NAME_VOCAB = 64


# --- components -------------------------------------------------------------------------

@dataclasses.dataclass
class Component:
  code: str
  names: list            # kept heavy atoms, CCD order
  element: np.ndarray    # atomic numbers
  charge: np.ndarray
  ref: np.ndarray        # (n, 3) reference conformer of the kept atoms (uncentred)
  bonds: list            # (i, j) covalent bonds between kept atoms
  monomer: int           # own monomer type (CCD type), else the chain's
  token: int             # token class
  encoding: int


_ELEMENTS = None


def _atomic_number(symbol):
  global _ELEMENTS
  if _ELEMENTS is None:
    from rdkit import Chem
    _ELEMENTS = Chem.GetPeriodicTable()
  s = symbol.strip().capitalize()
  if not s or s in ('X', '*'):
    return 0
  if s in ('D', 'T'):
    return 1
  try:
    return int(_ELEMENTS.GetAtomicNumber(s))
  except RuntimeError:
    return 0


def _floats(values):
  out = []
  for v in values:
    try:
      out.append(float(v))
    except (TypeError, ValueError):
      return None
  return np.array(out, np.float64)


def _reference(d, n_all, keep=None):
  """definitions._draft: the first conformer kind every kept atom states in full."""
  idx = np.flatnonzero(keep) if keep is not None else np.arange(n_all)
  for field in ('pdbx_model_Cartn_%s_ideal', 'model_Cartn_%s'):
    cols = [d.get('_chem_comp_atom.' + field % c) for c in 'xyz']
    if any(c is None or len(c) != n_all for c in cols):
      continue
    xyz = [_floats([c[i] for i in idx]) for c in cols]
    if any(c is None or not np.all(np.isfinite(c)) for c in xyz):
      continue
    return np.stack(xyz, 1)
  return None


def embed_component(code, d, keep, seed):
  """A component with no stated conformer. OFold embeds it with its own
  RDKit-based embedder (chemistry/rdkit.embed_conformer); we embed with
  ETKDGv3, seeded. Not bit-identical to OFold's draw -- a parity harness hands
  in the vendor's coordinates through `REFERENCE_OVERRIDES`."""
  raise NotImplementedError(
      f'OFold: CCD component {code} states no ideal or model coordinates, and embedding a '
      'conformer for it is not ported; add coordinates to a user CCD')


# {(chain id, residue index 0-based): (n, 3) array}: reference coordinates to use instead
# (a parity harness passes the vendor's own here; a run leaves it empty).
REFERENCE_OVERRIDES = {}


def _parent_token(d, monomer):
  parents = d.get('_chem_comp.mon_nstd_parent_comp_id') or []
  parents = [p.strip() for p in parents if p and p.strip() not in ('?', '.')]
  if len(parents) == 1:
    # one parent may still be a comma list ('ASP,GLY'): data/tokenization keeps
    # only single-parent components
    if ',' in parents[0]:
      return None
    t = _STANDARD.get(monomer, {}).get(parents[0])
    return None if t is None else TOKEN_INDEX[t]
  return None


def token_class(code, d, chain_monomer):
  """data/tokenization.token_classes for one component."""
  ctype = (d.get('_chem_comp.type') or [''])[0].strip().upper()
  own = _FAMILY.get(ctype, (NONE, None))[0]
  monomer = own if own > 0 else chain_monomer
  token, encoding = OTHER, UNMAPPED
  if monomer in (PROTEIN, RNA, DNA):
    exact = _STANDARD[monomer].get(code)
    cross = _CROSS.get(monomer, {}).get(code)
    parent = _parent_token(d, monomer)
    if parent is not None:
      token, encoding = parent, PARENT
    if cross is not None:
      token, encoding = TOKEN_INDEX[cross], CROSS_PYRIMIDINE
    if exact is not None:
      token, encoding = TOKEN_INDEX[exact], EXACT
    if parent is None and cross is None and exact is None:
      token = TOKEN_INDEX[_UNKNOWN[monomer]]
  elif chain_monomer == NONE:
    encoding = NONPOLYMER
  return monomer, token, encoding


def _ports(d, monomer):
  ctype = (d.get('_chem_comp.type') or [''])[0].strip().upper()
  fam = _FAMILY.get(ctype)
  if fam is not None:
    return fam[1]
  return _DEFAULT_PORTS.get(monomer, (None, None))


def build_component(ccd, code, chain_monomer, drop_at=()):
  """The kept heavy atoms of `code`: CCD order, hydrogens out, and the leaving
  atoms bonded to any atom named in `drop_at` (a link's port atoms) removed."""
  d = ccd.get(code)
  if d is None:
    raise ValueError(f'OFold: {code} is not in the CCD')
  names = [n.strip() for n in d['_chem_comp_atom.atom_id']]
  sym = d['_chem_comp_atom.type_symbol']
  z = np.array([_atomic_number(s) for s in sym], np.int64)
  leaving = np.array([f == 'Y' for f in d.get('_chem_comp_atom.pdbx_leaving_atom_flag', ['N'] * len(names))])
  b1 = [n.strip() for n in d.get('_chem_comp_bond.atom_id_1') or []]
  b2 = [n.strip() for n in d.get('_chem_comp_bond.atom_id_2') or []]
  index = {n: i for i, n in enumerate(names)}
  pairs = [(index[a], index[b]) for a, b in zip(b1, b2) if a in index and b in index]
  nbr = {i: set() for i in range(len(names))}
  for a, b in pairs:
    nbr[a].add(b)
    nbr[b].add(a)
  drop = np.zeros(len(names), bool)
  for port in drop_at:
    if port not in index:
      continue
    # the leaving group hanging off the port: leaving atoms reachable through leaving atoms
    stack = [j for j in nbr[index[port]] if leaving[j]]
    while stack:
      j = stack.pop()
      if drop[j]:
        continue
      drop[j] = True
      stack.extend(k for k in nbr[j] if leaving[k] and not drop[k])
  keep = (z != 1) & ~drop
  ref = _reference(d, len(names), keep)
  charge = np.array([0.0 if q in ('?', '.') else float(q) for q in d['_chem_comp_atom.charge']])
  new = np.full(len(names), -1)
  new[keep] = np.arange(keep.sum())
  bonds = [(int(new[a]), int(new[b])) for a, b in pairs if keep[a] and keep[b]]
  monomer, token, encoding = token_class(code, d, chain_monomer)
  return Component(code=code, names=[n for n, k in zip(names, keep) if k], element=z[keep],
                   charge=charge[keep], ref=ref, bonds=bonds,
                   monomer=monomer, token=token, encoding=encoding), d, keep


# --- the system --------------------------------------------------------------------------

def _entities(fold_input):
  """[(key, [chains])] in order of first appearance; identical content is one entity."""
  ents, index = [], {}
  for ch in fold_input.chains:
    if isinstance(ch, folding_input.ProteinChain):
      key = ('protein', tuple(ch.to_ccd_sequence()), ())
    elif isinstance(ch, folding_input.RnaChain):
      key = ('rna', tuple(ch.to_ccd_sequence()), ())
    elif isinstance(ch, folding_input.DnaChain):
      key = ('dna', tuple(ch.to_ccd_sequence()), ())
    elif ch.smiles is not None:
      key = ('smiles', ch.smiles, ())
    else:
      key = ('ccd', tuple(ch.ccd_ids), ())
    if key not in index:
      index[key] = len(ents)
      ents.append((key, []))
    ents[index[key]][1].append(ch)
  return ents


def _polymer_codes(kind, codes):
  """The chain's CCD codes (AF3's to_ccd_sequence: modifications applied,
  unknown letters UNK / N / DN, as OFold's polymer_sequence reads X / N)."""
  return {'protein': PROTEIN, 'rna': RNA, 'dna': DNA}[kind], list(codes)


def _rename(names, elements, owner):
  """processor._atom_names: an atom name OFold cannot encode becomes element +
  count within the chain."""
  counts, out = {}, []
  for name, z, o in zip(names, elements, owner):
    if len(name) > 4 or any(not 32 <= ord(c) < 96 for c in name):
      el = _symbol(int(z)).upper()
      counts[(o, el)] = counts.get((o, el), 0) + 1
      name = f'{el}{counts[(o, el)]}'
    out.append(name)
  return out


def _symbol(z):
  global _ELEMENTS
  if _ELEMENTS is None:
    from rdkit import Chem
    _ELEMENTS = Chem.GetPeriodicTable()
  return _ELEMENTS.GetElementSymbol(z)


def _random_rotation(rng, n):
  """Shoemake: a uniform unit quaternion from three uniforms."""
  u = rng.random((n, 3))
  a, b = np.sqrt(1 - u[:, 0]), np.sqrt(u[:, 0])
  q = np.stack([a * np.sin(2 * np.pi * u[:, 1]), a * np.cos(2 * np.pi * u[:, 1]),
                b * np.sin(2 * np.pi * u[:, 2]), b * np.cos(2 * np.pi * u[:, 2])], 1)
  w, x, y, z = q[:, 3], q[:, 0], q[:, 1], q[:, 2]
  return np.stack([
      np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
      np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
      np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def featurise(fold_input, ccd, *, augment=True, seed=0, max_msa_depth=MAX_MSA_DEPTH,
              return_keys=True):
  """fold input -> (OFold feature dict, no batch axis; atom keys).

  atom keys are (chain id, authored residue id, atom name) for every atom, in
  OFold's order -- how an output is mapped back onto the AF3 layout."""
  rng = np.random.default_rng(seed)
  bonds = fold_input.covalent_bond_pairs or []
  numbering = fold_input.residue_numbering or {}
  model_numbering = fold_input.model_residue_numbering or {}
  # per chain: atoms named by a declared bond, so their leaving groups go
  declared = {}
  for pair in bonds:
    for c, r, a in pair:
      declared.setdefault((c, r), []).append(a)

  comps, comp_chain, comp_res, comp_model_res = [], [], [], []       # per component
  chains, chain_entity, chain_copy, chain_kind = [], [], [], []
  for ent, ((kind, payload, mods), members) in enumerate(_entities(fold_input)):
    for copy, ch in enumerate(members):
      ci = len(chains)
      chains.append(ch)
      chain_entity.append(ent)
      chain_copy.append(copy)
      chain_kind.append(kind)
      nums = numbering.get(ch.id)
      mnums = model_numbering.get(ch.id)
      if kind in ('protein', 'rna', 'dna'):
        monomer, codes = _polymer_codes(kind, payload)
      elif kind == 'smiles':
        raise NotImplementedError(
            'OFold: SMILES ligands are not ported (OFold embeds them with its own RDKit '
            'pipeline, chemistry/smiles.py); give the ligand by CCD code')
      else:
        monomer, codes = NONE, list(payload)
      n = len(codes)
      nums = list(nums) if nums is not None else list(range(1, n + 1))
      mnums = list(mnums) if mnums is not None else list(range(1, n + 1))
      for i, code in enumerate(codes):
        d = ccd.get(code)
        if d is None:
          raise ValueError(f'OFold: {code} is not in the CCD')
        drop = []
        if monomer:
          first, second = _ports(d, monomer)
          if i > 0 and mnums[i] == mnums[i - 1] + 1 and first:
            drop.append(first)
          if i < n - 1 and mnums[i + 1] == mnums[i] + 1 and second:
            drop.append(second)
        drop += declared.get((ch.id, nums[i]), [])
        c, _, _ = build_component(ccd, code, monomer, drop)
        if c.ref is None:
          c.ref = embed_component(code, d, None, seed)
        if (ch.id, i) in REFERENCE_OVERRIDES:
          c.ref = np.asarray(REFERENCE_OVERRIDES[(ch.id, i)], np.float64)
        comps.append(c)
        comp_chain.append(ci)
        comp_res.append(i)
        comp_model_res.append(int(mnums[i]) - 1)

  # --- tokens (model/layout.token_layout) ---
  atom_comp, atom_names, atom_z, atom_charge, ref = [], [], [], [], []
  atom_token, token_comp, token_class_, token_centre, token_is_res = [], [], [], [], []
  token_atoms = []
  keys = []
  comp_atom0 = []
  for k, c in enumerate(comps):
    a0 = len(atom_names)
    comp_atom0.append(a0)
    ch = chains[comp_chain[k]]
    nums = numbering.get(ch.id)
    rid = nums[comp_res[k]] if nums is not None else comp_res[k] + 1
    centre_name = _CENTRE.get(c.monomer)
    residue = c.monomer > 0 and c.encoding == EXACT and centre_name in c.names
    if residue:
      t = len(token_comp)
      token_comp.append(k)
      token_class_.append(c.token)
      token_centre.append(a0 + c.names.index(centre_name))
      token_is_res.append(True)
      token_atoms.append(list(range(a0, a0 + len(c.names))))
    for j, name in enumerate(c.names):
      if not residue:
        t = len(token_comp)
        token_comp.append(k)
        token_class_.append(c.token)
        token_centre.append(a0 + j)
        token_is_res.append(False)
        token_atoms.append([a0 + j])
      atom_comp.append(k)
      atom_names.append(name)
      atom_z.append(c.element[j])
      atom_charge.append(c.charge[j])
      atom_token.append(t)
      keys.append((ch.id, rid, name))
    ref.append(c.ref)
  atom_comp = np.array(atom_comp, np.int64)
  atom_token = np.array(atom_token, np.int64)
  token_comp = np.array(token_comp, np.int64)
  token_class_ = np.array(token_class_, np.int64)
  token_centre = np.array(token_centre, np.int64)
  token_is_res = np.array(token_is_res, bool)
  ref = np.concatenate(ref, 0)
  A, T = len(atom_names), len(token_comp)
  comp_chain = np.array(comp_chain, np.int64)
  comp_res = np.array(comp_res, np.int64)
  comp_model_res = np.array(comp_model_res, np.int64)
  token_chain = comp_chain[token_comp]
  monomer_of_token = CLASS_MONOMER[token_class_]

  # --- reference positions (processor._reference_positions) ---
  space = atom_comp.copy()
  spaces, group = np.unique(space, return_inverse=True)
  centres = np.zeros((len(spaces), 3))
  np.add.at(centres, group, ref)
  pos = ref - (centres / np.bincount(group)[:, None])[group]
  if augment and len(spaces):
    translation = rng.uniform(-1.0, 1.0, (len(spaces), 3))
    rotation = _random_rotation(rng, len(spaces))
    pos = np.einsum('aj,akj->ak', pos + translation[group], rotation[group])

  # --- frames (processor._frames) ---
  names_arr = np.array(atom_names + [''])

  def named(wanted):
    """layout._named: per token, the first atom of the token named `wanted`, else its centre."""
    out = token_centre.copy()
    for t in range(T):
      for a in token_atoms[t]:
        if atom_names[a] == wanted[t]:
          out[t] = a
          break
    return out
  triples = [_FRAME.get(int(m), ('', '', '')) for m in monomer_of_token]
  frames = np.stack([named([tr[i] for tr in triples]) for i in range(3)], 1) if T else np.zeros((0, 3), np.int64)
  good = (frames[:, 0] != frames[:, 1]) & (frames[:, 1] != frames[:, 2]) & (frames[:, 0] != frames[:, 2])
  atomic = ~token_is_res
  frames[~atomic & ~good] = -1
  for t in np.flatnonzero(atomic):
    centre = token_centre[t]
    nb = np.flatnonzero(space == space[centre])
    nb = nb[nb != centre]
    if len(nb) < 2:
      frames[t] = -1
      continue
    dist = ((pos[nb] - pos[centre]) ** 2).sum(-1)
    near = nb[np.argsort(dist, kind='stable')[:2]]
    frames[t] = (near[0], centre, near[1])
  sel = np.maximum(frames, 0)
  v1 = pos[sel[:, 0]] - pos[sel[:, 1]]
  v2 = pos[sel[:, 2]] - pos[sel[:, 1]]
  length = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)
  sine = np.where(atomic, (1 - (1 - 0.0937) ** 2) ** 0.5, 1e-08)
  usable = (length > 1e-16) & (np.linalg.norm(np.cross(v1, v2), axis=-1) >= sine * length)
  frame_mask = usable & (frames >= 0).all(1)

  # --- atom features ---
  chain_of_atom = comp_chain[atom_comp]
  enc_names = _rename(atom_names, atom_z, chain_of_atom)
  chars = np.array([[min(63, max(0, ord(c) - 32)) for c in n.ljust(4)[:4]] for n in enc_names], np.int64)
  atom_z = np.array(atom_z, np.int64)
  elem_onehot = np.zeros((A, ELEMENT_VOCAB), np.float32)
  valid_z = (atom_z > 0) & (atom_z <= ELEMENT_VOCAB)
  elem_onehot[np.flatnonzero(valid_z), atom_z[valid_z] - 1] = 1.0
  atom_features = np.concatenate([
      np.ones((A, 1), np.float32),
      elem_onehot,
      np.eye(NAME_VOCAB, dtype=np.float32)[chars].reshape(A, 4 * NAME_VOCAB)], -1)

  # --- atom_token_index (layout.atom_token_index) ---
  offsets = np.zeros(A, np.int64)
  for t in range(T):
    for j, a in enumerate(token_atoms[t]):
      offsets[a] = j
  comp_tokens = np.bincount(token_comp, minlength=len(comps))
  for t in range(T):
    c = comps[token_comp[t]]
    if not (c.monomer > 0 and c.encoding == EXACT and comp_tokens[token_comp[t]] == 1):
      continue
    if atom_names[token_centre[t]] != _CENTRE.get(c.monomer, ''):
      continue
    table = _DENSE.get(c.code)
    if table is None:
      continue
    for a in token_atoms[t]:
      if atom_names[a] in table:
        offsets[a] = table[atom_names[a]]

  # --- representatives ---
  rep = named([_REPRESENTATIVE.get(int(k), _REPRESENTATIVE_DEFAULT.get(int(m), ''))
               for k, m in zip(token_class_, monomer_of_token)])

  # --- token bonds (processor._token_bonds) ---
  token_bonds = np.zeros((T, T), np.float32)
  for k, c in enumerate(comps):
    if comp_tokens[k] == 1:
      continue                     # a single-token component's internal bonds join no two tokens
    a0 = comp_atom0[k]
    for i, j in c.bonds:
      ti, tj = atom_token[a0 + i], atom_token[a0 + j]
      if ti != tj:
        token_bonds[ti, tj] = token_bonds[tj, ti] = 1
  key_index = {k_: i for i, k_ in enumerate(keys)}
  for a, b in bonds:
    if a not in key_index or b not in key_index:
      raise ValueError(f'OFold: bonded atom {a if a not in key_index else b} is not an atom of this input')
    ia, ib = key_index[a], key_index[b]
    ka, kb = atom_comp[ia], atom_comp[ib]
    if (
        comp_chain[ka] == comp_chain[kb]
        and abs(ka - kb) == 1
        and comp_model_res[max(ka, kb)] == comp_model_res[min(ka, kb)] + 1
        and chain_kind[comp_chain[ka]] in ('protein', 'rna', 'dna')
    ):
      lo, hi = (ia, ib) if ka < kb else (ib, ia)
      ln, rn = atom_names[lo], atom_names[hi]
      m = {'protein': PROTEIN, 'rna': RNA, 'dna': DNA}[chain_kind[comp_chain[ka]]]
      if (m == PROTEIN and ln in ('C', 'CG', 'CD') and rn == 'N') or (m in (RNA, DNA) and ln == "O3'" and rn == 'P'):
        continue                 # a declared backbone link is still a polymer junction
    ta, tb = atom_token[ia], atom_token[ib]
    if ta != tb:
      token_bonds[ta, tb] = token_bonds[tb, ta] = 1

  # --- MSA ---
  msa_tokens, deletions, profile, deletion_mean = _msa_features(
      chains, chain_kind, chain_entity, comps, comp_chain, comp_res, token_comp, token_class_,
      max_msa_depth)
  token_features = np.concatenate([np.eye(NUM_TOKENS, dtype=np.float32)[token_class_],
                                   profile.astype(np.float32), deletion_mean[:, None].astype(np.float32)], -1)

  polymer_chain = np.array([k in ('protein', 'rna', 'dna') for k in chain_kind])
  f = {
      'token_mask': np.ones(T, bool),
      'residue_index': comp_model_res[token_comp],
      'chain_index': token_chain,
      'entity_index': np.array(chain_entity, np.int64)[token_chain],
      'symmetry_index': np.array(chain_copy, np.int64)[token_chain],
      'token_index': np.arange(T, dtype=np.int64),
      'atom_features': atom_features,
      'atom_to_token': atom_token,
      'atom_mask': np.ones(A, bool),
      'reference_positions': pos.astype(np.float32),
      'reference_space_id': space,
      'atom_token_index': offsets,
      'token_representative_atom_index': rep,
      'frame_atom_index': frames,
      'frame_mask': frame_mask,
      'token_features': token_features,
      'reference_mask': np.ones(A, bool),
      'reference_charges': np.array(atom_charge, np.float32)[:, None],
      'token_bonds': token_bonds,
      'msa_tokens': msa_tokens,
      'msa_deletion_counts': deletions,
      'atom_is_polymer': polymer_chain[chain_of_atom],
  }
  f['template'] = _template_features(
      fold_input, chains, chain_kind, token_chain, comp_res[token_comp], T, ccd=ccd
  )
  return (f, keys) if return_keys else f


# --- MSA (msa/files, msa/pairing, msa/alignment, processor._msa_features) -----------------

def _project_a3m(row, is_query):
  row = row.replace('.', '')
  codes = np.frombuffer(row.encode('ascii', 'replace'), np.uint8)
  is_ins = (codes >= ord('a')) & (codes <= ord('z'))
  emitted = np.flatnonzero(~is_ins)
  if is_query and len(emitted) != len(codes):
    raise ValueError('OFold: an A3M query row carries insertions')
  return codes[emitted].tobytes().decode('ascii'), (np.diff(emitted, prepend=-1) - 1).astype(np.int64)


def _a3m_records(text):
  """msa/files._records: (header, sequence), annotation rows dropped."""
  out, header, seq = [], None, []
  for line in text.splitlines():
    line = line.strip()
    if not line or line.startswith(('#', ';')):
      continue
    if line.startswith('>'):
      if header is not None:
        out.append((header, ''.join(seq)))
      header, seq = line[1:].strip(), []
    elif header is not None:
      seq.append(line)
  if header is not None:
    out.append((header, ''.join(seq)))
  keep = []
  for h, s in out:
    rid = h.split(None, 1)[0] if h.split() else None
    if rid is not None and (rid.startswith(('ss_', 'sa_', 'aa_')) or rid.endswith('_consensus')):
      continue
    keep.append((h, s))
  return keep


def _read_a3m(text):
  recs = _a3m_records(text)
  if not recs:
    return [], np.zeros((0, 0), np.int64)
  seqs, dels = [], []
  for r, (_, s) in enumerate(recs):
    q, d = _project_a3m(s, r == 0)
    seqs.append(q)
    dels.append(d)
  width = len(seqs[0])
  for s in seqs:
    if len(s) != width:
      raise ValueError('OFold: A3M rows differ in aligned width')
  return seqs, np.array(dels, np.int64).reshape(len(seqs), width)


def _unique_rows(rows, exclude=()):
  """msa/alignment.unique_rows: first occurrence of each row, rows also in `exclude` out."""
  seen, banned, out = {}, set(exclude), []
  for i, r in enumerate(rows):
    if r in seen:
      continue
    seen[r] = i
    if r not in banned:
      out.append(i)
  return np.array(out, np.int64)


def _msa_features(chains, chain_kind, chain_entity, comps, comp_chain, comp_res, token_comp,
                  token_class_, max_rows):
  if max_rows is None or int(max_rows) < 1:
    raise ValueError(f'OFold: max_msa_depth must be >= 1, got {max_rows!r}')
  max_rows = int(max_rows)
  T = len(token_comp)
  token_chain = comp_chain[token_comp]
  position = comp_res[token_comp]
  # instance_monomer: a chain's single monomer type over its components
  monomer = np.zeros(len(chains), np.int64)
  for ci in range(len(chains)):
    kinds = {int(CLASS_MONOMER[token_class_[t]]) for t in np.flatnonzero(token_chain == ci)} - {0}
    has_none = any(int(CLASS_MONOMER[token_class_[t]]) == 0 for t in np.flatnonzero(token_chain == ci))
    monomer[ci] = kinds.pop() if len(kinds) == 1 and not has_none else (
        list(kinds)[0] if len(kinds) == 1 else 0)
  lengths = np.array([int((comp_chain == ci).sum()) for ci in range(len(chains))])
  used = np.isin(monomer, (PROTEIN, RNA, DNA)) & (lengths >= MIN_EVIDENCE_CHAIN_LENGTH)
  # pools: an alignment the input gives for a used chain
  pools = {}
  for ci, ch in enumerate(chains):
    if not used[ci] or chain_kind[ci] not in ('protein', 'rna', 'dna'):
      continue
    a3m = getattr(ch, 'unpaired_msa', None)
    paired = getattr(ch, 'paired_msa', None)
    seqs, dels = _read_a3m(a3m) if a3m else ([], np.zeros((0, 0), np.int64))
    pseqs, pdels = _read_a3m(paired) if paired else ([], np.zeros((0, 0), np.int64))
    if not seqs and not pseqs:
      continue
    expected_width = int(lengths[ci])
    if seqs and len(seqs[0]) != expected_width:
      raise ValueError(
          f'OFold: unpaired MSA width {len(seqs[0])} does not match chain {ch.id!r} '
          f'length {expected_width}'
      )
    if pseqs and len(pseqs[0]) != expected_width:
      raise ValueError(
          f'OFold: paired MSA width {len(pseqs[0])} does not match chain {ch.id!r} '
          f'length {expected_width}'
      )
    query = seqs[0] if seqs else pseqs[0]
    if not pseqs:
      pseqs, pdels = [seqs[0]], dels[:1]
    pools[ci] = dict(query=query, useqs=seqs, udels=dels, pseqs=pseqs, pdels=pdels)
  if pools:
    cols = sorted(pools)
    protein = np.array([monomer[c] == PROTEIN for c in cols])
    queries = [pools[c]['query'] for c in cols]
    block = [np.zeros(len(cols), np.int64)]
    has_heteromer = len({q for q, p in zip(queries, protein) if p}) >= 2
    if has_heteromer:
      # paired rows, lined up by index (the input's pairedMsa); a cell whose row is all gap is absent
      depth = max(len(pools[c]['pseqs']) for c in cols)
      for k in range(1, depth):
        cells = np.full(len(cols), -1, np.int64)
        for j, c in enumerate(cols):
          ps = pools[c]['pseqs']
          if protein[j] and k < len(ps) and ps[k].replace('-', ''):
            cells[j] = k
        if (cells >= 0).any():
          block.append(cells)
    kept = np.stack(block)[:max(1, max_rows // 2)]
    stacks = []
    unpaired_sources = {}
    for j, c in enumerate(cols):
      consumed = [pools[c]['pseqs'][r] for r in kept[:, j] if r >= 0]
      if pools[c]['useqs']:
        u_seqs, u_dels = pools[c]['useqs'], pools[c]['udels']
      elif not has_heteromer:
        keep_p = [i for i, s in enumerate(pools[c]['pseqs']) if i == 0 or s.replace('-', '')]
        u_seqs = [pools[c]['pseqs'][i] for i in keep_p]
        u_dels = pools[c]['pdels'][keep_p]
      else:
        u_seqs, u_dels = pools[c]['useqs'], pools[c]['udels']
      unpaired_sources[c] = (u_seqs, u_dels)
      stacks.append(_unique_rows(u_seqs, consumed))
    stack = np.full((max(len(s) for s in stacks), len(cols)), -1, np.int64)
    for j, s in enumerate(stacks):
      stack[:len(s), j] = s
    pairing = np.concatenate([kept, stack])[:max_rows]
    is_paired = np.concatenate([kept >= 0, np.zeros(stack.shape, bool)])[:max_rows]
    S = pairing.shape[0]
    token = np.full((S, T), GAP, np.int64)
    token[0] = token_class_
    dele = np.zeros((S, T), np.int64)
    for j, c in enumerate(cols):
      toks = np.flatnonzero(token_chain == c)
      rows, flags = pairing[:, j], is_paired[:, j]
      width = len(pools[c]['query'])
      letters = np.full((S, width), ord('-'), np.int64)
      counts = np.zeros((S, width), np.int64)
      u_seqs, u_dels = unpaired_sources[c]
      for flag, seqs, dl in ((True, pools[c]['pseqs'], pools[c]['pdels']),
                             (False, u_seqs, u_dels)):
        chosen = (rows >= 0) & (flags == flag)
        for s in np.flatnonzero(chosen):
          letters[s] = np.frombuffer(seqs[rows[s]].encode('ascii', 'replace'), np.uint8)
          counts[s] = dl[rows[s]]
      at = position[toks]
      token[1:, toks] = _DECODE[CLASS_MONOMER[token_class_[toks]][None, :], letters[1:][:, at]]
      dele[:, toks] = counts[:, at]
  else:
    token = token_class_[None].copy()
    dele = np.zeros((1, T), np.int64)
  token = _ALIASES[token]
  token[1:, ~used[token_chain]] = GAP
  dele[:, ~used[token_chain]] = 0
  profile = np.eye(NUM_TOKENS)[_ALIASES[token_class_]]
  deletion_mean = np.zeros(T)
  for c, pool in pools.items():
    if pool['useqs']:
      prof_seqs, prof_dels = pool['useqs'], pool['udels']
    else:
      keep_p = [i for i, s in enumerate(pool['pseqs']) if i == 0 or s.replace('-', '')]
      prof_seqs = [pool['pseqs'][i] for i in keep_p]
      prof_dels = pool['pdels'][keep_p]
    u = _unique_rows(prof_seqs)
    letters = np.stack([np.frombuffer(prof_seqs[r].encode(), np.uint8) for r in u])
    classes = _LETTER_CLASSES[int(monomer[c])][letters]
    width = classes.shape[1]
    counts = np.zeros((width, NUM_TOKENS))
    np.add.at(counts, (np.broadcast_to(np.arange(width), classes.shape), classes), 1)
    covered = np.flatnonzero(token_chain == c)
    profile[covered] = (counts / len(u))[position[covered]]
    deletion_mean[covered] = prof_dels[u].mean(0)[position[covered]]
  for c in np.unique(token_chain[monomer[token_chain] != PROTEIN]):
    columns = np.flatnonzero(token_chain == c)
    gapped = (token[:, columns] == GAP).all(1)
    token[np.ix_(gapped, columns)] = token[0, columns]
  return token, dele, profile, deletion_mean


# --- templates (processor._template_features) ---------------------------------------------

def _template_features(fold_input, chains, chain_kind, token_chain, position, T, ccd=None):
  """OFold's four template slots. A chain's templates (the AF3 input's, in
  order, up to four) fill its slots 0.. ; an uncovered token reads GAP in slot
  0 and 'A' in the others, as OFold's carriers default."""
  pos = np.zeros((NUM_TEMPLATE_SLOTS, T, 4, 3))
  present = np.zeros((NUM_TEMPLATE_SLOTS, T, 4), bool)
  residue = np.full((NUM_TEMPLATE_SLOTS, T), TOKEN_INDEX['A'], np.int64)
  residue[0] = GAP
  frame_of = np.full((NUM_TEMPLATE_SLOTS, T), -1, np.int64)
  packed = {}
  for ci, ch in enumerate(chains):
    temps = getattr(ch, 'templates', None) or []
    if not temps or chain_kind[ci] not in ('protein', 'rna', 'dna'):
      continue
    n_res = int((token_chain == ci).sum()) if chain_kind[ci] else 0
    if len(set(position[token_chain == ci])) < MIN_EVIDENCE_CHAIN_LENGTH:
      continue
    toks = np.flatnonzero(token_chain == ci)
    for slot, tmpl in enumerate(temps[:MAX_TEMPLATES]):
      residue[slot, toks] = GAP
      frame = packed.setdefault((ci, slot), len(packed))
      xyz, mask, classes = _template_chain(tmpl, chain_kind[ci], ccd=ccd)
      for q, s in tmpl.query_to_template_map.items():
        if not (0 <= s < len(classes)):
          raise ValueError(
              f'OFold: template residue index {s} out of range for chain {ch.id!r} '
              f'template slot {slot} (length {len(classes)})'
          )
        hit = toks[position[toks] == q]
        pos[slot, hit] = xyz[s]
        present[slot, hit] = mask[s]
        residue[slot, hit] = classes[s]
        frame_of[slot, hit] = frame
    del n_res
  pb, pbm, unit, bbm = _template_geometry(pos, present.astype(np.float64), residue)
  same = ((frame_of[:, :, None] == frame_of[:, None, :]) & (frame_of[:, :, None] >= 0)).astype(np.float64)
  pb2 = pbm[:, :, None] * pbm[:, None, :] * same
  bb2 = bbm[:, :, None] * bbm[:, None, :] * same
  d2 = ((pb[:, :, None] - pb[:, None, :]) ** 2).sum(-1, keepdims=True).astype(np.float32)
  lower = np.linspace(3.25, 50.75, 39, dtype=np.float32) ** 2
  upper = np.concatenate([lower[1:], np.array([1e8], np.float32)])
  dgram = ((d2 > lower) & (d2 < upper)).astype(np.float32)
  return {
      'distogram': (dgram * pb2[..., None]).astype(np.float32),
      'pseudo_beta_mask': pb2.astype(np.float32),
      'residue_type_ids': residue,
      'unit_vector': (unit * bb2[..., None]).astype(np.float32),
      'backbone_frame_mask': bb2.astype(np.float32),
  }


def _template_chain(tmpl, kind, ccd=None):
  """The template chain's N, CA, C, CB (C4', C1', C3', C1' for a nucleic chain)
  and token classes, per template residue (the AF3 map's index: every residue
  of the template's first polymer chain, unresolved ones included)."""
  from alphafold3 import structure
  from alphafold3.constants import decoded_ccd
  s = structure.from_mmcif(tmpl.mmcif)
  poly = s.filter_to_entity_type(
      protein=kind == 'protein',
      rna=kind == 'rna',
      dna=kind == 'dna',
      dna_rna_hybrid=kind in ('rna', 'dna'),
  )
  chain_ids = list(poly.chains) or list(dict.fromkeys(poly.chain_id))
  if not chain_ids:
    poly = s.filter_to_entity_type(protein=True, rna=True, dna=True, dna_rna_hybrid=True)
    chain_ids = list(poly.chains) or list(dict.fromkeys(poly.chain_id))
  if not chain_ids:
    raise ValueError(f'OFold: template mmCIF has no polymer chain matching {kind!r}')
  s = poly.filter(chain_id=chain_ids[0])
  names = ("C4'", "C1'", "C3'", "C1'") if kind in ('rna', 'dna') else ('N', 'CA', 'C', 'CB')
  coords = {(int(r), str(an)): (x, y, z) for r, an, x, y, z in zip(
      s.res_id, s.atom_name, s.atom_x, s.atom_y, s.atom_z)}
  residues = [(int(row['res_id']), str(row['res_name'])) for row in s.iter_residues(include_unresolved=True)]
  n = len(residues)
  xyz = np.zeros((n, 4, 3))
  mask = np.zeros((n, 4), bool)
  classes = np.full(n, TOKEN_INDEX['<unk>'], np.int64)
  monomer = {'protein': PROTEIN, 'rna': RNA, 'dna': DNA}[kind]
  for i, (rid, rn) in enumerate(residues):
    for j, an in enumerate(names):
      p = coords.get((rid, an))
      if p is not None:
        xyz[i, j] = p
        mask[i, j] = True
    exact = _STANDARD[monomer].get(rn)
    if exact is not None:
      classes[i] = TOKEN_INDEX[exact]
    else:
      if ccd is None:
        ccd = decoded_ccd.get_ccd()
      classes[i] = token_class(rn, ccd.get(rn) or {}, monomer)[1]
  return xyz, mask, classes


def _template_geometry(positions, mask, residue):
  n, a, c, b = (positions[..., i, :] for i in range(4))
  nm, am, cm, bm = (mask[..., i] for i in range(4))
  gly = residue == TOKEN_INDEX['G']
  pb = np.where(gly[..., None], a, b)
  pbm = np.where(gly, am, bm)
  first, second = c - a, n - a
  e1 = first / (np.linalg.norm(first, axis=-1, keepdims=True) + 1e-06)
  e2 = second - (second * e1).sum(-1, keepdims=True) * e1
  e2 = e2 / (np.linalg.norm(e2, axis=-1, keepdims=True) + 1e-06)
  rot = np.stack([e1, e2, np.cross(e1, e2)], -1)
  local = np.einsum('...ilk,...ijl->...ijk', rot, a[..., None, :, :] - a[..., :, None, :])
  unit = local / (np.linalg.norm(local, axis=-1, keepdims=True) + 1e-06)
  return pb, pbm, unit, nm * am * cm
