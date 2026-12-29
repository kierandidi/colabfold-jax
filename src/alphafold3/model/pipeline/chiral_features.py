'''chiral-centre features (RoseTTAFold3's `chiral_feats`)

RF3's diffusion atom encoder adds a chirality term to the atom query:

    Q_L = process_ch(chiral_grads(R_noisy)) + Q_L

where `chiral_grads` is the gradient, w.r.t. the noisy coordinates, of the squared
error between each chiral centre's *improper* dihedral and its ideal tetrahedral
value. It is the one signal in the network that is not reflection-symmetric, so it
is what lets the model tell an L-amino acid from a D one and refine towards ideal
tetrahedral geometry (the same trick as RF2AA's SE(3) vector features).

This module builds the static half of that -- which quadruples of atoms form the
chiral centres, and what the signed ideal angle is -- in numpy at featurisation
time. The gradient itself is computed in-graph; see atom_cross_attention.

Convention (matched to atomworks' AddRF2AAChiralFeatures, which is what RF3 trains
on; gated row-for-row against native RF3 featurised batches for BOTH a protein
(6MRR, 213/213 rows) and an atomised ligand (biotin, 9/9)):
  * a centre is an RDKit tetrahedral stereocentre of the residue's CCD component.
  * with 3 explicit heavy neighbours (i<j<k, the 4th substituent being an implicit
    hydrogen) it emits THREE rows -- (c,i,j,k), (c,i,k,j), (c,j,k,i) -- one per pair
    of neighbours that shares a plane with the centre.
  * the ideal angle is arcsin(1/sqrt(3)) ~ 35.26 deg, SIGNED by the sign of the
    dihedral in the reference conformer. The sign is the whole point: it encodes
    which enantiomer this centre is.
  * with 4 explicit heavy neighbours all four tetrahedral sides are enumerated the
    same way, giving twelve rows (RF3 trains with take_first_chiral_subordering
    false).
  * a component's rows are sorted whole by atom index, as atomworks and colabfold-cpp
    (chiralKeysOf) sort them: centres in the component's own atom order.
  * a component RDKit will not sanitise keeps its centres (_unsanitised_mol).

Indices are into the FLAT dense-atom layout (token * max_atoms_per_token + slot),
which is the layout ref_structure.positions carries.
'''

from __future__ import annotations

import functools

import numpy as np

# arcsin(1/sqrt(3)): the angle between a face of a regular tetrahedron and the plane
# through two of that face's vertices and the centre. atomworks' _IDEAL_DIHEDRAL_ANGLE.
IDEAL_DIHEDRAL_ANGLE = float(np.arcsin(1.0 / np.sqrt(3.0)))


def _dihedral(a, b, c, d, eps=1e-4):
  '''signed dihedral of the plane pair (abc)/(bcd), atomworks' get_dih convention.

  Kept bit-compatible with atomworks (same eps, same atan2(y+eps, x+eps)) because we
  only take its SIGN, and near-planar centres would otherwise flip.
  '''
  b0, b1, b2 = a - b, c - b, d - c
  b1n = b1 / (np.linalg.norm(b1, axis=-1, keepdims=True) + eps)
  v = b0 - np.sum(b0 * b1n, axis=-1, keepdims=True) * b1n
  w = b2 - np.sum(b2 * b1n, axis=-1, keepdims=True) * b1n
  x = np.sum(v * w, axis=-1)
  y = np.sum(np.cross(b1n, v) * w, axis=-1)
  return np.arctan2(y + eps, x + eps)


@functools.lru_cache(maxsize=512)
def _component_centres(res_name: str):
  '''[(centre_atom_name, (neighbour names...))] for one CCD component, cached.

  Cached because it costs an RDKit mol build + stereo perception per residue TYPE,
  and a chain re-uses at most ~20 of them.
  '''
  from alphafold3.constants.decoded_ccd import get_ccd

  return _cif_centres(get_ccd().get(res_name))


# Non-metal atomic numbers matching colabfold-cpp / colabfold-js componentStereoCentres
# (H, He, B, C, N, O, F, Ne, Si, P, S, Cl, Ar, As, Se, Br, Kr, Te, I, Xe, At, Rn).
_NON_METAL_ATOMIC_NUMS = frozenset((
    1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 33, 34, 35, 36, 52, 53, 54, 85, 86,
))


def _cif_centres(ccd_cif):
  '''_component_centres for one component's CCD cif (a built-in or a userCCD entry).'''
  from alphafold3.data.tools import rdkit_utils

  if not ccd_cif:
    return ()
  # A component written without hydrogens (a userCCD entry can be heavy atoms only) would parse as radicals with no
  # stereocentre at all. Similarly, a component with explicit hydrogens but flat (2D, all z equal) conformer
  # coordinates has zero signed volumes under AssignStereochemistryFrom3D. In both cases atomworks embeds its own 3D
  # conformer (get_stereochemistry: generate_conformers when the mol has none usable), so every potential tetrahedral
  # centre is one -- the hand comes from the batch's ref_pos either way.
  heavy_only = 'H' not in [str(t).upper() for t in ccd_cif.get('_chem_comp_atom.type_symbol', ())]
  mol = None
  flat = False
  aromatic = None
  for cif in (ccd_cif, _model_conformer_cif(ccd_cif), _zero_conformer_cif(ccd_cif)):
    if cif is None:
      continue
    try:
      mol = rdkit_utils.mol_from_ccd_cif(
          cif, force_parse=False, sort_alphabetically=False, use_coordination_flags=False,
          remove_hydrogens=False, implicit_hydrogens=heavy_only)
      if mol.GetNumConformers() == 0:
        flat = True
      else:
        pos = mol.GetConformer().GetPositions()
        flat = pos.shape[0] == 0 or bool(np.all(pos[:, 2] == pos[0, 2]))
      mol = rdkit_utils.sanitize_mol(mol, sort_alphabetically=False,
                                     remove_hydrogens=True)
      break
    except Exception:
      mol = None
  if mol is None:
    # RDKit refused the component (a valence it will not sanitise: chlorophyll's magnesium, cobalamin's cobalt, a
    # boron cluster, an unknown charge). atomworks still marks its stereocentres -- it rescues the sanitisation
    # (ccd_code_to_rdkit) -- and so does colabfold-cpp, whose perception never refuses a component (featurise.h
    # componentStereoCentres). Perceive them as colabfold-cpp does, on the molecule unsanitised (_unsanitised_mol);
    # the aromatic-atom-bonded-to-a-metal test then reads the dictionary's aromatic flags, as colabfold-cpp's does.
    for cif in (ccd_cif, _model_conformer_cif(ccd_cif), _zero_conformer_cif(ccd_cif)):
      if cif is None:
        continue
      try:
        mol, flat = _unsanitised_mol(cif, heavy_only)
        aromatic = _cif_aromatic_atoms(cif)
        break
      except Exception:
        mol = None
  if mol is None:
    return ()                              # unparseable component: no chiral term
  if heavy_only:
    # A centre carrying an implicit hydrogen takes no hand from the conformer (colabfold-cpp
    # componentStereoCentres: the conformer orders a centre's written neighbours, and an implicit hydrogen is not
    # one of them), so it is a centre only if perception calls it a possible one (include_unassigned). Without this
    # a ring atom with tied neighbours -- an iron-sulfur cluster's sulfur -- kept the hand RDKit read off the
    # conformer as ring stereo.
    from rdkit import Chem as rd_chem
    for atom in mol.GetAtoms():
      if atom.GetTotalNumHs():
        atom.SetChiralTag(rd_chem.ChiralType.CHI_UNSPECIFIED)
  return _mol_centres(mol, include_unassigned=heavy_only or flat, aromatic=aromatic)


def _cif_aromatic_atoms(ccd_cif):
  '''names of the atoms in a bond the component flags aromatic (pdbx_aromatic_flag Y).'''
  flags = ccd_cif.get('_chem_comp_bond.pdbx_aromatic_flag', ())
  out = set()
  for a, b, flag in zip(ccd_cif.get('_chem_comp_bond.atom_id_1', ()), ccd_cif.get('_chem_comp_bond.atom_id_2', ()), flags):
    if str(flag).upper() == 'Y':
      out.update((a, b))
  return frozenset(out)


# A heavy-atom-only component's implicit hydrogens when RDKit will not read it: the first allowed valence the bonds and
# the charge reach (colabfold-cpp componentStereoCentres); every other element takes none.
_IMPLICIT_VALENCES = {'B': (3,), 'C': (4,), 'N': (3,), 'O': (2,), 'P': (3, 5), 'S': (2, 4, 6), 'SE': (2, 4, 6),
                      'F': (1,), 'CL': (1,), 'BR': (1,), 'I': (1,)}


def _unsanitised_mol(ccd_cif, heavy_only):
  '''(mol, flat) for a component RDKit will not sanitise, as colabfold-cpp's componentStereoCentres perceives it.

  rdkit_utils.mol_from_ccd_cif's atoms and bonds in CCD order (bond orders from value_order; aromaticity perceived,
  not read), the valence check skipped. A heavy-atom-only component takes its implicit hydrogens from
  _IMPLICIT_VALENCES rather than from RDKit's valence model, which is what refused it. Each atom's hand is read
  off the conformer as colabfold-cpp reads it -- 3+ written neighbours and 4 in all (3 allowed for S, Se, P, As), the
  signed volume of its first three written neighbours, |V| > 0.1, counterclockwise when positive -- and none at
  all for a flat conformer, or for an atom carrying an implicit hydrogen. Raises when the atoms, bonds or
  conformer cannot be read at all.
  '''
  from rdkit import Chem as rd_chem

  from alphafold3.data.tools import rdkit_utils

  names, types, charges, leaving = rdkit_utils.parse_atom_data(ccd_cif, True)
  begins, ends, orders, aromatics = rdkit_utils.parse_bond_data(
      ccd_cif, True, use_coordination_flags=False, declared_coordination={})
  conformer = rdkit_utils._parse_ideal_conformer(ccd_cif)
  mol = rd_chem.RWMol()
  rdkit_utils._populate_atoms_in_mol(
      mol=mol, atom_names=names, atom_types=types, atom_charges=charges,
      implicit_hydrogens=False, ligand_name=ccd_cif['_chem_comp.id'][0].rjust(3),
      atom_leaving_flags=leaving)
  rdkit_utils._populate_bonds_in_mol(mol, names, begins, ends, orders, [False] * len(orders))
  if heavy_only:
    for atom in mol.GetAtoms():
      valences = _IMPLICIT_VALENCES.get(atom.GetSymbol().upper())
      if not valences:
        continue
      bonded = sum(int(b.GetBondTypeAsDouble()) for b in atom.GetBonds())
      shift = -atom.GetFormalCharge() if atom.GetSymbol().upper() == 'B' else atom.GetFormalCharge()
      for v in valences:
        if v + shift >= bonded:
          atom.SetNumExplicitHs(v + shift - bonded)
          break
  mol.UpdatePropertyCache(strict=False)
  ops = rd_chem.SanitizeFlags
  for op in (ops.SANITIZE_SYMMRINGS, ops.SANITIZE_SETAROMATICITY, ops.SANITIZE_SETCONJUGATION,
             ops.SANITIZE_SETHYBRIDIZATION):
    try:
      rd_chem.SanitizeMol(mol, sanitizeOps=op)
    except Exception:
      pass
  pos = conformer.GetPositions()
  flat = pos.shape[0] == 0 or bool(np.all(pos[:, 2] == pos[0, 2]))
  mol.AddConformer(conformer)
  if not flat:
    for atom in mol.GetAtoms():
      if atom.GetAtomicNum() == 1:
        continue
      nbrs = [b.GetOtherAtomIdx(atom.GetIdx()) for b in atom.GetBonds()]
      total = len(nbrs) + atom.GetNumExplicitHs()
      special = atom.GetSymbol().upper() in ('S', 'SE', 'P', 'AS')
      if len(nbrs) < 3 or total > 4 or (not special and total != 4) or atom.GetNumExplicitHs():
        continue
      v = pos[nbrs[:3]] - pos[atom.GetIdx()]
      volume = float(np.linalg.det(v))
      if abs(volume) <= 0.1:
        continue
      atom.SetChiralTag(rd_chem.ChiralType.CHI_TETRAHEDRAL_CCW if volume > 0
                        else rd_chem.ChiralType.CHI_TETRAHEDRAL_CW)
  return rd_chem.RemoveHs(mol, sanitize=False), flat


@functools.lru_cache(maxsize=64)
def _smiles_centres(smiles: str):
  '''_component_centres for a SMILES ligand: its @/@@ centres, named as the featuriser names a SMILES molecule's
  atoms (features._reference_mol: AddHs, then assign_atom_names_from_graph). RF3's pipeline marks a SMILES ligand's
  stereocentres as it does a CCD component's (rc-foundry rf3/data/pipelines.py:435; colabfold-cpp 198ac57).'''
  from rdkit import Chem as rd_chem

  from alphafold3.data.tools import rdkit_utils

  mol = rd_chem.MolFromSmiles(smiles)
  if mol is None:
    return ()
  mol = rdkit_utils.assign_atom_names_from_graph(rd_chem.AddHs(mol))
  return _mol_centres(rd_chem.RemoveHs(mol))


def _mol_centres(mol, include_unassigned=False, aromatic=None):
  from rdkit import Chem as rd_chem
  # includeUnassigned=False: only centres RDKit is confident are stereocentres (True for a mol with no usable 3D,
  # _cif_centres). force=True re-perceives rather than trusting cached properties on the mol.
  centres = rd_chem.FindMolChiralCenters(mol, force=True, includeUnassigned=include_unassigned,
                                         useLegacyImplementation=True)
  # Keep every atom whose tetrahedral chiral tag legacy perception preserved: CIP-coded centres AND ring cis/trans
  # atoms (e.g. myo-inositol INS), which keep CHI_TETRAHEDRAL_CW/CCW without receiving a CIP code (atomworks
  # get_chiral_centers; colabfold-cpp #68 / colabfold-js #15).
  idxs = {idx for idx, _ in centres}
  tetrahedral = (
      rd_chem.ChiralType.CHI_TETRAHEDRAL_CW,
      rd_chem.ChiralType.CHI_TETRAHEDRAL_CCW,
  )
  for atom in mol.GetAtoms():
    if atom.GetChiralTag() in tetrahedral:
      idxs.add(atom.GetIdx())
  out = []
  for idx in sorted(idxs):
    atom = mol.GetAtomWithIdx(idx)
    if atom.GetAtomicNum() not in _NON_METAL_ATOMIC_NUMS:
      continue
    nbrs = [n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() > 1]
    if len(nbrs) not in (3, 4):
      continue
    # atomworks _is_false_positive_tetrahedral: drop aromatic atoms bonded to a metal (e.g. ferrocene ring carbons),
    # and P or S bonded to two or more oxygens (a phosphate or sulfate, which interconverts, e.g. ATP's PA and PB).
    is_aromatic = atom.GetIsAromatic() if aromatic is None else atom.GetProp('atom_name') in aromatic
    if is_aromatic and any(
        n.GetAtomicNum() not in _NON_METAL_ATOMIC_NUMS for n in atom.GetNeighbors()
    ):
      continue
    if atom.GetAtomicNum() in (15, 16) and sum(n.GetAtomicNum() == 8 for n in atom.GetNeighbors()) >= 2:
      continue
    name = lambda i: mol.GetAtomWithIdx(i).GetProp('atom_name')
    try:
      out.append((name(idx), tuple(name(i) for i in nbrs)))
    except KeyError:
      continue                             # component without atom_name props
  return tuple(out)


def _model_conformer_cif(ccd_cif):
  """The same component with its MODEL coordinates standing in for the ideal ones.

  Some CCD entries have no ideal conformer at all -- every
  `pdbx_model_Cartn_*_ideal` is `?` -- and RDKit needs 3D coordinates to perceive a
  tetrahedral stereocentre, so those components come back with NO centres. DAR
  (D-arginine) is one, which is why 5KX0's residues 19 and 22 got no chirality
  signal while the other nine D-residues did.

  The observed (model) coordinates answer the only question asked of the conformer
  here: WHICH atoms are stereocentres. The SIGN never comes from this molecule -- it
  comes from the batch's own `ref_pos` -- so a model conformer of the wrong
  enantiomer would still give the right restraint.

  Returns None when the component has no model coordinates either.
  """
  ideal = ('_chem_comp_atom.pdbx_model_Cartn_x_ideal',
           '_chem_comp_atom.pdbx_model_Cartn_y_ideal',
           '_chem_comp_atom.pdbx_model_Cartn_z_ideal')
  model = ('_chem_comp_atom.model_Cartn_x',
           '_chem_comp_atom.model_Cartn_y',
           '_chem_comp_atom.model_Cartn_z')
  if not all(k in ccd_cif for k in model):
    return None
  if any('?' in ccd_cif[k] for k in model):
    return None
  patched = dict(ccd_cif)
  for want, have in zip(ideal, model):
    patched[want] = ccd_cif[have]
  return patched


def _zero_conformer_cif(ccd_cif):
  """The same component with flat (all-zero) ideal coordinates when no conformer parsed.

  Preserves strict `force_parse=False` atom/bond/charge/coordination validation while
  allowing a valid component that omits coordinates (or writes `?` for both ideal and
  model coordinates) to be perceived as flat (`include_unassigned=True`), matching
  atomworks' conformer-embedding fallback and `colabfold-cpp #68`.
  """
  atom_ids = ccd_cif.get('_chem_comp_atom.atom_id')
  if not atom_ids:
    return None
  zeros = ['0.000'] * len(atom_ids)
  patched = dict(ccd_cif)
  for k in ('_chem_comp_atom.pdbx_model_Cartn_x_ideal',
            '_chem_comp_atom.pdbx_model_Cartn_y_ideal',
            '_chem_comp_atom.pdbx_model_Cartn_z_ideal'):
    patched[k] = zeros
  return patched


def _plane_pair_keys(centre, bonded, order=None):
  '''atomworks' plane-pair enumeration.

  3 neighbours -> the single tetrahedral side, and its 3 (pair-in-plane, remaining)
  splits, so 3 rows. 4 neighbours -> all four sides split the same way, so 12.

  RF3 trains with `take_first_chiral_subordering: false` (configs/datasets/base.yaml),
  which is the enumerate-everything branch, so there is no take-the-first-side case to
  implement. Only 4-neighbour centres are affected -- every centre on a protein, a
  nucleotide or biotin has an implicit hydrogen and three heavy neighbours.

  `order` maps a neighbour name to its ATOM INDEX, which is what atomworks sorts on.
  Sorting on the NAME instead agrees only when the two orders coincide, which they do
  for most amino acids and did for every centre of the 6MRR batch this was first
  checked against -- but not for biotin's C2, whose neighbours C4/C7/S1 sort to
  indices 15/6/8. That emitted a different plane-pair split, and with it different
  SIGNS, i.e. the wrong enantiomer's restraint. Verified row-for-row against a native
  RF3 featurised biotin batch.
  '''
  import itertools
  key_fn = (lambda n: order[n]) if order else (lambda n: n)
  bonded = sorted(bonded, key=key_fn)      # atomworks sorts to fix i<j
  keys = []
  for side in itertools.combinations(bonded, 3):
    for pair in itertools.combinations(side, 2):
      remaining = next(a for a in side if a not in pair)
      keys.append((centre, *pair, remaining))
  return keys


def _residue_slot_map(batch, mask, num_dense):
  """[(res_name, {atom_name: flat dense index})] per residue, in token order.

  Prefers `token_atoms_layout`, which carries res_name / chain_id / res_id / atom_name
  for every dense slot and is therefore right for polymers and atomised ligands alike.
  Falls back to the polymer `aatype` vocabulary with one residue per token for batches
  built by hand without a layout -- correct for proteins, which is all such batches are.
  """
  layout = batch.get('token_atoms_layout')
  if layout is not None:
    layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  if layout is None:
    from alphafold3.constants import residue_names

    names = np.asarray(batch['ref_atom_name_chars'])
    aatype = np.asarray(batch['aatype']).reshape(-1)
    vocab = residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP
    out = []
    for t in range(mask.shape[0]):
      if not mask[t].any() or int(aatype[t]) >= len(vocab):
        continue
      slot = {}
      for s in range(num_dense):
        if mask[t, s]:
          nm = ''.join(chr(int(c) + 32) for c in names[t, s]).strip()
          if nm:
            slot[nm] = t * num_dense + s
      out.append((vocab[int(aatype[t])], slot))
    return out

  # dict preserves first-appearance order, so a polymer (one residue per token) keeps
  # the token ordering the previous per-token loop produced.
  groups = {}
  for t in range(mask.shape[0]):
    for s in range(num_dense):
      if not mask[t, s]:
        continue
      atom_name = str(layout.atom_name[t, s])
      if not atom_name:
        continue
      key = (str(layout.chain_id[t, s]), int(layout.res_id[t, s]))
      res_name, slot = groups.setdefault(key, (str(layout.res_name[t, s]), {}))
      slot[atom_name] = t * num_dense + s
  return list(groups.values())


def _ligand_centres(fold_input):
  '''res_name -> centres for the components the built-in CCD does not hold: a SMILES ligand (LIG_<chain id>) and a
  userCCD component -- a ligand's, or a modified residue's inside a polymer chain (atomworks marks the stereocentres of
  every residue, polymer or not, from its component; stock RF3 gives a custom chiral amino acid its CA's three rows).'''
  if fold_input is None:
    return {}
  from alphafold3.common import folding_input as fi
  out = {}
  for c in fold_input.chains:
    if isinstance(c, fi.Ligand) and c.smiles is not None:
      out[f'LIG_{c.id}'] = lambda smiles=c.smiles: _smiles_centres(smiles)
  user_ccd = getattr(fold_input, 'user_ccd', None)
  if user_ccd:
    from alphafold3.constants import chemical_components
    ccd = chemical_components.Ccd(user_ccd=user_ccd)
    for c in fold_input.chains:
      mods = getattr(c, 'ptms', None) or getattr(c, 'modifications', None) or ()
      for code in tuple(getattr(c, 'ccd_ids', None) or ()) + tuple(m[0] for m in mods):
        out.setdefault(code, lambda code=code: _cif_centres(ccd.get(code)))
  return out


def build_chiral_features(batch, max_centres=None, fold_input=None):
  '''chiral_centers (n,4) int32 + chiral_angles (n,) float32 for a featurised batch.

  Reads only what the batch already carries: ref_atom_name_chars gives the atom name
  in each dense slot, aatype the residue type, ref_pos the reference conformer that
  fixes each centre's sign. Returns flat dense-atom indices.

  max_centres pads to a fixed length so the shape is static across sequences of the
  same size. Padding rows are marked by angle == 0 (a real centre is always
  +-IDEAL_DIHEDRAL_ANGLE) and carry atom indices [0,1,2,3] rather than zeros: the
  model masks them out of the loss, but a DEGENERATE quadruple would still make the
  dihedral's gradient NaN, and NaN * 0 is NaN, so the padding has to be geometrically
  harmless as well as masked.
  '''
  mask = np.asarray(batch['ref_mask']).astype(bool)        # (T, D)
  pos = np.asarray(batch['ref_pos'], np.float32)           # (T, D, 3)
  num_token, num_dense = mask.shape[-2], mask.shape[-1]
  flat_pos = pos.reshape(-1, 3)

  # Group dense slots by RESIDUE, via token_atoms_layout. Two things make this the
  # only correct source, and both only bite on ligands:
  #   * the component name. `aatype` is a POLYMER vocabulary, so an atomised ligand
  #     reads back as UNK and _component_centres finds nothing -- biotin, which has
  #     three stereocentres, produced zero chiral rows.
  #   * the grouping. AF3 atomises a ligand into ONE TOKEN PER ATOM, so a centre and
  #     its neighbours live in different tokens; anything scoped to a single token's
  #     dense slots can never assemble a centre. A polymer residue is one token, which
  #     is why this was invisible for proteins.
  residues = _residue_slot_map(batch, mask, num_dense)
  # a userCCD entry overrides the built-in CCD's, as the featuriser's Ccd does
  extra = _ligand_centres(fold_input)

  rows = []
  for res_name, slot in residues:
    centres = extra[res_name]() if res_name in extra else _component_centres(res_name)
    if not centres:
      continue
    keys = []
    for centre_name, bonded_names in centres:
      if centre_name not in slot or any(b not in slot for b in bonded_names):
        continue                            # atom not present in this residue's layout
      keys.extend([slot[n] for n in key] for key in _plane_pair_keys(centre_name, bonded_names, order=slot))
    # atomworks (and colabfold-cpp chiralKeysOf) sort a component's keys whole, by atom index: centres in the
    # component's own atom order, and a 4-neighbour centre's twelve rows lexicographically rather than side by side.
    for idxs in sorted(keys):
      p = flat_pos[idxs]
      sign = np.sign(_dihedral(p[0], p[1], p[2], p[3]))
      if sign == 0:
        continue                            # degenerate reference geometry
      rows.append((idxs, float(sign) * IDEAL_DIHEDRAL_ANGLE))

  if not rows:
    centres_arr = np.zeros((0, 4), np.int32)
    angles_arr = np.zeros((0,), np.float32)
  else:
    centres_arr = np.asarray([r[0] for r in rows], np.int32)
    angles_arr = np.asarray([r[1] for r in rows], np.float32)

  if max_centres is not None:
    n = centres_arr.shape[0]
    if n > max_centres:
      centres_arr, angles_arr = centres_arr[:max_centres], angles_arr[:max_centres]
    elif n < max_centres:
      pad = max_centres - n
      filler = np.tile(np.arange(4, dtype=np.int32)[None, :], (pad, 1))
      centres_arr = np.concatenate([centres_arr, filler], axis=0)
      angles_arr = np.concatenate([angles_arr, np.zeros((pad,), np.float32)], axis=0)
  return centres_arr, angles_arr


def attach_chiral_features(batch, max_centres=None, fold_input=None):
  '''add chiral_centers / chiral_angles to a featurised batch, in place.'''
  centres, angles = build_chiral_features(batch, max_centres=max_centres, fold_input=fold_input)
  batch['chiral_centers'] = centres
  batch['chiral_angles'] = angles
  return batch


def apply_atomized_element_names(batch):
  '''overwrite ref_atom_name_chars with the ELEMENT symbol on atomized tokens.

  RF3's featuriser (atomworks, which logs "Using element type for atom names of
  atomized tokens") does not give an atomized token its CCD atom name: it gives it
  the element symbol, so biotin's C11/O11/O12 are all just "C"/"O"/"O". Verified
  against a native RF3 featurised biotin batch, where every ligand row decodes to a
  one-character element.

  This matters more than it looks. The atom-name characters are 256 of the 389
  columns of RF3's fused per-atom feature Linear, so feeding CCD names there puts
  two thirds of the input vector off-distribution for EVERY ligand atom -- while
  leaving proteins untouched, because a polymer token is not atomized and keeps its
  real atom names either way.

  A LIGAND is atomized whatever its residue name: a free GLU, TRP, A or DA ligand is a
  ligand token per atom in atomworks too, so it takes element names like any other
  (stock RF3: a protein plus free GLU, A, DA, ATP, TRP read 62 tokens apart before).

  RF3-only: every other ported family trains on AF3's CCD atom names.
  '''
  from alphafold3.constants import periodic_table

  layout = batch.get('token_atoms_layout')
  if layout is None:
    return batch
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout

  from alphafold3.model import features as af3_features
  standard = _standard_residues()
  atomized = af3_features.ATOMIZED_RESIDUES
  mask = np.asarray(batch['ref_mask']).astype(bool)
  is_ligand = np.asarray(batch['is_ligand']).astype(bool).reshape(-1)
  element = np.asarray(batch['ref_element'])
  chars = np.array(batch['ref_atom_name_chars'], copy=True)
  symbol = _element_symbols(periodic_table)

  num_token, num_dense = mask.shape[-2], mask.shape[-1]
  for t in range(num_token):
    for s in range(num_dense):
      if not mask[t, s] or (str(layout.res_name[t, s]) in standard and not is_ligand[t]
                            and (str(layout.chain_id[t, s]), int(layout.res_id[t, s])) not in atomized):
        continue
      name = symbol.get(int(element[t, s]), '')
      if not name:
        continue
      chars[t, s] = _pad_name_chars(name)
  batch['ref_atom_name_chars'] = chars
  return batch


def apply_restype_alignment_on_atomized(batch):
  '''give an atomized token an alignment of its OWN restype, not of a GAP.

  AF3 builds `profile` from the MSA, and a ligand has no MSA row, so its column is
  the GAP token: AF3's 31-class vocab is [20 amino acids, UNK=20, GAP=21, nucleics],
  and every ligand token comes out one-hot at 21 while its `aatype` says 20. RF3's
  featuriser (atomworks) instead gives a token with no alignment the one-hot of its
  own restype, so native RF3 sees 20 in BOTH channels -- verified against a native
  featurised biotin batch (restype.argmax == profile.argmax == 20 on all 16 rows).

  The same split runs through `msa` itself, which is the other half of what the MSA
  module reads: our ligand row is 21, native's is 20.

  Neither channel is small. `profile` is 31 of the 449 columns of RF3's s_inputs, and
  s_inputs feeds to_s_init, both z-init projections and the MSA embedder; `msa` is the
  MSA module's own input. A ligand entered the trunk mislabelled through all of them.

  BOTH channels use the SAME test: a column is rewritten only when EVERY alignment row
  in it is a gap, which cannot happen for a polymer because row 0 is the query sequence
  itself. So a real gap inside a real alignment is never touched.

  The profile used to use a different, weaker test -- `profile.argmax != aatype`, i.e.
  "the profile disagrees with the restype, so there must be no alignment". That is true
  for a SINGLE-SEQUENCE MSA, which is all it was ever checked on ("0 mismatched rows on
  a single-sequence 6MRR"), and false the moment a real alignment arrives: a polymer
  column whose dominant symbol is a gap, or simply another residue, legitimately
  disagrees with the query restype. The rule then fired on REAL polymer columns and
  replaced their profile with a one-hot of the query -- discarding the alignment while
  leaving the MSA rows themselves intact, which is a combination the model never saw in
  training. On 1STP with a 2144-row alignment that cost ~4 A of backbone accuracy and
  made rosettafold3 WORSE with an MSA than without one.

  RF3-only: every other ported family trains on AF3's gap convention.
  '''
  from alphafold3.constants import residue_names

  gap_idx = residue_names.POLYMER_TYPES_ORDER_WITH_UNKNOWN_AND_GAP[residue_names.GAP]
  aatype = np.asarray(batch['aatype'])
  profile = np.array(batch['profile'], copy=True)
  msa = batch.get('msa')

  if msa is not None:
    # a token with no alignment of its own: gap in every LIVE row, including the query (padding rows read 0, not gap)
    live = np.asarray(batch['msa_mask']).astype(bool).any(-1) if batch.get('msa_mask') is not None else slice(None)
    unaligned = (np.asarray(msa)[live] == gap_idx).all(axis=0) & (aatype != gap_idx)
  else:
    # no MSA to consult -- fall back to the old restype test, which is exact when
    # the alignment is the query alone (the only case reachable without `msa`)
    unaligned = profile.argmax(-1) != aatype

  if unaligned.any():
    rows = np.zeros((int(unaligned.sum()), profile.shape[-1]), profile.dtype)
    rows[np.arange(len(rows)), aatype[unaligned]] = 1.0
    profile[unaligned] = rows
  batch['profile'] = profile

  if msa is not None:
    msa = np.array(msa, copy=True)
    msa[:, unaligned] = aatype[unaligned].astype(msa.dtype)
    batch['msa'] = msa
  return batch


def _pad_name_chars(name):
  '''ascii-32 codes for a 4-character left-aligned atom name (space -> 0).'''
  out = np.zeros((4,), np.int32)
  for i, c in enumerate(name[:4]):
    out[i] = ord(c) - 32
  return out


@functools.lru_cache(maxsize=1)
def _standard_residues():
  from alphafold3.model import features as af3_features
  return frozenset(af3_features._STANDARD_RESIDUES)


@functools.lru_cache(maxsize=1)
def _element_symbols(periodic_table):
  # uppercase, matching the mmCIF _chem_comp_atom.type_symbol convention the
  # atom-name channel is otherwise fed from.
  return {v: k.upper() for k, v in periodic_table.ATOMIC_NUMBER.items()}


def apply_unknown_restype_on_atomized(batch, nucleic=False, nucleic_unknown=None, channels=('aatype', 'profile', 'msa'),
                                     msa_nucleic_only=False):
  '''an atomised polymer token is UNKNOWN to RF3, not its parent residue type.

  AlphaFold 3 atomises a modified residue but keeps the PARENT restype on every one
  of its tokens: D-aspartate reads back as ASP in `aatype`, in `profile` and in every
  `msa` row. atomworks does not -- it gives an atomised token the unknown restype, and
  a native RF3 batch for 5KX0 has 20 (UNK) in all three channels on all 93 atomised
  tokens, against our 3/14/6 (ASP/PRO/GLU).

  This is the D-amino-acid bug. 5KX0 is a de novo cyclic peptide with 11 D-residues,
  and the parent restype is the one feature that ASSERTS the wrong enantiomer: it
  names the L residue whose backbone the model has seen a million times, and it does
  so in the three channels that dominate s_inputs. The reference conformer and the
  chiral centres both say D -- correctly, and byte-for-byte as native builds them --
  but they are outvoted. Native builds 11/11 D-residues as D; with the parent restype
  we built 2/11.

  Protein tokens only. The evidence here is a protein batch, and AF3's 31-class vocab
  carries ONE nucleotide-unknown where atomworks carries two (UNKNOWN_RNA and
  UNKNOWN_DNA), so which of them a modified base should map to is not something this
  input can settle -- and mapping a modified base to its PARENT is what made three
  ports fold tRNA. Leaving nucleics alone keeps that.

  nucleic takes the atomised tokens of RNA and DNA chains too: ESMFold2's tokeniser gives every token of a modified
  nucleotide the PROTEIN unknown (esm prepare_input.tokenize_nucleotide, PROTEIN_UNK_RES_TYPE), and with the parent
  base our methylated DNA folded 18 A from native. RF3 does the same: native atomworks puts restype and profile 20 on
  all 160 atomised 5CM tokens of methylated_dna, and the parent base read pLDDT 84.2 against native's 78.5.

  nucleic_unknown gives a modified nucleotide's atomised tokens that class instead: chai-1's DX/RX, both our N (30), on
  which the forward tells DNA from RNA.

  channels: of3 sets UNK on restype alone and keeps the sequence letter in its msa and profile.
  msa_nucleic_only: esm reads a protein MSA from the a3m, whose query keeps the parent letter; only a nucleotide's row 0
  is its (UNK) restype (prepare_input.compute_msa_features).

  RF3 and ESMFold2 only: every other ported family trains on AlphaFold 3's parent-restype
  convention. Boltz-2 wants the unknown restype too, but on a residue it keeps as ONE
  token, and it needs the `is_modified` flag alongside -- see _mark_modified_residues.
  '''
  from alphafold3.constants import residue_names

  layout = batch.get('token_atoms_layout')
  if layout is None:
    return batch
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout

  standard = _standard_residues()
  mask = np.asarray(batch['ref_mask']).astype(bool)
  polymer = np.asarray(batch['is_protein']).astype(bool).reshape(-1)
  is_nucleic = np.asarray(batch['is_rna']).astype(bool).reshape(-1) | np.asarray(batch['is_dna']).astype(bool).reshape(-1)
  if nucleic or nucleic_unknown is not None:
    polymer = polymer | np.asarray(batch['is_rna']).astype(bool).reshape(-1) | np.asarray(
        batch['is_dna']).astype(bool).reshape(-1)
  vocab = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP)
  unknown = vocab.index(residue_names.UNK)
  gap = vocab.index(residue_names.GAP)

  num_token, num_dense = mask.shape[-2], mask.shape[-1]
  atomized = np.zeros((num_token,), bool)
  for t in range(num_token):
    if not polymer[t]:
      continue
    for s in range(num_dense):
      if mask[t, s]:
        atomized[t] = str(layout.res_name[t, s]) not in standard
        break
  if not atomized.any():
    return batch

  cls = np.full((num_token,), unknown)
  if nucleic_unknown is not None:
    cls[is_nucleic] = nucleic_unknown

  if 'aatype' in channels:
    aatype = np.array(batch['aatype'], copy=True)
    aatype[atomized] = cls[atomized]
    batch['aatype'] = aatype

  msa_atomized = atomized & is_nucleic if msa_nucleic_only else atomized
  if not msa_atomized.any():
    return batch

  if 'profile' in channels:
    profile = np.array(batch['profile'], copy=True)
    profile[msa_atomized] = 0.0
    profile[msa_atomized, cls[msa_atomized]] = 1.0
    batch['profile'] = profile

  if 'msa' in channels:
    msa = batch.get('msa')
    if msa is not None:
      msa = np.array(msa, copy=True)
      msa_mask = batch.get('msa_mask')
      active = (np.asarray(msa_mask, dtype=bool)
                if msa_mask is not None
                else np.ones(msa.shape, dtype=bool))
      update = active & (msa != gap) & msa_atomized[None, :]
      msa[update] = np.broadcast_to(cls[None, :], msa.shape)[update]
      batch['msa'] = msa
  return batch


def apply_query_letter_on_atomized(batch, fold_input, *, nucleic=False):
  """An atomised residue's MSA query row and profile take the INPUT sequence letter, as of3 / protenix build their
  query row from the typed sequence: PXZ written as G reads G there (AF3 reads the CCD parent: UNK), and when
  nucleic=True a modified base like OMC written as G reads G (AF3 reads its CCD parent C)."""
  from alphafold3.constants import residue_names

  layout = batch.get('token_atoms_layout')
  if layout is None or fold_input is None or batch.get('msa') is None:
    return batch
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  # the sequence as typed: Chain.sequence already swaps a modified position for its CCD parent (X for PXZ, C for OMC)
  numbering = fold_input.residue_numbering or {}
  chains = list(fold_input.protein_chains)
  if nucleic:
    chains += list(fold_input.rna_chains) + list(fold_input.dna_chains)
  letters = {
      (c.id, int(residue)): letter
      for c in chains
      for residue, letter in zip(numbering.get(c.id, range(1, len(c._sequence) + 1)), c._sequence, strict=True)
  }
  vocab = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP)
  gap = vocab.index(residue_names.GAP)
  standard = _standard_residues()
  mask = np.asarray(batch['ref_mask']).astype(bool)
  msa = np.array(batch['msa'], copy=True)
  profile = np.array(batch['profile'], copy=True)
  rows = np.asarray(batch['msa_mask']).astype(bool) if batch.get('msa_mask') is not None else np.ones(msa.shape, bool)
  asym = np.asarray(batch['asym_id']).reshape(-1) if batch.get('asym_id') is not None else None
  is_prot = np.asarray(batch['is_protein']).astype(bool).reshape(-1)
  is_rna = np.asarray(batch['is_rna']).astype(bool).reshape(-1) if nucleic and 'is_rna' in batch else np.zeros_like(is_prot)
  is_dna = np.asarray(batch['is_dna']).astype(bool).reshape(-1) if nucleic and 'is_dna' in batch else np.zeros_like(is_prot)
  targets = is_prot | is_rna | is_dna
  chain_rows = {}
  for t in np.flatnonzero(targets):
    s = np.flatnonzero(mask[t])
    if not s.size or str(layout.res_name[t, s[0]]) in standard:
      continue
    letter = letters.get((str(layout.chain_id[t, s[0]]), int(layout.res_id[t, s[0]])))
    if letter is None:
      continue
    if is_prot[t]:
      res = residue_names.PROTEIN_COMMON_ONE_TO_THREE.get(letter, residue_names.UNK)
    elif is_rna[t]:
      res = letter if letter in ('A', 'G', 'C', 'U') else residue_names.UNK_NUCLEIC_ONE_LETTER
    else:
      res = 'D' + letter if ('D' + letter) in vocab else residue_names.UNK_NUCLEIC_ONE_LETTER
    cls = vocab.index(res) if res in vocab else vocab.index(residue_names.UNK)
    old = int(msa[0, t])
    if old == cls:
      continue
    # the query and its copies (AF3 adds the query again to an empty MSA) carry the old class;
    # scope both query-row matching and profile denominator to this chain's own non-gap rows so
    # an unmodified homolog or another chain's deeper unpaired MSA does not distort the update
    if asym is not None:
      a = int(asym[t])
      if a not in chain_rows:
        cols = np.flatnonzero(asym == a)
        live = rows[:, cols].any(-1)
        non_gap = live & ~(msa[:, cols] == gap).all(-1)
        query_rows = non_gap & (msa[:, cols] == msa[0, cols]).all(-1)
        chain_rows[a] = (non_gap, query_rows)
      non_gap, query_rows = chain_rows[a]
      hit = query_rows & (msa[:, t] == old)
      n = max(int(non_gap.sum()), 1)
    else:
      hit = rows[:, t] & (msa[:, t] == old)
      n = max(int(rows[:, t].sum()), 1)
    dtype = profile.dtype
    zero = dtype.type(0.0)
    one = dtype.type(1.0)
    sum_before = profile[t].sum()
    old_val = profile[t, old]
    cls_val = profile[t, cls]
    req = dtype.type(float(hit.sum()) / n)
    delta = min(req, max(old_val, zero), max(one - cls_val, zero))
    new_old = dtype.type(old_val - delta)
    moved = dtype.type(old_val - new_old)
    new_cls = dtype.type(cls_val + moved)
    if float(new_old) + float(new_cls) > float(old_val) + float(cls_val):
      new_cls = np.nextafter(new_cls, zero)
    profile[t, old] = new_old
    profile[t, cls] = new_cls
    if sum_before <= one:
      while profile[t].sum() > one and profile[t, cls] > zero:
        profile[t, cls] = np.nextafter(profile[t, cls], zero)
    msa[hit, t] = cls
  batch['msa'], batch['profile'] = msa, np.clip(profile, 0.0, 1.0)
  return batch
