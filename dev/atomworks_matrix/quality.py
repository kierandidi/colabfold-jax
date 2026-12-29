"""Check predictions on the input atom set, independently of export order."""

from itertools import pairwise

import biotite.structure as struc
import numpy as np
from alphafold3.common.annotated_cif import _validate_reference_stereochemistry
from atomworks.io.utils.annotator import ensure_annotations
from atomworks.io.utils.bonds import filter_bonds_by_distance
from atomworks.io.utils.ccd import atom_array_from_ccd_code
from scipy.spatial import cKDTree
from dev.atomworks_matrix import cif_paths
from dev.atomworks_matrix.cif_paths import read_annotated_structure

# Public RFD4-Proteina crystallographic regression targets (Angstroms).
# AlphaFold 3 and OpenFold 3 / OpenBind, respectively. Keep these independent
# of observed scores. Other ports are evaluated against the AF3 targets.
STANDARD_AA = set('ALA ARG ASN ASP CYS GLU GLN GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split())
NUCLEIC_TARGETS = frozenset({'7psx', '1y26', '1y26_msa'})
RMSD = {
    '2w3o': (.25, .25), '2w3o_msa': (.30, .30),
    '1arx': (.60, .65), '1arx_custom_hem': (.60, .65),
    '7psx': (1.35, 1.50), '1y26': (.75, .45), '1y26_msa': (.65, .45),
}


def match_prediction(reference, path, *, observed=None):
  """Use the original chain and residue numbers, including non-contiguous crops."""
  sites = cif_paths.read_prediction(path)
  if 'pdbx_PDB_model_num' in sites:
    assert len(set(sites['pdbx_PDB_model_num'].as_array(int))) == 1
  ids = list(zip(sites['label_asym_id'].as_array(str), sites['auth_seq_id'].as_array(int),
                 sites['label_atom_id'].as_array(str), strict=True))
  assert len(set(ids)) == len(ids), 'Duplicate prediction atom identity'
  # Reconstructed side chains often supply atoms absent in the deposit.
  # A new residue or chain, however, changes the experiment.
  expected_residues = set(zip(reference.chain_id, reference.res_id, strict=True))
  unexpected = {key[:2] for key in ids} - expected_residues
  assert not unexpected, f'Unexpected prediction residue {min(unexpected)}'
  elements = sites['type_symbol'].as_array(str)
  components = sites['label_comp_id'].as_array(str) if 'label_comp_id' in sites else None
  if components is not None:
    # The same alias must identify a single component throughout a file.
    labels = {}
    for key, component in zip(ids, components, strict=True):
      assert labels.setdefault(key[:2], component) == component, (
          f'Inconsistent component labels for {key[:2]}')
    aliases = {}
  rows = {key: i for i, key in enumerate(ids)}
  # Biotite fills masked CIF numbers with zero by default. Native writers
  # retain an unpredicted OXT as a row with three missing coordinates.
  coords = np.stack([sites[f'Cartn_{axis}'].as_array(float, masked_value=np.nan)
                     for axis in 'xyz'], axis=-1)
  # The legacy CI writer emits three literal NaNs for an absent terminal
  # OXT. Accept this only under the same all-three-missing rule as CIF masks.
  assert not np.isinf(coords).any(), 'Infinite prediction coordinate'
  if observed is not None:
    # Preserve the complete inventory before restricting to the fixture. A
    # reconstructed atom can appear in only one arm even if both masks match.
    observed.update((*ids[i], elements[i].upper())
                    for i in np.flatnonzero(np.isfinite(coords).all(axis=1)))
  aligned = reference.copy()
  aligned.coord[:] = np.nan
  end = struc.get_chain_starts(reference, add_exclusive_stop=True)[1:] - 1
  residues = struc.get_all_residue_positions(reference)
  terminal = reference.is_protein & np.isin(residues, residues[end])
  for i, key in enumerate(zip(reference.chain_id, reference.res_id, reference.atom_name, strict=True)):
    row = rows.get(key)
    if row is None or not np.isfinite(coords[row]).all():
      absent = row is None or np.isnan(coords[row]).all()
      assert absent and terminal[i] and key[2] == 'OXT', f'Missing prediction atom {key}'
      continue
    assert elements[row].upper() == reference.element[i].upper(), key
    if components is not None:
      # The annotated exporter gives custom CCD components local L:n names.
      component = components[row]
      alias = component.startswith('L:') and component[2:].isdigit()
      if alias:
        assert aliases.setdefault(component, reference.res_name[i]) == reference.res_name[i], (
            f'Reused component alias {component} at {key}')
      else:
        assert component == reference.res_name[i], f'Wrong prediction component at {key}'
    aligned.coord[i] = coords[row]
  return aligned


def multi_atom(atoms):
  lengths = np.diff(struc.get_residue_starts(atoms, add_exclusive_stop=True))
  return np.repeat(lengths > 1, lengths)


def double_bond_side(coords, min_cosine=0.5):
  """Return the relative side, or zero for a collapsed or ambiguous bond."""
  a, b, c, d = coords
  axis = c - b
  length = np.linalg.norm(axis)
  if not length >= 1e-6:
    return 0
  normals = np.cross([a - b, d - c], axis / length)
  norms = np.linalg.norm(normals, axis=1)
  if not np.all(norms >= 1e-6):
    return 0
  cosine = np.dot(*normals) / np.prod(norms)
  return np.sign(cosine) if abs(cosine) >= min_cosine else 0


def retinal_stereo_errors(reference, predicted):
  # Compare the polyene and the Schiff base in the same named-atom frame.
  chain = [f'C{i}' for i in range(6, 16)] + ['NZ', 'CE']
  positions = []
  for atom in chain:
    mask = reference.atom_name == atom
    mask &= reference.res_name == ('LYS' if atom in ('NZ', 'CE') else 'RET')
    index, = np.flatnonzero(mask)
    positions.append(index)
  errors = 0
  for i in range(0, 10, 2):
    group = positions[i:i + 4]
    # Public RFD4's double-bond criterion rejects nearly orthogonal
    # substituents. The extra imine check tests relative side only.
    minimum = 0.5 if i < 8 else 0.
    expected = double_bond_side(reference.coord[group], minimum)
    observed = double_bond_side(predicted.coord[group], minimum)
    errors += int(expected * observed != 1)
  return errors


def ihp_inversions(reference, predicted):
  """Check 5W40's inositol substituents against the deposited atom names."""
  # The CCD stereo labels alone do not check the face of each substituent.
  ids = {name: i for i, name in enumerate(reference.atom_name) if reference.res_name[i] == 'IHP'}
  ring = [ids[f'C{i}'] for i in range(1, 7)]
  oxygen = [ids[f'O1{i}'] for i in range(1, 7)]

  def volumes(atoms):
    c = atoms.coord[ring]
    vectors = [np.roll(c, 1, axis=0) - c, np.roll(c, -1, axis=0) - c, atoms.coord[oxygen] - c]
    return np.linalg.det(np.stack(vectors, axis=1))

  return int(np.count_nonzero(~(volumes(reference) * volumes(predicted) > 0)))


def geometry(atoms):
  bonds = atoms.bonds.as_array()
  i, j, order = bonds.T
  distances = np.linalg.norm(atoms.coord[i] - atoms.coord[j], axis=-1)
  sulfur = (atoms.element[i] == 'S') & (atoms.element[j] == 'S') & (order == struc.BondType.SINGLE)
  bad_sulfur = sulfur & ((distances < 1.8) | (distances > 2.25))
  residues = struc.get_all_residue_positions(atoms)
  peptide = (atoms.is_protein[i] & atoms.is_protein[j] & (residues[i] != residues[j])
             & (np.sort(atoms.atom_name[bonds[:, :2]], axis=1) == ['C', 'N']).all(axis=1))
  # Use the input graph. Re-inferring bonds from a prediction would silently
  # drop the very long bonds under test.
  filtered = filter_bonds_by_distance(atoms.copy(), policy='filter')
  stretched = len(bonds) - len(filtered.bonds.as_array())
  bonded = {tuple(sorted((a, b))) for a, b in zip(i, j, strict=True)}
  keep = multi_atom(atoms)
  clashes = [(a, b) for a, b in cKDTree(atoms.coord).query_pairs(1.5)
             if keep[a] and keep[b] and (a, b) not in bonded
             and np.linalg.norm(atoms.coord[a] - atoms.coord[b]) < 1.5]
  # L-amino acid backbone handedness is independent of side-chain atom names.
  inverted = 0
  inconsistent = 0
  for residue in struc.residue_iter(atoms):
    code = residue.res_name[0]
    if code not in STANDARD_AA:
      # The L: aliases are authored fragments with no catalog identity.
      if not code.startswith('L:'):
        template = atom_array_from_ccd_code(code)
        try:
          _validate_reference_stereochemistry(residue, template)
        except ValueError:
          inconsistent += 1
      continue
    pos = dict(zip(residue.atom_name, residue.coord, strict=True))
    if {'N', 'CA', 'C', 'CB'} <= pos.keys():
      frame = np.stack([pos[key] - pos['CA'] for key in ('N', 'C', 'CB')])
      inverted += int(np.linalg.det(frame) <= 0)
  return dict(clashing_pairs=len(clashes), unreasonable_bonds=stretched,
              bad_disulfides=int(bad_sulfur.sum()), inverted_ca=inverted,
              inconsistent_ccd_stereo=inconsistent,
              max_peptide=float(distances[peptide].max(initial=0)))


def fit(reference, predicted, align):
  assert align.any()
  transform = struc.superimpose(reference[align], predicted[align])
  return transform.apply(predicted).coord


def symmetry_groups(reference):
  # Swap equivalent labels as a group (both aromatic ring pairs together).
  equivalents = {
      'ASP': [('OD1', 'OD2')], 'GLU': [('OE1', 'OE2')], 'ARG': [('NH1', 'NH2')],
      'VAL': [('CG1', 'CG2')], 'LEU': [('CD1', 'CD2')],
      'PHE': [('CD1', 'CD2'), ('CE1', 'CE2')], 'TYR': [('CD1', 'CD2'), ('CE1', 'CE2')],
  }
  starts = struc.get_residue_starts(reference, add_exclusive_stop=True)
  for i, j in pairwise(starts):
    pairs = ([('OP1', 'OP2')] if reference.is_nucleic_acid[i]
             else equivalents.get(reference.res_name[i], []))
    names = {reference.atom_name[k]: k for k in range(i, j)}
    if pairs and all(a in names and b in names for a, b in pairs):
      yield np.array([(names[a], names[b]) for a, b in pairs]).ravel()


def accuracy(name, reference, predicted):
  ca = reference.is_protein & (reference.atom_name == 'CA')
  align = reference.is_nucleic_acid if name in NUCLEIC_TARGETS else ca
  measure = multi_atom(reference) if name.startswith('1arx') else align
  aligned = fit(reference, predicted, align)
  relabeled = predicted.copy()
  for group in symmetry_groups(reference):
    reverse = group.reshape(-1, 2)[:, ::-1].ravel()
    target = reference.coord[group]
    if np.linalg.norm(aligned[reverse] - target) < np.linalg.norm(aligned[group] - target):
      relabeled.coord[group] = predicted.coord[reverse]
  aligned = fit(reference, relabeled, align)
  errors = np.sum((reference.coord - aligned)**2, axis=1)
  metrics = {'rmsd': float(np.sqrt(errors[measure].mean()))}
  if name == '1arx':
    metrics['glycan_rmsd'] = float(np.sqrt(errors[reference.res_name == 'NAG'].mean()))
    heme = reference.res_name == 'HEM'
    deviations = []
    for iron in np.flatnonzero(heme & (reference.atom_name == 'FE')):
      mask = heme & (reference.chain_id == reference.chain_id[iron])
      mask &= reference.res_id == reference.res_id[iron]
      mask &= np.isin(reference.atom_name, ['NA', 'NB', 'NC', 'ND'])
      assert mask.sum() == 4
      a, b = (np.linalg.norm(x[mask] - x[iron], axis=1) for x in (aligned, reference.coord))
      deviations.extend(abs(a - b))
    metrics['iron_nitrogen_error'] = float(max(deviations))
  return metrics


def measure(source, prediction, model):
  """Return all scored values and failed bounds. Invalid atom maps still raise."""
  if source.samefile(prediction) or (
      source.stat().st_size == prediction.stat().st_size
      and source.read_bytes() == prediction.read_bytes()
  ):
    raise ValueError(f'{source.stem} uses the fixture itself as the prediction')
  name = cif_paths.case_name(source)
  reference = read_annotated_structure(source).atom_array
  ensure_annotations(reference, 'is_polymer', 'is_protein', 'is_nucleic_acid')
  predicted = match_prediction(reference, prediction)
  if np.array_equal(predicted.coord, reference.coord, equal_nan=True):
    raise ValueError(f'{name} repeats the fixture coordinates after atom matching')
  present = np.isfinite(predicted.coord).all(axis=1)
  metrics = geometry(predicted[present])
  if name == '5w40':
    metrics['ihp_inversions'] = ihp_inversions(reference, predicted)
  if name in ('bonded_retinal', 'hydrated_retinal'):
    metrics['retinal_stereo_errors'] = retinal_stereo_errors(reference, predicted)
  failures = [k for k, v in metrics.items() if k != 'max_peptide' and v != 0]
  if not metrics['max_peptide'] < 2.0:
    failures.append('max_peptide')
  of3 = model in ('openfold3', 'openbind0')
  if name == 'cropped_2w3o':
    ensure_annotations(reference, 'is_protein_backbone')
    mask = reference.is_protein_backbone & (reference.chain_id == 'A')
    aligned = fit(reference, predicted, mask)
    delta = aligned[mask] - reference.coord[mask]
    metrics['crop_rmsd'] = float(np.sqrt(np.mean(np.sum(delta**2, axis=-1))))
    if not metrics['crop_rmsd'] < (1.8 if of3 else 1.5):
      failures.append('crop_rmsd')
  if name in RMSD:
    metrics.update(accuracy(name, reference, predicted))
    limits = {'rmsd': RMSD[name][int(of3)], 'glycan_rmsd': 1.1 if of3 else .60,
              'iron_nitrogen_error': .15}
    failures.extend(k for k, limit in limits.items() if k in metrics and not 0 <= metrics[k] < limit)
  return metrics, failures


def assess(source, prediction, model, record_property):
  metrics, failures = measure(source, prediction, model)
  for key, value in metrics.items():
    record_property(key, value)
  assert not failures, {key: metrics[key] for key in failures}


def heme_rmsds(source, builtin, custom):
  reference = read_annotated_structure(source).atom_array
  ensure_annotations(reference, 'is_protein')
  first = match_prediction(reference, builtin)
  second = match_prediction(reference, custom)
  ca = reference.is_protein & (reference.atom_name == 'CA')
  aligned = fit(first, second, ca)
  errors = np.sum((aligned - first.coord)**2, axis=-1)
  return float(np.sqrt(errors[ca].mean())), float(np.sqrt(errors[reference.res_name == 'HEM'].mean()))


def compare_heme(source, builtin, custom):
  protein, heme = heme_rmsds(source, builtin, custom)
  assert protein < .02
  assert heme < .03
