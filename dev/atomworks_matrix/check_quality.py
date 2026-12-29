"""Weight-free positive and negative controls for the prediction checks."""

import numpy as np
import pytest
from biotite.structure.io.pdbx import CIFFile
from dev.atomworks_matrix import quality


def score(source, prediction):
  metrics = {}
  quality.assess(source, prediction, 'alphafold3', metrics.__setitem__)
  return metrics


@pytest.mark.parametrize('name', [
    '1arx', '1arx_custom_hem', '2w3o', '2w3o_msa', '1y26', '1y26_msa', '7psx',
    'cropped_2w3o', 'bonded_retinal', 'hydrated_retinal', 'internal_backbone', 'mse_template',
])
def test_rigid_body_and_atom_order(root, tmp_path, name):
  source = root / f'{name}.cif'
  data = CIFFile.read(source)
  sites = data.block['atom_site']
  x, y, z = (sites[f'Cartn_{k}'].as_array(float) for k in 'xyz')
  sites['Cartn_x'], sites['Cartn_y'], sites['Cartn_z'] = -y + 6, x - 27, z + 8
  for field in list(sites):
    sites[field] = sites[field].as_array(str)[::-1]
  moved = tmp_path / 'result.cif'
  data.write(moved)
  metrics = score(source, moved)
  if name in quality.RMSD:
    assert metrics['rmsd'] < 1e-4


@pytest.mark.parametrize('fault,pattern', [
    ('duplicate', 'Duplicate'), ('missing', 'Missing'), ('mirror', 'inverted_ca'),
    ('clash', 'clashing_pairs'), ('sulfur', 'bad_disulfides'),
])
def test_reject_damaged_output(root, tmp_path, fault, pattern):
  source = root / 'crambin.cif'
  data = CIFFile.read(source)
  sites = data.block['atom_site']
  if fault in ('duplicate', 'missing'):
    ids = sites['label_atom_id'].as_array(str)
    ids[0] = ids[1] if fault == 'duplicate' else 'XX'
    sites['label_atom_id'] = ids
  else:
    for key in ('Cartn_x', 'Cartn_y', 'Cartn_z'):
      values = sites[key].as_array(float)
      if fault == 'mirror' and key == 'Cartn_x':
        values *= -1
      if fault == 'clash':
        values[0] = values[-4]
      if fault == 'sulfur':
        sulfur = np.flatnonzero(sites['label_atom_id'].as_array(str) == 'SG')[0]
        values[sulfur] += 20
      sites[key] = values
  path = tmp_path / 'damaged.cif'
  data.write(path)
  with pytest.raises(AssertionError, match=pattern):
    score(source, path)


def test_heme_alias(root):
  builtin = root / '1arx.cif'
  quality.compare_heme(builtin, builtin, root / '1arx_custom_hem.cif')


@pytest.mark.parametrize('marker', ['?', '.', 'nan'])
@pytest.mark.parametrize('atom,axes,allowed', [
    ('OXT', 'xyz', True), ('OXT', 'x', False), ('CA', 'xyz', False),
])
def test_masked_coordinates(root, tmp_path, marker, atom, axes, allowed):
  """Native output keeps the row for a terminal oxygen with no prediction."""
  source = root / 'linear_protein.cif'
  data = CIFFile.read(source)
  sites = data.block['atom_site']
  target = np.flatnonzero(sites['label_atom_id'].as_array(str) == atom)[-1]
  for axis in axes:
    field = f'Cartn_{axis}'
    values = sites[field].as_array(str)
    values[target] = marker
    sites[field] = values
  path = tmp_path / 'masked.cif'
  data.write(path)
  if allowed:
    assert score(source, path)['unreasonable_bonds'] == 0
  else:
    with pytest.raises(AssertionError, match='Missing prediction atom'):
      score(source, path)


def test_real_origin_is_scored(root, tmp_path):
  source = root / 'linear_protein.cif'
  data = CIFFile.read(source)
  sites = data.block['atom_site']
  terminal = sites['label_atom_id'].as_array(str) == 'OXT'
  for axis in 'xyz':
    field = f'Cartn_{axis}'
    values = sites[field].as_array(float)
    values[terminal] = 0
    sites[field] = values
  path = tmp_path / 'origin.cif'
  data.write(path)
  with pytest.raises(AssertionError, match='unreasonable_bonds'):
    score(source, path)


def test_ihp_ring_handedness(root):
  reference = quality.read_annotated_structure(root / '5w40.cif').atom_array
  assert quality.ihp_inversions(reference, reference) == 0
  for i in range(1, 7):
    # Reflect one substituent through its bonded carbon.
    changed = reference.copy()
    ligand = reference.res_name == 'IHP'
    oxygen = ligand & (reference.atom_name == f'O1{i}')
    center = ligand & (reference.atom_name == f'C{i}')
    assert oxygen.sum() == center.sum() == 1
    changed.coord[oxygen] = 2 * reference.coord[center] - reference.coord[oxygen]
    assert quality.ihp_inversions(reference, changed) == 1


@pytest.mark.parametrize('degrees,side', [
    (0, 1), (59, 1), (61, 0), (89, 0), (91, 0), (119, 0), (121, -1), (180, -1),
])
def test_double_bond_side(degrees, side):
  angle = np.deg2rad(degrees)
  frame = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, np.cos(angle), np.sin(angle)]])
  assert quality.double_bond_side(frame) == side
  assert quality.double_bond_side(frame[::-1]) == side
  frame[0] = frame[1]
  assert quality.double_bond_side(frame) == 0


@pytest.mark.parametrize('mode', ['symlink', 'copy'])
def test_reject_input_as_output(root, tmp_path, mode):
  source = root / 'linear_protein.cif'
  prediction = tmp_path / 'result.cif'
  if mode == 'symlink':
    prediction.symlink_to(source.resolve())
  else:
    prediction.write_bytes(source.read_bytes())
  with pytest.raises(ValueError, match='fixture'):
    score(source, prediction)


def test_reject_dimer_as_monomer(root):
  with pytest.raises(AssertionError, match='Unexpected prediction residue'):
    score(root / 'linear_protein.cif', root / 'linear_protein_dimer.cif')


@pytest.mark.parametrize('fault', ['component', 'infinite_terminal'])
def test_reject_invalid_identity_and_coordinates(root, tmp_path, fault):
  source = root / 'linear_protein.cif'
  data = CIFFile.read(source)
  sites = data.block['atom_site']
  if fault == 'component':
    residues = sites['label_comp_id'].as_array(str)
    residues[0] = 'UNK'
    sites['label_comp_id'] = residues
  else:
    terminal = sites['label_atom_id'].as_array(str) == 'OXT'
    assert terminal.any()
    for axis in 'xyz':
      values = sites[f'Cartn_{axis}'].as_array(str)
      values[terminal] = 'inf'
      sites[f'Cartn_{axis}'] = values
  path = tmp_path / 'result.cif'
  data.write(path)
  with pytest.raises(AssertionError, match='component|coordinate|Missing prediction atom'):
    score(source, path)


def test_reject_reformatted_input_as_output(root, tmp_path):
  source = root / 'linear_protein.cif'
  data = CIFFile.read(source)
  sites = data.block['atom_site']
  for field in list(sites):
    sites[field] = sites[field].as_array(str)[::-1]
  prediction = tmp_path / 'prepared_input.cif'
  data.write(prediction)
  assert source.read_bytes() != prediction.read_bytes()
  with pytest.raises(ValueError, match='fixture coordinates'):
    score(source, prediction)
