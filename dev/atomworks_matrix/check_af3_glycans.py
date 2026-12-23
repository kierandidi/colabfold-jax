"""AF3 keeps the authored glycan O1 inventory after expanding ligand tokens."""

import numpy as np
import pytest
from biotite.structure.io.pdbx import CIFFile
from dev.atomworks_matrix.check_jax import load, make_batch


@pytest.mark.parametrize('name', ['1ivo', '4ndz'])
def test_af3_annotated_glycan_oxygen(root, name):
  model = 'alphafold3'
  sites = CIFFile.read(root / f'{name}.cif').block['atom_site']
  selected = sites['label_atom_id'].as_array(str) == 'O1'
  expected = set(zip(sites['label_asym_id'].as_array(str)[selected],
                     sites['auth_seq_id'].as_array(int)[selected], strict=True))
  assert expected == ({('H', 1), ('J', 1)} if name == '4ndz' else set())

  batch = make_batch(load(root, model, name), model)
  layout = batch['token_atoms_layout'].item()
  active = batch['pred_dense_atom_mask'] & (layout.atom_name == 'O1')
  assert np.count_nonzero(active) == len(expected)
  assert set(zip(layout.chain_id[active], layout.res_id[active], strict=True)) == expected
  assert len(batch['aatype']) == (1927 if name == '4ndz' else 1255)


@pytest.mark.parametrize('name', ['1ivo', '4ndz'])
def test_af3_json_preserves_upstream_glycan_policy(root, name):
  from alphafold3.common import folding_input

  model = 'alphafold3'
  request = folding_input.Input.from_json(load(root, model, name).to_json())
  assert not request.bonds_are_topology
  batch = make_batch(request, model)
  layout = batch['token_atoms_layout'].item()
  active = batch['pred_dense_atom_mask'] & (layout.atom_name == 'O1')
  assert np.count_nonzero(active) == (0 if name == '4ndz' else 9)
  assert len(batch['aatype']) == (1925 if name == '4ndz' else 1264)
