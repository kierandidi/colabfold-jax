"""Opt-in CPU comparison with the original AlphaFold 3 v3.0.4 feature pipeline."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
import rdkit
from alphafold3.common import folding_input
from alphafold3.constants import decoded_ccd
from alphafold3.data import featurisation
from alphafold3.model.components import utils
from biotite.structure.io.pdbx import CIFFile
from dev.atomworks_matrix import cases
from dev.atomworks_matrix.check_jax import load, make_batch, xyz

RUNNER = Path(__file__).resolve().parents[1] / 'oracles' / 'af3_upstream_runner.py'


@pytest.fixture(scope='module')
def upstream():
  # Both checkouts use the same import name. Verify which one the isolated
  # interpreter loads before comparing its outputs, including the RDKit seed.
  python = os.environ['AF3_UPSTREAM_PY']
  probe = subprocess.check_output([
      python, '-I', '-c',
      'import rdkit; from alphafold3.common import folding_input; '
      'print(rdkit.__version__); print(folding_input.__file__)',
  ], text=True)
  version, path = probe.strip().splitlines()[-2:]
  assert not Path(path).samefile(folding_input.__file__)
  assert version == rdkit.__version__, 'Match RDKit releases for reproducible ref_pos'
  return python


@pytest.mark.parametrize('name', cases.CASES)
def test_af3_upstream_features(root, tmp_path, upstream, name):
  annotated = load(root, 'alphafold3', name)
  raw = json.loads(annotated.to_json())
  # Upstream JSON represents endpoints, with no bond orders. Keep every
  # endpoint and never reinterpret a coordination link as a covalent bond.
  orders = raw.pop('bondedAtomOrders')
  assert len(orders) == len(raw['bondedAtomPairs']) == cases.CASES[name][1]
  source = tmp_path / 'input.json'
  output = tmp_path / 'upstream.npz'
  source.write_text(json.dumps(raw))
  result = subprocess.run(
      [upstream, '-I', str(RUNNER), 'featurise', str(source), str(output)],
      capture_output=True, text=True, env=dict(os.environ, JAX_PLATFORMS='cpu',
                                              CUDA_VISIBLE_DEVICES=''))
  if name in cases.METALS:
    assert 'metalc' in raw['bondedAtomTypes']
    assert result.returncode and 'Unexpected JSON keys in: bondedAtomTypes' in result.stderr
    return
  if name in {'5ocm', '7psx'}:
    assert result.returncode and 'Component MG in the user-defined CCD is missing' in result.stderr
    assert '_chem_comp_bond.atom_id_1' in result.stderr
    return
  assert result.returncode == 0, result.stderr
  inp = folding_input.Input.from_json(source.read_text())
  actual = featurisation.featurise_input(
      fold_input=inp, ccd=decoded_ccd.get_ccd(user_ccd=inp.user_ccd), buckets=None)[0]
  with np.load(output) as expected:
    assert len(expected.files) == 59
    for key in expected.files:
      if key == 'template_atom_positions' and name == 'mse_template':
        # Upstream caches by sequence alone. The two equal sequences have
        # separate template coordinates. Check both against the input sites.
        before, after = np.split(expected[key], 2, axis=1)
        np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(actual[key][:, :70], before)
        sites = CIFFile.read(root / f'{name}.cif').block['atom_site']
        ca = xyz(sites)[sites['label_atom_id'].as_array(str) == 'CA']
        np.testing.assert_array_equal(actual[key][0, :, 1], ca.astype(np.float32))
        assert not np.array_equal(actual[key][:, 70:], after)
      else:
        np.testing.assert_array_equal(actual[key], expected[key], strict=True, err_msg=key)

  if name == 'cropped_2w3o':
    # Plain JSON loses crop gaps. Compare template expansion in the actual
    # annotated path and check the positions consumed by the network separately.
    batch = utils.remove_invalidly_typed_feats(make_batch(annotated, 'alphafold3'))
    for key in ('template_aatype', 'template_atom_positions', 'template_atom_mask',
                'token_index', 'asym_id', 'sym_id', 'entity_id'):
      np.testing.assert_array_equal(batch[key], actual[key], strict=True, err_msg=key)
    sites = CIFFile.read(root / f'{name}.cif').block['atom_site']
    ca = sites['label_atom_id'].as_array(str) == 'CA'
    target = ca & (sites['label_asym_id'].as_array(str) == 'A')
    ids = sites['auth_seq_id'].as_array(int)[target]
    np.testing.assert_array_equal(batch['residue_index'][:56], ids - ids[0] + 1)
    np.testing.assert_array_equal(batch['residue_index'][56:],
                                  np.repeat(np.arange(1, 9), [1, 1, 1, 10, 11, 1, 1, 1]))
    key = 'tokens_to_ligand_ligand_bonds:gather_'
    get_edges = lambda b: set(map(tuple, b[key + 'idxs'][b[key + 'mask'].all(axis=1)]))
    assert len(get_edges(actual)) == 19
    assert get_edges(batch) == get_edges(actual) | {(58, 59), (63, 69), (78, 80)}
