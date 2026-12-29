"""OpenDDE 1.1.0 and 2.0.0 CPU input checks against the original featurisers."""

import hashlib
import json
import os
import subprocess

import numpy as np
import pytest
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features
from converters.opendde import RESTYPE_PERM
from dev.atomworks_matrix.check_jax import load, make_batch
from dev.oracles import opendde_upstream_runner as upstream

MODELS = ('opendde', 'opendde_v2')


def digest(x, dtype=np.uint8):
  values = np.asarray(x, dtype=dtype)
  np.testing.assert_array_equal(values, x)
  return hashlib.sha256(values.tobytes()).hexdigest()


def stock(model, payload, tmp_path):
  env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': os.environ[model.upper() + '_SOURCE']}
  job = tmp_path / 'job.json'
  job.write_text(json.dumps(payload))
  out = tmp_path / 'native'
  subprocess.run([os.environ[model.upper() + '_PYTHON'], upstream.__file__, 'featurise',
                  model, job, out], env=env, check=True)
  return np.load(out / 'layout.npz')


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('case,shape,sha', [
    ('2w3o_msa', (1000, 130), 'bd34d4ee272aef0b14249e705759d7ee973c17011c6141e0d9858d31a87037bb'),
])
def test_opendde_msa(root, model, case, shape, sha):
  job = load(root, model, case)
  batch = make_batch(job, model)
  msa = np.asarray([*RESTYPE_PERM, 30])[batch['msa'][batch['msa_mask'].any(-1)]]
  assert msa.shape == shape
  assert digest(msa) == sha


def test_opendde_dimer_copies(root, tmp_path):
  job = load(root, 'opendde', 'linear_protein_dimer')
  [converted] = upstream._opendde_json(json.loads(job.to_json()))
  links = converted['covalent_bonds']
  assert len(links) == 38
  assert {(link['copy1'], link['copy2']) for link in links} == {(1, 1), (2, 2)}
  if os.environ.get('OPENDDE_PYTHON'):
    batch = make_batch(job, 'opendde')
    with stock('opendde', json.loads(job.to_json()), tmp_path) as native:
      for key in ('parent_residue_idx', 'subtoken_role_id', 'twin_token_idx'):
        np.testing.assert_array_equal(batch['structbook/' + key][:74], native['feat.' + key])


def test_opendde_crop(root):
  # OpenDDE's JSON has no coordinate-target or crop flags. Compare its
  # structural expansion of the retained sequences, then check that the port
  # keeps the input's two targets and gapped model indices on the expanded axis.
  job = load(root, 'opendde', 'cropped_2w3o')
  prepared = model_features.prepare_input(job, model_registry.get('opendde'))
  for src, dst in zip(job.protein_chains, prepared.protein_chains, strict=True):
    assert dst.templates[0] is src.templates[0] and dst.templates[0].coordinate_target
  batch = make_batch(job, 'opendde')
  n = int(batch['structbook/n_struct'])
  assert n == 138
  parent = batch['structbook/parent_residue_idx'][:n]
  role = batch['structbook/subtoken_role_id'][:n]
  assert digest(parent, '<i4') == '259ce312e366966792c3010a5cf5626988e1c50796feb3c0d373e0d066f0c05f'
  assert digest(role, '<i4') == 'fc575143226ddab36e93950c87e2c9b2671f72efef9db88d9b4277970760c5cf'
  np.testing.assert_array_equal(batch['model_residue_index'][:5], [1, 2, 3, 4, 22])
  np.testing.assert_array_equal(batch['struct/model_residue_index'][:n], batch['model_residue_index'][parent])
