"""OpenDDE 1.1.0 and 2.0.0 CPU input checks against the original featurisers."""

import hashlib
import json
import os
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from alphafold3.model import model_registry
from alphafold3.model.network import template_modules
from alphafold3.model.pipeline import model_features
from converters.opendde import RESTYPE_PERM
from dev.atomworks_matrix.check_jax import load, make_batch
from dev.oracles import opendde_upstream_runner as upstream
from dev.oracles import template_parity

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
def test_opendde_template_hit(root, model, tmp_path):
  job = load(root, model, 'template_hit')
  [source] = job.protein_chains[0].templates
  assert len(source.query_to_template_map) == 284
  prepared = model_features.prepare_input(job, model_registry.get(model))
  [hit] = prepared.protein_chains[0].templates
  # TemplateHitProcessor._align_query_to_hit_index_mapping with Kalign 4.0.1.
  expected = {i: i + (4 if 76 <= i < 175 else 3) for i in range(288) if i != 175}
  assert hit.query_to_template_map == expected
  assert len(source.query_to_template_map) == 284

  batch = make_batch(job, model)
  types = np.asarray(RESTYPE_PERM)[batch['template_aatype']]
  assert digest(types) == '7d6edeb9962edb9ef22768d0957f2f214b9f3c1e6dd185ad2f95dc1252717cb1'
  assert not batch['template_atom_mask'][1:].any()
  row = SimpleNamespace(**{key: batch['template_' + key][0]
                           for key in ('aatype', 'atom_positions', 'atom_mask')})
  config = SimpleNamespace(dgram_features=template_modules.DistogramFeaturesConfig())
  same_chain = batch['asym_id'][:, None] == batch['asym_id'][None, :]
  features = template_parity.our_features('opendde', config, row, same_chain)
  assert digest(features['dgram']) == 'd9f0dc7436ca9cbffb48bb806b7ef8343e2348790f59bb367fe89cdfcfaf2445'
  for key in ('pb_mask', 'bb_mask'):
    np.testing.assert_array_equal(np.flatnonzero(features[key]), sorted(expected))
  np.testing.assert_allclose(
      features['uvec'][[0, 10, 11, 200], [1, 20, 12, 142]],
      [[.9348753, -.34715346, .07410893], [.6600821, -.28092182, .6966882],
       [.9441479, .2689223, -.19043368], [.521925, .63778603, .5664127]], rtol=0, atol=2e-6)

  if os.environ.get(model.upper() + '_PYTHON'):
    with stock(model, json.loads(job.to_json()), tmp_path) as native:
      np.testing.assert_array_equal(types, native['feat.template_aatype'])
      np.testing.assert_array_equal(features['dgram'], native['feat.template_distogram'][0])
      for key, name in [('pb_mask', 'pseudo_beta_mask'), ('bb_mask', 'backbone_frame_mask')]:
        np.testing.assert_array_equal(np.outer(features[key], features[key]), native['feat.template_' + name][0])
      np.testing.assert_allclose(features['uvec'], native['feat.template_unit_vector'][0], rtol=0, atol=2e-6)


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('case,shape,sha', [
    ('1y26_msa', (84, 86), 'a6536994e88d31e0a51101688378f65d6c1aedba679cf7d3ebf6a7482801a1bd'),
    ('2w3o_msa', (1000, 130), 'bd34d4ee272aef0b14249e705759d7ee973c17011c6141e0d9858d31a87037bb'),
])
def test_opendde_msa(root, model, case, shape, sha, tmp_path):
  job = load(root, model, case)
  batch = make_batch(job, model)
  msa = np.asarray([*RESTYPE_PERM, 30])[batch['msa'][batch['msa_mask'].any(-1)]]
  assert msa.shape == shape
  assert digest(msa) == sha
  # The 2W3O fixture uses a custom CCD alias missing from the release cache.
  if case == '1y26_msa' and os.environ.get(model.upper() + '_PYTHON'):
    # Only compare MSA rows. Stock accepts covalent links, not coordination.
    payload = json.loads(job.to_json())
    payload['bondedAtomPairs'] = [
        pair for pair, kind in zip(payload['bondedAtomPairs'], payload.pop('bondedAtomTypes'), strict=True)
        if kind != 'metalc']
    payload.pop('bondedAtomOrders', None)
    with stock(model, payload, tmp_path) as native:
      np.testing.assert_array_equal(msa, native['feat.msa'])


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
