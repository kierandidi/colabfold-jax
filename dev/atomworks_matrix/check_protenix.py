"""Feature comparisons with Protenix v2.0.0 (24754214) and Mol-1 (bfc01fa)."""

import hashlib
import json
import os
from pathlib import Path
import subprocess

import haiku as hk
import jax.numpy as jnp
import numpy as np
import pytest
from alphafold3.model import model_registry
from alphafold3.model.network.template_modules import Protenix2TemplateEmbedding
from alphafold3.model.pipeline import model_features
from converters.openfold3 import _AF3_TO_OF3_MSA
from dev.atomworks_matrix.check_jax import load, make_batch
from dev.oracles import protenix_upstream_runner as upstream

MODELS = ('protenix1', 'protenix2', 'mol1')


def stock_python(model):
  return os.environ.get('MOL1_PYTHON' if model == 'mol1' else 'PROTENIX_PYTHON')


def stock(job, model, tmp_path):
  # The stock JSON field is covalent_bonds. A coordination contact remains
  # in the annotated structure and never becomes a covalent input feature.
  payload = json.loads(job.to_json())
  if kinds := payload.pop('bondedAtomTypes', None):
    payload['bondedAtomPairs'] = [edge for edge, kind in zip(payload['bondedAtomPairs'], kinds, strict=True)
                                  if kind != 'metalc']
    payload.pop('bondedAtomOrders', None)
  job_file = tmp_path / 'job.json'
  job_file.write_text(json.dumps(payload))
  vendor = 'mol1' if model == 'mol1' else 'protenix'
  runner = Path(upstream.__file__).with_name(f'{vendor}_upstream_runner.py')
  env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': os.environ[vendor.upper() + '_SOURCE']}
  subprocess.run([stock_python(model), runner, 'featurise', model, job_file,
                  tmp_path / 'native'], env=env, check=True)
  return np.load(tmp_path / 'native/layout.npz')


@hk.transform
def template_features(types, positions, mask, asym):
  return Protenix2TemplateEmbedding(None, None)._features(
      types, positions, mask, asym[:, None] == asym[None, :])


def digest(values):
  packed = np.asarray(values, np.uint8)
  np.testing.assert_array_equal(packed, values)
  return hashlib.sha256(packed.tobytes()).hexdigest()


@pytest.mark.parametrize('model', MODELS)
def test_protenix_template_hit(root, model, tmp_path):
  job = load(root, model, 'template_hit')
  [source] = job.protein_chains[0].templates
  assert len(source.query_to_template_map) == 284
  prepared = model_features.prepare_input(job, model_registry.get(model))
  [hit] = prepared.protein_chains[0].templates
  # TemplateHitProcessor._align_query_to_hit_index_mapping, Kalign CLI 4.0.1.
  expected = {i: i + (4 if 76 <= i < 175 else 3) for i in range(288) if i != 175}
  assert hit.query_to_template_map == expected
  assert len(source.query_to_template_map) == 284

  batch = make_batch(job, model)
  types = np.asarray(Protenix2TemplateEmbedding._AF3_TO_OF3)[batch['template_aatype']]
  assert digest(types) == '7d6edeb9962edb9ef22768d0957f2f214b9f3c1e6dd185ad2f95dc1252717cb1'
  assert not batch['template_atom_mask'][1:].any()
  inputs = [jnp.asarray(batch['template_' + key][0]) for key in ('aatype', 'atom_positions', 'atom_mask')]
  rows = np.asarray(template_features.apply({}, None, *inputs, jnp.asarray(batch['asym_id'])))
  assert rows.shape == (291, 291, 108)
  assert digest(rows[..., :39]) == 'd9f0dc7436ca9cbffb48bb806b7ef8343e2348790f59bb367fe89cdfcfaf2445'
  present = np.isin(np.arange(291), list(expected))
  for column in (39, 107):
    np.testing.assert_array_equal(rows[..., column], present[:, None] & present[None, :])
  one_hot = np.eye(32)[types[0]]
  np.testing.assert_array_equal(rows[..., 40:72], np.broadcast_to(one_hot[None], (291, 291, 32)))
  np.testing.assert_array_equal(rows[..., 72:104], np.broadcast_to(one_hot[:, None], (291, 291, 32)))
  np.testing.assert_allclose(
      rows[[0, 10, 200], [1, 20, 142], 104:107],
      [[.9348753, -.34715346, .07410893], [.6600821, -.28092182, .6966882],
       [.521925, .63778603, .5664127]], rtol=0, atol=2e-6)

  if stock_python(model):
    with stock(job, model, tmp_path) as native:
      np.testing.assert_array_equal(types, native['feat.template_aatype'])
      np.testing.assert_array_equal(rows[..., :39], native['feat.template_distogram'][0])
      np.testing.assert_array_equal(rows[..., 39], native['feat.template_pseudo_beta_mask'][0])
      np.testing.assert_array_equal(rows[..., 107], native['feat.template_backbone_frame_mask'][0])
      np.testing.assert_allclose(rows[..., 104:107], native['feat.template_unit_vector'][0], rtol=0, atol=2e-6)


# FeatureAssemblyLine with use_msa enabled. The monomer and homomer each
# keep two queries. The heteromer runs cleanup_unpaired_features.
MSAS = {
    'linear_protein': (2, '6415d51ba7a4f753605c86dc22b060a623d770bdd729f8a99def8a8c691c007d'),
    'linear_protein_dimer': (2, '0c4ac218a50fa27af116948cdc3109d5e8c7fe91d2eb11d6d29d6da1b7c7b1e3'),
    '2w3o_single_sequence': (1, 'd4b9ffe8cc18eda63858b6a66133f99be32b3c6f71ad5f73833e3648737a9bfd'),
    '2w3o_msa': (1000, 'bd34d4ee272aef0b14249e705759d7ee973c17011c6141e0d9858d31a87037bb'),
    '1y26_msa': (84, 'a6536994e88d31e0a51101688378f65d6c1aedba679cf7d3ebf6a7482801a1bd'),
}


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('case', MSAS)
def test_protenix_msa(root, model, case, tmp_path):
  job = load(root, model, case)
  batch = make_batch(job, model)
  depth, sha = MSAS[case]
  live = np.asarray(batch['msa_mask']).any(-1)
  assert int(live.sum()) == depth
  msa = _AF3_TO_OF3_MSA[batch['msa'][live]]
  assert digest(msa) == sha
  # The two 2W3O inputs require a custom CCD alias outside the stock cache.
  if stock_python(model) and not case.startswith('2w3o'):
    with stock(job, model, tmp_path) as native:
      np.testing.assert_array_equal(msa, native['feat.msa'])


@pytest.mark.parametrize('model', MODELS)
def test_protenix_crop(root, model):
  # Both stock parsers accept the retained sequences, but infer a peptide
  # bond across each of A's five gaps. Verify the stock token count and
  # query row, then check the gaps and direct targets against the fixture.
  job = load(root, model, 'cropped_2w3o')
  prepared = model_features.prepare_input(job, model_registry.get(model))
  for src, dst in zip(job.protein_chains, prepared.protein_chains, strict=True):
    [target] = dst.templates
    assert target is src.templates[0] and target.coordinate_target
  batch = make_batch(job, model)
  assert int(batch['seq_mask'].sum()) == 83
  live = batch['msa_mask'].any(-1)
  assert int(live.sum()) == 1
  msa = _AF3_TO_OF3_MSA[batch['msa'][live]]
  assert digest(msa) == '3cf69e83edb53f906306f754b29451780ab9a42d1db419877a815d4bfb3f9636'
  retained = np.r_[15:19, 36:40, 42:57, 67:84, 88:91, 95:108]
  np.testing.assert_array_equal(batch['model_residue_index'][:56], retained - 14)


def test_protenix_copies(root, tmp_path):
  job = load(root, 'protenix1', 'linear_protein_dimer')
  [converted] = upstream._protenix_json(json.loads(job.to_json()), str(tmp_path))
  links = converted['covalent_bonds']
  assert len(links) == 38
  assert {(link['copy1'], link['copy2']) for link in links} == {(1, 1), (2, 2)}
  for copy in (1, 2):
    assert sorted(link['position1'] for link in links if link['copy1'] == copy) == list(range(1, 20))


@pytest.mark.parametrize('model', MODELS)
def test_protenix_free_trp(root, model):
  # Native SampleDictToFeatures keeps all 15 heavy atoms on a single TRP
  # token. FeatureAssemblyLine still receives a ligand on chain F.
  batch = make_batch(load(root, model, '6wtf'), model)
  layout = batch['token_atoms_layout'].item()
  tokens, slots = np.nonzero((layout.chain_id == 'F') & batch['ref_mask'])
  assert int(batch['seq_mask'].sum()) == 669
  assert len(tokens) == 15 and 'OXT' in layout.atom_name[tokens, slots]
  token, = np.unique(tokens)
  assert batch['aatype'][token] == 17
  live = batch['msa_mask'].any(-1)
  np.testing.assert_array_equal(batch['msa'][live, token], [20, 20])
  assert batch['profile'][token, 20] == 1
