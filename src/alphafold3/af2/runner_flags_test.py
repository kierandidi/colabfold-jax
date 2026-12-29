"""Regression tests for AF2_MLM="0" parsing, negative recycle validation, and monomer cluster assignment."""
from __future__ import annotations

import os
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alphafold3.af2 import features as af2_features
from alphafold3.af2 import inference as af2_inference
from alphafold3.af2.model import msa as af2_msa
from alphafold3.af2.runner import AF2Runner
from alphafold3.af2.runner import make_config


def test_negative_recycles_rejected_by_make_config_and_runner():
  with pytest.raises(ValueError, match='num_recycle'):
    make_config('alphafold2_ptm', num_recycle=-1)

  with pytest.raises(ValueError, match='num_recycles'):
    af2_inference.AF2ModelRunner(
        spec=None, device=None, model_dir='/nonexistent', num_recycles=-1
    )


@pytest.mark.parametrize('env_val', ['0', 'false', 'False', 'no', 'off', ''])
def test_af2_mlm_env_false_values_disable_mlm(monkeypatch, env_val):
  monkeypatch.setenv('AF2_MLM', env_val)
  captured = {}

  def _fake_make_msa_feats(inputs, key, **kwargs):
    captured.update(kwargs)
    return inputs

  runner = object.__new__(AF2Runner)
  runner.num_seq = 1
  runner.model_type = 'alphafold2_ptm'
  runner.use_msa_pipeline = True
  runner.num_msa = 4
  runner.num_extra_msa = 4
  runner.use_mlm = True
  runner.use_cluster_profile = False
  runner.recycle_remat = False
  runner.shuffle_first = False
  runner.seq_fixed = None
  runner.wt_aatype = None
  runner.copies = 1
  runner.default_pssm_hard = False
  runner._position_scale = 10.0
  runner._opm_first = 0.0
  runner.use_dgram = False
  runner.cfg = make_config('alphafold2_ptm', num_recycle=0)
  runner._runner = mock.Mock(apply=lambda mp, key, inp: {'ok': True})
  runner.model_params = [{}]

  inputs = af2_features.blank_features(3, N=1, T=1, eN=1)
  inputs['opt'] = {'weights': {}, 'alpha': 1.0, 'temp': 1.0, 'soft': 0.0, 'hard': 0.0}
  seq = {'seq': jnp.eye(20, dtype=jnp.float32)[:3][None]}
  with mock.patch('alphafold3.af2.model.msa.make_msa_feats', side_effect=_fake_make_msa_feats):
    runner.apply(seq, inputs, jax.random.PRNGKey(0))

  assert captured['use_mlm'] is False
  assert captured['is_multimer'] is False


def test_nearest_neighbor_clusters_monomer_uses_hard_argmax():
  # Two identical sampled MSA rows (ties on agreement=3):
  # multimer uses softmax (0.5 / 0.5 split), monomer uses hard argmax (1.0 / 0.0).
  batch = {
      'msa': jax.nn.one_hot(jnp.zeros((2, 3), dtype=jnp.int32), 23, dtype=jnp.float32),
      'msa_mask': jnp.ones((2, 3), dtype=jnp.float32),
      'deletion_matrix': jnp.zeros((2, 3), dtype=jnp.float32),
      'extra_msa': jax.nn.one_hot(jnp.zeros((1, 3), dtype=jnp.int32), 23, dtype=jnp.float32),
      'extra_msa_mask': jnp.ones((1, 3), dtype=jnp.float32),
      'extra_deletion_matrix': jnp.array([[2.0, 0.0, 0.0]], dtype=jnp.float32),
  }
  b_mono = dict(batch)
  af2_msa.nearest_neighbor_clusters(b_mono, is_multimer=False)
  # Extra row assigned entirely to cluster 0 (count=2, del_mean=1.0), cluster 1 gets count=1 (del_mean=0.0).
  np.testing.assert_allclose(np.asarray(b_mono['cluster_deletion_mean'][0, 0]), 1.0, atol=1e-5)
  np.testing.assert_allclose(np.asarray(b_mono['cluster_deletion_mean'][1, 0]), 0.0, atol=1e-5)
  # Multimer path keeps the soft tie split (equal weight on both tied clusters).
  b_multi = dict(batch)
  af2_msa.nearest_neighbor_clusters(b_multi, is_multimer=True)
  np.testing.assert_allclose(
      np.asarray(b_multi['cluster_deletion_mean'][0, 0]),
      np.asarray(b_multi['cluster_deletion_mean'][1, 0]),
      atol=1e-5,
  )
  assert float(b_multi['cluster_deletion_mean'][1, 0]) > 0.5


@pytest.mark.parametrize('opt_template,expected', [(None, False), ({'rm_ic': True}, True), ({'rm_ic': False}, False)])
def test_multimer_keeps_cross_chain_template_pairs_unless_asked(monkeypatch, opt_template, expected):
  # Cross-chain template pairs are kept by default (ColabFold/ColabDesign's rm_ic False: a complex
  # template places the chains); DeepMind's interchain mask is the explicit opt-in rm_ic=True.
  monkeypatch.delenv('AF2_MLM', raising=False)
  captured = {}
  runner = object.__new__(AF2Runner)
  runner.num_seq = 1
  runner.model_type = 'alphafold2_multimer_v3'
  runner.use_msa_pipeline = False
  runner.num_msa = 4
  runner.num_extra_msa = 4
  runner.use_mlm = False
  runner.use_cluster_profile = False
  runner.recycle_remat = False
  runner.shuffle_first = False
  runner.seq_fixed = None
  runner.wt_aatype = None
  runner.copies = 1
  runner.default_pssm_hard = False
  runner._position_scale = 20.0
  runner._opm_first = 0.0
  runner.use_dgram = False
  runner.cfg = make_config('alphafold2_ptm', num_recycle=0)
  runner._runner = mock.Mock(apply=lambda mp, key, inp: captured.update(inp) or {'ok': True})
  runner.model_params = [{}]
  inputs = af2_features.blank_features(3, N=1, T=1, eN=1)
  inputs['opt'] = {'weights': {}, 'alpha': 1.0, 'temp': 1.0, 'soft': 0.0, 'hard': 0.0}
  if opt_template is not None:
    inputs['opt']['template'] = opt_template
  seq = {'seq': jnp.eye(20, dtype=jnp.float32)[:3][None]}
  runner.apply(seq, inputs, jax.random.PRNGKey(0))
  assert bool(captured['mask_template_interchain']) is expected


@pytest.mark.parametrize('use_templates', [False, True])
def test_make_config_multimer_respects_use_templates(use_templates):
  cfg = make_config('alphafold2_multimer_v3', use_templates=use_templates)
  assert bool(cfg.model.embeddings_and_evoformer.template.enabled) is use_templates


@pytest.mark.parametrize('use_dgram', [False, True])
def test_init_prev_dgram_builds_distogram_from_positions(use_dgram):
  from alphafold3.af2.common import residue_constants as rc
  from alphafold3.af2.model import modules

  runner = object.__new__(AF2Runner)
  runner.cfg = make_config('alphafold2_ptm', use_bfloat16=False)
  L = 3
  aatype = np.array([rc.restype_order['A'], rc.restype_order['G'], rc.restype_order['L']], dtype=np.int32)
  pos = np.zeros((L, 37, 3), dtype=np.float32)
  # Non-Gly residues use CB; Gly uses CA.
  pos[0, rc.atom_order['CB']] = [0.0, 0.0, 0.0]
  pos[1, rc.atom_order['CA']] = [5.0, 0.0, 0.0]
  pos[1, rc.atom_order['CB']] = [50.0, 0.0, 0.0]  # must be ignored for Gly
  pos[2, rc.atom_order['CB']] = [12.0, 0.0, 0.0]

  prev = runner.init_prev(
      L, use_dgram=use_dgram, init='dgram',
      batch={'all_atom_positions': pos, 'aatype': aatype},
  )
  assert 'prev_dgram' in prev
  assert 'prev_pos' not in prev
  expected_pb = modules.pseudo_beta_fn(jnp.asarray(aatype), jnp.asarray(pos))
  expected_dgram = np.asarray(
      modules.dgram_from_positions(
          expected_pb, **runner.cfg.model.embeddings_and_evoformer.prev_pos),
      np.float32,
  )
  np.testing.assert_allclose(prev['prev_dgram'], expected_dgram)
  assert prev['prev_dgram'].sum() > 0

  # Masked atoms zero out their distogram pairs.
  mask = np.ones((L, 37), dtype=np.float32)
  mask[2, :] = 0.0
  prev_masked = runner.init_prev(
      L, use_dgram=True, init='dgram',
      batch={'all_atom_positions': pos, 'aatype': aatype, 'all_atom_mask': mask},
  )
  np.testing.assert_allclose(prev_masked['prev_dgram'][2, :, :], 0.0)
  np.testing.assert_allclose(prev_masked['prev_dgram'][:, 2, :], 0.0)
  np.testing.assert_allclose(prev_masked['prev_dgram'][:2, :2, :], expected_dgram[:2, :2, :])

  with pytest.raises(ValueError, match='unknown prev init'):
    runner.init_prev(L, init='invalid', batch=None)


def test_load_params_tracks_actually_loaded_model_names(monkeypatch):
  from alphafold3.af2 import runner as af2_runner
  from alphafold3.af2.model import data as af2_data

  present = {
      'model_2_multimer_v3': {'tag': {'weights': np.array([2.0], np.float32)}},
      'model_4_multimer_v3': {'tag': {'weights': np.array([4.0], np.float32)}},
  }

  def fake_get(model_name, data_dir, fuse=None, rm_templates=False):
    del data_dir, fuse, rm_templates
    return present.get(model_name)

  monkeypatch.setattr(af2_data, 'get_model_haiku_params', fake_get)
  names = ['model_1_multimer_v3', 'model_2_multimer_v3', 'model_3_multimer_v3', 'model_4_multimer_v3']

  # Backwards-compatible list return from load_params.
  loaded = af2_runner.load_params(names, '/unused', use_multimer=True)
  assert isinstance(loaded, list)
  assert len(loaded) == 2

  # Runner records the actual loaded checkpoint names, not names[:2].
  r = AF2Runner(
      model_type='alphafold2_multimer_v3',
      data_dir='/unused',
      model_names=names,
      use_bfloat16=False,
  )
  assert r.model_names == ['model_2_multimer_v3', 'model_4_multimer_v3']
  assert float(r.model_params[0]['tag']['weights'][0]) == 2.0
  assert float(r.model_params[1]['tag']['weights'][0]) == 4.0
