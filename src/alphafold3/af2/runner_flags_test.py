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
