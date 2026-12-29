"""Regression tests for preserving unknown residue X (aatype=20) in AlphaFold 2."""
from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from alphafold3.af2 import features as af2_features
from alphafold3.af2 import inference as af2_inference
from alphafold3.af2.runner import AF2Runner
from alphafold3.common import folding_input as fi
from alphafold3.constants import decoded_ccd
from alphafold3.data import featurisation
from alphafold3.model import feat_batch


def _featurised_batch(sequence: str):
  inp = fi.Input(
      name='af2_unk',
      rng_seeds=[1],
      chains=[fi.ProteinChain(id='A', sequence=sequence, ptms=[], unpaired_msa='', paired_msa='', templates=[])],
  )
  (raw,) = featurisation.featurise_input(
      fold_input=inp, buckets=None, ccd=decoded_ccd.get_ccd()
  )
  return feat_batch.Batch.from_data_dict(raw)


def test_af2_model_runner_preserves_unknown_x_without_clipping_to_val():
  captured = {}

  class _DummyRunner:
    num_seq = 1

    def apply(self, params, inputs, key, **kwargs):
      captured['seq'] = np.asarray(params['seq'])
      captured['unk_mask'] = np.asarray(inputs.get('unk_mask'))
      return {'ok': True}

  runner = object.__new__(af2_inference.AF2ModelRunner)
  runner._spec = SimpleNamespace(name='af2')
  runner._runner = _DummyRunner()
  runner._use_dropout = False

  batch = _featurised_batch('AXV')
  runner.forward(batch, key=jax.random.PRNGKey(0))

  # Position 1 is 'X': must NOT be one-hot at index 19 (VAL); must stay all-zero
  # in 20-AA space and flagged in unk_mask.
  np.testing.assert_allclose(captured['seq'][0, 1], np.zeros(20), atol=1e-6)
  np.testing.assert_allclose(captured['seq'][0, 2, 19], 1.0, atol=1e-6)
  np.testing.assert_array_equal(captured['unk_mask'], np.array([False, True, False]))


def test_af2_runner_predict_and_update_seq_preserve_channel_20():
  captured = {}

  runner = object.__new__(AF2Runner)
  runner.num_seq = 1
  runner.model_type = 'alphafold2_ptm'
  runner.use_msa_pipeline = True
  runner.num_msa = 4
  runner.num_extra_msa = 4
  runner.use_mlm = False
  runner.use_cluster_profile = False

  def _fake_apply(params, inputs, key, model_params=None):
    captured['params'] = np.asarray(params['seq'])
    captured['inputs'] = inputs
    seq_dict = {'pseudo': params['seq']}
    captured['gamma'] = runner.update_seq_gamma(seq_dict, inputs)
    captured['direct'] = runner.update_seq(seq_dict, inputs)
    return {'ok': True}

  runner.apply = _fake_apply

  inputs = af2_features.blank_features(3, N=1, T=1, eN=1)
  assert inputs['target_feat'].shape == (3, 21)
  runner.predict(inputs, 'AXV', key=jax.random.PRNGKey(0))

  for name in ('gamma', 'direct'):
    out = captured[name]
    tf = np.asarray(out['target_feat'])
    assert tf.shape == (3, 21)
    assert tf[1, 20] == 1.0
    assert tf[1, 19] == 0.0
    assert tf[1, 0] == 0.0
  assert int(np.asarray(captured['gamma']['aatype'])[1]) == 20
  assert int(np.asarray(captured['gamma']['aatype'])[2]) == 19


def test_af2_runner_zeros_design_and_seq_fixed_preserve_gradients():
  inp = af2_features.blank_features(3)
  inp['opt'] = {'alpha': 1.0, 'temp': 1.0, 'soft': 0.0, 'hard': 0.0}

  def _design_loss(runner_obj, p):
    f, _ = runner_obj.features(p, inp, jax.random.PRNGKey(0))
    return jnp.sum(f['msa_feat'][0, :, :20]) + jnp.sum(f['target_feat'][:, :20])

  r_free = AF2Runner(
      model_type='alphafold2_ptm',
      use_bfloat16=False,
      use_cluster_profile=False,
      model_params=[{}],
  )
  g_zero = jax.grad(lambda p: _design_loss(r_free, p))(r_free.init_seq(3, mode='zeros'))['seq']
  assert float(jnp.sum(jnp.abs(g_zero))) > 0.0

  r_fixed = AF2Runner(
      model_type='alphafold2_ptm',
      use_bfloat16=False,
      use_cluster_profile=False,
      model_params=[{}],
      seq_fixed=np.array([True, False, True]),
      wt_aatype=np.array([0, 0, 20], np.int32),
  )
  g_partial = jax.grad(lambda p: _design_loss(r_fixed, p))(r_fixed.init_seq(3, mode='zeros'))['seq']
  assert float(jnp.sum(jnp.abs(g_partial[0, 1]))) > 0.0
  feat_fixed, _ = r_fixed.features(r_fixed.init_seq(3, mode='zeros'), inp, jax.random.PRNGKey(0))
  assert float(np.asarray(feat_fixed['target_feat'])[2, 20]) == 1.0
