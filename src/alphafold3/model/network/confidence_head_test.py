# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0. To view a copy of
# this license, visit https://creativecommons.org/licenses/by-nc-sa/4.0/

"""Tests for the confidence head's shared pieces."""

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
from unittest import mock

from absl.testing import absltest
from alphafold3.model import model_config
from alphafold3.model.atom_layout import atom_layout
from alphafold3.model.network import confidence_head
from alphafold3.model.network import modules


class MaskedGlobalNormTest(absltest.TestCase):
  """The invariant: what bucket an input is padded into cannot change the answer.

  RoseTTAFold3's confidence head normalises each trunk input over the whole
  tensor, so this is the one place in the head where padding can reach a real
  token's value. It did: 76 residues in the 128-token bucket produced a PAE of
  ~28 A everywhere and pTM 0.04, against 0.89 for the same fold unpadded.
  """

  def _padded(self, real, total, channels=8, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((total, channels), np.float32)
    x[:real] = rng.normal(3.0, 2.0, (real, channels))
    mask = np.arange(total) < real
    return jnp.asarray(x), jnp.asarray(mask)

  def test_padding_does_not_change_the_real_tokens(self):
    x_small, mask_small = self._padded(real=12, total=12)
    x_big, mask_big = self._padded(real=12, total=64)
    np.testing.assert_allclose(
        np.asarray(confidence_head.masked_global_norm(x_small, mask_small)),
        np.asarray(confidence_head.masked_global_norm(x_big, mask_big))[:12],
        rtol=1e-5, atol=1e-5)

  def test_unmasked_statistics_would_have_differed(self):
    """The bug this replaced, stated as a fact rather than a memory."""
    x_small, _ = self._padded(real=12, total=12)
    x_big, _ = self._padded(real=12, total=64)
    naive = lambda x: (x - x.mean()) / jnp.sqrt(x.var() + 1e-5)
    self.assertFalse(np.allclose(np.asarray(naive(x_small)),
                                 np.asarray(naive(x_big))[:12],
                                 rtol=1e-3, atol=1e-3))

  def test_the_masked_region_is_normalised(self):
    x, mask = self._padded(real=20, total=48)
    out = np.asarray(confidence_head.masked_global_norm(x, mask))[:20]
    self.assertAlmostEqual(float(out.mean()), 0.0, places=4)
    self.assertAlmostEqual(float(out.std()), 1.0, places=3)

  def test_a_pair_mask_broadcasts_over_two_token_axes(self):
    rng = np.random.default_rng(1)
    x = np.zeros((16, 16, 4), np.float32)
    x[:6, :6] = rng.normal(size=(6, 6, 4))
    mask1d = np.arange(16) < 6
    mask = jnp.asarray(mask1d[:, None] & mask1d[None, :])
    out = np.asarray(confidence_head.masked_global_norm(jnp.asarray(x), mask))
    self.assertAlmostEqual(float(out[:6, :6].mean()), 0.0, places=4)
    self.assertAlmostEqual(float(out[:6, :6].std()), 1.0, places=3)


class ConfidenceHeadFp16PdeTest(absltest.TestCase):
  """Regression test: S >= 256 under half_dtype='float16' must not overflow pair_mask sum."""

  def test_average_pde_does_not_overflow_under_float16_at_s_256(self):
    num_tokens = 256
    cfg = confidence_head.ConfidenceHead.Config()
    cfg.pairformer.num_layer = 1
    cfg.num_bins = 8
    cfg.pae.num_bins = 8
    cfg.num_plddt_bins = 4

    gcfg_fp16 = model_config.GlobalConfig(
        bfloat16='all',
        half_dtype='float16',
        flash_attention_implementation='xla',
    )
    gcfg_fp32 = model_config.GlobalConfig(
        bfloat16='none',
        half_dtype='float32',
        flash_attention_implementation='xla',
    )

    seq_mask = jnp.ones((num_tokens,), dtype=jnp.int32)
    asym_id = jnp.ones((num_tokens,), dtype=jnp.int32)
    dense_pos = jnp.zeros((num_tokens, 24, 3), dtype=jnp.float32)
    gather_idxs = jnp.arange(num_tokens, dtype=jnp.int32) * 24
    pb_info = atom_layout.GatherInfo(
        gather_idxs=gather_idxs,
        gather_mask=jnp.ones((num_tokens,), dtype=bool),
        input_shape=jnp.asarray((num_tokens, 24), dtype=jnp.int32),
    )
    embeddings = {
        'pair': jnp.zeros((num_tokens, num_tokens, 4), dtype=jnp.float32),
        'single': jnp.zeros((num_tokens, 4), dtype=jnp.float32),
        'target_feat': jnp.zeros((num_tokens, 4), dtype=jnp.float32),
    }

    def run_head(gcfg):
      def forward():
        return confidence_head.ConfidenceHead(cfg, gcfg)(
            dense_atom_positions=dense_pos,
            embeddings=embeddings,
            seq_mask=seq_mask,
            token_atoms_to_pseudo_beta=pb_info,
            asym_id=asym_id,
        )

      fn = hk.transform(forward)
      with mock.patch.object(
          modules,
          'PairFormerIteration',
          lambda *a, **kw: (lambda *, act, single_act, **_: (act, single_act)),
      ):
        params = fn.init(jax.random.PRNGKey(0))
        return fn.apply(params, jax.random.PRNGKey(0))

    out_fp32 = run_head(gcfg_fp32)
    out_fp16 = run_head(gcfg_fp16)

    avg_fp32 = float(np.asarray(out_fp32['average_pde']))
    avg_fp16 = float(np.asarray(out_fp16['average_pde']))
    self.assertGreater(avg_fp32, 1.0)
    self.assertTrue(np.isfinite(avg_fp16))
    self.assertGreater(avg_fp16, 1.0)
    np.testing.assert_allclose(avg_fp16, avg_fp32, rtol=1e-2, atol=1e-2)


if __name__ == '__main__':
  absltest.main()
