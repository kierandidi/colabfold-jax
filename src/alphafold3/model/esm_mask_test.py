"""Regression tests for ESM2 token_dropout with <mask> tokens and empty embed()."""

from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alphafold3.model import esm


def _tiny_esm2_params(*, d_model: int = 64, n_layers: int = 1, seed: int = 0):
  rng = np.random.default_rng(seed)
  vocab = len(esm.ESM2_VOCAB)
  embed = rng.normal(scale=0.5, size=(vocab, d_model)).astype(np.float32)
  # Ensure the <mask> embedding row is prominently non-zero so missing zeroing is obvious.
  embed[esm.MASK] = np.linspace(1.0, 2.0, d_model, dtype=np.float32)
  ffn_dim = d_model * 2
  params = {
      'embed/weights': embed,
      'final_norm/scale': np.ones(d_model, dtype=np.float32),
      'final_norm/offset': np.zeros(d_model, dtype=np.float32),
      'blocks/attn_norm/scale': np.ones((n_layers, d_model), dtype=np.float32),
      'blocks/attn_norm/offset': np.zeros((n_layers, d_model), dtype=np.float32),
      'blocks/q/weights': rng.normal(scale=0.1, size=(n_layers, d_model, d_model)).astype(np.float32),
      'blocks/q/bias': rng.normal(scale=0.05, size=(n_layers, d_model)).astype(np.float32),
      'blocks/k/weights': rng.normal(scale=0.1, size=(n_layers, d_model, d_model)).astype(np.float32),
      'blocks/k/bias': rng.normal(scale=0.05, size=(n_layers, d_model)).astype(np.float32),
      'blocks/v/weights': rng.normal(scale=0.1, size=(n_layers, d_model, d_model)).astype(np.float32),
      'blocks/v/bias': rng.normal(scale=0.05, size=(n_layers, d_model)).astype(np.float32),
      'blocks/attn_out/weights': rng.normal(scale=0.1, size=(n_layers, d_model, d_model)).astype(np.float32),
      'blocks/attn_out/bias': rng.normal(scale=0.05, size=(n_layers, d_model)).astype(np.float32),
      'blocks/ffn_norm/scale': np.ones((n_layers, d_model), dtype=np.float32),
      'blocks/ffn_norm/offset': np.zeros((n_layers, d_model), dtype=np.float32),
      'blocks/fc1/weights': rng.normal(scale=0.1, size=(n_layers, d_model, ffn_dim)).astype(np.float32),
      'blocks/fc1/bias': rng.normal(scale=0.05, size=(n_layers, ffn_dim)).astype(np.float32),
      'blocks/fc2/weights': rng.normal(scale=0.1, size=(n_layers, ffn_dim, d_model)).astype(np.float32),
      'blocks/fc2/bias': rng.normal(scale=0.05, size=(n_layers, d_model)).astype(np.float32),
  }
  dims = esm._dims_from(params, 'esm2')
  return params, dims


def _tiny_esmc_params(*, d_model: int = 64, n_layers: int = 1, seed: int = 1):
  rng = np.random.default_rng(seed)
  vocab = len(esm.ESMC_VOCAB)
  embed = rng.normal(scale=0.5, size=(vocab, d_model)).astype(np.float32)
  embed[esm.MASK] = np.linspace(1.0, 2.0, d_model, dtype=np.float32)
  ffn_dim = d_model * 2
  params = {
      'embed/weights': embed,
      'final_norm/scale': np.ones(d_model, dtype=np.float32),
      'blocks/attn_norm/scale': np.ones((n_layers, d_model), dtype=np.float32),
      'blocks/attn_norm/offset': np.zeros((n_layers, d_model), dtype=np.float32),
      'blocks/qkv/weights': rng.normal(scale=0.1, size=(n_layers, d_model, 3 * d_model)).astype(np.float32),
      'blocks/q_norm/scale': np.ones((n_layers, d_model), dtype=np.float32),
      'blocks/k_norm/scale': np.ones((n_layers, d_model), dtype=np.float32),
      'blocks/attn_out/weights': rng.normal(scale=0.1, size=(n_layers, d_model, d_model)).astype(np.float32),
      'blocks/ffn_norm/scale': np.ones((n_layers, d_model), dtype=np.float32),
      'blocks/ffn_norm/offset': np.zeros((n_layers, d_model), dtype=np.float32),
      'blocks/fc1/weights': rng.normal(scale=0.1, size=(n_layers, d_model, 2 * ffn_dim)).astype(np.float32),
      'blocks/fc2/weights': rng.normal(scale=0.1, size=(n_layers, ffn_dim, d_model)).astype(np.float32),
  }
  dims = esm._dims_from(params, 'esmc')
  return params, dims


def _stock_esm2_embed(ids: np.ndarray, table: np.ndarray) -> np.ndarray:
  """Reference token_dropout from facebookresearch/esm/esm/model/esm2.py:85-92."""
  x = table[ids].astype(np.float32).copy()
  is_mask = ids == esm.MASK
  x[is_mask] = 0.0
  mask_ratio_train = 0.15 * 0.8
  src_lengths = np.sum(ids != esm.PAD)
  mask_ratio_observed = np.float32(np.sum(is_mask)) / np.float32(src_lengths)
  return (x * np.float32(1.0 - mask_ratio_train)) / np.float32(1.0 - mask_ratio_observed)


@pytest.mark.parametrize('seq', ['ACDEF', 'AXDXF', 'XXXXX'])
def test_esm2_token_dropout_matches_stock_formula_for_mask_tokens(seq):
  params, dims = _tiny_esm2_params()
  ids = esm.lm_input_ids(esm.sequence_ids(seq, family='esm2', mask_x=True))

  states = np.asarray(esm.forward(ids, params, dims, all_states=True))
  expected_embed = _stock_esm2_embed(ids, params['embed/weights'])

  np.testing.assert_allclose(states[0], expected_embed, rtol=1e-6, atol=1e-6)
  if 'X' not in seq:
    # Zero <mask> tokens must remain bit-for-bit identical to multiplying by 0.88.
    np.testing.assert_array_equal(
        states[0], params['embed/weights'][ids] * np.float32(esm._ESM2_TOKEN_DROPOUT)
    )


def test_esm2_mask_token_embedding_row_is_ignored_and_rescaling_is_applied():
  params, dims = _tiny_esm2_params()
  ids = esm.lm_input_ids(esm.sequence_ids('AXGX', family='esm2', mask_x=True))

  out_orig = np.asarray(esm.forward(ids, params, dims))

  perturbed = {**params, 'embed/weights': params['embed/weights'].copy()}
  perturbed['embed/weights'][esm.MASK] = 1e4
  out_perturbed = np.asarray(esm.forward(ids, perturbed, dims))
  np.testing.assert_array_equal(out_orig, out_perturbed)

  # Confirm non-mask positions are scaled by 0.88 / (1 - 2/6), not 0.88.
  states = np.asarray(esm.forward(ids, params, dims, all_states=True))
  np.testing.assert_array_equal(states[0, ids == esm.MASK], 0.0)
  expected_scale = np.float32(esm._ESM2_TOKEN_DROPOUT) / np.float32(1.0 - 2.0 / len(ids))
  np.testing.assert_allclose(
      states[0, 1],
      params['embed/weights'][ids[1]] * expected_scale,
      rtol=1e-6,
      atol=1e-6,
  )


def test_esm2_token_dropout_excludes_pad_from_src_length():
  params, dims = _tiny_esm2_params()
  ids = np.array([esm.BOS, 5, esm.MASK, esm.EOS, esm.PAD, esm.PAD], dtype=np.int64)

  states = np.asarray(esm.forward(ids, params, dims, all_states=True))
  expected_embed = _stock_esm2_embed(ids, params['embed/weights'])
  np.testing.assert_allclose(states[0], expected_embed, rtol=1e-6, atol=1e-6)


def test_esm2_token_dropout_soft_onehot_matches_hard_ids_and_is_differentiable():
  params, dims = _tiny_esm2_params()
  ids = esm.lm_input_ids(esm.sequence_ids('AXGX', family='esm2', mask_x=True))
  onehot = jax.nn.one_hot(ids, len(esm.ESM2_VOCAB), dtype=jnp.float32)

  hard = np.asarray(esm.forward(ids, params, dims, all_states=True))
  soft = np.asarray(esm.forward(onehot, params, dims, all_states=True))
  np.testing.assert_allclose(soft, hard, rtol=1e-6, atol=1e-6)

  def loss(probs):
    out = esm._forward_impl(
        probs,
        params,
        family='esm2',
        heads=dims['n_heads'],
        head_dim=dims['d_model'] // dims['n_heads'],
        scale=1.0,
        all_states=False,
    )
    return jnp.sum(out ** 2)

  grad = np.asarray(jax.grad(loss)(onehot))
  assert np.all(np.isfinite(grad))


def test_esm2_all_mask_tokens_do_not_produce_nan():
  params, dims = _tiny_esm2_params()
  ids = np.array([esm.MASK, esm.MASK], dtype=np.int64)
  states = np.asarray(esm.forward(ids, params, dims, all_states=True))
  np.testing.assert_array_equal(states[0], 0.0)
  assert np.all(np.isfinite(states))


def test_esmc_does_not_apply_esm2_token_dropout():
  params, dims = _tiny_esmc_params()
  ids = esm.lm_input_ids(esm.sequence_ids('AXGX', family='esmc', mask_x=True))

  states = np.asarray(esm.forward(ids, params, dims, all_states=True))
  # ESM-C uses raw embeddings as-is, including for <mask>.
  np.testing.assert_array_equal(states[0], params['embed/weights'][ids])


@pytest.mark.parametrize('family', ['esm2', 'esmc'])
@pytest.mark.parametrize('empty_sequences', [[], (), (s for s in ())])
def test_embed_empty_sequences_returns_typed_empty_array(family, empty_sequences):
  params, dims = _tiny_esm2_params() if family == 'esm2' else _tiny_esmc_params()
  with mock.patch.object(esm, 'load', return_value=(params, dims)):
    out = esm.embed(empty_sequences, family=family)
    empty_str_out = esm.embed([''], family=family)

  assert out.dtype == np.float32
  assert out.shape == empty_str_out.shape
  if family == 'esm2':
    assert out.shape == (0, dims['d_model'])
  else:
    assert out.shape == (0, dims['n_layers'] + 1, dims['d_model'])
