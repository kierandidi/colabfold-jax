"""Regression tests for cuDNN odd-length padding and SM90 Mosaic routing."""

from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tokamax

from alphafold3.model.components import attention


def _cudnn_via_xla(real_dpa):
  """Run tokamax's XLA backend in place of cuDNN while checking even padding."""

  def _wrapped(q, k, v, *, mask=None, bias=None, implementation=None,
               scale=None):
    assert implementation == 'cudnn'
    assert q.shape[-3] % 2 == 0, f'expected even padded Q, got {q.shape[-3]}'
    assert k.shape[-3] % 2 == 0, f'expected even padded K, got {k.shape[-3]}'
    return real_dpa(
        q, k, v, mask=mask, bias=bias, implementation='xla', scale=scale
    )

  return _wrapped


@pytest.mark.parametrize(
    'case',
    [
        'no_mask_no_bias',
        'key_broadcast_bias',
        'full_2d_mask',
        'query_only_mask',
        'odd_q_even_k_2d_mask',
        'len_one_q_and_k',
        'scalar_0d_mask',
        'af2_minus_1e9_bias',
    ],
)
def test_cudnn_odd_length_padding_matches_xla(case: str) -> None:
  real_dpa = tokamax.dot_product_attention
  rng = jax.random.PRNGKey(0)
  kq, kk, kv, kb, km = jax.random.split(rng, 5)

  if case == 'odd_q_even_k_2d_mask':
    Q, K = 5, 4
  elif case == 'len_one_q_and_k':
    Q, K = 1, 1
  else:
    Q, K = 5, 5

  q = jax.random.normal(kq, (1, Q, 2, 8), dtype=jnp.bfloat16)
  k = jax.random.normal(kk, (1, K, 2, 8), dtype=jnp.bfloat16)
  v = jax.random.normal(kv, (1, K, 2, 8), dtype=jnp.bfloat16)

  mask = None
  bias = None
  if case == 'key_broadcast_bias':
    bias = jax.random.normal(kb, (1, 1, Q, 1), dtype=jnp.bfloat16)
  elif case in ('full_2d_mask', 'odd_q_even_k_2d_mask'):
    mask = jax.random.bernoulli(km, 0.8, (1, 1, Q, K))
    # Guarantee at least one valid key per query row.
    mask = mask.at[..., 0].set(True)
  elif case == 'query_only_mask':
    mask = jnp.ones((1, 1, Q, 1), dtype=bool)
  elif case == 'len_one_q_and_k':
    bias = jax.random.normal(kb, (1, 1, 1, 1), dtype=jnp.bfloat16)
  elif case == 'scalar_0d_mask':
    mask = jnp.array(True)
  elif case == 'af2_minus_1e9_bias':
    bias = jnp.zeros((1, 1, Q, K), dtype=jnp.bfloat16).at[:, :, Q - 1, :].set(-1e9)

  ref = real_dpa(q, k, v, mask=mask, bias=bias, implementation='xla')
  with mock.patch.object(
      tokamax, 'dot_product_attention', side_effect=_cudnn_via_xla(real_dpa)
  ):
    got = attention.dot_product_attention(
        q, k, v, mask=mask, bias=bias, implementation='cudnn'
    )

  assert got.shape == ref.shape
  np.testing.assert_allclose(
      np.asarray(got, dtype=np.float32),
      np.asarray(ref, dtype=np.float32),
      atol=1e-2,
      rtol=1e-2,
  )


def test_cudnn_odd_length_padding_float16_bias_and_mask_stays_finite() -> None:
  rng = jax.random.PRNGKey(2)
  kq, kk, kv, kb = jax.random.split(rng, 4)
  Q, K = 5, 5
  q = jax.random.normal(kq, (1, Q, 2, 8), dtype=jnp.float16)
  k = jax.random.normal(kk, (1, K, 2, 8), dtype=jnp.float16)
  v = jax.random.normal(kv, (1, K, 2, 8), dtype=jnp.float16)
  bias = jax.random.normal(kb, (1, 1, Q, K), dtype=jnp.float16)
  mask = jnp.ones((1, 1, Q, K), dtype=bool)

  captured = {}

  def _fake_dpa(q_, k_, v_, *, mask=None, bias=None, implementation=None,
                scale=None):
    captured['bias'] = bias
    captured['mask'] = mask
    return jnp.zeros_like(q_)

  with mock.patch.object(
      tokamax, 'dot_product_attention', side_effect=_fake_dpa
  ):
    out = attention.dot_product_attention(
        q, k, v, mask=mask, bias=bias, implementation='cudnn'
    )

  assert out.shape == q.shape
  assert captured['bias'] is not None
  assert captured['mask'] is not None
  # Padded bias must stay 0 so JAX cuDNN's combine_bias_and_mask (bias + -32768)
  # stays finite in float16 instead of overflowing to -inf.
  np.testing.assert_array_equal(np.asarray(captured['bias'][..., K:]), 0.0)
  np.testing.assert_array_equal(np.asarray(captured['mask'][..., K:]), False)
  large_neg = jnp.asarray(-32768.0, dtype=jnp.float16)
  combined = captured['bias'] + jnp.where(captured['mask'], jnp.asarray(0.0, jnp.float16), large_neg)
  assert bool(jnp.all(jnp.isfinite(combined)))


def test_cudnn_odd_length_padding_grad_matches_xla() -> None:
  real_dpa = tokamax.dot_product_attention
  rng = jax.random.PRNGKey(1)
  kq, kk, kv, kb = jax.random.split(rng, 4)
  q = jax.random.normal(kq, (1, 5, 2, 8), dtype=jnp.bfloat16)
  k = jax.random.normal(kk, (1, 5, 2, 8), dtype=jnp.bfloat16)
  v = jax.random.normal(kv, (1, 5, 2, 8), dtype=jnp.bfloat16)
  bias = jax.random.normal(kb, (1, 1, 5, 5), dtype=jnp.bfloat16)

  def _loss_xla(q_, k_, v_, b_):
    return jnp.sum(real_dpa(q_, k_, v_, bias=b_, implementation='xla').astype(jnp.float32))

  def _loss_cudnn(q_, k_, v_, b_):
    return jnp.sum(
        attention.dot_product_attention(
            q_, k_, v_, bias=b_, implementation='cudnn'
        ).astype(jnp.float32)
    )

  g_ref = jax.grad(_loss_xla, argnums=(0, 1, 2, 3))(q, k, v, bias)
  with mock.patch.object(
      tokamax, 'dot_product_attention', side_effect=_cudnn_via_xla(real_dpa)
  ):
    g_got = jax.grad(_loss_cudnn, argnums=(0, 1, 2, 3))(q, k, v, bias)

  for gr, gg in zip(g_ref, g_got, strict=True):
    assert gg.shape == gr.shape
    np.testing.assert_allclose(
        np.asarray(gg, dtype=np.float32),
        np.asarray(gr, dtype=np.float32),
        atol=5e-2,
        rtol=5e-2,
    )


@pytest.mark.parametrize(
    'K,mask_shape,expected_impl',
    [
        (192, None, 'triton'),
        (192, (), 'triton'),
        (192, (1, 1, 256, 1), 'triton'),
        (192, (1, 1, 1, 192), ('mosaic', 'triton')),
        (192, (1, 1, 256, 192), ('mosaic', 'triton')),
        (256, None, ('mosaic', 'triton')),
        (256, (), ('mosaic', 'triton')),
        (256, (1, 1, 256, 1), ('mosaic', 'triton')),
    ],
)
def test_hopper_mosaic_guard_requires_full_key_mask_for_unaligned_k(
    K: int, mask_shape: tuple[int, ...] | None, expected_impl
) -> None:
  q = jnp.zeros((1, 256, 8, 64), dtype=jnp.bfloat16)
  k = jnp.zeros((1, K, 8, 64), dtype=jnp.bfloat16)
  v = jnp.zeros((1, K, 8, 64), dtype=jnp.bfloat16)
  mask = jnp.ones(mask_shape, dtype=bool) if mask_shape is not None else None

  captured = {}

  def _fake_dpa(q_, k_, v_, *, mask=None, bias=None, implementation=None,
                scale=None):
    captured['implementation'] = implementation
    return jnp.zeros_like(q_)

  with (
      mock.patch.object(attention, '_is_hopper', return_value=True),
      mock.patch.object(attention, '_TOKAMAX_ADA', {'done': True}),
      mock.patch.object(tokamax, 'dot_product_attention', side_effect=_fake_dpa),
  ):
    attention.dot_product_attention(
        q, k, v, mask=mask, implementation='triton'
    )

  assert captured['implementation'] == expected_impl
