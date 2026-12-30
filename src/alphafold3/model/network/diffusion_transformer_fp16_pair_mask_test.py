"""Regression tests for float16 mask bias and pair_mask handling in diffusion_transformer."""

from collections.abc import Callable
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alphafold3.model import model_config
from alphafold3.model.components import attention
from alphafold3.model.network import diffusion_transformer


def _build_inputs(
    dtype: jnp.dtype,
    *,
    seed: int = 0,
    n_subsets: int = 2,
    n_q: int = 4,
    n_k: int = 8,
    c: int = 16,
    num_head: int = 2,
    pair_logits_scale: float = 1.0,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
  mask_q = jnp.array(
      [[1, 1, 1, 0], [1, 1, 0, 0]][:n_subsets], dtype=dtype
  )
  mask_k = jnp.array(
      [[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0]][:n_subsets],
      dtype=dtype,
  )
  pair_mask = jnp.zeros((n_subsets, n_q, n_k), dtype=jnp.bool_)
  pair_mask = pair_mask.at[0, 0, :2].set(True)
  pair_mask = pair_mask.at[0, 1, :2].set(True)
  pair_mask = pair_mask.at[0, 2, 2:4].set(True)
  if n_subsets > 1:
    pair_mask = pair_mask.at[1, 0, :2].set(True)
    pair_mask = pair_mask.at[1, 1, 2:3].set(True)

  rng = jax.random.PRNGKey(seed)
  k1, k2, k3, k4, k5, k6 = jax.random.split(rng, 6)
  x_q = jax.random.normal(k1, (n_subsets, n_q, c), dtype=dtype)
  x_k = jax.random.normal(k2, (n_subsets, n_k, c), dtype=dtype)
  sc_q = jax.random.normal(k3, (n_subsets, n_q, c), dtype=dtype)
  sc_k = jax.random.normal(k4, (n_subsets, n_k, c), dtype=dtype)
  pair_logits = (
      jax.random.normal(k5, (n_subsets, num_head, n_q, n_k), dtype=dtype)
      * jnp.asarray(pair_logits_scale, dtype=dtype)
  )
  return k6, x_q, x_k, mask_q, mask_k, pair_mask, sc_q, sc_k, pair_logits


def _make_fn(
    model_name: str,
    *,
    c: int = 16,
    num_head: int = 2,
    flash_impl: str = 'xla',
) -> hk.Transformed:
  gc = model_config.GlobalConfig(
      model=model_name,
      flash_attention_implementation=flash_impl,
  )
  cfg = diffusion_transformer.CrossAttentionConfig(
      key_dim=c, value_dim=c, num_head=num_head
  )

  def _forward(
      xq: jax.Array,
      xk: jax.Array,
      mq: jax.Array,
      mk: jax.Array,
      pm: jax.Array | None,
      sq: jax.Array,
      sk: jax.Array,
      pl: jax.Array | None,
  ) -> jax.Array:
    return diffusion_transformer.cross_attention(
        x_q=xq,
        x_k=xk,
        mask_q=mq,
        mask_k=mk,
        single_cond_q=sq,
        single_cond_k=sk,
        pair_logits=pl,
        config=cfg,
        global_config=gc,
        name='cross_att',
        pair_mask=pm,
    )

  return hk.without_apply_rng(hk.transform(_forward))


@pytest.mark.parametrize(
    'model_name', ['chai1', 'esmfold2', 'alphafold3', 'rosettafold3']
)
@pytest.mark.parametrize('dtype', [jnp.float16, jnp.bfloat16])
def test_cross_attention_pair_mask_finite_forward_and_grad(
    model_name: str, dtype: jnp.dtype
) -> None:
  """pair_mask in float16/bfloat16 must keep forward outputs and all gradients finite."""
  k_init, x_q, x_k, mask_q, mask_k, pair_mask, sc_q, sc_k, pair_logits = (
      _build_inputs(dtype, seed=0)
  )
  fn = _make_fn(model_name)
  params = fn.init(
      k_init, x_q, x_k, mask_q, mask_k, pair_mask, sc_q, sc_k, pair_logits
  )
  if model_name == 'esmfold2':
    # Give adaptive_zero_cond a non-zero weight so upstream gradients through
    # _attend are non-trivial rather than zero-gated at init.
    params = jax.tree.map(
        lambda a: jnp.full_like(a, 0.25) if jnp.all(a == 0) else a, params
    )
  out = fn.apply(
      params, x_q, x_k, mask_q, mask_k, pair_mask, sc_q, sc_k, pair_logits
  )

  assert out.dtype == dtype
  assert np.all(
      np.isfinite(np.asarray(out, dtype=np.float32))
  ), f'non-finite output for {model_name}/{dtype}: {out}'

  # Gradients w.r.t. params, x_q, x_k, and pair_logits must remain finite on all rows.
  def _loss(p, xq, xk, pl):
    y = fn.apply(p, xq, xk, mask_q, mask_k, pair_mask, sc_q, sc_k, pl)
    return jnp.sum(y.astype(jnp.float32) ** 2)

  gp, gq, gk, gpl = jax.grad(_loss, argnums=(0, 1, 2, 3))(
      params, x_q, x_k, pair_logits
  )
  for leaf in jax.tree_util.tree_leaves(gp):
    assert np.all(np.isfinite(np.asarray(leaf, dtype=np.float32)))
  assert np.all(np.isfinite(np.asarray(gq, dtype=np.float32)))
  assert np.all(np.isfinite(np.asarray(gk, dtype=np.float32)))
  assert np.all(np.isfinite(np.asarray(gpl, dtype=np.float32)))


def test_cross_attention_fp16_pair_mask_with_none_pair_logits() -> None:
  """Float16 pair_mask must remain finite when pair_logits is None."""
  k_init, x_q, x_k, mask_q, mask_k, pair_mask, sc_q, sc_k, _ = _build_inputs(
      jnp.float16, seed=1
  )
  fn = _make_fn('esmfold2')
  params = fn.init(
      k_init, x_q, x_k, mask_q, mask_k, pair_mask, sc_q, sc_k, None
  )
  out = fn.apply(params, x_q, x_k, mask_q, mask_k, pair_mask, sc_q, sc_k, None)
  assert out.dtype == jnp.float16
  assert np.all(np.isfinite(np.asarray(out, dtype=np.float32)))


@pytest.mark.parametrize('model_name', ['chai1', 'rosettafold3'])
def test_cross_attention_fp16_pair_mask_blocks_masked_keys_under_large_pair_logits(
    model_name: str,
) -> None:
  """Masked keys must have zero influence even with large finite float16 pair_logits (+50000)."""
  k_init, x_q, x_k, mask_q, mask_k, pair_mask, sc_q, sc_k, pair_logits = (
      _build_inputs(jnp.float16, seed=3, n_subsets=1)
  )
  # Put +50000 (valid finite float16, > float16 max/2 = 32752) on every masked pair_mask entry.
  large_masked_logits = jnp.where(
      pair_mask[:, None, :, :],
      pair_logits,
      jnp.asarray(50000.0, dtype=jnp.float16),
  )

  fn = _make_fn(model_name)
  params = fn.init(
      k_init, x_q, x_k, mask_q, mask_k, pair_mask, sc_q, sc_k, large_masked_logits
  )
  out_a = fn.apply(
      params, x_q, x_k, mask_q, mask_k, pair_mask, sc_q, sc_k, large_masked_logits
  )

  # Perturb x_k on keys 2..7 (masked for queries 0..1, unmasked for query 2 on keys 2..3).
  x_k_perturbed = x_k.at[:, 2:, :].set(
      jnp.asarray(-25.0, dtype=jnp.float16)
  )
  out_b = fn.apply(
      params,
      x_q,
      x_k_perturbed,
      mask_q,
      mask_k,
      pair_mask,
      sc_q,
      sc_k,
      large_masked_logits,
  )

  assert np.all(np.isfinite(np.asarray(out_a, dtype=np.float32)))
  assert np.all(np.isfinite(np.asarray(out_b, dtype=np.float32)))
  # Queries 0..1 attend only to keys 0..1 -> strictly invariant to perturbing keys 2..7.
  np.testing.assert_allclose(
      np.asarray(out_a[:, :2, :], dtype=np.float32),
      np.asarray(out_b[:, :2, :], dtype=np.float32),
      atol=1e-5,
      rtol=1e-5,
  )
  # Query 2 attends to keys 2..3 -> must actually change (non-vacuous check).
  q2_diff = float(
      np.max(
          np.abs(
              np.asarray(out_a[:, 2, :], dtype=np.float32)
              - np.asarray(out_b[:, 2, :], dtype=np.float32)
          )
      )
  )
  assert q2_diff > 1e-2, f'expected unmasked query 2 to change, got {q2_diff}'


@pytest.mark.parametrize('use_all_true_pair_mask', [False, True])
def test_key_masked_atom_attention_fp16_blocks_padded_keys_under_large_pair_logits(
    use_all_true_pair_mask: bool,
) -> None:
  """KEY_MASKED_ATOM_ATTENTION (rosettafold3) must suppress mask_k==0 keys even at +50000 logits."""
  k_init, x_q, x_k, mask_q, mask_k, _, sc_q, sc_k, pair_logits = _build_inputs(
      jnp.float16, seed=5, n_subsets=1
  )
  pm = (
      jnp.ones((1, 4, 8), dtype=jnp.bool_) if use_all_true_pair_mask else None
  )
  # Put +50000 on padded keys (indices 4..7 where mask_k == 0).
  large_padded_logits = jnp.where(
      mask_k[:, None, None, :] > 0,
      pair_logits,
      jnp.asarray(50000.0, dtype=jnp.float16),
  )

  fn = _make_fn('rosettafold3')
  params = fn.init(
      k_init, x_q, x_k, mask_q, mask_k, pm, sc_q, sc_k, large_padded_logits
  )
  out_a = fn.apply(
      params, x_q, x_k, mask_q, mask_k, pm, sc_q, sc_k, large_padded_logits
  )
  x_k_pad_perturbed = x_k.at[:, 4:, :].set(jnp.asarray(-25.0, dtype=jnp.float16))
  out_b = fn.apply(
      params,
      x_q,
      x_k_pad_perturbed,
      mask_q,
      mask_k,
      pm,
      sc_q,
      sc_k,
      large_padded_logits,
  )
  x_k_real_perturbed = x_k.at[:, :4, :].set(jnp.asarray(-25.0, dtype=jnp.float16))
  out_c = fn.apply(
      params,
      x_q,
      x_k_real_perturbed,
      mask_q,
      mask_k,
      pm,
      sc_q,
      sc_k,
      large_padded_logits,
  )

  assert np.all(np.isfinite(np.asarray(out_a, dtype=np.float32)))
  assert np.all(np.isfinite(np.asarray(out_b, dtype=np.float32)))
  # Real queries (0..2) must be completely invariant to padded keys (4..7).
  np.testing.assert_allclose(
      np.asarray(out_a[:, :3, :], dtype=np.float32),
      np.asarray(out_b[:, :3, :], dtype=np.float32),
      atol=1e-5,
      rtol=1e-5,
  )
  # Non-vacuous check: perturbing real keys (0..3) must change real queries.
  real_diff = float(
      np.max(
          np.abs(
              np.asarray(out_a[:, :3, :], dtype=np.float32)
              - np.asarray(out_c[:, :3, :], dtype=np.float32)
          )
      )
  )
  assert real_diff > 1e-2, f'expected real key perturbation to change output, got {real_diff}'


def test_self_attention_fp16_mask_blocks_padded_keys_under_large_pair_logits() -> None:
  """self_attention XLA fallback must not clamp float16 key mask bias to -32752."""
  c, num_head, n_tok = 16, 2, 8
  gc = model_config.GlobalConfig(
      model='alphafold3', flash_attention_implementation='xla'
  )
  cfg = diffusion_transformer.SelfAttentionConfig(
      key_dim=c, value_dim=c, num_head=num_head
  )

  def _forward(x, mask, pl, sc):
    return diffusion_transformer.self_attention(
        x=x,
        mask=mask,
        pair_logits=pl,
        config=cfg,
        global_config=gc,
        single_cond=sc,
        name='self_att',
    )

  fn = hk.without_apply_rng(hk.transform(_forward))
  k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(11), 4)
  x = jax.random.normal(k1, (n_tok, c), dtype=jnp.float16)
  sc = jax.random.normal(k2, (n_tok, c), dtype=jnp.float16)
  mask = jnp.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=jnp.float16)
  pl = jax.random.normal(k3, (num_head, n_tok, n_tok), dtype=jnp.float16)
  pl = jnp.where(
      mask[None, None, :] > 0, pl, jnp.asarray(50000.0, dtype=jnp.float16)
  )

  params = fn.init(k4, x, mask, pl, sc)
  out_a = fn.apply(params, x, mask, pl, sc)
  out_b = fn.apply(
      params, x.at[4:, :].set(jnp.asarray(-25.0, dtype=jnp.float16)), mask, pl, sc
  )
  out_c = fn.apply(
      params, x.at[:4, :].set(jnp.asarray(-25.0, dtype=jnp.float16)), mask, pl, sc
  )
  assert np.all(np.isfinite(np.asarray(out_a, dtype=np.float32)))
  np.testing.assert_allclose(
      np.asarray(out_a[:4, :], dtype=np.float32),
      np.asarray(out_b[:4, :], dtype=np.float32),
      atol=1e-5,
      rtol=1e-5,
  )
  real_diff = float(
      np.max(
          np.abs(
              np.asarray(out_a[:4, :], dtype=np.float32)
              - np.asarray(out_c[:4, :], dtype=np.float32)
          )
      )
  )
  assert real_diff > 1e-2, f'expected real key perturbation to change output, got {real_diff}'

  # All-masked float16 mask must remain finite in both forward and jax.grad.
  zero_mask = jnp.zeros((n_tok,), dtype=jnp.float16)
  out_zero = fn.apply(params, x, zero_mask, pl, sc)
  assert np.all(np.isfinite(np.asarray(out_zero, dtype=np.float32)))
  gx_zero = jax.grad(
      lambda xin: jnp.sum(fn.apply(params, xin, zero_mask, pl, sc).astype(jnp.float32) ** 2)
  )(x)
  assert np.all(np.isfinite(np.asarray(gx_zero, dtype=np.float32)))


@pytest.mark.parametrize('model_name', ['alphafold3', 'rosettafold3'])
@pytest.mark.parametrize(
    'mask_kind', ['float16', 'bool', 'int32', 'weak_float32']
)
def test_cross_attention_mixed_bf16_act_flash_bias_stays_finite(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    mask_kind: str,
) -> None:
  """use_flash=True with bf16 Q/K/V, fp16/bool/int/weak masks, and fp16 pair_logits must not demote/overflow bias."""
  c, num_head, n_q, n_k = 16, 2, 32, 32
  rng = jax.random.PRNGKey(19)
  k1, k2, k3, k4, k5, k6 = jax.random.split(rng, 6)
  x_q = jax.random.normal(k1, (1, n_q, c), dtype=jnp.bfloat16)
  x_k = jax.random.normal(k2, (1, n_k, c), dtype=jnp.bfloat16)
  sc_q = jax.random.normal(k3, (1, n_q, c), dtype=jnp.bfloat16)
  sc_k = jax.random.normal(k4, (1, n_k, c), dtype=jnp.bfloat16)
  if mask_kind == 'weak_float32':
    mask_q = jnp.where(jnp.arange(n_q)[None, :] < 28, 1.0, 0.0)
    mask_k = jnp.where(jnp.arange(n_k)[None, :] < 24, 1.0, 0.0)
    assert mask_q.weak_type and mask_k.weak_type
    pair_logits = jax.random.normal(
        k6, (1, num_head, n_q, n_k), dtype=jnp.float16
    )
  else:
    mask_dtype = {
        'float16': jnp.float16,
        'bool': jnp.bool_,
        'int32': jnp.int32,
    }[mask_kind]
    zero_val = False if mask_dtype == jnp.bool_ else 0
    mask_q = jnp.ones((1, n_q), dtype=mask_dtype).at[0, 28:].set(zero_val)
    mask_k = jnp.ones((1, n_k), dtype=mask_dtype).at[0, 24:].set(zero_val)
    pair_logits = (
        jnp.full((1, num_head, n_q, n_k), -40000.0, dtype=jnp.float16)
        if mask_kind == 'float16'
        else jax.random.normal(k6, (1, num_head, n_q, n_k), dtype=jnp.float16)
    )

  captured: list[tuple[jax.Array | None, jax.Array | None, str | None]] = []
  orig_dpa: Callable = attention.dot_product_attention

  def _spy_dpa(q, k, v, *, mask=None, bias=None, scale=None, implementation=None):
    captured.append((bias, mask, implementation))
    return orig_dpa(
        q, k, v, mask=mask, bias=bias, scale=scale, implementation='xla'
    )

  monkeypatch.setattr(attention, 'dot_product_attention', _spy_dpa)
  fn = _make_fn(model_name, c=c, num_head=num_head, flash_impl='triton')
  params = fn.init(k5, x_q, x_k, mask_q, mask_k, None, sc_q, sc_k, pair_logits)
  captured.clear()
  out = fn.apply(params, x_q, x_k, mask_q, mask_k, None, sc_q, sc_k, pair_logits)

  assert len(captured) == 1, 'expected use_flash=True dispatch to dot_product_attention'
  attn_bias, attn_mask, impl = captured[0]
  assert impl == 'triton'
  assert attn_mask is None
  assert attn_bias is not None
  assert attn_bias.dtype == jnp.bfloat16
  assert np.all(np.isfinite(np.asarray(attn_bias, dtype=np.float32)))
  assert np.all(np.isfinite(np.asarray(out, dtype=np.float32)))

  # Gradients w.r.t. x_q and x_k must stay finite on every row through use_flash=True.
  gq, gk = jax.grad(
      lambda xq, xk: jnp.sum(
          fn.apply(params, xq, xk, mask_q, mask_k, None, sc_q, sc_k, pair_logits)
          .astype(jnp.float32)
          ** 2
      ),
      argnums=(0, 1),
  )(x_q, x_k)
  assert np.all(np.isfinite(np.asarray(gq, dtype=np.float32)))
  assert np.all(np.isfinite(np.asarray(gk, dtype=np.float32)))


def test_cross_attention_fp16_pair_mask_matches_fp32_on_real_atoms() -> None:
  """Float16 pair_mask attention with non-zero pair_logits matches float32 on real atoms."""
  k_init, x_q32, x_k32, mask_q32, mask_k32, pair_mask, sc_q32, sc_k32, pl32 = (
      _build_inputs(jnp.float32, seed=7, n_subsets=1, pair_logits_scale=1.5)
  )
  fn = _make_fn('chai1')
  params32 = fn.init(
      k_init, x_q32, x_k32, mask_q32, mask_k32, pair_mask, sc_q32, sc_k32, pl32
  )
  out32 = fn.apply(
      params32, x_q32, x_k32, mask_q32, mask_k32, pair_mask, sc_q32, sc_k32, pl32
  )

  params16 = jax.tree.map(lambda a: a.astype(jnp.float16), params32)
  out16 = fn.apply(
      params16,
      x_q32.astype(jnp.float16),
      x_k32.astype(jnp.float16),
      mask_q32.astype(jnp.float16),
      mask_k32.astype(jnp.float16),
      pair_mask,
      sc_q32.astype(jnp.float16),
      sc_k32.astype(jnp.float16),
      pl32.astype(jnp.float16),
  )

  assert np.all(np.isfinite(np.asarray(out16, dtype=np.float32)))
  np.testing.assert_allclose(
      np.asarray(out16[:, :3, :], dtype=np.float32),
      np.asarray(out32[:, :3, :], dtype=np.float32),
      atol=1e-2,
      rtol=1e-2,
  )


def test_mask_for_bias_preserves_strong_bf16_fp32_and_promotes_asymmetric_masks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Strong bf16/fp32 masks keep their dtype; narrow/non-float/weak/asymmetric masks promote to fp32."""
  bf16_m = jnp.ones((1, 4), dtype=jnp.bfloat16)
  fp32_m = jnp.ones((1, 4), dtype=jnp.float32)
  fp16_m = jnp.ones((1, 4), dtype=jnp.float16)
  bool_m = jnp.ones((1, 4), dtype=jnp.bool_)
  int_m = jnp.ones((1, 4), dtype=jnp.int32)
  weak_m = jnp.where(jnp.arange(4)[None, :] < 3, 1.0, 0.0)
  np_fp16_m = np.ones((1, 4), dtype=np.float16)
  np_fp32_m = np.ones((1, 4), dtype=np.float32)
  assert weak_m.weak_type

  for m, expected_dtype in [
      (bf16_m, jnp.bfloat16),
      (fp32_m, jnp.float32),
      (fp16_m, jnp.float32),
      (bool_m, jnp.float32),
      (int_m, jnp.float32),
      (weak_m, jnp.float32),
      (np_fp16_m, jnp.float32),
      (np_fp32_m, jnp.float32),
  ]:
    res = diffusion_transformer._mask_for_bias(m)
    assert isinstance(res, jax.Array)
    assert res.dtype == expected_dtype
    assert not res.weak_type

  # Spy on _attend to verify the pre-cast bias dtype and exact masking semantics
  # for both AF3 (AND rule) and KEY_MASKED_ATOM_ATTENTION (OR rule).
  captured_biases: list[jax.Array] = []
  orig_attend = diffusion_transformer._attend

  def _spy_attend(*args, **kwargs):
    captured_biases.append(kwargs['bias'])
    return orig_attend(*args, **kwargs)

  monkeypatch.setattr(diffusion_transformer, '_attend', _spy_attend)

  c, num_head, n_q, n_k = 16, 2, 4, 4
  k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(29), 5)
  x_q = jax.random.normal(k1, (1, n_q, c), dtype=jnp.bfloat16)
  x_k = jax.random.normal(k2, (1, n_k, c), dtype=jnp.bfloat16)
  sc_q = jax.random.normal(k3, (1, n_q, c), dtype=jnp.bfloat16)
  sc_k = jax.random.normal(k4, (1, n_k, c), dtype=jnp.bfloat16)
  pm = jnp.ones((1, n_q, n_k), dtype=jnp.bool_).at[0, 0, 3].set(False)

  mq_bf16 = jnp.array([[1, 1, 0, 0]], dtype=jnp.bfloat16)
  mk_bf16 = jnp.array([[1, 0, 1, 0]], dtype=jnp.bfloat16)
  mq_fp32 = mq_bf16.astype(jnp.float32)
  mk_fp32 = mk_bf16.astype(jnp.float32)
  mk_bool = jnp.array([[True, False, True, False]], dtype=jnp.bool_)
  mk_weak = jnp.where(jnp.array([[True, False, True, False]]), 1.0, 0.0)
  assert mk_weak.weak_type

  for model_name in ('alphafold3', 'rosettafold3'):
    fn = _make_fn(model_name, c=c, num_head=num_head)
    params = fn.init(k5, x_q, x_k, mq_bf16, mk_bf16, None, sc_q, sc_k, None)

    for pair_mask_arg in (None, pm):
      # Strong bf16 + bf16 preserves bfloat16 bias (no unintended upcast to float32).
      captured_biases.clear()
      fn.apply(params, x_q, x_k, mq_bf16, mk_bf16, pair_mask_arg, sc_q, sc_k, None)
      assert len(captured_biases) == 1
      b_bf16 = captured_biases[0]
      assert isinstance(b_bf16, jax.Array)
      assert b_bf16.dtype == jnp.bfloat16
      assert not b_bf16.weak_type

      # Strong fp32 + fp32 preserves float32 bias and exact masking-convention matrix.
      captured_biases.clear()
      fn.apply(params, x_q, x_k, mq_fp32, mk_fp32, pair_mask_arg, sc_q, sc_k, None)
      b_fp32 = captured_biases[0]
      assert b_fp32.dtype == jnp.float32
      b_mat = np.asarray(b_fp32[0, 0], dtype=np.float32)
      if model_name == 'rosettafold3':
        # OR rule: real query (0) -> padded key (1) is -1e9; padded query (2) -> real key (0) is -1e9; both padded (2,1) is -2e9.
        expected = np.array([
            [0.0, -1e9, 0.0, -1e9],
            [0.0, -1e9, 0.0, -1e9],
            [-1e9, -2e9, -1e9, -2e9],
            [-1e9, -2e9, -1e9, -2e9],
        ], dtype=np.float32)
      else:
        # AF3 AND rule: 1e9 * (mq - 1) * (mk - 1) is +1e9 when both padded and 0 otherwise.
        expected = np.array([
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 1e9, 0.0, 1e9],
            [0.0, 1e9, 0.0, 1e9],
        ], dtype=np.float32)
      if pair_mask_arg is not None:
        expected[0, 3] = -1e9
      np.testing.assert_allclose(b_mat, expected, atol=1e-3, rtol=1e-5)

      # Asymmetric (bf16, bool) and (bf16, weak_fp32) must promote to strong float32.
      for asym_q, asym_k in [
          (mq_bf16, mk_bool),
          (mk_bool, mk_bf16),
          (mq_bf16, mk_weak),
          (mk_weak, mk_bf16),
      ]:
        captured_biases.clear()
        fn.apply(params, x_q, x_k, asym_q, asym_k, pair_mask_arg, sc_q, sc_k, None)
        assert captured_biases[0].dtype == jnp.float32
        assert not captured_biases[0].weak_type


@pytest.mark.parametrize('use_pair_mask', [False, True])
def test_cross_attention_numpy_fp16_mask_flash_with_no_pair_logits(
    monkeypatch: pytest.MonkeyPatch,
    use_pair_mask: bool,
) -> None:
  """NumPy float16 masks under use_flash=True with pair_logits=None must yield a jax.Array bias."""
  c, num_head, n_q, n_k = 16, 2, 32, 32
  k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(31), 5)
  x_q = jax.random.normal(k1, (1, n_q, c), dtype=jnp.bfloat16)
  x_k = jax.random.normal(k2, (1, n_k, c), dtype=jnp.bfloat16)
  sc_q = jax.random.normal(k3, (1, n_q, c), dtype=jnp.bfloat16)
  sc_k = jax.random.normal(k4, (1, n_k, c), dtype=jnp.bfloat16)
  mask_q = np.ones((1, n_q), dtype=np.float16)
  mask_k = np.ones((1, n_k), dtype=np.float16)
  mask_q[0, 28:] = 0.0
  mask_k[0, 24:] = 0.0
  pm = (
      jnp.ones((1, n_q, n_k), dtype=jnp.bool_).at[0, :, 20:].set(False)
      if use_pair_mask
      else None
  )

  captured: list[jax.Array | None] = []
  orig_dpa: Callable = attention.dot_product_attention

  def _spy_dpa(q, k, v, *, mask=None, bias=None, scale=None, implementation=None):
    captured.append(bias)
    return orig_dpa(
        q, k, v, mask=mask, bias=bias, scale=scale, implementation='xla'
    )

  monkeypatch.setattr(attention, 'dot_product_attention', _spy_dpa)
  fn = _make_fn('rosettafold3', c=c, num_head=num_head, flash_impl='triton')
  params = fn.init(k5, x_q, x_k, mask_q, mask_k, pm, sc_q, sc_k, None)
  captured.clear()
  out = fn.apply(params, x_q, x_k, mask_q, mask_k, pm, sc_q, sc_k, None)

  assert len(captured) == 1
  attn_bias = captured[0]
  assert isinstance(attn_bias, jax.Array)
  assert attn_bias.dtype == jnp.bfloat16
  assert np.all(np.isfinite(np.asarray(attn_bias, dtype=np.float32)))
  assert np.all(np.isfinite(np.asarray(out, dtype=np.float32)))

  gq, gk = jax.grad(
      lambda xq, xk: jnp.sum(
          fn.apply(params, xq, xk, mask_q, mask_k, pm, sc_q, sc_k, None)
          .astype(jnp.float32)
          ** 2
      ),
      argnums=(0, 1),
  )(x_q, x_k)
  assert np.all(np.isfinite(np.asarray(gq, dtype=np.float32)))
  assert np.all(np.isfinite(np.asarray(gk, dtype=np.float32)))
