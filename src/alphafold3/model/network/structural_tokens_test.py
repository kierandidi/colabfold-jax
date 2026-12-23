"""Check the memory bounds and the unpadded last slice of OpenDDE pair projections."""
import haiku as hk
import jax
from jax.extend import core as jcore
import jax.numpy as jnp
import numpy as np

from alphafold3.model import model as af3_model
from alphafold3.model import model_registry
from alphafold3.model.components import attention as attn_mod
from alphafold3.model.components import utils
from alphafold3.model.network import diffusion_transformer
from alphafold3.model.network import modules as pairformer_modules
from alphafold3.model.network import opendde_confidence
from alphafold3.model.network import structural_tokens as st

_GIB = 1024 ** 3


def _scan_counts(eqn):
  """(num_consts, num_carry) of a scan eqn, under the params of jax 0.10 and of 0.11.

  jax 0.10 names the counts (num_consts, num_carry); jax 0.11 gives the flat
  in-tree instead (ft_in = (consts, carry, xs), a length a leaf count). Reading only
  the first, the carry was never aliased on 0.11 and every scan-carried buffer
  counted twice: the 4ndz expander read 26.47 GiB there against 15.08 on 0.10.2.
  """
  params = eqn.params
  if 'num_carry' in params:
    return params.get('num_consts', 0), params['num_carry']
  if 'ft_in' in params:
    # a flat tree of (consts, carry, xs); its elements' lengths are leaf counts
    parts = getattr(params['ft_in'], 'elts', params['ft_in'])
    consts, carry = len(parts[0]), len(parts[1])
    assert consts + carry <= len(eqn.invars), params['ft_in']
    return consts, carry
  raise AssertionError(f'scan eqn without a carry count: {sorted(params)}')


def _jaxpr_peak_bytes(fn, *args):
  """Device-independent JAXPR live peak bytes (with XLA view/in-place/scan-carry aliasing)."""
  closed = jax.make_jaxpr(fn)(*args)
  view_or_inplace = {
      'reshape', 'broadcast_in_dim', 'squeeze', 'bitcast_convert_type',
      'dynamic_update_slice',
  }

  def _nbytes(aval):
    return int(aval.size) * int(aval.dtype.itemsize)

  def _walk(jaxpr, outer_live=0):
    last_use = {}
    for idx, eqn in enumerate(jaxpr.eqns):
      for v in eqn.invars:
        if isinstance(v, jcore.Var):
          last_use[v] = idx
    for v in jaxpr.outvars:
      if isinstance(v, jcore.Var):
        last_use[v] = len(jaxpr.eqns)

    live = {}
    for v in list(jaxpr.constvars) + list(jaxpr.invars):
      if isinstance(v, jcore.Var) and hasattr(v.aval, 'size'):
        live[v] = _nbytes(v.aval)
    cur = sum(live.values())
    peak = outer_live + cur

    for idx, eqn in enumerate(jaxpr.eqns):
      pname = eqn.primitive.name
      aliased = 0
      if pname in view_or_inplace and eqn.invars and isinstance(eqn.invars[0], jcore.Var):
        v0 = eqn.invars[0]
        if last_use.get(v0, -1) <= idx and v0 in live:
          aliased = live[v0]
      elif pname == 'scan':
        nc, n_carry = _scan_counts(eqn)
        for ci in range(n_carry):
          vin = eqn.invars[nc + ci]
          vout = eqn.outvars[ci]
          if (isinstance(vin, jcore.Var) and isinstance(vout, jcore.Var)
              and last_use.get(vin, -1) <= idx and vin in live
              and hasattr(vout.aval, 'size') and _nbytes(vout.aval) == live[vin]):
            aliased += live[vin]

      for v in eqn.outvars:
        if isinstance(v, jcore.Var) and hasattr(v.aval, 'size'):
          b = _nbytes(v.aval)
          live[v] = b
          cur += b

      sub_peak = 0
      for val in eqn.params.values():
        subjs = []
        if isinstance(val, jcore.ClosedJaxpr):
          subjs.append(val.jaxpr)
        elif isinstance(val, jcore.Jaxpr):
          subjs.append(val)
        elif isinstance(val, (tuple, list)):
          for item in val:
            if isinstance(item, jcore.ClosedJaxpr):
              subjs.append(item.jaxpr)
            elif isinstance(item, jcore.Jaxpr):
              subjs.append(item)
        for sj in subjs:
          in_b = sum(_nbytes(v.aval) for v in eqn.invars
                     if isinstance(v, jcore.Var) and hasattr(v.aval, 'size'))
          out_b = sum(_nbytes(v.aval) for v in eqn.outvars
                      if isinstance(v, jcore.Var) and hasattr(v.aval, 'size'))
          sj_in_b = sum(_nbytes(v.aval) for v in sj.invars
                        if isinstance(v, jcore.Var) and hasattr(v.aval, 'size'))
          stack_out_b = 0
          if pname == 'scan':
            n_carry = _scan_counts(eqn)[1]
            stack_out_b = sum(
                _nbytes(v.aval) for v in eqn.outvars[n_carry:]
                if isinstance(v, jcore.Var) and hasattr(v.aval, 'size'))
          sp = _walk(sj, outer_live + cur - out_b + stack_out_b - min(in_b, sj_in_b))
          if sp > sub_peak:
            sub_peak = sp

      peak = max(peak, outer_live + cur - aliased, sub_peak)

      for v in list(live.keys()):
        if last_use.get(v, -1) <= idx:
          cur -= live.pop(v)

    return peak

  return _walk(closed.jaxpr, 0)


def _opendde_v2_gc(bfloat16='all'):
  cfg = model_registry.get('opendde_v2').configure(af3_model.Model.Config())
  cfg.global_config.bfloat16 = bfloat16
  cfg.global_config.flash_attention_implementation = 'xla'
  cfg.global_config.glu_kernel = 'xla'
  return cfg.global_config


def test_bound_at_4ndz():
  # 1,927 residue tokens and 3,456 structural tokens, 512 channels.
  assert st._projection_rows(3456, 512) == 64
  assert st._projection_rows(512, 512) is None
  assert st._projection_rows(512, 384) is None


def test_projection_matches_reference():
  rng = np.random.default_rng(52)
  parent = jnp.asarray([0, 0, 1, 2, 2, 3, 3, 3, 4, 5, 5], dtype=jnp.int32)
  role = jnp.asarray([1, 2, 0, 1, 2, 5, 6, 0, 1, 3, 4], dtype=jnp.int32)
  pair = jnp.array(rng.normal(size=(6, 6, 8)), dtype=jnp.float32)
  w = jnp.array(rng.normal(size=(49, 8, 8)), dtype=jnp.float32)
  idx = role[:, None] * st.N_ROLES + role[None, :]
  expected = pair[parent[:, None], parent[None, :]]
  expected = expected + jnp.einsum('ijc,ijcd->ijd', expected, w[idx])
  for size in (None, 1, 3, 5, 11):
    fn = hk.without_apply_rng(hk.transform(
        lambda z, p, r, weights: st._project_pairs(z, p, r, weights, size)))
    got = jax.jit(fn.apply)({}, pair, parent, role, w)
    np.testing.assert_allclose(got, expected, rtol=2e-6, atol=2e-6)


def test_expander_sharded_pair_biases_match_reference(monkeypatch):
  rng = np.random.default_rng(7)
  r_n, c_s, c_z, c_in = 6, 8, 8, 12
  batch_struct = {
      'parent_residue_idx': jnp.asarray([0, 0, 1, 2, 2, 3, 3, 4, 5, 5, 5], jnp.int32),
      'subtoken_role_id': jnp.asarray([1, 2, 0, 1, 2, 5, 6, 1, 3, 4, 0], jnp.int32),
      'prev_parent_residue_idx': jnp.asarray([-1, -1, 0, 1, 1, 2, 2, 3, 4, 4, 4], jnp.int32),
      'next_parent_residue_idx': jnp.asarray([1, 1, 2, 3, 3, 4, 4, 5, -1, -1, -1], jnp.int32),
      'residue_index': jnp.arange(r_n, dtype=jnp.int32),
      'asym_id': jnp.asarray([0, 0, 0, 1, 1, 1], jnp.int32),
  }
  s_in = jnp.array(rng.normal(size=(r_n, c_in)), jnp.float32)
  s_res = jnp.array(rng.normal(size=(r_n, c_s)), jnp.float32)
  z_res = jnp.array(rng.normal(size=(r_n, r_n, c_z)), jnp.float32)

  for bf16 in ('none', 'all'):
    gc = _opendde_v2_gc(bf16)
    dtype = utils.compute_dtype(gc)

    def run(bs, si, sr, zr):
      with utils.bfloat16_context():
        return st.StructuralTokenExpander(c_s, c_z, c_in, gc)(
            bs, si.astype(dtype), sr.astype(dtype), zr.astype(dtype))

    fn = hk.without_apply_rng(hk.transform(run))
    monkeypatch.setattr(st, '_projection_rows', lambda tokens, channels: None)
    params_ref = fn.init(jax.random.PRNGKey(0), batch_struct, s_in, s_res, z_res)
    # Fill zero-init tables with non-zero random weights so every embedding path is exercised.
    params_ref = jax.tree.map(
        lambda a: jnp.array(rng.normal(scale=0.1, size=a.shape), dtype=a.dtype),
        params_ref)
    out_ref = jax.jit(fn.apply)(params_ref, batch_struct, s_in, s_res, z_res)

    monkeypatch.setattr(st, '_projection_rows', lambda tokens, channels: 3)
    params_sh = fn.init(jax.random.PRNGKey(0), batch_struct, s_in, s_res, z_res)
    assert set(params_sh.keys()) == set(params_ref.keys())
    for k in params_ref:
      assert set(params_sh[k].keys()) == set(params_ref[k].keys())
      for p in params_ref[k]:
        assert params_sh[k][p].shape == params_ref[k][p].shape

    out_sh = jax.jit(fn.apply)(params_ref, batch_struct, s_in, s_res, z_res)
    assert out_sh[2].dtype == dtype, f'expected z_struct dtype {dtype}, got {out_sh[2].dtype}'
    tol = 2e-6 if bf16 == 'none' else 2e-2
    for a, b in zip(out_sh, out_ref):
      np.testing.assert_allclose(np.asarray(a, np.float32), np.asarray(b, np.float32),
                                 rtol=tol, atol=tol)


def test_4ndz_expander_refiner_confidence_jaxpr_peak_memory(monkeypatch):
  # Exact 4ndz dimensions for OpenDDE-v2: R=1927 residue tokens, S=3456 structural
  # tokens, c_z=512 on a 40 GiB GPU (flash attention has no O(chunk*H*L*L) score matrix).
  R, S, C_S, C_Z, C_IN = 1927, 3456, 512, 512, 449
  gc = _opendde_v2_gc('all')
  dtype = utils.compute_dtype(gc)
  assert dtype == jnp.bfloat16
  key = jax.ShapeDtypeStruct((2,), jnp.uint32)

  monkeypatch.setattr(pairformer_modules, 'device_scale', lambda: 40.0 / 94.0)
  monkeypatch.setattr(
      attn_mod, 'dot_product_attention',
      lambda q, k, v, bias=None, mask=None, **kw: jnp.zeros_like(q))

  # 1. StructuralTokenExpander
  def exp_fn(bs, s_in, s_res, z_res):
    with utils.bfloat16_context():
      return st.StructuralTokenExpander(C_S, C_Z, C_IN, gc)(bs, s_in, s_res, z_res)

  exp_t = hk.without_apply_rng(hk.transform(exp_fn))
  bs_spec = {
      'parent_residue_idx': jax.ShapeDtypeStruct((S,), jnp.int32),
      'subtoken_role_id': jax.ShapeDtypeStruct((S,), jnp.int32),
      'prev_parent_residue_idx': jax.ShapeDtypeStruct((S,), jnp.int32),
      'next_parent_residue_idx': jax.ShapeDtypeStruct((S,), jnp.int32),
      'residue_index': jax.ShapeDtypeStruct((R,), jnp.int32),
      'asym_id': jax.ShapeDtypeStruct((R,), jnp.int32),
  }
  s_in_spec = jax.ShapeDtypeStruct((R, C_IN), dtype)
  s_res_spec = jax.ShapeDtypeStruct((R, C_S), dtype)
  z_res_spec = jax.ShapeDtypeStruct((R, R, C_Z), dtype)
  exp_params = jax.eval_shape(exp_t.init, key, bs_spec, s_in_spec, s_res_spec, z_res_spec)
  exp_out = jax.eval_shape(exp_t.apply, exp_params, bs_spec, s_in_spec, s_res_spec, z_res_spec)
  assert exp_out[2].dtype == jnp.bfloat16, f'z_struct promoted to {exp_out[2].dtype}'
  exp_peak_gib = _jaxpr_peak_bytes(
      exp_t.apply, exp_params, bs_spec, s_in_spec, s_res_spec, z_res_spec) / _GIB
  assert exp_peak_gib < 18.0, f'4ndz expander peak {exp_peak_gib:.2f} GiB >= 18 GiB'

  # 2. Structural-token refiner 4-block layer_stack (exact Model._structural_expand_refine stack)
  ref_cfg = pairformer_modules.PairFormerIteration.Config(
      num_layer=1,
      pair_attention=pairformer_modules.GridSelfAttention.Config(num_head=C_Z // 32),
      single_attention=diffusion_transformer.SelfAttentionConfig(num_head=8),
      pair_transition=pairformer_modules.TransitionBlock.Config(num_intermediate_factor=2),
      single_transition=pairformer_modules.TransitionBlock.Config(num_intermediate_factor=4))

  def ref4_fn(z, s, pm, sm, bias):
    with utils.bfloat16_context():
      def blk(carry):
        zz, ss = carry
        return pairformer_modules.PairFormerIteration(
            ref_cfg, gc, with_single=True, name='trunk_pairformer')(
                zz, pm, single_act=ss, seq_mask=sm, extra_pair_bias=bias)
      return hk.experimental.layer_stack(
          4, name='structural_token_refiner')(blk)((z, s))

  ref4_t = hk.transform(ref4_fn)
  z_s = jax.ShapeDtypeStruct((S, S, C_Z), dtype)
  s_s = jax.ShapeDtypeStruct((S, C_S), dtype)
  pm_s = jax.ShapeDtypeStruct((S, S), dtype)
  sm_s = jax.ShapeDtypeStruct((S,), dtype)
  bias_s = jax.ShapeDtypeStruct((S, S), jnp.float32)
  ref4_params = jax.eval_shape(ref4_t.init, key, z_s, s_s, pm_s, sm_s, bias_s)
  ref4_peak_gib = _jaxpr_peak_bytes(
      ref4_t.apply, ref4_params, key, z_s, s_s, pm_s, sm_s, bias_s) / _GIB
  # Adding z_res (3.54 GiB) + weights (~1.3 GiB) stays < 30 GiB on a 40 GiB card.
  assert ref4_peak_gib < 27.0, f'4ndz refiner 4-blk peak {ref4_peak_gib:.2f} GiB >= 27 GiB'

  # 3. OpenDDEConfidenceHead on residue trunk (R=1927, c_z=512). At 1,927 tokens the
  # model runs it in float32, as stock OpenDDE does up to 2,560
  # (model_config.FP32_CONFIDENCE_HEAD); above that, in bfloat16.
  rep_spec = jax.ShapeDtypeStruct((R, 3), jnp.float32)
  a2t_spec = jax.ShapeDtypeStruct((R * 24,), jnp.int32)
  a2ta_spec = jax.ShapeDtypeStruct((R * 24,), jnp.int32)
  r_sm_spec = jax.ShapeDtypeStruct((R,), jnp.float32)
  for conf_gc, bound in ((_opendde_v2_gc('none'), 30.0), (gc, 26.0)):
    def conf_fn(s_in, s_tr, z_tr, rep, a2t, a2ta, sm, conf_gc=conf_gc):
      return opendde_confidence.OpenDDEConfidenceHead(
          C_S, C_Z, C_IN, conf_gc)(s_in, s_tr, z_tr, rep, a2t, a2ta, sm)

    conf_t = hk.transform(conf_fn)
    conf_params = jax.eval_shape(conf_t.init, key, s_in_spec, s_res_spec, z_res_spec,
                                 rep_spec, a2t_spec, a2ta_spec, r_sm_spec)
    conf_out = jax.eval_shape(conf_t.apply, conf_params, key, s_in_spec, s_res_spec, z_res_spec,
                              rep_spec, a2t_spec, a2ta_spec, r_sm_spec)
    assert conf_out['predicted_aligned_error_logits'].dtype == jnp.float32
    assert conf_out['predicted_lddt'].dtype == jnp.float32
    conf_peak_gib = _jaxpr_peak_bytes(
        conf_t.apply, conf_params, key, s_in_spec, s_res_spec, z_res_spec, rep_spec,
        a2t_spec, a2ta_spec, r_sm_spec) / _GIB
    assert conf_peak_gib < bound, (
        f'4ndz OpenDDEConfidenceHead ({conf_gc.bfloat16}) peak {conf_peak_gib:.2f} GiB >= {bound} GiB')


def test_opendde_confidence_head_plddt_and_dtype_parity():
  rng = np.random.default_rng(31)
  R, C_S, C_Z, C_IN = 5, 32, 32, 16
  a2t = jnp.asarray([0, 0, 1, 2, 2, 2, 3, 4, 4], dtype=jnp.int32)
  a2ta = jnp.asarray([0, 3, 1, 0, 2, 5, 4, 0, 1], dtype=jnp.int32)
  s_in = jnp.array(rng.normal(scale=0.3, size=(R, C_IN)), jnp.float32)
  s_tr = jnp.array(rng.normal(scale=0.3, size=(R, C_S)), jnp.float32)
  z_tr = jnp.array(rng.normal(scale=0.3, size=(R, R, C_Z)), jnp.float32)
  rep = jnp.array(rng.normal(scale=2.0, size=(R, 3)), jnp.float32)
  sm = jnp.ones((R,), jnp.float32)

  gc_f32 = _opendde_v2_gc('none')
  gc_bf16 = _opendde_v2_gc('all')

  def mk(gc):
    return hk.transform(
        lambda si, st_, zt, rp, t1, t2, m: opendde_confidence.OpenDDEConfidenceHead(
            C_S, C_Z, C_IN, gc, n_blocks=1)(si, st_, zt, rp, t1, t2, m))

  fn_f32, fn_bf16 = mk(gc_f32), mk(gc_bf16)
  params = fn_f32.init(jax.random.PRNGKey(0), s_in, s_tr, z_tr, rep, a2t, a2ta, sm)
  params_bf = fn_bf16.init(jax.random.PRNGKey(0), s_in.astype(jnp.bfloat16),
                           s_tr.astype(jnp.bfloat16), z_tr.astype(jnp.bfloat16),
                           rep, a2t, a2ta, sm)
  assert set(params.keys()) == set(params_bf.keys())
  params = jax.tree.map(
      lambda a: jnp.array(rng.normal(scale=0.1, size=a.shape), dtype=a.dtype), params)
  out_f32 = jax.jit(fn_f32.apply)(params, jax.random.PRNGKey(1), s_in, s_tr, z_tr, rep, a2t, a2ta, sm)
  out_bf16 = jax.jit(fn_bf16.apply)(
      params, jax.random.PRNGKey(1), s_in.astype(jnp.bfloat16),
      s_tr.astype(jnp.bfloat16), z_tr.astype(jnp.bfloat16), rep, a2t, a2ta, sm)
  for k in ('predicted_aligned_error_logits', 'predicted_lddt_logits', 'predicted_lddt'):
    assert out_bf16[k].dtype == jnp.float32
    np.testing.assert_allclose(out_bf16[k], out_f32[k], rtol=5e-2, atol=5e-2)

  # Direct mathematical check of token-level pLDDT projection vs legacy per-atom gather.
  s_single = jnp.array(rng.normal(size=(R, C_S)), jnp.float32)
  w = jnp.array(rng.normal(scale=0.2, size=(24, C_S, 50)), jnp.float32)
  legacy = jnp.einsum('nc,ncb->nb', s_single[a2t], w[a2ta])
  fast = jnp.einsum('rc,kcb->rkb', s_single, w)[a2t, a2ta]
  np.testing.assert_allclose(fast, legacy, rtol=1e-6, atol=1e-6)


def test_slab_pairformer_parity(monkeypatch):
  # Force slabbing on a small non-divisible length (N=11, C=16) so every slabbed
  # path (TriangleMultiplication, GridSelfAttention row+col, pair_transition,
  # single_pair_logits_norm) is verified for exact parameter-tree and numerical parity.
  rng = np.random.default_rng(19)
  N, C = 11, 16
  ref_cfg = pairformer_modules.PairFormerIteration.Config(
      num_layer=1,
      pair_attention=pairformer_modules.GridSelfAttention.Config(num_head=2),
      single_attention=diffusion_transformer.SelfAttentionConfig(num_head=2),
      pair_transition=pairformer_modules.TransitionBlock.Config(num_intermediate_factor=2),
      single_transition=pairformer_modules.TransitionBlock.Config(num_intermediate_factor=4))

  for bf16 in ('none', 'all'):
    gc = _opendde_v2_gc(bf16)
    gc.pair_attention_chunk_size = ((None, 4),)
    gc.pair_transition_shard_spec = ((None, 4),)
    dtype = utils.compute_dtype(gc)

    z = jnp.array(rng.normal(scale=0.3, size=(N, N, C)), dtype)
    s = jnp.array(rng.normal(scale=0.3, size=(N, C)), dtype)
    sm = jnp.ones((N,), dtype)
    pm = sm[:, None] * sm[None, :]
    bias = jnp.array(rng.normal(scale=0.1, size=(N, N)), jnp.float32)

    def run(zz, ss):
      with utils.bfloat16_context():
        return pairformer_modules.PairFormerIteration(
            ref_cfg, gc, with_single=True, name='trunk_pairformer')(
                zz, pm, single_act=ss, seq_mask=sm, extra_pair_bias=bias)

    fn = hk.transform(run)
    # Reference: no blocking, no slabbing
    monkeypatch.setattr(pairformer_modules, 'TRIMUL_BLOCK_BYTES', 1 << 60)
    monkeypatch.setattr(pairformer_modules, 'TRIMUL_SLAB_PAIR_BYTES', 1 << 60)
    params_ref = fn.init(jax.random.PRNGKey(0), z, s)
    params_ref = jax.tree.map(
        lambda a: jnp.array(rng.normal(scale=0.1, size=a.shape), dtype=a.dtype),
        params_ref)
    z_ref, s_ref = jax.jit(fn.apply)(params_ref, jax.random.PRNGKey(1), z, s)

    # Slabbed: force blocked+slabbed trimul, slabbed GridSelfAttention, in-place
    # pair_transition, and sharded single_pair_logits_norm.
    monkeypatch.setattr(pairformer_modules, 'TRIMUL_BLOCK_BYTES', 0)
    monkeypatch.setattr(pairformer_modules, 'TRIMUL_SLAB_PAIR_BYTES', 0)
    monkeypatch.setattr(pairformer_modules, 'TRIMUL_SLAB_BYTES', 1)
    # Use small channel_block that divides C=16
    ref_cfg_slab = pairformer_modules.PairFormerIteration.Config(
        num_layer=1,
        triangle_multiplication_outgoing=pairformer_modules.TriangleMultiplication.Config(
            equation='ikc,jkc->ijc', channel_block=4),
        triangle_multiplication_incoming=pairformer_modules.TriangleMultiplication.Config(
            equation='kjc,kic->ijc', channel_block=4),
        pair_attention=pairformer_modules.GridSelfAttention.Config(num_head=2),
        single_attention=diffusion_transformer.SelfAttentionConfig(num_head=2),
        pair_transition=pairformer_modules.TransitionBlock.Config(num_intermediate_factor=2),
        single_transition=pairformer_modules.TransitionBlock.Config(num_intermediate_factor=4))

    def run_slab(zz, ss):
      with utils.bfloat16_context():
        return pairformer_modules.PairFormerIteration(
            ref_cfg_slab, gc, with_single=True, name='trunk_pairformer')(
                zz, pm, single_act=ss, seq_mask=sm, extra_pair_bias=bias)

    fn_slab = hk.transform(run_slab)
    params_slab = fn_slab.init(jax.random.PRNGKey(0), z, s)
    assert set(params_slab.keys()) == set(params_ref.keys())
    for k in params_ref:
      assert set(params_slab[k].keys()) == set(params_ref[k].keys())
      for p in params_ref[k]:
        assert params_slab[k][p].shape == params_ref[k][p].shape

    z_slab, s_slab = jax.jit(fn_slab.apply)(params_ref, jax.random.PRNGKey(1), z, s)
    assert z_slab.dtype == dtype
    assert s_slab.dtype == dtype
    tol = 2e-5 if bf16 == 'none' else 3e-2
    np.testing.assert_allclose(np.asarray(z_slab, np.float32), np.asarray(z_ref, np.float32),
                               rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(s_slab, np.float32), np.asarray(s_ref, np.float32),
                               rtol=tol, atol=tol)


def test_model_structural_expand_refine_respects_bfloat16():
  # Verify Model._structural_expand_refine does not force FP32 when bfloat16='all'.
  import types
  R, S, C_S, C_Z, C_IN = 4, 6, 32, 32, 16
  for bf16 in ('none', 'all'):
    cfg = model_registry.get('opendde_v2').configure(af3_model.Model.Config())
    cfg.global_config.bfloat16 = bf16
    cfg.global_config.flash_attention_implementation = 'xla'
    cfg.global_config.glu_kernel = 'xla'
    cfg.evoformer.seq_channel = C_S
    cfg.evoformer.pair_channel = C_Z
    dtype = utils.compute_dtype(cfg.global_config)

    emb = {
        'target_feat': jnp.zeros((R, C_IN), dtype),
        'single': jnp.zeros((R, C_S), dtype),
        'pair': jnp.zeros((R, R, C_Z), dtype),
    }
    res_batch = types.SimpleNamespace(
        token_features=types.SimpleNamespace(
            residue_index=jnp.arange(R, dtype=jnp.int32),
            asym_id=jnp.zeros((R,), dtype=jnp.int32),
        )
    )
    struct_data = {
        'structbook/parent_residue_idx': jnp.asarray([0, 0, 1, 2, 2, 3], jnp.int32),
        'structbook/subtoken_role_id': jnp.asarray([1, 2, 0, 1, 2, 1], jnp.int32),
        'structbook/prev_parent_residue_idx': jnp.asarray([-1, -1, 0, 1, 1, 2], jnp.int32),
        'structbook/next_parent_residue_idx': jnp.asarray([1, 1, 2, 3, 3, -1], jnp.int32),
    }
    struct_mask = jnp.ones((S,), jnp.float32)

    fn = hk.transform(lambda: af3_model.Model(cfg)._structural_expand_refine(
        emb, res_batch, struct_data, struct_mask))
    params = fn.init(jax.random.PRNGKey(0))
    s_st, z_st, tf_st, attn_b = jax.jit(fn.apply)(params, jax.random.PRNGKey(1))
    assert s_st.dtype == dtype
    assert z_st.dtype == dtype
    assert tf_st.dtype == dtype
    assert attn_b.dtype == jnp.float32
