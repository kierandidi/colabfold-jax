"""colabfold-kernels' fused Pallas kernels under every model here (--fused_kernels).

THE KERNELS ARE MILOT MIRDITA'S (`colabfold-kernels`, MIT), and so is this glue: it is ColabFold's
`colabfold/alphafold3/{pairformer_kernels,attention,layer_norm,tokamax_shim}.py` (MIT, the af3-preview branch) brought
here so `run_alphafold.py` can run the same kernels without ColabFold. It is routing only - no maths lives here:

  * the pairformer's hooks in `network/modules.py` (PACKED_ATTENTION, PAIR_PROJECTIONS, TRIMUL_KERNELS, GLU_TRANSITION,
    PAD_KEEP): packed triangle attention between LayerNorm-fused projections, the LayerNorm-fused triangle
    multiplication, the fused transition;
  * every other attention and gated linear unit, which the model reaches through `tokamax.*`: those names are rebound
    in the calling modules to the functions below, which take colabfold-kernels where it has a kernel for the shape,
    then the real tokamax, then XLA;
  * LayerNorm on a half-precision activation, through a haiku interceptor (`layer_norm_interceptor`).

PALLAS ONLY: nothing here reaches colabfold-cuda-kernels. ColabFold also installs that package's diffusion megakernel
and, with --use-inexact-kernels, FP8 attention slots and a cuBLASLt contraction; those are left out on purpose, so
what this measures is the Pallas kernels alone.
"""

from __future__ import annotations

import functools
import importlib.util
import math
import types

import numpy as np

_REAL = None     # the real tokamax, for what the kernels decline
# A token-transformer block as five tiled Pallas kernels (diffusion_transformer._kernel_block, colabfold_kernels.row_gemm).
# OFF: measured and slower than what XLA makes of the block once the weights are hoisted - a tiled Pallas GEMM of 512
# rows is several times cuBLAS's, more than the launches it saves. OpenBind-0 on a GH200, warm: 512 tokens 1.48 s
# without it and 1.54 with; 6MRR 0.43 / 0.54; 5CAJ with its alignment 0.97 / 1.04 (same structures, 0.04-0.2 A).
TOKEN_BLOCK_KERNELS = False
# LayerNorm goes to the fused kernel from this many elements (a 128-token pair of 128 channels is 2 M)
MIN_LAYER_NORM_SIZE = 1 << 21
# the modules that call tokamax.dot_product_attention / gated_linear_unit
_CALLERS = ('alphafold3.model.network.modules', 'alphafold3.model.components.attention',
            'alphafold3.model.network.diffusion_transformer')


def installed() -> bool:
    """True if colabfold-kernels has the fused-op registry this needs (0.11 on). Imports nothing heavy."""
    return (importlib.util.find_spec('colabfold_kernels') is not None
            and importlib.util.find_spec('colabfold_kernels.fused_ops') is not None)


@functools.lru_cache(maxsize=None)
def _tokamax_runs_here() -> bool:
    """tokamax serves sm_80+ NVIDIA only."""
    import jax  # pylint: disable=g-import-not-at-top
    try:
        return float(jax.devices()[0].compute_capability) >= 8.0
    except Exception:  # pylint: disable=broad-except
        return False


def _next(name: str, why: str):
    """Hand on what the kernels decline: tokamax if it runs here, else XLA."""
    del why
    if _REAL is not None and _tokamax_runs_here():
        return getattr(_REAL, name)
    return _XLA[name]


NEG = -1e9


def _flatten_batch(x):
    """(..., seq, heads, dim) -> [batch, seq, heads, dim], with the batch flattened."""
    import jax.numpy as jnp

    lead = tuple(x.shape[:-3])
    return jnp.reshape(x, (int(np.prod(lead)) if lead else 1,) + x.shape[-3:]), lead


def _mask_bias(mask, batch: int, keys: int, dtype):
    """alphafold3's boolean mask -> ColabFold's additive [batch, 1, 1, S_kv]."""
    import jax.numpy as jnp

    if mask is None:
        return jnp.zeros((batch, 1, 1, keys), dtype)
    mask = jnp.asarray(mask)
    flat = jnp.reshape(mask, (-1, mask.shape[-1]))
    if flat.shape[0] not in (1, batch):
        flat = flat[:1]
    flat = jnp.broadcast_to(flat, (batch, mask.shape[-1]))
    if flat.shape[-1] != keys:
        flat = jnp.broadcast_to(flat[..., :1], (batch, keys))
    return jnp.where(flat, 0.0, NEG).astype(dtype)[:, None, None, :]


def _nonbatched_bias(bias, heads: int, queries: int, keys: int, dtype):
    """alphafold3's (..., heads, q, k) bias -> ColabFold's shared [heads, q, k]."""
    import jax.numpy as jnp

    if bias is None:
        return None
    bias = jnp.asarray(bias)
    if bias.ndim > 3:
        lead = int(np.prod(bias.shape[:-3]))
        if lead != 1:
            return None  # per-row bias: the kernel only takes a shared one
        bias = jnp.reshape(bias, bias.shape[-3:])
    bias = jnp.broadcast_to(bias, (heads, queries, keys))
    return bias.astype(dtype)


def colabfold_attention(q, k, v, *, mask=None, bias=None, implementation=None, scale=None,
                        kernel=None, seq_major=False):
    """alphafold3's attention signature, computed by ColabFold's kernel.

    seq_major says the kernel reads (batch, seq, heads, dim) as alphafold3 hands it
    over, so q/k/v and the output need no transpose.
    """
    import jax.numpy as jnp

    if kernel is None:
        from colabfold_kernels.tri_flash import pallas_attention as kernel  # pylint: disable=g-import-not-at-top

        seq_major = False

    qh, lead = _flatten_batch(q)
    kh, _ = _flatten_batch(k)
    vh, _ = _flatten_batch(v)
    batch, queries, heads, dim = qh.shape
    keys = kh.shape[1]
    if not seq_major:
        qh, kh, vh = (jnp.swapaxes(x, 1, 2) for x in (qh, kh, vh))

    nonbatched = _nonbatched_bias(bias, heads, queries, keys, qh.dtype)
    if nonbatched is None and bias is not None:
        return None  # caller falls back
    if scale is None:
        scale = dim ** -0.5

    out = kernel(qh, kh, vh, _mask_bias(mask, batch, keys, qh.dtype), nonbatched, scale)
    if not seq_major:
        out = jnp.swapaxes(out, 1, 2)
    return jnp.reshape(out, lead + (queries, heads, dim))


def dot_product_attention(q, k, v, *, mask=None, bias=None, implementation=None,
                          scale=None, **kwargs):
    if kwargs:
        raise TypeError(f"the tokamax shim does not implement {sorted(kwargs)}")
    from colabfold_kernels import dispatch as _dispatch, fused_ops


    # alphafold3 hands attention over seq-major, so prefer the kernel that reads it
    # that way and leave q/k/v where they are
    dispatch = _dispatch()
    seq_major = True
    kernel = fused_ops.attention(dispatch, q.dtype, q.shape[-1], v.shape[-1], layout="seq")
    if kernel is None:
        seq_major = False
        kernel = fused_ops.attention(dispatch, q.dtype, q.shape[-1], v.shape[-1])
    if kernel is not None:
        out = colabfold_attention(q, k, v, mask=mask, bias=bias, scale=scale,
                                  kernel=kernel, seq_major=seq_major)
        if out is not None:
            return out
        why = "the kernel takes a shared bias only"
    else:
        why = f"no kernel for {q.dtype} at head dim {q.shape[-1]}"
    return _next("dot_product_attention", why)(
        q, k, v, mask=mask, bias=bias, implementation=implementation, scale=scale)


def gated_linear_unit(x, weights, activation=None, precision=None, **kwargs):
    """``activation(x @ weights[:, 0]) * (x @ weights[:, 1])``, as tokamax defines it."""
    if kwargs:
        raise TypeError(f"the tokamax shim does not implement {sorted(kwargs)}")
    import jax.numpy as jnp

    from colabfold_kernels import dispatch as _dispatch, fused_ops

    channels, two, out_dim = weights.shape
    kernel = fused_ops.gated_dual_proj(_dispatch(), x.dtype, activation)
    if kernel is None or two != 2 or channels % 32 or out_dim % 32:
        return _next("gated_linear_unit",
                     f"no kernel for {x.dtype} at [{channels}, {two}, {out_dim}]")(
            x=x, weights=weights, activation=activation, precision=precision)

    from alphafold3.model.components import unrolled_stack  # pylint: disable=g-import-not-at-top
    gate, projection = unrolled_stack.outside(lambda w: (w[:, 0, :], w[:, 1, :]), weights)
    zero = jnp.zeros((out_dim,), jnp.float32)
    lead = x.shape[:-1]
    flat = jnp.reshape(x, (-1, channels))
    keep = jnp.ones((flat.shape[0],), x.dtype)
    out = kernel(flat, projection, zero, gate, zero, keep, split=False)
    return jnp.reshape(out, lead + (out_dim,))


def _xla_attention(q, k, v, *, mask=None, bias=None, implementation=None, scale=None):
    """jax's own attention, which already takes alphafold3's (..., seq, heads, dim)."""
    import jax

    return jax.nn.dot_product_attention(q, k, v, bias=bias, mask=mask, scale=scale)


def _xla_gated_linear_unit(x, weights, activation=None, precision=None):
    import jax.numpy as jnp

    gate = jnp.einsum("...k,kp->...p", x, weights[:, 0, :])
    projection = jnp.einsum("...k,kp->...p", x, weights[:, 1, :])
    return (activation(gate) if activation is not None else gate) * projection


_XLA = {"dot_product_attention": _xla_attention,
        "gated_linear_unit": _xla_gated_linear_unit}


# the triangle contraction of incoming edges, as alphafold3 writes it channel-major
INCOMING = "ckj,cki->cij"


# FP8 for the triangle multiplication's projection and contraction (colabfold_kernels.fp8_tri): 'auto' takes it where
# colabfold-cuda does (8-bit MMAs, compute capability 8.9 on: L4, RTX, Blackwell; not Hopper, where its FP8 forms
# measured slower), True/False force it. An approximation: off, the fold is the one an A100 makes. Set before install().
FP8 = 'auto'


def _hadamard(d):
    """The orthonormal d x d Sylvester Hadamard matrix, d a power of two."""
    import numpy as np  # pylint: disable=g-import-not-at-top
    h = np.ones((1, 1))
    while h.shape[0] < d:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(d)


def fp8_on() -> bool:
    """FP8 here: FP8 itself, or under 'auto' an NVIDIA card of compute capability 8.9 on other than Hopper."""
    from colabfold_kernels import fp8_tri  # pylint: disable=g-import-not-at-top
    if FP8 != 'auto':
        return bool(FP8) and fp8_tri.available()
    from colabfold_kernels.device import compute_capability  # pylint: disable=g-import-not-at-top
    return fp8_tri.available() and compute_capability() // 10 != 9


def _install_pairformer(enable: bool = True) -> bool:
    """Set modules' pairformer hooks from colabfold_kernels.fused_ops, or clear them; False when nothing was set."""
    from alphafold3.model.network import modules  # pylint: disable=g-import-not-at-top
    modules.PACKED_ATTENTION = modules.PAIR_PROJECTIONS = modules.TRIMUL_KERNELS = modules.GLU_TRANSITION = None
    modules.PACKED_HALF = False
    modules.PAD_KEEP = False
    if not enable:
        return False
    try:
        from colabfold_kernels import dispatch, fused_ops
    except ImportError:
        return False
    # trim_padding: the packed attention skips the key blocks, query blocks and rows the bucket's padding adds; the
    # pairformer masks padding everywhere downstream, so the zeros it leaves in padded rows are never read
    config = dict(dispatch(), fp8=fp8_on(), trim_padding=True)

    def pair_projections(dtype, channels, num_head, head_dim):
        project = fused_ops.ln_projection(config, dtype, channels, num_head * head_dim)
        output_projection = fused_ops.output_projection(config, dtype, num_head * head_dim, channels)
        if project is None or output_projection is None:
            return None

        def ln_projection(x, ln_scale, ln_offset, w, wb, *keep, seq_len=None, rows=None):
            f8_slots, f8_scales = (), None
            if fp8_on():
                # the slots the attention reads in e4m3 (fused_ops.fp8_attention_slots: q pre-scaled and k for Milot's
                # Mosaic GPU kernel on sm_12x, k and v for Triton's), as ColabFold's AF2 asks for them; the pair is
                # square, so its key length is its side
                f8 = fused_ops.fp8_attention_slots(config, dtype, head_dim, seq_len or int(round(x.shape[0] ** 0.5)))
                if f8:
                    f8_slots, f8_scales = f8
                    if 1 in f8_slots and head_dim & (head_dim - 1) == 0:
                        # q and k rotated by one Hadamard per head: the logits as before, the outliers e4m3 rounds
                        # spread out (AF2's modules.py)
                        import jax.numpy as jnp  # pylint: disable=g-import-not-at-top
                        c = w.shape[1]
                        hd = jnp.asarray(_hadamard(head_dim), jnp.float32)
                        rot = lambda m: (m.astype(jnp.float32).reshape(c, num_head, head_dim) @ hd).reshape(
                            c, num_head * head_dim).astype(m.dtype)
                        w = jnp.stack([rot(w[0]), rot(w[1]), w[2], w[3]])
            # rows (start, slab): the slab's rows of the whole pair x, read in place
            extra, kw = (keep, {}) if rows is None else ((keep[0] if keep else None, rows[0]), {'slab': rows[1]})
            p, bias, *kv = project(x, ln_scale, ln_offset, w, wb, *extra, f8_slots=f8_slots, f8_scales=f8_scales, **kw)
            return p, bias, kv[0] if kv else None

        return ln_projection, output_projection

    def trimul_kernels(dtype, channels, hidden):
        from colabfold_kernels import fp8_tri  # pylint: disable=g-import-not-at-top
        project = fused_ops.ln_gated_dual_proj(config, dtype, channels, hidden)
        bf16_epilogue = fused_ops.trimul_epilogue_ln(config, dtype)
        if project is None or bf16_epilogue is None:
            return None

        def epilogue(x_cm, x, *args, **kwargs):
            # the e4m3 epilogue (fp8_tri.epilogue: both LayerNorms in the kernel, no statistics pass) with the FP8 product
            if x.shape[0] >= 8192 and fp8_tri.epilogue_supported(x.shape[0], x_cm.shape[0], x.shape[1], args[4].shape[1]):
                if fp8_on():
                    return fp8_tri.epilogue(x_cm, x, *args, **kwargs)
                if fp8_tri.bf16_epilogue_wins(x_cm.shape[0], x.shape[1]):
                    # ...or the same kernel in bfloat16 where it beats the epilogue and its statistics pass
                    return fp8_tri.epilogue(x_cm, x, *args, fp8=False, **kwargs)
            return bf16_epilogue(x_cm, x, *args, **kwargs)
        # the contraction over the bucket's live tokens only; the projection then writes nothing past them
        live_con = fused_ops.live_contraction(config, dtype)

        def contract(x, ln_scale, ln_offset, wp, bp, wg, bg, mask, *, equation):
            import jax.numpy as jnp
            if fp8_on() and fp8_tri.supported(x.shape[0], channels, hidden) and x.shape[0] == x.shape[1]:
                # the projection and the contraction on e4m3 MMAs (colabfold_kernels.fp8_tri, Pallas), as colabfold-cuda
                # runs them on these cards: incoming edges read the pair transposed, and their right operand is the
                # product's left
                incoming = equation == INCOMING
                a, b = fp8_tri.project(x, ln_scale, ln_offset, wp, bp, wg, bg, mask, transpose=incoming)
                return fp8_tri.contract(b, a) if incoming else fp8_tri.contract(a, b)
            if live_con is not None:
                live_contract, align = live_con
                last = lambda alive: jnp.max(jnp.where(alive, jnp.arange(alive.shape[0]) + 1, 0))
                live = jnp.maximum(last(jnp.any(mask > 0, axis=1)), last(jnp.any(mask > 0, axis=0)))
                inside = jnp.arange(x.shape[0]) < -(-live // align) * align
                keep = jnp.where(inside[:, None] & inside[None, :], mask, -1).astype(mask.dtype)
                a, b = project(x.reshape(-1, channels), ln_scale, ln_offset, wp, bp, wg, bg, keep.reshape(-1))
                a, b = a.reshape(hidden, *x.shape[:2]), b.reshape(hidden, *x.shape[:2])
                # incoming: b's [c, k, i] is the left operand
                return live_contract(b, a, live, incoming=True) if equation == INCOMING else live_contract(a, b, live)
            a, b = project(x.reshape(-1, channels), ln_scale, ln_offset, wp, bp, wg, bg, mask.reshape(-1))
            # float16 (sm_70/75) sums of N products overflow it: float32, which the epilogue reads as it is
            return jnp.einsum(equation, a.reshape(hidden, *x.shape[:2]), b.reshape(hidden, *x.shape[:2]),
                              preferred_element_type=jnp.float32 if x.dtype == jnp.float16 else None)

        return contract, epilogue

    modules.PACKED_ATTENTION = lambda dtype, head_dim: fused_ops.packed_attention(config, dtype, head_dim, head_dim)
    # (the A100 only: IntelliFold-2 at 512 tokens 9.83 -> 9.64 s and OpenDDE 8.46 -> 8.22 s there; on a GH200
    #  IntelliFold-2 4.57 -> 4.65 s, OpenDDE 3.79 -> 3.74 s)
    from colabfold_kernels.device import compute_capability  # pylint: disable=g-import-not-at-top
    modules.PACKED_HALF = bool(fused_ops.half_attention(config)) and compute_capability() == 80
    modules.PAIR_PROJECTIONS = pair_projections
    modules.TRIMUL_KERNELS = trimul_kernels
    def glu_transition(dtype, channels, hidden):
        kernel = fused_ops.glu_transition(config, dtype, channels, hidden)
        from colabfold_kernels import fp8_glu  # pylint: disable=g-import-not-at-top
        if kernel is None or not fp8_on():
            return kernel

        def transition(x, *args, **kwargs):
            # e4m3 MMAs (colabfold_kernels.fp8_glu, Pallas) where colabfold-cuda takes its FP8 transition
            if fp8_glu.supported(channels, hidden, x.size // channels) and x.size // channels >= 8192:
                return fp8_glu.glu_transition(x, *args, **kwargs)
            return kernel(x, *args, **kwargs)
        return transition

    modules.GLU_TRANSITION = glu_transition
    # the projections, the epilogue and the transition skip padded row blocks given the pair mask
    modules.PAD_KEEP = True
    return True


def _fused(module, x):
    """The kernel's answer, or None when it cannot serve this layer norm."""
    import haiku as hk  # pylint: disable=g-import-not-at-top
    import jax.numpy as jnp

    from colabfold_kernels import dispatch as _dispatch, fused_ops

    half = x.dtype in (jnp.bfloat16, jnp.float16)
    # (a small activation - a diffusion transformer's tokens or atoms - stays with XLA, which fuses the normalisation
    #  into what reads it: as a kernel of its own it is one more launch a block, 74 a sampling step for OpenBind-0)
    if x.size < MIN_LAYER_NORM_SIZE:
        return None
    if half and not getattr(module, "upcast", False):
        return None  # the kernel always normalises in float32
    if module.param_axis not in (None, (-1,), [-1]):
        return None
    kernel = fused_ops.layer_norm(_dispatch(), x.dtype)
    if kernel is None:
        return None

    # alphafold3 creates these after its upcast, so they are float32 in the checkpoint
    channels = x.shape[-1]
    scale = (hk.get_parameter("scale", (channels,), jnp.float32, init=module.scale_init)
             if module._temp_create_scale else jnp.ones((channels,), jnp.float32))
    offset = (hk.get_parameter("offset", (channels,), jnp.float32, init=module.offset_init)
              if module._temp_create_offset else jnp.zeros((channels,), jnp.float32))
    return kernel(x, scale, offset, eps=module.eps)


def layer_norm_interceptor(next_fun, args, kwargs, context):
    """Hand alphafold3's LayerNorm calls to the kernel, or pass them through."""
    from alphafold3.model.components import haiku_modules as hm  # pylint: disable=g-import-not-at-top

    if (context.method_name == "__call__" and isinstance(context.module, hm.LayerNorm)
            and len(args) == 1 and not kwargs):
        out = _fused(context.module, args[0])
        if out is not None:
            return out
    return next_fun(*args, **kwargs)


def _token_attention(dtype, key_dim, value_dim):
    """diffusion_transformer.TOKEN_ATTENTION: the flash kernel over one sequence's (S, heads, dim) q, k and v."""
    from colabfold_kernels import dispatch as _dispatch, fused_ops  # pylint: disable=g-import-not-at-top
    kernel = fused_ops.attention(_dispatch(), dtype, key_dim, value_dim, layout="seq")
    if kernel is None:
        return None

    def attention(q, k, v, mask, pair_logits, scale):
        return colabfold_attention(q, k, v, mask=mask > 0, bias=pair_logits, scale=scale, kernel=kernel, seq_major=True)
    return attention


def _token_packed(dtype, head_dim):
    """diffusion_transformer.TOKEN_PACKED: the packed attention kernel, without the pairformer's padding trim."""
    from colabfold_kernels import dispatch as _dispatch, fused_ops  # pylint: disable=g-import-not-at-top
    return fused_ops.packed_attention(dict(_dispatch(), trim_padding=False), dtype, head_dim, head_dim)


def _token_packed_half(rows, head_dim):
    """diffusion_transformer.TOKEN_PACKED_HALF: the packed kernel's ready bias where its softmax runs in float16."""
    from colabfold_kernels import dispatch as _dispatch, fused_ops, packed_attn  # pylint: disable=g-import-not-at-top
    config = dict(_dispatch(), trim_padding=False)
    from colabfold_kernels.device import compute_capability  # pylint: disable=g-import-not-at-top
    # (the A100 only: OpenBind-0 at 512 tokens 2.28 -> 2.25 s there, 1.19 -> 1.21 s on a GH200)
    if not fused_ops.half_attention(config) or compute_capability() != 80:
        return None
    stride = packed_attn.bias_stride(rows)

    def ready(bias):
        import jax.numpy as jnp
        half = (bias.astype(jnp.float32) * -packed_attn.LOG2E).astype(jnp.float16)
        return jnp.pad(half, ((0, 0), (0, 0), (0, stride - rows)))
    return ready


def _atom_attention(dtype, key_dim, value_dim):
    """diffusion_transformer.ATOM_ATTENTION: the flash kernel over (1, heads, S, dim) with a bias a head."""
    from colabfold_kernels import dispatch as _dispatch, fused_ops  # pylint: disable=g-import-not-at-top
    return fused_ops.attention(_dispatch(), dtype, key_dim, value_dim, layout="heads")


def _atom_local_attention(queries, keys, head_dim):
    """diffusion_transformer.ATOM_LOCAL_ATTENTION: the atom attention reading its key windows by index (local_attn)."""
    from colabfold_kernels.device import compute_capability  # pylint: disable=g-import-not-at-top
    try:
        from colabfold_kernels import local_attn  # pylint: disable=g-import-not-at-top
    except ImportError:
        return None
    # (the A100: 88 -> 56 us a call, the gathers it saves included; OpenBind-0 1.95 -> 1.93 s, Protenix-2 3.83 -> 3.78 s at 512
    #  tokens; level on a GH200, where the flash kernel is not the bottleneck)
    if compute_capability() != 80 or not local_attn.supported(queries, keys, head_dim):
        return None
    return local_attn.local_attention


def install(enable: bool = True) -> bool:
    """Put colabfold-kernels under the model, or take it out again. True when the kernels are in.

    Call before the model is traced. Rebinding is by module attribute, so it holds for every later trace and is undone
    by install(False).
    """
    global _REAL
    import importlib  # pylint: disable=g-import-not-at-top
    callers = [importlib.import_module(name) for name in _CALLERS]
    if _REAL is None:
        _REAL = callers[0].tokamax if not isinstance(callers[0].tokamax, types.SimpleNamespace) else None
    from alphafold3.model.network import diffusion_head, diffusion_transformer  # pylint: disable=g-import-not-at-top
    from alphafold3.model.components import unrolled_stack  # pylint: disable=g-import-not-at-top
    diffusion_transformer.TOKEN_ATTENTION = None
    diffusion_transformer.ATOM_ATTENTION = None
    diffusion_transformer.ATOM_LOCAL_ATTENTION = None
    diffusion_head.HORN_UNROLLED = False
    diffusion_transformer.TOKEN_PACKED = None
    diffusion_transformer.TOKEN_PACKED_HALF = None
    diffusion_transformer.ATOM_HALF = None
    diffusion_transformer.ROW_GEMM = None
    unrolled_stack.HOIST = False
    unrolled_stack.reset()
    from alphafold3.af2.model import fused as af2_fused_off  # pylint: disable=g-import-not-at-top
    af2_fused_off.KERNELS = None
    if not enable or not installed():
        _install_pairformer(False)
        if _REAL is not None:
            for m in callers:
                m.tokamax = _REAL
        return False
    if not _install_pairformer(True):
        return False
    shim = types.SimpleNamespace(
        dot_product_attention=dot_product_attention, gated_linear_unit=gated_linear_unit,
        DotProductAttentionImplementation=str, _src=getattr(_REAL, '_src', None))
    for m in callers:
        m.tokamax = shim
    diffusion_transformer.TOKEN_ATTENTION = _token_attention
    diffusion_transformer.ATOM_ATTENTION = _atom_attention
    diffusion_transformer.ATOM_LOCAL_ATTENTION = _atom_local_attention
    diffusion_head.HORN_UNROLLED = True
    diffusion_transformer.TOKEN_PACKED = _token_packed
    diffusion_transformer.TOKEN_PACKED_HALF = _token_packed_half
    import jax.numpy as jnp  # pylint: disable=g-import-not-at-top
    diffusion_transformer.ATOM_HALF = jnp.float16
    if TOKEN_BLOCK_KERNELS and importlib.util.find_spec('colabfold_kernels.row_gemm') is not None:
        from colabfold_kernels import row_gemm  # pylint: disable=g-import-not-at-top
        diffusion_transformer.ROW_GEMM = row_gemm
    # AlphaFold 2 (alphafold3/af2): its own modules take colabfold-kernels through af2/model/fused.py
    from colabfold_kernels import dispatch as _dispatch  # pylint: disable=g-import-not-at-top
    from alphafold3.af2.model import fused as af2_fused  # pylint: disable=g-import-not-at-top
    af2_fused.KERNELS = dict(_dispatch())
    # the diffusion transformers' layers unrolled, their weights and the pair's logits made once a fold
    unrolled_stack.HOIST = True
    return True
