# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the
# License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# To request access to the AlphaFold 3 model parameters, follow the process set
# out at https://github.com/google-deepmind/alphafold3. You may only use these
# if received directly from Google. Use is subject to terms of use available at
# https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md

"""Diffusion transformer model."""

import os

from absl import logging
from alphafold3.common import base_config
from alphafold3.model import model_config
from alphafold3.model.atom_layout import atom_layout
from alphafold3.model.components import haiku_modules as hm
from alphafold3.model.components import unrolled_stack
from alphafold3.model.components import utils
import haiku as hk
import jax
from jax import numpy as jnp
import numpy as np
import tokamax


# ROW_GEMM: colabfold_kernels.row_gemm (the module), or None. Set by components/fused_kernels.py: a token transformer
# block of the plain kind then runs as five kernels (_kernel_block below) where it launched a few dozen.
ROW_GEMM = None

# TOKEN_ATTENTION(dtype, key_dim, value_dim) -> f(q, k, v, mask, pair_logits, scale) -> weighted average, or None.
# Set by components/fused_kernels.py (--fused_kernels): the token transformer's attention as one flash kernel in the
# activation's own half precision, where the code below makes float32 logits, a softmax and two einsums of it. q, k
# and v are (num_tokens, num_head, dim), mask (num_tokens,) and pair_logits (num_head, num_tokens, num_tokens); the
# kernel may return None for a shape it does not take.
TOKEN_ATTENTION = None
TOKEN_PACKED_MAX = 640
# TOKEN_PACKED_HALF(rows, head_dim) -> f(pair logits [heads, rows, rows]) making the packed kernel's ready float16 bias, or None
# where the kernel's softmax is not the float16 one
TOKEN_PACKED_HALF = None
TOKEN_PACKED = None  # (dtype, head_dim) -> colabfold-kernels' packed attention, or None
ATOM_HALF = None  # the half type the atom transformers run in (components/fused_kernels.py sets it), None: as given
# ...its GEMM operands and attention only: the activation each block adds into stays float32, as colabfold-cuda keeps it. The
# stack's adaptive LayerNorms read that float32 activation and hand their output on in ATOM_HALF (_ATOM_OPERAND, set while
# an atom transformer is being traced). Carried in float16 the residual itself was 1.5x the float32 run's own run-to-run
# spread at the last sampling steps and up to 1.7 A a step off above sigma 300 A (OpenBind-0, 6MRR, each step restarted from
# the float32 run's state); with a float32 residual both are at that spread.
_ATOM_OPERAND = None
ATOM_ATTENTION = None  # (dtype, key_dim, value_dim) -> the flash kernel in the heads layout, or None
# ATOM_LOCAL_ATTENTION(queries, keys, head_dim) -> f(q, k, v, idx, gather_mask, bias, *, scale), the atom attention with
# its key windows gathered inside the kernel (k and v in the queries' layout), or None
ATOM_LOCAL_ATTENTION = None


def _stack_linear(x, module_name, num_out, use_bias, bias_init=0.0, scale=None, sigmoid=False):
  """This block's Linear(x) - of x times a LayerNorm's `scale` - made for every block of its stack at once.

  The conditioning a block projects is the same in all of them, so under unrolled_stack.HOIST the first block to ask
  computes [blocks..., rows, num_out] in one product (the LayerNorm's per-block scale folded into the weights once a
  fold) and each block takes its slice: a token transformer's 144 small products a sampling step become 6. Creates
  the parameters under the names `hm.Linear(name=module_name)` would. None, before any parameter is touched, when
  this is not the case it is for (the caller then does it the plain way).
  """
  if not unrolled_stack.HOIST or x.ndim < 2 or hk.running_init():
    return None
  x_in = x
  lead, x = x.shape[:-1], x.reshape(-1, x.shape[-1])
  dtype, cs = x.dtype, x.shape[-1]
  with hk.name_scope(module_name):
    w = hk.get_parameter('weights', (cs, num_out), dtype, hk.initializers.Constant(0.0))
    b = (hk.get_parameter('bias', (num_out,), dtype, hk.initializers.Constant(bias_init))
         if use_bias else None)
  found = [unrolled_stack.root(p) for p in (w, b, scale) if p is not None]
  if any(f is None for f in found) or len({f[1] for f in found}) != 1:
    # not a layer of an unrolled stack: this block's own product, from the parameters already fetched
    y = jnp.einsum('nk,kc->nc', x if scale is None else (x.astype(jnp.float32) * scale).astype(dtype), w)
    y = y if b is None else y + b
    return (jax.nn.sigmoid(y) if sigmoid else y).reshape(lead + (num_out,))
  index = found[0][1]
  roots = [f[0] for f in found]

  def weights():
    def fold(w_all, *rest):
      rest = list(rest)
      b_all = rest.pop(0) if use_bias else None
      if scale is not None:
        w_all = rest.pop(0).astype(jnp.float32)[..., :, None] * w_all.astype(jnp.float32)
      # every block's weights side by side, [k, blocks * c]: one plain product, no batched one and no transpose
      blocks = w_all.shape[:-2]
      w_flat = jnp.moveaxis(w_all.reshape((-1, cs, num_out)), 0, 1).reshape(cs, -1)
      return w_flat.astype(dtype), None if b_all is None else b_all.reshape(-1).astype(dtype), blocks
    return unrolled_stack.outside(fold, *roots)
  w_all, b_all, blocks = unrolled_stack.shared(roots, ('weights', str(dtype)), weights)

  def project():
    # (where x was made: an atom transformer's conditioning does not depend on the sampling step, so its projections
    #  are then made once a fold; a token transformer's does, and they are made here, once a step)
    def product(x):
      y = jnp.dot(x.reshape(-1, cs), w_all)
      y = y if b_all is None else y + b_all
      return jax.nn.sigmoid(y) if sigmoid else y
    return unrolled_stack.outside(product, x_in)
  # (keyed on the caller's array: the reshape above makes a new one at every call)
  flat = int(np.ravel_multi_index(index, blocks)) * num_out
  return unrolled_stack.shared((x_in, w_all), ('project', sigmoid), project)[:, flat:flat + num_out].reshape(
      lead + (num_out,))


def _kernel_block(act, mask, pair_logits, single_cond, config, num_intermediate_factor, global_config, name):
  """One token-transformer block (attention, then transition, each added to act) as five kernels, or None.

  For the plain block only - AdaLN, gated attention with a projected output, a swish-GLU transition, AdaLN-zero on
  both, the two in sequence: not chai-1's or RoseTTAFold3's (parallel, their own norms and gates), not Boltz-2's
  transition (an extra a-to-b product), no rotary positions. The conditioning's projections come from _stack_linear
  (every block's at once); what is left of a block is:

    q, k, v and the attention gate   one tiled GEMM of AdaLN(act), the AdaLN applied to each tile it reads
    the attention                    TOKEN_ATTENTION's flash kernel
    act += zero-gate * (gated values @ out)       one tiled GEMM, the gates and the residual in its epilogue
    the GLU's hidden activation      one tiled GEMM of AdaLN(act), swish(a) * b in its epilogue
    act += zero-gate * (hidden @ out)             one tiled GEMM, likewise

  The parameters are created under the names self_attention and transition_block create them.
  """
  rg = ROW_GEMM
  model = global_config.model
  num_head = config.num_head
  if (rg is None or TOKEN_ATTENTION is None or not unrolled_stack.HOIST or hk.running_init() or act.ndim != 2
      or single_cond is None or act.dtype != jnp.bfloat16 or pair_logits is None
      or model in ('chai1', 'rosettafold3', 'boltz2') or model in model_config.SEQ_INDEX_ROPE
      or model in model_config.SWA_ROPE_ATOM_ATTENTION
      or config.key_dim is not None or config.value_dim is not None):
    return None
  n, c = act.shape
  hidden = num_intermediate_factor * c
  if not (c % num_head == 0 and rg.supported(c, 4 * c, 4, 'split') and rg.supported(c, 2 * hidden, 1, 'glu')
          and rg.supported(c, c, 1, 'gres') and rg.supported(hidden, c, 1, 'gres')):
    return None
  attention = TOKEN_ATTENTION(act.dtype, c // num_head, c // num_head)
  if attention is None:
    return None
  dtype, d = act.dtype, c // num_head

  def weight(module, shape, bias=None):
    with hk.name_scope(f'{name}{module}'):
      w = hk.get_parameter('weights', shape, dtype, hk.initializers.Constant(0.0))
      return w if bias is None else (w, hk.get_parameter('bias', bias, dtype, hk.initializers.Constant(0.0)))

  def conditioning(prefix):
    cond_hat = unrolled_stack.shared(
        (single_cond,), 'normalized', lambda: unrolled_stack.outside(_normalized, single_cond))
    with hk.name_scope(f'{name}{prefix}single_cond_layer_norm'):
      ln_scale = hk.get_parameter('scale', (single_cond.shape[-1],), jnp.float32, init=jnp.ones)
    gate = _stack_linear(cond_hat, f'{name}{prefix}single_cond_scale', c, True, scale=ln_scale, sigmoid=True)
    bias = _stack_linear(cond_hat, f'{name}{prefix}single_cond_bias', c, False, scale=ln_scale)
    zero = _stack_linear(single_cond, f'{name}{prefix}adaptive_zero_cond', c, True, bias_init=-2.0, sigmoid=True)
    return gate, bias, zero

  # attention
  gate, bias, zero = conditioning('')
  wq, bq = weight('q_projection', (c, num_head, d), (num_head, d))
  wk, wv = weight('k_projection', (c, num_head, d)), weight('v_projection', (c, num_head, d))
  wg = weight('gating_query', (c, c))
  wo = weight('transition2', (c, c))
  w_qkvg = unrolled_stack.outside(
      lambda *ws: jnp.concatenate([w.reshape(c, c) for w in ws], axis=1), wq, wk, wv, wg)
  b_qkvg = unrolled_stack.outside(
      lambda b: jnp.concatenate([b.reshape(c).astype(jnp.float32), jnp.zeros((3 * c,), jnp.float32)]), bq)
  q, k, v, value_gate = rg.row_gemm(act, w_qkvg, prep='adaln', g=gate, b=bias, epi='split', bias=b_qkvg, n_out=4,
                                    gate_last=True, name='adaln_qkvg')
  shape = (n, num_head, d)
  values = attention(q.reshape(shape), k.reshape(shape), v.reshape(shape), mask, pair_logits, d ** (-0.5))
  act = rg.row_gemm(values.reshape(n, c), wo, prep='gate', g=value_gate, epi='gres', z=zero, res=act,
                    name='attention_out')
  # transition
  gate, bias, zero = conditioning('ffw_')
  w1 = weight('ffw_transition1', (c, 2 * hidden))
  w2 = weight('ffw_transition2', (hidden, c))
  if model in model_config.MASK_TRANSITIONS:
    zero = zero * mask[:, None].astype(zero.dtype)
  h = rg.row_gemm(act, w1, prep='adaln', g=gate, b=bias, epi='glu', name='transition_up')
  return rg.row_gemm(h, w2, prep='none', epi='gres', z=zero, res=act, name='transition_down')


def _with_operand(dtype, fn):
  """fn(), traced with the atom transformers' operand type set to dtype."""
  global _ATOM_OPERAND
  before, _ATOM_OPERAND = _ATOM_OPERAND, dtype
  try:
    return fn()
  finally:
    _ATOM_OPERAND = before


def adaptive_layernorm(x, single_cond, name, global_config=None, atom=False):
  """Adaptive LayerNorm; inside an atom transformer under ATOM_HALF, its output in that type (see _ATOM_OPERAND)."""
  y = _adaptive_layernorm(x, single_cond, name, global_config, atom)
  return y.astype(_ATOM_OPERAND) if _ATOM_OPERAND is not None and y.dtype == jnp.float32 else y


def _adaptive_layernorm(x, single_cond, name, global_config=None, atom=False):
  """Adaptive LayerNorm."""
  # Adopted from Scalable Diffusion Models with Transformers
  # https://arxiv.org/abs/2212.09748
  # chai-1 differs in three ways, all measured off its traced graph:
  #   * it normalises the activation with eps=0.1, not 1e-5 (the same odd eps it
  #     uses in the OPM product norm);
  #   * it does NOT layer-norm the conditioning first, so there is no
  #     `single_cond_layer_norm` to map -- and keeping it with scale=1 would be
  #     wrong, since a LayerNorm still re-centres and re-scales;
  #   * the scale is identity-centred, `(s + 1) * x`, where AF3 uses
  #     `sigmoid(s) * x`. Both start near the identity at init, so this is
  #     invisible until the trained weights are loaded.
  chai = global_config is not None and global_config.model == 'chai1'
  # ESMFold2's ATOM blocks share two of chai's three departures -- no LayerNorm
  # on the conditioning, and an identity-centred (s + 1) scale rather than
  # sigmoid(s) -- and add two of their own: the activation is normalised with an
  # affine-free RMSNorm, and the conditioning goes through SiLU before the
  # modulation projection. Its adaln_modulation is one fused Linear to 6*d; the
  # converter splits it into the scale/bias/gate slots AF3 keeps separate.
  # ESMFold2's departures are its ATOM blocks only -- its TOKEN transformer uses
  # the ordinary AdaptiveLayerNorm (LayerNorm on the conditioning, sigmoid gate),
  # so gating on the model alone would wrongly strip single_cond_layer_norm and
  # the scale bias from 12 token blocks that do have them.
  esm = (atom and global_config is not None
         and global_config.model in model_config.SWA_ROPE_ATOM_ATTENTION)
  identity_scale = chai or esm
  if single_cond is None:
    x = hm.LayerNorm(name=f'{name}layer_norm', use_fast_variance=False)(x)
  else:
    if esm:
      x = _rms_norm(x)
    else:
      x = hm.LayerNorm(
          name=f'{name}layer_norm',
          use_fast_variance=False,
          create_scale=False,
          create_offset=False,
          eps=0.1 if chai else 1e-5,
      )(x)
    if esm:
      # (once for the conditioning, where it was made: an atom block's conditioning does not change with the sampling
      #  step, and a SiLU taken here, in the step, made everything projected from it part of the step)
      single_cond = unrolled_stack.shared(
          (single_cond,), 'silu', lambda: unrolled_stack.outside(jax.nn.silu, single_cond))
    if (not (chai or esm) and unrolled_stack.HOIST and single_cond.ndim >= 2
        and not hk.running_init()):
      # every block's conditioning at once (see _stack_linear): the conditioning's normalisation is shared, and each
      # block's LayerNorm scale is folded into its two projections
      cond_hat = unrolled_stack.shared(
          (single_cond,), 'normalized', lambda: unrolled_stack.outside(_normalized, single_cond))
      with hk.name_scope(f'{name}single_cond_layer_norm'):
        ln_scale = hk.get_parameter('scale', (single_cond.shape[-1],), jnp.float32, init=jnp.ones)
      single_scale = _stack_linear(cond_hat, f'{name}single_cond_scale', x.shape[-1], True, scale=ln_scale)
      single_bias = _stack_linear(cond_hat, f'{name}single_cond_bias', x.shape[-1], False, scale=ln_scale)
      return jax.nn.sigmoid(single_scale) * x + single_bias
    if (chai or esm) and unrolled_stack.HOIST and single_cond.ndim >= 2 and not hk.running_init():
      # chai-1 and ESMFold2's atom blocks: no LayerNorm on the conditioning and an identity-centred scale; every
      # block's two projections at once - and once a fold where the conditioning does not change with the step
      single_scale = _stack_linear(single_cond, f'{name}single_cond_scale', x.shape[-1], False)
      single_bias = _stack_linear(single_cond, f'{name}single_cond_bias', x.shape[-1], False)
      return (single_scale + 1.0) * x + single_bias
    if not (chai or esm):
      single_cond = hm.LayerNorm(
          name=f'{name}single_cond_layer_norm',
          use_fast_variance=False,
          create_offset=False,
      )(single_cond)
    single_scale = hm.Linear(
        x.shape[-1],
        initializer='zeros',
        use_bias=not identity_scale,
        name=f'{name}single_cond_scale',
    )(single_cond)
    single_bias = hm.Linear(
        x.shape[-1], initializer='zeros', name=f'{name}single_cond_bias'
    )(single_cond)
    gate = (single_scale + 1.0) if identity_scale else jax.nn.sigmoid(single_scale)
    x = gate * x + single_bias
  return x


def adaptive_zero_init(
    x, num_channels, single_cond, global_config: model_config.GlobalConfig, name,
    project=True, atom=False,
):
  """Adaptive zero init, from AdaLN-zero.

  project=False drops the output projection and keeps only the conditioning
  gate. chai-1's ATOM transformers multiply the raw concatenated heads by
  sigmoid(out_proj(cond)) and never project them -- its token transformer does
  project (`to_out`), so this is a per-call-site difference, not a model-wide one.
  """
  if not project:
    assert single_cond is not None, 'project=False only makes sense with a gate'
    cond = _stack_linear(single_cond, f'{name}adaptive_zero_cond', x.shape[-1], True, bias_init=-2.0, sigmoid=True)
    if cond is not None:
      return cond * x
    cond = hm.Linear(
        x.shape[-1],
        initializer='zeros',
        use_bias=True,
        bias_init=-2.0,
        name=f'{name}adaptive_zero_cond',
    )(single_cond)
    return jax.nn.sigmoid(cond) * x
  esm = (atom and global_config is not None
         and global_config.model in model_config.SWA_ROPE_ATOM_ATTENTION)
  if single_cond is None:
    output = hm.Linear(
        num_channels,
        initializer=global_config.final_init,
        name=f'{name}transition2',
    )(x)
  elif esm:
    # ESMFold2's atom block is `x + g * f(x)` with g taken RAW from its fused
    # adaln_modulation over silu(c) -- no sigmoid and no bias. AF3 squashes the
    # gate through sigmoid and offsets it by -2, neither of which any weight can
    # undo: sigmoid is not linear, so the converter cannot fold it away. The
    # same fused projection supplies the scale and shift in adaptive_layernorm
    # above, which is why only the gate slot needed the branch.
    output = hm.Linear(num_channels, name=f'{name}transition2')(x)
    silu_cond = unrolled_stack.shared(
        (single_cond,), 'silu', lambda: unrolled_stack.outside(jax.nn.silu, single_cond))
    cond = _stack_linear(silu_cond, f'{name}adaptive_zero_cond', output.shape[-1], False)
    if cond is None:
      cond = hm.Linear(
          output.shape[-1],
          initializer='zeros',
          use_bias=False,
          name=f'{name}adaptive_zero_cond',
      )(silu_cond)
    output = cond * output
  else:
    output = hm.Linear(num_channels, name=f'{name}transition2')(x)
    # Init to a small gain, sigmoid(-2) ~ 0.1
    cond = _stack_linear(single_cond, f'{name}adaptive_zero_cond', output.shape[-1], True, bias_init=-2.0)
    if cond is None:
      cond = hm.Linear(
          output.shape[-1],
          initializer='zeros',
          use_bias=True,
          bias_init=-2.0,
          name=f'{name}adaptive_zero_cond',
      )(single_cond)
    output = jax.nn.sigmoid(cond) * output
  return output


def _normalized(x, eps=1e-5):
  """hm.LayerNorm's normalisation without its scale and offset."""
  xf = x.astype(jnp.float32) if x.dtype in (jnp.bfloat16, jnp.float16) else x
  mean = jnp.mean(xf, axis=-1, keepdims=True)
  var = jnp.mean(jnp.square(xf - mean), axis=-1, keepdims=True)  # use_fast_variance=False
  return ((xf - mean) * jax.lax.rsqrt(var + eps)).astype(x.dtype)


def _pair_logits_from_normalized(pair_hat, num_head, dtype, create_offset):
  """`Linear(LayerNorm(pair_cond))` with the norm's scale folded into the weights.

  Creates the same parameters under the same names, so a checkpoint loads unchanged.
  """
  channels = pair_hat.shape[-1]
  # the norm creates its parameters after its upcast, so they are float32 there
  param_dtype = jnp.float32 if dtype in (jnp.bfloat16, jnp.float16) else dtype
  with hk.name_scope('pair_input_layer_norm'):
    scale = hk.get_parameter('scale', (channels,), param_dtype, init=jnp.ones)
    offset = (hk.get_parameter('offset', (channels,), param_dtype, init=jnp.zeros)
              if create_offset else None)
  with hk.name_scope('pair_logits_projection'):
    weights = hk.get_parameter('weights', (channels, num_head), dtype,
                               hm.get_initializer_scale('linear', (channels,)))
  logits = jnp.einsum('...c,ch->...h', pair_hat,
                      (scale[:, None] * weights).astype(weights.dtype))
  return logits if offset is None else logits + (offset @ weights).astype(logits.dtype)


def _trans_mask(global_config, mask):
  """The mask a transition should apply, or None -- see MASK_TRANSITIONS."""
  if global_config.model in model_config.MASK_TRANSITIONS:
    return mask
  return None


def transition_block(
    x: jnp.ndarray,
    num_intermediate_factor: int,
    global_config: model_config.GlobalConfig,
    single_cond: jnp.ndarray | None = None,
    use_glu_kernel: bool = True,
    name: str = '',
    atom: bool = False,
    mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
  """Transition Block.

  `mask` is OpenFold3's `_mask_trans`: its ConditionedTransitionBlock ends
  `a = a * mask` and every caller takes the default. See
  model_config.MASK_TRANSITIONS -- inert on an all-ones mask, live as soon as
  the token or atom axis is padded.
  """
  num_channels = x.shape[-1]
  num_intermediates = num_intermediate_factor * num_channels

  x = adaptive_layernorm(x, single_cond, name=f'{name}ffw_',
                         global_config=global_config, atom=atom)

  # Boltz-2's ConditionedTransitionBlock adds an extra multiplicative up-gate a_to_b(a)
  # on the SwiGLU output before the down-projection: b = SwiGLU(swish_gate(a)) * a_to_b(a).
  # Gated so AF3/OF3/IF2/OpenDDE (which have no a_to_b) are unchanged. Captured from the
  # normed input now because the non-kernel path below overwrites x.
  # Boltz's ConditionedTransitionBlock (adaln-conditioned, single_cond set) has the a_to_b
  # up-gate; its plain Transition (used in the diffusion single/pair conditioners, called
  # with single_cond=None) does NOT. So gate a_to_b on single_cond being present -- exactly
  # the ConditionedTransitionBlock-vs-Transition distinction -- else the conditioner
  # transitions would ask for an a_to_b param the checkpoint doesn't have.
  a_to_b = None
  merged = (global_config.model == 'boltz2' and single_cond is not None and use_glu_kernel and unrolled_stack.HOIST
            and x.ndim == 2 and not hk.running_init())
  if merged:
    # the GLU's two products and Boltz-2's up-gate as ONE product of x with the three weights side by side (put side
    # by side once a fold): a GLU kernel and a GEMM a block become one GEMM and an element-wise pass. The parameters
    # are created under the names the two modules below create them.
    with hk.name_scope(f'{name}ffw_a_to_b'):
      w3 = hk.get_parameter('weights', (num_channels, num_intermediates), x.dtype, hk.initializers.Constant(0.0))
    w1, _ = hm.haiku_linear_get_params(
        x, num_output=num_intermediates * 2, initializer='relu', name=f'{name}ffw_transition1')
    w = unrolled_stack.outside(lambda w1, w3: jnp.concatenate([w1.astype(w3.dtype), w3], axis=1), w1, w3)
    h = jnp.dot(x, w)
    # transition1's output splits as jnp.split(., 2): the activation's half, then the half it multiplies
    c = (jax.nn.swish(h[:, :num_intermediates].astype(jnp.float32)) * h[:, num_intermediates:2 * num_intermediates]
         * h[:, 2 * num_intermediates:]).astype(x.dtype)
  elif global_config.model == 'boltz2' and single_cond is not None:
    a_to_b = hm.Linear(
        num_intermediates, use_bias=False, name=f'{name}ffw_a_to_b'
    )(x)

  if merged:
    pass
  elif (use_glu_kernel and unrolled_stack.HOIST and x.ndim == 2 and not hk.running_init() and single_cond is not None
        and x.shape[0] <= TOKEN_PACKED_MAX):
    # a token block's GLU as XLA's GEMM and one element-wise pass: at these few rows a launch costs more than the
    # product, and the GLU kernel was the slower launch (OpenBind-0 on an A100: 6MRR 0.57 -> 0.54 s, 512 tokens
    # 1.95 -> 1.94 s)
    w1, _ = hm.haiku_linear_get_params(
        x, num_output=num_intermediates * 2, initializer='relu', name=f'{name}ffw_transition1')
    h = jnp.dot(x, w1.astype(x.dtype))
    c = (jax.nn.swish(h[:, :num_intermediates].astype(jnp.float32)) * h[:, num_intermediates:]).astype(x.dtype)
  elif use_glu_kernel:
    weights, _ = hm.haiku_linear_get_params(
        x,
        num_output=num_intermediates * 2,
        initializer='relu',
        name=f'{name}ffw_transition1',
    )
    # (where the weights were made: the reshape, and the two halves the kernel's shim cuts out of it, are then not
    #  repeated in every block of every sampling step)
    weights = unrolled_stack.outside(
        lambda w: jnp.reshape(w, (len(w), 2, num_intermediates)), weights)
    c = tokamax.gated_linear_unit(x=x, weights=weights, activation=jax.nn.swish)
  else:
    x = hm.Linear(
        num_intermediates * 2, initializer='relu', name=f'{name}ffw_transition1'
    )(x)
    a, b = jnp.split(x, 2, axis=-1)
    c = jax.nn.swish(a) * b

  if a_to_b is not None:
    c = c * a_to_b

  output = adaptive_zero_init(
      c, num_channels, single_cond, global_config, f'{name}ffw_', atom=atom
  )
  if mask is not None:
    output = output * mask[..., None].astype(output.dtype)
  return output


def _rms_norm(x):
  """Affine-free RMSNorm. torch's F.rms_norm(eps=None) uses finfo(dtype).eps,
  not the 1e-5 every LayerNorm in this graph uses."""
  eps = float(np.finfo(np.float32).eps)
  return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)


def _apply_rope(x, cos, sin):
  """Rotary embedding with TILED cos/sin -- [c|c], not interleaved.

  The tiling pairs with rotate_half's split-into-halves. Interleaving instead
  reads corr 0.88 on the atom encoder: high enough to look like noise, low
  enough to ruin the fold.
  """
  ro = cos.shape[-1] * 2
  c = jnp.concatenate([cos, cos], -1)[..., None, :]
  s = jnp.concatenate([sin, sin], -1)[..., None, :]
  a, b = jnp.split(x[..., :ro], 2, axis=-1)
  rot = jnp.concatenate([-b, a], -1)
  return jnp.concatenate([x[..., :ro] * c + rot * s, x[..., ro:]], -1)


def seq_index_rope(positions, head_dim, base=10000.0):
  """Sequence-index rotary tables (cos, sin), each (..., head_dim // 2).

  HelixFold3's RotaryPositionalEmbeddings: theta_i = base ** (-2i / head_dim) in
  float32, angle = position * theta. Its rotation pairs channels (2i, 2i+1); the
  converter permutes q/k columns so that `_apply_rope`'s half-split pairing
  (i, i + head_dim / 2) is the same function. See model_config.SEQ_INDEX_ROPE.
  """
  theta = 1.0 / (jnp.float32(base) ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32)
                                        / jnp.float32(head_dim)))
  angle = positions.astype(jnp.float32)[..., None] * theta
  return jnp.cos(angle), jnp.sin(angle)


def _rope_qk(q, k, rope_q, rope_k, global_config):
  """Rotate q and k: ESMFold2 RMS-normalises them first, HelixFold3 does not."""
  if global_config.model in model_config.SEQ_INDEX_ROPE:
    return _apply_rope(q, *rope_q), _apply_rope(k, *rope_k)
  return _apply_rope(_rms_norm(q), *rope_q), _apply_rope(_rms_norm(k), *rope_k)


class SelfAttentionConfig(base_config.BaseConfig):
  num_head: int = 16
  key_dim: int | None = None
  value_dim: int | None = None


def self_attention(
    x: jnp.ndarray,  # (num_tokens, ch)
    mask: jnp.ndarray,  # (num_tokens,)
    pair_logits: jnp.ndarray | None,  # (num_heads, num_tokens, num_tokens)
    config: SelfAttentionConfig,
    global_config: model_config.GlobalConfig,
    single_cond: jnp.ndarray | None = None,  # (num_tokens, ch)
    name: str = '',
    kq_norm: bool = False,
    gate_bias: float = 0.0,
    use_gating_query: bool = True,
    project_output: bool = True,
    rope: tuple[jnp.ndarray, jnp.ndarray] | None = None,
) -> jnp.ndarray:
  """Multihead self-attention.

  gate_bias is added to the gate logits before the sigmoid. chai-1's pairformer
  single attention gates with sigmoid(g + 1) -- the constant is baked into its
  traced graph, exactly 48 times, one per block. AF3 expresses the same intent
  through bias_init=1.0 on the gating Linear, but that Linear is bias-free, so
  the init never materialises. chai's triangle attentions and its whole
  diffusion module have NO such offset, hence the explicit argument rather than
  a global model branch.
  """
  assert len(mask.shape) == len(x.shape) - 1, f'{mask.shape}, {x.shape}'
  # bias: ... x heads (1) x query (1) x key
  bias = utils.mask_bias(lambda m: 1e9 * (m - 1.0), mask)[..., None, None, :]

  x = adaptive_layernorm(x, single_cond, name=name, global_config=global_config)

  num_channels = x.shape[-1]
  # Sensible default for when the config keys are missing
  key_dim = config.key_dim if config.key_dim is not None else num_channels
  value_dim = config.value_dim if config.value_dim is not None else num_channels
  num_head = config.num_head
  assert key_dim % num_head == 0, f'{key_dim=} % {num_head=} != 0'
  assert value_dim % num_head == 0, f'{value_dim=} % {num_head=} != 0'
  key_dim = key_dim // num_head
  value_dim = value_dim // num_head

  qk_shape = (num_head, key_dim)
  merged = None
  if unrolled_stack.HOIST and x.ndim == 2 and not hk.running_init():
    # q, k, v and the gate's logits as ONE product of x with the four weights side by side (put side by side once a
    # fold, where the weights live): four launches of a small GEMM a block become one. The parameters are created
    # under the names the four hm.Linear below create them.
    def _weights(module, shape, bias=None):
      with hk.name_scope(f'{name}{module}'):
        w = hk.get_parameter('weights', shape, x.dtype, hk.initializers.Constant(0.0))
        return w if bias is None else (w, hk.get_parameter('bias', bias, x.dtype, hk.initializers.Constant(0.0)))
    wq, bq = _weights('q_projection', (num_channels,) + qk_shape, qk_shape)
    ws = [wq, _weights('k_projection', (num_channels,) + qk_shape),
          _weights('v_projection', (num_channels, num_head, value_dim))]
    if use_gating_query:
      ws.append(_weights('gating_query', (num_channels, num_head * value_dim)))
    w_all = unrolled_stack.outside(
        lambda *ws: jnp.concatenate([w.reshape(num_channels, -1) for w in ws], axis=1), *ws)
    y = jnp.dot(x, w_all)
    nq, nv = num_head * key_dim, num_head * value_dim
    merged = dict(
        q=(y[:, :nq] + bq.reshape(-1)).reshape((-1,) + qk_shape), k=y[:, nq:2 * nq].reshape((-1,) + qk_shape),
        v=y[:, 2 * nq:2 * nq + nv].reshape(-1, num_head, value_dim),
        gate=y[:, 2 * nq + nv:] if use_gating_query else None, y=y, bq=bq)
    q, k = merged['q'], merged['k']
  else:
    q = hm.Linear(qk_shape, use_bias=True, name=f'{name}q_projection')(x)
    k = hm.Linear(qk_shape, use_bias=False, name=f'{name}k_projection')(x)

  # RF3 kq_norm: LayerNorm on q and k over the FLATTENED (num_head*key_dim) axis
  # (not per-head), applied after projection and before the key_dim scaling. Only
  # the diffusion score-model transformers set kq_norm; the trunk/confidence
  # pairformer single-attention (which also calls this fn) leaves it off.
  if kq_norm:
    qk_flat = num_head * key_dim
    q = hm.LayerNorm(name=f'{name}query_layer_norm', use_fast_variance=False)(
        q.reshape(q.shape[:-2] + (qk_flat,))).reshape(q.shape)
    k = hm.LayerNorm(name=f'{name}key_layer_norm', use_fast_variance=False)(
        k.reshape(k.shape[:-2] + (qk_flat,))).reshape(k.shape)

  if rope is not None:
    # ESMFold2's atom attention carries NO pair bias and no learned positional
    # term at all: its entire positional signal is a 3D rotary embedding built
    # from the reference conformer, preceded by an affine-free RMSNorm on q and
    # k. Neither is expressible as a weight, so it enters here -- and only here;
    # the sliding window itself needs nothing new, because it is an additive
    # mask and `bias` already carries one. `rope` is None for every other model.
    q, k = _rope_qk(q, k, rope, rope, global_config)

  v_shape = (num_head, value_dim)
  weighted_avg = None
  gated = False
  # (to TOKEN_PACKED_MAX rows: past it the flash kernel below is the faster - OpenDDE's diffusion transformer runs over
  #  its structural tokens, and a 512-token fold was 1.2 s slower through the packed kernel)
  if (TOKEN_PACKED is not None and merged is not None and x.shape[0] <= TOKEN_PACKED_MAX
      and key_dim == value_dim
      and rope is None and x.dtype in (jnp.bfloat16, jnp.float16)):
    packed = TOKEN_PACKED(x.dtype, key_dim)
    if packed is not None:
      # the packed kernel reads q, k, v and the gate where the one product wrote them and applies the gate itself
      hd = num_head * key_dim
      # no gating query (chai-1): the kernel's gate held at one - a zero slot for its logits and a bias that saturates
      # the sigmoid (sigmoid(30) is 1 in float16 and bfloat16)
      packed_gate_bias = gate_bias if use_gating_query else 30.0
      if not use_gating_query:
        q_bias = unrolled_stack.outside(lambda b: jnp.concatenate([b.reshape(-1), jnp.zeros((2 * hd,), b.dtype)]),
                                        merged['bq'])
        p = jnp.concatenate([(merged['y'] + q_bias) if not kq_norm else
                             jnp.concatenate([q.reshape(-1, hd).astype(x.dtype), k.reshape(-1, hd).astype(x.dtype),
                                              merged['y'][:, 2 * hd:]], axis=1),
                             jnp.zeros((x.shape[0], hd), x.dtype)], axis=1).reshape(1, -1, 4, num_head, key_dim)
      elif kq_norm:
        # RF3: q and k as normalised above, v and the gate's logits as the product wrote them
        p = jnp.concatenate([q.reshape(-1, hd).astype(x.dtype), k.reshape(-1, hd).astype(x.dtype),
                             merged['y'][:, 2 * hd:]], axis=1).reshape(1, -1, 4, num_head, key_dim)
      else:
        q_bias = unrolled_stack.outside(
            lambda b: jnp.concatenate([b.reshape(-1), jnp.zeros((3 * hd,), b.dtype)]), merged['bq'])
        p = (merged['y'] + q_bias).reshape(1, -1, 4, num_head, key_dim)
      ready = None if TOKEN_PACKED_HALF is None or pair_logits is None else TOKEN_PACKED_HALF(x.shape[0], key_dim)
      if ready is not None:
        # the kernel's float16 softmax (as the pairformer's projection feeds it): p in float16, and the pair's logits
        # - the same at every sampling step - in the form the kernel reads, made once a fold
        weighted_avg = packed(
            p.astype(jnp.float16), unrolled_stack.outside(ready, pair_logits), mask[None] > 0,
            jnp.full((num_head, key_dim), packed_gate_bias, jnp.float16), sm_scale=key_dim ** (-0.5), column=False,
            bias_ready=True)[0].astype(x.dtype)
      else:
        weighted_avg = packed(p, pair_logits, mask[None] > 0, jnp.full((num_head, key_dim), packed_gate_bias, x.dtype),
                              sm_scale=key_dim ** (-0.5), column=False)[0]
      gated = True
  if (weighted_avg is None and TOKEN_ATTENTION is not None and x.ndim == 2
      and x.dtype in (jnp.bfloat16, jnp.float16)):
    kernel = TOKEN_ATTENTION(x.dtype, key_dim, value_dim)
    if kernel is not None:
      v = (merged['v'] if merged is not None else
           hm.Linear(v_shape, use_bias=False, name=f'{name}v_projection')(x))
      weighted_avg = kernel(q, k, v, mask, pair_logits, key_dim ** (-0.5))
  if weighted_avg is None:
    # In some situations the gradient norms can blow up without running this
    # einsum in float32.
    q = q.astype(jnp.float32)
    k = k.astype(jnp.float32)
    bias = bias.astype(jnp.float32)
    logits = jnp.einsum('...qhc,...khc->...hqk', q * key_dim ** (-0.5), k) + bias
    if pair_logits is not None:
      logits += pair_logits  # (num_heads, seq_len, seq_len)
    weights = jax.nn.softmax(logits, axis=-1)
    weights = jnp.asarray(weights, dtype=x.dtype)

    v_shape = (num_head, value_dim)
    v = (merged['v'] if merged is not None else
         hm.Linear(v_shape, use_bias=False, name=f'{name}v_projection')(x))
    weighted_avg = jnp.einsum('...hqk,...khc->...qhc', weights, v)
  weighted_avg = jnp.reshape(weighted_avg, weighted_avg.shape[:-2] + (-1,))

  # chai-1's diffusion transformers have no gating_query at all -- their only
  # gate is the conditioning one below. Its trunk pairformer DOES gate here
  # (with the +1 offset), so this cannot be a model-wide branch.
  if use_gating_query and not gated:
    gate_logits = merged['gate'] if merged is not None else hm.Linear(
        num_head * value_dim,
        bias_init=1.0,
        initializer='zeros',
        name=f'{name}gating_query',
    )(x)
    weighted_avg *= jax.nn.sigmoid(gate_logits + gate_bias)

  output = adaptive_zero_init(
      weighted_avg, num_channels, single_cond, global_config, name,
      project=project_output,
  )
  return output


def _stack(num_layer, fn, remat, **kwargs):
  """A layer_stack, optionally gradient-checkpointed. Mirrors evoformer._stack.

  `block_remat` was declared in this file's config and consumed nowhere -- the
  same dead knob the evoformer had. Wiring it up matters for any objective that
  reads the SAMPLED structure (pLDDT, PAE, an interface score), because that is
  when the diffusion transformer is differentiated; the distogram-only design
  path never builds it at all (`structure=False`).

  hk.remat is scope-transparent -- it wraps a function without creating a module
  -- so this does not move any parameter path. That is what makes it safe to
  turn on for weights that were converted before it existed.
  """
  if unrolled_stack.HOIST:   # (inference: no gradient to checkpoint)
    return unrolled_stack.stack(num_layer, **kwargs)(fn)
  if remat:
    fn = hk.remat(fn)
  return hk.experimental.layer_stack(num_layer, **kwargs)(fn)


class Transformer(hk.Module):
  """Simple transformer stack."""

  class Config(base_config.BaseConfig):
    attention: SelfAttentionConfig = base_config.autocreate()
    num_blocks: int = 24
    # Now CONSUMED (see _stack). On by default for the same reason as the
    # evoformer's: hk.remat only recomputes during a backward pass, so it is
    # free to a forward-only fold, and it is what lets an objective that reads
    # the sampled structure be differentiated at all.
    block_remat: bool = True
    super_block_size: int = 4
    num_intermediate_factor: int = 2

  def __init__(
      self,
      config: Config,
      global_config: model_config.GlobalConfig,
      name: str = 'transformer',
  ):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(
      self,
      act: jnp.ndarray,
      mask: jnp.ndarray,
      single_cond: jnp.ndarray,
      pair_cond: jnp.ndarray | None,
      extra_pair_bias: jnp.ndarray | None = None,
  ) -> jnp.ndarray:
    assert self.config.num_blocks % self.config.super_block_size == 0
    num_super_blocks = self.config.num_blocks // self.config.super_block_size

    # chai-1's token transformer is per-block-pair too (its own affine
    # `pair_layer_norm` + `pair_linear` per block), so it takes this path even
    # though it is deliberately not in OPENFOLD3_LINEAGE -- it is not
    # OpenFold-derived, it just happens to share this one shape.
    chai = self.global_config.model == 'chai1'
    # Keyed on the CONVENTION, not the lineage: openbind is OpenFold3 by descent
    # but runs the pair LayerNorm once, the way AlphaFold 3 does, so it takes the
    # stock path below. See model_config.PER_BLOCK_PAIR_LAYER_NORM.
    per_block_pair = (
        self.global_config.model in model_config.PER_BLOCK_PAIR_LAYER_NORM
        or chai)
    if per_block_pair and pair_cond is not None:
      # OF3 mode: per-block pair LayerNorm + projection. pair_cond is shared
      # across all blocks; each block in the layer_stack gets its own LN/Linear
      # params stacked along axis 0.
      # The normalisation itself carries no parameters, so it is the same for
      # every block: doing it here rather than inside `block` turns three passes
      # over the [N, N, c_z] conditioning per block into one. It is worth doing
      # because this whole function runs once per diffusion step -- at 825 tokens
      # and 200 steps the old form spent 7.0 s of a 39.7 s forward here.
      pair_hat = unrolled_stack.outside(_normalized, pair_cond)
      # chai's pair_layer_norm is affine on BOTH scale and offset
      create_offset = model_config.affine_norm(self.global_config.model,
                                               'pair_input_layer_norm')

      def block(act):  # pylint: disable=function-redefined
        block_pair_logits = unrolled_stack.outside(
            lambda pair_hat: jnp.transpose(_pair_logits_from_normalized(
                pair_hat, self.config.attention.num_head, pair_cond.dtype,
                create_offset), [2, 0, 1]), pair_hat)
        if extra_pair_bias is not None:
          # (neither changes with the sampling step: added where they were made. In the step, every block's sum -
          #  heads x tokens x tokens each - was written at every step: 800 MB a step at 1,024 structural tokens)
          block_pair_logits = unrolled_stack.outside(
              lambda logits, extra: logits + extra[None].astype(logits.dtype), block_pair_logits, extra_pair_bias)
        fused = _kernel_block(
            act, mask, block_pair_logits, single_cond, self.config.attention,
            self.config.num_intermediate_factor, self.global_config, self.name)
        if fused is not None:
          return fused
        attn = self_attention(
            act, mask, block_pair_logits,
            self.config.attention, self.global_config, single_cond,
            name=self.name, kq_norm=self.global_config.model == 'rosettafold3',
            # chai's diffusion token transformer has no gating_query; its only
            # gate is the conditioning one after `to_out`
            use_gating_query=not chai,
        )
        if self.global_config.model in ('rosettafold3', 'chai1'):
          # RF3 no_residual_connection_between_attention_and_transition, and
          # chai's parallel block: both hand the transition the PRE-attention
          # act, and attn + transition share one residual add.
          act = act + attn + transition_block(
              act, self.config.num_intermediate_factor,
              self.global_config, single_cond, name=self.name,
              mask=_trans_mask(self.global_config, mask))
        else:
          act += attn
          act += transition_block(
              act, self.config.num_intermediate_factor,
              self.global_config, single_cond, name=self.name,
              mask=_trans_mask(self.global_config, mask),
          )
        return act

      def super_block(act):  # pylint: disable=function-redefined
        return _stack(self.config.super_block_size, block,
                      self.config.block_remat)(act)

      return _stack(num_super_blocks, super_block, False)(act)

    # Original AF3 mode: single shared pair LayerNorm precomputed before all blocks.
    rope = None
    if self.global_config.model in model_config.SEQ_INDEX_ROPE:
      # helixfold3 rotates q/k by the token's index in the array
      head_dim = (self.config.attention.key_dim or act.shape[-1]) // self.config.attention.num_head
      rope = seq_index_rope(jnp.arange(act.shape[-2]), head_dim)
      if act.shape[-2] > 4096:
        # stock caches 4096 positions (rotary.py max_seq_len) and cannot run past them: untrained territory
        logging.warning('helixfold3: %d tokens is beyond the 4096 its token RoPE was built for',
                        act.shape[-2])

    def block(act, pair_logits):
      fused = None if rope is not None else _kernel_block(
          act, mask, pair_logits, single_cond, self.config.attention, self.config.num_intermediate_factor,
          self.global_config, self.name)
      if fused is not None:
        return fused, None
      act += self_attention(
          act,
          mask,
          pair_logits,
          self.config.attention,
          self.global_config,
          single_cond,
          name=self.name,
          rope=rope,
      )
      act += transition_block(
          act,
          self.config.num_intermediate_factor,
          self.global_config,
          single_cond,
          name=self.name,
          mask=_trans_mask(self.global_config, mask),
      )
      return act, None

    # Precompute pair logits for performance
    if pair_cond is None:
      pair_act = None
    else:
      pair_act = unrolled_stack.outside(hm.LayerNorm(
          name='pair_input_layer_norm',
          use_fast_variance=False,
          create_offset=False,
      ), pair_cond)

    def super_block(act):
      if pair_act is None:
        pair_logits = None
      else:
        pair_logits = unrolled_stack.outside(
            lambda pair_act: jnp.transpose(hm.Linear(
                (self.config.super_block_size, self.config.attention.num_head),
                name='pair_logits_projection',
            )(pair_act), [2, 3, 0, 1]), pair_act)
      return _stack(self.config.super_block_size, block,
                    self.config.block_remat,
                    with_per_layer_inputs=True)(act, pair_logits)

    return _stack(num_super_blocks, super_block, False,
                  with_per_layer_inputs=True)(act)[0]


class CrossAttentionConfig(base_config.BaseConfig):
  num_head: int = 4
  key_dim: int = 128
  value_dim: int = 128


def cross_attention(
    x_q: jnp.ndarray,  # (..., Q, C)
    x_k: jnp.ndarray,  # (..., K, C)
    mask_q: jnp.ndarray,  # (..., Q)
    mask_k: jnp.ndarray,  # (..., K)
    config: CrossAttentionConfig,
    global_config: model_config.GlobalConfig,
    pair_logits: jnp.ndarray | None = None,  # (..., Q, K)
    single_cond_q: jnp.ndarray | None = None,  # (..., Q, C)
    single_cond_k: jnp.ndarray | None = None,  # (..., K, C)
    name: str = '',
    kq_norm: bool = False,
    pair_mask: jnp.ndarray | None = None,  # (..., Q, K)
    keys_from_queries=None,
    rope_q: tuple[jnp.ndarray, jnp.ndarray] | None = None,
    rope_k: tuple[jnp.ndarray, jnp.ndarray] | None = None,
    keys_gather=None,
) -> jnp.ndarray:
  """Multihead self-attention.

  keys_gather: x_k and single_cond_k come in the QUERIES' layout and k and v are gathered to the keys' after their
  projections - the keys' adaptive LayerNorm and two projections are per atom, and a key window repeats every atom
  four times. A padded key is zero either way (the LayerNorm of zeros is zero and neither projection has a bias).
  """
  # chai-1's atom transformers drop BOTH the gating_query and the output
  # projection: the raw concatenated heads are multiplied by the conditioning
  # gate and that is the whole output. See adaptive_zero_init(project=False).
  chai = global_config.model == 'chai1'
  assert len(mask_q.shape) == len(x_q.shape) - 1, f'{mask_q.shape}, {x_q.shape}'
  assert len(mask_k.shape) == len(x_k.shape) - 1, f'{mask_k.shape}, {x_k.shape}'
  # bias: ... x heads (1) x query x key
  if global_config.model in model_config.KEY_MASKED_ATOM_ATTENTION:
    # AF3 multiplies the two mask terms, so a pair is only penalised when the query
    # AND the key are invalid -- padded KEYS stay fully attendable from real queries.
    # RF3's atom attention adds them instead (`-1e9 * (maskQ + maskK)`), which is an
    # OR, so it never lets a real atom attend to a padded one. With a lone ligand the
    # 16 real atoms sit in a 32-query/128-key window, so under AF3's rule almost the
    # whole key window is padding the softmax still sees.
    #
    # protenix2 and opendde need exactly the same thing and used to miss it: both
    # PAD their key window instead of sliding it (`_padded_key_window`), and both
    # natives then write -inf into the padded columns for real queries. See
    # model_config.KEY_MASKED_ATOM_ATTENTION for the sources and the membership
    # rule. Note AF3's own token-level `self_attention` already masks keys alone
    # (`1e9 * (mask - 1)`); the AND form appears ONLY here, where the sliding
    # guarantee was what made it safe.
    make_bias = lambda mq, mk: utils.mask_bias(lambda q, k: -1e9 * (
        (1.0 - q)[..., None, :, None] + (1.0 - k)[..., None, None, :]
    ), mq, mk)
  else:
    make_bias = lambda mq, mk: utils.mask_bias(lambda q, k: (
        1e9
        * (q - 1.0)[..., None, :, None]
        * (k - 1.0)[..., None, None, :]
    ), mq, mk)
  # (made where the masks were made: in a sampling step this bias is the same every step, and made in the step it also
  #  kept the sum with the pair logits below there - every atom block's bias rebuilt at every step, 165 us of a 4.4 ms
  #  step for OpenBind-0 at 512 tokens)
  bias = unrolled_stack.outside(make_bias, mask_q, mask_k)

  if pair_mask is not None:
    # chai-1 restricts ATOM attention to atoms of the same token: its
    # atom_block_pair_mask is exactly (same token) AND (both atoms real), an
    # exact match over all 184x32x128 entries of the 6MRR seam. AF3 instead lets
    # every atom attend across the whole 32/128 window, which spreads the
    # softmax over ~80 keys where chai opens ~9 -- an attenuated, blurred
    # average whose damage is intra-residue geometry, not the fold.
    bias = unrolled_stack.outside(lambda b, m: jnp.where(m[..., None, :, :], b, -1e9), bias, pair_mask)

  x_q = adaptive_layernorm(x_q, single_cond_q, name=f'{name}q',
                           global_config=global_config, atom=True)
  if keys_from_queries is not None:
    # opendde/protenix chain the two adaptive LayerNorms instead of running them
    # in parallel. Their AttentionPairBias in cross_attention_mode reads
    #
    #     a  = layernorm_a(a, s)      # queries
    #     kv = layernorm_kv(a, s)     # <- the ALREADY-NORMALISED a, not the input
    #
    # (opendde/model/modules/transformer.py, protenix/model/modules/transformer.py
    # -- `a` is reassigned by the first call). AF3 normalises the raw activation
    # twice, once per side. Two chained LayerNorms are not one: the second
    # re-centres and re-scales a tensor whose statistics the first already fixed,
    # and it sees the first one's learned scale.
    #
    # Worth the plumbing rather than normalising x_k in the caller, because the
    # keys' adaLN has to run on the q-normalised value in the KEYS layout, so the
    # gather has to happen between the two -- hence the callback.
    #
    # Measured on 1EHZ with every encoder input exact (c_skip corr 1.000000,
    # atom-pair p_skip corr 1.000000 inside native's own valid mask), this was
    # the only remaining difference in the atom encoder, which read a_token corr
    # 0.990195 / q_skip 0.991027 before it.
    x_k = keys_from_queries(x_q)
  x_k = adaptive_layernorm(x_k, single_cond_k, name=f'{name}k',
                           global_config=global_config, atom=True)

  assert config.key_dim % config.num_head == 0
  assert config.value_dim % config.num_head == 0
  key_dim = config.key_dim // config.num_head
  value_dim = config.value_dim // config.num_head

  q = hm.Linear(
      (config.num_head, key_dim), use_bias=True, name=f'{name}q_projection'
  )(x_q)
  k = hm.Linear(
      (config.num_head, key_dim), use_bias=False, name=f'{name}k_projection'
  )(x_k)
  # k and v left in the queries' layout when a kernel reads the key windows itself (its gather is convert's: the rows
  # by index, times the mask); not with RF3's key norm or ESMFold2's rotary, which act on the gathered keys
  local = None
  if (ATOM_LOCAL_ATTENTION is not None and keys_gather is not None and not kq_norm and rope_q is None
      and x_q.ndim == 3 and key_dim == value_dim and not hk.running_init()):
    local = ATOM_LOCAL_ATTENTION(x_q.shape[1], keys_gather.gather_idxs.shape[-1], key_dim)
  to_keys = (lambda a: a) if keys_gather is None or local is not None else (
      lambda a: atom_layout.convert(keys_gather, a, layout_axes=(-4, -3)))
  k = to_keys(k)

  # RF3 kq_norm: LayerNorm on q and k over the flattened (num_head*key_dim) axis.
  if kq_norm:
    qk_flat = config.num_head * key_dim
    q = hm.LayerNorm(name=f'{name}query_layer_norm', use_fast_variance=False)(
        q.reshape(q.shape[:-2] + (qk_flat,))).reshape(q.shape)
    k = hm.LayerNorm(name=f'{name}key_layer_norm', use_fast_variance=False)(
        k.reshape(k.shape[:-2] + (qk_flat,))).reshape(k.shape)

  # In some situations the gradient norms can blow up without running this
  # einsum in float32.
  q = q.astype(jnp.float32)
  k = k.astype(jnp.float32)
  bias = unrolled_stack.outside(lambda b: b.astype(jnp.float32), bias)  # (where it was made: a cast in the step is a value of the step)

  if rope_q is not None:
    # ESMFold2's atom attention has no pair bias and no learned positional term:
    # the whole positional signal is a 3D rotary built from the reference
    # conformer, after an affine-free RMSNorm on q and k. Queries and keys carry
    # DIFFERENT rotations because they are different atom subsets of the same
    # flat list -- passing one for both silently rotates the keys as if they sat
    # at the query positions. None for every other model.
    q, k = _rope_qk(q, k, rope_q, rope_k, global_config)

  v = to_keys(hm.Linear(
      (config.num_head, value_dim), use_bias=False, name=f'{name}v_projection'
  )(x_k))
  kernel = None
  if local is not None:
    subsets, queries, keys = x_q.shape[0], x_q.shape[1], keys_gather.gather_idxs.shape[-1]
    def _local_bias(bias, *pair):
      total = jnp.broadcast_to(bias, (subsets, config.num_head, queries, keys)).astype(jnp.float32)
      if pair:
        total = total + pair[0].astype(jnp.float32)
      return jnp.clip(total, -2e4, 2e4).reshape(-1, queries, keys).astype(jnp.float16)
    total = unrolled_stack.outside(_local_bias, bias, *(() if pair_logits is None else (pair_logits,)))
    weighted_avg = local(q, k, v, keys_gather.gather_idxs, keys_gather.gather_mask, total,
                         scale=key_dim ** (-0.5)).astype(x_q.dtype)
  elif ATOM_ATTENTION is not None and x_q.ndim == 3 and key_dim == value_dim and not hk.running_init():
    # the atoms' activations are float32; the kernel takes q, k, v and the bias in half and accumulates in float32
    kdtype = x_q.dtype if x_q.dtype in (jnp.bfloat16, jnp.float16) else jnp.bfloat16
    kernel = ATOM_ATTENTION(kdtype, key_dim, value_dim)
  if local is not None:
    pass
  elif kernel is not None:
    # the flash kernel with every (subset, head) as a head of one row: its bias is a head's own (queries, keys), which
    # is what a subset's pair logits and masks are. The bias is the same at every sampling step.
    subsets, queries, keys = x_q.shape[0], x_q.shape[1], k.shape[1]
    def _bias(bias, *pair):
      total = jnp.broadcast_to(bias, (subsets, config.num_head, queries, keys)).astype(jnp.float32)
      if pair:
        total = total + pair[0].astype(jnp.float32)
      return jnp.clip(total, -2e4, 2e4).reshape(-1, queries, keys).astype(kdtype)
    total = unrolled_stack.outside(_bias, bias, *(() if pair_logits is None else (pair_logits,)))
    heads = lambda a: jnp.swapaxes(a.astype(kdtype), 1, 2).reshape(1, subsets * config.num_head, a.shape[1], -1)
    out = kernel(heads(q), heads(k), heads(v), jnp.zeros((1, 1, 1, keys), kdtype), total, key_dim ** (-0.5))
    weighted_avg = jnp.swapaxes(out.reshape(subsets, config.num_head, queries, value_dim), 1, 2).astype(x_q.dtype)
  else:
    logits = jnp.einsum('...qhc,...khc->...hqk', q * key_dim ** (-0.5), k) + bias
    if pair_logits is not None:
      logits += pair_logits
    weights = jax.nn.softmax(logits, axis=-1)
    weights = jnp.asarray(weights, dtype=x_q.dtype)
    weighted_avg = jnp.einsum('...hqk,...khc->...qhc', weights, v)
  weighted_avg = jnp.reshape(weighted_avg, weighted_avg.shape[:-2] + (-1,))

  if not chai:
    gate_logits = hm.Linear(
        config.num_head * value_dim,
        bias_init=1.0,
        initializer='zeros',
        name=f'{name}gating_query',
    )(x_q)
    weighted_avg *= jax.nn.sigmoid(gate_logits)

  output = adaptive_zero_init(
      weighted_avg, x_q.shape[-1], single_cond_q, global_config, name,
      project=not chai, atom=True,
  )
  return output


class CrossAttTransformer(hk.Module):
  """Transformer that applies cross attention between two sets of subsets."""

  class Config(base_config.BaseConfig):
    num_intermediate_factor: int
    num_blocks: int
    attention: CrossAttentionConfig = base_config.autocreate()

  def __init__(
      self,
      config: Config,
      global_config: model_config.GlobalConfig,
      name: str = 'transformer',
  ):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(
      self,
      queries_act: jnp.ndarray,  # (num_subsets, num_queries, ch)
      queries_mask: jnp.ndarray,  # (num_subsets, num_queries)
      queries_to_keys: atom_layout.GatherInfo,  # (num_subsets, num_keys)
      keys_mask: jnp.ndarray,  # (num_subsets, num_keys)
      queries_single_cond: jnp.ndarray,  # (num_subsets, num_queries, ch)
      keys_single_cond: jnp.ndarray,  # (num_subsets, num_keys, ch)
      pair_cond: jnp.ndarray,  # (num_subsets, num_queries, num_keys, ch)
      pair_mask: jnp.ndarray | None = None,  # (num_subsets, num_queries, num_keys)
      rope_q: tuple[jnp.ndarray, jnp.ndarray] | None = None,
      rope_k: tuple[jnp.ndarray, jnp.ndarray] | None = None,
  ) -> jnp.ndarray:
    chai = self.global_config.model == 'chai1'
    restore = operand = None
    if ATOM_HALF is not None and unrolled_stack.HOIST and queries_act.dtype == jnp.float32 and not hk.running_init():
      # the atoms' stack's products and attention in half precision (see _ATOM_OPERAND). Its conditioning stays float32:
      # the adaptive LayerNorms' modulations and the pair logits are made from it in float32 - once a fold where they
      # do not change with the step - and only what they are applied to is handed on in half
      restore = queries_act.dtype
      operand = ATOM_HALF

    def block(queries_act, pair_logits):
      # chai's atom stack is PARALLEL and re-masks at the top of every block:
      #     m = single * atom_mask[:, None]
      #     x  = ln(m, eps=0.1)*(scale+1)+shift     # attention reads m
      #     x2 = ln(m, eps=0.1)*(s2+1)+sh2          # transition ALSO reads m
      #     single = m + local + trans
      # AF3 threads the transition through the post-attention activation. Same
      # divergence as the trunk's MSA block, one level down -- and with every
      # input to this stack now exact (atom_query / atom_cond / atom_pair all
      # 1.000000) it is the only thing left that can move atom_repr off 0.9930.
      if self.global_config.model in model_config.MASK_ATOM_ACT_PER_BLOCK:
        # ...and IntelliFold-2 lands here for a different reason: it re-pads its
        # atom axis with ZEROS inside every attention call, so a padded slot can
        # never carry a previous block's output into the next block's KEY
        # gather. See model_config.MASK_ATOM_ACT_PER_BLOCK.
        queries_act = queries_act * queries_mask[..., None].astype(
            queries_act.dtype)
      block_in = queries_act

      # copy the queries activations to the keys layout - or, under the kernels, leave that to cross_attention
      # (keys_gather), which then normalises and projects every atom once
      late = (ATOM_ATTENTION is not None and unrolled_stack.HOIST and rope_q is None
              and not hk.running_init())
      keys_act = queries_act if late else atom_layout.convert(
          queries_to_keys, queries_act, layout_axes=(-3, -2)
      )
      # cross attention
      attn = cross_attention(
          x_q=queries_act,
          x_k=keys_act,  # pyrefly: ignore[bad-argument-type]
          mask_q=queries_mask,
          mask_k=keys_mask,
          keys_gather=queries_to_keys if late else None,
          config=self.config.attention,
          global_config=self.global_config,
          pair_logits=pair_logits,
          single_cond_q=queries_single_cond,
          single_cond_k=queries_single_cond if late else keys_single_cond,
          name=self.name,
          pair_mask=pair_mask,
          rope_q=rope_q,
          rope_k=rope_k,
      )
      trans_in = block_in if chai else (queries_act + attn)
      trans = transition_block(
          trans_in,
          self.config.num_intermediate_factor,
          self.global_config,
          queries_single_cond,
          name=self.name,
          atom=True,
          mask=_trans_mask(self.global_config, queries_mask),
      )
      queries_act = block_in + attn + trans
      # The per-layer output is unused, but layer_stack must keep
      # with_per_layer_inputs: it names its scope after that flag, so dropping
      # it would rename every stacked param and orphan every converted
      # checkpoint.
      return queries_act, None

    # OpenDDE applies the atom-pair LayerNorm PER BLOCK (its own layernorm_z per
    # block) rather than once shared. Gated on global_config.model so AF3/OF3/IF2
    # (shared LN, below) are byte-unchanged. pair_input_layer_norm + pair_logits_
    # projection are created inside the block -> stacked along the layer_stack axis.
    if self.global_config.model in model_config.PER_BLOCK_ATOM_PAIR_LAYER_NORM:
      # OpenDDE/Protenix/RF3 apply the atom-pair LayerNorm PER BLOCK (their
      # per-block layernorm_z weights genuinely differ). Same forward path.
      rosettafold3 = self.global_config.model == 'rosettafold3'
      def od_block(queries_act):
        def block_logits(pair_cond):
          pa = hm.LayerNorm(name='pair_input_layer_norm', use_fast_variance=False,
                            create_offset=False)(pair_cond)
          pl = hm.Linear(self.config.attention.num_head,
                         name='pair_logits_projection')(pa)
          return jnp.transpose(pl, [0, 3, 1, 2])   # (subsets, heads, queries, keys)
        # (the pair conditioning is the same at every sampling step: under the kernels a block's logits are made once)
        pl = unrolled_stack.outside(block_logits, pair_cond)
        # under the kernels the keys are normalised and projected in the queries' layout and gathered after
        # (cross_attention's keys_gather): the chained form's second LayerNorm then reads the first's output as it is
        late = ATOM_ATTENTION is not None and unrolled_stack.HOIST and not hk.running_init()
        keys_act = queries_act if late else atom_layout.convert(
            queries_to_keys, queries_act, layout_axes=(-3, -2))
        # rf3 keeps AF3's parallel normalisation; opendde/protenix chain them,
        # so hand cross_attention the gather and let it run between the two.
        _kfq = None if rosettafold3 else ((lambda xq: xq) if late else (
            lambda xq: atom_layout.convert(queries_to_keys, xq,
                                           layout_axes=(-3, -2))))
        attn = cross_attention(
            x_q=queries_act, x_k=keys_act, mask_q=queries_mask, mask_k=keys_mask,
            config=self.config.attention, global_config=self.global_config,
            pair_logits=pl, single_cond_q=queries_single_cond,
            single_cond_k=queries_single_cond if late else keys_single_cond,
            name=self.name, kq_norm=rosettafold3,
            keys_from_queries=_kfq, keys_gather=queries_to_keys if late else None)
        if rosettafold3:
          # RF3 no_residual: transition reads the pre-attention act; one residual.
          queries_act = queries_act + attn + transition_block(
              queries_act, self.config.num_intermediate_factor, self.global_config,
              queries_single_cond, name=self.name,
              mask=_trans_mask(self.global_config, queries_mask))
        else:
          queries_act += attn
          queries_act += transition_block(
              queries_act, self.config.num_intermediate_factor, self.global_config,
              queries_single_cond, name=self.name,
              mask=_trans_mask(self.global_config, queries_mask))
        return queries_act
      out = _with_operand(operand, lambda: unrolled_stack.stack(self.config.num_blocks)(od_block)(queries_act))
      return out if restore is None else out.astype(restore)

    # Precompute pair logits for performance.
    # chai shares this LayerNorm across the stack too (one
    # blocked_pairs2blocked_bias.0, with a per-block slice in .1), so it takes
    # this path -- but its LayerNorm is affine on both scale and offset.
    # (the pair conditioning is the same at every sampling step: unrolled_stack.outside makes its logits once)
    def logits(pair_cond):
      pair_act = hm.LayerNorm(
          name='pair_input_layer_norm',
          use_fast_variance=False,
          create_offset=model_config.affine_norm(self.global_config.model,
                                                 'pair_input_layer_norm'),
      )(pair_cond)
      # (num_subsets, num_queries, num_keys, num_blocks, num_heads)
      pair_logits = hm.Linear(
          (self.config.num_blocks, self.config.attention.num_head),
          name='pair_logits_projection',
      )(pair_act)
      # (num_block, num_subsets, num_heads, num_queries, num_keys)
      return jnp.transpose(pair_logits, [3, 0, 4, 1, 2])
    pair_logits = unrolled_stack.outside(logits, pair_cond)

    stacked, _ = _with_operand(operand, lambda: unrolled_stack.stack(
        self.config.num_blocks, with_per_layer_inputs=True
    )(block)(queries_act, pair_logits))
    return stacked if restore is None else stacked.astype(restore)
