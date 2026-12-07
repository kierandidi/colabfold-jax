# Copyright 2021 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Modules and code used in the core part of AlphaFold.

The structure generation code is in 'folding.py'.
"""
import functools
from ..common import residue_constants
from . import common_modules
from . import fused
from . import layer_stack
from . import lddt
from . import mapping
from . import prng
from . import quat_affine
from . import utils
import numpy as np
from typing import Sequence
from . import all_atom
from . import folding
from . import geometry
import haiku as hk
import jax
import jax.numpy as jnp

from .r3 import Rigids, Rots, Vecs

def apply_dropout(*, tensor, safe_key, rate, broadcast_dim=None):
  """Applies dropout to a tensor."""
  shape = list(tensor.shape)
  if broadcast_dim is not None:
    shape[broadcast_dim] = 1
  keep_rate = 1.0 - rate
  keep = jax.random.bernoulli(safe_key.get(), keep_rate, shape=shape)
  return keep * tensor / keep_rate

def dropout_wrapper(module,
                    input_act,
                    mask,
                    safe_key,
                    global_config,
                    use_dropout,
                    output_act=None,
                    **kwargs):
  """Applies module + dropout + residual update."""
  if output_act is None:
    output_act = input_act

  gc = global_config
  if fused.KERNELS is not None:
    # inference on the fused kernels: no dropout, and a module that takes the residual adds it in its last kernel
    if getattr(module, 'takes_residual', False):
      return module(input_act, mask, residual=output_act, **kwargs)
    return output_act + module(input_act, mask, **kwargs)
  residual = module(input_act, mask, **kwargs)

  if module.config.shared_dropout:
    if module.config.orientation == 'per_row':
      broadcast_dim = 0
    else:
      broadcast_dim = 1
  else:
    broadcast_dim = None

  residual = apply_dropout(tensor=residual,
                           safe_key=safe_key,
                           rate=jnp.where(use_dropout, module.config.dropout_rate, 0),
                           broadcast_dim=broadcast_dim)

  new_act = output_act + residual

  return new_act

class TemplatePairStack(hk.Module):
  """Pair stack for the templates.

  Jumper et al. (2021) Suppl. Alg. 16 "TemplatePairStack"
  """

  def __init__(self, config, global_config, name='template_pair_stack'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, pair_act, pair_mask, use_dropout, safe_key=None):
    """Builds TemplatePairStack module.

    Arguments:
      pair_act: Pair activations for single template, shape [N_res, N_res, c_t].
      pair_mask: Pair mask, shape [N_res, N_res].
      safe_key: Safe key object encapsulating the random number generation key.

    Returns:
      Updated pair_act, shape [N_res, N_res, c_t].
    """

    if safe_key is None:
      safe_key = prng.SafeKey(hk.next_rng_key())

    gc = self.global_config
    c = self.config

    if not c.num_block:
      return pair_act

    def block(x):
      """One block of the template pair stack."""
      pair_act, safe_key = x

      dropout_wrapper_fn = functools.partial(
          dropout_wrapper, global_config=gc, use_dropout=use_dropout)

      safe_key, *sub_keys = safe_key.split(6)
      sub_keys = iter(sub_keys)

      pair_act = dropout_wrapper_fn(
          TriangleAttention(c.triangle_attention_starting_node, gc,
                            name='triangle_attention_starting_node'),
          pair_act,
          pair_mask,
          next(sub_keys))
      pair_act = dropout_wrapper_fn(
          TriangleAttention(c.triangle_attention_ending_node, gc,
                            name='triangle_attention_ending_node'),
          pair_act,
          pair_mask,
          next(sub_keys))
      pair_act = dropout_wrapper_fn(
          TriangleMultiplication(c.triangle_multiplication_outgoing, gc,
                                 name='triangle_multiplication_outgoing'),
          pair_act,
          pair_mask,
          next(sub_keys))
      pair_act = dropout_wrapper_fn(
          TriangleMultiplication(c.triangle_multiplication_incoming, gc,
                                 name='triangle_multiplication_incoming'),
          pair_act,
          pair_mask,
          next(sub_keys))
      pair_act = dropout_wrapper_fn(
          Transition(c.pair_transition, gc, name='pair_transition'),
          pair_act,
          pair_mask,
          next(sub_keys))

      return pair_act, safe_key

    if gc.use_remat:
      block = hk.remat(block)

    res_stack = layer_stack.layer_stack(c.num_block)(block)
    pair_act, safe_key = res_stack((pair_act, safe_key))
    return pair_act


class Transition(hk.Module):
  """Transition layer.

  Jumper et al. (2021) Suppl. Alg. 9 "MSATransition"
  Jumper et al. (2021) Suppl. Alg. 15 "PairTransition"
  """

  def __init__(self, config, global_config, name='transition_block'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  takes_residual = True

  def __call__(self, act, mask, residual=None, normed_act=None):
    """Builds Transition module.

    Arguments:
      act: A tensor of queries of size [batch_size, N_res, N_channel].
      mask: A tensor denoting the mask of size [batch_size, N_res].
      normed_act: LayerNorm(act) already made (by the MSA column attention's output projection: EvoformerIteration).

    Returns:
      A float32 tensor of size [batch_size, N_res, N_channel].
    """
    _, _, nc = act.shape
    if mask is None:
      # (the input LayerNorm's scale and offset, for the module before this one to emit: EvoformerIteration)
      return fused.layer_norm_params('input_layer_norm', nc)

    num_intermediate = int(nc * self.config.num_intermediate_factor)
    mask = jnp.expand_dims(mask, axis=-1)

    kernel = (None if fused.KERNELS is None else
              fused.ops().transition(fused.KERNELS, act.dtype, nc, num_intermediate))
    if kernel is not None:
      # one kernel: LayerNorm, both projections and the residual; the hidden activation stays on chip
      ln = fused.layer_norm_params('input_layer_norm', nc)
      t1 = fused.linear_params('transition1', nc, num_intermediate, act.dtype, 'relu')
      t2 = fused.linear_params('transition2', num_intermediate, nc, act.dtype,
                               utils.final_init(self.global_config))
      if normed_act is not None and residual is act:
        # the first projection a GEMM on the normed rows, the rest one kernel (colabfold_kernels' split_transition)
        split = fused.ops().split_transition(fused.KERNELS, act.dtype, nc, num_intermediate,
                                             act.shape[0] * act.shape[1])
        return split[0](act.reshape(-1, nc), normed_act.reshape(-1, nc), *t1, *t2, mask.reshape(-1),
                        eps=1e-5).reshape(act.shape)
      if residual is act:
        return kernel(act, *ln, *t1, *t2, mask.reshape(-1), add_input=True)
      out = kernel(act, *ln, *t1, *t2, mask.reshape(-1))
      return out if residual is None else residual + out

    act = common_modules.LayerNorm(
        axis=[-1],
        create_scale=True,
        create_offset=True,
        name='input_layer_norm')(
            act)

    transition_module = hk.Sequential([
        common_modules.Linear(
            num_intermediate,
            initializer='relu',
            name='transition1'), jax.nn.relu,
        common_modules.Linear(
            nc,
            initializer=utils.final_init(self.global_config),
            name='transition2')
    ])

    act = mapping.inference_subbatch(
        transition_module,
        self.global_config.subbatch_size,
        batched_args=[act],
        nonbatched_args=[],
        low_memory=self.global_config.subbatch_size is not None)

    return act if residual is None else residual + act


def glorot_uniform():
  return hk.initializers.VarianceScaling(scale=1.0,
                                         mode='fan_avg',
                                         distribution='uniform')


class Attention(hk.Module):
  """Multihead attention."""

  def __init__(self, config, global_config, output_dim, name='attention'):
    super().__init__(name=name)

    self.config = config
    self.global_config = global_config
    self.output_dim = output_dim

  def packed_kernel(self, act):
    """colabfold-kernels' packed-projection attention for self-attention on act, or None."""
    if fused.KERNELS is None:
      return None
    num_head = self.config.num_head
    key_dim = self.config.get('key_dim', int(act.shape[-1])) // num_head
    value_dim = self.config.get('value_dim', int(act.shape[-1])) // num_head
    return fused.ops().packed_attention(fused.KERNELS, act.dtype, key_dim, value_dim)

  def ln_projection_kernel(self, act):
    """The kernel that layer-norms act and projects q/k/v/gate and the pair bias, or None."""
    key_dim = self.config.get('key_dim', int(act.shape[-1])) // self.config.num_head
    return fused.ops().ln_projection(fused.KERNELS, act.dtype, int(act.shape[-1]),
                                     self.config.num_head * key_dim)

  def packed(self, act, mask, nonbatched_bias=None, column=False, query_ln=None, bias_w=None, residual=None,
             bias_ready=False, normed_act=None, next_ln=None):
    """Self-attention over the rows of act [X, Y, a], or its columns when column, on colabfold-kernels.

    One projection makes q/k/v/gate, which the attention kernel reads in place: no transposes. mask is [X, Y];
    nonbatched_bias [h, S, S] for the attended axis S. query_ln (scale, offset) layer-norms the raw act inside the
    projection, which also makes the bias from bias_w [a, h] when given. residual [X, Y, output_dim] is added to the
    output in the output projection's kernel. bias_ready: nonbatched_bias comes laid out as the attention kernel
    reads it (fused_ops.attention_bias_stride), which saves that kernel's wrapper a padding pass over it.
    """
    ops = fused.ops()
    X, Y, a = act.shape
    num_head = self.config.num_head
    key_dim = self.config.get('key_dim', a) // num_head
    value_dim = self.config.get('value_dim', a) // num_head
    w = [hk.get_parameter(n, shape=(a, num_head, d), dtype=act.dtype, init=glorot_uniform())
         for n, d in (('query_w', key_dim), ('key_w', key_dim), ('value_w', value_dim))]
    gate_bias = None
    if self.config.gating:
      w.append(hk.get_parameter('gating_w', shape=(a, num_head, value_dim), dtype=act.dtype,
                                init=hk.initializers.Constant(0.0)))
      gate_bias = hk.get_parameter('gating_b', shape=(num_head, value_dim), dtype=act.dtype,
                                   init=hk.initializers.Constant(1.0))
    slot_w = w
    w = jnp.stack(w, axis=1)
    from colabfold_kernels import layered  # pylint: disable=g-import-not-at-top
    # one position attended (a single-sequence MSA's columns): the softmax over one key is 1, so the output is the
    # gated value - only those two slots are projected and no attention runs
    single = (X if column else Y) == 1 and key_dim == value_dim
    if single:
      w, slot_w, bias_w = w[:, 2:], slot_w[2:], None
    if normed_act is not None:
      # the LayerNorm the module before emitted with its output (EvoformerIteration's chain): the projection is a
      # plain GEMM of it, in its dtype (float16 where the attention's softmax is)
      p = jnp.dot(normed_act.reshape(-1, a), w.reshape(a, -1).astype(normed_act.dtype))
    elif query_ln is None:
      p = jnp.dot(act.reshape(-1, a), w.reshape(a, -1))
    else:
      # the slots' weights [slots, a, heads * key_dim]; in a layer stack packed once for every block (layered.map),
      # and the kernel reads its block's
      packed_w = layered.map(lambda *ws: jnp.stack(ws).reshape(-1, a, num_head * key_dim), *slot_w)
      stride = (bias_w is not None and not column
                and ops.attention_bias_stride(fused.KERNELS, act.dtype, Y))
      out = self.ln_projection_kernel(act)(act.reshape(-1, a), *query_ln, packed_w, bias_w,
                                           f8_slots=(), f8_scales=None,
                                           **({'bias_rows': (Y, stride)} if stride else {}))
      p, b = out[:2]
      if stride:  # the bias as the attention kernel reads it: no pass over it there
        nonbatched_bias, bias_ready = b.reshape(-1, X, stride), True
      elif bias_w is not None:
        nonbatched_bias = b.reshape(-1, X, Y)
        if column:
          nonbatched_bias = jnp.swapaxes(nonbatched_bias, 1, 2)
    if single:
      p = p.reshape(X * Y, -1, num_head, value_dim)
      out = p[:, 0].astype(jnp.float32)
      if gate_bias is not None:
        out = out * jax.nn.sigmoid(p[:, 1].astype(jnp.float32) + gate_bias.astype(jnp.float32))
      out = out.astype(act.dtype)
    else:
      p = p.reshape(X, Y, -1, num_head, key_dim)
      kmask = fused.key_mask(mask, column)   # (made outside the layer stack: it depends on the mask alone)
      out = self.packed_kernel(act)(p, nonbatched_bias, kmask, gate_bias, sm_scale=key_dim**(-0.5), column=column,
                                    **({'bias_ready': True} if bias_ready else {}))
    o_init = hk.initializers.Constant(0.0) if self.global_config.zero_init else glorot_uniform()
    o_weights = hk.get_parameter('output_w', shape=(num_head, value_dim, self.output_dim),
                                 dtype=act.dtype, init=o_init)
    o_bias = hk.get_parameter('output_b', shape=(self.output_dim,), dtype=act.dtype,
                              init=hk.initializers.Constant(0.0))
    out = out.reshape(X * Y, -1)
    o_weights = layered.map(lambda t: t.reshape(-1, self.output_dim), o_weights)
    if next_ln is not None:
      # (out, LN(out)): the next module's LayerNorm emitted from the rows the output projection holds
      proj_ln = ops.output_projection_ln(fused.KERNELS, act.dtype, num_head * value_dim, self.output_dim)
      assert proj_ln is not None and residual is not None
      s_ln, o_ln, dt = next_ln
      m_out, y = proj_ln(out, o_weights, o_bias, residual.reshape(X * Y, -1), s_ln, o_ln, eps=1e-5, ln_dtype=dt)
      return m_out.reshape(X, Y, self.output_dim), y.reshape(X, Y, self.output_dim)
    proj = ops.output_projection(fused.KERNELS, act.dtype, num_head * value_dim, self.output_dim)
    if proj is not None:
      res = [] if residual is None else [residual.reshape(X * Y, -1)]
      return proj(out, o_weights, o_bias, *res).reshape(X, Y, self.output_dim)
    out = (jnp.dot(out, o_weights) + o_bias).reshape(X, Y, self.output_dim)
    return out if residual is None else residual + out

  def __call__(self, q_data, m_data, bias, nonbatched_bias=None):
    """Builds Attention module.

    Arguments:
      q_data: A tensor of queries, shape [batch_size, N_queries, q_channels].
      m_data: A tensor of memories from which the keys and values are
        projected, shape [batch_size, N_keys, m_channels].
      bias: A bias for the attention, shape [batch_size, N_queries, N_keys].
      nonbatched_bias: Shared bias, shape [N_queries, N_keys].

    Returns:
      A float32 tensor of shape [batch_size, N_queries, output_dim].
    """
    # Sensible default for when the config keys are missing
    key_dim = self.config.get('key_dim', int(q_data.shape[-1]))
    value_dim = self.config.get('value_dim', int(m_data.shape[-1]))
    num_head = self.config.num_head
    assert key_dim % num_head == 0
    assert value_dim % num_head == 0
    key_dim = key_dim // num_head
    value_dim = value_dim // num_head

    q_weights = hk.get_parameter(
        'query_w', shape=(q_data.shape[-1], num_head, key_dim),
        dtype=q_data.dtype,
        init=glorot_uniform())
    k_weights = hk.get_parameter(
        'key_w', shape=(m_data.shape[-1], num_head, key_dim),
        dtype=q_data.dtype,
        init=glorot_uniform())
    v_weights = hk.get_parameter(
        'value_w', shape=(m_data.shape[-1], num_head, value_dim),
        dtype=q_data.dtype,
        init=glorot_uniform())

    q = jnp.einsum('bqa,ahc->bqhc', q_data, q_weights) * key_dim**(-0.5)
    k = jnp.einsum('bka,ahc->bkhc', m_data, k_weights)
    v = jnp.einsum('bka,ahc->bkhc', m_data, v_weights)

    # ColabDesign2: AF3's attention kernel, on AF2's tensors.
    #
    # q/k/v are already (batch, seq, heads, dim) and the bias is already
    # (batch, heads, q, k) -- exactly tokamax's layout -- so this is a drop-in,
    # not a rewrite. AF3 dispatches every attention through
    # tokamax.dot_product_attention (model/network/modules.py:182); AF2 has
    # always built the full (b, h, q, k) logits matrix, which is quadratic in
    # sequence length. The flash kernels are linear.
    #
    # scale=1.0 because AF2 pre-scales q by key_dim**-0.5 above, and doubling
    # that would silently change every prediction.
    # Dispatch by size. Flash kernels are linear in sequence length where the
    # einsum is quadratic, but they carry per-call overhead and hardware limits,
    # so they only pay above a threshold -- measured on an A10, xla beats cudnn
    # at L=256 and loses 4.7x by L=1024.
    #
    # The hard constraint is the short case, not the slow one: AF2's MSA COLUMN
    # attention runs over the MSA depth axis, and design uses a single sequence,
    # so that axis is length 1. cuDNN rejects it outright ("Unsupported sequence
    # length Q 1, KV 1"), and the failure arrives as "vjp not implemented" from
    # several frames away.
    impl = self.global_config.get('flash_attention', None)
    min_len = self.global_config.get('flash_attention_min_len', 256)
    if (impl not in (None, 'none')
        and q_data.shape[-2] >= min_len and m_data.shape[-2] >= min_len):
      total_bias = bias
      if nonbatched_bias is not None:
        total_bias = total_bias + jnp.expand_dims(nonbatched_bias, axis=0)
      from ...model.components.attention import dot_product_attention as _flash_dpa
      weighted_avg = _flash_dpa(
          q, k, v, bias=total_bias, scale=1.0, implementation=impl)
    else:
      logits = jnp.einsum('bqhc,bkhc->bhqk', q, k) + bias
      if nonbatched_bias is not None:
        logits += jnp.expand_dims(nonbatched_bias, axis=0)

      # patch for jax > 0.3.25
      logits = jnp.clip(logits,-1e8,1e8)

      weights = jax.nn.softmax(logits)
      weighted_avg = jnp.einsum('bhqk,bkhc->bqhc', weights, v)

    if self.global_config.zero_init:
      init = hk.initializers.Constant(0.0)
    else:
      init = glorot_uniform()

    if self.config.gating:
      gating_weights = hk.get_parameter(
          'gating_w',
          shape=(q_data.shape[-1], num_head, value_dim),
          dtype=q_data.dtype,
          init=hk.initializers.Constant(0.0))
      gating_bias = hk.get_parameter(
          'gating_b',
          shape=(num_head, value_dim),
          dtype=q_data.dtype,
          init=hk.initializers.Constant(1.0))

      gate_values = jnp.einsum('bqc, chv->bqhv', q_data,
                               gating_weights) + gating_bias

      gate_values = jax.nn.sigmoid(gate_values)

      weighted_avg *= gate_values

    o_weights = hk.get_parameter(
        'output_w', shape=(num_head, value_dim, self.output_dim),
        dtype=q_data.dtype,
        init=init)
    o_bias = hk.get_parameter('output_b', shape=(self.output_dim,),
                              dtype=q_data.dtype,
                              init=hk.initializers.Constant(0.0))

    output = jnp.einsum('bqhc,hco->bqo', weighted_avg, o_weights) + o_bias

    return output


class GlobalAttention(hk.Module):
  """Global attention.

  Jumper et al. (2021) Suppl. Alg. 19 "MSAColumnGlobalAttention" lines 2-7
  """

  def __init__(self, config, global_config, output_dim, name='attention'):
    super().__init__(name=name)

    self.config = config
    self.global_config = global_config
    self.output_dim = output_dim

  def __call__(self, q_data, m_data, q_mask, bias):
    """Builds GlobalAttention module.

    Arguments:
      q_data: A tensor of queries with size [batch_size, N_queries,
        q_channels]
      m_data: A tensor of memories from which the keys and values
        projected. Size [batch_size, N_keys, m_channels]
      q_mask: A binary mask for q_data with zeros in the padded sequence
        elements and ones otherwise. Size [batch_size, N_queries, q_channels]
        (or broadcastable to this shape).
      bias: A bias for the attention.

    Returns:
      A float32 tensor of size [batch_size, N_queries, output_dim].
    """
    # Sensible default for when the config keys are missing
    key_dim = self.config.get('key_dim', int(q_data.shape[-1]))
    value_dim = self.config.get('value_dim', int(m_data.shape[-1]))
    num_head = self.config.num_head
    assert key_dim % num_head == 0
    assert value_dim % num_head == 0
    key_dim = key_dim // num_head
    value_dim = value_dim // num_head

    q_weights = hk.get_parameter(
        'query_w', shape=(q_data.shape[-1], num_head, key_dim),
        dtype=q_data.dtype,
        init=glorot_uniform())
    k_weights = hk.get_parameter(
        'key_w', shape=(m_data.shape[-1], key_dim),
        dtype=q_data.dtype,
        init=glorot_uniform())
    v_weights = hk.get_parameter(
        'value_w', shape=(m_data.shape[-1], value_dim),
        dtype=q_data.dtype,
        init=glorot_uniform())

    v = jnp.einsum('bka,ac->bkc', m_data, v_weights)

    q_avg = utils.mask_mean(q_mask, q_data, axis=1)

    q = jnp.einsum('ba,ahc->bhc', q_avg, q_weights) * key_dim**(-0.5)
    k = jnp.einsum('bka,ac->bkc', m_data, k_weights)
    bias = (1e9 * (q_mask[:, None, :, 0] - 1.))
    logits = jnp.einsum('bhc,bkc->bhk', q, k) + bias
    weights = jax.nn.softmax(logits)
    weighted_avg = jnp.einsum('bhk,bkc->bhc', weights, v)

    if self.global_config.zero_init:
      init = hk.initializers.Constant(0.0)
    else:
      init = glorot_uniform()

    o_weights = hk.get_parameter(
        'output_w', shape=(num_head, value_dim, self.output_dim),
        dtype=q_data.dtype,
        init=init)
    o_bias = hk.get_parameter('output_b', shape=(self.output_dim,),
                              dtype=q_data.dtype,
                              init=hk.initializers.Constant(0.0))

    if self.config.gating:
      gating_weights = hk.get_parameter(
          'gating_w',
          shape=(q_data.shape[-1], num_head, value_dim),
          dtype=q_data.dtype,
          init=hk.initializers.Constant(0.0))
      gating_bias = hk.get_parameter(
          'gating_b',
          shape=(num_head, value_dim),
          dtype=q_data.dtype,
          init=hk.initializers.Constant(1.0))

      gate_values = jnp.einsum('bqc, chv->bqhv', q_data, gating_weights)
      gate_values = jax.nn.sigmoid(gate_values + gating_bias)
      weighted_avg = weighted_avg[:, None] * gate_values
      output = jnp.einsum('bqhc,hco->bqo', weighted_avg, o_weights) + o_bias
    else:
      output = jnp.einsum('bhc,hco->bo', weighted_avg, o_weights) + o_bias
      output = output[:, None]
    return output


class MSARowAttentionWithPairBias(hk.Module):
  """MSA per-row attention biased by the pair representation.

  Jumper et al. (2021) Suppl. Alg. 7 "MSARowAttentionWithPairBias"
  """

  def __init__(self, config, global_config,
               name='msa_row_attention_with_pair_bias'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  takes_residual = True

  def __call__(self,
               msa_act,
               msa_mask,
               pair_act,
               pair_mask,
               residual=None,
               next_ln=None):
    """Builds MSARowAttentionWithPairBias module.

    Arguments:
      msa_act: [N_seq, N_res, c_m] MSA representation.
      msa_mask: [N_seq, N_res] mask of non-padded regions.
      pair_act: [N_res, N_res, c_z] pair representation.

    Returns:
      Update to msa_act, shape [N_seq, N_res, c_m].
    """
    c = self.config

    assert len(msa_act.shape) == 3
    assert len(msa_mask.shape) == 2
    assert c.orientation == 'per_row'

    attn_mod = Attention(
        c, self.global_config, msa_act.shape[-1])
    if attn_mod.packed_kernel(msa_act) is not None and attn_mod.ln_projection_kernel(msa_act) is not None:
      # colabfold-kernels: the query LayerNorm inside the kernel that projects q/k/v/gate; the pair's LayerNorm and
      # its bias projection in one pass (the normed pair is never written); the residual in the output projection
      n, cz = pair_act.shape[0], pair_act.shape[-1]
      init_factor = 1. / jnp.sqrt(int(cz))
      weights = hk.get_parameter(
          'feat_2d_weights', shape=(cz, c.num_head), dtype=msa_act.dtype,
          init=hk.initializers.RandomNormal(stddev=init_factor))
      feat_2d = fused.ops().ln_projection(fused.KERNELS, pair_act.dtype, cz)
      if feat_2d is not None:
        ln = fused.layer_norm_params('feat_2d_norm', cz)
        # ...written as the attention kernel reads it where it has such a layout. The pair mask this module adds to
        # the bias elsewhere (-1e9 where it is zero) is left to the key mask here: for a pair mask that is the outer
        # product of the residue mask - every prediction - the two mask the same keys, and a padded QUERY's row of
        # -1e9 overflows the kernel's half-precision softmax into NaN (found when the residue axis was padded to 8).
        stride = fused.ops().attention_bias_stride(fused.KERNELS, pair_act.dtype, n)
        nonbatched_bias = feat_2d(pair_act.reshape(-1, cz), *ln, None, weights,
                                  **({'bias_rows': (n, stride)} if stride else {}))[1].reshape(-1, n, stride or n)
        return attn_mod.packed(msa_act, msa_mask, nonbatched_bias,
                               query_ln=fused.layer_norm_params('query_norm', msa_act.shape[-1]), residual=residual,
                               bias_ready=bool(stride),
                               **({} if next_ln is None else {'next_ln': next_ln}))

    bias = (1e9 * (msa_mask - 1.))[:, None, None, :]
    assert len(bias.shape) == 4

    msa_act = common_modules.LayerNorm(
        axis=[-1], create_scale=True, create_offset=True, name='query_norm')(
            msa_act)

    pair_act = common_modules.LayerNorm(
        axis=[-1],
        create_scale=True,
        create_offset=True,
        name='feat_2d_norm')(
            pair_act)

    init_factor = 1. / jnp.sqrt(int(pair_act.shape[-1]))
    weights = hk.get_parameter(
        'feat_2d_weights',
        shape=(pair_act.shape[-1], c.num_head),
        dtype=msa_act.dtype,
        init=hk.initializers.RandomNormal(stddev=init_factor))
    nonbatched_bias = jnp.einsum('qkc,ch->hqk', pair_act, weights)
    nonbatched_bias = nonbatched_bias + (1e9 * (pair_mask - 1.0))
    
    msa_act = mapping.inference_subbatch(
        attn_mod,
        self.global_config.subbatch_size,
        batched_args=[msa_act, msa_act, bias],
        nonbatched_args=[nonbatched_bias],
        low_memory=self.global_config.subbatch_size is not None)

    return msa_act if residual is None else residual + msa_act


class MSAColumnAttention(hk.Module):
  """MSA per-column attention.

  Jumper et al. (2021) Suppl. Alg. 8 "MSAColumnAttention"
  """

  def __init__(self, config, global_config, name='msa_column_attention'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  takes_residual = True

  def __call__(self,
               msa_act,
               msa_mask,
               residual=None,
               normed_act=None,
               next_ln=None):
    """Builds MSAColumnAttention module.

    Arguments:
      msa_act: [N_seq, N_res, c_m] MSA representation.
      msa_mask: [N_seq, N_res] mask of non-padded regions.

    Returns:
      Update to msa_act, shape [N_seq, N_res, c_m]
    """
    c = self.config

    if msa_mask is None:
      # (the query LayerNorm's scale and offset, for the row attention to emit: EvoformerIteration)
      return fused.layer_norm_params('query_norm', msa_act.shape[-1])
    assert len(msa_act.shape) == 3
    assert len(msa_mask.shape) == 2
    assert c.orientation == 'per_column'

    attn_mod = Attention(
        c, self.global_config, msa_act.shape[-1])
    if attn_mod.packed_kernel(msa_act) is not None and attn_mod.ln_projection_kernel(msa_act) is not None:
      # colabfold-kernels attend down the columns in place: no transposed copies. A column with no live row at all
      # (a padded residue) keeps every key: with none its softmax is 0 / 0, and that position, masked everywhere
      # downstream, would still carry a NaN into what multiplies it by the mask
      keys = fused.outside(lambda m: jnp.where(m.max(axis=0, keepdims=True) > 0, m, 1.0).astype(m.dtype), msa_mask)
      chain = {} if next_ln is None else {'next_ln': next_ln}
      if normed_act is not None:
        # the query LayerNorm the row attention's output projection emitted: no pass of the MSA for it here
        return attn_mod.packed(msa_act, keys, column=True, residual=residual, normed_act=normed_act, **chain)
      return attn_mod.packed(msa_act, keys, column=True,
                             query_ln=fused.layer_norm_params('query_norm', msa_act.shape[-1]), residual=residual,
                             **chain)

    msa_act = jnp.swapaxes(msa_act, -2, -3)
    msa_mask = jnp.swapaxes(msa_mask, -1, -2)

    bias = (1e9 * (msa_mask - 1.))[:, None, None, :]
    assert len(bias.shape) == 4

    msa_act = common_modules.LayerNorm(
        axis=[-1], create_scale=True, create_offset=True, name='query_norm')(
            msa_act)

    msa_act = mapping.inference_subbatch(
        attn_mod,
        self.global_config.subbatch_size,
        batched_args=[msa_act, msa_act, bias],
        nonbatched_args=[],
        low_memory=self.global_config.subbatch_size is not None)

    msa_act = jnp.swapaxes(msa_act, -2, -3)

    return msa_act if residual is None else residual + msa_act


class MSAColumnGlobalAttention(hk.Module):
  """MSA per-column global attention.

  Jumper et al. (2021) Suppl. Alg. 19 "MSAColumnGlobalAttention"
  """

  def __init__(self, config, global_config, name='msa_column_global_attention'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self,
               msa_act,
               msa_mask):
    """Builds MSAColumnGlobalAttention module.

    Arguments:
      msa_act: [N_seq, N_res, c_m] MSA representation.
      msa_mask: [N_seq, N_res] mask of non-padded regions.

    Returns:
      Update to msa_act, shape [N_seq, N_res, c_m].
    """
    c = self.config

    assert len(msa_act.shape) == 3
    assert len(msa_mask.shape) == 2
    assert c.orientation == 'per_column'

    msa_act = jnp.swapaxes(msa_act, -2, -3)
    msa_mask = jnp.swapaxes(msa_mask, -1, -2)

    bias = (1e9 * (msa_mask - 1.))[:, None, None, :]
    assert len(bias.shape) == 4

    msa_act = common_modules.LayerNorm(
        axis=[-1], create_scale=True, create_offset=True, name='query_norm')(
            msa_act)

    attn_mod = GlobalAttention(
        c, self.global_config, msa_act.shape[-1],
        name='attention')
    # [N_seq, N_res, 1]
    msa_mask = jnp.expand_dims(msa_mask, axis=-1)
    msa_act = mapping.inference_subbatch(
        attn_mod,
        self.global_config.subbatch_size,
        batched_args=[msa_act, msa_act, msa_mask, bias],
        nonbatched_args=[],
        low_memory=self.global_config.subbatch_size is not None)

    msa_act = jnp.swapaxes(msa_act, -2, -3)

    return msa_act


class TriangleAttention(hk.Module):
  """Triangle Attention.

  Jumper et al. (2021) Suppl. Alg. 13 "TriangleAttentionStartingNode"
  Jumper et al. (2021) Suppl. Alg. 14 "TriangleAttentionEndingNode"
  """

  def __init__(self, config, global_config, name='triangle_attention'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  takes_residual = True

  def __call__(self, pair_act, pair_mask, residual=None):
    """Builds TriangleAttention module.

    Arguments:
      pair_act: [N_res, N_res, c_z] pair activations tensor
      pair_mask: [N_res, N_res] mask of non-padded regions in the tensor.

    Returns:
      Update to pair_act, shape [N_res, N_res, c_z].
    """
    c = self.config

    assert len(pair_act.shape) == 3
    assert len(pair_mask.shape) == 2
    assert c.orientation in ['per_row', 'per_column']

    attn_mod = Attention(
        c, self.global_config, pair_act.shape[-1])
    if attn_mod.packed_kernel(pair_act) is not None and attn_mod.ln_projection_kernel(pair_act) is not None:
      # colabfold-kernels: the query LayerNorm inside the kernel that projects q/k/v/gate and the bias, the attention
      # along either axis in place, the residual in the output projection. Every row shares one key mask
      column = c.orientation == 'per_column'
      init_factor = 1. / jnp.sqrt(int(pair_act.shape[-1]))
      weights = hk.get_parameter(
          'feat_2d_weights', shape=(pair_act.shape[-1], c.num_head), dtype=pair_act.dtype,
          init=hk.initializers.RandomNormal(stddev=init_factor))
      km = fused.outside(
          lambda m: jnp.broadcast_to(m.max(axis=1 if column else 0, keepdims=True), m.shape), pair_mask)
      return attn_mod.packed(pair_act, km, column=column,
                             query_ln=fused.layer_norm_params('query_norm', pair_act.shape[-1]),
                             bias_w=weights, residual=residual)

    if c.orientation == 'per_column':
      pair_act = jnp.swapaxes(pair_act, -2, -3)
      pair_mask = jnp.swapaxes(pair_mask, -1, -2)

    bias = (1e9 * (pair_mask - 1.))[:, None, None, :]
    assert len(bias.shape) == 4

    pair_act = common_modules.LayerNorm(
        axis=[-1], create_scale=True, create_offset=True, name='query_norm')(
            pair_act)

    init_factor = 1. / jnp.sqrt(int(pair_act.shape[-1]))
    weights = hk.get_parameter(
        'feat_2d_weights',
        shape=(pair_act.shape[-1], c.num_head),
        dtype=pair_act.dtype,
        init=hk.initializers.RandomNormal(stddev=init_factor))
    nonbatched_bias = jnp.einsum('qkc,ch->hqk', pair_act, weights)

    pair_act = mapping.inference_subbatch(
        attn_mod,
        self.global_config.subbatch_size,
        batched_args=[pair_act, pair_act, bias],
        nonbatched_args=[nonbatched_bias],
        low_memory=self.global_config.subbatch_size is not None)

    if c.orientation == 'per_column':
      pair_act = jnp.swapaxes(pair_act, -2, -3)

    return pair_act if residual is None else residual + pair_act


class MaskedMsaHead(hk.Module):
  """Head to predict MSA at the masked locations.

  The MaskedMsaHead employs a BERT-style objective to reconstruct a masked
  version of the full MSA, based on a linear projection of
  the MSA representation.
  Jumper et al. (2021) Suppl. Sec. 1.9.9 "Masked MSA prediction"
  """

  def __init__(self, config, global_config, name='masked_msa_head'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

    if global_config.multimer_mode:
      self.num_output = len(residue_constants.restypes_with_x_and_gap)
    else:
      self.num_output = config.num_output

  def __call__(self, representations, batch):
    """Builds MaskedMsaHead module.

    Arguments:
      representations: Dictionary of representations, must contain:
        * 'msa': MSA representation, shape [N_seq, N_res, c_m].
      batch: Batch, unused.

    Returns:
      Dictionary containing:
        * 'logits': logits of shape [N_seq, N_res, N_aatype] with
            (unnormalized) log probabilies of predicted aatype at position.
    """
    del batch
    logits = common_modules.Linear(
        self.num_output,
        initializer=utils.final_init(self.global_config),
        name='logits')(
            representations['msa'])
    return dict(logits=logits)

class PredictedLDDTHead(hk.Module):
  """Head to predict the per-residue LDDT to be used as a confidence measure.

  Jumper et al. (2021) Suppl. Sec. 1.9.6 "Model confidence prediction (pLDDT)"
  Jumper et al. (2021) Suppl. Alg. 29 "predictPerResidueLDDT_Ca"
  """

  def __init__(self, config, global_config, name='predicted_lddt_head'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, representations, batch):
    """Builds ExperimentallyResolvedHead module.

    Arguments:
      representations: Dictionary of representations, must contain:
        * 'structure_module': Single representation from the structure module,
             shape [N_res, c_s].
      batch: Batch, unused.

    Returns:
      Dictionary containing :
        * 'logits': logits of shape [N_res, N_bins] with
            (unnormalized) log probabilies of binned predicted lDDT.
    """
    act = representations['structure_module']

    act = common_modules.LayerNorm(
        axis=[-1],
        create_scale=True,
        create_offset=True,
        name='input_layer_norm')(
            act)

    act = common_modules.Linear(
        self.config.num_channels,
        initializer='relu',
        name='act_0')(
            act)
    act = jax.nn.relu(act)

    act = common_modules.Linear(
        self.config.num_channels,
        initializer='relu',
        name='act_1')(
            act)
    act = jax.nn.relu(act)

    logits = common_modules.Linear(
        self.config.num_bins,
        initializer=utils.final_init(self.global_config),
        name='logits')(
            act)
    # Shape (batch_size, num_res, num_bins)
    return dict(logits=logits)


class PredictedAlignedErrorHead(hk.Module):
  """Head to predict the distance errors in the backbone alignment frames.

  Can be used to compute predicted TM-Score.
  Jumper et al. (2021) Suppl. Sec. 1.9.7 "TM-score prediction"
  """

  def __init__(self, config, global_config,
               name='predicted_aligned_error_head'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, representations, batch):
    """Builds PredictedAlignedErrorHead module.

    Arguments:
      representations: Dictionary of representations, must contain:
        * 'pair': pair representation, shape [N_res, N_res, c_z].
      batch: Batch, unused.

    Returns:
      Dictionary containing:
        * logits: logits for aligned error, shape [N_res, N_res, N_bins].
        * bin_breaks: array containing bin breaks, shape [N_bins - 1].
    """

    act = representations['pair']

    # Shape (num_res, num_res, num_bins)
    logits = common_modules.Linear(
        self.config.num_bins,
        initializer=utils.final_init(self.global_config),
        name='logits')(act)
    # Shape (num_bins,)
    breaks = jnp.linspace(
        0., self.config.max_error_bin, self.config.num_bins - 1)
    return dict(logits=logits, breaks=breaks)


class ExperimentallyResolvedHead(hk.Module):
  """Predicts if an atom is experimentally resolved in a high-res structure.

  Only trained on high-resolution X-ray crystals & cryo-EM.
  Jumper et al. (2021) Suppl. Sec. 1.9.10 '"Experimentally resolved" prediction'
  """

  def __init__(self, config, global_config,
               name='experimentally_resolved_head'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, representations, batch):
    """Builds ExperimentallyResolvedHead module.

    Arguments:
      representations: Dictionary of representations, must contain:
        * 'single': Single representation, shape [N_res, c_s].
      batch: Batch, unused.

    Returns:
      Dictionary containing:
        * 'logits': logits of shape [N_res, 37],
            log probability that an atom is resolved in atom37 representation,
            can be converted to probability by applying sigmoid.
    """
    logits = common_modules.Linear(
        37,  # atom_exists.shape[-1]
        initializer=utils.final_init(self.global_config),
        name='logits')(representations['single'])
    return dict(logits=logits)


def _layer_norm(axis=-1, name='layer_norm'):
  return common_modules.LayerNorm(
      axis=axis,
      create_scale=True,
      create_offset=True,
      eps=1e-5,
      use_fast_variance=True,
      scale_init=hk.initializers.Constant(1.),
      offset_init=hk.initializers.Constant(0.),
      param_axis=axis,
      name=name)

class TriangleMultiplication(hk.Module):
  """Triangle multiplication layer ("outgoing" or "incoming").
  Jumper et al. (2021) Suppl. Alg. 11 "TriangleMultiplicationOutgoing"
  Jumper et al. (2021) Suppl. Alg. 12 "TriangleMultiplicationIncoming"
  """

  def __init__(self, config, global_config, name='triangle_multiplication'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  takes_residual = True

  def __call__(self, left_act, left_mask, residual=None):
    """Builds TriangleMultiplication module.
    Arguments:
      left_act: Pair activations, shape [N_res, N_res, c_z]
      left_mask: Pair mask, shape [N_res, N_res].
    Returns:
      Outputs, same shape/type as left_act.
    """

    if self.config.fuse_projection_weights:
      kernel = (None if fused.KERNELS is None else fused.ops().ln_gated_dual_proj(
          fused.KERNELS, left_act.dtype, left_act.shape[-1], self.config.num_intermediate_channel, tanh_gate=True))
      if kernel is not None:
        return self._kernel_triangle_multiplication(kernel, left_act, left_mask, residual)
      act = self._fused_triangle_multiplication(left_act, left_mask)
    else:
      act = self._triangle_multiplication(left_act, left_mask)
    return act if residual is None else residual + act

  @hk.transparent
  def _kernel_triangle_multiplication(self, ln_gdp, act, mask, residual):
    """The fused-weight path on colabfold-kernels: left_norm_input inside both kernels (the normed pair is never
    written out), the operands channel-major for the contraction, and the centre LayerNorm, output projection, gate
    and residual in one epilogue."""
    c = self.config
    gc = self.global_config
    ci, cz = c.num_intermediate_channel, act.shape[-1]
    n0, n1 = act.shape[0], act.shape[1]
    in_ln = fused.layer_norm_params('left_norm_input', cz)
    p_w, p_b = fused.linear_params('projection', cz, 2 * ci, act.dtype, 'linear')
    g_w, g_b = fused.linear_params('gate', cz, 2 * ci, act.dtype, utils.final_init(gc), bias_init=1.)
    lhs, rhs = c.equation.split('->')[0].split(',')
    left_p, right_p = ln_gdp(act.reshape(-1, cz), *in_ln, p_w, p_b, g_w, g_b, mask.reshape(-1))
    left_p, right_p = left_p.reshape(ci, n0, n1), right_p.reshape(ci, n0, n1)
    move = lambda t: t[-1] + t[:-1]          # 'ikc' -> 'cik'
    # (a sum over N overflows float16: its accumulator is float32)
    kw = {'preferred_element_type': jnp.float32} if act.dtype == jnp.float16 else {}
    tri = jnp.einsum(f'{move(lhs)},{move(rhs)}->cij', left_p, right_p, **kw)
    ln = fused.layer_norm_params('center_norm', ci)
    out_p = fused.linear_params('output_projection', ci, cz, act.dtype, utils.final_init(gc))
    gate_p = fused.linear_params('gating_linear', cz, cz, act.dtype, utils.final_init(gc), bias_init=1.)
    epilogue = fused.ops().trimul_epilogue_ln(fused.KERNELS, act.dtype, tanh_gate=True)
    out = epilogue(tri.reshape(ci, -1), act.reshape(-1, cz), *in_ln, *ln, *out_p, *gate_p, None,
                   add_input=residual is act).reshape(n0, n1, cz)
    return out if residual is None or residual is act else residual + out

  @hk.transparent
  def _triangle_multiplication(self, left_act, left_mask):
    """Implementation of TriangleMultiplication used in AF2 and AF-M<2.3."""
    c = self.config
    gc = self.global_config

    mask = left_mask[..., None]

    act = common_modules.LayerNorm(axis=[-1], create_scale=True, create_offset=True,
                       name='layer_norm_input')(left_act)
    input_act = act

    left_projection = common_modules.Linear(
        c.num_intermediate_channel,
        name='left_projection')
    left_proj_act = mask * left_projection(act)

    right_projection = common_modules.Linear(
        c.num_intermediate_channel,
        name='right_projection')
    right_proj_act = mask * right_projection(act)

    left_gate_values = jax.nn.sigmoid(common_modules.Linear(
        c.num_intermediate_channel,
        bias_init=1.,
        initializer=utils.final_init(gc),
        name='left_gate')(act))

    right_gate_values = jax.nn.sigmoid(common_modules.Linear(
        c.num_intermediate_channel,
        bias_init=1.,
        initializer=utils.final_init(gc),
        name='right_gate')(act))

    left_proj_act *= left_gate_values
    right_proj_act *= right_gate_values

    # "Outgoing" edges equation: 'ikc,jkc->ijc'
    # "Incoming" edges equation: 'kjc,kic->ijc'
    # Note on the Suppl. Alg. 11 & 12 notation:
    # For the "outgoing" edges, a = left_proj_act and b = right_proj_act
    # For the "incoming" edges, it's swapped:
    #   b = left_proj_act and a = right_proj_act
    act = jnp.einsum(c.equation, left_proj_act, right_proj_act)

    act = common_modules.LayerNorm(
        axis=[-1],
        create_scale=True,
        create_offset=True,
        name='center_layer_norm')(
            act)

    output_channel = int(input_act.shape[-1])

    act = common_modules.Linear(
        output_channel,
        initializer=utils.final_init(gc),
        name='output_projection')(act)

    gate_values = jax.nn.sigmoid(common_modules.Linear(
        output_channel,
        bias_init=1.,
        initializer=utils.final_init(gc),
        name='gating_linear')(input_act))
    act *= gate_values

    return act

  @hk.transparent
  def _fused_triangle_multiplication(self, left_act, left_mask):
    """TriangleMultiplication with fused projection weights."""
    mask = left_mask[..., None]
    c = self.config
    gc = self.global_config

    left_act = _layer_norm(axis=-1, name='left_norm_input')(left_act)

    # Both left and right projections are fused into projection.
    projection = common_modules.Linear(
        2*c.num_intermediate_channel, name='projection')
    proj_act = mask * projection(left_act)

    # Both left + right gate are fused into gate_values.
    gate_values = common_modules.Linear(
        2 * c.num_intermediate_channel,
        name='gate',
        bias_init=1.,
        initializer=utils.final_init(gc))(left_act)
    proj_act *= jax.nn.sigmoid(gate_values)

    left_proj_act = proj_act[:, :, :c.num_intermediate_channel]
    right_proj_act = proj_act[:, :, c.num_intermediate_channel:]
    act = jnp.einsum(c.equation, left_proj_act, right_proj_act)

    act = _layer_norm(axis=-1, name='center_norm')(act)

    output_channel = int(left_act.shape[-1])

    act = common_modules.Linear(
        output_channel,
        initializer=utils.final_init(gc),
        name='output_projection')(act)

    gate_values = common_modules.Linear(
        output_channel,
        bias_init=1.,
        initializer=utils.final_init(gc),
        name='gating_linear')(left_act)
    act *= jax.nn.sigmoid(gate_values)

    return act


class DistogramHead(hk.Module):
  """Head to predict a distogram.

  Jumper et al. (2021) Suppl. Sec. 1.9.8 "Distogram prediction"
  """

  def __init__(self, config, global_config, name='distogram_head'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, representations, batch):
    """Builds DistogramHead module.

    Arguments:
      representations: Dictionary of representations, must contain:
        * 'pair': pair representation, shape [N_res, N_res, c_z].
      batch: Batch, unused.

    Returns:
      Dictionary containing:
        * logits: logits for distogram, shape [N_res, N_res, N_bins].
        * bin_breaks: array containing bin breaks, shape [N_bins - 1,].
    """
    half_logits = common_modules.Linear(
        self.config.num_bins,
        initializer=utils.final_init(self.global_config),
        name='half_logits')(
            representations['pair'])

    logits = half_logits + jnp.swapaxes(half_logits, -2, -3)
    breaks = jnp.linspace(self.config.first_break, self.config.last_break,
                          self.config.num_bins - 1)

    return dict(logits=logits, bin_edges=breaks)


class OuterProductMean(hk.Module):
  """Computes mean outer product.

  Jumper et al. (2021) Suppl. Alg. 10 "OuterProductMean"
  """

  def __init__(self,
               config,
               global_config,
               num_output_channel,
               name='outer_product_mean'):
    super().__init__(name=name)
    self.global_config = global_config
    self.config = config
    self.num_output_channel = num_output_channel

  takes_residual = True

  # up to this many MSA rows the fused path folds the output weights into the right side and contracts rows and
  # channels in one product (ColabFold's AlphaFold: fewer operations below num_outer_channel rows)
  REASSOCIATE_ROWS = 16
  # the fused path's [rows, c * e, d] intermediate is kept near this many bytes by taking the left side in row blocks
  BUDGET_BYTES = 512 * 1024 * 1024

  @hk.transparent
  def _kernel_call(self, act, mask, residual):
    """The update on colabfold-kernels, as ColabFold's AlphaFold computes it: LayerNorm and both projections in one
    kernel; for a few rows one product with the output weights folded in (and the bias, mask norm and residual in the
    same kernel where there is one); otherwise two products that need no transpose of their intermediate."""
    gc, c = self.global_config, self.config
    ops, epsilon = fused.ops(), 1e-3
    cm, co, cz = int(act.shape[-1]), c.num_outer_channel, self.num_output_channel
    dtype = act.dtype
    ln = fused.layer_norm_params('layer_norm_input', cm)
    lp = fused.linear_params('left_projection', cm, co, dtype, 'linear')
    rp = fused.linear_params('right_projection', cm, co, dtype, 'linear')
    left_act, right_act = self._opm_proj(act, *ln, *lp, *rp, mask)
    init_w = (hk.initializers.Constant(0.0) if gc.zero_init
              else hk.initializers.VarianceScaling(scale=2., mode='fan_in'))
    output_w = hk.get_parameter('output_w', shape=(co, co, cz), dtype=dtype, init=init_w)
    output_b = hk.get_parameter('output_b', shape=(cz,), dtype=dtype, init=hk.initializers.Constant(0.0))
    wide = {'preferred_element_type': jnp.float32} if dtype == jnp.float16 else {}
    rows, n, _ = left_act.shape
    maskf = mask.astype(jnp.float32)
    norm = jnp.einsum('ab,ad->bd', maskf, maskf)
    if rows <= self.REASSOCIATE_ROWS:
      t = jnp.einsum('ade,cef->acdf', right_act, output_w, **wide).astype(dtype)
      t = t.reshape(rows * co, n * cz)
      lhs = jnp.transpose(left_act, [1, 0, 2]).reshape(n, -1)
      kernel = ops.opm_update(fused.KERNELS, dtype, lhs.shape[1], cz)
      if kernel is not None:
        res = [] if residual is None else [residual]
        return kernel(lhs, t.reshape(t.shape[0], n, -1), output_b, norm.astype(dtype), *res)
      out = jnp.einsum('bk,kn->bn', lhs, t, **wide).reshape(n, n, -1) + output_b
    else:
      w_flat = output_w.reshape(-1, cz)
      right_t = jnp.transpose(right_act, [0, 2, 1])            # [a, e, d], once

      def chunk(left):
        # [b, c, e, d] is the first product's own layout and the second, batched over b, reads it in place
        x = jnp.einsum('abc,aed->bced', left, right_t, **wide)
        x = x.reshape(x.shape[0], -1, x.shape[-1])
        return jnp.einsum('bkd,bkf->bdf', x, jnp.broadcast_to(w_flat, (x.shape[0],) + w_flat.shape), **wide) + output_b
      block = max(1, min(n, self.BUDGET_BYTES // max(1, co * co * n * 4)))
      out = (chunk(left_act) if block >= n else
             jnp.concatenate([chunk(left_act[:, start:start + block]) for start in range(0, n, block)], axis=0))
    out = (out.astype(jnp.float32) / (epsilon + norm[..., None])).astype(dtype)
    return out if residual is None else residual + out

  def __call__(self, act, mask, residual=None):
      """Builds OuterProductMean module."""
      gc = self.global_config
      c = self.config
      epsilon = 1e-3

      # Extract masks from dict
      if isinstance(mask, dict):
        msa_mask = mask["msa"][..., None]
        cov_mask = mask.get("cov", None)
      else:
        msa_mask = mask[..., None]
        cov_mask = None

      if fused.KERNELS is not None and cov_mask is None:
        self._opm_proj = fused.ops().opm_projection(fused.KERNELS, act.dtype, int(act.shape[-1]), c.num_outer_channel)
        if self._opm_proj is not None:
          return self._kernel_call(act, msa_mask[..., 0], residual)

      act = common_modules.LayerNorm([-1], True, True, name='layer_norm_input')(act)

      left_act = msa_mask * common_modules.Linear(
          c.num_outer_channel,
          initializer='linear',
          name='left_projection')(act)

      right_act = msa_mask * common_modules.Linear(
          c.num_outer_channel,
          initializer='linear',
          name='right_projection')(act)

      if gc.zero_init:
        init_w = hk.initializers.Constant(0.0)
      else:
        init_w = hk.initializers.VarianceScaling(scale=2., mode='fan_in')

      output_w = hk.get_parameter(
          'output_w',
          shape=(c.num_outer_channel, c.num_outer_channel,
                 self.num_output_channel),
          dtype=act.dtype,
          init=init_w)
      output_b = hk.get_parameter(
          'output_b', shape=(self.num_output_channel,),
          dtype=act.dtype,
          init=hk.initializers.Constant(0.0))

      if cov_mask is not None:

        left_act_sum = left_act.sum(0)
        norm_seq = msa_mask.sum(0) + epsilon
        right_act_mean = right_act.sum(0) / norm_seq
        
        left_act_sum = left_act_sum[None, :, :]
        cov_mask = cov_mask.T[None, :, :]

      def compute_chunk(left_act_chunk, left_act_sum_chunk=None, cov_mask_chunk=None):
        left_act_chunk = jnp.transpose(left_act_chunk, [0, 2, 1])
        act = jnp.einsum('acb,ade->dceb', left_act_chunk, right_act)
        
        if cov_mask is not None:
          left_act_sum_chunk = jnp.transpose(left_act_sum_chunk, [0, 2, 1])[0]
          cov_mask_chunk = cov_mask_chunk[0].T[:, None, None, :]
          
          act_alt = jnp.einsum('cb,de->dceb', left_act_sum_chunk, right_act_mean)
          act = act * cov_mask_chunk + act_alt * (1 - cov_mask_chunk)
        
        act = jnp.einsum('dceb,cef->dbf', act, output_w) + output_b
        return jnp.transpose(act, [1, 0, 2])

      if cov_mask is not None:
        batched_args = [left_act, left_act_sum, cov_mask]
      else:
        batched_args = [left_act]

      act = mapping.inference_subbatch(
          compute_chunk,
          c.chunk_size,
          batched_args=batched_args,
          nonbatched_args=[],
          low_memory=True,
          input_subbatch_dim=1,
          output_subbatch_dim=0)

      norm = jnp.einsum('abc,adc->bdc', msa_mask, msa_mask)
      act /= epsilon + norm

      return act if residual is None else residual + act

def dgram_from_positions(positions, num_bins, min_bin, max_bin):
  """Compute distogram from amino acid positions.
  Arguments:
    positions: [N_res, 3] Position coordinates.
    num_bins: The number of bins in the distogram.
    min_bin: The left edge of the first bin.
    max_bin: The left edge of the final bin. The final bin catches
        everything larger than `max_bin`.
  Returns:
    Distogram with the specified number of bins.
  """
  def squared_difference(x, y):
    return jnp.square(x - y)

  lower_breaks = jnp.linspace(min_bin, max_bin, num_bins)
  lower_breaks = jnp.square(lower_breaks)
  upper_breaks = jnp.concatenate([lower_breaks[1:],jnp.array([1e8], dtype=jnp.float32)], axis=-1)
  dist2 = jnp.sum(
      squared_difference(
          jnp.expand_dims(positions, axis=-2),
          jnp.expand_dims(positions, axis=-3)),
      axis=-1, keepdims=True)

  return ((dist2 > lower_breaks).astype(jnp.float32) * (dist2 < upper_breaks).astype(jnp.float32))

def dgram_from_positions_soft(positions, num_bins, min_bin, max_bin, temp=2.0):
  '''soft positions to dgram converter'''
  lower_breaks = jnp.append(-1e8,jnp.linspace(min_bin, max_bin, num_bins))
  upper_breaks = jnp.append(lower_breaks[1:],1e8)
  dist = jnp.sqrt(jnp.square(positions[...,:,None,:] - positions[...,None,:,:]).sum(-1,keepdims=True) + 1e-8)
  o = jax.nn.sigmoid((dist - lower_breaks)/temp) * jax.nn.sigmoid((upper_breaks - dist)/temp)
  o = o/(o.sum(-1,keepdims=True) + 1e-8)
  return o[...,1:]

def pseudo_beta_fn(aatype, all_atom_positions, all_atom_mask=None):
  """Create pseudo beta features."""
  
  ca_idx = residue_constants.atom_order['CA']
  cb_idx = residue_constants.atom_order['CB']

  # set gap character to alanine
  aatype = jnp.where(jnp.equal(aatype, 21),0,aatype)

  is_gly = jnp.equal(aatype, residue_constants.restype_order['G'])
  is_gly_tile = jnp.tile(is_gly[..., None], [1] * len(is_gly.shape) + [3])
  pseudo_beta = jnp.where(is_gly_tile, all_atom_positions[..., ca_idx, :], all_atom_positions[..., cb_idx, :])

  if all_atom_mask is None:
    return pseudo_beta
  else:
    pseudo_beta_mask = jnp.where(is_gly, all_atom_mask[..., ca_idx], all_atom_mask[..., cb_idx])
    pseudo_beta_mask = pseudo_beta_mask.astype(jnp.float32)
    return pseudo_beta, pseudo_beta_mask

class EvoformerIteration(hk.Module):
  """Single iteration (block) of Evoformer stack.
  Jumper et al. (2021) Suppl. Alg. 6 "EvoformerStack" lines 2-10
  """

  def __init__(self, config, global_config, is_extra_msa,
               name='evoformer_iteration'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config
    self.is_extra_msa = is_extra_msa

  def __call__(self, activations, masks, use_dropout, safe_key=None):
    """Builds EvoformerIteration module.

    Arguments:
      activations: Dictionary containing activations:
        * 'msa': MSA activations, shape [N_seq, N_res, c_m].
        * 'pair': pair activations, shape [N_res, N_res, c_z].
      masks: Dictionary of masks:
        * 'msa': MSA mask, shape [N_seq, N_res].
        * 'pair': pair mask, shape [N_res, N_res].
      safe_key: prng.SafeKey encapsulating rng key.

    Returns:
      Outputs, same shape/type as act.
    """
    c = self.config
    gc = self.global_config

    msa_act, pair_act = activations['msa'], activations['pair']

    if safe_key is None:
      safe_key = prng.SafeKey(hk.next_rng_key())

    pair_mask = masks['pair']
    msa_mask_dict = {
      "msa":masks['msa'], 
      "cov":masks.get("cov",None)
    }

    dropout_wrapper_fn = functools.partial(
        dropout_wrapper,
        global_config=gc,
        use_dropout=use_dropout)

    safe_key, *sub_keys = safe_key.split(11)
    sub_keys = iter(sub_keys)

    outer_module = OuterProductMean(
        config=c.outer_product_mean,
        global_config=self.global_config,
        num_output_channel=int(pair_act.shape[-1]),
        name='outer_product_mean')

    # ColabDesign2: outer_product_mean.first as a COMPILE-TIME setting (the config
    # bool), i.e. gamma's plain path -- OPM before the MSA stack (first=True,
    # multimer) or after it (first=False, monomer). No traced blend / no double
    # OPM. This recompiles on a monomer<->multimer switch; the traced blend that
    # avoided that was proven value-equivalent (bypass test), so this is a safe
    # simplification. FUTURE: jax.lax.cond for no-recompile without the blend.
    opm_first = bool(c.outer_product_mean.first)

    if opm_first:
      pair_act = dropout_wrapper_fn(
          outer_module, msa_act, msa_mask_dict,
          safe_key=next(sub_keys), output_act=pair_act)
    pair_for_msa = pair_act

    # On the fused kernels each MSA module's output projection emits the next one's LayerNorm from the rows it holds
    # (the column attention's, then the transition's where colabfold-kernels splits it): a LayerNorm pass over the
    # MSA saved each. As ColabFold's AlphaFold chains them, without its link from one block to the next.
    cm = int(msa_act.shape[-1])
    rows = msa_act.shape[0]
    col_ln = trans_ln = None
    column_mod = (MSAColumnAttention(c.msa_column_attention, gc, name='msa_column_attention')
                  if not self.is_extra_msa else
                  MSAColumnGlobalAttention(c.msa_column_attention, gc, name='msa_column_global_attention'))
    transition_mod = Transition(c.msa_transition, gc, name='msa_transition')
    if (fused.KERNELS is not None and not self.is_extra_msa and cm == 256 and rows > 1
        and msa_act.dtype == jnp.bfloat16
        and fused.ops().output_projection_ln(fused.KERNELS, msa_act.dtype, cm, cm) is not None
        and Attention(c.msa_column_attention, gc, cm).ln_projection_kernel(msa_act) is not None):
      half = jnp.float16 if fused.ops().half_attention(fused.KERNELS) else msa_act.dtype
      col_ln = (*column_mod(msa_act, None), half)
      if fused.ops().split_transition(fused.KERNELS, msa_act.dtype, cm,
                                      int(cm * c.msa_transition.num_intermediate_factor),
                                      rows * msa_act.shape[1]) is not None:
        trans_ln = (*transition_mod(msa_act, None), jnp.float16)

    msa_act = dropout_wrapper_fn(
        MSARowAttentionWithPairBias(
            c.msa_row_attention_with_pair_bias, gc,
            name='msa_row_attention_with_pair_bias'),
        msa_act,
        msa_mask_dict["msa"],
        safe_key=next(sub_keys),
        pair_act=pair_for_msa,
        pair_mask=pair_mask,
        **({} if col_ln is None else {'next_ln': col_ln}))
    msa_act, col_normed = msa_act if col_ln is not None else (msa_act, None)

    msa_act = dropout_wrapper_fn(
        column_mod,
        msa_act,
        msa_mask_dict["msa"],
        safe_key=next(sub_keys),
        **({} if col_normed is None else {'normed_act': col_normed}),
        **({} if trans_ln is None or col_normed is None else {'next_ln': trans_ln}))
    msa_act, trans_normed = msa_act if (trans_ln is not None and col_normed is not None) else (msa_act, None)

    msa_act = dropout_wrapper_fn(
        transition_mod,
        msa_act,
        msa_mask_dict["msa"],
        safe_key=next(sub_keys),
        **({} if trans_normed is None else {'normed_act': trans_normed}))

    if not opm_first:
      # OPM after the MSA stack (the "last" placement)
      pair_act = dropout_wrapper_fn(
          outer_module, msa_act, msa_mask_dict,
          safe_key=next(sub_keys), output_act=pair_act)

    pair_act = dropout_wrapper_fn(
        TriangleMultiplication(c.triangle_multiplication_outgoing, gc,
                               name='triangle_multiplication_outgoing'),
        pair_act,
        pair_mask,
        safe_key=next(sub_keys))
    pair_act = dropout_wrapper_fn(
        TriangleMultiplication(c.triangle_multiplication_incoming, gc,
                               name='triangle_multiplication_incoming'),
        pair_act,
        pair_mask,
        safe_key=next(sub_keys))

    pair_act = dropout_wrapper_fn(
        TriangleAttention(c.triangle_attention_starting_node, gc,
                          name='triangle_attention_starting_node'),
        pair_act,
        pair_mask,
        safe_key=next(sub_keys))
    pair_act = dropout_wrapper_fn(
        TriangleAttention(c.triangle_attention_ending_node, gc,
                          name='triangle_attention_ending_node'),
        pair_act,
        pair_mask,
        safe_key=next(sub_keys))

    pair_act = dropout_wrapper_fn(
        Transition(c.pair_transition, gc, name='pair_transition'),
        pair_act,
        pair_mask,
        safe_key=next(sub_keys))

    return {'msa': msa_act, 'pair': pair_act}


####################################################################


# ===== multimer forward wrapper (merged from modules_multimer) =====
class AlphaFoldIteration(hk.Module):
  """A single recycling iteration of AlphaFold architecture.

  Computes ensembled (averaged) representations from the provided features.
  These representations are then passed to the various heads
  that have been requested by the configuration file.
  """

  def __init__(self, config, global_config, name='alphafold_iteration'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self,
               batch,
               safe_key=None):


    # Compute representations for each MSA sample and average.
    embedding_module = EmbeddingsAndEvoformer(
        self.config.embeddings_and_evoformer, self.global_config)

    safe_key, safe_subkey = safe_key.split()
    representations = embedding_module(batch, safe_key=safe_subkey)

    self.representations = representations
    self.batch = batch
    self.heads = {}
    for head_name, head_config in sorted(self.config.heads.items()):
      if not head_config.weight:
        continue  # Do not instantiate zero-weight heads.

      head_factory = {
          'masked_msa':
              MaskedMsaHead,
          'distogram':
              DistogramHead,
          'structure_module':
              folding.StructureModule,
          'predicted_aligned_error':
              PredictedAlignedErrorHead,
          'predicted_lddt':
              PredictedLDDTHead,
          'experimentally_resolved':
              ExperimentallyResolvedHead,
      }[head_name]
      self.heads[head_name] = (head_config,
                               head_factory(head_config, self.global_config))

    # ColabDesign2: run the structure module only if its head is kept (nonzero
    # weight). A distogram-only objective (fixbb) drops it via heads=['distogram']
    # and saves the 8 IPA layers; the confidence heads that read its output are
    # already zero-weight and skipped below. (Also fixes a KeyError when the head
    # was dropped -- this line used to access it unconditionally.)
    if 'structure_module' in self.heads:
      _, fold_module = self.heads['structure_module']
      structure_module_output = fold_module(representations, batch)
    else:
      structure_module_output = None


    ret = {}
    ret['representations'] = representations

    for name, (head_config, module) in self.heads.items():
      if name == 'structure_module' and structure_module_output is not None:
        ret[name] = structure_module_output
        representations['structure_module'] = structure_module_output.pop('act')
      # Skip confidence heads until StructureModule is executed.
      elif name in {'predicted_lddt', 'predicted_aligned_error',
                    'experimentally_resolved'}:
        continue
      else:
        ret[name] = module(representations, batch)


    # Add confidence heads after StructureModule is executed.
    if self.config.heads.get('predicted_lddt.weight', 0.0):
      name = 'predicted_lddt'
      head_config, module = self.heads[name]
      ret[name] = module(representations, batch)

    if self.config.heads.experimentally_resolved.weight:
      name = 'experimentally_resolved'
      head_config, module = self.heads[name]
      ret[name] = module(representations, batch)

    if self.config.heads.get('predicted_aligned_error.weight', 0.0):
      name = 'predicted_aligned_error'
      head_config, module = self.heads[name]
      ret[name] = module(representations, batch)
      # Will be used for ipTM computation.
      ret[name]['asym_id'] = batch['asym_id']

    return ret

class AlphaFold(hk.Module):
  """AlphaFold-Multimer model with recycling.
  """

  def __init__(self, config, name='alphafold'):
    super().__init__(name=name)
    self.config = config
    self.global_config = config.global_config

  def __call__(
      self,
      batch,
      safe_key=None):

    c = self.config
    impl = AlphaFoldIteration(c, self.global_config)

    if safe_key is None:
      safe_key = prng.SafeKey(hk.next_rng_key())
    elif isinstance(safe_key, jnp.ndarray):
      safe_key = prng.SafeKey(safe_key)

    assert isinstance(batch, dict)
    num_res = batch['aatype'].shape[0]
    
    def get_prev(ret, use_dgram=False):
      new_prev = {
          'prev_msa_first_row': ret['representations']['msa_first_row'],
          'prev_pair': ret['representations']['pair'],
      }
      # ColabDesign2: no structure module (distogram-only objective) -> no
      # coordinate-based recycling state. Only reachable at num_recycle=0
      # (make_config forbids dropping heads with recycling), so prev is unused.
      if 'structure_module' not in ret:
        return new_prev
      if use_dgram:
        if self.global_config.use_dgram_pred:
          dgram = jax.nn.softmax(ret["distogram"]["logits"])
          dgram_map = jax.nn.one_hot(jnp.repeat(jnp.append(0,jnp.arange(15)),4),15).at[:,0].set(0)
          new_prev['prev_dgram'] = dgram @ dgram_map
        else:
          pos = ret['structure_module']['final_atom_positions']
          prev_pseudo_beta = pseudo_beta_fn(batch['aatype'], pos)
          new_prev['prev_dgram'] = dgram_from_positions(prev_pseudo_beta, min_bin=3.25, max_bin=20.75, num_bins=15)
      else:
        new_prev['prev_pos'] = ret['structure_module']['final_atom_positions']

      return new_prev

    def apply_network(prev, safe_key):
      recycled_batch = {**batch, **prev}
      return impl(
          batch=recycled_batch,
          safe_key=safe_key)
    
    prev = batch.pop("prev")
    ret = apply_network(prev=prev, safe_key=safe_key)
    ret["prev"] = get_prev(ret, use_dgram="prev_dgram" in prev)
    
    return ret

class EmbeddingsAndEvoformer(hk.Module):
  """Embeds the input data and runs Evoformer.

  Produces the MSA, single and pair representations.
  """

  def __init__(self, config, global_config, name='evoformer'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def _relative_encoding(self, batch):
    """Add relative position encodings.

    For position (i, j), the value is (i-j) clipped to [-k, k] and one-hotted.

    Args:
      batch: batch.
    Returns:
      Feature embedding using the features as described before.
    """
    c = self.config
    gc = self.global_config
    rel_feats = []
    asym_id = batch['asym_id']
    asym_id_same = jnp.equal(asym_id[:, None], asym_id[None, :])

    if "offset" in batch:
      offset = batch['offset']
    else:
      pos = batch['residue_index']
      offset = pos[:, None] - pos[None, :]


    dtype = jnp.bfloat16 if gc.bfloat16 else jnp.float32

    # add residue index
    if c.pseudo_multimer:
      o = asym_id[:,None] - asym_id[None,:]
      offset_asym_id = jnp.where(o > 0, c.max_relative_idx, -c.max_relative_idx)
      offset = jnp.where(o == 0, offset, offset_asym_id)
      clipped_offset = jnp.clip(offset + c.max_relative_idx, 0, 2 * c.max_relative_idx)
      rel_pos = jax.nn.one_hot(clipped_offset, 2 * c.max_relative_idx + 2)
    else:
      clipped_offset = jnp.clip(offset + c.max_relative_idx, 0, 2 * c.max_relative_idx)
      final_offset = jnp.where(asym_id_same, clipped_offset,
                               (2 * c.max_relative_idx + 1) *
                               jnp.ones_like(clipped_offset))
      rel_pos = jax.nn.one_hot(final_offset, 2 * c.max_relative_idx + 2)
    
    rel_feats.append(rel_pos)

    # add entity info
    entity_id = jnp.zeros_like(batch['entity_id']) if c.pseudo_multimer else batch['entity_id']
    entity_id_same = jnp.equal(entity_id[:, None], entity_id[None, :])
    rel_feats.append(entity_id_same.astype(rel_pos.dtype)[..., None])

    # add symmetry info
    sym_id = jnp.zeros_like(batch['sym_id']) if c.pseudo_multimer else batch['sym_id']
    rel_sym_id = sym_id[:, None] - sym_id[None, :]
    max_rel_chain = c.max_relative_chain
    clipped_rel_chain = jnp.clip(rel_sym_id + max_rel_chain, 0, 2 * max_rel_chain)
    final_rel_chain = jnp.where(entity_id_same, clipped_rel_chain,
                                (2 * max_rel_chain + 1) *
                                jnp.ones_like(clipped_rel_chain))
    rel_chain = jax.nn.one_hot(final_rel_chain, 2 * c.max_relative_chain + 2)
    rel_feats.append(rel_chain)

    # combine features
    rel_feat = jnp.concatenate(rel_feats, axis=-1)
    rel_feat = rel_feat.astype(dtype)
    return common_modules.Linear(
        c.pair_channel,
        name='position_activations')(rel_feat)

  def __call__(self, batch, safe_key=None):

    c = self.config
    gc = self.global_config

    batch = dict(batch)
    dtype = jnp.bfloat16 if gc.bfloat16 else jnp.float32

    if safe_key is None:
      safe_key = prng.SafeKey(hk.next_rng_key())

    output = {}
    with utils.bfloat16_context():
      
      msa_feat = batch['msa_feat'].astype(dtype)
      target_feat = jnp.pad(batch["target_feat"].astype(dtype),[[0,0],[0,1]])

      if c.query_bias:
        avg_target = target_feat
      else:
        print("query bias disabled")
        msa_mask = batch['msa_mask'].astype(dtype)
        avg_target = jnp.sum(msa_feat[:,:,:20],0) / (jnp.sum(msa_mask[:,:,None],0) + 1e-8)
        avg_target = jnp.pad(avg_target,[[0,0],[0,1]])        

      preprocess_1d = common_modules.Linear(c.msa_channel, name='preprocess_1d')(avg_target)
      preprocess_1d = jnp.where(target_feat.sum(-1,keepdims=True) == 0, 0, preprocess_1d)

      preprocess_msa = common_modules.Linear(c.msa_channel, name='preprocess_msa')(msa_feat)
      msa_activations = preprocess_1d[None] + preprocess_msa
      num_msa_sequences = msa_activations.shape[0]

      left_single = common_modules.Linear(c.pair_channel, name='left_single')(target_feat)
      right_single = common_modules.Linear(c.pair_channel, name='right_single')(target_feat)
      pair_activations = left_single[:, None] + right_single[None]
      mask_2d = batch['seq_mask'][:, None] * batch['seq_mask'][None, :]

      # allow for custom mask_2d
      if "mask_2d" in batch:
        mask_2d = jnp.where(batch["mask_2d"], mask_2d, 0)

      mask_2d = mask_2d.astype(dtype)

      if c.recycle_pos:
        if "prev_dgram" in batch:
          dgram = batch["prev_dgram"]
        else:        
          prev_pseudo_beta = pseudo_beta_fn(batch['aatype'], batch['prev_pos'])
          dgram = dgram_from_positions(prev_pseudo_beta, **self.config.prev_pos)
        
        dgram = dgram.astype(dtype)
        pair_activations += common_modules.Linear(c.pair_channel, name='prev_pos_linear')(dgram)

      if c.recycle_features:
        prev_msa_first_row = common_modules.LayerNorm(
            axis=[-1],
            create_scale=True,
            create_offset=True,
            name='prev_msa_first_row_norm')(batch['prev_msa_first_row']).astype(dtype)
        
        msa_activations = msa_activations.at[0].add(prev_msa_first_row)

        pair_activations += common_modules.LayerNorm(
            axis=[-1],
            create_scale=True,
            create_offset=True,
            name='prev_pair_norm')(batch['prev_pair']).astype(dtype)

      if c.max_relative_idx:
        pair_activations += self._relative_encoding(batch)

      # WHICH TEMPLATE EMBEDDER. The monomer and multimer architectures differ
      # (see MonomerSingleTemplateEmbedding), and each checkpoint has weights
      # for exactly one of them. `embed_torsion_angles` is a monomer-only config
      # field, so the config that selected the parameter names also selects the
      # module -- the two cannot drift apart.
      monomer_templates = 'embed_torsion_angles' in c.template
      if c.template.enabled:
        template_module = (MonomerTemplateEmbedding if monomer_templates
                           else TemplateEmbedding)(c.template, gc)
        template_batch = {
            'template_aatype': batch['template_aatype'],
            'template_all_atom_positions': batch['template_all_atom_positions'],
            'template_all_atom_mask': batch['template_all_atom_mask']
        }
        if "template_dgram" in batch:
          template_batch["template_dgram"] = batch["template_dgram"]

        
        if "interchain_mask" in batch:
          multichain_mask = batch["interchain_mask"]
        
        else:
          # Construct a mask such that only intra-chain template features are
          # computed, since all templates are for each chain individually.
          multichain_mask = batch['asym_id'][:, None] == batch['asym_id'][None, :]

        if "mask_template_interchain" in batch:
          multichain_mask = jnp.where(batch["mask_template_interchain"], multichain_mask, True)
        

        safe_key, safe_subkey = safe_key.split()
        if monomer_templates:
          # the monomer embedder takes the pseudo-beta features directly and
          # names its padding mask `mask_2d`
          template_batch['template_pseudo_beta'] = batch['template_pseudo_beta']
          template_batch['template_pseudo_beta_mask'] = (
              batch['template_pseudo_beta_mask'])
          template_batch['template_mask'] = batch['template_mask']
          template_act = template_module(
              query_embedding=pair_activations,
              template_batch=template_batch,
              mask_2d=mask_2d,
              multichain_mask_2d=multichain_mask,
              use_dropout=batch["use_dropout"],
              safe_key=safe_subkey)
        else:
          template_act = template_module(
              query_embedding=pair_activations,
              template_batch=template_batch,
              padding_mask_2d=mask_2d,
              multichain_mask_2d=multichain_mask,
              use_dropout=batch["use_dropout"],
              safe_key=safe_subkey)
        pair_activations += template_act

      # Extra MSA stack.
      extra_msa_feat = batch["extra_msa_feat"]
      extra_msa_mask = batch["extra_msa_mask"]
      extra_msa_activations = common_modules.Linear(c.extra_msa_channel,
                                                    name='extra_msa_activations')(extra_msa_feat).astype(dtype)
      extra_msa_mask = extra_msa_mask.astype(dtype)
      # On the fused kernels the residue axis goes to a multiple of 8 for both stacks (as ColabFold's AlphaFold pads
      # it): the kernels' wrappers otherwise pad what they are handed at every call - 40 ms of a 522-residue fold.
      # The padding is masked like any other and cut off after the main stack.
      kernel_res = pair_activations.shape[0]
      kernel_pad = (-kernel_res) % 8 if fused.KERNELS is not None and "cov_mask" not in batch else 0
      if kernel_pad:
        extra_msa_activations = jnp.pad(extra_msa_activations, ((0, 0), (0, kernel_pad), (0, 0)))
        extra_msa_mask = jnp.pad(extra_msa_mask, ((0, 0), (0, kernel_pad)))
        pair_activations = jnp.pad(pair_activations, ((0, kernel_pad), (0, kernel_pad), (0, 0)))
        mask_2d = jnp.pad(mask_2d, ((0, kernel_pad), (0, kernel_pad)))
      extra_evoformer_input = {'msa': extra_msa_activations, 'pair': pair_activations}
      extra_masks = {'msa': extra_msa_mask, 'pair': mask_2d,
                     'opm_first': batch.get('opm_first', jnp.float32(1.0))}
      if "cov_mask" in batch:
        extra_masks["cov"] = batch["cov_mask"].astype(dtype)

      extra_evoformer_iteration = EvoformerIteration(c.evoformer, gc, is_extra_msa=True, name='extra_msa_stack')

      def extra_evoformer_fn(x):
        act, safe_key = x
        safe_key, safe_subkey = safe_key.split()
        extra_evoformer_output = extra_evoformer_iteration(
            activations=act,
            masks=extra_masks,
            use_dropout=batch["use_dropout"],
            safe_key=safe_subkey)
        return (extra_evoformer_output, safe_key)

      if gc.use_remat:
        extra_evoformer_fn = hk.remat(extra_evoformer_fn)

      safe_key, safe_subkey = safe_key.split()
      extra_evoformer_stack = layer_stack.layer_stack(
          c.extra_msa_stack_num_block)(
              extra_evoformer_fn)
      extra_evoformer_output, safe_key = extra_evoformer_stack(
          (extra_evoformer_input, safe_subkey))

      pair_activations = extra_evoformer_output['pair']
      # Get the size of the MSA before potentially adding templates, so we
      # can crop out the templates later.
      num_msa_sequences = msa_activations.shape[0]
      evoformer_input = {
          'msa': msa_activations,
          'pair': pair_activations,
      }
      evoformer_masks = {'msa': batch['msa_mask'].astype(dtype), 'pair': mask_2d,
                         'opm_first': batch.get('opm_first', jnp.float32(1.0))}      
      if "cov_mask" in batch:
        evoformer_masks["cov"] = batch['cov_mask'].astype(dtype)

      if c.template.enabled:
        if monomer_templates:
          # MONOMER 1-D path: aatype(22) + torsion sin/cos(14) + alt(14) +
          # mask(7) = 57, which is the width of `template_single_embedding` in
          # the *_ptm checkpoints. The multimer helper below builds 34 instead
          # (aatype + chi), so the two are not interchangeable.
          if c.template.embed_torsion_angles:
            num_templ, num_res = batch['template_aatype'].shape
            aatype_one_hot = jax.nn.one_hot(batch['template_aatype'], 22, axis=-1)
            ret = all_atom.atom37_to_torsion_angles(
                aatype=batch['template_aatype'],
                all_atom_pos=batch['template_all_atom_positions'],
                all_atom_mask=batch['template_all_atom_mask'],
                placeholder_for_undefined=not gc.zero_init)
            template_features = jnp.concatenate([
                aatype_one_hot,
                jnp.reshape(ret['torsion_angles_sin_cos'],
                            [num_templ, num_res, 14]),
                jnp.reshape(ret['alt_torsion_angles_sin_cos'],
                            [num_templ, num_res, 14]),
                ret['torsion_angles_mask']], axis=-1).astype(dtype)
            template_activations = common_modules.Linear(
                c.msa_channel, initializer='relu',
                name='template_single_embedding')(template_features)
            template_activations = jax.nn.relu(template_activations)
            template_activations = common_modules.Linear(
                c.msa_channel, initializer='relu',
                name='template_projection')(template_activations)
            evoformer_input['msa'] = jnp.concatenate(
                [evoformer_input['msa'], template_activations], axis=0)
            template_masks = ret['torsion_angles_mask'][:, :, 2].astype(dtype)
            evoformer_masks['msa'] = jnp.concatenate(
                [evoformer_masks['msa'], template_masks], axis=0)
        else:
          template_features, template_masks = (
              template_embedding_1d(batch=batch, num_channel=c.msa_channel, global_config=gc))

          evoformer_input['msa'] = jnp.concatenate([evoformer_input['msa'], template_features], axis=0)
          evoformer_masks['msa'] = jnp.concatenate([evoformer_masks['msa'], template_masks], axis=0)
        
      evoformer_iteration = EvoformerIteration(
          c.evoformer, gc, is_extra_msa=False, name='evoformer_iteration')
    
      def evoformer_fn(x):
        act, safe_key = x
        safe_key, safe_subkey = safe_key.split()
        evoformer_output = evoformer_iteration(
            activations=act,
            masks=evoformer_masks,
            use_dropout=batch["use_dropout"],
            safe_key=safe_subkey)
        return (evoformer_output, safe_key)

      if gc.use_remat:
        evoformer_fn = hk.remat(evoformer_fn)

      safe_key, safe_subkey = safe_key.split()
      evoformer_stack = layer_stack.layer_stack(c.evoformer_num_block)(
          evoformer_fn)

      def run_evoformer(evoformer_input):
        evoformer_output, _ = evoformer_stack((evoformer_input, safe_subkey))
        return evoformer_output

      if kernel_pad:
        evoformer_input['msa'] = jnp.pad(evoformer_input['msa'], ((0, 0), (0, kernel_pad), (0, 0)))
        evoformer_masks['msa'] = jnp.pad(evoformer_masks['msa'], ((0, 0), (0, kernel_pad)))
      evoformer_output = run_evoformer(evoformer_input)

      msa_activations = evoformer_output['msa']
      pair_activations = evoformer_output['pair']
      if kernel_pad:
        msa_activations = msa_activations[:, :kernel_res]
        pair_activations = pair_activations[:kernel_res, :kernel_res]
        mask_2d = mask_2d[:kernel_res, :kernel_res]
      
      single_activations = common_modules.Linear(
          c.seq_channel, name='single_activations')(msa_activations[0])
    output.update({
        'single':
            single_activations,
        'pair':
            pair_activations,
        # Crop away template rows such that they are not used in MaskedMsaHead.
        'msa':
            msa_activations[:num_msa_sequences, :, :],
        'msa_first_row':
            msa_activations[0],
    })

    # Convert back to float32 if we're not saving memory.
    if not gc.bfloat16_output:
      for k, v in output.items():
        if v.dtype == jnp.bfloat16:
          output[k] = v.astype(jnp.float32)

    return output


class MonomerSingleTemplateEmbedding(hk.Module):
  """AF2 MONOMER single-template embedder (Alg. 2 lines 9+11).

  Vendored from ColabDesign v1, which is the ancestor of this tree -- the
  monomer graph was retired here when everything moved onto the multimer
  network, and with it the only template embedder the `*_ptm` checkpoints have
  weights for. The two architectures are genuinely different, which is why
  `convert.py` cannot map one onto the other:

    monomer   embedding2d(88 -> 64), TemplatePairStack, output_layer_norm, then
              pointwise ATTENTION over the template axis
    multimer  query_embedding_norm / template_pair_embedding_* / output_linear

  The 88 input channels are dgram(39) + mask(1) + aatype_i(22) + aatype_j(22)
  + unit_vector(3) + backbone mask(1).

  `template_aatype` arrives in OUR restype order, not the HHBLITS order the
  hhsearch pipeline emits -- AF2 converts it with `fix_templates_aatype`
  (MAP_HHBLITS_AATYPE_TO_OUR_AATYPE) before the model, and so do we, in
  af2/features.py.
  """

  def __init__(self, config, global_config, name='single_template_embedding'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, query_embedding, batch, mask_2d, multichain_mask_2d,
               use_dropout):
    dtype = query_embedding.dtype
    num_res = batch['template_aatype'].shape[0]
    num_channels = (self.config.template_pair_stack
                    .triangle_attention_ending_node.value_dim)

    template_mask = batch['template_pseudo_beta_mask']
    template_mask_2d = template_mask[:, None] * template_mask[None, :]
    template_dgram = dgram_from_positions(batch['template_pseudo_beta'],
                                          **self.config.dgram_features)
    template_mask_2d = (template_mask_2d * multichain_mask_2d).astype(dtype)
    # NOT masked. ColabDesign multiplies the distogram by the pseudo-beta mask
    # here and DeepMind's AlphaFold 2 does not; the two agree wherever a residue
    # has both a pseudo-beta and a backbone, and differ where it has a backbone
    # but no CB -- which is an ordinary unresolved side chain in a real
    # template. Measured against the original at corr 0.792 with mixed masks and
    # 0.99999998 with full ones, which is what identified this line
    # (dev/oracles/af2_native_parity.py).
    template_dgram = template_dgram.astype(dtype)
    to_concat = [template_dgram, template_mask_2d[:, :, None]]

    aatype = jax.nn.one_hot(batch['template_aatype'], 22, axis=-1, dtype=dtype)
    to_concat.append(jnp.tile(aatype[None, :, :], [num_res, 1, 1]))
    to_concat.append(jnp.tile(aatype[:, None, :], [1, num_res, 1]))

    n, ca, c = [residue_constants.atom_order[a] for a in ('N', 'CA', 'C')]
    bb_mask = (batch['template_all_atom_mask'][..., n]
               * batch['template_all_atom_mask'][..., ca]
               * batch['template_all_atom_mask'][..., c])
    bb_mask_2d = bb_mask[:, None] * bb_mask[None, :] * multichain_mask_2d

    if self.config.use_template_unit_vector:
      raw = batch['template_all_atom_positions'].astype(jnp.float32)
      rot, trans = quat_affine.make_transform_from_reference(
          n_xyz=raw[:, n], ca_xyz=raw[:, ca], c_xyz=raw[:, c])
      affines = quat_affine.QuatAffine(
          quaternion=quat_affine.rot_to_quat(rot, unstack_inputs=True),
          translation=trans, rotation=rot, unstack_inputs=True)
      points = [jnp.expand_dims(x, axis=-2) for x in affines.translation]
      affine_vec = affines.invert_point(points, extra_dims=1)
      inv_scalar = jax.lax.rsqrt(1e-6 + sum(jnp.square(x) for x in affine_vec))
      inv_scalar = inv_scalar * bb_mask_2d.astype(inv_scalar.dtype)
      unit_vector = [(x * inv_scalar)[..., None] for x in affine_vec]
    else:
      unit_vector = [jnp.zeros((num_res, num_res, 1))] * 3
    to_concat.extend([x.astype(dtype) for x in unit_vector])

    bb_mask_2d = bb_mask_2d.astype(dtype)
    to_concat.append(bb_mask_2d[..., None])

    act = jnp.concatenate(to_concat, axis=-1)
    # non-template regions must not contribute arbitrary distogram values
    act *= bb_mask_2d[..., None]
    act = common_modules.Linear(num_channels, initializer='relu',
                                name='embedding2d')(act)
    act = TemplatePairStack(self.config.template_pair_stack,
                            self.global_config)(act, mask_2d,
                                                use_dropout=use_dropout)
    return common_modules.LayerNorm([-1], True, True,
                                    name='output_layer_norm')(act)


class MonomerTemplateEmbedding(hk.Module):
  """AF2 MONOMER template set embedder (Alg. 2 lines 9-12, Alg. 17).

  Shares one `MonomerSingleTemplateEmbedding` across templates, then attends
  from the query to the template axis pointwise. Same scope names as the
  `*_ptm` checkpoints carry, so their template weights load unchanged.
  """

  def __init__(self, config, global_config, name='template_embedding'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, query_embedding, template_batch, mask_2d,
               multichain_mask_2d, use_dropout, safe_key=None):
    num_templates = template_batch['template_mask'].shape[0]
    num_channels = (self.config.template_pair_stack
                    .triangle_attention_ending_node.value_dim)
    num_res = query_embedding.shape[0]
    dtype = query_embedding.dtype
    template_mask = template_batch['template_mask'].astype(dtype)
    query_num_channels = query_embedding.shape[-1]

    embedder = MonomerSingleTemplateEmbedding(self.config, self.global_config)

    def map_fn(batch):
      return embedder(query_embedding, batch, mask_2d, multichain_mask_2d,
                      use_dropout=use_dropout)

    template_pair_representation = mapping.sharded_map(map_fn, in_axes=0)(
        template_batch)

    flat_query = jnp.reshape(query_embedding,
                             [num_res * num_res, 1, query_num_channels])
    flat_templates = jnp.reshape(
        jnp.transpose(template_pair_representation, [1, 2, 0, 3]),
        [num_res * num_res, num_templates, num_channels])
    bias = (1e9 * (template_mask[None, None, None, :] - 1.))
    attn = Attention(self.config.attention, self.global_config,
                     query_num_channels)
    embedding = mapping.inference_subbatch(
        attn, self.config.subbatch_size,
        batched_args=[flat_query, flat_templates], nonbatched_args=[bias],
        low_memory=self.config.subbatch_size is not None)
    embedding = jnp.reshape(embedding, [num_res, num_res, query_num_channels])
    # no gradient when there is no template at all
    embedding *= (jnp.sum(template_mask) > 0.).astype(embedding.dtype)
    return embedding


class TemplateEmbedding(hk.Module):
  """Embed a set of templates."""

  def __init__(self, config, global_config, name='template_embedding'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, query_embedding, template_batch, padding_mask_2d,
               multichain_mask_2d, use_dropout, safe_key=None):
    """Generate an embedding for a set of templates.

    Args:
      query_embedding: [num_res, num_res, num_channel] a query tensor that will
        be used to attend over the templates to remove the num_templates
        dimension.
      template_batch: A dictionary containing:
        `template_aatype`: [num_templates, num_res] aatype for each template.
        `template_all_atom_positions`: [num_templates, num_res, 37, 3] atom
          positions for all templates.
        `template_all_atom_mask`: [num_templates, num_res, 37] mask for each
          template.
      padding_mask_2d: [num_res, num_res] Pair mask for attention operations.
      multichain_mask_2d: [num_res, num_res] Mask indicating which residue pairs
        are intra-chain, used to mask out residue distance based features
        between chains.
      safe_key: random key generator.

    Returns:
      An embedding of size [num_res, num_res, num_channels]
    """
    c = self.config
    if safe_key is None:
      safe_key = prng.SafeKey(hk.next_rng_key())

    num_templates = template_batch['template_aatype'].shape[0]
    num_res, _, query_num_channels = query_embedding.shape

    # Embed each template separately.
    template_embedder = SingleTemplateEmbedding(self.config, self.global_config)
    def partial_template_embedder(template_batch, unsafe_key):
      safe_key = prng.SafeKey(unsafe_key)
      return template_embedder(query_embedding,
                               template_batch,
                               padding_mask_2d,
                               multichain_mask_2d,
                               use_dropout,
                               safe_key)

    safe_key, unsafe_key = safe_key.split()
    unsafe_keys = jax.random.split(unsafe_key._key, num_templates)

    def scan_fn(carry, x):
      return carry + partial_template_embedder(*x), None

    scan_init = jnp.zeros((num_res, num_res, c.num_channels), dtype=query_embedding.dtype)
    summed_template_embeddings, _ = hk.scan(scan_fn, scan_init, (template_batch, unsafe_keys))

    embedding = summed_template_embeddings / num_templates
    embedding = jax.nn.relu(embedding)
    embedding = common_modules.Linear(
        query_num_channels,
        initializer='relu',
        name='output_linear')(embedding)

    return embedding


class SingleTemplateEmbedding(hk.Module):
  """Embed a single template."""

  def __init__(self, config, global_config, name='single_template_embedding'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, query_embedding, template_batch,               
               padding_mask_2d, multichain_mask_2d, use_dropout, safe_key):
    """Build the single template embedding graph.

    Args:
      query_embedding: (num_res, num_res, num_channels) - embedding of the
        query sequence/msa.
      template_aatype: [num_res] aatype for each template.
      template_all_atom_positions: [num_res, 37, 3] atom positions for all
        templates.
      template_all_atom_mask: [num_res, 37] mask for each template.
      padding_mask_2d: Padding mask (Note: this doesn't care if a template
        exists, unlike the template_pseudo_beta_mask).
      multichain_mask_2d: A mask indicating intra-chain residue pairs, used
        to mask out between chain distances/features when templates are for
        single chains.
      safe_key: Random key generator.

    Returns:
      A template embedding (num_res, num_res, num_channels).
    """
    gc = self.global_config
    c = self.config
    assert padding_mask_2d.dtype == query_embedding.dtype
    dtype = query_embedding.dtype
    num_channels = self.config.num_channels
    
    def construct_input(query_embedding, template_batch, multichain_mask_2d):

      if "template_dgram" in template_batch:
        template_dgram = template_batch["template_dgram"].astype(dtype)
        template_dgram *= multichain_mask_2d[...,None]
        pseudo_beta_mask_2d = template_dgram.sum(-1)
      
      else:
        # Compute distogram feature for the template.
        template_positions, pseudo_beta_mask = pseudo_beta_fn(
            template_batch["template_aatype"],
            template_batch["template_all_atom_positions"],
            template_batch["template_all_atom_mask"])
        pseudo_beta_mask_2d = (pseudo_beta_mask[:, None] *
                               pseudo_beta_mask[None, :])
        pseudo_beta_mask_2d *= multichain_mask_2d
        template_dgram = dgram_from_positions(
            template_positions, **self.config.dgram_features)
        template_dgram *= pseudo_beta_mask_2d[..., None]
        template_dgram = template_dgram.astype(dtype)    
        pseudo_beta_mask_2d = pseudo_beta_mask_2d.astype(dtype)

      to_concat = [(template_dgram, 1), (pseudo_beta_mask_2d, 0)]
      aatype = jax.nn.one_hot(template_batch["template_aatype"], 22, axis=-1, dtype=dtype)
      to_concat.append((aatype[None, :, :], 1))
      to_concat.append((aatype[:, None, :], 1))

      # Compute a feature representing the normalized vector between each
      # backbone affine - i.e. in each residues local frame, what direction are
      # each of the other residues.
      raw_atom_pos = template_batch["template_all_atom_positions"]
      if gc.bfloat16:
        raw_atom_pos = raw_atom_pos.astype(jnp.float32)
        
      atom_pos = geometry.Vec3Array.from_array(raw_atom_pos)
      rigid, backbone_mask = folding.make_backbone_affine(
          atom_pos,
          template_batch["template_all_atom_mask"],
          template_batch["template_aatype"])
      points = rigid.translation
      rigid_vec = rigid[:, None].inverse().apply_to_point(points)
      unit_vector = rigid_vec.normalized()
      unit_vector = [unit_vector.x, unit_vector.y, unit_vector.z]

      if gc.bfloat16:
        unit_vector = [x.astype(jnp.bfloat16) for x in unit_vector]
        backbone_mask = backbone_mask.astype(jnp.bfloat16)

      backbone_mask_2d = jnp.sqrt(backbone_mask[:,None] * backbone_mask[None,:])
      backbone_mask_2d *= multichain_mask_2d
      unit_vector = [x*backbone_mask_2d for x in unit_vector]

      # Note that the backbone_mask takes into account C, CA and N (unlike
      # pseudo beta mask which just needs CB) so we add both masks as features.
      to_concat.extend([(x, 0) for x in unit_vector])
      to_concat.append((backbone_mask_2d, 0))          
      query_embedding = common_modules.LayerNorm(
          axis=[-1],
          create_scale=True,
          create_offset=True,
          name='query_embedding_norm')(query_embedding)
      # Allow the template embedder to see the query embedding.  Note this
      # contains the position relative feature, so this is how the network knows
      # which residues are next to each other.
      to_concat.append((query_embedding, 1))

      act = 0

      for i, (x, n_input_dims) in enumerate(to_concat):
        act += common_modules.Linear(
            num_channels,
            num_input_dims=n_input_dims,
            initializer='relu',
            name=f'template_pair_embedding_{i}')(x)
      return act

    act = construct_input(query_embedding, template_batch, multichain_mask_2d)

    template_iteration = TemplateEmbeddingIteration(
        c.template_pair_stack, gc, name='template_embedding_iteration')

    def template_iteration_fn(x):
      act, safe_key = x

      safe_key, safe_subkey = safe_key.split()
      act = template_iteration(
          act=act,
          pair_mask=padding_mask_2d,
          use_dropout=use_dropout,
          safe_key=safe_subkey)
      return (act, safe_key)

    if gc.use_remat:
      template_iteration_fn = hk.remat(template_iteration_fn)

    safe_key, safe_subkey = safe_key.split()
    template_stack = layer_stack.layer_stack(
        c.template_pair_stack.num_block)(
            template_iteration_fn)
    act, safe_key = template_stack((act, safe_subkey))

    act = common_modules.LayerNorm(
        axis=[-1],
        create_scale=True,
        create_offset=True,
        name='output_layer_norm')(
            act)
    return act

class TemplateEmbeddingIteration(hk.Module):
  """Single Iteration of Template Embedding."""

  def __init__(self, config, global_config,
               name='template_embedding_iteration'):
    super().__init__(name=name)
    self.config = config
    self.global_config = global_config

  def __call__(self, act, pair_mask, use_dropout, safe_key=None):
    """Build a single iteration of the template embedder.

    Args:
      act: [num_res, num_res, num_channel] Input pairwise activations.
      pair_mask: [num_res, num_res] padding mask.
      safe_key: Safe pseudo-random generator key.

    Returns:
      [num_res, num_res, num_channel] tensor of activations.
    """
    c = self.config
    gc = self.global_config

    if safe_key is None:
      safe_key = prng.SafeKey(hk.next_rng_key())

    dropout_wrapper_fn = functools.partial(
        dropout_wrapper,
        use_dropout=use_dropout,
        global_config=gc)

    safe_key, *sub_keys = safe_key.split(20)
    sub_keys = iter(sub_keys)

    act = dropout_wrapper_fn(
        TriangleMultiplication(c.triangle_multiplication_outgoing, gc,
                                       name='triangle_multiplication_outgoing'),
        act,
        pair_mask,
        safe_key=next(sub_keys))

    act = dropout_wrapper_fn(
        TriangleMultiplication(c.triangle_multiplication_incoming, gc,
                                       name='triangle_multiplication_incoming'),
        act,
        pair_mask,
        safe_key=next(sub_keys))

    act = dropout_wrapper_fn(
        TriangleAttention(c.triangle_attention_starting_node, gc,
                                  name='triangle_attention_starting_node'),
        act,
        pair_mask,
        safe_key=next(sub_keys))

    act = dropout_wrapper_fn(
        TriangleAttention(c.triangle_attention_ending_node, gc,
                                  name='triangle_attention_ending_node'),
        act,
        pair_mask,
        safe_key=next(sub_keys))

    act = dropout_wrapper_fn(
        Transition(c.pair_transition, gc,
                           name='pair_transition'),
        act,
        pair_mask,
        safe_key=next(sub_keys))

    return act


def template_embedding_1d(batch, num_channel, global_config):
  """Embed templates into an (num_res, num_templates, num_channels) embedding.

  Args:
    batch: A batch containing:
      template_aatype, (num_templates, num_res) aatype for the templates.
      template_all_atom_positions, (num_templates, num_residues, 37, 3) atom
        positions for the templates.
      template_all_atom_mask, (num_templates, num_residues, 37) atom mask for
        each template.
    num_channel: The number of channels in the output.

  Returns:
    An embedding of shape (num_templates, num_res, num_channels) and a mask of
    shape (num_templates, num_res).
  """

  # Embed the templates aatypes.
  aatype_one_hot = jax.nn.one_hot(batch['template_aatype'], 22, axis=-1)

  num_templates = batch['template_aatype'].shape[0]
  all_chi_angles = []
  all_chi_masks = []
  for i in range(num_templates):
    atom_pos = geometry.Vec3Array.from_array(
        batch['template_all_atom_positions'][i, :, :, :])
    template_chi_angles, template_chi_mask = all_atom.compute_chi_angles(
        atom_pos,
        batch['template_all_atom_mask'][i, :, :],
        batch['template_aatype'][i, :])
    all_chi_angles.append(template_chi_angles)
    all_chi_masks.append(template_chi_mask)
  chi_angles = jnp.stack(all_chi_angles, axis=0)
  chi_mask = jnp.stack(all_chi_masks, axis=0)

  template_features = jnp.concatenate([
      aatype_one_hot,
      jnp.sin(chi_angles) * chi_mask,
      jnp.cos(chi_angles) * chi_mask,
      chi_mask], axis=-1)

  template_mask = chi_mask[:, :, 0]

  if global_config.bfloat16:
    template_features = template_features.astype(jnp.bfloat16)
    template_mask = template_mask.astype(jnp.bfloat16)

  template_activations = common_modules.Linear(
      num_channel,
      initializer='relu',
      name='template_single_embedding')(
          template_features)
  template_activations = jax.nn.relu(template_activations)
  template_activations = common_modules.Linear(
      num_channel,
      initializer='relu',
      name='template_projection')(
          template_activations)
  return template_activations, template_mask

