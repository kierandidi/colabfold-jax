"""OFold (OTeam-AI4S/OFold @6b2beaf, checkpoint oteam/ofold-high) in JAX.

OFold is an AlphaFold 3-style all-atom model, but almost no module is AF3's
own: the trunk is 32 "OFormer" pairformer blocks over a 512-wide pair, its
MSA stack is query-row-gated, every transition in the trunk, the template
stack, the MSA stack, the atom transformers, the token refiner and the
diffusion conditioner is a mixture of experts (64 routed experts, top 7, one
shared expert, routed by molecule type), the atom-pair encoder's feed-forward
is a ReLU mixture of experts, and the denoiser refines its tokens in a
noise-gated loop. So it is a module of its own rather than more branches on
the shared graph, the way BioEmu2 is.

Everything here is a transcription of OFold's eager PyTorch path, and the
parameters keep OTeam's names and layouts: one Haiku scope,
`diffuser/~/ofold`, whose parameter names are the safetensors keys with
'.' -> '/' (Linear weights stay (out, in)). Every numbered ModuleList is
STACKED on a leading axis (`.../blocks/...`), so converters/ofold.py is a
rename (see its docstring for the dropped MoE training buffers).

The network reads OFold's own feature dict (the processor's OFoldInput field
names, no batch axis): tokens T, atoms A (no padding: OFold windows the atom
axis itself), MSA rows S. Building that dict from a job is
pipeline/ofold_features.py's job, graded separately.

Licence: OFold is AGPL-3.0 (code and weights); see docs/ported_models.md.
"""

import math

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from alphafold3.model.network import featurization

W_Q, W_K = 32, 128              # atom query / key window, both stages
NUM_TOKENS = 72                 # len(ofold.data.tokenization.TOKENS)
GAP_TOKEN = 69                  # TOKEN_INDEX['-']
# CLASS_MONOMER[token id]: 0 none, 1 protein, 2 RNA, 3 DNA (ofold.data.tokenization).
CLASS_MONOMER = (0,) * 6 + (1,) * 26 + (2,) * 17 + (3,) * 17 + (0,) * 6
NUM_EXPERTS, TOP_K = 64, 7
MAX_REL_RES, MAX_REL_CHAIN = 32, 2
# routing.py _INTER_PAIR_GROUP_TABLE: pair group of two modalities on two chains.
_INTER_PAIR = ((4, 5, 6, 7), (5, 8, 9, 10), (6, 9, 11, 12), (7, 10, 12, 13))
LN_EPS = 1e-5
MSA_MASK_VALUE = -1e6           # MsaPairWeightedAveraging mask_value ('replace')
MOE_PAGE = 4096                 # positions per MoE page (memory only; pages are independent)


# --- primitives ---------------------------------------------------------------

def _ln(x, w=None, b=None, eps=LN_EPS):
  """torch layer_norm over the last axis (biased variance)."""
  mu = x.mean(-1, keepdims=True)
  var = jnp.square(x - mu).mean(-1, keepdims=True)
  y = (x - mu) * jax.lax.rsqrt(var + eps)
  if w is not None:
    y = y * w
  if b is not None:
    y = y + b
  return y


def _lin(x, w, b=None):
  """nn.Linear with a torch-layout (out, in) weight."""
  y = jnp.einsum('...i,oi->...o', x, w)
  return y if b is None else y + b


def _sub(p, prefix):
  """The entries of a flat param dict under `prefix/`, with the prefix stripped."""
  n = len(prefix) + 1
  return {k[n:]: v for k, v in p.items() if k.startswith(prefix + '/')}


def _layer(p, i):
  """Layer i of a stacked sub-dict."""
  return {k: v[i] for k, v in p.items()}


def _lnp(p, x, name, bias=True):
  return _ln(x, p[name + '/weight'], p.get(name + '/bias') if bias else None)


def _swiglu(p, x, prefix):
  """SwiGluFeedForward: output(silu(gate(x)) * value(x))."""
  return _lin(jax.nn.silu(_lin(x, p[prefix + '/gate_projection/weight']))
              * _lin(x, p[prefix + '/value_projection/weight']),
              p[prefix + '/output_projection/weight'])


def _ada_ln(p, x, c, prefix):
  """AdaptiveLayerNorm: sigmoid(scale + scale_bias) * LN(x) + shift, from LN_w(c)."""
  cn = _ln(c, p[prefix + '/conditioning_norm/weight'])
  scale, shift = jnp.split(_lin(cn, p[prefix + '/conditioning_projection/weight']), 2, -1)
  return jax.nn.sigmoid(scale + p[prefix + '/conditioning_scale_bias']) * _ln(x) + shift


# --- mixture of experts (modules/moe) ----------------------------------------

def _moe_page(p, x, g, valid, act):
  """MoEExperts._route_page on (P, C) positions: sigmoid router, top-7 by score +
  routing biases, normalised selected scores, shared expert + weighted routed."""
  x = jnp.where(valid[:, None], x, 0.0)
  g = jnp.where(valid, g, 0)
  scores = jax.nn.sigmoid(_lin(x, p['router/weight']))
  key = scores + p['routing_bias'][g] + p['global_routing_bias']
  sel = jnp.argsort(-key, axis=-1, stable=True)[:, :TOP_K]
  w = jnp.take_along_axis(scores, sel, -1)
  w = w / jnp.maximum(w.sum(-1, keepdims=True), jnp.finfo(w.dtype).tiny)
  if act == 'swiglu':
    shared = _swiglu(p, x, 'shared_expert')
  else:
    se = 'shared_expert'
    shared = _lin(jax.nn.relu(_lin(jax.nn.relu(_lin(x, p[se + '/input_projection/weight'])),
                                   p[se + '/intermediate_projection/weight'])),
                  p[se + '/output_projection/weight'])
  # Every expert on every position, then the sparse top-7 combination. XLA's
  # GPU lowering of lax.ragged_dot is dense over experts for each of the 7
  # routed copies (7 x 64 expert evaluations a position, ~115k floats a pair
  # position: 28 GiB at 255 tokens); this is 64, and the same arithmetic per
  # (position, expert). A grouped GEMM over the 7 selected is the efficient
  # form (and what a CUDA port wants); the numbers do not depend on it.
  ex = lambda a, wt: jnp.einsum('pc,ehc->peh', a, wt)
  if act == 'swiglu':
    h = jax.nn.silu(ex(x, p['gate_weight'])) * ex(x, p['value_weight'])
  else:
    h = jax.nn.relu(jnp.einsum('peh,egh->peg', jax.nn.relu(ex(x, p['input_weight'])),
                               p['intermediate_weight']))
  y = jnp.einsum('peh,ech->pec', h, p['output_weight'])
  wfull = jnp.zeros(key.shape, w.dtype).at[jnp.arange(x.shape[0])[:, None], sel].set(w)
  out = shared + jnp.einsum('pe,pec->pc', wfull, y)
  return jnp.where(valid[:, None], out, 0.0)


def _moe_flat(p, x, g, v, act):
  n = x.shape[0]
  if n <= MOE_PAGE:
    return _moe_page(p, x, g, v, act)
  pages = -(-n // MOE_PAGE)
  pad = pages * MOE_PAGE - n
  xp = jnp.pad(x, ((0, pad), (0, 0))).reshape(pages, MOE_PAGE, -1)
  gp = jnp.pad(g, (0, pad)).reshape(pages, MOE_PAGE)
  vp = jnp.pad(v, (0, pad)).reshape(pages, MOE_PAGE)
  out = jax.lax.map(lambda a: _moe_page(p, *a, act), (xp, gp, vp))
  return out.reshape(-1, x.shape[-1])[:n]


def _make_moe_core(act):
  """Each position is routed on its own, so a vmapped batch of positions is just
  more positions: the batch rule folds it into the position axis (ragged_dot
  has no batching rule for a non-leading dimension)."""
  @jax.custom_batching.custom_vmap
  def core(p, x, g, v):
    return _moe_flat(p, x, g, v, act)

  @core.def_vmap
  def _rule(axis_size, in_batched, p, x, g, v):
    if any(jax.tree_util.tree_leaves(in_batched[0])):
      raise NotImplementedError('OFold MoE: vmapping over parameters is not supported')
    bx, bg, bv = in_batched[1:]
    x = x if bx else jnp.broadcast_to(x, (axis_size,) + x.shape)
    g = g if bg else jnp.broadcast_to(g, (axis_size,) + g.shape)
    v = v if bv else jnp.broadcast_to(v, (axis_size,) + v.shape)
    n = x.shape[1]
    out = core(p, x.reshape(axis_size * n, -1), g.reshape(-1), v.reshape(-1))
    return out.reshape(axis_size, n, -1), True

  return core


_MOE_CORE = {'swiglu': _make_moe_core('swiglu'), 'relu': _make_moe_core('relu')}


def _moe(p, x, groups, valid, act='swiglu'):
  """MoEExperts.forward over any leading shape; masked positions give zero."""
  shape = x.shape
  x = x.reshape(-1, shape[-1])
  g = jnp.broadcast_to(groups, shape[:-1]).reshape(-1)
  v = jnp.broadcast_to(valid, shape[:-1]).reshape(-1)
  return _MOE_CORE[act](p, x, g, v).reshape(shape)


def _moe_transition(p, x, groups, valid):
  """MoETransition (unconditioned): mask, LN, MoE. A stack built without experts
  (the confidence head's) carries a plain Transition: LN, SwiGLU, no mask."""
  if 'feed_forward/router/weight' not in p:
    return _swiglu(p, _lnp(p, x, 'input_norm'), 'feed_forward')
  x = jnp.where(valid[..., None], x, 0.0)
  return _moe(_sub(p, 'feed_forward'), _lnp(p, x, 'input_norm'), groups, valid)


def _moe_cond_transition(p, x, c, groups, valid):
  """MoETransition (conditioned): mask, adaLN, MoE, sigmoid(c) gate."""
  x = jnp.where(valid[..., None], x, 0.0)
  c = jnp.where(valid[..., None], c, 0.0)
  out = _moe(_sub(p, 'feed_forward'), _ada_ln(p, x, c, 'conditioned_norm'), groups, valid)
  return out * jax.nn.sigmoid(_lin(c, p['conditioning_gate_projection/weight'],
                                   p['conditioning_gate_projection/bias']))


def token_modalities(token_features):
  """ofold_routing: argmax of the token one-hot -> 0 protein, 1 DNA, 2 RNA, 3 other."""
  ids = jnp.argmax(token_features[..., :NUM_TOKENS], -1)
  cat = jnp.asarray(CLASS_MONOMER, jnp.int32)[ids]
  return jnp.where(cat == 1, 0, jnp.where(cat == 3, 1, jnp.where(cat == 2, 2, 3))), ids


def pair_groups(mod, chain):
  table = jnp.asarray(_INTER_PAIR, jnp.int32)
  same = chain[:, None] == chain[None, :]
  return jnp.where(same, mod[:, None], table[mod[:, None], mod[None, :]])


# --- attention ----------------------------------------------------------------

def _mha(p, q_in, kv_in, bias, key_mask, heads, head_size, prefix='attention/projection'):
  """multihead_attention, eager: (q_in [..., Q, C], kv_in [..., K, C], bias
  broadcastable to [..., H, Q, K], key_mask broadcastable to [..., Q, K]),
  query-gated merge. Fully masked rows give zero."""
  P = lambda n: p[prefix + '/' + n + '/weight']
  q = _lin(q_in, P('query_projection'), p.get(prefix + '/query_projection/bias'))
  k = _lin(kv_in, P('key_projection'))
  v = _lin(kv_in, P('value_projection'))
  split = lambda t: t.reshape(*t.shape[:-1], heads, head_size)
  q, k, v = split(q), split(k), split(v)
  logits = jnp.einsum('...qhd,...khd->...hqk', q, k) * head_size ** -0.5 + bias
  if key_mask is not None:
    m = key_mask[..., None, :, :]
    logits = jnp.where(m, logits, -jnp.inf)
    full = ~jnp.any(m, -1, keepdims=True)
    logits = jnp.where(full, 0.0, logits)
  a = jax.nn.softmax(logits, -1)
  o = jnp.einsum('...hqk,...khd->...qhd', a, v)
  if key_mask is not None:
    o = jnp.where(jnp.swapaxes(full, -2, -3), 0.0, o)
  o = o * jax.nn.sigmoid(split(_lin(q_in, P('gate_projection'))))
  return _lin(o.reshape(*o.shape[:-2], heads * head_size), P('output_projection'))


def _tri_mult(p, z, mask, outgoing):
  x = _lnp(p, z, 'input_norm')
  m = mask[..., None].astype(z.dtype)
  left = _lin(x, p['left_projection/weight']) * jax.nn.sigmoid(_lin(x, p['left_gate_projection/weight'])) * m
  right = _lin(x, p['right_projection/weight']) * jax.nn.sigmoid(_lin(x, p['right_gate_projection/weight'])) * m
  eq = 'ikh,jkh->ijh' if outgoing else 'kih,kjh->ijh'
  u = _lnp(p, jnp.einsum(eq, left, right), 'output_norm')
  return _lin(u, p['output_projection/weight']) * jax.nn.sigmoid(_lin(x, p['gate_projection/weight']))


def _tri_attn(p, z, mask, heads=4, head_size=32):
  """TriangleAttention around the starting node: rows i attend over k with bias
  b[h, j, k] from LN(z), keys masked by mask[i, k]."""
  x = _lnp(p, z, 'pair_norm')
  bias = jnp.moveaxis(_lin(x, p['bias_projection/weight']), -1, 0)[None]      # [1,H,N,N]
  return _mha(p, x, x, bias, mask[:, None, :], heads, head_size)              # keys masked [i, ., k]


def _pair_update(p, z, mask, groups, gmask, heads=4):
  """TrianglePairUpdateBlock (eval): tri-mult out, in, tri-attn start, end, MoE transition."""
  z = z + _tri_mult(_sub(p, 'triangle_multiplication_outgoing'), z, mask, True)
  z = z + _tri_mult(_sub(p, 'triangle_multiplication_incoming'), z, mask, False)
  z = z + _tri_attn(_sub(p, 'triangle_attention_starting_node'), z, mask, heads)
  zt = jnp.swapaxes(z, 0, 1)
  z = z + jnp.swapaxes(_tri_attn(_sub(p, 'triangle_attention_ending_node'), zt, mask.T, heads), 0, 1)
  return z + _moe_transition(_sub(p, 'transition'), z, groups, gmask)


def _pairformer_block(p, s, z, mask, tok_groups, tok_valid, pair_groups_, pair_valid,
                      heads_single=16):
  z = _pair_update(_sub(p, 'pair_update'), z, mask, pair_groups_, pair_valid)
  pa = _sub(p, 'pair_attention')
  h = _lnp(pa, s, 'hidden_norm')
  bias = jnp.moveaxis(_lin(_lnp(pa, z, 'pair_norm'), pa['bias_projection/weight']), -1, 0)
  c = s.shape[-1]
  s = s + _mha(pa, h, h, bias, mask, heads_single, c // heads_single)
  s = s + _moe_transition(_sub(p, 'single_transition'), s, tok_groups, tok_valid)
  return s, z


def pairformer_stack(p, s, z, mask, routing, heads_single=16):
  """PairformerStack under lax.scan over the stacked blocks."""
  def body(carry, lp):
    s_, z_ = carry
    return _pairformer_block(lp, s_, z_, mask, routing['token'], routing['token_mask'],
                             routing['pair'], routing['pair_mask'], heads_single), None
  (s, z), _ = jax.lax.scan(body, (s, z), _sub(p, 'blocks'))
  return s, z


# --- relative position, template ----------------------------------------------

def relative_buckets(f):
  ri, ci, ei, si, ti = (f['residue_index'], f['chain_index'], f['entity_index'],
                        f['symmetry_index'], f['token_index'])
  same_chain = ci[:, None] == ci[None, :]
  same_res = ri[:, None] == ri[None, :]
  same_ent = ei[:, None] == ei[None, :]
  d = ri[:, None] - ri[None, :]
  if f.get('cyclic_period') is not None:
    # a cyclic chain's offset wraps, as AF3's shared encoding wraps it
    # (featurization.create_relative_encoding); absent, nothing changes
    d = featurization.wrap_cyclic_offset(
        d,
        f['cyclic_period'],
        residue_index=ri,
        asym_id=ci,
        token_mask=f.get('token_mask'),
    )
  r = jnp.clip(d + MAX_REL_RES, 0, 2 * MAX_REL_RES)
  rb = jnp.where(same_chain, r, 2 * MAX_REL_RES + 1)
  t = jnp.clip(ti[:, None] - ti[None, :] + MAX_REL_RES, 0, 2 * MAX_REL_RES)
  tb = jnp.where(same_chain & same_res, t, 2 * MAX_REL_RES + 1)
  c = jnp.clip(si[:, None] - si[None, :] + MAX_REL_CHAIN, 0, 2 * MAX_REL_CHAIN)
  cb = jnp.where(same_ent, c, 2 * MAX_REL_CHAIN + 1)
  return {'residue': rb, 'token': tb, 'entity': same_ent, 'chain': cb}


def relative_embedding(w, b):
  """RelativePositionEmbedder: tables cut out of the 139-wide projection."""
  rs, cs = 2 * (MAX_REL_RES + 1), 2 * (MAX_REL_CHAIN + 1)
  wt = w.T
  return (wt[:rs][b['residue']] + wt[rs:2 * rs][b['token']]
          + wt[2 * rs + 1:2 * rs + 1 + cs][b['chain']]
          + b['entity'][..., None].astype(w.dtype) * wt[2 * rs])


def template_embedder(p, z, t, same_chain, mask, pair_routing):
  """OFoldTemplateEmbedder: four slots, each a FactorizedPairLinear of its
  geometry and residue one-hots plus LN-projected pair, two triangle blocks,
  hidden LN; the slot mean through ReLU and the output projection."""
  pm = mask.astype(z.dtype)
  gmask = (same_chain & mask).astype(z.dtype)
  proj = _lin(_lnp(p, z, 'pair_norm'), p['pair_projection/weight'])
  wtp = p['template_projection/weight']
  nb = 39 + 1
  le, re_ = nb + NUM_TOKENS, nb + 2 * NUM_TOKENS
  w_pair = jnp.concatenate([wtp[:, :nb], wtp[:, re_:]], -1)
  update = jnp.zeros_like(proj)
  nslots = t['residue_type_ids'].shape[0]
  for i in range(nslots):
    # _project_ofold_templates zeroes the distogram off its pseudo-beta mask and the
    # unit vectors off their frame mask (each AND the token pair mask).
    pb, fr = t['pseudo_beta_mask'][i].astype(z.dtype), t['backbone_frame_mask'][i].astype(z.dtype)
    geom = jnp.concatenate([t['distogram'][i] * (pb * pm)[..., None], pb[..., None],
                            t['unit_vector'][i] * (fr * pm)[..., None], fr[..., None]], -1)
    geom = geom * gmask[..., None]
    oh = jax.nn.one_hot(t['residue_type_ids'][i], NUM_TOKENS, dtype=z.dtype)
    tp = (proj + _lin(geom, w_pair) + _lin(oh, wtp[:, nb:le])[:, None]
          + _lin(oh, wtp[:, le:re_])[None, :])
    blocks = _sub(p, 'pair_update_stack/blocks')
    for b in range(next(iter(blocks.values())).shape[0]):
      tp = _pair_update(_layer(blocks, b), tp, mask, pair_routing['pair'], pair_routing['pair_mask'])
    update = update + _lnp(p, tp, 'hidden_norm')
  return _lin(jax.nn.relu(update / float(nslots)), p['output_projection/weight'])


# --- MSA stack (modules/msa.py) -----------------------------------------------

def _opm(p, m, msa_mask, eps=1e-3):
  """PostProjectionOuterProductMean: project the masked sum, then / (count + eps)."""
  x = _lnp(p, m, 'msa_norm')
  mm = msa_mask.astype(m.dtype)
  left = _lin(x, p['left_projection/weight']) * mm[..., None]
  right = _lin(x, p['right_projection/weight']) * mm[..., None]
  outer = jnp.einsum('sih,sjk->ijhk', left, right)
  outer = outer.reshape(*outer.shape[:-2], -1)
  count = jnp.einsum('si,sj->ij', mm, mm)[..., None]
  return _lin(outer, p['output_projection/weight'], p['output_projection/bias']) / (count + eps)


def _pair_weighted_average(p, m, z, mask, heads=8):
  x = _lnp(p, m, 'msa_norm')
  hs = p['value_projection/weight'].shape[0] // heads
  v = _lin(x, p['value_projection/weight']).reshape(*x.shape[:-1], heads, hs)
  logits = jnp.moveaxis(_lin(_lnp(p, z, 'pair_norm'), p['pair_projection/weight']), -1, 0)
  logits = jnp.where(mask[None], logits, MSA_MASK_VALUE)
  w = jax.nn.softmax(logits, -1)
  avg = jnp.einsum('hij,sjhd->sihd', w, v).reshape(*x.shape[:-1], heads * hs)
  return _lin(avg * jax.nn.sigmoid(_lin(x, p['gate_projection/weight'])), p['output_projection/weight'])


def _msa_row_gate(p, m, query, msa_mask, token_mask, msa_tokens, query_tokens, deletion,
                  floor=0.1):
  """MsaRowGate: per-row positive mean-one weights over valid rows."""
  structural = msa_mask
  valid_rows = structural.any(-1)
  scoring = structural & token_mask[None]
  query = jnp.where(scoring.any(0)[:, None], query, 0.0)
  q = _lin(_lnp(p, query, 'query_norm'), p['query_projection/weight'])
  excl = ~scoring[..., None]
  mz = jnp.where(excl, 0.0, m)
  hid = jax.nn.silu(_lin(_lnp(p, mz, 'msa_norm'), p['msa_projection/weight'], p['msa_projection/bias'])
                    + q[None])
  pooled = jnp.where(excl, 0.0, hid).sum(-2) / jnp.maximum(scoring.sum(-1, keepdims=True), 1)
  valid_count = scoring.sum(-1).astype(m.dtype)
  nongap = scoring & (msa_tokens != GAP_TOKEN)
  covered = nongap.sum(-1).astype(m.dtype)
  columns = jnp.maximum(token_mask.sum().astype(m.dtype), 1)
  coverage = covered / columns
  gap_fraction = (valid_count - covered) / jnp.maximum(valid_count, 1)
  comparable = nongap & (query_tokens[None] != GAP_TOKEN)
  matches = comparable & (msa_tokens == query_tokens[None])
  identity = matches.sum(-1).astype(m.dtype) / jnp.maximum(comparable.sum(-1).astype(m.dtype), 1)
  dele = jnp.where(nongap, deletion, 0.0).sum(-1) / jnp.maximum(covered, 1)
  stats = jnp.stack([identity, coverage, gap_fraction, dele], -1)
  scores = _lin(jnp.concatenate([pooled, stats], -1), p['score_projection/weight'],
                p['score_projection/bias'])[..., 0]
  scores = jnp.where(scoring.any(), scores, 0.0)
  scores = jnp.where(valid_rows, scores, jnp.finfo(m.dtype).min)
  prob = jax.nn.softmax(scores, -1)
  n = valid_rows.sum().astype(m.dtype)
  return (floor + (1.0 - floor) * n * prob) * valid_rows.astype(m.dtype)


def msa_features(msa_tokens, deletion_counts):
  counts = deletion_counts.astype(jnp.float32)
  return jnp.stack([jnp.clip(counts, 0, 1), jnp.arctan(counts / 3.0) * (2.0 / math.pi)], -1)


def msa_trunk(p, msa_tokens, deletion_counts, z, token_embedding, token_mask, polymer_mask,
              query_tokens, routing, row_mask=None):
  """MsaEncoder with OuterProductFirst blocks, the row gate and the final pair update.

  row_mask [S] drops rows exactly as if they were absent: the row gate gives a
  masked row weight 0 (and counts only valid rows), the outer product mean
  weights it by 0 in sum and count, and every other MSA update is per row."""
  mask2 = token_mask[:, None] & token_mask[None, :]
  msa_mask = jnp.broadcast_to(token_mask[None], msa_tokens.shape)
  if row_mask is not None:
    msa_mask = msa_mask & row_mask[:, None]
  cont = msa_features(msa_tokens, deletion_counts)
  w = p['msa_projection/weight']
  m = w[:, :-2].T[msa_tokens] + _lin(cont, w[:, -2:])
  query = _lin(token_embedding, p['token_projection/weight'])
  m = m + query[None]
  # The row gate scores polymer columns only; _token_valid_from_pair_mask(pair_mask) is token_mask.
  weights = _msa_row_gate(_sub(p, 'row_gate'), m, query, msa_mask, polymer_mask & token_mask,
                          msa_tokens, query_tokens, cont[..., 1])
  root = jnp.where(weights > 0, jnp.sqrt(jnp.maximum(weights, jnp.finfo(jnp.float32).tiny)), 0.0)
  opm_mask = msa_mask.astype(m.dtype) * root[:, None]
  blocks = _sub(p, 'blocks')
  for b in range(next(iter(blocks.values())).shape[0]):
    lp = _layer(blocks, b)
    z = z + _opm(_sub(lp, 'outer_product_mean'), m, opm_mask)
    mu = _sub(lp, 'msa_update')
    m = m + _pair_weighted_average(_sub(mu, 'msa_pair_weighted_averaging'), m, z, mask2)
    m = m + _moe_transition(_sub(mu, 'transition'), m, routing['token'][None], msa_mask)
    z = _pair_update(_sub(lp, 'triangle_pair_update'), z, mask2, routing['pair'], routing['pair_mask'])
  fp = _sub(p, 'final_pair_update')
  z = z + _opm(_sub(fp, 'outer_product_mean'), m, opm_mask)
  return _pair_update(_sub(fp, 'triangle_pair_update'), z, mask2, routing['pair'], routing['pair_mask'])


# --- atom windows and the atom side (modules/atom) ----------------------------

def window_index(num_atoms):
  """LocalAtomWindowing (centred): query windows of 32 atoms, key windows of 128
  centred on them. Returns (query [W,32], key [W,128]) atom indices, -1 = pad."""
  nw = -(-num_atoms // W_Q)
  q = jnp.arange(nw * W_Q).reshape(nw, W_Q)
  k = jnp.arange(nw)[:, None] * W_Q - (W_K - W_Q) // 2 + jnp.arange(W_K)[None]
  q = jnp.where(q < num_atoms, q, -1)
  k = jnp.where((k >= 0) & (k < num_atoms), k, -1)
  return q, k


def _gather_atoms(x, idx, fill=0):
  """x [A, ...] gathered at idx (any shape); idx -1 gives `fill`."""
  g = x[jnp.maximum(idx, 0)]
  valid = (idx >= 0).reshape(idx.shape + (1,) * (x.ndim - 1))
  return jnp.where(valid, g, fill)


def atom_routing(tok_mod, chain, token_mask, atom_to_token, atom_mask, q_idx, k_idx):
  """build_atom_window_routing: query-atom modality per window slot, and the
  atom-pair group of each (query, key) slot."""
  atype = jnp.where(token_mask, tok_mod, 0)[atom_to_token]
  achain = chain[atom_to_token]
  avalid = atom_mask & token_mask[atom_to_token]
  qt, kt = _gather_atoms(atype, q_idx), _gather_atoms(atype, k_idx)
  qc, kc = _gather_atoms(achain, q_idx), _gather_atoms(achain, k_idx)
  qv, kv = _gather_atoms(avalid, q_idx, False), _gather_atoms(avalid, k_idx, False)
  table = jnp.asarray(_INTER_PAIR, jnp.int32)
  same = qc[:, :, None] == kc[:, None, :]
  ap = jnp.where(same, qt[:, :, None], table[qt[:, :, None], kt[:, None, :]])
  return {'atom': qt, 'atom_mask': qv, 'atom_pair': ap,
          'atom_pair_mask': qv[:, :, None] & kv[:, None, :]}


def local_geometry(ref_pos, ref_space, atom_mask, ref_mask, q_idx, k_idx):
  """LocalAtomWindowing.forward: windowed query-minus-key reference vectors and
  the same-space / both-valid / both-available mask."""
  avail = atom_mask & ref_mask
  pos = jnp.where(avail[:, None], ref_pos, 0.0)
  pq, pk = _gather_atoms(pos, q_idx), _gather_atoms(pos, k_idx)
  sq, sk = _gather_atoms(ref_space, q_idx), _gather_atoms(ref_space, k_idx)
  vq, vk = _gather_atoms(atom_mask, q_idx, False), _gather_atoms(atom_mask, k_idx, False)
  aq, ak = _gather_atoms(avail, q_idx, False), _gather_atoms(avail, k_idx, False)
  d = pq[:, :, None] - pk[:, None, :]
  dm = ((sq[:, :, None] == sk[:, None, :]) & vq[:, :, None] & vk[:, None, :]
        & aq[:, :, None] & ak[:, None, :])
  return jnp.where(dm[..., None], d, 0.0), dm


def atom_conditioner(p, feats, ref_pos, ref_charge, ref_mask):
  absent = ~ref_mask[:, None]
  pos = jnp.where(absent, 0.0, ref_pos)
  c = (_lin(pos, p['reference_position_projection/weight'])
       + _lin(jnp.arcsinh(jnp.where(absent, 0.0, ref_charge)), p['reference_charge_projection/weight'])
       + _lin(jnp.where(absent, 0.0, feats), p['atom_feature_projection/weight']))
  return c * ref_mask[:, None].astype(c.dtype)


def atom_pair_encoder(p, atom_states, dvec, dmask, q_idx, k_idx, routing, pair=None):
  """AtomPairEncoder over the windowed geometry; the MoE ReLU feed-forward is
  routed by the atom-pair groups."""
  q, k = _gather_atoms(atom_states, q_idx), _gather_atoms(atom_states, k_idx)
  valid = dmask[..., None].astype(dvec.dtype)
  inv = 1.0 / (1.0 + jnp.sum(dvec * dvec, -1, keepdims=True))
  s = _lin(dvec, p['distance_vector_projection/weight']) * valid
  s = s + _lin(inv, p['inverse_distance_projection/weight']) * valid
  s = s + _lin(valid, p['distance_mask_projection/weight'])
  s = s + _lin(jax.nn.relu(q), p['left_atom_projection/weight'])[:, :, None]
  s = s + _lin(jax.nn.relu(k), p['right_atom_projection/weight'])[:, None, :]
  if pair is not None:
    s = s + pair
  return s + _moe(_sub(p, 'feed_forward/feed_forward'), jax.nn.relu(s), routing['atom_pair'],
                  routing['atom_pair_mask'], act='relu')


def per_block_pair_bias(p, pair, bias=True):
  """PerBlockPairBiasProjection -> [nblocks, ..., heads]."""
  w, pw = p['pair_norms/weight'], p['bias_projections/weight']
  b = p.get('pair_norms/bias') if bias else None
  out = []
  for i in range(w.shape[0]):
    out.append(_lin(_ln(pair, w[i], None if b is None else b[i]), pw[i]))
  return jnp.stack(out)


def local_atom_attention(p, hidden, cond, bias, atom_mask, q_idx, k_idx, routing, heads,
                         normalized_keys):
  """LocalAtomAttention over (Atom)CrossAttention blocks: hidden / cond [A, C],
  bias [nblocks, W, 32, 128, heads]. Returns [A, C]."""
  A, C = hidden.shape
  km = _gather_atoms(atom_mask, k_idx, False)[:, None, :]          # [W, 1, 128] key validity
  to_q = lambda x: _gather_atoms(x, q_idx)
  hq, cq = to_q(hidden), to_q(cond)
  blocks = _sub(p, 'transformer/blocks')
  nb = next(iter(blocks.values())).shape[0]
  for b in range(nb):
    lp = _layer(blocks, b)
    nq = _ada_ln(lp, hq, cq, 'conditioned_norm')
    if normalized_keys:
      kb = _ada_ln(lp, nq, cq, 'key_value_norm')
    else:
      kb = _ada_ln(lp, hq, cq, 'key_value_norm')
    # back to the atom axis (query windows tile it exactly), then into key windows
    kw = _gather_atoms(kb.reshape(-1, C)[:A], k_idx)
    upd = _mha(lp, nq, kw, jnp.moveaxis(bias[b], -1, -3), km, heads, C // heads)
    hq = hq + jax.nn.sigmoid(_lin(cq, lp['output_gate_projection/weight'],
                                  lp['output_gate_projection/bias'])) * upd
    hq = hq + _moe_cond_transition(_sub(lp, 'transition'), hq, cq, routing['atom'],
                                   routing['atom_mask'])
  return hq.reshape(-1, C)[:A]


def atom_to_token_mean(x, atom_to_token, atom_mask, num_tokens):
  w = atom_mask.astype(x.dtype)[:, None]
  s = jax.ops.segment_sum(x * w, atom_to_token, num_tokens)
  d = jax.ops.segment_sum(w, atom_to_token, num_tokens)
  return s / jnp.where(d > 0, d, 1.0)


def input_embeddings(p, f, routing, q_idx, k_idx):
  """OFoldInputEmbeddings -> token_embedding [T, 384 + 145]."""
  am, rm, tm = f['atom_mask'], f['reference_mask'], f['token_mask']
  feats = jnp.where(am[:, None], f['atom_features'], 0.0)
  charge = jnp.where(am[:, None], f['reference_charges'], 0.0)       # [A, 1]
  pos = jnp.where((am & rm)[:, None], f['reference_positions'], 0.0)
  tf = jnp.where(tm[:, None], f['token_features'], 0.0)
  dvec, dmask = local_geometry(pos, f['reference_space_id'], am, rm, q_idx, k_idx)
  c = atom_conditioner(_sub(p, 'atom_conditioner'), feats, pos, charge, rm)
  ap = atom_pair_encoder(_sub(p, 'atom_pair_encoder'), c, dvec, dmask, q_idx, k_idx, routing)
  bias = per_block_pair_bias(_sub(p, 'atom_pair_bias_projection'), ap, bias=False)
  enc = _sub(p, 'atom_encoder')
  h = local_atom_attention(_sub(enc, 'atom_transformer'), c, c, bias, am, q_idx, k_idx, routing,
                           heads=4, normalized_keys=True)
  tok = atom_to_token_mean(jax.nn.relu(_lin(h, enc['token_projection/weight'])), f['atom_to_token'],
                           am, tf.shape[0])
  return jnp.concatenate([tok, tf], -1) * tm[:, None].astype(tok.dtype)


# --- the trunk -----------------------------------------------------------------

def routing_context(f):
  tm = f['token_mask']
  mod, ids = token_modalities(f['token_features'])
  mod_safe = jnp.where(tm, mod, 0)
  q_idx, k_idx = window_index(f['atom_mask'].shape[0])
  r = {'token': mod, 'token_mask': tm, 'pair': pair_groups(mod_safe, f['chain_index']),
       'pair_mask': tm[:, None] & tm[None, :], 'query_tokens': ids}
  r.update(atom_routing(mod, f['chain_index'], tm, f['atom_to_token'], f['atom_mask'], q_idx, k_idx))
  return r, q_idx, k_idx


def polymer_token_mask(f):
  non_poly = (~f['atom_is_polymer']) & f['atom_mask']
  counts = jax.ops.segment_sum(non_poly.astype(jnp.int32), f['atom_to_token'], f['token_mask'].shape[0])
  return f['token_mask'] & (counts == 0)


def trunk_init(p, f, routing, q_idx, k_idx):
  """Everything before the recycle loop: (token_embedding, s_init, z_init, rel)."""
  tm = f['token_mask']
  mask2 = tm[:, None] & tm[None, :]
  emb = input_embeddings(_sub(p, 'input_embeddings'), f, routing, q_idx, k_idx)
  s_init = _lin(emb, p['single_init_projection/weight'])
  rel = relative_buckets(f)
  z_init = (_lin(s_init, p['pair_left_projection/weight'])[:, None]
            + _lin(s_init, p['pair_right_projection/weight'])[None, :]
            + relative_embedding(p['relative_position_embedder/output_projection/weight'], rel)
            + _lin(f['token_bonds'].astype(s_init.dtype)[..., None], p['token_bond_projection/weight']))
  return emb, s_init, z_init * mask2[..., None].astype(z_init.dtype), rel


def trunk_pass(p, f, routing, emb, s_init, z_init, s, z, msa_tokens, msa_deletions, row_mask=None,
               taps=None, cycle=0):
  """One recycle: pair recycle, template, MSA stack, single recycle, Pairformer."""
  tm = f['token_mask']
  mask2 = tm[:, None] & tm[None, :]
  same_chain = f['chain_index'][:, None] == f['chain_index'][None, :]
  z = z_init + _lin(_lnp(p, z, 'pair_recycle_norm'), p['pair_recycle_projection/weight'])
  if 'template' in f:
    z = z + template_embedder(_sub(p, 'template_embedder'), z, f['template'], same_chain, mask2, routing)
  z = msa_trunk(_sub(p, 'msa_trunk'), msa_tokens, msa_deletions, z, emb, tm, polymer_token_mask(f),
                routing['query_tokens'], routing, row_mask)
  if taps is not None:
    taps[f'msa_pair_{cycle}'] = z
  s = s_init + _lin(_lnp(p, s, 'single_recycle_norm'), p['single_recycle_projection/weight'])
  s, z = pairformer_stack(_sub(p, 'pairformer_stack'), s, z, mask2, routing)
  if taps is not None:
    taps[f'single_{cycle}'] = s
    taps[f'pair_{cycle}'] = z
  return s, z


def trunk(p, f, routing, q_idx, k_idx, msa_indices, taps=None):
  """OFoldModel._run_trunk / _run_recycling. msa_indices: one index array per
  pass (OFold resamples its MSA rows every recycle, query not privileged).
  Returns (token_embedding, single, pair, relative buckets)."""
  emb, s_init, z_init, rel = trunk_init(p, f, routing, q_idx, k_idx)
  if taps is not None:
    taps.update(token_embedding=emb, single_init=s_init, pair_init=z_init)
  s, z = jnp.zeros_like(s_init), jnp.zeros_like(z_init)
  for cycle, idx in enumerate(msa_indices):
    s, z = trunk_pass(p, f, routing, emb, s_init, z_init, s, z, f['msa_tokens'][idx],
                      f['msa_deletion_counts'][idx], taps=taps, cycle=cycle)
  return emb, s, z, rel


def sample_msa_rows(rng, num_rows, num_passes, max_rows=16384):
  """OFoldModel._sample_msa_indices, host-side, for every pass: a depth drawn
  uniformly from 1..num_rows (at most 16384), the rows a random permutation's
  prefix. Returned as (perm [passes, rows], depth [passes]) so the graph keeps
  one shape: pass c reads rows perm[c] under the mask arange < depth[c]."""
  depth = np.minimum(rng.integers(1, num_rows + 1, num_passes), max_rows).astype(np.int32)
  perm = np.stack([rng.permutation(num_rows) for _ in range(num_passes)]).astype(np.int32)
  return perm, depth


# --- the coordinate denoiser (modules/denoiser/coordinate.py) -------------------

SIGMA_DATA = 16.0
LOOP_SIGMA_THRESHOLD = 16.0     # diffusion_loop.sigma_threshold
LOOP_EVAL_PASSES = 2            # diffusion_loop.eval_passes


def _normalized_feature_projection(p, x, eps=1e-5):
  """NormalizedFeatureProjection: a LayerNorm over [prefix, tail] whose tail
  moments come from stored feature_sum / feature_gram / feature_origin, then
  the linear map (no bias here)."""
  nf = p['feature_sum'].shape[0]
  width = p['normalization_width']
  prefix, tail = x[..., :-nf], x[..., -nf:]
  mean = (prefix.sum(-1, keepdims=True) + (tail * p['feature_sum']).sum(-1, keepdims=True)) / width
  prefix = prefix - mean
  tail = tail - mean * p['feature_origin']
  tail_sq = jnp.maximum((tail * (tail @ p['feature_gram'])).sum(-1, keepdims=True), 0.0)
  var = (jnp.square(prefix).sum(-1, keepdims=True) + tail_sq) / width
  normed = jnp.concatenate([prefix, tail], -1) * jax.lax.rsqrt(var + eps)
  return _lin(normed, p['weight'])


def _moe_transitions(p, x, groups, valid):
  """A ModuleList of residual MoETransitions (stacked)."""
  n = p['input_norm/weight'].shape[0]
  for i in range(n):
    x = x + _moe_transition(_layer(p, i), x, groups, valid)
  return x


def denoise_context(p, f, emb, s_trunk, z_trunk, rel, routing, q_idx, k_idx):
  """CoordinateDenoiser._prepare_context: everything that does not depend on the
  noisy coordinates or the noise level. Returns a dict."""
  c = _sub(p, 'conditioner')
  rel_c = relative_embedding(c['relative_position_embedder/output_projection/weight'], rel)
  zc = _lin(_ln(jnp.concatenate([z_trunk, rel_c], -1), c['pair_input_norm/weight']), c['pair_projection/weight'])
  zc = _moe_transitions(_sub(c, 'pair_transitions'), zc, routing['pair'], routing['pair_mask'])
  sc = _normalized_feature_projection(_sub(c, 'single_projection'), jnp.concatenate([s_trunk, emb], -1))
  am, rm = f['atom_mask'], f['reference_mask']
  dvec, dmask = local_geometry(f['reference_positions'], f['reference_space_id'], am, rm, q_idx, k_idx)
  ac = atom_conditioner(_sub(p, 'atom_conditioner'), f['atom_features'], f['reference_positions'],
                        f['reference_charges'], rm)
  tc = _sub(p, 'trunk_conditioning')
  ac = ac + _lin(_ln(s_trunk, tc['single_norm/weight']), tc['single_projection/weight'])[f['atom_to_token']]
  zl = _lin(_ln(zc, tc['pair_norm/weight']), tc['pair_projection/weight'])
  qt = _gather_atoms(f['atom_to_token'], q_idx)       # padding -> token 0, as _local_indices
  kt = _gather_atoms(f['atom_to_token'], k_idx)
  local_pair = zl[qt[:, :, None], kt[:, None, :]]
  ap = atom_pair_encoder(_sub(p, 'atom_pair_encoder'), ac, dvec, dmask, q_idx, k_idx, routing, pair=local_pair)
  return {'single': sc, 'pair': zc, 'atom_cond': ac,
          'enc_bias': per_block_pair_bias(_sub(p, 'atom_encoder_pair_bias_projection'), ap, bias=False),
          'dec_bias': per_block_pair_bias(_sub(p, 'atom_decoder_pair_bias_projection'), ap, bias=False)}


def _condition_noise(c, single, c_noise, routing):
  """SingleConditioning.condition_noise for one noise level (scalar)."""
  emb = jnp.cos(2 * jnp.pi * (c['noise_embedding/projection/weight'][:, 0] * c_noise
                              + c['noise_embedding/projection/bias']))
  noise = _lin(_ln(emb, c['noise_norm/weight']), c['noise_projection/weight'])
  return _moe_transitions(_sub(c, 'transitions'), single + noise, routing['token'], routing['token_mask'])


def _token_encoder(p, h, cond, z, routing, heads=16):
  """PairBiasedConditionedTransformerEncoder (no mask: OFold passes none)."""
  def body(h_, lp):
    bias = jnp.moveaxis(_lin(_ln(z, lp['pair_norms/weight']), lp['bias_projections/weight']), -1, 0)
    bp = _sub(lp, 'blocks')
    nrm = _ada_ln(bp, h_, cond, 'conditioned_norm')
    upd = _mha(bp, nrm, nrm, bias, None, heads, h_.shape[-1] // heads)
    h_ = h_ + jax.nn.sigmoid(_lin(cond, bp['output_gate_projection/weight'], bp['output_gate_projection/bias'])) * upd
    h_ = h_ + _moe_cond_transition(_sub(bp, 'transition'), h_, cond, routing['token'], routing['token_mask'])
    return h_, None
  stacked = {**{'pair_norms/weight': p['pair_norms/weight'], 'bias_projections/weight': p['bias_projections/weight']},
             **{'blocks/' + k: v for k, v in _sub(p, 'blocks').items()}}
  h, _ = jax.lax.scan(body, h, stacked)
  return h


def denoise(p, f, ctx, x_noisy, sigma, routing, q_idx, k_idx, num_loop_passes=None):
  """One denoiser call for ONE sample: x_noisy [A, 3], sigma scalar -> D(x) [A, 3].
  The token refiner loops LOOP_EVAL_PASSES times when sigma >= 16 (eval), once
  below, exactly as CoordinateDenoiser.prepare's denoise closure."""
  am = f['atom_mask']
  x = jnp.where(am[:, None], x_noisy, 0.0)
  sd2 = SIGMA_DATA ** 2
  c_in = jax.lax.rsqrt(sigma ** 2 + sd2)
  c_skip = sd2 / (sigma ** 2 + sd2)
  c_out = sigma * SIGMA_DATA * jax.lax.rsqrt(sigma ** 2 + sd2)
  c_noise = (jnp.log(sigma) - math.log(SIGMA_DATA)) * 0.25
  ds = _condition_noise(_sub(p, 'conditioner'), ctx['single'], c_noise, routing)
  # atom encoder
  enc = _sub(p, 'atom_encoder')
  ac = ctx['atom_cond']
  aq = ac + _lin(x * c_in, enc['noisy_position_projection/weight'])
  aq = local_atom_attention(_sub(enc, 'atom_transformer'), aq, ac, ctx['enc_bias'], am, q_idx, k_idx,
                            routing, heads=8, normalized_keys=True)
  tok = atom_to_token_mean(jax.nn.relu(_lin(aq, enc['token_projection/weight'])), f['atom_to_token'], am,
                           f['token_mask'].shape[0])
  # token refiner with the noise-gated loop
  tr = _sub(p, 'token_refiner')
  initial = tok + _lin(_ln(ds, tr['single_norm/weight']), tr['single_to_token_projection/weight'])
  te = _sub(tr, 'token_encoder')
  run = lambda h: _token_encoder(te, h, ds, ctx['pair'], routing)
  loop = lambda prev: initial + _lin(_ln(prev, tr['loop_norm/weight']), tr['loop_projection/weight'])
  passes = LOOP_EVAL_PASSES if num_loop_passes is None else num_loop_passes
  prev = jnp.zeros_like(initial)
  if passes > 1:
    def high(prev):
      for _ in range(passes - 1):
        prev = run(loop(prev))
      return prev
    prev = jax.lax.cond(sigma >= LOOP_SIGMA_THRESHOLD, high, lambda q: q, prev)
  th = _ln(run(loop(prev)), tr['token_norm/weight'])
  # atom decoder
  dec = _sub(p, 'atom_decoder')
  aq = aq + _lin(th, dec['token_projection/weight'])[f['atom_to_token']]
  aq = local_atom_attention(_sub(dec, 'atom_transformer'), aq, ac, ctx['dec_bias'], am, q_idx, k_idx,
                            routing, heads=8, normalized_keys=True)
  upd = _lin(_ln(aq, dec['position_norm/weight']), dec['position_update_projection/weight'])
  return c_skip * x + c_out * upd


# --- confidence and distogram heads ------------------------------------------------

DIST_LOWER = tuple(3.25 + 1.25 * i for i in range(39))


def confidence(p, f, emb, s_trunk, z_trunk, coords, routing):
  """OFoldConfidenceHead for ONE sample of coordinates [A, 3]: returns
  plddt [A, 50], pae [T, T, 64], pde [T, T, 64], resolved [A, 2] logits."""
  h = _sub(p, 'confidence_head')
  s = _lnp(h, jnp.clip(s_trunk, -512.0, 512.0), 'single_norm')
  pe = _sub(h, 'pair_embedder')
  rep = coords[f['token_representative_atom_index']]
  dist = jnp.sqrt(jnp.maximum(jnp.sum(jnp.square(rep[:, None] - rep[None]), -1), 0.0))
  lo = jnp.asarray(DIST_LOWER, jnp.float32)
  hi = jnp.concatenate([lo[1:], jnp.array([jnp.inf])])
  bins = ((dist[..., None] > lo) & (dist[..., None] <= hi)).astype(z_trunk.dtype)
  z = (z_trunk + _lin(emb, pe['pair_left_projection/weight'])[:, None]
       + _lin(emb, pe['pair_right_projection/weight'])[None]
       + _lin(bins, pe['distance_one_hot_projection/weight'])
       + _lin(dist[..., None], pe['distance_projection/weight']))
  tm = f['token_mask']
  s, z = pairformer_stack(_sub(p, 'confidence_pairformer_stack'), s, z, tm[:, None] & tm[None, :], routing)
  ap = _sub(h, 'atom_projector')
  sa = s[f['atom_to_token']]
  ati = f['atom_token_index']
  plddt = jnp.einsum('nc,ncb->nb', _lnp(ap, sa, 'plddt_norm'), ap['plddt_weight'][ati])
  resolved = jnp.einsum('nc,ncb->nb', _lnp(ap, sa, 'resolved_norm'), ap['resolved_weight'][ati])
  pp = _sub(h, 'pair_projector')
  pae = _lin(_lnp(pp, z, 'pae_norm'), pp['pae_projection/weight'])
  pde = _lin(_lnp(pp, z + jnp.swapaxes(z, 0, 1), 'pde_norm'), pp['pde_projection/weight'])
  return plddt, pae, pde, resolved


def distogram(p, z):
  lg = _lin(z, p['distogram_head/projection/weight'], p['distogram_head/projection/bias'])
  return lg + jnp.swapaxes(lg, 0, 1)


# Distogram bin centres (ofold_contact_probability): 64 bins over 2.3125..21.6875 A.
DISTOGRAM_CENTRES = tuple(2.3125 + (21.6875 - 2.3125) / 64 * (i + 0.5) for i in range(64))


def contact_probability(logits):
  """P(d < 8 A): the bins whose centre is below 8 A (categorical_probability_below)."""
  keep = jnp.asarray(np.asarray(DISTOGRAM_CENTRES) < 8.0, logits.dtype)
  return (jax.nn.softmax(logits, -1) * keep).sum(-1)


# --- the Haiku module ---------------------------------------------------------------

def _load_shapes():
  """Every parameter of ofold-high: Haiku name -> shape, written from the
  checkpoint by converters/ofold.py, which checks the blob against it."""
  import json
  import os
  with open(os.path.join(os.path.dirname(__file__), 'ofold_params.json')) as fh:
    return {k: tuple(v) for k, v in json.load(fh).items()}


_SHAPES = _load_shapes()


class OFold(hk.Module):
  """All of OFold's parameters under one scope (`diffuser/~/ofold`); the
  functions above do the work on the flat dict `params()` returns."""

  def __init__(self, name='ofold'):
    super().__init__(name=name)

  def params(self):
    return {k: hk.get_parameter(k, s, init=hk.initializers.RandomNormal(0.02))
            for k, s in _SHAPES.items()}
