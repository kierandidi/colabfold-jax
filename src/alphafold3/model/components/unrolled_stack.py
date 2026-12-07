"""A layer stack run as its layers in a row, their weights sliced once where the weights were made.

`hk.experimental.layer_stack` scans over a stacked parameter tree, so every iteration copies that layer's weights out
of the stack. Inside a sampling loop that copy is paid at every step: a diffusion transformer's 24 blocks move some
600 MB of weights a step, and at 512 tokens that - not arithmetic - was about half of its time. `stack` below keeps
haiku's parameter names and shapes (it IS haiku's module, with the final scan replaced), runs the layers unrolled, and
takes each layer's slice in the trace the stacked array belongs to (`outside`) - for a stack inside `hk.scan`, the
enclosing one, so the slices are made once a fold. `outside` does the same for anything else that does not depend on
the loop (a pair's LayerNorm and attention logits, the same at every step).

Off unless HOIST is set (components/fused_kernels.py, --fused_kernels): `stack` is then exactly
`hk.experimental.layer_stack` and `outside(fn, *arrays)` is `fn(*arrays)`.
"""

import functools

import haiku as hk
from haiku._src import base as hk_base
from haiku._src import layer_stack as hk_layer_stack
from haiku._src import lift as hk_lift
from haiku._src import transform as hk_transform
import jax
import jax.numpy as jnp

HOIST = False

# what a hoisted array was made from: id(child) -> (child, parent, op), op ('index', layer) or ('cast', dtype). Lets a
# block find the whole stack its own weight is a layer of (`root`), to compute something for every block at once
_PARENTS = {}
# per-trace results shared between the blocks of a stack: key -> (objects the key's ids belong to, value)
_SHARED = {}


def reset():
  _PARENTS.clear()
  _SHARED.clear()


def note(child, parent, op):
  if HOIST and child is not parent:
    _PARENTS[id(child)] = (child, parent, op)
  return child


def root(w):
  """(the stacked array `w` is a layer of, its index there, the dtype it was cast to or None); None when unknown."""
  index, dtype = [], None
  while True:
    entry = _PARENTS.get(id(w))
    if entry is None or entry[0] is not w:
      break
    _, w, op = entry
    if op[0] == 'index':
      index.append(op[1])
    else:
      dtype = dtype or op[1]
  return (w, tuple(reversed(index)), dtype) if index else None


def shared(key_objects, extra, make):
  """make(), once for the same `key_objects` (compared by identity) and `extra` (hashable)."""
  key = tuple(id(o) for o in key_objects) + (extra,)
  entry = _SHARED.get(key)
  if entry is not None and all(a is b for a, b in zip(entry[0], key_objects)):
    return entry[1]
  value = make()
  _SHARED[key] = (tuple(key_objects), value)
  return value


def _outer_trace(arrays):
  """The trace `arrays` belong to when it is not the one being traced now, else None."""
  from jax._src import core  # pylint: disable=g-import-not-at-top
  traces = {id(a._trace): a._trace for a in arrays if isinstance(a, core.Tracer)}  # pylint: disable=protected-access
  if len(traces) > 1:
    # values made at different depths (a mask from the sampler's own trace, pair logits hoisted out to the fold's): the
    # innermost of them, if every other encloses it - what it reads from further out it closes over, as any nested
    # function does
    def ancestors(t):
      seen = []
      while t is not None and len(seen) < 64:
        seen.append(id(t))
        t = getattr(t, 'parent_trace', None)
      return seen
    inner = max(traces.values(), key=lambda t: len(ancestors(t)))
    if not all(i in ancestors(inner) for i in traces):
      return None
    trace = inner
  else:
    trace = next(iter(traces.values())) if traces else core.eval_trace
  if trace is core.trace_ctx.trace:
    return None
  if not (trace is core.eval_trace or type(trace).__name__ == 'DynamicJaxprTrace'):
    return None
  return trace


def outside(fn, *arrays):
  """fn(*arrays), computed where `arrays` were made when that is outside what is being traced now.

  Everything fn reads besides `arrays` (haiku parameters, say) must come from that same place or further out.
  """
  if not HOIST:
    return fn(*arrays)
  try:
    from jax._src import core  # pylint: disable=g-import-not-at-top
    trace = _outer_trace(jax.tree.leaves(arrays))
  except (ImportError, AttributeError):
    trace = None
  if trace is None:
    return fn(*arrays)
  with core.set_current_trace(trace):
    return fn(*arrays)


def _unrolled_call(self, x, *args_ys, reverse=False):
  """haiku's _LayerStack.__call__ with its scan over layers replaced by the layers in a row."""
  assert not reverse
  count = self._count  # pylint: disable=protected-access
  init_fn, apply_fn = hk_transform.transform_with_state(self._call_wrapped)  # pylint: disable=protected-access

  def per_layer_init_fn(c, a):
    c, rng = c
    if rng is not None:
      rng, next_rng, apply_rng = jax.random.split(rng, 3)
    else:
      rng, next_rng, apply_rng = None, None, None
    params, state = init_fn(rng, c, *a)
    (c, _), state = apply_fn(params, state, apply_rng, c, *a)
    return (c, next_rng), (params, state)

  def scanned_init_fn(x, rng):
    _, (params, state) = jax.lax.scan(per_layer_init_fn, (x, rng), args_ys, length=count)
    return params, state

  rng = hk_base.maybe_next_rng_key()
  params_and_state_fn, updater = hk_lift.lift_with_state(scanned_init_fn, allow_reuse=True, name=self._name)  # pylint: disable=protected-access
  params, state = params_and_state_fn(x, rng)
  updater.ignore_update()
  assert not jax.tree.leaves(state), 'an unrolled stack carries no haiku state'
  rngs = hk_layer_stack._get_rng_stack(count)  # pylint: disable=protected-access
  zs = []
  for layer in range(count):
    take = lambda w, layer=layer: note(outside(lambda w: w[layer], w), w, ('index', layer))
    (x, z), _ = apply_fn(jax.tree.map(take, params), state, None if rngs is None else rngs[layer], x,
                         *jax.tree.map(take, args_ys))
    zs.append(z)
  if any(z is None for z in jax.tree.leaves(zs, is_leaf=lambda z: z is None)) or not jax.tree.leaves(zs):
    return x, None
  return x, jax.tree.map(lambda *z: jnp.stack(z), *zs)


class _NoPerLayer(hk_layer_stack._LayerStackNoPerLayer):  # pylint: disable=protected-access
  __call__ = _unrolled_call


class _WithPerLayer(hk_layer_stack._LayerStackWithPerLayer):  # pylint: disable=protected-access
  __call__ = _unrolled_call


def stack(num_layers, with_per_layer_inputs=False, name=None, **kwargs):
  """`hk.experimental.layer_stack(num_layers, ...)`, unrolled with hoisted weight slices when HOIST is set."""
  if not HOIST or kwargs:
    return hk.experimental.layer_stack(num_layers, with_per_layer_inputs=with_per_layer_inputs, name=name, **kwargs)
  if not name:
    name = '__layer_stack_with_per_layer' if with_per_layer_inputs else '__layer_stack_no_per_layer'

  def iterate(f):
    if with_per_layer_inputs:
      @functools.wraps(f)
      def wrapped(x, *args, **kw):
        return _WithPerLayer(f, num_layers, unroll=1, name=name)(x, *args, **kw)
    else:
      @functools.wraps(f)
      def wrapped(*args, **kw):
        ret = _NoPerLayer(f, num_layers, unroll=1, name=name)(x=args, **kw)[0]
        return ret[0] if len(args) == 1 else ret
    return wrapped
  return iterate
