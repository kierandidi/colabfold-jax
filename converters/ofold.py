"""OFold (OTeam-AI4S/OFold, checkpoint oteam/ofold-high) -> haiku parameters.

A rename, not a remap: network/ofold.py reads OTeam's own tensors in their own
layouts. One scope, `diffuser/~/ofold`, whose parameter names are the
safetensors keys with '.' -> '/':

  * every numbered ModuleList (`pairformer_stack.blocks.<i>.<rest>`, the atom
    transformers' blocks, the token refiner's 24 blocks and their per-block
    pair-bias norms and projections, the conditioner's two transitions, ...)
    is STACKED on a leading axis as `<list>/<rest>`, which the network runs
    under lax.scan or indexes;
  * the MoE layers' training-only buffers (the load-balancing windows, counters
    and modality-floor EMAs) are dropped with their reason. Their routing biases
    (`routing_bias`, `global_routing_bias`) ARE read at inference and are kept.

Licence: OFold's code and weights are AGPL-3.0 (OTeam treats the weights as
object code). Converted weights are NOT redistributed: every user converts
OTeam's safetensors themselves with this module, and the result stays local.

Every tensor in the checkpoint is either converted or dropped by a named rule,
and the conversion writes network/ofold_params.json, the shape table the graph
builds itself from, so the two cannot drift apart.
"""

import json
import ntpath
import os
import re

import numpy as np

from converters import common as C

SCOPE = 'diffuser/~/ofold'
# MoEExperts buffers that only the training-time load balancer reads or writes
# (modules/moe/experts.py: after_optimizer_step, _reduce_step_counts).
_DROPPED_SUFFIXES = {
    'load_window': 'MoE load-balancer window (training only)',
    'token_window': 'MoE load-balancer window (training only)',
    'bias_update_steps': 'MoE bias-update counter (training only)',
    'global_bias_update_steps': 'MoE bias-update counter (training only)',
    'modality_floor_assignment_ema': 'MoE modality-floor EMA (training only)',
    'modality_floor_initialized': 'MoE modality-floor flag (training only)',
    'modality_floor_load_ema': 'MoE modality-floor EMA (training only)',
    'modality_floor_seen_tokens': 'MoE modality-floor counter (training only)',
}
SHAPES_JSON = os.path.join(os.path.dirname(__file__), '..', 'src', 'alphafold3', 'model',
                           'network', 'ofold_params.json')


def dropped(key):
  return key.rsplit('.', 1)[-1] in _DROPPED_SUFFIXES


def haiku_name(key):
  """`a.blocks.3.c.weight` -> (`a/blocks/c/weight`, 3); index None when unnumbered."""
  m = re.match(r'^(.*?)\.(\d+)\.(.*)$', key)
  if m is None:
    return key.replace('.', '/'), None
  head, idx, rest = m.groups()
  if re.search(r'\.\d+\.', '.' + rest + '.'):
    raise ValueError(f'{key}: nested numbered lists are not expected in OFold')
  return (head + '.' + rest).replace('.', '/'), int(idx)


def map_ofold(sd):
  """{safetensors key: array} -> {haiku name: float32 array}."""
  out, stacks = {}, {}
  for key, value in sd.items():
    if dropped(key):
      continue
    if value.dtype.kind not in 'f' and not key.endswith('.normalization_width'):
      # normalization_width: the conditioner's one integer buffer (a small
      # width), carried as float32 like every other parameter.
      raise ValueError(f'{key}: kept tensor is not floating point ({value.dtype})')
    name, idx = haiku_name(key)
    if idx is None:
      if name in out:
        raise ValueError(f'two checkpoint keys map to {name}')
      out[name] = np.asarray(value, np.float32)
    else:
      stacks.setdefault(name, {})[idx] = np.asarray(value, np.float32)
  for name, layers in stacks.items():
    n = len(layers)
    if sorted(layers) != list(range(n)):
      raise ValueError(f'{name}: indices {sorted(layers)} are not 0..{n - 1}')
    if name in out:
      raise ValueError(f'{name} is both stacked and unstacked')
    out[name] = np.stack([layers[i] for i in range(n)])
  return out


def load_state_dict(checkpoint_dir):
  """Every tensor of the sharded safetensors checkpoint, as numpy."""
  from safetensors.numpy import load_file
  abs_dir = os.path.abspath(os.path.expanduser(str(checkpoint_dir)))
  with open(os.path.join(abs_dir, 'model.safetensors.index.json')) as fh:
    raw_shards = json.load(fh)['weight_map'].values()
  seen = set()
  shard_paths = []
  for shard in raw_shards:
    if (
        not isinstance(shard, str)
        or not shard
        or '\x00' in shard
        or os.path.isabs(shard)
        or ntpath.isabs(shard)
        or '\\' in shard
        or ntpath.splitdrive(shard)[0]
    ):
      raise ValueError(f'OFold checkpoint shard path must be relative: {shard!r}')
    shard_path = os.path.abspath(os.path.join(abs_dir, shard))
    if os.path.commonpath([abs_dir, shard_path]) != abs_dir or shard_path == abs_dir:
      raise ValueError(f'OFold checkpoint shard escapes checkpoint_dir: {shard!r}')
    if shard_path not in seen:
      seen.add(shard_path)
      shard_paths.append(shard_path)
  shard_paths.sort()
  sd = {}
  for shard_path in shard_paths:
    for k, v in load_file(shard_path).items():
      if k in sd:
        raise ValueError(f'{k} appears in two shards')
      sd[k] = v
  return sd


def convert_ofold_weights(checkpoint_dir, output_dir, write_shapes=False):
  """oteam/ofold-high snapshot directory -> output_dir/ofold.bin.zst."""
  sd = load_state_dict(checkpoint_dir)
  params = map_ofold(sd)
  n_in = sum(v.size for k, v in sd.items() if not dropped(k))
  n_out = sum(v.size for v in params.values())
  if n_in != n_out:
    raise ValueError(f'{n_in} checkpoint values in, {n_out} out')
  shapes = {k: list(v.shape) for k, v in sorted(params.items())}
  if write_shapes:
    with open(SHAPES_JSON, 'w') as fh:
      json.dump(shapes, fh, indent=0, sort_keys=True)
  else:
    with open(SHAPES_JSON) as fh:
      if json.load(fh) != shapes:
        raise ValueError('this checkpoint does not match network/ofold_params.json')
  C.write_params_blob(output_dir, 'ofold.bin.zst', {SCOPE: params})
  return output_dir
