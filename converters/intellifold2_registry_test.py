"""Regression tests for converters/intellifold2.py and converters/__init__.py."""

from __future__ import annotations

import sys
import numpy as np

import converters
from converters import common as C
from converters import intellifold2


class _FakeStateDict:
  """Minimal lazy state dict returning correctly shaped arrays for IF2 keys."""

  def __init__(self):
    self._cache = {}

  def __contains__(self, key: str) -> bool:
    # Last MSA block omits msa_pair_weighted_averaging as in real IF2.
    if 'msa_stack.blocks.3.msa_pair_weighted_averaging' in key:
      return False
    return True

  def __getitem__(self, key: str) -> np.ndarray:
    if key in self._cache:
      return self._cache[key]
    if key == 'diffusion_module.atom_attention_encoder.linear_ref_pos.weight':
      arr = np.arange(12, dtype=np.float32).reshape(4, 3)
    elif key == 'backbone_trunk.input_embedder.atom_attention_encoder.linear_ref_pos.weight':
      arr = np.arange(12, dtype=np.float32).reshape(4, 3) + 100.0
    elif 'plddt_head.linear.weight' in key:
      arr = np.ones((50 * 4, 16), dtype=np.float32)
    elif 'resolved_head.linear.weight' in key:
      arr = np.ones((2 * 4, 16), dtype=np.float32)
    elif any(
        key.endswith(f'.{attr}.weight')
        for attr in (
            'linear_d_mask',
            'linear_unit_vec_x',
            'linear_unit_vec_y',
            'linear_unit_vec_z',
            'linear_bb_mask',
        )
    ):
      arr = np.ones((16, 1), dtype=np.float32)
    elif 'linear_z.weight' in key and 'attention_pair_bias' in key:
      if 'atom_transformer' in key:
        arr = np.ones((intellifold2._ATOM_H, 16), dtype=np.float32)
      elif 'diffusion_transformer' in key:
        arr = np.ones((intellifold2._DIFF_H, 16), dtype=np.float32)
      else:
        arr = np.ones((intellifold2._SINGLE_H, 16), dtype=np.float32)
    elif 'attention_pair_bias' in key and any(
        key.endswith(s) for s in ('linear_q.weight', 'linear_k.weight', 'linear_v.weight', 'linear_g.weight')
    ):
      if 'atom_transformer' in key:
        arr = np.ones((intellifold2._ATOM_H * intellifold2._ATOM_D, 16), dtype=np.float32)
      elif 'diffusion_transformer' in key:
        arr = np.ones((intellifold2._DIFF_H * intellifold2._DIFF_D, 16), dtype=np.float32)
      else:
        arr = np.ones((intellifold2._SINGLE_H * intellifold2._SINGLE_D, 16), dtype=np.float32)
    elif 'attention_pair_bias' in key and any(
        key.endswith(s) for s in ('linear_q.bias', 'linear_k.bias', 'linear_v.bias', 'linear_g.bias')
    ):
      if 'atom_transformer' in key:
        arr = np.ones((intellifold2._ATOM_H * intellifold2._ATOM_D,), dtype=np.float32)
      elif 'diffusion_transformer' in key:
        arr = np.ones((intellifold2._DIFF_H * intellifold2._DIFF_D,), dtype=np.float32)
      else:
        arr = np.ones((intellifold2._SINGLE_H * intellifold2._SINGLE_D,), dtype=np.float32)
    elif 'attention_pair_bias' in key and key.endswith('linear_o.weight'):
      if 'atom_transformer' in key:
        arr = np.ones((16, intellifold2._ATOM_H * intellifold2._ATOM_D), dtype=np.float32)
      elif 'diffusion_transformer' in key:
        arr = np.ones((16, intellifold2._DIFF_H * intellifold2._DIFF_D), dtype=np.float32)
      else:
        arr = np.ones((16, intellifold2._SINGLE_H * intellifold2._SINGLE_D), dtype=np.float32)
    elif 'tri_att_start' in key or 'tri_att_end' in key:
      dim = 32 if 'template_embedder' in key else 64
      if any(key.endswith(s) for s in ('linear_q.weight', 'linear_k.weight', 'linear_v.weight', 'linear_g.weight')):
        arr = np.ones((intellifold2._PAIR_H * dim, 16), dtype=np.float32)
      elif key.endswith('.linear.weight'):
        arr = np.ones((intellifold2._PAIR_H, 16), dtype=np.float32)
      elif key.endswith('linear_o.weight'):
        arr = np.ones((16, intellifold2._PAIR_H * dim), dtype=np.float32)
      elif key.endswith('.bias') or 'layer_norm' in key:
        arr = np.ones((16,), dtype=np.float32)
      else:
        arr = np.ones((16, 16), dtype=np.float32)
    elif 'msa_pair_weighted_averaging' in key:
      if 'linear_v' in key or 'linear_g' in key:
        arr = np.ones((intellifold2._MSA_H * intellifold2._MSA_VD, 16), dtype=np.float32)
      elif 'linear_z' in key:
        arr = np.ones((intellifold2._MSA_H, 16), dtype=np.float32)
      elif 'linear_o' in key:
        arr = np.ones((16, intellifold2._MSA_H * intellifold2._MSA_VD), dtype=np.float32)
      elif key.endswith('.bias') or 'layer_norm' in key:
        arr = np.ones((16,), dtype=np.float32)
      else:
        arr = np.ones((16, 16), dtype=np.float32)
    elif key.endswith('.output_w'):
      arr = np.ones((16, 16, 16), dtype=np.float32)
    elif key.endswith('.output_b'):
      arr = np.ones((16,), dtype=np.float32)
    elif key.endswith('.bias') or 'layer_norm' in key or key.endswith('.0.weight'):
      arr = np.ones((16,), dtype=np.float32)
    else:
      arr = np.ones((16, 16), dtype=np.float32)
    self._cache[key] = arr
    return arr

  def items(self):
    return [
        ('diffusion_module.diffusion_conditioning.fourier_embedding.weight', np.ones((8,), dtype=np.float32)),
        ('diffusion_module.diffusion_conditioning.fourier_embedding.bias', np.zeros((8,), dtype=np.float32)),
    ]


def test_map_intellifold2_to_af3_diffusion_atom_embed():
  sd = _FakeStateDict()
  params = intellifold2.map_intellifold2_to_af3(sd)
  diff_scope = 'diffuser/~/diffusion_head/diffusion_embed_ref_pos'
  evo_scope = 'diffuser/evoformer_conditioning_embed_ref_pos'
  assert diff_scope in params
  assert evo_scope in params
  np.testing.assert_array_equal(
      params[diff_scope]['weights'],
      C.t(sd['diffusion_module.atom_attention_encoder.linear_ref_pos.weight']),
  )
  np.testing.assert_array_equal(
      params[evo_scope]['weights'],
      C.t(sd['backbone_trunk.input_embedder.atom_attention_encoder.linear_ref_pos.weight']),
  )


def test_converters_registry_contains_is_lazy():
  reg = converters._Converters()
  # Use a key whose submodule has not been loaded in this fresh test process.
  probe_key = 'boltz2'
  probe_mod = 'converters.boltz2'
  was_loaded = probe_mod in sys.modules
  if was_loaded:
    saved = sys.modules.pop(probe_mod)
  try:
    assert probe_key in reg
    assert 'not_a_real_converter' not in reg
    assert probe_mod not in sys.modules
  finally:
    if was_loaded:
      sys.modules[probe_mod] = saved


def test_converters_registry_get_items_values():
  reg = converters._Converters()
  sentinel = object()
  assert reg.get('not_a_real_converter', sentinel) is sentinel
  assert reg.get('not_a_real_converter') is None

  fn = reg.get('boltz2')
  assert callable(fn)
  assert fn is reg['boltz2']

  # Verify items() and values() stay ordered with keys() even after prior single-key lookups.
  keys = list(reg.keys())
  assert len(reg) == len(converters._ENTRY_POINTS)
  assert list(reg) == keys == list(converters._ENTRY_POINTS)
  items_list = list(reg.items())
  values_list = list(reg.values())
  assert [k for k, _ in items_list] == keys
  assert list(zip(keys, values_list)) == items_list
  assert all(callable(v) for v in values_list)

  # Verify items() and values() on fresh instances also expose every registered converter.
  fresh = converters._Converters()
  items = dict(fresh.items())
  assert list(items.keys()) == list(converters._ENTRY_POINTS.keys())
  assert all(callable(v) for v in items.values())

  fresh2 = converters._Converters()
  values = list(fresh2.values())
  assert len(values) == len(converters._ENTRY_POINTS)
  assert all(callable(v) for v in values)
