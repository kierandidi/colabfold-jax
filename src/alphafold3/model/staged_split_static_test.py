"""Regression tests for staged_fold atom_cond PyTree splitting and stage_cache."""

import collections
import dataclasses
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alphafold3.jax.geometry import rigid_matrix_vector
from alphafold3.jax.geometry import rotation_matrix
from alphafold3.jax.geometry import vector
from alphafold3.model import model
from alphafold3.model import staged
from alphafold3.model.atom_layout import atom_layout


def _install_fake_staged_model(monkeypatch, make_atom_cond, *, on_denoise):
  """Replace model.Model with a minimal staged stub that counts denoise traces."""
  denoise_traces = []

  class FakeModel:

    def __init__(self, config):
      self.config = config

    def __call__(
        self,
        batch,
        *,
        key=None,
        use_dropout=False,
        recycle_carry=None,
        stage='all',
        diffusion_state=None,
    ):
      if stage == 'embed':
        return {'s': batch['x']}, jax.random.PRNGKey(0)
      if stage == 'trunk':
        return recycle_carry, key, jnp.zeros((1, 1), dtype=jnp.float32)
      if stage == 'diff_cond':
        init_pos = jnp.zeros((1, 1, 1, 3), dtype=jnp.float32)
        return {
            'init': (jax.random.PRNGKey(1), init_pos),
            'noise_levels': jnp.linspace(1.0, 0.1, 2, dtype=jnp.float32),
            'pair_cond': jnp.zeros((1, 1, 1), dtype=jnp.float32),
            'atom_cond': make_atom_cond(batch),
        }
      if stage == 'denoise':
        denoise_traces.append(1)
        dcarry, _noise_level, _pair_cond, atom_cond = diffusion_state
        val = on_denoise(atom_cond)
        new_pos = jnp.broadcast_to(
            jnp.asarray(val, dtype=jnp.float32), dcarry[1].shape
        )
        return {
            'carry': (dcarry[0], new_pos),
            'atom_positions': new_pos,
            'denoised': new_pos,
        }
      if stage == 'score':
        return {'pos': diffusion_state[0]}
      raise AssertionError(f'Unexpected stage: {stage}')

  config = SimpleNamespace(
      num_recycles=0,
      global_config=SimpleNamespace(model='af3'),
      heads=SimpleNamespace(
          diffusion=SimpleNamespace(eval=SimpleNamespace(stepwise=False))
      ),
  )
  monkeypatch.setattr(model, 'Model', FakeModel)
  monkeypatch.setattr(model, 'num_trunk_passes', lambda *_: 1)
  return config, denoise_traces


def test_nested_dict_atom_cond_crosses_jit_and_reuses_cache(monkeypatch):
  """Nested dicts (e.g. BioEmu2 layers16) and tuples cross jit without baking fold 1."""
  config, traces = _install_fake_staged_model(
      monkeypatch,
      make_atom_cond=lambda batch: {
          'q0': batch['x'],
          'biases': (batch['x'] * 3.0, batch['x'] * 4.0),
          'layers16': {
              '0/atom_block/weight': batch['x'].astype(jnp.bfloat16) * 5.0,
              '0/token_block/weight': batch['x'].astype(jnp.bfloat16) * 6.0,
          },
      },
      on_denoise=lambda ac: (
          ac['q0'].sum()
          + ac['biases'][0].sum()
          + ac['layers16']['0/atom_block/weight'].astype(jnp.float32).sum()
          + ac['layers16']['0/token_block/weight'].astype(jnp.float32).sum()
      ),
  )
  run = staged.staged_fold(config, {}, jit=True, chunk=1)
  rng = jax.random.PRNGKey(0)
  out1 = run(rng, {'x': jnp.array([1.0, 2.0], dtype=jnp.float32)})
  out2 = run(rng, {'x': jnp.array([10.0, 20.0], dtype=jnp.float32)})
  assert len(traces) == 1
  np.testing.assert_allclose(out1['pos'], 45.0, rtol=1e-2)
  np.testing.assert_allclose(out2['pos'], 450.0, rtol=1e-2)


def test_atom_cross_attention_pytree_rope_and_bool_flags(monkeypatch):
  """GatherInfo PyTrees, (cos, sin) rope pairs, None, and 0-d bool flags work."""
  gather = atom_layout.GatherInfo(
      gather_idxs=jnp.array([[0, 1]], dtype=jnp.int32),
      gather_mask=jnp.array([[True, False]], dtype=jnp.bool_),
      input_shape=jnp.array([2, 2], dtype=jnp.int32),
  )

  def make_atom_cond(batch):
    return {
        'queries_single_cond': batch['x'],
        'queries_to_keys': gather,
        'rope_q': (batch['x'] * 2.0, batch['x'] * 3.0),
        'rope_k': None,
        'swa_rope': batch['use_swa'],
        'chai': False,
        'num_tokens': jnp.array(2, dtype=jnp.int32),
    }

  def on_denoise(ac):
    assert isinstance(ac['queries_to_keys'], atom_layout.GatherInfo)
    assert ac['rope_k'] is None
    assert ac['swa_rope'].shape == ()
    assert ac['swa_rope'].dtype == np.bool_
    scale = 10.0 if ac['swa_rope'] else 1.0
    return (
        scale * ac['queries_single_cond'].sum()
        + ac['rope_q'][0].sum()
        + ac['num_tokens'].astype(jnp.float32)
    )

  config, traces = _install_fake_staged_model(
      monkeypatch, make_atom_cond, on_denoise=on_denoise
  )
  run = staged.staged_fold(config, {}, jit=True, chunk=1)
  rng = jax.random.PRNGKey(0)
  x1 = jnp.array([1.0, 2.0], dtype=jnp.float32)
  x2 = jnp.array([3.0, 4.0], dtype=jnp.float32)

  o1 = run(rng, {'x': x1, 'use_swa': jnp.array(False)})
  o2 = run(rng, {'x': x2, 'use_swa': jnp.array(False)})
  assert len(traces) == 1
  np.testing.assert_allclose(o1['pos'], 11.0)
  np.testing.assert_allclose(o2['pos'], 23.0)

  o3 = run(rng, {'x': x2, 'use_swa': jnp.array(True)})
  assert len(traces) == 2
  np.testing.assert_allclose(o3['pos'], 86.0)


def test_registered_pytrees_and_non_dict_atom_cond_roundtrip(monkeypatch):
  """Vec3Array, Rot3Array, Rigid3Array, NamedTuple, OrderedDict, and non-dict trees work."""
  vec = vector.Vec3Array(jnp.ones((2,)), jnp.ones((2,)) * 2, jnp.ones((2,)) * 3)
  rot = rotation_matrix.Rot3Array.identity((2,))
  rigid = rigid_matrix_vector.Rigid3Array.identity((2,))
  nt_cls = collections.namedtuple('NT', ['a', 'b'])

  @jax.tree_util.register_dataclass
  @dataclasses.dataclass(frozen=True)
  class StaticBox:
    arr: jax.Array
    meta: object = dataclasses.field(metadata={'static': True})

  tree = {
      'v': vec,
      'r': rot,
      'rv': rigid,
      'nt': nt_cls(jnp.ones((1,)), 'tag'),
      'od': collections.OrderedDict([('b', jnp.ones((1,))), ('a', 7)]),
      'box': StaticBox(jnp.ones((1,)), ('k', 3, frozenset({1, 2}))),
  }
  dyn, treedef, static_tpl, ckey1 = staged._split_atom_cond(tree)
  rebuilt = staged._unsplit_atom_cond(treedef, static_tpl, dyn)
  assert isinstance(rebuilt['v'], vector.Vec3Array)
  assert isinstance(rebuilt['r'], rotation_matrix.Rot3Array)
  assert isinstance(rebuilt['rv'], rigid_matrix_vector.Rigid3Array)
  assert isinstance(rebuilt['nt'], nt_cls) and rebuilt['nt'].b == 'tag'
  assert list(rebuilt['od'].keys()) == ['b', 'a']
  assert isinstance(rebuilt['box'], StaticBox) and rebuilt['box'].meta == (
      'k',
      3,
      frozenset({1, 2}),
  )
  assert ckey1 == staged._split_atom_cond(tree)[3]

  # Non-dict tuple atom_cond also works end-to-end through staged_fold.
  config, traces = _install_fake_staged_model(
      monkeypatch,
      make_atom_cond=lambda batch: (batch['x'], (jnp.array(True), jnp.array(2))),
      on_denoise=lambda ac: ac[0].sum() * (2.0 if ac[1][0] else 1.0) + ac[1][1],
  )
  run = staged.staged_fold(config, {}, jit=True, chunk=1)
  rng = jax.random.PRNGKey(0)
  out1 = run(rng, {'x': jnp.array([1.0, 2.0], dtype=jnp.float32)})
  out2 = run(rng, {'x': jnp.array([3.0, 4.0], dtype=jnp.float32)})
  assert len(traces) == 1
  np.testing.assert_allclose(out1['pos'], 8.0)
  np.testing.assert_allclose(out2['pos'], 16.0)


def test_stage_cache_key_distinguishes_types_and_static_values(monkeypatch):
  """Cache keys distinguish scalar/NumPy types, -0.0/+0.0, nested static values, and fail closed."""
  _, _, static_tpl, k_true = staged._split_atom_cond({'v': True})
  _, _, static_np, k_np_true = staged._split_atom_cond({'v': jnp.array(True)})
  _, _, _, k_one = staged._split_atom_cond({'v': 1})
  _, _, _, k_one_f = staged._split_atom_cond({'v': 1.0})
  _, _, _, k_one_np = staged._split_atom_cond({'v': np.float64(1.0)})
  _, _, _, k_c_py = staged._split_atom_cond({'v': 1.0 + 2.0j})
  _, _, _, k_c_np = staged._split_atom_cond({'v': np.complex128(1.0 + 2.0j)})
  assert len({k_true, k_np_true, k_one, k_one_f, k_one_np, k_c_py, k_c_np}) == 7
  # 0-d bool JAX arrays are detached to host np.bool_ so static_template retains no device arrays.
  assert not any(isinstance(x, jax.Array) for x in static_np)
  assert isinstance(static_np[0], np.bool_)
  assert isinstance(static_tpl[0], bool)

  _, _, _, k_p0 = staged._split_atom_cond({'v': 0.0})
  _, _, _, k_m0 = staged._split_atom_cond({'v': -0.0})
  assert k_p0 != k_m0

  _, _, _, k_nan1 = staged._split_atom_cond({'v': float('nan')})
  _, _, _, k_nan2 = staged._split_atom_cond({'v': float('nan')})
  assert k_nan1 == k_nan2

  # frozenset and custom hashable static leaves produce order-independent canonical keys.
  class SameRepr:
    def __init__(self, tag):
      self.tag = tag
    def __hash__(self):
      return 42
    def __eq__(self, other):
      return isinstance(other, SameRepr) and self.tag == other.tag
    def __repr__(self):
      return 'SameRepr'

  a, b = SameRepr('a'), SameRepr('b')
  assert (
      staged._split_atom_cond({'s': frozenset([a, b])})[3]
      == staged._split_atom_cond({'s': frozenset([b, a])})[3]
  )
  assert (
      staged._split_atom_cond({'s': frozenset({(1, 0.0)})})[3]
      != staged._split_atom_cond({'s': frozenset({(True, -0.0)})})[3]
  )

  # Plain dict key order does not split cache; OrderedDict key order does.
  assert (
      staged._split_atom_cond({'a': jnp.ones(1), 'b': True})[3]
      == staged._split_atom_cond({'b': True, 'a': jnp.ones(1)})[3]
  )
  assert (
      staged._split_atom_cond(
          collections.OrderedDict([('a', jnp.ones(1)), ('b', 2)])
      )[3]
      != staged._split_atom_cond(
          collections.OrderedDict([('b', 2), ('a', jnp.ones(1))])
      )[3]
  )

  # Numeric and >=1D bool NumPy arrays are dynamic leaves.
  dyn, td, tpl, _ = staged._split_atom_cond({
      'f': np.array([1.0, 2.0], dtype=np.float32),
      'm': np.array([True, False], dtype=np.bool_),
  })
  assert len(dyn) == 2
  with pytest.raises(ValueError, match='Expected 2 dynamic atom_cond leaves'):
    staged._unsplit_atom_cond(td, tpl, dyn[:1])
  with pytest.raises(ValueError, match='Expected 2 dynamic atom_cond leaves'):
    staged._unsplit_atom_cond(td, tpl, dyn + (dyn[0],))

  # Changing a nested static flag triggers a recompile instead of stale cache reuse.
  config, traces = _install_fake_staged_model(
      monkeypatch,
      make_atom_cond=lambda batch: {
          'x': batch['x'],
          'cfg': {'hi': batch['hi']},
      },
      on_denoise=lambda ac: (
          ac['x'].sum() * (10.0 if ac['cfg']['hi'] else 1.0)
      ),
  )
  run = staged.staged_fold(config, {}, jit=True, chunk=1)
  rng = jax.random.PRNGKey(0)
  x = jnp.array([1.0, 2.0], dtype=jnp.float32)
  o_lo = run(rng, {'x': x, 'hi': jnp.array(False)})
  o_hi = run(rng, {'x': x, 'hi': jnp.array(True)})
  assert len(traces) == 2
  np.testing.assert_allclose(o_lo['pos'], 3.0)
  np.testing.assert_allclose(o_hi['pos'], 30.0)

  # Unhashable / mutable / string-object ndarray static leaves fail closed with TypeError.
  class MutableList(list):
    pass

  class MutableDict(dict):
    pass

  for bad in (
      {1, 2},
      MutableList([1, 2]),
      MutableDict(a=1),
      np.array('CA'),
      np.array(['CA', 'CB']),
      np.array(b'CA'),
      np.array(object(), dtype=object),
  ):
    with pytest.raises(TypeError):
      staged._split_atom_cond({'bad': bad})


def test_empty_none_atom_cond_nojit_and_chunked_on_step(monkeypatch):
  """atom_cond=None/{}, jit=False, chunk>1, and on_step steering work cleanly."""
  for empty_ac in (None, {}):
    config, traces = _install_fake_staged_model(
        monkeypatch,
        make_atom_cond=lambda _batch, ac=empty_ac: ac,
        on_denoise=lambda ac: 5.0 if ac is None else 7.0,
    )
    run_jit = staged.staged_fold(config, {}, jit=True, chunk=2)
    seen_steps = []
    out = run_jit(
        jax.random.PRNGKey(0),
        {'x': jnp.array([1.0], dtype=jnp.float32)},
        on_step=lambda i, pos, _sigma: (seen_steps.append(i), pos + 1.0)[1],
    )
    assert len(traces) == 1
    assert seen_steps == [0]
    np.testing.assert_allclose(out['pos'], 6.0 if empty_ac is None else 8.0)

    out_chunk = run_jit(
        jax.random.PRNGKey(0), {'x': jnp.array([1.0], dtype=jnp.float32)}
    )
    assert len(traces) == 1
    np.testing.assert_allclose(out_chunk['pos'], 5.0 if empty_ac is None else 7.0)

    run_eager = staged.staged_fold(config, {}, jit=False, chunk=1)
    out_e = run_eager(
        jax.random.PRNGKey(0), {'x': jnp.array([1.0], dtype=jnp.float32)}
    )
    np.testing.assert_allclose(out_e['pos'], 5.0 if empty_ac is None else 7.0)
