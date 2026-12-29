"""Exercise the real staged Model dispatch without running neural layers."""
from types import SimpleNamespace
from unittest import mock

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alphafold3.model import model


@pytest.fixture
def stages(monkeypatch):
  config = model.Model.Config(num_recycles=5)
  config.evoformer.pair_channel = config.evoformer.seq_channel = 1
  batch = SimpleNamespace(num_res=1)
  target = jnp.full((1, 1), 7., dtype=jnp.float32)
  carry = {'pair': jnp.full((1, 1, 1), 17.),
           'single': jnp.full((1, 1), 23.), 'target_feat': target,
           'extra': jnp.asarray(31.)}
  target_embedding = mock.Mock(return_value=target)
  trunk = mock.Mock(side_effect=lambda **kw: {
      **kw['prev'], 'pair': kw['prev']['pair'] + 1,
      'single': kw['prev']['single'] + 1})
  distogram = mock.Mock(return_value={})
  sample = mock.Mock(return_value={'init': jnp.asarray(1.)})
  loop = mock.Mock(wraps=hk.fori_loop)
  monkeypatch.setattr(model.feat_batch.Batch, 'from_data_dict', lambda _: batch)
  monkeypatch.setattr(model, 'create_target_feat_embedding', target_embedding)
  monkeypatch.setattr(model.evoformer_network, 'Evoformer',
                      lambda *args: trunk)
  trunk.config = config.evoformer
  monkeypatch.setattr(model.distogram_head, 'DistogramHead',
                      lambda *args: distogram)
  monkeypatch.setattr(model.Model, '_sample_diffusion', sample)
  monkeypatch.setattr(hk, 'fori_loop', loop)

  def run(stage, supplied=None, *, init=False, state=None, structure=True):
    forward = hk.transform(lambda: model.Model(config)(
        {}, key=jax.random.PRNGKey(0), stage=stage,
        recycle_carry=supplied, diffusion_state=state, structure=structure))
    return forward.init(None) if init else forward.apply({}, None)

  return SimpleNamespace(run=run, carry=carry, target=target, trunk=trunk,
                         target_embedding=target_embedding, distogram=distogram,
                         sample=sample, loop=loop)


@pytest.mark.parametrize('init', [False, True])
def test_diff_cond_reuses_supplied_carry(stages, init):
  stages.run('diff_cond', stages.carry, init=init)
  stages.trunk.assert_not_called()
  stages.loop.assert_not_called()
  stages.target_embedding.assert_not_called()
  stages.sample.assert_called_once()
  received = stages.sample.call_args.args[1]
  assert received.keys() == stages.carry.keys()
  for name, value in stages.carry.items():
    assert received[name] is value
  assert stages.distogram.call_args.args[1] is received


@pytest.mark.parametrize('stage', ['diff_cond', 'all'])
@pytest.mark.parametrize('init, passes', [(False, 6), (True, 1)])
def test_without_carry_still_computes_trunk(stages, stage, init, passes):
  stages.run(stage, init=init, structure=stage == 'diff_cond')
  stages.target_embedding.assert_called_once()
  assert stages.trunk.called
  if init:
    stages.loop.assert_not_called()
  else:
    assert stages.loop.call_args.args[:2] == (0, passes)
  received = stages.distogram.call_args.args[1]
  for name in ('single', 'pair'):
    np.testing.assert_array_equal(received[name], passes)
  if stage == 'diff_cond':
    assert stages.sample.call_args.args[1] is received
  else:
    stages.sample.assert_not_called()


def test_all_still_recycles_with_supplied_carry(stages):
  stages.run('all', stages.carry, structure=False)
  assert stages.loop.call_args.args[:2] == (0, 6)
  for name in ('single', 'pair'):
    np.testing.assert_array_equal(stages.distogram.call_args.args[1][name], 6)


def test_denoise_keeps_early_carry_bypass(stages):
  state = (jnp.asarray(1.), jnp.asarray(2.))
  stages.run('denoise', stages.carry, state=state)
  stages.target_embedding.assert_not_called()
  stages.trunk.assert_not_called()
  stages.loop.assert_not_called()
  stages.distogram.assert_not_called()
  assert stages.sample.call_args.args[1] is stages.carry
  assert stages.sample.call_args.kwargs['diffusion_state'] is state


@pytest.mark.parametrize('stage', ['heads', 'score'])
def test_heads_and_score_still_require_carry(stages, stage):
  with pytest.raises(ValueError, match="needs the trunk's embeddings"):
    stages.run(stage)
  stages.trunk.assert_not_called()
  stages.sample.assert_not_called()


def test_esmfold2_parcae_initializes_pair_pre_coda_with_truncated_normal(monkeypatch):
  from alphafold3.model import model_registry

  config = model_registry.get('esmfold2_fast').configure(model.Model.Config(num_recycles=1))
  num_res = 8
  pair_channel = config.evoformer.pair_channel
  batch = SimpleNamespace(num_res=num_res)
  target = jnp.zeros((num_res, config.evoformer.seq_channel), dtype=jnp.float32)

  def fake_trunk(**kw):
    z = kw['prev']['pair_pre_coda'] + jax.random.normal(kw['key'], kw['prev']['pair_pre_coda'].shape) * 1e-3
    return {**kw['prev'], 'pair': z, 'pair_pre_coda': z, 'single': kw['prev']['single']}

  trunk = mock.Mock(side_effect=fake_trunk)
  trunk.config = config.evoformer
  monkeypatch.setattr(model.feat_batch.Batch, 'from_data_dict', lambda _: batch)
  monkeypatch.setattr(model, 'create_target_feat_embedding', lambda **_: target)
  monkeypatch.setattr(model.evoformer_network, 'Evoformer', lambda *_: trunk)
  distogram_inputs = []
  monkeypatch.setattr(
      model.distogram_head,
      'DistogramHead',
      lambda *_: (lambda b, emb, **kw: distogram_inputs.append(emb) or {'contact_probs': jnp.zeros((num_res, num_res))}),
  )

  def run(stage, *, seed=0, batch_dict=None, carry=None, key=None):
    k = jax.random.PRNGKey(seed) if key is None else key
    forward = hk.transform(lambda: model.Model(config)(
        {} if batch_dict is None else batch_dict,
        key=k, stage=stage, recycle_carry=carry, structure=False))
    return forward.apply({}, None)

  emb0, key0 = run('embed', seed=0)
  emb1, _ = run('embed', seed=1)
  p0 = np.asarray(emb0['pair_pre_coda'])
  p1 = np.asarray(emb1['pair_pre_coda'])
  std = np.sqrt(2.0 / (5.0 * pair_channel))

  assert p0.shape == (num_res, num_res, pair_channel)
  assert p0.dtype == np.float32
  assert not np.allclose(p0, 0.0)
  assert not np.allclose(p0, p1)
  assert np.max(np.abs(p0)) <= 3.0 * std + 1e-6
  # Standard normal truncated to [-3, 3] has std ~ 0.9866 * std.
  assert abs(float(np.std(p0)) - std) < 0.1 * std

  # Explicit pair_state0 injection (used by deterministic parity harnesses) must still override.
  zero_override = np.zeros((num_res, num_res, pair_channel), dtype=np.float32)
  emb_inj, _ = run('embed', seed=0, batch_dict={'inject/pair_state0': zero_override})
  np.testing.assert_array_equal(np.asarray(emb_inj['pair_pre_coda']), zero_override)

  # Staged embed + 2x trunk must match fused stage='all' identically (same RNG stream).
  carry, k = emb0, key0
  for _ in range(2):
    carry, k, _ = run('trunk', carry=carry, key=k)
  run('all', seed=0)
  np.testing.assert_allclose(np.asarray(carry['pair']), np.asarray(distogram_inputs[-1]['pair']), rtol=0, atol=1e-6)


def test_chai1_staged_fold_preserves_target_feat_structure(monkeypatch):
  """Chai-1 staged_fold must feed target_feat_structure to diffusion and trunk target_feat to confidence."""
  from alphafold3.model import model_registry, staged
  from alphafold3.model.components import haiku_modules as hm

  config = model_registry.get('chai1').configure(model.Model.Config(num_recycles=1))
  config.evoformer.pair_channel = 4
  config.evoformer.seq_channel = 4
  config.heads.diffusion.eval.num_samples = 1
  config.heads.diffusion.eval.steps = 2
  num_res = 3
  max_atoms = 2

  batch = SimpleNamespace(
      num_res=num_res,
      token_features=SimpleNamespace(
          mask=jnp.ones((num_res,), jnp.float32),
          asym_id=jnp.ones((num_res,), jnp.int32),
          output_asym_id=jnp.ones((num_res,), jnp.int32),
      ),
      predicted_structure_info=SimpleNamespace(
          atom_mask=jnp.ones((num_res, max_atoms), jnp.float32),
      ),
      pseudo_beta_info=SimpleNamespace(
          token_atoms_to_pseudo_beta=None,
      ),
      ref_structure=SimpleNamespace(atom_name_chars=None),
      declared_bonds=None,
  )
  raw_in = jnp.arange(num_res * 4, dtype=jnp.float32).reshape(num_res, 4) + 1.0

  def fake_target_feat_embedding(**kw):
    del kw
    s_trunk = hm.Linear(4, use_bias=False, name='chai1_single_proj_in_trunk')(raw_in)
    s_struct = hm.Linear(4, use_bias=False, name='chai1_single_proj_in_structure')(raw_in)
    return s_trunk, s_struct

  def fake_trunk(**kw):
    return {
        'pair': kw['prev']['pair'] + 1.0,
        'single': kw['prev']['single'] + kw['target_feat'],
        'target_feat': kw['target_feat'],
        'pair_init': kw['prev']['pair_init'] + 0.5,
        'recycle_first': jnp.zeros((), jnp.float32),
    }

  def fake_structure_pair(self, token_features, restraints):
    del self, token_features, restraints
    return jnp.full((num_res, num_res, 4), 2.5, dtype=jnp.float32)

  recorded = {'diff_cond_tf': [], 'denoise_tf': [], 'conf_tf': []}

  def fake_sample_diffusion(self, diff_batch, embeddings, *, sample_config, diffusion_state=None):
    del diff_batch
    tf = embeddings['target_feat']
    pair_init = embeddings['pair_init']
    levels = jnp.array([2.0, 1.0, 0.5], dtype=jnp.float32)
    init_pos = jnp.zeros((1, num_res, max_atoms, 3), dtype=jnp.float32)

    def one_step(pos, sigma):
      delta = tf[:, None, :3] * sigma + pair_init.mean(axis=(0, 1))[:3]
      return pos + delta[None, :, :, :]

    if sample_config.stepwise and diffusion_state is None:
      if not isinstance(tf, jax.core.Tracer):
        recorded['diff_cond_tf'].append(np.asarray(tf))
      return {
          'pair_cond': jnp.zeros((num_res, num_res, 4), dtype=jnp.float32),
          'atom_cond': {'a': jnp.zeros((num_res, 4), dtype=jnp.float32)},
          'init': (jax.random.PRNGKey(0), init_pos),
          'noise_levels': levels,
      }
    if diffusion_state is not None:
      if not isinstance(tf, jax.core.Tracer):
        recorded['denoise_tf'].append(np.asarray(tf))
      (step_key, pos), noise_level = diffusion_state[:2]
      sigma = noise_level[0]
      if jnp.ndim(sigma) == 0:
        pos = one_step(pos, sigma)
        return {'carry': (step_key, pos), 'atom_positions': pos, 'denoised': pos}
      frames = []
      for idx in range(sigma.shape[0]):
        pos = one_step(pos, sigma[idx])
        frames.append(pos)
      stacked = jnp.stack(frames, axis=0)
      return {'carry': (step_key, pos), 'atom_positions': stacked, 'denoised': stacked}

    pos = init_pos
    for idx in range(1, levels.shape[0]):
      pos = one_step(pos, levels[idx])
    return {
        'atom_positions': pos,
        'mask': jnp.ones((1, num_res, max_atoms), jnp.float32),
    }

  def fake_confidence_head(self, *, dense_atom_positions, embeddings, **kw):
    del self, kw
    if not isinstance(embeddings['target_feat'], jax.core.Tracer):
      recorded['conf_tf'].append(np.asarray(embeddings['target_feat']))
    return {
        'atom_plddts': jnp.full(dense_atom_positions.shape[:2], embeddings['target_feat'].mean()),
    }

  trunk = mock.Mock(side_effect=fake_trunk)
  trunk.config = config.evoformer
  monkeypatch.setattr(model.feat_batch.Batch, 'from_data_dict', lambda _: batch)
  monkeypatch.setattr(model, 'create_target_feat_embedding', fake_target_feat_embedding)
  monkeypatch.setattr(model.evoformer_network, 'Evoformer', lambda *_: trunk)
  monkeypatch.setattr(model.evoformer_network, 'chai1_restraints', lambda _: None)
  monkeypatch.setattr(model.evoformer_network, 'token_bond_matrix', lambda *a, **kw: None)
  monkeypatch.setattr(model.evoformer_network, 'token_bond_type_matrix', lambda *a, **kw: None)
  monkeypatch.setattr(model.Chai1StructurePair, '__call__', fake_structure_pair)
  monkeypatch.setattr(
      model.distogram_head,
      'DistogramHead',
      lambda *_: (lambda b, emb, **kw: {'contact_probs': jnp.zeros((num_res, num_res))}),
  )
  monkeypatch.setattr(model.Model, '_sample_diffusion', fake_sample_diffusion)
  monkeypatch.setattr(model.confidence_head.ConfidenceHead, '__call__', fake_confidence_head)

  fwd = hk.transform(lambda: model.Model(config)({}, key=jax.random.PRNGKey(0)))
  params = fwd.init(jax.random.PRNGKey(0))
  struct_key = 'diffuser/chai1_single_proj_in_structure'
  assert struct_key in params

  def run_pair(p):
    recorded['diff_cond_tf'].clear()
    recorded['denoise_tf'].clear()
    recorded['conf_tf'].clear()
    fused = fwd.apply(p, jax.random.PRNGKey(0))
    st = staged.staged_fold(config, p, jit=False, chunk=1)(jax.random.PRNGKey(0), {})
    return fused, st

  fused_base, staged_base = run_pair(params)
  np.testing.assert_allclose(
      np.asarray(staged_base['diffusion_samples']['atom_positions']),
      np.asarray(fused_base['diffusion_samples']['atom_positions']),
      rtol=1e-6,
      atol=1e-6,
  )

  # Perturbing ONLY chai1_single_proj_in_structure must move staged diffusion identically
  # to fused stage='all', without changing trunk target_feat seen by the confidence head.
  params_perturbed = {
      k: (jax.tree_util.tree_map(lambda x: x + 2.0, v) if k == struct_key else v)
      for k, v in params.items()
  }
  fused_pert, staged_pert = run_pair(params_perturbed)

  fused_delta = float(np.max(np.abs(
      np.asarray(fused_pert['diffusion_samples']['atom_positions'])
      - np.asarray(fused_base['diffusion_samples']['atom_positions'])
  )))
  staged_delta = float(np.max(np.abs(
      np.asarray(staged_pert['diffusion_samples']['atom_positions'])
      - np.asarray(staged_base['diffusion_samples']['atom_positions'])
  )))
  assert fused_delta > 1.0
  assert staged_delta > 1.0
  np.testing.assert_allclose(
      np.asarray(staged_pert['diffusion_samples']['atom_positions']),
      np.asarray(fused_pert['diffusion_samples']['atom_positions']),
      rtol=1e-6,
      atol=1e-6,
  )
  # Confidence head must still receive the unperturbed trunk projection.
  np.testing.assert_allclose(
      np.asarray(staged_pert['atom_plddts']),
      np.asarray(staged_base['atom_plddts']),
      rtol=0,
      atol=1e-6,
  )
  assert len(recorded['diff_cond_tf']) == 1
  assert len(recorded['denoise_tf']) == 2
  # Jitted chunked staged_fold also matches fused stage='all' with perturbed weights.
  staged_jit = staged.staged_fold(config, params_perturbed, jit=True, chunk=2)(
      jax.random.PRNGKey(0), {}
  )
  np.testing.assert_allclose(
      np.asarray(staged_jit['diffusion_samples']['atom_positions']),
      np.asarray(fused_pert['diffusion_samples']['atom_positions']),
      rtol=1e-6,
      atol=1e-6,
  )
  # Direct stage='denoise' with a trunk carry carrying target_feat_structure also uses it.
  carry_emb, key_emb = hk.transform(
      lambda: model.Model(config)({}, key=jax.random.PRNGKey(0), stage='embed')
  ).apply(params_perturbed, jax.random.PRNGKey(0))
  assert 'target_feat_structure' in carry_emb
  carry_tr, key_tr, _ = hk.transform(
      lambda c, k: model.Model(config)({}, key=k, stage='trunk', recycle_carry=c)
  ).apply(params_perturbed, jax.random.PRNGKey(0), carry_emb, key_emb)
  assert 'target_feat_structure' in carry_tr
  recorded['denoise_tf'].clear()
  hk.transform(
      lambda c, k: model.Model(config)(
          {}, key=k, stage='denoise', recycle_carry=c,
          diffusion_state=((jax.random.PRNGKey(0), jnp.zeros((1, num_res, max_atoms, 3))),
                           (jnp.asarray(1.0), jnp.asarray(2.0)),
                           jnp.zeros((num_res, num_res, 4)),
                           {'a': jnp.zeros((num_res, 4))}))
  ).apply(params_perturbed, jax.random.PRNGKey(0), carry_tr, key_tr)
  np.testing.assert_allclose(recorded['denoise_tf'][-1], np.asarray(carry_tr['target_feat_structure']))


def test_non_chai1_staged_does_not_emit_target_feat_structure_or_denoise_carry(stages):
  carry, _ = stages.run('embed')
  assert 'target_feat_structure' not in carry
  out = stages.run('diff_cond', stages.carry)
  assert 'denoise_carry' not in out
