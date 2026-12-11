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
