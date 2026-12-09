"""Tests for GLU selection and triangle multiplication's channel-blocked path."""

from unittest import mock

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from absl.testing import absltest
from absl.testing import parameterized
from alphafold3.model import model_config
from alphafold3.model.network import diffusion_transformer
from alphafold3.model.network import modules


class BlockedTriangleMultiplicationTest(parameterized.TestCase):
  """Blocking by channels must keep the parameter names and the output of the stock path."""

  def _run(self, equation, blocked):
    old = modules.TRIMUL_BLOCK_BYTES
    modules.TRIMUL_BLOCK_BYTES = 0 if blocked else 2 ** 62
    try:
      cfg = modules.TriangleMultiplication.Config(
          equation=equation, use_glu_kernel=False, channel_block=16)
      gc = model_config.GlobalConfig()
      f = hk.transform(lambda x, m: modules.TriangleMultiplication(cfg, gc, name='tm')(x, m))
      x = jax.random.normal(jax.random.PRNGKey(0), (40, 40, 64))
      m = (jax.random.uniform(jax.random.PRNGKey(1), (40, 40)) > 0.1).astype(jnp.float32)
      params = f.init(jax.random.PRNGKey(2), x, m)
      params = jax.tree.map(
          lambda p: jax.random.normal(jax.random.PRNGKey(3), p.shape, p.dtype) * 0.2, params)
      with jax.default_matmul_precision('highest'):
        return jax.tree.map(jnp.shape, params), np.asarray(f.apply(params, None, x, m))
    finally:
      modules.TRIMUL_BLOCK_BYTES = old

  @parameterized.parameters('ikc,jkc->ijc', 'kjc,kic->ijc')
  def test_matches_stock(self, equation):
    stock_params, stock = self._run(equation, blocked=False)
    blocked_params, blocked = self._run(equation, blocked=True)
    self.assertEqual(stock_params, blocked_params)
    np.testing.assert_allclose(blocked, stock, rtol=1e-5, atol=1e-5)


class GluKernelSelectionTest(parameterized.TestCase):

  @parameterized.product(
      site=('transition', 'triangle', 'diffusion'),
      kernel=('auto', 'tokamax', 'pallas', 'volta', 'xla'))
  def test_tokamax_implementation(self, site, kernel):
    gc = model_config.GlobalConfig(glu_kernel=kernel, final_init='linear')

    def forward(x):
      if site == 'transition':
        return modules.TransitionBlock(modules.TransitionBlock.Config(), gc, name='t')(x)
      if site == 'diffusion':
        return diffusion_transformer.transition_block(x, 2, gc)
      # Exercise the Tokamax fallback directly, without optional custom kernels.
      config = modules.TriangleMultiplication.Config(equation='ikc,jkc->ijc')
      triangle = modules.TriangleMultiplication(config, gc, name='t')
      return triangle._einsum(x, jnp.ones((1, 4, 4)), 8, 'cik,cjk->cij')

    run = hk.transform(forward)
    x = jax.random.normal(jax.random.PRNGKey(0), (4, 4, 8) if site == 'triangle' else (4, 8))
    original = modules.tokamax.gated_linear_unit
    implementations = []

    def on_cpu(*args, **kwargs):
      implementations.append(kwargs.pop('implementation', None))
      return original(*args, **kwargs, implementation='xla')

    with mock.patch.object(modules.tokamax, 'gated_linear_unit', side_effect=on_cpu):
      params = run.init(jax.random.PRNGKey(1), x)
      result = run.apply(params, None, x)
    self.assertEqual(implementations, ['xla' if kernel == 'xla' else None] * 2)
    self.assertTrue(np.isfinite(result).all())

  @parameterized.parameters('auto', 'tokamax', 'pallas', 'volta', 'xla')
  def test_fused_transition_declined_only_for_xla(self, kernel):
    gc = model_config.GlobalConfig(glu_kernel=kernel, final_init='linear')
    fused = object()
    with mock.patch.object(modules, 'GLU_TRANSITION', lambda *a: fused):
      got = modules.TransitionBlock.glu_kernel(modules.TransitionBlock.Config(), jnp.bfloat16, 8, gc)
    self.assertIs(got, None if kernel == 'xla' else fused)


if __name__ == '__main__':
  absltest.main()
