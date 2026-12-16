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

"""Tests for GLU selection, triangle multiplication's channel-blocked path, and the outer product mean."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from alphafold3.model import model_config
from alphafold3.model.components import mapping
from alphafold3.model.network import diffusion_transformer
from alphafold3.model.network import modules
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np


def get_padded_array(rng_key, shape, padding_mask, dtype, zeros, pad_fill=1e7):
  if zeros:
    array = jnp.zeros(shape, dtype)
  else:
    array = jax.random.uniform(rng_key, shape, dtype=dtype)

  pad_values = jax.lax.full_like(array, pad_fill)

  return jnp.where(padding_mask, pad_values, array)


def make_pad_mask(shape, padding):

  assert len(padding) == len(shape)
  shape_without_padding = tuple(
      (shape_dim - pad_dim) for shape_dim, pad_dim in zip(shape, padding)
  )
  mask = jnp.zeros(shape_without_padding, dtype=jnp.bool_)
  pad_config = tuple((0, pad_dim, 0) for pad_dim in padding)
  return jax.lax.pad(mask, True, pad_config)


class OuterProductMeanTest(parameterized.TestCase):

  def test_zero_init(self):
    num_output_channel = 5
    num_msa = 12
    num_res = 13
    num_channel = 4

    act_shape = (num_msa, num_res, num_channel)

    def apply_opm(act, mask):
      module = modules.OuterProductMean(
          modules.OuterProductMean.Config(chunk_size=4, num_outer_channel=4),
          global_config=model_config.GlobalConfig(final_init='zeros'),
          num_output_channel=num_output_channel,
          name='outer_product_mean',
      )
      return module(act, mask)

    act = jax.random.normal(
        jax.random.PRNGKey(42), act_shape, dtype=jnp.float32
    )

    mask = jnp.ones(act_shape[:-1], dtype=jnp.float32)

    init_fn, apply_fn = hk.transform(apply_opm)

    params = init_fn(jax.random.PRNGKey(428), act, mask)

    out = np.asarray(apply_fn(params, jax.random.PRNGKey(42), act, mask))

    np.testing.assert_equal(out, 0.0, 'Zero init should produce zero outputs')

  def test_padding(self):
    num_output_channel = 5
    num_msa = 12
    num_res = 13
    num_channel = 4

    pad_msa = 4
    pad_res = 5

    act_shape = (num_msa, num_res, num_channel)

    def apply_opm(act, mask):
      module = modules.OuterProductMean(
          modules.OuterProductMean.Config(chunk_size=4, num_outer_channel=4),
          global_config=model_config.GlobalConfig(final_init='linear'),
          num_output_channel=num_output_channel,
          name='outer_product_mean',
      )
      return module(act, mask)

    pad_bool_mask = make_pad_mask(act_shape[:-1], (pad_msa, pad_res))

    mask = pad_bool_mask.astype(jnp.float32)

    padded_array = get_padded_array(
        jax.random.PRNGKey(42),
        act_shape,
        pad_bool_mask[:, :, None],
        dtype=jnp.float32,
        zeros=False,
    )

    init_fn, apply_fn = hk.transform(apply_opm)

    params = init_fn(jax.random.PRNGKey(428), padded_array, mask)

    padded_out = np.asarray(
        apply_fn(params, jax.random.PRNGKey(42), padded_array, mask)
    )[:-pad_res, :-pad_res]

    unpadded_array = padded_array[:-pad_msa, :-pad_res]
    unpadded_mask = mask[:-pad_msa, :-pad_res]
    unpadded_out = np.asarray(
        apply_fn(params, jax.random.PRNGKey(42), unpadded_array, unpadded_mask)
    )

    np.testing.assert_array_almost_equal(padded_out, unpadded_out)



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


class PairTransitionChunkTest(parameterized.TestCase):

  @parameterized.product(channels=(128, 384, 448), expansion=(2, 4))
  def test_large_model_chunks_match_full_transition(self, channels, expansion):
    gc = model_config.GlobalConfig(final_init='linear')
    shard = modules.get_shard_size(2048, gc.pair_transition_shard_spec)
    shapes = []

    def forward(x, chunk):
      block = modules.TransitionBlock(modules.TransitionBlock.Config(
          use_glu_kernel=False, num_intermediate_factor=expansion), gc, name='transition')
      def apply(slab):
        shapes.append(slab.shape)
        return block(slab)
      return mapping.sharded_apply(apply, chunk)(x)

    run = hk.transform(forward)
    x = jax.random.normal(jax.random.PRNGKey(0), (131, 7, channels))
    params = run.init(jax.random.PRNGKey(1), x, None)
    with jax.default_matmul_precision('highest'):
      expected = run.apply(params, None, x, None)
      shapes.clear()
      actual = run.apply(params, None, x, shard)
    self.assertLessEqual(max(shape[0] for shape in shapes), 128)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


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
