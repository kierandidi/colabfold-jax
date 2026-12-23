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

from absl.testing import absltest
from alphafold3.model import features
from alphafold3.model import model_config
from alphafold3.model.network import modules
from alphafold3.model.network import template_modules
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

NUM_RES = 5
NUM_PAIR_CHANNEL = 3
NUM_TEMPLATES = 2
NUM_DENSE = 24


class TemplateModulesTest(absltest.TestCase):

  @hk.testing.transform_and_run
  def test_finite(self):
    config = template_modules.TemplateEmbedding.Config(
        template_stack=modules.PairFormerIteration.Config(
            num_layer=1,
            pair_attention=modules.GridSelfAttention.Config(
                num_head=2,
            ),
            pair_transition=modules.TransitionBlock.Config(
                num_intermediate_factor=2, use_glu_kernel=False
            ),
            triangle_multiplication_incoming=modules.TriangleMultiplication.Config(
                equation='kjc,kic->ijc', use_glu_kernel=False
            ),
            triangle_multiplication_outgoing=modules.TriangleMultiplication.Config(
                equation='ikc,jkc->ijc', use_glu_kernel=False
            ),
        ),
        dgram_features=template_modules.DistogramFeaturesConfig(
            max_bin=50.75,
            min_bin=3.25,
            num_bins=39,
        ),
        num_channels=8,
    )

    global_config = model_config.GlobalConfig(
        bfloat16='all',
        final_init='linear',
        pair_attention_chunk_size=[(None, 4)],
        pair_transition_shard_spec=[(None, None)],
        flash_attention_implementation='xla',
    )
    template_module = template_modules.TemplateEmbedding(config, global_config)

    keys = jax.random.split(jax.random.PRNGKey(42), 5)
    query_embedding = jax.random.normal(
        keys[0], [NUM_RES, NUM_RES, NUM_PAIR_CHANNEL]
    )

    template_batch = {
        'template_aatype': jax.random.randint(
            keys[2], [NUM_TEMPLATES, NUM_RES], 0, 21
        ),
        'template_atom_positions': jax.random.normal(
            keys[1], [NUM_TEMPLATES, NUM_RES, NUM_DENSE, 3]
        ),
        'template_atom_mask': jnp.ones([NUM_TEMPLATES, NUM_RES, NUM_DENSE]),
    }
    template_batch = features.Templates.from_data_dict(template_batch)

    padding_mask_2d = jnp.ones(shape=[NUM_RES, NUM_RES], dtype=jnp.float32)
    multichain_mask_2d = jnp.ones([NUM_RES, NUM_RES])

    result = template_module(
        query_embedding,
        template_batch,
        padding_mask_2d,
        multichain_mask_2d,
        key=keys[4],
    )
    self.assertTrue(np.isfinite(result).all())

  def test_intellifold2_template_unit_vector_matches_stock_epsilon(self):
    # Two-residue backbone pair with translated coordinates; stock IntelliFold v2.0.4
    # (TemplateFeatures.compute_template_unit_vector) adds eps=1e-6 outside each norm
    # (e1, e2, final uv_norm) and subtracts CA before projecting into residue i's frame.
    pdp = template_modules.protein_data_processing
    aatype = np.array([0, 4], dtype=np.int32)  # ALA, CYS
    pos = np.zeros((2, NUM_DENSE, 3), dtype=np.float32)
    msk = np.zeros((2, NUM_DENSE), dtype=np.float32)
    for r in range(2):
      c_i, ca_i, n_i = pdp.RESTYPE_RIGIDGROUP_DENSE_ATOM_IDX[aatype[r], 0]
      base = np.array([1000.0 + r * 3.8, -500.0 + r * 0.4, 250.0 - r * 0.3], dtype=np.float32)
      pos[r, ca_i] = base
      pos[r, n_i] = base + np.array([-1.45, 0.0, 0.0], dtype=np.float32)
      pos[r, c_i] = base + np.array([0.52, 1.43, 0.0], dtype=np.float32)
      msk[r, [c_i, ca_i, n_i]] = 1.0

    eps = 1e-6
    bb = pdp.RESTYPE_RIGIDGROUP_DENSE_ATOM_IDX[aatype, 0]
    c_pos = pos[np.arange(2), bb[:, 0]]
    ca_pos = pos[np.arange(2), bb[:, 1]]
    n_pos = pos[np.arange(2), bb[:, 2]]
    v1 = c_pos - ca_pos
    v2 = n_pos - ca_pos
    e1 = v1 / (np.linalg.norm(v1, axis=-1, keepdims=True) + eps)
    e2 = v2 - np.sum(v2 * e1, axis=-1, keepdims=True) * e1
    e2 = e2 / (np.linalg.norm(e2, axis=-1, keepdims=True) + eps)
    e3 = np.cross(e1, e2)
    diff = ca_pos[None, :, :] - ca_pos[:, None, :]
    ux = np.sum(e1[:, None, :] * diff, axis=-1)
    uy = np.sum(e2[:, None, :] * diff, axis=-1)
    uz = np.sum(e3[:, None, :] * diff, axis=-1)
    expected = np.stack([ux, uy, uz], axis=-1)
    expected = expected / (np.linalg.norm(expected, axis=-1, keepdims=True) + eps)

    cfg = template_modules.TemplateEmbedding.Config(
        template_stack=modules.PairFormerIteration.Config(
            num_layer=0,
            pair_attention=modules.GridSelfAttention.Config(num_head=1),
            pair_transition=modules.TransitionBlock.Config(
                num_intermediate_factor=2, use_glu_kernel=False
            ),
            triangle_multiplication_incoming=modules.TriangleMultiplication.Config(
                equation='kjc,kic->ijc', use_glu_kernel=False
            ),
            triangle_multiplication_outgoing=modules.TriangleMultiplication.Config(
                equation='ikc,jkc->ijc', use_glu_kernel=False
            ),
        ),
        dgram_features=template_modules.DistogramFeaturesConfig(
            max_bin=50.75, min_bin=3.25, num_bins=39,
        ),
        num_channels=3,
    )
    gc = model_config.GlobalConfig(
        bfloat16='none',
        final_init='linear',
        pair_attention_chunk_size=[(None, 4)],
        pair_transition_shard_spec=[(None, None)],
        flash_attention_implementation='xla',
        model='intellifold2',
    )

    def forward(q, tb, pm, mm):
      return template_modules.SingleTemplateEmbedding(cfg, gc)(
          q, tb, pm, mm, key=jax.random.PRNGKey(0)
      )

    fn = hk.transform(forward)
    tb = features.Templates.from_data_dict({
        'template_aatype': jnp.asarray(aatype),
        'template_atom_positions': jnp.asarray(pos),
        'template_atom_mask': jnp.asarray(msk),
    })
    q = jnp.zeros((2, 2, 3), dtype=jnp.float32)
    pm = jnp.ones((2, 2), dtype=jnp.float32)
    mm = jnp.ones((2, 2), dtype=jnp.float32)
    params = fn.init(jax.random.PRNGKey(0), q, tb, pm, mm)
    zero_params = jax.tree.map(jnp.zeros_like, params)
    for axis, idx in enumerate((4, 5, 6)):
      scope = f'single_template_embedding/template_pair_embedding_{idx}'
      w = np.zeros((3,), dtype=np.float32)
      w[axis] = 1.0
      zero_params[scope]['weights'] = jnp.asarray(w)
    zero_params['single_template_embedding/output_layer_norm']['scale'] = jnp.ones((3,), dtype=jnp.float32)
    out = np.asarray(fn.apply(zero_params, jax.random.PRNGKey(1), q, tb, pm, mm))

    mean = expected.mean(axis=-1, keepdims=True)
    var = ((expected - mean) ** 2).mean(axis=-1, keepdims=True)
    expected_ln = (expected - mean) / np.sqrt(var + 1e-5)
    max_err = float(np.max(np.abs(out - expected_ln)))
    self.assertLess(max_err, 5e-7, f'SingleTemplateEmbedding unit_vector mismatch: {max_err}')


if __name__ == '__main__':
  absltest.main()
