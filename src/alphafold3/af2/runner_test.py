"""Check the relative position features actually seen by the AF2 projection."""

import haiku as hk
import jax.numpy as jnp
import numpy as np
import pytest

from alphafold3.af2 import runner
from alphafold3.af2.model import modules


@pytest.mark.parametrize('use_templates', [False, True])
@pytest.mark.parametrize('model_type', ['alphafold2_ptm', 'alphafold2_multimer_v3'])
def test_chain_breaks_and_crops(model_type, use_templates):
  model = runner.AF2Runner(
      model_type=model_type, use_templates=use_templates,
      use_bfloat16=False, model_params=[{}]).cfg.model
  # One internal crop, a second copy with restarted numbering, and another entity.
  batch = {
      'residue_index': jnp.array([1, 2, 22, 1, 2, 22, 1]),
      'asym_id': jnp.array([1, 1, 1, 2, 2, 2, 3]),
      'entity_id': jnp.array([1, 1, 1, 1, 1, 1, 2]),
      'sym_id': jnp.array([1, 1, 1, 2, 2, 2, 1]),
  }

  def relative_encoding():
    trunk = modules.EmbeddingsAndEvoformer(
        model.embeddings_and_evoformer, model.global_config)
    return trunk._relative_encoding(batch)

  # An identity projection exposes the selected bins without loading weights.
  params = {'evoformer/~_relative_encoding/position_activations': {
      'weights': jnp.eye(73, 128), 'bias': jnp.zeros(128)}}
  projected = hk.transform(relative_encoding).apply(params, None)
  positions = np.asarray(batch['residue_index'])
  chains = np.asarray(batch['asym_id'])
  if model_type == 'alphafold2_ptm':
    # DeepMind's monomer encoding on chains concatenated with a large gap.
    positions = positions + 200 * (chains - 1)
  bins = np.clip(positions[:, None] - positions[None, :] + 32, 0, 64)
  if model_type == 'alphafold2_multimer_v3':
    bins[chains[:, None] != chains[None, :]] = 65
  np.testing.assert_array_equal(projected[..., :66], np.eye(66)[bins])
