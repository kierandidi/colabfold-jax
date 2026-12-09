"""Language-model features must include non-protein tokens before projection."""
from types import SimpleNamespace

import numpy as np
import pytest

try:
  from alphafold3 import inference
except ImportError:
  import run_alphafold as inference
from alphafold3.common import folding_input
from alphafold3.model import esm
from alphafold3.model.pipeline import model_features


@pytest.mark.parametrize('model', ['esmfold2', 'esmfold2_fast'])
@pytest.mark.parametrize('protein', [False, True])
def test_language_model_projects_the_full_token_grid(monkeypatch, model, protein):
  chains = [folding_input.RnaChain(id='R', sequence='AC', modifications=[])]
  if protein:
    chains.append(folding_input.ProteinChain(id='P', sequence='AS', ptms=[('SEP', 2)]))
  fold_input = folding_input.Input(name='rna', chains=chains, rng_seeds=[1])
  rows = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
  params = {'combine': np.ones(2), 'lm_norm/scale': np.ones(3)}
  calls = []

  def embed(sequences, *args):
    calls.append(sequences)
    return rows

  def shim(hidden, actual_params):
    assert actual_params is params
    expected = np.zeros((5, 2, 3), np.float32)
    if protein:
      expected[2:] = rows[[0, 1, 1]]  # Atomised SEP shares its residue's row.
    np.testing.assert_array_equal(hidden, expected)
    return np.ones((5, 5, 4), np.float32)  # Nonzero shim biases off protein.

  monkeypatch.setattr(esm, 'embed', embed)
  monkeypatch.setattr(esm, 'load_shim_params', lambda *args: params)
  monkeypatch.setattr(esm, 'shim', shim)
  runner = SimpleNamespace(model_name=model, model_dir='/unused')
  _, lm_hidden = inference._resolve_esm(True, fold_input, runner)
  batch = {'token_index': np.arange(5),
           'is_protein': np.array([0, 0, protein, protein, protein]),
           'asym_id': np.array([1, 1, 2, 2, 2]),
           'residue_index': np.array([1, 2, 1, 2, 2])}
  model_features._attach_lm_hidden(batch, *lm_hidden)
  np.testing.assert_array_equal(batch['lm_pair'], np.ones((5, 5, 4)))
  assert calls == ([['AX']] if protein else [])


def test_rna_only_chai_does_not_invoke_a_protein_tower(monkeypatch):
  from alphafold3.model import weights
  inp = folding_input.Input(name='rna', chains=[folding_input.RnaChain(id='R', sequence='AC', modifications=[])], rng_seeds=[1])
  def unexpected(*args, **kwargs):
    raise AssertionError('RNA-only inputs have no protein tower sequence')
  monkeypatch.setattr(esm, 'embed', unexpected)
  monkeypatch.setattr(weights, 'ensure_weights', unexpected)
  assert inference._resolve_esm(True, inp, SimpleNamespace(model_name='chai1')) == (None, None)


def test_chai_backbone_template_geometry_survives_without_cb():
  import haiku as hk
  import jax
  import jax.numpy as jnp
  from alphafold3.model import features, model_config
  from alphafold3.model.network import template_modules

  positions = np.zeros((3, 24, 3), np.float32)
  positions[:, :3] = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0]])
  positions += np.array([[0, 0, 0], [5, 1, 0], [10, 0, 2]])[:, None]
  mask = np.zeros((3, 24), np.float32)
  mask[:, :3] = 1  # N, CA, C, with no pseudo-beta atom.
  config = template_modules.TemplateEmbedding.Config()
  config.template_stack.num_layer = 0
  config.num_channels = 8
  global_config = model_config.GlobalConfig()
  global_config.model = 'chai1'
  def forward(pos):
    template = features.Templates(aatype=jnp.zeros(3, jnp.int32),
                                  atom_positions=pos, atom_mask=jnp.asarray(mask))
    return template_modules.SingleTemplateEmbedding(config, global_config)(
        jnp.arange(72, dtype=jnp.float32).reshape(3, 3, 8) / 17, template,
        jnp.ones((3, 3)), jnp.ones((3, 3)), jax.random.PRNGKey(0))
  transformed = hk.transform(forward)
  params = transformed.init(jax.random.PRNGKey(2), jnp.asarray(positions))
  original = transformed.apply(params, jax.random.PRNGKey(2), jnp.asarray(positions))
  positions[1] += [7, 11, 3]
  shifted = transformed.apply(params, jax.random.PRNGKey(2), jnp.asarray(positions))
  assert float(jnp.max(jnp.abs(original - shifted))) > 1e-4
