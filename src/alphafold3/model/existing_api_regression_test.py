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


@pytest.mark.parametrize('restype, present, asym', [
    ([0, 0, 0], [1, 1, 1], [1, 1, 1]),  # backbone-only
    ([0, 0, 0], [1, 1, 1], [1, 1, 2]),  # joint chains
    ([0, 0, 0], [1, 0, 1], [1, 1, 1]),  # aligned, no coordinates: chai-lab leaves it out (GAP)
    ([0, 21, 0], [1, 0, 1], [1, 1, 1]),  # alignment gap
    ([21, 21, 21], [0, 0, 0], [1, 1, 1]),  # empty template
])
def test_chai_backbone_template_geometry_survives_without_cb(restype, present, asym):
  import haiku as hk
  import jax
  import jax.numpy as jnp
  from alphafold3.model import features, model_config
  from alphafold3.model.network import template_modules

  positions = np.zeros((3, 24, 3), np.float32)
  positions[:, :3] = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0]])
  positions += np.array([[0, 0, 0], [5, 1, 0], [10, 0, 2]])[:, None]
  mask = np.zeros((3, 24), np.float32)
  mask[:, :3] = np.asarray(present)[:, None]  # N/CA/C, no CB.
  config = template_modules.TemplateEmbedding.Config()
  config.template_stack.num_layer = 0
  config.num_channels = 8
  global_config = model_config.GlobalConfig()
  global_config.model = 'chai1'
  def forward(pos, aggregate=False):
    template = features.Templates(aatype=jnp.asarray(restype, jnp.int32),
                                  atom_positions=pos, atom_mask=jnp.asarray(mask))
    if aggregate:
      # One normal slot, one aligned coordinate-free slot, one GAP padding slot.
      # Only the first has coordinates, so only it counts: chai-lab would have
      # no residue of the second (all unresolved, all GAP).
      template = features.Templates(
          aatype=jnp.stack([template.aatype, template.aatype, jnp.full(3, 21)]),
          atom_positions=jnp.stack([pos, jnp.zeros_like(pos), jnp.zeros_like(pos)]),
          atom_mask=jnp.stack([jnp.asarray(mask), jnp.zeros_like(mask), jnp.zeros_like(mask)]))
    embedder = (template_modules.TemplateEmbedding if aggregate
                else template_modules.SingleTemplateEmbedding)(config, global_config)
    return embedder(
        jnp.arange(72, dtype=jnp.float32).reshape(3, 3, 8) / 17, template,
        jnp.ones((3, 3)), jnp.asarray(np.equal.outer(asym, asym), jnp.float32),
        jax.random.PRNGKey(0))
  transformed = hk.transform(forward)
  params = transformed.init(jax.random.PRNGKey(2), jnp.asarray(positions))
  original = transformed.apply(params, jax.random.PRNGKey(2), jnp.asarray(positions))
  positions[1] += [7, 11, 3]
  shifted = transformed.apply(params, jax.random.PRNGKey(2), jnp.asarray(positions))
  if all(present) and len(set(asym)) == 1:
    assert float(jnp.max(jnp.abs(original - shifted))) > 1e-4
  # A constant LayerNorm offset exposes the actual aggregation mask even when
  # geometry is missing; no learned checkpoint or model prediction is needed.
  params = jax.tree.map(jnp.zeros_like, params)
  for scope, values in params.items():
    if scope.endswith('/output_layer_norm'):
      values['offset'] = jnp.ones_like(values['offset'])
  actual = transformed.apply(params, jax.random.PRNGKey(2), jnp.asarray(positions))
  # chai-lab's coverage: a residue with atoms. An aligned residue without any is
  # GAP there (its hit sequence skips unresolved residues), not covered.
  covered = np.asarray(present).astype(bool)
  expected = np.broadcast_to(np.logical_and.outer(covered, covered)[..., None], actual.shape)
  np.testing.assert_array_equal(actual, expected)

  aggregate = hk.transform(lambda: forward(jnp.asarray(positions), aggregate=True))
  params = jax.tree.map(jnp.zeros_like, aggregate.init(jax.random.PRNGKey(2)))
  for scope, values in params.items():
    if scope.endswith('/output_layer_norm'):
      values['offset'] = jnp.ones_like(values['offset'])
    if scope.endswith('/output_linear'):
      values['weights'] = jnp.ones_like(values['weights'])
  averaged = aggregate.apply(params, jax.random.PRNGKey(2))
  np.testing.assert_array_equal(averaged, expected * config.num_channels)
