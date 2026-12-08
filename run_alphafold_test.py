"""Language-model features must include non-protein tokens before projection."""
from types import SimpleNamespace

import numpy as np
import pytest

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
