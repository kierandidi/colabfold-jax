"""Language-model features must include non-protein tokens before projection."""
from types import SimpleNamespace

import numpy as np
import pytest

from alphafold3 import inference
from alphafold3.common import folding_input
from alphafold3.model import esm, model_registry
from alphafold3.model.pipeline import model_features


@pytest.mark.parametrize('model', list(model_registry.ESMFOLD2_VARIANTS))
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
  _, lm_hidden = inference._resolve_esm(None, fold_input, runner)
  batch = {'token_index': np.arange(5),
           'is_protein': np.array([0, 0, protein, protein, protein]),
           'asym_id': np.array([1, 1, 2, 2, 2]),
           'residue_index': np.array([1, 2, 1, 2, 2])}
  model_features._attach_lm_hidden(batch, *lm_hidden)
  np.testing.assert_array_equal(batch['lm_pair'], np.ones((5, 5, 4)))
  assert calls == ([['AX']] if protein else [])


@pytest.mark.parametrize('model', [*model_registry.MODEL_SPECS, *model_registry.AF2_SPECS])
@pytest.mark.parametrize('recycles', [None, 2])
def test_runner_factory_uses_registered_engine_and_defaults(monkeypatch, tmp_path, model, recycles):
  monkeypatch.setattr(inference.weights, 'ensure_weights', lambda *a, **kw: tmp_path)
  monkeypatch.setattr(inference.weights, 'ensure_af2_params', lambda *a, **kw: tmp_path)
  monkeypatch.setattr(type(inference.flags.FLAGS), 'is_parsed', lambda self: False)
  runner = inference.make_model_runner(model, device=None, model_dir=tmp_path,
      num_recycles=recycles, bfloat16='none', download_weights=False)
  spec = model_registry.get(model)
  assert runner.model_name == model
  if spec.engine == 'af2':
    assert runner._num_recycles == (3 if recycles is None else recycles)
    assert runner._use_templates is True
    assert runner._use_bfloat16 is False
  else:
    assert runner._model_config.num_recycles == (spec.default_num_recycles if recycles is None else recycles)
    assert runner._model_config.global_config.bfloat16 == 'none'


def test_chai_language_model_is_automatic(monkeypatch):
  calls = []
  monkeypatch.setattr(esm, 'embed', lambda sequences, directory, tower: calls.append((sequences, tower)) or np.ones((2, 3)))
  inp = folding_input.Input(name='chai', chains=[folding_input.ProteinChain(id='A', sequence='AS', ptms=[('SEP', 2)])], rng_seeds=[1])
  rows, hidden = inference._resolve_esm(None, inp, SimpleNamespace(model_name='chai1'))
  assert calls == [(['AX'], 'esm2')]
  assert rows.shape == (2, 3)
  assert hidden is None
  assert inference._resolve_esm(False, inp, SimpleNamespace(model_name='chai1')) == (None, None)


def test_chai_skips_language_tower_without_protein(monkeypatch):
  def unexpected(*args, **kwargs):
    raise AssertionError('RNA and ligands must not invoke the protein language tower')
  monkeypatch.setattr(esm, 'embed', unexpected)
  inp = folding_input.Input(name='rna', chains=[
      folding_input.RnaChain(id='R', sequence='AC', modifications=()),
      folding_input.Ligand(id='L', ccd_ids=('MG',)),
  ], rng_seeds=(1,))
  assert inference._resolve_esm(None, inp, SimpleNamespace(model_name='chai1')) == (None, None)


def test_af2_network_positions_do_not_replace_output_labels(monkeypatch):
  from alphafold3.af2.inference import AF2ModelRunner
  from alphafold3.model import feat_batch
  monkeypatch.setattr(feat_batch.Batch, 'from_data_dict', lambda batch: batch)
  runner = AF2ModelRunner(model_registry.get('af2_ptm'), device=None, model_dir='/unused')
  runner.__dict__['model_params'] = [None]
  runner.__dict__['_runner'] = SimpleNamespace(model_names=['model_1_ptm'])
  seen = []
  monkeypatch.setattr(runner, 'forward', lambda batch, **kw: seen.append(batch['residue_index']) or {})
  authored, positions = np.array([3, 6, 9]), np.array([1, 2, 5])
  result = runner.run_inference({'residue_index': authored, 'model_residue_index': positions}, None)
  np.testing.assert_array_equal(seen[0], positions)
  np.testing.assert_array_equal(result['__batch__']['residue_index'], authored)


@pytest.mark.parametrize('filename', ['af3.bin', 'af3.bin.zst', 'af3.1.bin', 'af3.bin.zst.1'])
def test_factory_accepts_existing_loader_weight_formats(tmp_path, filename):
  (tmp_path / filename).write_bytes(b'format detection does not read the blob')
  runner = inference.make_model_runner('alphafold3', None, tmp_path,
      download_weights=False, bfloat16='none')
  assert str(runner.model_dir) == str(tmp_path)
