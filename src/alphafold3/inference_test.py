"""Language-model features must include non-protein tokens before projection."""
from types import SimpleNamespace
import importlib

import numpy as np
import pytest
from absl.testing import flagsaver

from alphafold3 import inference
from alphafold3.common import folding_input
from alphafold3.model import esm, model_registry
from alphafold3.model.pipeline import model_features


def test_compatibility_api_shares_the_root_runner_and_flags():
  root = importlib.import_module('run_alphafold')
  assert inference is root
  assert inference.ModelRunner.__module__ == 'run_alphafold'
  assert inference.flags.FLAGS is root.flags.FLAGS


@pytest.mark.parametrize('model', [*model_registry.MODEL_SPECS, *model_registry.AF2_SPECS])
@pytest.mark.parametrize('recycles', [None, 2])
def test_cli_preserves_upstream_recycle_defaults(monkeypatch, tmp_path, model, recycles):
  """Exercise CLI dispatch, stopping before weights are loaded or a model runs."""
  class Constructed(Exception):
    pass

  calls = []
  def construct(*args, **kwargs):
    calls.append(kwargs)
    raise Constructed

  inp = folding_input.Input(name='cli', chains=[
      folding_input.ProteinChain(id='A', sequence='AG', ptms=(),
                                unpaired_msa='', paired_msa='', templates=())], rng_seeds=(1,))
  monkeypatch.setattr(inference.folding_input, 'load_fold_inputs_from_path', lambda path: [inp])
  monkeypatch.setattr(inference, '_resolve_jax_backend', lambda: inference.JaxBackend.CPU)
  device = inference.jax.devices('cpu')[0]
  previous_default_device = inference.jax.config.jax_default_device
  monkeypatch.setattr(inference.jax, 'local_devices', lambda **kw: [device])
  monkeypatch.setattr(inference, 'make_model_runner', construct)
  with flagsaver.flagsaver():
    argv = ['run_alphafold.py', f'--model={model}', f'--json_path={tmp_path / "input.json"}',
            f'--output_dir={tmp_path}', '--norun_data_pipeline', '--run_inference',
            '--flash_attention_implementation=xla', '--num_msa=17']
    if recycles is not None:
      argv.append(f'--num_recycles={recycles}')
    inference.flags.FLAGS(argv)
    try:
      with pytest.raises(Constructed):
        inference.main(None)
    finally:
      inference.jax.config.update('jax_default_device', previous_default_device)
  assert calls[0]['device'] is device
  default = 3 if model_registry.get(model).engine == 'af2' else 10
  assert len(calls) == 1 and calls[0]['num_recycles'] == (default if recycles is None else recycles)
  assert calls[0]['num_msa'] == 17


@pytest.mark.parametrize('num_msa', [None, 2])
def test_predict_structure_msa_default_without_parsing_and_explicit_override(
    monkeypatch, tmp_path, num_msa):
  """Run real preparation/features, stopping at the first neural call."""
  class InferenceReached(Exception):
    pass

  calls = []
  apply = model_features.apply

  def observed_apply(example, spec, **kwargs):
    calls.append(kwargs['num_msa'])
    return apply(example, spec, **kwargs)

  def run_inference(example, key):
    raise InferenceReached

  monkeypatch.setattr(model_features, 'apply', observed_apply)
  inp = folding_input.Input(name='msa_flag', chains=[
      folding_input.ProteinChain(id='A', sequence='AG', ptms=(),
                                unpaired_msa='', paired_msa='', templates=())],
      rng_seeds=(1,))
  runner = SimpleNamespace(model_name='protenix2', model_dir=tmp_path,
                           run_inference=run_inference)
  was_parsed = inference.flags.FLAGS.is_parsed()
  with flagsaver.flagsaver():
    try:
      inference.flags.FLAGS.unparse_flags()
      if num_msa is not None:
        inference.flags.FLAGS(['test', f'--num_msa={num_msa}'])
      with pytest.raises(InferenceReached):
        inference.predict_structure(inp, runner, buckets=(32,), use_esm=False)
    finally:
      if was_parsed:
        inference.flags.FLAGS.mark_as_parsed()
      else:
        inference.flags.FLAGS.unparse_flags()
  assert calls == [num_msa]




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
  assert calls == [(['AS'], 'esm2')]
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


@pytest.mark.parametrize('duplicate', ['id', 'identity'])
def test_output_identity_failure_precedes_model_forward(monkeypatch, duplicate):
  from alphafold3.cpp import cif_dict
  from alphafold3.common.output_cif_test import _output
  source = _output(emitted=False)
  if duplicate == 'id':
    source['_atom_site.id'] = ['1', '1']
  else:
    for field in ('label_asym_id', 'label_seq_id', 'auth_seq_id', 'label_atom_id'):
      source['_atom_site.' + field] = [source['_atom_site.' + field][0]] * 2
  inp = folding_input.Input(name='identity', chains=[folding_input.ProteinChain(
      id='A', sequence='AG', ptms=(), unpaired_msa='', paired_msa='', templates=())], rng_seeds=(1,))
  monkeypatch.setattr(inference.featurisation, 'featurise_input', lambda **kw: [{}])
  monkeypatch.setattr(inference.features.ConvertModelOutput, 'from_data_dict', lambda data:
      SimpleNamespace(empty_output_struc=SimpleNamespace(
          to_mmcif=lambda: cif_dict.CifDict(source).to_string())))
  runner = SimpleNamespace(model_name='alphafold3',
      run_inference=lambda *args: pytest.fail('Invalid output layout reached the model'))
  with pytest.raises(ValueError, match='Duplicate predicted|Ambiguous predicted'):
    inference.predict_structure(inp, runner, use_esm=False)


def test_unreadable_autotune_cache_warns(tmp_path, caplog):
  (tmp_path / 'tokamax_autotune.json').write_text('not json')
  with flagsaver.flagsaver(cache_dir=str(tmp_path)):
    runner = object.__new__(inference.ModelRunner)
    assert runner._load_autotune_cache() is None
  assert 'Ignoring unreadable tokamax autotune cache' in caplog.text


def test_process_fold_input_works_without_parsed_flags(tmp_path):
  inp = folding_input.Input(
      name='unparsed_flags',
      chains=[folding_input.ProteinChain(
          id='A', sequence='AG', ptms=(), unpaired_msa='', paired_msa='', templates=())],
      rng_seeds=(1,))
  was_parsed = inference.flags.FLAGS.is_parsed()
  with flagsaver.flagsaver():
    try:
      inference.flags.FLAGS.unparse_flags()
      processed = inference.process_fold_input(
          inp, data_pipeline_config=None, model_runner=None, output_dir=tmp_path)
    finally:
      if was_parsed:
        inference.flags.FLAGS.mark_as_parsed()
      else:
        inference.flags.FLAGS.unparse_flags()
  assert processed.name == 'unparsed_flags'


def test_prepare_and_run_prepared_structure_validates_layout_once(monkeypatch):
  from alphafold3.common import output_cif

  inp = folding_input.Input(
      name='multi_seed',
      chains=[folding_input.ProteinChain(
          id='A', sequence='AG', ptms=(), unpaired_msa='', paired_msa='', templates=())],
      rng_seeds=(1, 2, 3))
  validate_calls = []
  monkeypatch.setattr(inference.featurisation, 'featurise_input', lambda **kw: [
      {'seed': seed} for seed in kw['fold_input'].rng_seeds
  ])
  monkeypatch.setattr(inference.model_features, 'prepare_input', lambda fi, spec, **kw: fi)
  monkeypatch.setattr(inference.model_features, 'apply', lambda ex, spec, **kw: ex)
  monkeypatch.setattr(inference.features.ConvertModelOutput, 'from_data_dict', lambda data:
      SimpleNamespace(empty_output_struc=SimpleNamespace(
          to_mmcif=lambda: 'data_pred\n_atom_site.id 1\n')))
  monkeypatch.setattr(output_cif, 'finalize_prediction_cif_dict',
                      lambda mapping, fi: validate_calls.append(fi.name) or mapping)
  seen_seeds = []
  runner = SimpleNamespace(
      model_name='alphafold3',
      model_dir=None,
      run_inference=lambda ex, key: seen_seeds.append(ex['seed']) or {'ok': True},
      extract_inference_results=lambda batch, result, target_name: [
          SimpleNamespace(seed=batch['seed'], metadata={'token_chain_ids': ['A', 'A']})
      ],
      extract_embeddings=lambda **kw: None,
      extract_distogram=lambda **kw: None,
  )
  prepared_input, examples, deferred = inference.prepare_structure_examples(
      inp, runner, buckets=(32,), use_esm=False, defer_esm=True)
  results = inference.run_prepared_structure(prepared_input, examples, runner, deferred=deferred)
  assert len(validate_calls) == 1
  assert seen_seeds == [1, 2, 3]
  assert [r.seed for r in results] == [1, 2, 3]


def test_make_model_runner_resolves_auto_flash_attention(monkeypatch, tmp_path):
  monkeypatch.setattr(inference.weights, 'ensure_weights', lambda *a, **kw: tmp_path)
  cpu = inference.jax.devices('cpu')[0]
  runner = inference.make_model_runner('alphafold3', device=cpu, model_dir=tmp_path, download_weights=False)
  assert runner._model_config.global_config.flash_attention_implementation == 'xla'
  assert runner._model_config.global_config.glu_kernel == 'xla'


def test_prepare_structure_examples_defers_esmfold2_and_refreshes_crosslink_ccd(monkeypatch):
  # Verify defer_esm=True triggers for ESMFold2 (spec.language_model='esmc') and crosslink CCD is refreshed.
  inp = folding_input.Input(
      name='xl_test',
      chains=[folding_input.ProteinChain(
          id='A', sequence='KK', ptms=(), unpaired_msa='', paired_msa='', templates=())],
      rng_seeds=(1,),
      crosslinks=(('BS3', ('A', 1), ('A', 2)),),
  )
  runner = SimpleNamespace(model_name='esmfold2_lm300m', model_dir=None)
  prepared_input, examples, deferred = inference.prepare_structure_examples(
      inp, runner, buckets=(32,), defer_esm=True)
  assert deferred is not None and 'globals' in deferred
  assert any(getattr(c, 'ccd_ids', None) for c in prepared_input.chains)
  assert len(examples) == 1


@pytest.mark.parametrize('model', ['chai1', *model_registry.ESMFOLD2_VARIANTS])
def test_language_tower_reads_precrop_context_then_gathers(monkeypatch, tmp_path, model):
  """Embedding rows are indexed by source order, independently of author labels."""
  from alphafold3.common import input_controls

  inp = folding_input.Input(name='crop', rng_seeds=[1], chains=[
      folding_input.ProteinChain(id='B', sequence='AG', ptms=[]),
      folding_input.RnaChain(id='R', sequence='AC', modifications=[]),
      folding_input.ProteinChain(id='A', sequence='G', ptms=[]),
      folding_input.ProteinChain(id='C', sequence='SA', ptms=[('SEP', 1)]),
  ], residue_numbering={'B': (120, 151), 'C': (1, 101)})
  chains = {
      'B': {'proteinContext': dict(residues=['LYS', 'ALA', 'SEP', 'GLY'], indices=[1, 3])},
      'C': {'proteinContext': dict(residues=['SEP', 'GLY', 'ALA', 'GLY'], indices=[0, 2])},
  }
  inp = input_controls.apply(inp, {'chains': chains}, path=tmp_path / 'input.cif')
  calls = []
  hidden = np.arange(9 * 6).reshape((9, 6) if model == 'chai1' else (9, 2, 3))

  def embed(sequences, path, family, *tower):
    calls.append((sequences, family, tower))
    return hidden

  monkeypatch.setattr(esm, 'embed', embed)
  monkeypatch.setattr(esm, 'load_shim_params', lambda *args: 'shim')
  runner = SimpleNamespace(model_name=model, model_dir=tmp_path)
  token, pair = inference._resolve_esm(None, inp, runner)
  if model == 'chai1':
    assert calls == [(['KASG', 'G', 'SGAG'], 'esm2', ())]
    assert pair is None
    gathered = token
  else:
    tower = model_registry.get(model).language_model
    assert calls == [(['KAXG', 'G', 'XGAG'], 'esmc', (tower,))]
    assert token is None and pair[1] == 'shim'
    gathered = pair[0]
  np.testing.assert_array_equal(gathered, hidden[[1, 3, 4, 5, 7]])


@pytest.mark.parametrize('model', ['boltz2', 'intellifold2'])
@pytest.mark.parametrize('cap', ['8.6', '8.9'])
@pytest.mark.parametrize('requested,expected', [('auto', 'xla'), ('tokamax', 'tokamax')])
def test_consumer_gpu_auto_glu_with_cudnn(monkeypatch, tmp_path, model, cap, requested, expected):
  """The unfused GLU fits the per-block shared memory budget on these cards."""
  from alphafold3.model.components import pallas_attn
  monkeypatch.setattr(pallas_attn, 'installed', lambda: False)
  monkeypatch.setattr(inference.weights, 'ensure_weights', lambda *a, **kw: tmp_path)
  device = SimpleNamespace(platform='gpu', compute_capability=cap)
  runner = inference.make_model_runner(
      model, device=device, model_dir=tmp_path,
      download_weights=False, glu_kernel=requested)
  config = runner._model_config.global_config
  assert config.flash_attention_implementation == 'cudnn'
  assert config.glu_kernel == expected
