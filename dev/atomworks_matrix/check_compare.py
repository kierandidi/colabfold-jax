"""Private run manifests are unnecessary for these comparator controls."""

import hashlib
import json

import numpy as np
import pytest
from biotite.structure.io.pdbx import CIFFile
from dev.atomworks_matrix import compare


def run(root, directory, engine, *, damage=False):
  source = root / 'crambin.cif'
  data = CIFFile.read(source)
  # Use an independently transformed file even for the positive control.
  sites = data.block['atom_site']
  x = sites['Cartn_x'].as_array(float)
  sites['Cartn_x'] = 4.0 + (-x if damage else x)
  result = directory / f'{engine}.cif'
  data.write(result)
  path = directory / f'{engine}.json'
  path.write_text(json.dumps({
      'engine': engine, 'model': 'boltz2', 'revision': 'control', 'weights': 'control',
      'seed': 1, 'settings': {'recycles': 3, 'samples': 1},
      'cases': {'crambin': {'prediction': result.name, 'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}},
  }))
  return compare.read_run(path)


@pytest.mark.parametrize('a,b,group', [
    (False, False, None), (False, True, 'new_failures'),
    (True, True, 'shared_failures'), (True, False, 'upstream_only_failures'),
])
def test_distinguish_shared_errors(root, tmp_path, a, b, group):
  stock = run(root, tmp_path, 'upstream', damage=a)
  port = run(root, tmp_path, 'cuda', damage=b)
  row, = compare.compare(root, stock, port)
  if group is not None:
    assert 'inverted_ca' in row[group]
  for key in ('new_failures', 'shared_failures', 'upstream_only_failures'):
    if key != group:
      assert not row[key]
  if a == b:
    assert all(value == 0 for value in row['delta'].values())
    assert row['prediction_ca_rmsd'] < 1e-4
  else:
    assert (row['delta']['inverted_ca'] > 0) == b
    assert row['prediction_ca_rmsd'] > 1


@pytest.mark.parametrize('key,value', [('seed', 2), ('settings', {'recycles': 4}), ('model', 'chai1'),
                                       ('cases', {}), ('engine', 'upstream')])
def test_mismatched_experiment(root, tmp_path, key, value):
  stock = run(root, tmp_path, 'upstream')
  port = run(root, tmp_path, 'jax')
  port[key] = value
  with pytest.raises(ValueError):
    list(compare.compare(root, stock, port))


@pytest.mark.parametrize('fault', ['different_source', 'same_file', 'missing_prediction'])
def test_check_inputs(root, tmp_path, fault):
  stock = run(root, tmp_path, 'upstream')
  port = run(root, tmp_path, 'jax')
  entry = port['cases']['crambin']
  if fault == 'different_source':
    entry['sha256'] = 'bad'
  elif fault == 'same_file':
    entry['prediction'] = stock['cases']['crambin']['prediction']
  else:
    entry['prediction'] = tmp_path / 'absent.cif'
  with pytest.raises(FileNotFoundError if fault == 'missing_prediction' else ValueError):
    list(compare.compare(root, stock, port))


def test_template_hit_unresolved_reference(root, tmp_path):
  """9FM7 has five unresolved tail residues. A prediction must still supply them."""
  source = root / 'template_hit.cif'
  data = CIFFile.read(source)
  sites = data.block['atom_site']
  path = tmp_path / 'prediction.cif'
  run = {
      'model': 'af2_ptm',
      'cases': {'template_hit': {
          'prediction': path, 'sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
      }},
  }
  for axis in 'xyz':
    key = f'Cartn_{axis}'
    sites[key] = np.nan_to_num(sites[key].as_array(float, masked_value=np.nan), nan=42.)
  data.write(path)
  metrics, failures = compare.score(root, run, 'template_hit')
  assert metrics['ca_sites'] == 286
  assert metrics['ca_rmsd'] < 1e-4
  assert 'clashing_pairs' in failures

  mask = sites['auth_seq_id'].as_array(int) == 291
  x = sites['Cartn_x'].as_array(str)
  x[mask] = '?'
  sites['Cartn_x'] = x
  data.write(path)
  with pytest.raises(AssertionError, match='Missing prediction atom'):
    compare.score(root, run, 'template_hit')


def test_pair_distance_rigid_motion(root, tmp_path):
  stock = run(root, tmp_path, 'upstream')
  port = run(root, tmp_path, 'jax')
  path = port['cases']['crambin']['prediction']
  data = CIFFile.read(path)
  sites = data.block['atom_site']
  x, y = (sites[f'Cartn_{axis}'].as_array(float) for axis in 'xy')
  sites['Cartn_x'], sites['Cartn_y'] = 23.0 - y, x - 15.0
  data.write(path)
  row, = compare.compare(root, stock, port)
  assert row['prediction_ca_rmsd'] < 1e-4


@pytest.mark.parametrize('seed', [None, False, '1', 0])
def test_explicit_seed(root, tmp_path, seed):
  run(root, tmp_path, 'jax')
  path = tmp_path / 'jax.json'
  manifest = json.loads(path.read_text())
  if seed is None:
    del manifest['seed']
  else:
    manifest['seed'] = seed
  path.write_text(json.dumps(manifest))
  if type(seed) is int:
    assert compare.read_run(path)['seed'] == seed
  else:
    with pytest.raises(ValueError, match='integer seed'):
      compare.read_run(path)


def test_output_tampering(root, tmp_path):
  stock = run(root, tmp_path, 'upstream')
  entry = stock['cases']['crambin']
  p = entry['prediction']
  entry['prediction_sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
  p.write_bytes(p.read_bytes() + b'\n# changed\n')
  with pytest.raises(ValueError, match='prediction digest mismatch'):
    compare.score(root, stock, 'crambin')


def test_record_and_replay(root, tmp_path):
  from dev.atomworks_matrix import record

  stock = run(root, tmp_path, 'upstream', damage=True)
  prediction = stock.pop('cases')['crambin']['prediction']
  folder = tmp_path / 'crambin'
  folder.mkdir()
  prediction.rename(folder / 'crambin_model.cif')
  with pytest.raises(FileNotFoundError):
    record.record(root, tmp_path, stock, ['crambin', 'linear_protein'])
  assert not (tmp_path / 'manifest.json').exists()
  result = record.record(root, tmp_path, stock, ['crambin'])
  saved = compare.read_run(result)
  entry = saved['cases']['crambin']
  assert entry['prediction_sha256']
  assert 'inverted_ca' in entry['failures']
  assert entry['metrics']['inverted_ca'] > 0
  with pytest.raises(FileExistsError):
    record.record(root, tmp_path, stock, ['crambin'])


@pytest.mark.parametrize('case', sorted(compare.SIDECARS))
def test_changed_alignment(root, tmp_path, case):
  path = root / f'{case}.cif'
  (tmp_path / path.name).write_bytes(path.read_bytes())
  sidecar = compare.SIDECARS[case]
  (tmp_path / sidecar).write_bytes(b'changed alignment')
  entry = {
      'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
      'sidecar_sha256': hashlib.sha256((root / sidecar).read_bytes()).hexdigest(),
  }
  with pytest.raises(ValueError, match='alignment digest mismatch'):
    compare.score(tmp_path, {'cases': {case: entry}}, case)


def test_fixture_as_prediction(root, tmp_path):
  stock = run(root, tmp_path, 'upstream')
  port = run(root, tmp_path, 'jax')
  alias = tmp_path / 'alias.cif'
  alias.symlink_to((root / 'crambin.cif').resolve())
  port['cases']['crambin']['prediction'] = alias
  with pytest.raises(ValueError, match='fixture itself'):
    list(compare.compare(root, stock, port))


@pytest.mark.parametrize('case', sorted(compare.SIDECARS))
def test_manifest_requires_alignment_digest(root, tmp_path, case):
  run(root, tmp_path, 'upstream')
  path = tmp_path / 'upstream.json'
  manifest = json.loads(path.read_text())
  entry = manifest['cases'].pop('crambin')
  manifest['cases'][case] = entry
  path.write_text(json.dumps(manifest))
  with pytest.raises(ValueError, match='alignment digest'):
    compare.read_run(path)
  entry['sidecar_sha256'] = hashlib.sha256((root / compare.SIDECARS[case]).read_bytes()).hexdigest()
  path.write_text(json.dumps(manifest))
  assert compare.read_run(path)['cases'][case]['sidecar_sha256'] == entry['sidecar_sha256']


def test_duplicate_case_in_manifest(root, tmp_path):
  run(root, tmp_path, 'upstream')
  path = tmp_path / 'upstream.json'
  original = path.read_text()
  path.write_text(original.replace('"crambin":', '"crambin": {}, "crambin":'))
  with pytest.raises(ValueError, match='Duplicate JSON key.*crambin'):
    compare.read_run(path)


@pytest.mark.parametrize('setting', [True, [True], {'subsetting': False}])
def test_boolean_settings_are_not_numeric(root, tmp_path, setting):
  stock = run(root, tmp_path, 'upstream')
  port = run(root, tmp_path, 'cuda')
  stock['settings']['flag'] = setting
  port['settings']['flag'] = json.loads(
      json.dumps(setting).replace('true', '1').replace('false', '0'))
  with pytest.raises(ValueError, match='settings'):
    list(compare.compare(root, stock, port))


@pytest.mark.parametrize('invalid', ['NaN', 'Infinity', '-Infinity', '1e999'])
def test_nonfinite_setting(root, tmp_path, invalid):
  run(root, tmp_path, 'jax')
  path = tmp_path / 'jax.json'
  path.write_text(path.read_text().replace('"samples": 1', '"samples": ' + invalid))
  with pytest.raises(ValueError, match='finite|compliant'):
    compare.read_run(path)


def test_nucleic_target_distance_is_independent_of_protein(root, tmp_path):
  source = root / '7psx.cif'
  data = CIFFile.read(source)
  sites = data.block['atom_site']
  path = tmp_path / 'pair.cif'
  # Reverse a phosphate pair. The strict named-atom distance should see it,
  # and the symmetry-aware target distance should treat it as equivalent.
  names = sites['label_atom_id'].as_array(str)
  mask = ((sites['label_asym_id'].as_array(str) == 'B')
          & (sites['auth_seq_id'].as_array(int) == 1)
          & np.isin(names, ('OP1', 'OP2')))
  assert mask.sum() == 2
  for axis in 'xyz':
    values = sites[f'Cartn_{axis}'].as_array(float)
    values[mask] = values[mask][::-1]
    sites[f'Cartn_{axis}'] = values
  data.write(path)
  result = compare.prediction_distances(source, source, path)
  assert result['prediction_ca_rmsd'] < 1e-4
  assert result['prediction_atom_rmsd'] > .01
  assert result['prediction_nucleic_rmsd'] < 1e-4
  values = sites['Cartn_x'].as_array(float)
  values[mask] += 3
  sites['Cartn_x'] = values
  data.write(path)
  result = compare.prediction_distances(source, source, path)
  assert result['prediction_ca_rmsd'] < 1e-4
  assert result['prediction_nucleic_rmsd'] > .1


def test_optional_terminal_oxygen_in_pair(root, tmp_path):
  source = root / 'linear_protein.cif'
  data = CIFFile.read(source)
  sites = data.block['atom_site']
  n = sites['label_atom_id'].as_array(str)
  assert (n == 'OXT').sum() == 1
  for axis in 'xyz':
    values = sites[f'Cartn_{axis}'].as_array(str)
    values[n == 'OXT'] = '?'
    sites[f'Cartn_{axis}'] = values
  path = tmp_path / 'missing-terminal.cif'
  data.write(path)
  result = compare.prediction_distances(source, source, path)
  assert result['prediction_mask_changes'] == 1
  assert result['prediction_common_atoms'] == len(n) - 1
  assert result['prediction_atom_rmsd'] < 1e-4


@pytest.mark.parametrize('engine', ['upstream', 'jax', 'cuda'])
def test_require_prediction_digest_for_regression(root, tmp_path, engine):
  run(root, tmp_path, engine)
  with pytest.raises(ValueError, match='prediction digest'):
    compare.read_run(tmp_path / f'{engine}.json', require_prediction_digest=True)


@pytest.mark.parametrize('limit', [-1, float('nan'), float('inf'), True])
def test_invalid_parity_limit(root, tmp_path, limit):
  stock = run(root, tmp_path, 'upstream')
  port = run(root, tmp_path, 'jax')
  with pytest.raises(ValueError, match='finite nonnegative'):
    list(compare.compare(root, stock, port, max_atom_rmsd=limit))


def test_named_atom_parity_independent_of_quality(root, tmp_path):
  stock = run(root, tmp_path, 'upstream')
  port = run(root, tmp_path, 'cuda')
  path = port['cases']['crambin']['prediction']
  data = CIFFile.read(path)
  sites = data.block['atom_site']
  x = sites['Cartn_x'].as_array(float)
  x[0] += .01
  sites['Cartn_x'] = x
  data.write(path)
  row, = compare.compare(root, stock, port)
  assert not compare.failed(row)
  assert 'parity_failed' not in row and row['prediction_atom_rmsd'] > 0
  equal, = compare.compare(root, stock, port, max_atom_rmsd=row['prediction_atom_rmsd'])
  assert not compare.failed(equal)
  strict, = compare.compare(root, stock, port, max_atom_rmsd=0.)
  assert compare.failed(strict) and strict['parity_failed']
  assert not strict['new_failures'] and not strict['shared_failures']


def test_select_one_case_requires_matching_manifests(root, tmp_path):
  stock = run(root, tmp_path, 'upstream')
  port = run(root, tmp_path, 'cuda')
  # A single test should not need to read another case's predictions.
  for entry in (stock, port):
    entry['cases']['linear_protein'] = {'prediction': tmp_path / 'missing.cif'}
  row, = compare.compare(root, stock, port, case='crambin')
  assert not compare.failed(row)
  del port['cases']['linear_protein']
  with pytest.raises(ValueError, match='same nonempty set'):
    list(compare.compare(root, stock, port, case='crambin'))


def test_failed_values_include_both_sides_of_a_shared_error():
  row = dict(new_failures=['b'], shared_failures=['a'], upstream_only_failures=['c'],
             upstream={'a': 1, 'b': 0, 'c': 2}, port={'a': 2, 'b': 1, 'c': 0})
  assert compare.failed_values(row) == {'a': (1, 2), 'b': (0, 1), 'c': (2, 0)}


def test_alias_case_checks_its_builtin_companion(root, tmp_path, monkeypatch):
  original = run(root, tmp_path, 'upstream')
  companion = original['cases']['1arx'] = original['cases'].pop('crambin')
  companion['sha256'] = hashlib.sha256((root / '1arx.cif').read_bytes()).hexdigest()
  companion['prediction_sha256'] = 'bad'
  alias = '1arx_custom_hem'
  original['cases'][alias] = dict(
      prediction=tmp_path / 'alias.cif',
      sha256=hashlib.sha256((root / f'{alias}.cif').read_bytes()).hexdigest())
  monkeypatch.setattr(compare.quality, 'measure', lambda *_: ({}, []))
  monkeypatch.setattr(compare.quality, 'heme_rmsds', lambda *_: pytest.fail('unverified companion'))
  with pytest.raises(ValueError, match='1arx prediction digest mismatch'):
    compare.score(root, original, alias)


@pytest.mark.parametrize('engine', ['upstream', 'cuda'])
def test_cli_requires_both_output_digests(root, tmp_path, monkeypatch, engine):
  paths = []
  for arm in ('upstream', 'cuda'):
    run(root, tmp_path, arm)
    path = tmp_path / f'{arm}.json'
    paths.append(str(path))
    if arm != engine:
      manifest = json.loads(path.read_text())
      manifest['cases']['crambin']['prediction_sha256'] = hashlib.sha256(
          (tmp_path / f'{arm}.cif').read_bytes()).hexdigest()
      path.write_text(json.dumps(manifest))
  monkeypatch.setattr('sys.argv', ['compare', str(root), *paths])
  with pytest.raises(ValueError, match='prediction digest'):
    compare.main()


@pytest.mark.parametrize('fault', ['failures', 'metric', 'boolean', 'missing_metric'])
def test_selected_case_still_verifies_saved_stock_scores(root, tmp_path, fault):
  stock = run(root, tmp_path, 'upstream')
  port = run(root, tmp_path, 'cuda')
  entry = stock['cases']['crambin']
  metrics, failures = compare.score(root, stock, 'crambin')
  entry.update(metrics=metrics, failures=sorted(failures))
  if fault == 'failures':
    entry['failures'].append('extra')
  elif fault == 'missing_metric':
    del metrics['ca_sites']
  elif fault == 'boolean':
    assert metrics['inverted_ca'] == 0
    metrics['inverted_ca'] = False
  else:
    metrics['ca_sites'] += 1
  with pytest.raises(ValueError, match='crambin.*recorded'):
    list(compare.compare(root, stock, port, case='crambin'))


@pytest.mark.parametrize('fault', ['model', 'engine', 'seed', 'case', 'sha256', 'prediction_sha256'])
def test_manifest_cannot_override_receipt(root, tmp_path, fault):
  from dev.atomworks_matrix import replay

  run_info = run(root, tmp_path, 'jax')
  output = run_info['cases']['crambin']['prediction']
  replay.save(root / 'crambin.cif', output, engine='jax', model='boltz2')
  receipt = output.with_suffix('.cif.json')
  data = json.loads(receipt.read_text())
  data[fault] = True if fault == 'seed' else 'changed'
  receipt.write_text(json.dumps(data))
  with pytest.raises(ValueError, match=fault):
    compare.score(root, run_info, 'crambin')


@pytest.mark.parametrize('weights', ['   ', True, 1, {'checkpoint': float('nan')}])
def test_invalid_checkpoint_metadata(root, tmp_path, weights):
  run_info = run(root, tmp_path, 'jax')
  run_info['weights'] = weights
  with pytest.raises(ValueError):
    compare.validate_metadata(run_info)
