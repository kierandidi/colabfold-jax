"""No model, weights or external inputs needed for the replay metadata checks."""

import json

import pytest
from dev.atomworks_matrix import cif_paths, replay


def inputs(root, name, engine='cuda', model='esmfold2'):
  source = root / f'{name}.cif'
  source.write_text(f'input for {name}\n')
  output = root / 'predictions'
  path = output / name / f'{name}_model.cif'
  path.parent.mkdir(parents=True)
  path.write_text(f'prediction for {name}\n')
  replay.save(source, path, engine=engine, model=model)
  return source, output, path


@pytest.mark.parametrize('engine', ['jax', 'cuda'])
@pytest.mark.parametrize('name', ['context', 'bare', 'linear_protein'])
def test_prediction_metadata(tmp_path, engine, name):
  source, output, path = inputs(tmp_path, name, engine)
  assert replay.load(source, output, engine=engine, model='esmfold2') == path
  with pytest.raises(FileExistsError):
    replay.save(source, path, engine=engine, model='esmfold2')


@pytest.mark.parametrize('fault', ['model', 'engine', 'seed', 'case', 'sha256', 'prediction_sha256'])
def test_reject_wrong_experiment(tmp_path, fault):
  source, output, path = inputs(tmp_path, 'context')
  bare, _, other = inputs(tmp_path, 'bare')
  receipt = path.with_suffix('.cif.json')
  if fault == 'sha256':
    source.write_bytes(bare.read_bytes())
  elif fault == 'prediction_sha256':
    path.write_bytes(other.read_bytes())
  else:
    record = json.loads(receipt.read_text())
    record[fault] = dict(model='esmfold2_fast', engine='jax', seed=True, case='bare')[fault]
    receipt.write_text(json.dumps(record))
  # The legacy switch must never bypass an existing but invalid receipt.
  with pytest.raises(ValueError, match=fault):
    replay.load(source, output, engine='cuda', model='esmfold2', allow_unverified=True)


@pytest.mark.parametrize('name,sidecar', cif_paths.SIDECARS.items())
def test_reject_wrong_alignment(tmp_path, name, sidecar):
  alignment = tmp_path / sidecar
  alignment.write_bytes(b'original')
  source, output, _ = inputs(tmp_path, name)
  alignment.write_bytes(b'changed')
  with pytest.raises(ValueError, match='sidecar_sha256'):
    replay.load(source, output, engine='cuda', model='esmfold2')


def test_legacy_missing_receipt(tmp_path):
  source, output, path = inputs(tmp_path, 'linear_protein')
  path.with_suffix('.cif.json').unlink()
  with pytest.raises(FileNotFoundError, match='metadata'):
    replay.load(source, output, engine='cuda', model='esmfold2')
  with pytest.warns(UserWarning, match='Unverified'):
    assert replay.load(source, output, engine='cuda', model='esmfold2', allow_unverified=True) == path


def test_duplicate_metadata_key(tmp_path):
  source, output, path = inputs(tmp_path, 'context')
  receipt = path.with_suffix('.cif.json')
  receipt.write_text('{"seed": 42,' + receipt.read_text()[1:])
  with pytest.raises(ValueError, match='Duplicate JSON key'):
    replay.load(source, output, engine='cuda', model='esmfold2')
