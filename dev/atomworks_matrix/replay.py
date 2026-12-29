"""Bind each generated CIF to its inputs for subsequent weight-free replay."""

import hashlib
import json
import warnings

from dev.atomworks_matrix import cif_paths


def read_json(path):
  """A repeated case or setting must not silently overwrite the first value."""
  def unique(items):
    obj = {}
    for key, value in items:
      if key in obj:
        raise ValueError(f'Duplicate JSON key {key!r} in {path}')
      obj[key] = value
    return obj

  return json.loads(path.read_text(), object_pairs_hook=unique)


def _digest(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def metadata(source, prediction, *, engine, model):
  """Both standalone generators run a single seed, 1."""
  name = cif_paths.case_name(source)
  entry = dict(engine=engine, model=model, seed=1, case=name,
               sha256=_digest(source), prediction_sha256=_digest(prediction))
  if name in cif_paths.SIDECARS:
    entry['sidecar_sha256'] = _digest(source.parent / cif_paths.SIDECARS[name])
  return entry


def save(source, prediction, *, engine, model):
  entry = metadata(source, prediction, engine=engine, model=model)
  with prediction.with_name(prediction.name + '.json').open('x') as f:
    json.dump(entry, f, indent=2)
    f.write('\n')


def load(source, output, *, engine, model, allow_unverified=False):
  """Verify the expected case before scoring, including both dimer crop arms."""
  name = cif_paths.case_name(source)
  prediction = cif_paths.find(output / name, f'{name}_model')
  receipt = prediction.with_name(prediction.name + '.json')
  if allow_unverified and not receipt.exists() and not receipt.is_symlink():
    warnings.warn(f'Unverified prediction for {name}. Cannot check model or inputs.', stacklevel=2)
    return prediction
  verify_receipt(source, prediction, engine=engine, model=model, seed=1)
  return prediction


def verify_receipt(source, prediction, *, engine, model, seed):
  """Check the receipt adjacent to the exact file chosen for replay."""
  name = cif_paths.case_name(source)
  receipt = prediction.with_name(prediction.name + '.json')
  if not receipt.is_file():
    raise FileNotFoundError(
        f'Missing prediction metadata {receipt}. For older CIFs only, '
        'set FOLD_MATRIX_ALLOW_UNVERIFIED=1 for a geometry-only check.')
  expected = metadata(source, prediction, engine=engine, model=model)
  if seed != expected['seed']:
    raise ValueError(f'{name} prediction metadata mismatch for seed')
  actual = read_json(receipt)
  if not isinstance(actual, dict) or actual.keys() != expected.keys():
    raise ValueError(f'{name} has invalid prediction metadata fields')
  for key, value in expected.items():
    if type(actual[key]) is not type(value) or actual[key] != value:
      raise ValueError(f'{name} prediction metadata mismatch for {key}')
