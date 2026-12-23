"""Score existing CIFs and save a new manifest. Never starts an inference job."""

import argparse
import hashlib
import json
from pathlib import Path

from dev.atomworks_matrix import cif_paths, compare


def _digest(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def record(root, directory, metadata, names):
  """Read only explicit case names so missing outputs cannot go unnoticed."""
  if metadata.get('engine') not in ('upstream', 'jax', 'cuda'):
    raise ValueError('Expected an upstream, jax or cuda engine')
  if 'cases' in metadata or not names or len(names) != len(set(names)):
    raise ValueError('Supply a nonempty list of unique cases separately')
  run = {**metadata, 'cases': {}}
  compare.validate_metadata(run)
  dest = directory / 'manifest.json'
  if dest.exists():
    raise FileExistsError(dest)
  for name in names:
    if name not in compare.SAVED_CASES:
      raise ValueError(f'Unknown case {name}')
    source = cif_paths.source(root, name)
    path = cif_paths.find(directory / name, f'{name}_model')
    if source.samefile(path):
      raise ValueError(f'{name} uses the fixture itself as the prediction')
    entry = dict(prediction=path, sha256=_digest(source), prediction_sha256=_digest(path))
    if name in compare.SIDECARS:
      entry['sidecar_sha256'] = _digest(root / compare.SIDECARS[name])
    run['cases'][name] = entry
  # Collect every path before scoring. Heme alias scoring also reads 1arx.
  for name, entry in run['cases'].items():
    metrics, failures = compare.score(root, run, name)
    entry.update(metrics=metrics, failures=sorted(failures))
  for entry in run['cases'].values():
    entry['prediction'] = str(entry['prediction'].relative_to(directory))
  payload = json.dumps(run, indent=2, allow_nan=False) + '\n'
  with dest.open('x') as handle:
    handle.write(payload)
  return dest


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('root', type=Path, help='directory containing the annotated sources')
  parser.add_argument('directory', type=Path, help='directory containing saved outputs')
  parser.add_argument('metadata', type=Path, help='run JSON without a cases field')
  parser.add_argument('cases', nargs='+', choices=sorted(compare.SAVED_CASES))
  args = parser.parse_args()
  print(record(args.root, args.directory, compare.read_json(args.metadata), args.cases))


if __name__ == '__main__':
  main()
