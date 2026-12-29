"""Compare stock and ported predictions scored against the same annotated input."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from dev.atomworks_matrix import cases, cif_paths, quality, replay


read_json = replay.read_json
SIDECARS = cif_paths.SIDECARS
SAVED_CASES = (*cases.CASES, *cif_paths.CROPS)


def validate_metadata(run):
  if not isinstance(run, dict):
    raise ValueError('Expected a run metadata object')
  if not isinstance(run.get('settings'), dict):
    raise ValueError('Expected a settings object')
  # Reject NaN, infinities and overflow such as 1e999, even in nested settings.
  json.dumps(run['settings'], allow_nan=False)
  for key in ('engine', 'model', 'revision'):
    if not isinstance(run.get(key), str) or not run[key].strip():
      raise ValueError(f'Expected a nonempty {key}')
  weights = run.get('weights')
  if not isinstance(weights, (str, dict, list)) or not weights or (
      isinstance(weights, str) and not weights.strip()):
    raise ValueError('Expected a nonempty checkpoint identifier in weights')
  json.dumps(weights, allow_nan=False)
  if not run['settings']:
    raise ValueError('Expected nonempty settings')
  if type(run.get('seed')) is not int:
    raise ValueError('Expected an integer seed')


def read_run(path, *, require_prediction_digest=False):
  run = read_json(path)
  validate_metadata(run)
  if not isinstance(run.get('cases'), dict) or not run['cases']:
    raise ValueError(f'{path} needs a nonempty cases object')
  for name, entry in run['cases'].items():
    if name not in SAVED_CASES:
      raise ValueError(f'Unknown case {name}')
    if require_prediction_digest and not entry.get('prediction_sha256'):
      raise ValueError(f'{name} requires a prediction digest in prediction_sha256')
    if name in SIDECARS and not entry.get('sidecar_sha256'):
      raise ValueError(f'{name} requires an alignment digest in sidecar_sha256')
    entry['prediction'] = path.parent / entry['prediction']
  return run


def _verified_paths(root, run, name):
  entry = run['cases'][name]
  source = cif_paths.source(root, name)
  if hashlib.sha256(source.read_bytes()).hexdigest() != entry['sha256']:
    raise ValueError(f'{name} source digest mismatch')
  if 'sidecar_sha256' in entry:
    if (name not in SIDECARS or hashlib.sha256(
        (root / SIDECARS[name]).read_bytes()).hexdigest() != entry['sidecar_sha256']):
      raise ValueError(f'{name} alignment digest mismatch')
  prediction = entry['prediction']
  if ('prediction_sha256' in entry and
      hashlib.sha256(prediction.read_bytes()).hexdigest() != entry['prediction_sha256']):
    raise ValueError(f'{name} prediction digest mismatch')
  receipt = prediction.with_name(prediction.name + '.json')
  if receipt.exists() or receipt.is_symlink():
    replay.verify_receipt(source, prediction, engine=run['engine'], model=run['model'], seed=run['seed'])
  return source, prediction


def _verify_recorded(name, entry, metrics, failures):
  """A selected candidate must check the original scores even under pytest -k."""
  if sorted(failures) != entry.get('failures'):
    raise ValueError(f'{name} recorded failures differ from replay')
  saved = entry.get('metrics')
  if not isinstance(saved, dict) or saved.keys() != metrics.keys():
    raise ValueError(f'{name} recorded metric names differ from replay')
  for key, actual in metrics.items():
    expected = saved[key]
    if type(expected) is int:
      matches = actual == expected
    else:
      matches = (type(expected) is float and math.isfinite(expected)
                 and abs(actual - expected) <= max(1e-5, 1e-5 * abs(expected)))
    if not matches:
      raise ValueError(f'{name} recorded {key}={expected!r} differs from replay {actual!r}')


def score(root, run, name):
  """Check every file used, including dependencies of individually selected cases."""
  source, prediction = _verified_paths(root, run, name)
  metrics, failed = quality.measure(source, prediction, run['model'])
  if name == '1arx_custom_hem':
    if '1arx' not in run['cases']:
      raise ValueError('Comparing 1arx_custom_hem also requires 1arx')
    builtin_source, builtin = _verified_paths(root, run, '1arx')
    protein, heme = quality.heme_rmsds(builtin_source, builtin, prediction)
    metrics.update(alias_protein_rmsd=protein, alias_heme_rmsd=heme)
    if not protein < .02:
      failed.append('alias_protein_rmsd')
    if not heme < .03:
      failed.append('alias_heme_rmsd')

  # Geometry-only examples have no crystal RMSD cutoff. Record C-alpha error
  # independently so a displaced chain or lost template cannot go unnoticed.
  reference = quality.read_annotated_structure(source).atom_array
  quality.ensure_annotations(reference, 'is_protein')
  # The 9FM7 chain includes residues with no deposited coordinates. Restrict
  # this fit to observed sites. measure() still requires every predicted CA.
  ca = reference.is_protein & (reference.atom_name == 'CA') & np.isfinite(reference.coord).all(axis=1)
  metrics['ca_sites'] = int(ca.sum())
  if ca.sum() >= 3:
    predicted = quality.match_prediction(reference, prediction)
    delta = quality.fit(reference, predicted, ca)[ca] - reference.coord[ca]
    metrics['ca_rmsd'] = float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))
  if not all(np.isfinite(value) for value in metrics.values()):
    raise ValueError(f'{name} has a non-finite metric')
  entry = run['cases'][name]
  if 'metrics' in entry or 'failures' in entry:
    _verify_recorded(name, entry, metrics, failed)
  return metrics, failed


def prediction_distances(source, stock_path, port_path):
  """Fit predictions directly, keeping one rigid transform across all chains."""
  reference = quality.read_annotated_structure(source).atom_array
  quality.ensure_annotations(reference, 'is_protein', 'is_nucleic_acid')
  stock_sites, port_sites = set(), set()
  original = quality.match_prediction(reference, stock_path, observed=stock_sites)
  predicted = quality.match_prediction(reference, port_path, observed=port_sites)
  left = np.isfinite(original.coord).all(axis=1)
  right = np.isfinite(predicted.coord).all(axis=1)
  common = left & right

  def distance(mask):
    if mask.sum() < 3:
      return None
    delta = quality.fit(original, predicted, mask)[mask] - original.coord[mask]
    value = float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))
    if not np.isfinite(value):
      raise ValueError(f'{source} has a non-finite prediction distance')
    return value

  ca = ((reference.atom_name == 'CA') & reference.is_protein
        & np.isfinite(reference.coord).all(axis=1))
  metrics = dict(
      prediction_ca_rmsd=distance(ca),
      prediction_atom_rmsd=distance(common),
      prediction_common_atoms=int(common.sum()),
      prediction_mask_changes=int((left != right).sum()),
      prediction_stock_only_atoms=len(stock_sites - port_sites),
      prediction_port_only_atoms=len(port_sites - stock_sites),
      prediction_shared_extra_atoms=len(stock_sites & port_sites) - int(common.sum()),
  )
  # For nucleic acid targets, a protein-only fit can miss the entire error.
  # Use the same equivalent phosphate names as in the crystal comparisons.
  name = cif_paths.case_name(source)
  if name in quality.NUCLEIC_TARGETS:
    value = quality.accuracy(name, original, predicted)['rmsd']
    if not np.isfinite(value):
      raise ValueError(f'{source} has a non-finite nucleic acid distance')
    metrics['prediction_nucleic_rmsd'] = value
  return metrics


def prediction_distance(source, stock_path, port_path):
  """C-alpha distance on the resolved reference sites."""
  return prediction_distances(source, stock_path, port_path)['prediction_ca_rmsd']


def _same_settings(a, b):
  """JSON booleans differ from numbers, even inside nested arrays and objects."""
  if isinstance(a, dict):
    return (isinstance(b, dict) and a.keys() == b.keys()
            and all(_same_settings(a[k], b[k]) for k in a))
  if isinstance(a, list):
    return (isinstance(b, list) and len(a) == len(b)
            and all(_same_settings(x, y) for x, y in zip(a, b, strict=True)))
  return isinstance(a, bool) == isinstance(b, bool) and a == b


def compare(root, stock, port, *, max_atom_rmsd=None, case=None):
  """No inner join. The manifests must declare the exact same experiment."""
  if max_atom_rmsd is not None and (
      type(max_atom_rmsd) not in (int, float) or not np.isfinite(max_atom_rmsd)
      or max_atom_rmsd < 0):
    raise ValueError('Expected a finite nonnegative atom RMSD limit')
  for run in (stock, port):
    validate_metadata(run)
  if stock['engine'] != 'upstream' or port['engine'] not in ('jax', 'cuda'):
    raise ValueError('Expected upstream followed by jax or cuda')
  for key in ('model', 'seed'):
    if stock[key] != port[key]:
      raise ValueError(f'Runs differ in {key}')
  if not _same_settings(stock['settings'], port['settings']):
    raise ValueError('Runs differ in settings')
  if not stock['cases'] or stock['cases'].keys() != port['cases'].keys():
    raise ValueError('Runs must include the same nonempty set of cases')
  if case is not None and case not in stock['cases']:
    raise ValueError(f'Case {case} missing from the run')
  names = sorted(stock['cases']) if case is None else [case]
  for name in names:
    if stock['cases'][name]['prediction'].samefile(port['cases'][name]['prediction']):
      raise ValueError(f'{name} points both arms at the same prediction')
    original, native_failed = score(root, stock, name)
    candidate, port_failed = score(root, port, name)
    row = {
        'case': name, 'upstream': original, 'port': candidate,
        **prediction_distances(
            cif_paths.source(root, name), stock['cases'][name]['prediction'],
            port['cases'][name]['prediction']),
        'delta': {k: candidate[k] - original[k] for k in original},
        'new_failures': sorted(set(port_failed) - set(native_failed)),
        'shared_failures': sorted(set(port_failed) & set(native_failed)),
        'upstream_only_failures': sorted(set(native_failed) - set(port_failed)),
    }
    if max_atom_rmsd is not None:
      value = row['prediction_atom_rmsd']
      row['max_atom_rmsd'] = max_atom_rmsd
      row['parity_failed'] = bool(
          row['prediction_mask_changes'] or row['prediction_stock_only_atoms']
          or row['prediction_port_only_atoms'] or value is None or value > max_atom_rmsd)
    yield row


def failed_values(row):
  """Show the original and candidate values even when they failed the same bound."""
  keys = row['new_failures'] + row['shared_failures'] + row['upstream_only_failures']
  return {k: (row['upstream'][k], row['port'][k]) for k in keys}


def failed(row):
  return bool(row['new_failures'] or row['shared_failures'] or row.get('parity_failed'))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('root', type=Path)
  parser.add_argument('upstream', type=Path)
  parser.add_argument('port', type=Path)
  parser.add_argument('--max-atom-rmsd', type=float,
                      help='Require identical sites and bound the fixture atom RMSD in Å')
  args = parser.parse_args()
  runs = [read_run(p, require_prediction_digest=True) for p in (args.upstream, args.port)]
  rows = list(compare(args.root, *runs, max_atom_rmsd=args.max_atom_rmsd))
  info = [{k: v for k, v in run.items() if k != 'cases'} for run in runs]
  print(json.dumps(dict(runs=info, results=rows), indent=2, allow_nan=False))
  return int(any(map(failed, rows)))


if __name__ == '__main__':
  raise SystemExit(main())
