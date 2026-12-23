"""Offline reference integrity and optional saved candidate regression."""
import json
import os
from pathlib import Path

import pytest
from dev.atomworks_matrix import compare

DEFAULT = Path(__file__).with_name('references') / 'boltz2' / 'manifest.json'
REFERENCE = compare.read_run(
    Path(os.environ.get('FOLD_REFERENCE', DEFAULT)), require_prediction_digest=True)
if REFERENCE['engine'] != 'upstream':
  raise ValueError('FOLD_REFERENCE must point to original predictions')
for case, entry in REFERENCE['cases'].items():
  if 'metrics' not in entry or 'failures' not in entry:
    raise ValueError(f'{case} needs recorded reference metrics and failures')


@pytest.mark.parametrize('name', sorted(REFERENCE['cases']))
def test_reference(saved_root, name):
  """Verify the stored output, including any original quality failures."""
  compare.score(saved_root, REFERENCE, name)


if 'FOLD_CANDIDATE' in os.environ:
  CANDIDATE = compare.read_run(
      Path(os.environ['FOLD_CANDIDATE']), require_prediction_digest=True)

  @pytest.mark.parametrize('name', sorted(REFERENCE['cases']))
  def test_candidate(saved_root, name, record_property):
    """Report each prediction independently. Shared upstream errors still fail."""
    limit = os.environ.get('FOLD_MAX_ATOM_RMSD')
    row, = compare.compare(saved_root, REFERENCE, CANDIDATE, case=name,
                           max_atom_rmsd=None if limit is None else float(limit))
    record_property(name, json.dumps(row, allow_nan=False))
    if compare.failed(row):
      details = {k: row[k] for k in (
          'new_failures', 'shared_failures', 'upstream_only_failures',
          'parity_failed', 'max_atom_rmsd', 'prediction_atom_rmsd',
          'prediction_mask_changes', 'prediction_stock_only_atoms',
          'prediction_port_only_atoms') if k in row}
      details['values (stock, port)'] = compare.failed_values(row)
      pytest.fail(json.dumps(details, indent=2, allow_nan=False))
