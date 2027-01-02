"""Unit tests for vendor_native_parity s_inputs layout and error handling."""

from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

_ORACLES = Path(__file__).resolve().parent
_REPO = _ORACLES.parents[1]
for _p in (str(_REPO / 'src'), str(_REPO), str(_ORACLES)):
  if _p not in sys.path:
    sys.path.insert(0, _p)

import vendor_native_parity as vnp


class VendorNativeParityTest(unittest.TestCase):

  def test_s_inputs_to_ours_preserves_protenix_dn_trailing_columns(self):
    x = np.arange(3 * 449, dtype=np.float32).reshape(3, 449)
    for model in ('protenix1', 'protenix2', 'mol1', 'opendde', 'opendde_v2'):
      out = vnp._s_inputs_to_ours(model, x)
      self.assertEqual(out.shape, (3, 449), model)
      # Trailing columns carry OF3/Protenix class 30 (DN) restype and profile.
      np.testing.assert_array_equal(out[:, 447], x[:, 384 + 30])
      np.testing.assert_array_equal(out[:, 448], x[:, 416 + 30])
      # Deletion mean and 384 atom-pooled channels stay in AF3 positions.
      np.testing.assert_array_equal(out[:, 62], x[:, 448])
      np.testing.assert_array_equal(out[:, 63:447], x[:, :384])

  def test_s_inputs_to_ours_keeps_447_for_non_dn_449_models(self):
    x = np.arange(2 * 449, dtype=np.float32).reshape(2, 449)
    for model in ('openfold3', 'openbind0', 'rosettafold3'):
      out = vnp._s_inputs_to_ours(model, x)
      self.assertEqual(out.shape, (2, 447), model)

  def test_main_handles_empty_message_exception_without_index_error(self):
    base = {'name': 'base', 'sequences': []}
    fake_cases = {
        'protein': dict(base, name='protein'),
        'ligand_smiles': dict(base, name='ligand_smiles'),
        'ligand_ccd': dict(base, name='ligand_ccd'),
        'heterodimer': dict(base, name='heterodimer'),
    }
    with (
        mock.patch.object(vnp.P, 'cases', return_value=fake_cases),
        mock.patch.object(vnp, 'run_case', side_effect=AssertionError()),
    ):
      rc = vnp.main(['protenix2', 'protein'])
    self.assertEqual(rc, 1)


if __name__ == '__main__':
  unittest.main()
