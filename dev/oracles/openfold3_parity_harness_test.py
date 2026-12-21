"""Regression tests for the OpenFold3 vendor_native_parity harness."""

import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

_ORACLES = Path(__file__).resolve().parent
_REPO = _ORACLES.parents[1]
for _p in (str(_REPO / 'src'), str(_REPO), str(_ORACLES)):
  if _p not in sys.path:
    sys.path.insert(0, _p)

import openfold3_upstream_runner as of3_runner
import vendor_native_parity as vnp


class OpenFold3ParityHarnessTest(unittest.TestCase):

  def test_vendor_env_enables_of3_045_msa_fixes_by_default(self):
    seen = {}

    def fake_run(cmd, *, capture_output, text, env, cwd):
      seen['env'] = dict(env)
      return types.SimpleNamespace(returncode=0, stdout='', stderr='')

    clean_env = {
        k: v for k, v in os.environ.items()
        if not k.startswith('OF3_DIAG_FIX_')
    }
    with (
        mock.patch.dict(os.environ, clean_env, clear=True),
        mock.patch.object(vnp.subprocess, 'run', side_effect=fake_run),
    ):
      vnp._vendor('openfold3', 'featurise', 'case.json', '/tmp/out')

    for flag in (
        'OF3_DIAG_FIX_PROFILE',
        'OF3_DIAG_FIX_DELETION',
        'OF3_DIAG_FIX_PAIRED',
    ):
      self.assertEqual(seen['env'].get(flag), '1', f'{flag} should default to 1')

  def test_vendor_env_respects_caller_opt_out_and_leaves_openbind0_untouched(self):
    seen = {}

    def fake_run(cmd, *, capture_output, text, env, cwd):
      seen['env'] = dict(env)
      return types.SimpleNamespace(returncode=0, stdout='', stderr='')

    clean_env = {
        k: v for k, v in os.environ.items()
        if not k.startswith('OF3_DIAG_FIX_')
    }
    clean_env['OF3_DIAG_FIX_PROFILE'] = '0'
    with (
        mock.patch.dict(os.environ, clean_env, clear=True),
        mock.patch.object(vnp.subprocess, 'run', side_effect=fake_run),
    ):
      vnp._vendor('openfold3', 'featurise', 'case.json', '/tmp/out')
    self.assertEqual(seen['env'].get('OF3_DIAG_FIX_PROFILE'), '0')
    self.assertEqual(seen['env'].get('OF3_DIAG_FIX_DELETION'), '1')
    self.assertEqual(seen['env'].get('OF3_DIAG_FIX_PAIRED'), '1')

    clean_env.pop('OF3_DIAG_FIX_PROFILE')
    with (
        mock.patch.dict(os.environ, clean_env, clear=True),
        mock.patch.object(vnp.subprocess, 'run', side_effect=fake_run),
    ):
      vnp._vendor('openbind0', 'featurise', 'case.json', '/tmp/out')
    for flag in (
        'OF3_DIAG_FIX_PROFILE',
        'OF3_DIAG_FIX_DELETION',
        'OF3_DIAG_FIX_PAIRED',
    ):
      self.assertNotIn(flag, seen['env'])

  def test_runner_env_flag_treats_zero_and_false_as_disabled(self):
    for val in ('', '0', 'false', 'False', 'no', 'NO'):
      with mock.patch.dict(os.environ, {'OF3_DIAG_FIX_PROFILE': val}, clear=False):
        self.assertFalse(of3_runner._env_flag('OF3_DIAG_FIX_PROFILE'), repr(val))
    for val in ('1', 'true', 'True', 'yes'):
      with mock.patch.dict(os.environ, {'OF3_DIAG_FIX_PROFILE': val}, clear=False):
        self.assertTrue(of3_runner._env_flag('OF3_DIAG_FIX_PROFILE'), repr(val))

  def test_blob_precision_row_reports_quantised_blobs_only(self):
    with tempfile.TemporaryDirectory() as tmp:
      d_int8 = Path(tmp) / 'int8'
      d_int8.mkdir()
      (d_int8 / 'openfold3.int8.bin.zst').write_bytes(b'')
      rows = vnp._blob_precision_row(str(d_int8))
      self.assertEqual(len(rows), 1)
      self.assertEqual(rows[0][0], 'weights')
      self.assertEqual(rows[0][2], 'INFO')
      self.assertIn('int8', rows[0][1])

      d_bf16 = Path(tmp) / 'bf16'
      d_bf16.mkdir()
      (d_bf16 / 'openfold3.bf16.bin.zst').write_bytes(b'')
      rows_bf = vnp._blob_precision_row(str(d_bf16))
      self.assertEqual(len(rows_bf), 1)
      self.assertIn('bf16', rows_bf[0][1])

      d_fp32 = Path(tmp) / 'fp32'
      d_fp32.mkdir()
      (d_fp32 / 'openfold3.bin.zst').write_bytes(b'')
      self.assertEqual(vnp._blob_precision_row(str(d_fp32)), [])


if __name__ == '__main__':
  unittest.main()
