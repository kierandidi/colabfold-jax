"""Regression tests for atomic CCD cache updates and recovery."""

from concurrent import futures
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from alphafold3.constants import chemical_components as cc
import msgpack


class ChemicalComponentsIoTest(unittest.TestCase):

  def setUp(self):
    self.directory = tempfile.TemporaryDirectory()
    self.addCleanup(self.directory.cleanup)
    self.path = Path(self.directory.name) / 'ccd.msgpack'

  def test_threaded_writers_publish_complete_files(self):
    ready = threading.Barrier(2)
    payloads = (b'A' * 8192, b'B' * 16384)

    def publish(payload):
      def write(handle):
        ready.wait(timeout=10)
        handle.write(payload)
      cc.write_atomic(self.path, write)

    with futures.ThreadPoolExecutor(max_workers=2) as pool:
      list(pool.map(publish, payloads))
    self.assertIn(self.path.read_bytes(), payloads)
    self.assertEqual(list(self.path.parent.iterdir()), [self.path])

  def test_published_file_has_the_umask_mode_not_mkstemps_0600(self):
    import os
    old = os.umask(0o027)
    try:
      cc.write_atomic(self.path, lambda handle: handle.write(b'x'))
    finally:
      os.umask(old)
    self.assertEqual(self.path.stat().st_mode & 0o777, 0o640)

  def test_failed_write_preserves_existing_file_and_cleans_staging(self):
    self.path.write_bytes(b'complete CCD')

    def interrupted(handle):
      handle.write(b'partial replacement')
      self.assertEqual(self.path.read_bytes(), b'complete CCD')
      raise OSError('interrupted input stream')

    with self.assertRaisesRegex(OSError, 'interrupted input stream'):
      cc.write_atomic(self.path, interrupted)
    self.assertEqual(self.path.read_bytes(), b'complete CCD')
    self.assertEqual(list(self.path.parent.iterdir()), [self.path])
    cc.write_atomic(self.path, lambda handle: handle.write(b'retried CCD'))
    self.assertEqual(self.path.read_bytes(), b'retried CCD')

  def test_replacement_during_index_open_keeps_offsets_and_data_together(self):
    old = {'ALA': {'_chem_comp.id': ['ALA']}}
    new = {'GLY': {'_chem_comp.id': ['GLY']}, 'ALA': {'_chem_comp.id': ['ALA']}}
    cc.write_ccd_index(old, self.path)
    original_loads = cc.marshal.loads
    replaced = False

    def replace_after_offsets(data):
      nonlocal replaced
      result = original_loads(data)
      if not replaced:
        replaced = True
        cc.write_ccd_index(new, self.path)
      return result

    with mock.patch.object(cc.marshal, 'loads', side_effect=replace_after_offsets):
      indexed = cc._read_index(self.path)
    self.assertIsNotNone(indexed)
    self.assertEqual(dict(indexed), old)
    self.assertEqual(dict(cc._read_index(self.path)), new)

  def test_existing_reader_survives_index_replacement(self):
    old = {'ALA': {'_chem_comp.id': ['ALA']}}
    new = {'GLY': {'_chem_comp.id': ['GLY']}}
    cc.write_ccd_index(old, self.path)
    indexed = cc._read_index(self.path)
    cc.write_ccd_index(new, self.path)
    self.assertEqual(dict(indexed), old)
    self.assertEqual(dict(cc._read_index(self.path)), new)

  def test_truncated_index_recovers_from_complete_msgpack(self):
    expected = {'ALA': {'_chem_comp.id': ['ALA']}}
    self.path.write_bytes(msgpack.packb(expected))
    index = Path(f'{self.path}.index')
    index.write_bytes(b'partial')
    self.assertEqual(dict(cc.Ccd(self.path)), expected)
    self.assertEqual(dict(cc._read_index(self.path)), expected)
    cc._load_ccd_msgpack_cached.cache_clear()


if __name__ == '__main__':
  unittest.main()
