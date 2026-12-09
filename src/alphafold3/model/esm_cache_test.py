"""An unpacked language-tower cache is disposable, never required for loading."""
from pathlib import Path
import multiprocessing
import tempfile
import unittest
from unittest import mock

import numpy as np

from alphafold3.model import esm


def _write_worker(cache, start):
  start.wait(timeout=10)
  esm._write_cache(cache, {'embed/weights': np.arange(4096)})


class EsmCacheTest(unittest.TestCase):

  def test_truncated_array_is_cache_miss(self):
    with tempfile.TemporaryDirectory() as directory:
      cache = Path(directory) / 'tower.unpacked'
      cache.mkdir()
      (cache / 'MANIFEST').write_text('embed/weights')
      (cache / 'embed__weights.npy').write_bytes(b'\x93NUMPY')
      self.assertIsNone(esm._read_cache(str(cache)))

  def test_removed_array_during_read_is_cache_miss(self):
    with tempfile.TemporaryDirectory() as directory:
      cache = str(Path(directory) / 'tower.unpacked')
      esm._write_cache(cache, {'embed/weights': np.arange(8)})
      load = np.load

      def removed(path, **kwargs):
        Path(path).unlink()
        return load(path, **kwargs)

      with mock.patch.object(esm.np, 'load', removed):
        self.assertIsNone(esm._read_cache(cache))

  def test_late_writer_reuses_complete_cache(self):
    with tempfile.TemporaryDirectory() as directory:
      cache = str(Path(directory) / 'tower.unpacked')
      params = {'embed/weights': np.arange(8)}
      esm._write_cache(cache, params)
      # Another worker completed while this caller was decompressing. It must
      # reuse that publication rather than unlink files readers may be opening.
      with mock.patch.object(esm.np, 'save', side_effect=AssertionError('rewrote complete cache')):
        esm._write_cache(cache, params)
      np.testing.assert_array_equal(esm._read_cache(cache)['embed/weights'], params['embed/weights'])

  def test_concurrent_writers_preserve_orphan_and_recover_invalid_cache(self):
    with tempfile.TemporaryDirectory() as directory:
      cache = Path(directory) / 'tower.unpacked'
      cache.mkdir()
      (cache / 'MANIFEST').write_text('embed/weights')
      (cache / 'embed__weights.npy').write_bytes(b'truncated')
      orphan = Path(str(cache) + '.partial.abandoned')
      orphan.mkdir()
      (orphan / 'evidence').write_text('interrupted writer')
      context = multiprocessing.get_context('spawn')
      start = context.Event()
      workers = [context.Process(target=_write_worker, args=(str(cache), start))
                 for _ in range(3)]
      for worker in workers:
        worker.start()
      start.set()
      try:
        for worker in workers:
          worker.join(timeout=20)
          self.assertEqual(worker.exitcode, 0)
      finally:
        for worker in workers:
          if worker.is_alive():
            worker.terminate()
            worker.join()
      np.testing.assert_array_equal(esm._read_cache(str(cache))['embed/weights'], np.arange(4096))
      quarantined = list(Path(directory).glob('tower.unpacked.invalid.*'))
      self.assertEqual(len(quarantined), 1)
      self.assertEqual((quarantined[0] / 'embed__weights.npy').read_bytes(), b'truncated')
      self.assertEqual((orphan / 'evidence').read_text(), 'interrupted writer')


if __name__ == '__main__':
  unittest.main()
