"""An unpacked language-tower cache is disposable, never required for loading."""
from pathlib import Path
import multiprocessing
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from alphafold3.model import esm


def _write_worker(cache, start):
  start.wait(timeout=10)
  esm._write_cache(cache, {'embed/weights': np.arange(4096)})


class EsmCacheTest(unittest.TestCase):

  def test_published_directory_admits_only_source_blob_readers(self):
    for source_mode, directory_mode in ((0o600, 0o700), (0o640, 0o750), (0o644, 0o755), (0o604, 0o705)):
      with self.subTest(source_mode=oct(source_mode)), tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / 'tower.bin.zst'
        source.write_bytes(b'permission source; no model weights needed')
        source.chmod(source_mode)
        cache = Path(directory) / 'tower.unpacked'
        previous_umask = os.umask(0o077)
        try:
          esm._write_cache(str(cache), {'embed/weights': np.arange(8)}, source_path=source)
        finally:
          os.umask(previous_umask)
        self.assertEqual(cache.stat().st_mode & 0o777, directory_mode)
        self.assertEqual(cache.stat().st_gid, source.stat().st_gid)
        for entry in cache.iterdir():
          self.assertEqual(entry.stat().st_mode & 0o777, source_mode)
          self.assertEqual(entry.stat().st_gid, source.stat().st_gid)
        # A new process reads the actual arrays without decompression or a JAX forward.
        code = ('import numpy as np; from alphafold3.model import esm; '
                'p = esm._read_cache(%r); '
                'np.testing.assert_array_equal(p["embed/weights"], np.arange(8))' % str(cache))
        subprocess.run([sys.executable, '-c', code], env=dict(os.environ, JAX_PLATFORMS='cpu'),
                       check=True, timeout=20)

  def test_group_is_preserved_only_when_group_access_differs(self):
    for mode in (0o600, 0o640, 0o644, 0o604):
      with self.subTest(mode=oct(mode)), tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / 'tower.bin.zst'
        source.write_bytes(b'permission source')
        source.chmod(mode)
        cache = Path(directory) / 'tower.unpacked'
        original_stat = os.stat
        source_stat = list(original_stat(source))
        source_stat[5] += 1  # Simulate an independently owned source group.

        def stat(path, *args, **kwargs):
          return os.stat_result(source_stat) if path == source else original_stat(path, *args, **kwargs)

        with mock.patch.object(esm.os, 'stat', side_effect=stat), mock.patch.object(esm.os, 'chown') as chown:
          esm._write_cache(str(cache), {'embed/weights': np.arange(8)}, source_path=source)
        if mode in (0o640, 0o604):
          self.assertEqual(len(chown.call_args_list), 3)
          self.assertEqual({Path(call.args[0]).name for call in chown.call_args_list[1:]},
                           {'embed__weights.npy', 'MANIFEST'})
          for call in chown.call_args_list:
            self.assertEqual(call.args[1:], (-1, source_stat[5]))
        else:
          chown.assert_not_called()
        np.testing.assert_array_equal(esm._read_cache(str(cache))['embed/weights'], np.arange(8))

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

  def test_concurrent_writers_recover_invalid_cache_and_delete_debris(self):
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
      # The damaged cache and the abandoned staging directory are gone, not kept: each is tower-sized.
      self.assertEqual(sorted(p.name for p in Path(directory).iterdir()), ['tower.unpacked', 'tower.unpacked.lock'])

if __name__ == '__main__':
  unittest.main()
