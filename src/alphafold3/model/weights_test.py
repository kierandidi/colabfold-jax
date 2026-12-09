"""Atomic weight downloads must survive concurrent and interrupted writers."""

from concurrent import futures
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from alphafold3.model import weights


class DownloadTest(unittest.TestCase):

  def test_concurrent_downloads_publish_complete_file(self):
    with tempfile.TemporaryDirectory() as directory:
      destination = Path(directory) / 'model.bin.zst'
      barrier = threading.Barrier(2)
      content = b'complete compressed model bytes'

      def retrieve(url, filename, reporthook):
        Path(filename).write_bytes(content)
        barrier.wait(timeout=5)

      with mock.patch.object(weights.urllib.request, 'urlretrieve', retrieve):
        with futures.ThreadPoolExecutor(max_workers=2) as pool:
          jobs = [pool.submit(weights._download, 'https://example.invalid/model',
                              str(destination), log=lambda _: None)
                  for _ in range(2)]
          for job in jobs:
            job.result(timeout=10)
      self.assertEqual(destination.read_bytes(), content)
      self.assertEqual(list(Path(directory).iterdir()), [destination])

  def test_failed_download_preserves_destination_and_cleans_temporary(self):
    with tempfile.TemporaryDirectory() as directory:
      destination = Path(directory) / 'model.bin.zst'
      destination.write_bytes(b'previous complete file')

      def interrupted(url, filename, reporthook):
        Path(filename).write_bytes(b'partial')
        raise OSError('connection interrupted')

      with mock.patch.object(weights.urllib.request, 'urlretrieve', interrupted):
        with self.assertRaisesRegex(OSError, 'connection interrupted'):
          weights._download('https://example.invalid/model', str(destination),
                            log=lambda _: None)
      self.assertEqual(destination.read_bytes(), b'previous complete file')
      self.assertEqual(list(Path(directory).iterdir()), [destination])


if __name__ == '__main__':
  unittest.main()
