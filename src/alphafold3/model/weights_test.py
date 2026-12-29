"""Atomic weight downloads must survive concurrent and interrupted writers."""

from concurrent import futures
import datetime
from email.message import Message
from email.utils import format_datetime
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error

from alphafold3.model import weights


def _http_error(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
  headers = Message()
  if retry_after is not None:
    headers['Retry-After'] = retry_after
  return urllib.error.HTTPError(
      'https://example.invalid/model', code, 'err', headers, None
  )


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

  def test_retry_after_http_date_waits_for_parsed_delta(self):
    now = datetime.datetime(2026, 10, 1, 12, 0, 0, tzinfo=datetime.timezone.utc)
    retry_date = format_datetime(now + datetime.timedelta(seconds=17), usegmt=True)
    calls = 0
    slept = []

    def retrieve(url, filename, reporthook):
      nonlocal calls
      calls += 1
      if calls == 1:
        raise _http_error(429, retry_date)
      Path(filename).write_bytes(b'ok')

    with tempfile.TemporaryDirectory() as directory:
      destination = Path(directory) / 'model.bin.zst'
      with (
          mock.patch.object(weights.urllib.request, 'urlretrieve', retrieve),
          mock.patch.object(weights.time, 'time', return_value=now.timestamp()),
          mock.patch.object(weights.time, 'sleep', side_effect=slept.append),
      ):
        weights._download('https://example.invalid/model', str(destination),
                          log=lambda _: None)
      self.assertEqual(destination.read_bytes(), b'ok')
      self.assertEqual(calls, 2)
      self.assertEqual(len(slept), 1)
      self.assertAlmostEqual(slept[0], 17.0, places=5)

  def test_retry_after_past_date_and_negative_seconds_clamp_to_zero(self):
    now = datetime.datetime(2026, 10, 1, 12, 0, 0, tzinfo=datetime.timezone.utc)
    past_date = format_datetime(now - datetime.timedelta(seconds=30), usegmt=True)
    errors = [_http_error(503, past_date), _http_error(429, '-12')]
    slept = []

    def retrieve(url, filename, reporthook):
      if errors:
        raise errors.pop(0)
      Path(filename).write_bytes(b'ok')

    with tempfile.TemporaryDirectory() as directory:
      destination = Path(directory) / 'model.bin.zst'
      with (
          mock.patch.object(weights.urllib.request, 'urlretrieve', retrieve),
          mock.patch.object(weights.time, 'time', return_value=now.timestamp()),
          mock.patch.object(weights.time, 'sleep', side_effect=slept.append),
      ):
        weights._download('https://example.invalid/model', str(destination),
                          log=lambda _: None)
      self.assertEqual(destination.read_bytes(), b'ok')
      self.assertEqual(slept, [0.0, 0.0])

  def test_retry_after_malformed_and_nonfinite_fall_back_to_delay(self):
    errors = [_http_error(429, 'not-a-valid-date'), _http_error(429, 'nan'), _http_error(429, '12')]
    slept = []

    def retrieve(url, filename, reporthook):
      if errors:
        raise errors.pop(0)
      Path(filename).write_bytes(b'ok')

    with tempfile.TemporaryDirectory() as directory:
      destination = Path(directory) / 'model.bin.zst'
      with (
          mock.patch.object(weights.urllib.request, 'urlretrieve', retrieve),
          mock.patch.object(weights.time, 'sleep', side_effect=slept.append),
      ):
        weights._download('https://example.invalid/model', str(destination),
                          log=lambda _: None)
      self.assertEqual(destination.read_bytes(), b'ok')
      self.assertEqual(slept, [5.0, 10.0, 12.0])


if __name__ == '__main__':
  unittest.main()
