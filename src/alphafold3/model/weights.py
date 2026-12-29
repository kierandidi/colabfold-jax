# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0. To view a copy of
# this license, visit https://creativecommons.org/licenses/by-nc-sa/4.0/

"""Fetching converted weights, so a first run needs no manual download.

A model's blob is converted offline (see `converters/`) and published; this
pulls that published blob, and its shape manifest, straight to disk. Plain HTTPS
rather than huggingface_hub: it is two files by exact name, and a run should not
need another dependency to get them.

AlphaFold 3's own parameters are deliberately not fetchable. DeepMind requires
you to request them, and it is not ours to redistribute -- point --model_dir at
your own copy.
"""

from __future__ import annotations

import datetime
import email.utils
import glob
import math
import os
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request

from alphafold3.model import model_config
from alphafold3.model import model_registry


_HF_URL = 'https://huggingface.co/{repo}/resolve/main/{file}'

# Six tries: 5 s, 10 s, 20 s, 40 s, 80 s between them, so a rate limit has
# about three minutes to clear before the run gives up and says why.
_DOWNLOAD_ATTEMPTS = 6


def default_dir(model_name: str, precision: str = 'fp32') -> str:
  """Where a fetched model lands when no --model_dir says otherwise.

  Each precision gets its own directory. params.select_model_files picks the
  blob out of a directory by filename, and `x.bin.zst` beside `x.int8.bin.zst`
  is two candidates for one slot -- so keeping them apart is what makes
  --weights_precision mean anything. float32 keeps the original path, so an
  existing cache is still found.
  """
  root = os.environ.get('AF3_WEIGHTS_DIR') or os.path.join(
      os.path.expanduser('~'), '.cache', 'alphafold3', 'weights')
  suffix = '' if precision == 'fp32' else f'-{precision}'
  return os.path.join(root, model_name + suffix)


def _download(url: str, dst: str, log=print) -> None:
  log(f'downloading {url}\n         -> {dst}')
  # Each caller owns its staging file. A fixed .part name lets simultaneous
  # workers truncate or rename one another's download.
  fd, tmp = tempfile.mkstemp(prefix=os.path.basename(dst) + '.part.',
                             dir=os.path.dirname(dst) or '.')
  os.close(fd)
  try:
    _download_to_temporary(url, tmp, log)
    os.replace(tmp, dst)
  finally:
    if os.path.exists(tmp):
      os.remove(tmp)


def _parse_retry_after(header: str | None, fallback: float) -> float:
  """Parse RFC 9110 Retry-After (delta-seconds or HTTP-date); fall back on error."""
  if not header:
    return fallback
  raw = header.strip()
  if not raw:
    return fallback
  try:
    secs = float(raw)
  except ValueError:
    pass
  else:
    if math.isfinite(secs):
      return max(0.0, secs)
    return fallback
  try:
    dt = email.utils.parsedate_to_datetime(raw)
  except (TypeError, ValueError, IndexError, OverflowError):
    return fallback
  if dt is None:
    return fallback
  if dt.tzinfo is None:
    dt = dt.replace(tzinfo=datetime.timezone.utc)
  return max(0.0, dt.timestamp() - time.time())


def _download_to_temporary(url: str, tmp: str, log) -> None:

  def hook(blocks, bsize, total):
    if total and total > 0:
      pct = min(100.0, 100.0 * blocks * bsize / total)
      sys.stderr.write(f'\r  {pct:5.1f}%  ({blocks * bsize >> 20} / '
                       f'{total >> 20} MB)')
      sys.stderr.flush()

  # RETRY, because HuggingFace rate-limits. A Colab VM shares an anonymous
  # egress IP with everyone else on that host, and `HTTP Error 429: Too Many
  # Requests` came back in under a second on 2026-09-17 -- which, fetched in
  # the background by the notebook, looked like an indefinite hang rather than
  # a failure. 429 and 5xx are transient by definition, so wait and ask again;
  # honour Retry-After when the server sends one. A 404 is not retried.
  delay = 5.0
  for attempt in range(1, _DOWNLOAD_ATTEMPTS + 1):
    try:
      urllib.request.urlretrieve(url, tmp, reporthook=hook)
      break
    except urllib.error.HTTPError as err:
      if err.code not in (429, 500, 502, 503, 504) or attempt == _DOWNLOAD_ATTEMPTS:
        raise
      header = err.headers.get('Retry-After') if err.headers else None
      wait = _parse_retry_after(header, delay)
      sys.stderr.write('\n')
      log(f'  HTTP {err.code} from the weights host; retrying in {wait:.0f} s '
          f'(attempt {attempt} of {_DOWNLOAD_ATTEMPTS - 1})')
      time.sleep(wait)
      delay = min(delay * 2, 120.0)
      if os.path.exists(tmp):
        os.remove(tmp)
  sys.stderr.write('\n')


# Companion artifacts a model needs beside its blob. ESMFold2's LM shim turns
# ESM-C's hidden states into the pair representation its trunk reads; it is
# 3.7 MB, and without it the ESM-C path raises on the first fold. The tower
# ITSELF is fetched on demand by alphafold3.model.esm, because it is 5.5 GB and
# ESMFold2 also runs from an MSA.
_COMPANIONS = {m: ('%s.lm.npz' % m,) for m in model_config.ESMFOLD2_FAMILY}


def ensure_weights(model_name: str, model_dir=None, *, download=True,
                   precision='fp32', log=print) -> str:
  """Make `model_name`'s converted weights exist on disk; return their directory.

  Idempotent: a directory that already holds the wanted blob is left alone,
  which is every run after the first.

  precision picks which published form to fetch. float32 is the default and the
  only one that existed before; 'fp16' and 'int8' are smaller downloads of the
  same weights (converters/quantise.py), which the loader expands on read. The
  existence check is precision-aware on purpose: a directory holding the
  float32 blob must not satisfy a request for int8, or --weights_precision
  would silently do nothing.
  """
  spec = model_registry.get(model_name)
  model_dir = os.path.expanduser(
      str(model_dir or default_dir(spec.name, precision)))
  from alphafold3.model import params

  wanted = spec.weights_file_for(precision)
  try:
    # Use the loader's rules, including plain .bin and sharded parameters.
    # Existing weights in an explicit directory keep their storage precision.
    params.select_model_files(model_dir)
  except FileNotFoundError:
    pass
  else:
    return model_dir

  if spec.weights_repo is None:
    raise FileNotFoundError(
        f'no weights in {model_dir}, and {spec.name} is not published here. '
        + ('AlphaFold 3 parameters must be requested from Google DeepMind; '
           'point --model_dir at your own copy.' if spec.name == 'alphafold3'
           else 'Convert them yourself: python -m converters.convert '
                f'--model {spec.name} --out {model_dir}'))
  if not download:
    raise FileNotFoundError(
        f'no weights in {model_dir}; re-run with downloading enabled to fetch '
        f'{wanted} from {spec.weights_repo}')

  os.makedirs(model_dir, exist_ok=True)
  # `wanted` is the LOCAL basename; the repo groups blobs by family, so the URL
  # carries a folder the local directory does not.
  _download(_HF_URL.format(repo=spec.weights_repo,
                           file=spec.weights_path_for(precision)),
            os.path.join(model_dir, wanted), log=log)
  for extra in _COMPANIONS.get(spec.name, ()):
    dst = os.path.join(model_dir, extra)
    if os.path.exists(dst):
      continue
    try:
      _download(_HF_URL.format(repo=spec.weights_repo,
                               file=spec.companion_path(extra)), dst, log=log)
    except Exception as err:  # pylint: disable=broad-except
      log(f'note: could not fetch {extra} for {spec.name} ({err})')
  return model_dir


# AlphaFold 2's parameters are DeepMind's own release under CC BY 4.0 -- open
# for commercial and non-commercial use -- so they are FETCHED FROM SOURCE
# rather than republished here. One tar holds every model: the five monomer
# sets, their _ptm variants and the multimer ones.
AF2_PARAMS_URL = ('https://storage.googleapis.com/alphafold/'
                  'alphafold_params_2022-12-06.tar')


def _download_parallel(url: str, dst: str, log=print) -> None:
  """`_download`, but many connections at once where that is possible.

  AF2's parameter tar is 5.3 GB and `urlretrieve` fetches it on ONE connection,
  which is the bottleneck rather than the link -- it is minutes of a Colab
  session. ColabFold has used `aria2c -x 16` for this from the start, so prefer
  it when present and fall back to the single-stream path when it is not.

  Only AF2 needs this. Every converted af3-family blob is 130-350 MB, where the
  setup cost of a second process is a larger share than the saving.
  """
  import shutil
  import subprocess

  aria = shutil.which('aria2c')
  if aria:
    log(f'downloading {url}\n         -> {dst}  (aria2c, 16 connections)')
    try:
      subprocess.run(
          [aria, '-x', '16', '-s', '16', '-k', '1M', '--file-allocation=none',
           '--summary-interval=10', '--console-log-level=warn',
           '-d', os.path.dirname(dst) or '.', '-o', os.path.basename(dst), url],
          check=True)
      return
    except (subprocess.CalledProcessError, OSError) as err:
      # A partial file from a failed run would be resumed as if complete, so
      # clear it before falling back.
      log(f'aria2c failed ({err}); falling back to a single connection')
      if os.path.exists(dst):
        os.remove(dst)
  _download(url, dst, log=log)


def ensure_af2_params(model_dir: str | None, download: bool = True, log=print) -> str:
  """-> a directory holding `params_model_*.npz`, downloading them if needed.

  AF2 reads its parameters by filename, so this only has to guarantee the files
  exist; nothing is converted. `model_dir` may already be a user's own params
  directory, in which case it is left alone. None (no --model_dir) is the shared
  weights cache, one directory for both AF2 models: DeepMind's tarball holds
  every parameter set.
  """
  model_dir = os.path.expanduser(model_dir) if model_dir else default_dir('af2')
  if glob.glob(os.path.join(model_dir, 'params_model_*.npz')):
    return model_dir
  # AF2's own layout puts them in a `params/` subdirectory; accept either.
  nested = os.path.join(model_dir, 'params')
  if glob.glob(os.path.join(nested, 'params_model_*.npz')):
    return nested
  if not download:
    raise FileNotFoundError(
        f'no params_model_*.npz in {model_dir}; re-run with downloading '
        f'enabled to fetch them from {AF2_PARAMS_URL}')
  os.makedirs(model_dir, exist_ok=True)
  tar_path = os.path.join(model_dir, 'alphafold_params.tar')
  _download_parallel(AF2_PARAMS_URL, tar_path, log=log)
  log(f'extracting {tar_path}')
  with tarfile.open(tar_path) as tar:
    # filter='data' refuses absolute paths and traversal; it is the default from
    # Python 3.14 and is spelled out here so the behaviour does not depend on it
    tar.extractall(model_dir, filter='data')
  os.remove(tar_path)
  if not glob.glob(os.path.join(model_dir, 'params_model_*.npz')):
    raise FileNotFoundError(
        f'{AF2_PARAMS_URL} did not yield params_model_*.npz in {model_dir}')
  return model_dir
