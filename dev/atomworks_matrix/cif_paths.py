"""File handling shared by the offline stock, JAX and CUDA checks."""

import gzip
import io
import lzma
from pathlib import Path
import tempfile

from alphafold3.common.annotated_cif import read_annotated_structure as _read_source
from biotite.structure.io.pdbx import BinaryCIFFile, CIFFile
import zstandard

CROPS = ('context', 'bare')
SIDECARS = {
    'template_hit': '5ocm.hits.a3m',
    '1y26_msa': '1y26_A.a3m.gz',
    '2w3o_msa': '2w3o_A.a3m.gz',
}
_FORMATS = ('.cif', '.mmcif', '.bcif')
_COMPRESSION = ('.gz', '.gzip', '.xz', '.zst')
_SUFFIXES = {fmt + ext for fmt in _FORMATS for ext in ('', *_COMPRESSION)}


def _parts(path):
  path = Path(path)
  compression = path.suffix.lower()
  if compression in _COMPRESSION:
    path = path.with_suffix('')
  else:
    compression = ''
  if path.suffix.lower() not in _FORMATS:
    raise ValueError(f'Unsupported CIF extension for {path.name}')
  return path.stem, path.suffix.lower(), compression


def case_name(path):
  return _parts(path)[0]


def find(directory, stem):
  """Avoid silently choosing a stale plain copy over a compressed one."""
  matches = sorted(p for p in directory.iterdir()
                   if p.name.startswith(stem) and p.name[len(stem):].lower() in _SUFFIXES)
  if not matches:
    raise FileNotFoundError(f'Missing CIF for {directory / stem}')
  if len(matches) != 1:
    raise ValueError(f'Ambiguous CIF files for {stem}: {matches}')
  if not matches[0].is_file():
    raise FileNotFoundError(matches[0])
  return matches[0]


def source(root, name):
  return find(root / 'crops' if name in CROPS else root, name)


def _payload(path, compression):
  data = path.read_bytes()
  if compression in ('.gz', '.gzip'):
    return gzip.decompress(data)
  if compression == '.xz':
    return lzma.decompress(data)
  if compression == '.zst':
    # A stream reader can yield a parseable prefix of a truncated frame.
    chunks = []
    while data:
      decoder = zstandard.ZstdDecompressor().decompressobj()
      chunks.append(decoder.decompress(data))
      if not decoder.eof:
        raise ValueError(f'Truncated Zstandard frame in {path}')
      data = decoder.unused_data
    return b''.join(chunks)
  return data


def read_prediction(path):
  _, fmt, compression = _parts(path)
  payload = _payload(path, compression)
  if fmt == '.bcif':
    data = BinaryCIFFile.read(io.BytesIO(payload))
  else:
    data = CIFFile.read(io.StringIO(payload.decode('utf-8-sig')))
  if len(data) != 1:
    raise ValueError(f'Expected a single CIF block in {path}')
  return data.block['atom_site']


def read_annotated_structure(path):
  """Keep the original case name and relative references through decompression."""
  name, fmt, compression = _parts(path)
  suffix = '.bcif' if fmt == '.bcif' else '.cif'
  if not compression and path.suffix == suffix:
    return _read_source(path)
  # The annotated reader reopens the file during parsing. Give both stages
  # the very same bytes and avoid writing into the saved experiment.
  with tempfile.TemporaryDirectory() as directory:
    normalized = Path(directory) / (name + suffix)
    normalized.write_bytes(_payload(path, compression))
    if name in SIDECARS:
      sidecar = SIDECARS[name]
      (normalized.parent / sidecar).symlink_to((path.parent / sidecar).resolve(strict=True))
    return _read_source(normalized)
