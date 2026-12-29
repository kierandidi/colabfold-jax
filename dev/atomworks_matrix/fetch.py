"""Fetch the public, versioned inputs for the optional AtomWorks matrix."""

import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
from pathlib import Path

SNAPSHOT = 'https://pdbsnapshots.s3.us-west-2.amazonaws.com/20260101/pub/pdb/data'
FIXTURES = ('https://raw.githubusercontent.com/RosettaCommons/RFD4-Proteina/'
            'f9c7483ecdb9057bd0d54b0ee6acc38c1903cc36/tests/data')
PDB_IDS = ('1a8o 1arx 1c3w 1crn 1ivo 1l2y 1y26 2w3o 3wbm 3wrh 4kpy '
           '4ndz 5ocm 5w40 6lyz 6mtg 6wtf 7psx 7rxs 9fm7').split()


CHECKSUMS = json.loads(Path(__file__).with_name('sha256.json').read_text())


def verify(path, name):
  with path.open('rb') as stream:
    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
  if digest != CHECKSUMS[name]:
    raise ValueError(f'Expected January 2026 inputs. Checksum mismatch for {name}: {digest}')


def fetch(url, path):
  if path.is_file():
    verify(path, path.name)
    return
  path.parent.mkdir(exist_ok=True, parents=True)
  with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
    tmp = Path(scratch) / 'download'
    with urllib.request.urlopen(url, timeout=120) as response, tmp.open('wb') as out:
      shutil.copyfileobj(response, out)
    verify(tmp, path.name)
    tmp.replace(path)


def split_components(source, destination):
  # AtomWorks looks up H/HEM/HEM.cif, whereas build_data uses components.cif.
  # Use the same snapshot for both, including the charge and hydrogen tables.
  destination.mkdir(exist_ok=True, parents=True)
  stream = None
  try:
    with source.open('rb') as data:
      for line in data:
        if line.startswith(b'data_'):
          if stream:
            stream.close()
          code = line[5:].strip().decode('ascii')
          if not code.isalnum():
            raise ValueError(f'Unexpected CCD code {code!r}')
          folder = destination / code[0] / code
          folder.mkdir(exist_ok=True, parents=True)
          stream = (folder / f'{code}.cif').open('wb')
        if stream:
          stream.write(line)
  finally:
    if stream:
      stream.close()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('root', type=Path)
  parser.add_argument('--components', type=Path, required=True,
                      help='Uncompressed components.cif from the same snapshot as CI')
  args = parser.parse_args()
  verify(args.components, 'components.cif')
  for code in PDB_IDS:
    relative = f'{code[1:3]}/{code}.cif.gz'
    fetch(f'{SNAPSHOT}/structures/divided/mmCIF/{relative}', args.root / 'pdb' / relative)
  for name in ('2w3o_A.a3m.gz', '1y26_A.a3m.gz'):
    fetch(f'{FIXTURES}/msas/{name}', args.root / name)
  fetch(f'{FIXTURES}/1a1e.cif', args.root / 'refs/1a1e.cif')
  split_components(args.components, args.root / 'ccd')


if __name__ == '__main__':
  main()
