# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the
# License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# To request access to the AlphaFold 3 model parameters, follow the process set
# out at https://github.com/google-deepmind/alphafold3. You may only use these
# if received directly from Google. Use is subject to terms of use available at
# https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md

"""Script for building intermediate data."""

from importlib import resources
import gzip
import os
import pathlib
import shutil
import site
import urllib.request

import msgpack

import alphafold3.constants.converters
from alphafold3.constants import chemical_components
from alphafold3.constants.converters import ccd_msgpack_gen
from alphafold3.constants.converters import chemical_component_sets_gen


def build_data():
  """Builds intermediate data."""
  libcifpp_data_dir = os.environ.get('LIBCIFPP_DATA_DIR')
  if libcifpp_data_dir:
    cif_path = pathlib.Path(libcifpp_data_dir) / 'components.cif'
  else:
    site_paths = site.getsitepackages()
    for site_path in site_paths:
      path = pathlib.Path(site_path) / 'share/libcifpp/components.cif'
      if path.exists():
        cif_path = path
        break
    else:
      cif_path = pathlib.Path(site_paths[0]) / 'share/libcifpp/components.cif'
      cif_path.parent.mkdir(parents=True, exist_ok=True)
      url = 'https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz'
      print(f'Downloading {url} to {cif_path}', flush=True)
      with urllib.request.urlopen(url, timeout=120) as response:
        with gzip.GzipFile(fileobj=response) as cif:
          chemical_components.write_atomic(
              cif_path, lambda f: shutil.copyfileobj(cif, f)
          )

  out_root = resources.files(alphafold3.constants.converters)
  ccd_msgpack_path = out_root.joinpath('ccd.msgpack')
  chemical_component_sets_msgpack_path = out_root.joinpath(
      'chemical_component_sets.msgpack'
  )
  ccd_codes_path = out_root.joinpath('ccd_codes.txt')

  # REFUSE A PARTIAL DICTIONARY. cif_path is resolved through
  # LIBCIFPP_DATA_DIR, so it is whatever the caller pointed at -- and pointing
  # it at a handful of components (as `constants.ccd_fetch` writes for one
  # input) would write a matching ccd.msgpack, after which every component
  # outside that set fails far from the cause. The count is the test because
  # the path cannot be: a full dictionary may live anywhere.
  n_components = sum(
      1 for line in open(cif_path, encoding='utf-8', errors='replace')
      if line.startswith('data_'))
  if n_components < 1000:
    raise SystemExit(
        f'{cif_path} holds only {n_components} components -- this is the '
        'MINIMAL dictionary bundled for importing, not the CCD. Point '
        'LIBCIFPP_DATA_DIR at a full components.cif (wwPDB, ~518 MB), or use '
        'alphafold3.constants.ccd_fetch to build a CCD for the components an '
        'input actually names.')
  ccd_msgpack_gen.main(['', str(cif_path), str(ccd_msgpack_path)])

  # Loaded once here for both products below, where chemical_component_sets_gen.main would load it again.
  print(f'Loading {ccd_msgpack_path}', flush=True)
  with open(str(ccd_msgpack_path), 'rb') as f:
    ccd = msgpack.unpack(f)

  result = chemical_component_sets_gen.find_ions_and_glycans_in_ccd(ccd)
  chemical_components.write_atomic(
      str(chemical_component_sets_msgpack_path), lambda f: msgpack.pack(result, f))
  print(f'Written {chemical_component_sets_msgpack_path}', flush=True)

  codes = sorted(ccd.keys())
  chemical_components.write_atomic(str(ccd_codes_path), lambda f: f.write('\n'.join(codes).encode()))
  print(f'Wrote {len(codes):,} CCD codes to {ccd_codes_path}', flush=True)
