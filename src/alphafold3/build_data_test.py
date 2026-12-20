"""CCD preparation is explicit; build_data never fetches an unpinned fallback."""
import urllib.request

import pytest

from alphafold3 import build_data


@pytest.mark.parametrize('configured', [False, True])
def test_missing_ccd_refuses_without_network_or_writes(monkeypatch, tmp_path, configured):
  monkeypatch.setattr(build_data.site, 'getsitepackages', lambda: [str(tmp_path / 'site')])
  if configured:
    monkeypatch.setenv('LIBCIFPP_DATA_DIR', str(tmp_path / 'explicit'))
  else:
    monkeypatch.delenv('LIBCIFPP_DATA_DIR', raising=False)

  def download(*args, **kwargs):
    pytest.fail('Missing CCD must not trigger a network request')

  monkeypatch.setattr(urllib.request, 'urlopen', download)
  with pytest.raises(FileNotFoundError) as error:
    build_data.build_data()
  message = str(error.value)
  assert '20260101/pub/pdb/data/monomers/components.cif.gz' in message
  assert 'LIBCIFPP_DATA_DIR=/path/to/libcifpp build_data' in message
  assert list(tmp_path.rglob('*')) == []


@pytest.mark.parametrize('configured', [False, True])
def test_prepared_ccd_is_passed_to_converter(monkeypatch, tmp_path, configured):
  class ConversionReached(Exception):
    pass

  directory = tmp_path / 'site/share/libcifpp'
  directory.mkdir(parents=True)
  cif_path = directory / 'components.cif'
  # Only discovery and admission are under test; the real converter is the boundary.
  cif_path.write_text(''.join(f'data_component_{i}\n' for i in range(1000)))
  monkeypatch.setattr(build_data.site, 'getsitepackages', lambda: [str(tmp_path / 'site')])
  if configured:
    monkeypatch.setenv('LIBCIFPP_DATA_DIR', str(directory))
  else:
    monkeypatch.delenv('LIBCIFPP_DATA_DIR', raising=False)
  calls = []

  def convert(argv):
    calls.append(argv[1])
    raise ConversionReached

  monkeypatch.setattr(build_data.ccd_msgpack_gen, 'main', convert)
  with pytest.raises(ConversionReached):
    build_data.build_data()
  assert calls == [str(cif_path)]
