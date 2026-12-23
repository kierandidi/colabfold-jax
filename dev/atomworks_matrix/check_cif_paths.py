"""Regression coverage for local CIF transports and saved experiment identities."""

import gzip
import hashlib
import io
import lzma
from pathlib import Path

import numpy as np
import pytest
import zstandard
from atomworks.io.utils.io_utils import _cif_to_bcif
from biotite.structure.io.pdbx import CIFCategory, CIFFile
from dev.atomworks_matrix import compare, quality, record, replay


def write(path, data):
  path.parent.mkdir(parents=True, exist_ok=True)
  if '.bcif' in path.name.lower():
    stream = io.BytesIO()
    _cif_to_bcif(data).write(stream)
    payload = stream.getvalue()
  else:
    payload = data.serialize().encode()
  compressor = {'.gz': gzip.compress, '.gzip': gzip.compress, '.xz': lzma.compress,
                '.zst': zstandard.ZstdCompressor().compress}.get(path.suffix.lower())
  path.write_bytes(compressor(payload) if compressor else payload)
  return path


def shifted(source):
  data = CIFFile.read(source)
  sites = data.block['atom_site']
  sites['Cartn_x'] = sites['Cartn_x'].as_array(float) + 8
  return data


def settings(engine):
  return dict(engine=engine, model='boltz2', revision='test', weights='test',
              seed=1, settings={'control': True})


@pytest.mark.parametrize('suffix', ['.cif', '.mmcif', '.bcif'])
@pytest.mark.parametrize('compression', ['', '.gz', '.gzip', '.zst', '.xz'])
def test_transports(root, tmp_path, suffix, compression):
  name = 'cropped_2w3o'
  ext = suffix + compression
  fixture = root / f'{name}.cif'
  cases = tmp_path / 'cases.1 and spaces'
  source = write(cases / (name + ext), CIFFile.read(fixture))
  directory = tmp_path / 'saved α'
  prediction = write(directory / name / (name + '_model' + ext), shifted(fixture))
  replay.save(source, prediction, engine='cuda', model='boltz2')
  assert Path(str(prediction) + '.json').is_file()
  assert replay.load(source, directory, engine='cuda', model='boltz2') == prediction
  saved = record.record(cases, directory, settings('cuda'), [name])
  run = compare.read_run(saved, require_prediction_digest=True)
  assert run['cases'][name]['prediction'] == prediction
  assert run['cases'][name]['sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
  assert run['cases'][name]['prediction_sha256'] == hashlib.sha256(prediction.read_bytes()).hexdigest()
  metrics, failures = compare.score(cases, run, name)
  assert metrics['crop_rmsd'] < 1e-4
  assert 'crop_rmsd' not in failures


@pytest.mark.parametrize('name,metric', [
    ('1arx_custom_hem', 'rmsd'), ('bonded_retinal', 'retinal_stereo_errors'),
    ('hydrated_retinal', 'retinal_stereo_errors'),
    ('modified_1a1e', 'inconsistent_ccd_stereo'), ('mse_template', 'clashing_pairs'),
    ('7psx', 'rmsd'), ('split_2w3o_phosphates', 'unreasonable_bonds'),
])
def test_compression_preserves_case_checks(root, tmp_path, name, metric):
  fixture = root / f'{name}.cif'
  output = shifted(fixture)
  before = write(tmp_path / 'plain.cif', output)
  after = write(tmp_path / 'output.MMCIF.XZ', output)
  source = write(tmp_path / (name + '.cif.gz'), CIFFile.read(fixture))
  expected, failed = quality.measure(fixture, before, 'boltz2')
  actual, flags = quality.measure(source, after, 'boltz2')
  assert metric in actual and expected == actual and failed == flags
  if name == '7psx':
    assert compare.prediction_distances(source, before, after)['prediction_nucleic_rmsd'] < 1e-4


@pytest.mark.parametrize('engine', ['jax', 'cuda'])
def test_both_crop_arms(root, tmp_path, engine):
  names = ['context', 'bare']
  runs = []
  for arm in ('upstream', engine):
    directory = tmp_path / arm
    for name in names:
      src = root / 'crops' / f'{name}.cif'
      out = write(directory / name / f'{name}_model.cif.gz', shifted(src))
      if arm != 'upstream':
        replay.save(src, out, engine=arm, model='boltz2')
    runs.append(compare.read_run(record.record(root, directory, settings(arm), names)))
  results = list(compare.compare(root, *runs))
  assert [r['case'] for r in results] == sorted(names)
  assert all(r['prediction_atom_rmsd'] < 1e-4 for r in results)
  runs[1]['cases']['bare']['sha256'] = runs[1]['cases']['context']['sha256']
  with pytest.raises(ValueError, match='source digest'):
    list(compare.compare(root, *runs))


def test_reject_mismatched_receipt_when_recording(root, tmp_path):
  src = root / 'linear_protein.cif'
  path = write(tmp_path / src.stem / 'linear_protein_model.cif', shifted(src))
  replay.save(src, path, engine='cuda', model='esmfold2')
  with pytest.raises(ValueError, match='model'):
    record.record(root, tmp_path, settings('cuda'), [src.stem])
  assert not (tmp_path / 'manifest.json').exists()


def test_reject_ambiguous_files(root, tmp_path):
  src = root / 'crambin.cif'
  output = shifted(src)
  for ext in ('.cif', '.mmcif.gz'):
    write(tmp_path / 'crambin' / ('crambin_model' + ext), output)
  with pytest.raises(ValueError, match='Ambiguous'):
    record.record(root, tmp_path, settings('upstream'), ['crambin'])


@pytest.mark.parametrize('change', ['partial', 'reused'])
def test_reject_inconsistent_local_alias(root, tmp_path, change):
  src = root / 'crambin.cif'
  data = shifted(src)
  sites = data.block['atom_site']
  comps = sites['label_comp_id'].as_array(str).astype('U8')
  if change == 'partial':
    comps[0] = 'L:0'
  else:
    comps[:] = 'L:0'
  sites['label_comp_id'] = comps
  with pytest.raises(AssertionError, match='component'):
    quality.measure(src, write(tmp_path / 'out.cif', data), 'boltz2')


def test_missing_coordinates_fail_with_any_encoding(root, tmp_path):
  fixture = root / '5w40.cif'
  data = shifted(fixture)
  for suffix in ('.cif', '.mmcif.gz', '.bcif.zst'):
    with pytest.raises(AssertionError, match='Missing prediction atom'):
      quality.measure(fixture, write(tmp_path / ('incomplete' + suffix), data), 'boltz2')


def test_distinguish_extra_sites_from_matching_fixture_masks(root, tmp_path):
  fixture = root / 'crambin.cif'
  data = shifted(fixture)
  original = write(tmp_path / 'original.cif', data)
  sites = data.block['atom_site']
  # An additional row in an existing residue is outside the fixture mask.
  extended = CIFCategory()
  for field in sites:
    values = sites[field].as_array(str)
    extended[field] = np.append(values, 'EXTRA' if field == 'label_atom_id' else values[0])
  data.block['atom_site'] = extended
  candidate = write(tmp_path / 'candidate.cif.gz', data)

  def arm(engine, path):
    return dict(**settings(engine), cases={
        'crambin': dict(prediction=path, sha256=hashlib.sha256(fixture.read_bytes()).hexdigest())})

  result, = compare.compare(root, arm('upstream', original), arm('cuda', candidate),
                            max_atom_rmsd=1.)
  assert result['prediction_mask_changes'] == result['prediction_stock_only_atoms'] == 0
  assert result['prediction_port_only_atoms'] == 1
  assert result['prediction_atom_rmsd'] < 1e-4
  assert result['parity_failed']


@pytest.mark.parametrize('name', list(compare.SIDECARS))
def test_compressed_source_still_binds_the_alignment(root, tmp_path, name):
  sidecar = compare.SIDECARS[name]
  source = write(tmp_path / (name + '.mmcif.xz'), CIFFile.read(root / (name + '.cif')))
  alignment = tmp_path / sidecar
  alignment.write_bytes((root / sidecar).read_bytes())
  path = write(tmp_path / name / (name + '_model.cif.gz'), shifted(root / (name + '.cif')))
  replay.save(source, path, engine='jax', model='boltz2')
  assert quality.read_annotated_structure(source).references
  alignment.write_bytes(b'wrong alignment')
  with pytest.raises(ValueError, match='sidecar_sha256'):
    replay.load(source, tmp_path, engine='jax', model='boltz2')


def test_reject_truncated_zstd(root, tmp_path):
  path = write(tmp_path / 'result.cif.zst', shifted(root / 'crambin.cif'))
  path.write_bytes(path.read_bytes()[:-1])
  with pytest.raises(ValueError, match='Truncated'):
    quality.measure(root / 'crambin.cif', path, 'boltz2')
