"""Regression tests for MSA server tar-slip guards and output job_name safety."""

from __future__ import annotations

import io
import tarfile
from unittest import mock

from alphafold3.common import folding_input
from alphafold3.data import msa_server
import pytest
import run_alphafold


def _simple_protein_input(name: str = 'job') -> folding_input.Input:
  return folding_input.Input(
      name=name,
      chains=[
          folding_input.ProteinChain(
              id='A',
              sequence='ACDEF',
              ptms=[],
              unpaired_msa='',
              paired_msa='',
              templates=[],
          )
      ],
      rng_seeds=[1],
  )


def _tar_gz_bytes(
    members: list[tuple[str, bytes | None, bytes, str]],
) -> bytes:
  buf = io.BytesIO()
  with tarfile.open(fileobj=buf, mode='w:gz', format=tarfile.PAX_FORMAT) as tf:
    for name, payload, mtype, linkname in members:
      ti = tarfile.TarInfo(name)
      ti.type = mtype
      if '\x00' in name:
        ti.pax_headers = {'path': name}
      if linkname:
        ti.linkname = linkname
      if payload is not None:
        ti.size = len(payload)
        tf.addfile(ti, io.BytesIO(payload))
      else:
        tf.addfile(ti)
  return buf.getvalue()


@pytest.mark.parametrize(
    'kind',
    [
        'relative_traversal',
        'absolute_path',
        'symlink',
        'hardlink',
        'char_device',
        'block_device',
        'fifo',
        'backslash',
        'drive_letter',
        'drive_letter_slash',
        'nul_byte',
        'empty_name',
        'trailing_slash_file',
    ],
)
def test_query_server_rejects_unsafe_tar_members(tmp_path, kind):
  escaped_target = tmp_path / 'tarslip_escape.txt'
  bad_by_kind = {
      'relative_traversal': (
          '../../tarslip_escape.txt',
          b'pwned',
          tarfile.REGTYPE,
          '',
      ),
      'absolute_path': (str(escaped_target), b'pwned', tarfile.REGTYPE, ''),
      'symlink': ('uniref.a3m', None, tarfile.SYMTYPE, '/etc/passwd'),
      'hardlink': ('uniref.a3m', None, tarfile.LNKTYPE, '/etc/passwd'),
      'char_device': ('dev_null', None, tarfile.CHRTYPE, ''),
      'block_device': ('dev_sda', None, tarfile.BLKTYPE, ''),
      'fifo': ('pipe', None, tarfile.FIFOTYPE, ''),
      'backslash': ('..\\escape.a3m', b'pwned', tarfile.REGTYPE, ''),
      'drive_letter': ('C:uniref.a3m', b'pwned', tarfile.REGTYPE, ''),
      'drive_letter_slash': ('C:/uniref.a3m', b'pwned', tarfile.REGTYPE, ''),
      'nul_byte': ('uni\x00ref.a3m', b'pwned', tarfile.REGTYPE, ''),
      'empty_name': ('', b'pwned', tarfile.REGTYPE, ''),
      'trailing_slash_file': ('uniref.a3m/', b'pwned', tarfile.REGTYPE, ''),
  }
  bad = bad_by_kind[kind]

  archive = _tar_gz_bytes([
      (
          'uniref.a3m' if kind not in ('symlink', 'hardlink') else 'other.a3m',
          b'>101\nACDEF\n',
          tarfile.REGTYPE,
          '',
      ),
      bad,
  ])

  fake_post = mock.MagicMock()
  fake_post.json.return_value = {'id': 'job1', 'status': 'COMPLETE'}
  fake_dl = mock.MagicMock()
  fake_dl.content = archive

  with (
      mock.patch('requests.post', return_value=fake_post),
      mock.patch('requests.get', return_value=fake_dl),
      pytest.raises(ValueError, match='Unsafe tar archive member'),
  ):
    msa_server._query_server(
        ['ACDEF'], use_env=False, host_url='http://mock.invalid'
    )
  assert not escaped_target.exists()


@pytest.mark.parametrize('uniref_name', ['uniref.a3m', './uniref.a3m'])
def test_query_server_accepts_valid_unpaired_tarball(uniref_name):
  archive = _tar_gz_bytes([
      ('./', None, tarfile.DIRTYPE, ''),
      (
          uniref_name,
          b'>101\nACDEF\n>hit1\nACDEG\n\x00',
          tarfile.REGTYPE,
          '',
      ),
      (
          'bfd.mgnify30.metaeuk30.smag30.a3m',
          b'>101\nACDEF\n>hit2\nACDEH\n\x00',
          tarfile.REGTYPE,
          '',
      ),
      ('pdb70.m8', b'101 1abc_A 0.9\n101 2def_B 0.8\n', tarfile.REGTYPE, ''),
  ])

  fake_post = mock.MagicMock()
  fake_post.json.return_value = {'id': 'job1', 'status': 'COMPLETE'}
  fake_dl = mock.MagicMock()
  fake_dl.content = archive
  template_hits: dict[str, list[str]] = {}

  with (
      mock.patch('requests.post', return_value=fake_post),
      mock.patch('requests.get', return_value=fake_dl),
  ):
    results = msa_server._query_server(
        ['ACDEF'],
        use_env=True,
        host_url='http://mock.invalid',
        template_hits=template_hits,
    )

  assert results == ['>101\nACDEF\n>hit1\nACDEG\n>hit2\nACDEH\n']
  assert template_hits == {'ACDEF': ['1abc_A', '2def_B']}


def test_query_server_accepts_valid_paired_tarball():
  archive = _tar_gz_bytes([
      ('./', None, tarfile.DIRTYPE, ''),
      (
          'pair.a3m',
          b'>101\nACDEF\n>p1\nACDEG\n\x00>102\nGHIKL\n>p1\nGHIKM\n\x00',
          tarfile.REGTYPE,
          '',
      ),
  ])

  fake_post = mock.MagicMock()
  fake_post.json.return_value = {'id': 'job2', 'status': 'COMPLETE'}
  fake_dl = mock.MagicMock()
  fake_dl.content = archive

  with (
      mock.patch('requests.post', return_value=fake_post),
      mock.patch('requests.get', return_value=fake_dl),
  ):
    results = msa_server._query_server(
        ['ACDEF', 'GHIKL'],
        use_pairing=True,
        host_url='http://mock.invalid',
    )

  assert results == [
      '>101\nACDEF\n>p1\nACDEG\n',
      '>102\nGHIKL\n>p1\nGHIKM\n',
  ]


@pytest.mark.parametrize(
    'member',
    [
        ('../../1abc.cif', b'data_1abc\n', tarfile.REGTYPE, ''),
        ('/tmp/1abc.cif', b'data_1abc\n', tarfile.REGTYPE, ''),
        ('1abc.cif', None, tarfile.SYMTYPE, '/etc/passwd'),
        ('1abc.cif', None, tarfile.LNKTYPE, '/etc/passwd'),
        ('dev_null', None, tarfile.CHRTYPE, ''),
        ('dev_sda', None, tarfile.BLKTYPE, ''),
        ('pipe', None, tarfile.FIFOTYPE, ''),
        ('sub\\1abc.cif', b'data_1abc\n', tarfile.REGTYPE, ''),
        ('C:1abc.cif', b'data_1abc\n', tarfile.REGTYPE, ''),
        ('C:/1abc.cif', b'data_1abc\n', tarfile.REGTYPE, ''),
        ('1abc\x00.cif', b'data_1abc\n', tarfile.REGTYPE, ''),
        ('', b'data_1abc\n', tarfile.REGTYPE, ''),
        ('1abc.cif/', b'data_1abc\n', tarfile.REGTYPE, ''),
    ],
)
def test_fetch_template_rejects_unsafe_tar_members(member):
  archive = _tar_gz_bytes([member])
  fake_get = mock.MagicMock()
  fake_get.content = archive

  with (
      mock.patch('requests.get', return_value=fake_get),
      pytest.raises(ValueError, match='Unsafe template tar member'),
  ):
    msa_server.fetch_template('1abc_A', host_url='http://mock.invalid')


@pytest.mark.parametrize(
    'trailing_bad',
    [
        ('../../escape.txt', b'pwned', tarfile.REGTYPE, ''),
        ('evil_link', None, tarfile.SYMTYPE, '/etc/passwd'),
        ('evil_fifo', None, tarfile.FIFOTYPE, ''),
        ('sub\\escape.txt', b'pwned', tarfile.REGTYPE, ''),
    ],
)
def test_fetch_template_rejects_unsafe_member_after_valid_cif(trailing_bad):
  archive = _tar_gz_bytes([
      ('1abc.cif', b'data_1abc\n', tarfile.REGTYPE, ''),
      trailing_bad,
  ])
  fake_get = mock.MagicMock()
  fake_get.content = archive

  with (
      mock.patch('requests.get', return_value=fake_get),
      pytest.raises(ValueError, match='Unsafe template tar member'),
  ):
    msa_server.fetch_template('1abc_A', host_url='http://mock.invalid')


@pytest.mark.parametrize(
    'cif_name', ['1abc.cif', './1abc.cif', 'subdir/1abc.cif']
)
def test_fetch_template_accepts_valid_tarball(cif_name):
  members: list[tuple[str, bytes | None, bytes, str]] = [
      ('./', None, tarfile.DIRTYPE, ''),
  ]
  if '/' in cif_name and not cif_name.startswith('./'):
    members.append(('subdir/', None, tarfile.DIRTYPE, ''))
  members.append((cif_name, b'data_1abc\n', tarfile.REGTYPE, ''))

  archive = _tar_gz_bytes(members)
  fake_get = mock.MagicMock()
  fake_get.content = archive

  with mock.patch('requests.get', return_value=fake_get):
    cif_text = msa_server.fetch_template(
        '1abc_A', host_url='http://mock.invalid'
    )

  assert cif_text == 'data_1abc\n'


@pytest.mark.parametrize('bad_name', ['.', '..', '...', '../..'])
def test_input_rejects_dot_only_sanitised_names(bad_name):
  with pytest.raises(ValueError, match='Input name must be non-empty'):
    _simple_protein_input(name=bad_name)


@pytest.mark.parametrize(
    'bad_job_name',
    ['', '.', '..', '...', '../escape', 'a/b', 'a\\b', 'a\x00b'],
)
def test_write_outputs_rejects_unsafe_job_name(tmp_path, bad_job_name):
  with pytest.raises(ValueError, match='Unsafe job_name'):
    run_alphafold.write_outputs(
        [],
        tmp_path,
        job_name=bad_job_name,
        save_terms_of_use=False,
        model_name='alphafold3',
    )
