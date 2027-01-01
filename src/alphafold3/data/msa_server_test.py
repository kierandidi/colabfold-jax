"""Tests for ColabFold/MMseqs2 MSA server client."""

from __future__ import annotations

import io
import tarfile
from unittest import mock

from alphafold3.common import folding_input
from alphafold3.data import msa_server
from alphafold3.data import parsers
import pytest
import requests


def _make_tar(
    files: dict[str, bytes],
    *,
    mode: str = 'w:gz',
    extra_members: list[tarfile.TarInfo] | None = None,
) -> bytes:
  buf = io.BytesIO()
  with tarfile.open(fileobj=buf, mode=mode) as tf:
    for info in extra_members or []:
      tf.addfile(info)
    for name, data in files.items():
      info = tarfile.TarInfo(name=name)
      info.size = len(data)
      tf.addfile(info, io.BytesIO(data))
  return buf.getvalue()


class _FakeResponse:

  def __init__(
      self,
      *,
      status_code: int = 200,
      json_data=None,
      content: bytes = b'',
      headers: dict[str, str] | None = None,
      chunks: list[bytes] | None = None,
      stream_error: Exception | None = None,
  ):
    self.status_code = status_code
    self._json_data = json_data
    self.content = content
    self.headers = headers or {}
    self._chunks = chunks
    self._stream_error = stream_error
    self.closed = False
    self.chunks_yielded = 0

  def raise_for_status(self) -> None:
    if self.status_code >= 400:
      raise requests.HTTPError(f'HTTP {self.status_code}', response=self)

  def json(self):
    if isinstance(self._json_data, Exception):
      raise self._json_data
    return self._json_data

  def iter_content(self, chunk_size: int = 65536):
    if self._chunks is not None:
      for chunk in self._chunks:
        self.chunks_yielded += 1
        yield chunk
      if self._stream_error is not None:
        raise self._stream_error
      return
    step = max(1, chunk_size)
    for offset in range(0, len(self.content), step):
      self.chunks_yielded += 1
      yield self.content[offset : offset + step]
    if self._stream_error is not None:
      raise self._stream_error

  def close(self) -> None:
    self.closed = True


def test_fill_missing_msas_applies_paired_msa_when_unpaired_already_present(
    monkeypatch,
):
  """Paired MSAs must not be dropped when unpaired_msa is already populated."""
  calls: list[tuple[list[str], bool]] = []

  def fake_query(sequences, *, use_pairing=False, **_kwargs):
    calls.append((list(sequences), use_pairing))
    assert use_pairing
    return [
        '>101\nACDE\n>sp1\nAC-E\n',
        '>102\nWYWY\n>sp1\nW-WY\n',
    ]

  monkeypatch.setattr(msa_server, '_query_server', fake_query)

  fold_input = folding_input.Input(
      name='heteromer',
      chains=[
          folding_input.ProteinChain(
              id='A',
              sequence='ACDE',
              ptms=[],
              unpaired_msa='>query\nACDE\n',
              paired_msa=None,
          ),
          folding_input.ProteinChain(
              id='B',
              sequence='WYWY',
              ptms=[],
              unpaired_msa='>query\nWYWY\n',
              paired_msa=None,
          ),
      ],
      rng_seeds=[1],
  )

  filled = msa_server.fill_missing_msas(fold_input)
  assert calls == [(['ACDE', 'WYWY'], True)]
  assert filled.protein_chains[0].unpaired_msa == '>query\nACDE\n'
  assert filled.protein_chains[0].paired_msa == '>101\nACDE\n>sp1\nAC-E\n'
  assert filled.protein_chains[1].unpaired_msa == '>query\nWYWY\n'
  assert filled.protein_chains[1].paired_msa == '>102\nWYWY\n>sp1\nW-WY\n'


def test_fill_missing_msas_fills_single_chain_paired_none_and_noop_when_complete(
    monkeypatch,
):
  """Single chain with paired_msa=None gets '', and complete input is a no-op."""
  monkeypatch.setattr(
      msa_server,
      '_query_server',
      mock.Mock(side_effect=AssertionError('should not query server')),
  )

  single = folding_input.Input(
      name='monomer',
      chains=[
          folding_input.ProteinChain(
              id='A',
              sequence='ACDE',
              ptms=[],
              unpaired_msa='>query\nACDE\n',
              paired_msa=None,
          ),
      ],
      rng_seeds=[1],
  )
  filled = msa_server.fill_missing_msas(single)
  assert filled.protein_chains[0].paired_msa == ''
  assert msa_server.fill_missing_msas(filled) is filled


def test_fill_missing_msas_empty_server_block_falls_back_and_preserves_authored_seq(
    monkeypatch,
):
  """Empty unpaired server result falls back to stub; modified chains keep _sequence."""
  monkeypatch.setattr(msa_server, '_query_server', lambda seqs, **_kw: [''] * len(seqs))

  fold_input = folding_input.Input(
      name='modified',
      chains=[
          folding_input.ProteinChain(
              id='A',
              sequence='ACDE',
              ptms=[('ZZZ', 2)],
              unpaired_msa=None,
              paired_msa=None,
          ),
          folding_input.RnaChain(
              id='B',
              sequence='ACGU',
              modifications=[('ZZZ', 2)],
              unpaired_msa=None,
          ),
      ],
      rng_seeds=[1],
  )

  filled = msa_server.fill_missing_msas(fold_input)
  prot = filled.protein_chains[0]
  rna = filled.rna_chains[0]
  assert prot.to_dict()['protein']['sequence'] == 'ACDE'
  assert prot.sequence == 'AXDE'
  assert prot.unpaired_msa == '>query\nAXDE\n'
  assert prot.paired_msa == ''
  assert rna.to_dict()['rna']['sequence'] == 'ACGU'
  assert rna.sequence == 'ANGU'
  assert rna.unpaired_msa == '>query\nANGU\n'


def test_query_server_retries_http_500_download_and_poll_ratelimit(monkeypatch):
  """HTTP 500 on download is retried; RATELIMIT during poll continues polling."""
  monkeypatch.setattr(msa_server.time, 'sleep', lambda _s: None)
  monkeypatch.setattr(msa_server.random, 'randint', lambda _a, _b: 0)

  archive = _make_tar({'uniref.a3m': b'>101\nACDE\n>hit1\nAC-E\n'})
  post_responses = iter([
      _FakeResponse(status_code=429, json_data={'status': 'RATELIMIT'}),
      _FakeResponse(status_code=200, json_data={'status': 'RUNNING', 'id': 'job/1'}),
  ])
  get_responses = iter([
      _FakeResponse(status_code=429, json_data={'status': 'RATELIMIT'}),
      _FakeResponse(status_code=200, json_data={'status': 'COMPLETE'}),
      _FakeResponse(status_code=503, content=b'<html>unavailable</html>'),
      _FakeResponse(status_code=200, content=archive),
  ])
  seen_urls: list[str] = []

  def fake_post(url, **_kwargs):
    seen_urls.append(url)
    return next(post_responses)

  def fake_get(url, **_kwargs):
    seen_urls.append(url)
    return next(get_responses)

  monkeypatch.setattr(requests, 'post', fake_post)
  monkeypatch.setattr(requests, 'get', fake_get)

  result = msa_server._query_server(['ACDE'], use_env=False, host_url='https://example.test')
  assert result == ['>101\nACDE\n>hit1\nAC-E\n']
  assert any('/ticket/job%2F1' in u for u in seen_urls)
  assert any('/result/download/job%2F1' in u for u in seen_urls)


def test_query_server_bounds_consecutive_poll_errors(monkeypatch):
  """Persistent poll errors must fail cleanly instead of looping forever."""
  monkeypatch.setattr(msa_server.time, 'sleep', lambda _s: None)
  monkeypatch.setattr(msa_server.random, 'randint', lambda _a, _b: 0)

  monkeypatch.setattr(
      requests,
      'post',
      lambda *_a, **_kw: _FakeResponse(
          status_code=200, json_data={'status': 'RUNNING', 'id': 'abc'}
      ),
  )
  poll_count = 0

  def failing_get(*_a, **_kw):
    nonlocal poll_count
    poll_count += 1
    return _FakeResponse(status_code=502, content=b'bad gateway')

  monkeypatch.setattr(requests, 'get', failing_get)

  with pytest.raises(RuntimeError, match='poll failed'):
    msa_server._query_server(['ACDE'], host_url='https://example.test')
  assert poll_count == 6


def test_query_server_rejects_missing_job_id_and_non_dict_ticket(monkeypatch):
  """Missing ticket id or non-object JSON raises RuntimeError instead of KeyError/AttributeError."""
  monkeypatch.setattr(msa_server.time, 'sleep', lambda _s: None)

  monkeypatch.setattr(
      requests,
      'post',
      lambda *_a, **_kw: _FakeResponse(status_code=200, json_data={'status': 'RUNNING'}),
  )
  with pytest.raises(RuntimeError, match='without a job id'):
    msa_server._query_server(['ACDE'], host_url='https://example.test')

  monkeypatch.setattr(
      requests,
      'post',
      lambda *_a, **_kw: _FakeResponse(status_code=200, json_data=['unexpected']),
  )
  with pytest.raises(RuntimeError, match='submit failed'):
    msa_server._query_server(['ACDE'], host_url='https://example.test')


def test_query_server_reads_tar_in_memory_and_parses_comments_headers_and_multiline_merge(
    monkeypatch, tmp_path
):
  """Reads nested tar entries in memory without tar-slip, and merges wrapped/commented A3Ms."""
  monkeypatch.setattr(msa_server.time, 'sleep', lambda _s: None)

  symlink_member = tarfile.TarInfo(name='link_out')
  symlink_member.type = tarfile.SYMTYPE
  symlink_member.linkname = str(tmp_path)

  uniref_a3m = (
      b'#8\t1\r\n'
      b'>101\textra_label\r\n'
      b'ACDEFGHI\r\n'
      b'>uni_hit\r\n'
      b'AC-EFGHI\x00'
  )
  bfd_a3m = (
      b'#8\t1\n'
      b'>101\n'
      b'ACDE\n'
      b'FGHI\n'
      b'>bfd_hit\n'
      b'ACDE--HI\x00'
  )
  m8 = b'101\t1abc_A\t0.9\n'
  archive = _make_tar(
      {
          '../escaped.txt': b'should-never-be-written',
          'nested/uniref.a3m': uniref_a3m,
          'nested/bfd.mgnify30.metaeuk30.smag30.a3m': bfd_a3m,
          'nested/pdb70.m8': m8,
      },
      extra_members=[symlink_member],
  )

  monkeypatch.setattr(
      requests,
      'post',
      lambda *_a, **_kw: _FakeResponse(
          status_code=200, json_data={'status': 'COMPLETE', 'id': 'ok'}
      ),
  )
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=archive),
  )

  monkeypatch.setattr(
      tarfile.TarFile,
      'extractall',
      mock.Mock(side_effect=AssertionError('extractall must never be called')),
  )
  monkeypatch.setattr(
      tarfile.TarFile,
      'extract',
      mock.Mock(side_effect=AssertionError('extract must never be called')),
  )

  template_hits: dict[str, list[str]] = {}
  result = msa_server._query_server(
      ['ACDEFGHI'],
      use_env=True,
      host_url='https://example.test',
      template_hits=template_hits,
  )
  assert template_hits == {'ACDEFGHI': ['1abc_A']}
  seqs, descs = parsers.parse_fasta(result[0])
  assert list(seqs) == ['ACDEFGHI', 'AC-EFGHI', 'ACDE--HI']
  assert list(descs) == ['101\textra_label', 'uni_hit', 'bfd_hit']


def test_fetch_template_skips_non_regular_member_and_quotes_target(monkeypatch):
  """Directory/traversal/nested members cannot shadow root; target is URL-quoted; non-UTF-8 survives."""
  dir_member = tarfile.TarInfo(name='1abc.cif')
  dir_member.type = tarfile.DIRTYPE

  archive = _make_tar(
      {
          '../1abc.cif': b'data_poison\n',
          '/etc/1abc.cif': b'data_abs_poison\n',
          'sub/1abc.cif': b'data_nested\n',
          '1abc.cif': b'data_1abc\n_citation_author.name "M\xfcller"\n#\n',
      },
      extra_members=[dir_member],
  )
  seen_urls: list[str] = []

  def fake_get(url, **_kwargs):
    seen_urls.append(url)
    return _FakeResponse(status_code=200, content=archive)

  monkeypatch.setattr(requests, 'get', fake_get)
  monkeypatch.setattr(
      tarfile.TarFile,
      'extractall',
      mock.Mock(side_effect=AssertionError('extractall must never be called')),
  )
  monkeypatch.setattr(
      tarfile.TarFile,
      'extract',
      mock.Mock(side_effect=AssertionError('extract must never be called')),
  )

  text = msa_server.fetch_template('1ABC_A/../../x?y=1', host_url='https://example.test')
  assert text == 'data_1abc\n_citation_author.name "M\ufffdller"\n#\n'
  assert seen_urls == ['https://example.test/template/1ABC_A%2F..%2F..%2Fx%3Fy%3D1']


def test_query_server_tar_precedence_nul_m8_non_utf8_and_unicode_header_linebreak(
    monkeypatch,
):
  """Root beats nested/traversal, multi-query NUL m8 + non-ASCII digits + Latin-1 + \\x0b headers work."""
  uniref_root = (
      b'>101\nACDE\n>UniRef100_1 \xb5-chain\nAC-E\n\x00'
      b'>102\nWYWY\n>UniRef100_2\nW-WY\n\x00'
  )
  bfd_root = (
      b'>101\tfoo\x0b>bar\nACDE\n>bfd_1\nA-DE\n\x00'
      b'>102\nWYWY\n>bfd_2\nWY-Y\n\x00'
  )
  m8 = (
      '¹\t1bad_A\t0.9\n'.encode('utf-8')
      + b'101\t1abc_A\t0.9\n\x00102\t2def_B\t0.8\n\x00'
  )
  archive = _make_tar({
      'uniref.a3m': uniref_root,
      'other/uniref.a3m': b'>101\nACDE\n',
      '../uniref.a3m': b'>101\nACDE\n>poison\nAAAA\n',
      '/etc/uniref.a3m': b'>101\nACDE\n>abs_poison\nAAAA\n',
      'bfd.mgnify30.metaeuk30.smag30.a3m': bfd_root,
      'pdb70.m8': m8,
  })
  monkeypatch.setattr(
      requests,
      'post',
      lambda *_a, **_kw: _FakeResponse(
          status_code=200, json_data={'status': 'COMPLETE', 'id': 0}
      ),
  )
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=archive),
  )

  template_hits: dict[str, list[str]] = {}
  res = msa_server._query_server(
      ['ACDE', 'WYWY'],
      use_env=True,
      host_url='https://example.test',
      template_hits=template_hits,
  )
  assert template_hits == {'ACDE': ['1abc_A'], 'WYWY': ['2def_B']}
  seqs0, descs0 = parsers.parse_fasta(res[0])
  assert list(seqs0) == ['ACDE', 'AC-E', 'A-DE']
  assert list(descs0) == ['101', 'UniRef100_1 \ufffd-chain', 'bfd_1']
  seqs1, descs1 = parsers.parse_fasta(res[1])
  assert list(seqs1) == ['WYWY', 'W-WY', 'WY-Y']
  assert list(descs1) == ['102', 'UniRef100_2', 'bfd_2']


def test_query_server_bounds_ratelimit_unknown_and_resets_poll_errors(
    monkeypatch,
):
  """Persistent RATELIMIT/UNKNOWN fail fast and transient poll errors reset."""
  monkeypatch.setattr(msa_server.time, 'sleep', lambda _s: None)
  monkeypatch.setattr(msa_server.random, 'randint', lambda _a, _b: 0)
  monkeypatch.setattr(msa_server, '_MAX_STATUS_WAIT_RETRIES', 2)

  # 1. Persistent submit RATELIMIT is bounded.
  monkeypatch.setattr(
      requests,
      'post',
      lambda *_a, **_kw: _FakeResponse(
          status_code=429, json_data={'status': 'RATELIMIT'}
      ),
  )
  with pytest.raises(RuntimeError, match="submit remained in 'RATELIMIT'"):
    msa_server._query_server(['ACDE'], host_url='https://example.test')

  # 2. Persistent poll UNKNOWN is bounded.
  monkeypatch.setattr(
      requests,
      'post',
      lambda *_a, **_kw: _FakeResponse(
          status_code=200, json_data={'status': 'RUNNING', 'id': 'j1'}
      ),
  )
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(
          status_code=200, json_data={'status': 'UNKNOWN'}
      ),
  )
  with pytest.raises(RuntimeError, match="poll remained in 'UNKNOWN'"):
    msa_server._query_server(['ACDE'], host_url='https://example.test')

  # 3. Whitespace or boolean job_id is rejected.
  for bad_id in ('   ', True, False, []):
    monkeypatch.setattr(
        requests,
        'post',
        lambda *_a, _id=bad_id, **_kw: _FakeResponse(
            status_code=200, json_data={'status': 'RUNNING', 'id': _id}
        ),
    )
    with pytest.raises(RuntimeError, match='without a job id'):
      msa_server._query_server(['ACDE'], host_url='https://example.test')

  # 4. Transient poll errors (<6) reset after a valid RUNNING poll and succeed.
  archive_ok = _make_tar({'uniref.a3m': b'>101\nACDE\n>h1\nAC-E\n'})
  monkeypatch.setattr(
      requests,
      'post',
      lambda *_a, **_kw: _FakeResponse(
          status_code=200, json_data={'status': 'RUNNING', 'id': 'j2'}
      ),
  )
  get_seq = iter([
      _FakeResponse(status_code=502),
      _FakeResponse(status_code=502),
      _FakeResponse(status_code=502),
      _FakeResponse(status_code=502),
      _FakeResponse(status_code=200, json_data={'status': 'RUNNING'}),
      _FakeResponse(status_code=502),
      _FakeResponse(status_code=502),
      _FakeResponse(status_code=502),
      _FakeResponse(status_code=502),
      _FakeResponse(status_code=200, json_data={'status': 'COMPLETE'}),
      _FakeResponse(status_code=200, content=archive_ok),
  ])
  monkeypatch.setattr(requests, 'get', lambda *_a, **_kw: next(get_seq))
  assert msa_server._query_server(
      ['ACDE'], use_env=False, host_url='https://example.test'
  ) == ['>101\nACDE\n>h1\nAC-E\n']


def test_fill_missing_msas_rejects_partial_nonempty_paired_and_preserves_mixed_fields(
    monkeypatch,
):
  """Partial nonempty paired_msa fails loudly before querying; empty paired/unpaired/templates preserved."""
  query_mock = mock.Mock(
      side_effect=lambda seqs, *, use_pairing=False, **_kw: [
          f'>10{i + 1}\n{s}\n>hit\n{s}\n' for i, s in enumerate(seqs)
      ]
  )
  monkeypatch.setattr(msa_server, '_query_server', query_mock)

  partial_paired = folding_input.Input(
      name='partial_paired',
      chains=[
          folding_input.ProteinChain(
              id='A',
              sequence='ACDE',
              ptms=[],
              unpaired_msa=None,
              paired_msa='>101\nACDE\n>sp1\nAC-E\n',
          ),
          folding_input.ProteinChain(
              id='B',
              sequence='WYWY',
              ptms=[],
              unpaired_msa=None,
              paired_msa=None,
          ),
      ],
      rng_seeds=[1],
  )
  with pytest.raises(ValueError, match='Cannot fill missing paired_msa'):
    msa_server.fill_missing_msas(partial_paired)
  assert query_mock.call_count == 0

  # Non-protein/RNA input (DNA + ligand only) is a no-op.
  non_prot = folding_input.Input(
      name='dna_lig',
      chains=[
          folding_input.DnaChain(id='D', sequence='ACGT', modifications=[]),
          folding_input.Ligand(id='L', ccd_ids=['ATP']),
      ],
      rng_seeds=[1],
  )
  assert msa_server.fill_missing_msas(non_prot) is non_prot
  assert query_mock.call_count == 0

  # Explicit empty paired_msa='' on one chain allows pairing remaining None chains,
  # while explicit unpaired_msa='', templates=[], and templates=None are preserved.
  mixed = folding_input.Input(
      name='mixed',
      chains=[
          folding_input.ProteinChain(
              id='A',
              sequence='ACDE',
              ptms=[],
              unpaired_msa='',
              paired_msa='',
              templates=[],
          ),
          folding_input.ProteinChain(
              id='B',
              sequence='WYWY',
              ptms=[],
              unpaired_msa=None,
              paired_msa=None,
              templates=None,
          ),
          folding_input.ProteinChain(
              id='C',
              sequence='KKKK',
              ptms=[],
              unpaired_msa='',
              paired_msa=None,
              templates=[],
          ),
      ],
      rng_seeds=[1],
  )
  filled = msa_server.fill_missing_msas(mixed)
  assert filled.protein_chains[0].unpaired_msa == ''
  assert filled.protein_chains[0].paired_msa == ''
  assert filled.protein_chains[0].templates == ()
  assert filled.protein_chains[1].unpaired_msa == '>101\nWYWY\n>hit\nWYWY\n'
  assert filled.protein_chains[1].paired_msa == '>101\nWYWY\n>hit\nWYWY\n'
  assert filled.protein_chains[1].templates is None
  assert filled.protein_chains[2].unpaired_msa == ''
  assert filled.protein_chains[2].paired_msa == '>102\nKKKK\n>hit\nKKKK\n'
  assert filled.protein_chains[2].templates == ()


def test_query_server_use_pairing_and_incomplete_pair_a3m(monkeypatch):
  """Direct use_pairing=True hits ticket/pair, parses pair.a3m, deduplicates, and rejects partial pairs."""
  monkeypatch.setattr(msa_server.time, 'sleep', lambda _s: None)
  seen_posts: list[tuple[str, dict]] = []

  pair_a3m = (
      b'#4,4\t1,1\n'
      b'>101\nACDE\n>sp1\nAC-E\n\x00'
      b'>102\nWYWY\n>sp1\nW-WY\n\x00'
  )
  archive = _make_tar({
      'pair.a3m': pair_a3m,
      'pdb70.m8': b'101\t1abc_A\t0.9\n',
  })

  def fake_post(url, *, data=None, **_kw):
    seen_posts.append((url, dict(data or {})))
    return _FakeResponse(status_code=200, json_data={'status': 'COMPLETE', 'id': 'p1'})

  monkeypatch.setattr(requests, 'post', fake_post)
  monkeypatch.setattr(
      requests, 'get', lambda *_a, **_kw: _FakeResponse(status_code=200, content=archive)
  )

  template_hits: dict[str, list[str]] = {}
  res = msa_server._query_server(
      ['ACDE', 'WYWY', 'ACDE'],
      use_pairing=True,
      use_env=True,
      host_url='https://example.test',
      template_hits=template_hits,
  )
  assert seen_posts == [(
      'https://example.test/ticket/pair',
      {'q': '>101\nACDE\n>102\nWYWY\n', 'mode': 'pairgreedy-env'},
  )]
  assert template_hits == {}
  assert res == [
      '>101\nACDE\n>sp1\nAC-E\n',
      '>102\nWYWY\n>sp1\nW-WY\n',
      '>101\nACDE\n>sp1\nAC-E\n',
  ]

  # Incomplete pair.a3m (missing >102), missing pair.a3m, and unequal record counts fail loudly.
  for bad_files, expected_msg in (
      ({'pair.a3m': b'>101\nACDE\n>sp1\nAC-E\n\x00'}, 'incomplete paired MSA'),
      ({'other.txt': b'empty'}, 'incomplete paired MSA'),
      (
          {
              'pair.a3m': (
                  b'>101\nACDE\n>sp1\nAC-E\n>sp2\nA-DE\n\x00'
                  b'>102\nWYWY\n>sp1\nW-WY\n\x00'
              )
          },
          'misaligned paired MSA',
      ),
  ):
    bad_archive = _make_tar(bad_files)
    monkeypatch.setattr(
        requests,
        'get',
        lambda *_a, _c=bad_archive, **_kw: _FakeResponse(status_code=200, content=_c),
    )
    with pytest.raises(RuntimeError, match=expected_msg):
      msa_server._query_server(
          ['ACDE', 'WYWY'],
          use_pairing=True,
          use_env=False,
          host_url='https://example.test',
      )
  assert seen_posts[-1][1]['mode'] == 'pairgreedy'

  fold_in = folding_input.Input(
      name='partial_pair_res',
      chains=[
          folding_input.ProteinChain(
              id='A', sequence='ACDE', ptms=[], unpaired_msa='>q\nACDE\n', paired_msa=None
          ),
          folding_input.ProteinChain(
              id='B', sequence='WYWY', ptms=[], unpaired_msa='>q\nWYWY\n', paired_msa=None
          ),
      ],
      rng_seeds=[1],
  )
  for bad_pair_res, expected_msg in (
      (['>101\nACDE\n>sp1\nAC-E\n', ''], 'incomplete paired MSA'),
      (
          ['>101\nACDE\n>sp1\nAC-E\n>sp2\nA-DE\n', '>102\nWYWY\n>sp1\nW-WY\n'],
          'misaligned paired MSA',
      ),
  ):
    monkeypatch.setattr(
        msa_server,
        '_query_server',
        lambda _seqs, _r=bad_pair_res, **_kw: _r,
    )
    with pytest.raises(RuntimeError, match=expected_msg):
      msa_server.fill_missing_msas(fold_in)


def test_query_server_poll_retry_accounting_and_total_poll_bound(monkeypatch):
  """Transient poll errors do not burn wait retries; alternating statuses hit _MAX_POLL_ATTEMPTS."""
  monkeypatch.setattr(msa_server.time, 'sleep', lambda _s: None)
  monkeypatch.setattr(msa_server.random, 'randint', lambda _a, _b: 0)
  monkeypatch.setattr(msa_server, '_MAX_STATUS_WAIT_RETRIES', 2)
  monkeypatch.setattr(
      requests,
      'post',
      lambda *_a, **_kw: _FakeResponse(
          status_code=200, json_data={'status': 'RUNNING', 'id': 'j_err'}
      ),
  )
  archive = _make_tar({'uniref.a3m': b'>101\nACDE\n>hit\nAC-E\n'})
  poll_seq = iter([
      _FakeResponse(status_code=429, json_data={'status': 'RATELIMIT'}),
      _FakeResponse(status_code=502),
      _FakeResponse(status_code=502),
      _FakeResponse(status_code=429, json_data={'status': 'RATELIMIT'}),
      _FakeResponse(status_code=200, json_data={'status': 'COMPLETE'}),
      _FakeResponse(status_code=200, content=archive),
  ])
  monkeypatch.setattr(requests, 'get', lambda *_a, **_kw: next(poll_seq))
  assert msa_server._query_server(
      ['ACDE'], use_env=False, host_url='https://example.test'
  ) == ['>101\nACDE\n>hit\nAC-E\n']

  monkeypatch.setattr(msa_server, '_MAX_POLL_ATTEMPTS', 4)
  alt_seq = iter([
      _FakeResponse(status_code=200, json_data={'status': 'RUNNING'}),
      _FakeResponse(status_code=429, json_data={'status': 'RATELIMIT'}),
      _FakeResponse(status_code=200, json_data={'status': 'PENDING'}),
      _FakeResponse(status_code=429, json_data={'status': 'RATELIMIT'}),
      _FakeResponse(status_code=200, json_data={'status': 'RUNNING'}),
  ])
  monkeypatch.setattr(requests, 'get', lambda *_a, **_kw: next(alt_seq))
  with pytest.raises(RuntimeError, match='poll exceeded 4 attempts'):
    msa_server._query_server(['ACDE'], host_url='https://example.test')


def test_query_server_and_fetch_template_reject_dot_segments_and_bad_archives(
    monkeypatch,
):
  """Dot-segment IDs/targets fail before HTTP; fetch_template strips targets and surfaces archive errors."""
  monkeypatch.setattr(msa_server.time, 'sleep', lambda _s: None)
  get_mock = mock.Mock(
      return_value=_FakeResponse(
          status_code=200, json_data={'status': 'ERROR'}, content=b''
      )
  )
  monkeypatch.setattr(requests, 'get', get_mock)
  for bad_id in ('.', '..', ' .. '):
    monkeypatch.setattr(
        requests,
        'post',
        lambda *_a, _id=bad_id, **_kw: _FakeResponse(
            status_code=200, json_data={'status': 'RUNNING', 'id': _id}
        ),
    )
    with pytest.raises(RuntimeError, match='invalid job id'):
      msa_server._query_server(['ACDE'], host_url='https://example.test')

  for bad_target in ('', '   ', '.', '..', '_A', '.._A'):
    with pytest.raises(ValueError, match='Invalid template target'):
      msa_server.fetch_template(bad_target, host_url='https://example.test')
  assert get_mock.call_count == 0

  seen_tpl_urls: list[str] = []
  ok_cif_tar = _make_tar({'1abc.cif': b'data_1abc\n#\n'})

  def fake_get_tpl(url, **_kw):
    seen_tpl_urls.append(url)
    return _FakeResponse(status_code=200, content=ok_cif_tar)

  monkeypatch.setattr(requests, 'get', fake_get_tpl)
  assert msa_server.fetch_template(' 1ABC_A ', host_url='https://example.test') == 'data_1abc\n#\n'
  assert seen_tpl_urls == ['https://example.test/template/1ABC_A']

  missing_cif_tar = _make_tar({'other.txt': b'nope'})
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=missing_cif_tar),
  )
  with pytest.raises(RuntimeError, match='no structure came back'):
    msa_server.fetch_template('1ABC_A', host_url='https://example.test')

  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=b'not-a-gzip-tar'),
  )
  with pytest.raises(tarfile.TarError):
    msa_server.fetch_template('1ABC_A', host_url='https://example.test')


def test_query_server_a3m_parsing_edge_cases_and_archive_validation(monkeypatch):
  """Non-ASCII/huge IDs ignored; embedded # comments stripped; bad/empty unpaired archives rejected."""
  monkeypatch.setattr(msa_server.time, 'sleep', lambda _s: None)
  monkeypatch.setattr(
      requests,
      'post',
      lambda *_a, **_kw: _FakeResponse(
          status_code=200, json_data={'status': 'COMPLETE', 'id': ' j_ids '}
      ),
  )

  huge_id = ('9' * 5000).encode('ascii')
  weird_archive = _make_tar({
      'uniref.a3m': (
          '>١٠١\nACDE\n>bad_arabic\nAAAA\n\x00'.encode('utf-8')
          + b'>+101\nACDE\n>bad_plus\nAAAA\n\x00'
          + b'>' + huge_id + b'\nACDE\n>bad_huge\nAAAA\n\x00'
          + b'>101\n#embedded comment\nAC\n#mid\nDE\n>good_hit\n#hit comment\nAC-E\n\x00'
      ),
      'pdb70.m8': huge_id + b'\t9zzz_A\t0.9\n101\t1abc_A\t0.9\n',
  })
  seen_dl_urls: list[str] = []

  def fake_get(url, **_kw):
    seen_dl_urls.append(url)
    return _FakeResponse(status_code=200, content=weird_archive)

  monkeypatch.setattr(requests, 'get', fake_get)
  hits: dict[str, list[str]] = {}
  res = msa_server._query_server(
      ['ACDE'], use_env=False, host_url='https://example.test', template_hits=hits
  )
  assert hits == {'ACDE': ['1abc_A']}
  assert seen_dl_urls == ['https://example.test/result/download/j_ids']
  seqs, descs = parsers.parse_fasta(res[0])
  assert list(seqs) == ['ACDE', 'AC-E']
  assert list(descs) == ['101', 'good_hit']

  # Mismatched query across merged files, lowercase query, missing uniref.a3m, or missing blocks fail loudly.
  for bad_files, expected_msg in (
      (
          {
              'uniref.a3m': b'>101\nACDE\n>u1\nAC-E\n\x00',
              'bfd.mgnify30.metaeuk30.smag30.a3m': b'>101\nWYWY\n>b1\nW-WY\n\x00',
          },
          'mismatched query sequence',
      ),
      (
          {'uniref.a3m': b'>101\nacde\n>h1\nAC-E\n\x00', 'pdb70.m8': b'101\t1abc_A\t0.9\n'},
          'mismatched query sequence',
      ),
      ({'other.txt': b'nope'}, 'missing uniref.a3m'),
      ({'uniref.a3m': b'>999\nACDE\n'}, 'incomplete unpaired MSA'),
  ):
    bad_tar = _make_tar(bad_files)
    monkeypatch.setattr(
        requests,
        'get',
        lambda *_a, _c=bad_tar, **_kw: _FakeResponse(status_code=200, content=_c),
    )
    rollback_hits: dict[str, list[str]] = {}
    with pytest.raises(RuntimeError, match=expected_msg):
      msa_server._query_server(
          ['ACDE'],
          use_env=True,
          host_url='https://example.test',
          template_hits=rollback_hits,
      )
    assert rollback_hits == {}


def test_query_server_retry_policies_logging_and_empty_short_circuit(monkeypatch, caplog):
  """Empty short-circuit, timeout backoff/logging, 429 retry, 400/404 fail-fast, TypeError propagates."""
  sleeps: list[float] = []
  monkeypatch.setattr(msa_server.time, 'sleep', sleeps.append)
  monkeypatch.setattr(msa_server.random, 'randint', lambda _a, _b: 0)

  # 1. Empty sequences short-circuits without any HTTP requests.
  post_mock = mock.Mock(
      return_value=_FakeResponse(status_code=200, json_data={'status': 'ERROR'})
  )
  monkeypatch.setattr(requests, 'post', post_mock)
  assert msa_server._query_server([], host_url='https://example.test') == []
  assert post_mock.call_count == 0

  # 2. Submit Timeout backs off 5 times, chains __cause__, and drops 'retrying...' on final attempt.
  sleeps.clear()
  caplog.clear()
  monkeypatch.setattr(
      requests,
      'post',
      mock.Mock(side_effect=requests.exceptions.Timeout('timed out')),
  )
  with caplog.at_level('WARNING', logger=msa_server.logger.name):
    with pytest.raises(RuntimeError, match='submit failed after 5 retries') as exc_info:
      msa_server._query_server(['ACDE'], host_url='https://example.test')
  assert sleeps == [5, 5, 5, 5, 5]
  assert isinstance(exc_info.value.__cause__, requests.exceptions.Timeout)
  timeout_logs = [r.message for r in caplog.records if 'timeout on submit' in r.message]
  assert len(timeout_logs) == 6
  assert all('retrying...' in msg for msg in timeout_logs[:5])
  assert 'retrying...' not in timeout_logs[5]

  # 3. HTTP 429 without status=='RATELIMIT' retries 5 times; download 500 retries 5 times with no trailing sleep.
  sleeps.clear()
  monkeypatch.setattr(
      requests,
      'post',
      lambda *_a, **_kw: _FakeResponse(status_code=429, json_data={'status': 'ERROR'}),
  )
  with pytest.raises(RuntimeError, match='submit failed after 5 retries') as exc_429:
    msa_server._query_server(['ACDE'], host_url='https://example.test')
  assert sleeps == [5, 5, 5, 5, 5]
  assert isinstance(exc_429.value.__cause__, requests.HTTPError)

  sleeps.clear()
  monkeypatch.setattr(
      requests,
      'post',
      lambda *_a, **_kw: _FakeResponse(
          status_code=200, json_data={'status': 'COMPLETE', 'id': 'j_dl'}
      ),
  )
  monkeypatch.setattr(
      requests, 'get', lambda *_a, **_kw: _FakeResponse(status_code=500)
  )
  with pytest.raises(RuntimeError, match='download failed after 5 retries'):
    msa_server._query_server(['ACDE'], host_url='https://example.test')
  assert sleeps == [5, 5, 5, 5, 5]

  # 4. Non-retryable HTTP 400/404 fails fast without sleeping; programming errors (TypeError) are not swallowed.
  for status_code in (400, 404):
    sleeps.clear()
    monkeypatch.setattr(
        requests,
        'post',
        lambda *_a, _sc=status_code, **_kw: _FakeResponse(status_code=_sc),
    )
    with pytest.raises(RuntimeError, match='submit failed'):
      msa_server._query_server(['ACDE'], host_url='https://example.test')
    assert sleeps == []

  monkeypatch.setattr(
      requests, 'post', mock.Mock(side_effect=TypeError('unexpected bug'))
  )
  with pytest.raises(TypeError, match='unexpected bug'):
    msa_server._query_server(['ACDE'], host_url='https://example.test')


def test_paired_validation_duplicates_widths_homomer_and_template_hits_rollback(
    monkeypatch,
):
  """Duplicate paired blocks and width mismatches fail; whitespace-only normalizes; template_hits rolls back."""
  monkeypatch.setattr(msa_server.time, 'sleep', lambda _s: None)
  monkeypatch.setattr(
      requests,
      'post',
      lambda *_a, **_kw: _FakeResponse(
          status_code=200, json_data={'status': 'COMPLETE', 'id': 'p_val'}
      ),
  )

  # 1. Duplicate paired query block, empty paired record, and mismatched aligned width fail loudly.
  for bad_pair, expected_msg in (
      (
          b'>101\nACDE\n>s1\nAC-E\n\x00>101\nACDE\n>s2\nA-DE\n\x00>102\nWYWY\n>s1\nW-WY\n\x00',
          'duplicate paired query block',
      ),
      (
          b'>101\nACDE\n>s1\n\n\x00>102\nWYWY\n>s1\nW-WY\n\x00',
          'empty sequence record',
      ),
      (
          b'>101\nACDE\n>s1\nAC\n\x00>102\nWYWY\n>s1\nW-WY\n\x00',
          'sequence width',
      ),
  ):
    bad_tar = _make_tar({'pair.a3m': bad_pair})
    monkeypatch.setattr(
        requests,
        'get',
        lambda *_a, _c=bad_tar, **_kw: _FakeResponse(status_code=200, content=_c),
    )
    with pytest.raises(RuntimeError, match=expected_msg):
      msa_server._query_server(
          ['ACDE', 'WYWY'], use_pairing=True, host_url='https://example.test'
      )

  # 2. A3M lowercase insertions in paired hits preserve aligned width and pass validation,
  # while unsupported '.' characters fail validation in both paired and unpaired MSAs.
  ins_tar = _make_tar({
      'pair.a3m': (
          b'>101\nACDE\n>s1\nACab-E\n\x00'
          b'>102\nWYWY\n>s1\nWxy-WY\n\x00'
      )
  })
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=ins_tar),
  )
  assert msa_server._query_server(
      ['ACDE', 'WYWY'], use_pairing=True, host_url='https://example.test'
  ) == ['>101\nACDE\n>s1\nACab-E\n', '>102\nWYWY\n>s1\nWxy-WY\n']

  dot_paired_tar = _make_tar({
      'pair.a3m': (
          b'>101\nACDE\n>s1\nACab-E\n\x00'
          b'>102\nWYWY\n>s1\nW.xy-WY\n\x00'
      )
  })
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=dot_paired_tar),
  )
  with pytest.raises(RuntimeError, match='unsupported "." character'):
    msa_server._query_server(
        ['ACDE', 'WYWY'], use_pairing=True, host_url='https://example.test'
    )

  # 2b. Unpaired hits are also validated for aligned width, empty records, and '.' characters,
  # without mutating caller template_hits on failure.
  for bad_unpaired_a3m, expected_err in [
      (b'>101\nACDE\n>u1\nACD\n\x00', 'sequence width'),
      (b'>101\nACDE\n>u1\nAC.DE\n\x00', 'unsupported "." character'),
      (b'>101\nACDE\n>u1\n\x00', 'empty sequence record'),
  ]:
    bad_unpaired_tar = _make_tar({
        'uniref.a3m': bad_unpaired_a3m,
        'pdb70.m8': b'101\t1abc_A\t0.9\n',
    })
    monkeypatch.setattr(
        requests,
        'get',
        lambda *_a, _c=bad_unpaired_tar, **_kw: _FakeResponse(
            status_code=200, content=_c
        ),
    )
    unpaired_hits: dict[str, list[str]] = {'KEEP': ['9zzz_A']}
    with pytest.raises(RuntimeError, match=expected_err):
      msa_server._query_server(
          ['ACDE'],
          use_env=False,
          host_url='https://example.test',
          template_hits=unpaired_hits,
      )
    assert unpaired_hits == {'KEEP': ['9zzz_A']}

  # 2c. Client-configuration request errors are not treated as retryable.
  for non_retryable in (
      requests.exceptions.InvalidURL('bad url'),
      requests.exceptions.MissingSchema('missing schema'),
      requests.exceptions.InvalidSchema('bad schema'),
      requests.exceptions.InvalidHeader('bad header'),
      requests.exceptions.URLRequired('url required'),
  ):
    assert not msa_server._is_retryable_error(non_retryable)

  # 3. fill_missing_msas rolls back template_hits when paired query or post-query construction fails.
  heteromer = folding_input.Input(
      name='rollback',
      chains=[
          folding_input.ProteinChain(
              id='A', sequence='ACDE', ptms=[], unpaired_msa=None, paired_msa=None
          ),
          folding_input.ProteinChain(
              id='B', sequence='WYWY', ptms=[], unpaired_msa=None, paired_msa=None
          ),
      ],
      rng_seeds=[1],
  )

  def fake_query_fail_paired(seqs, *, use_pairing=False, template_hits=None, **_kw):
    if use_pairing:
      raise RuntimeError('paired search failed')
    if template_hits is not None:
      template_hits['ACDE'] = ['1abc_A']
    return [f'>10{i + 1}\n{s}\n' for i, s in enumerate(seqs)]

  monkeypatch.setattr(msa_server, '_query_server', fake_query_fail_paired)
  caller_hits: dict[str, list[str]] = {'EXISTING': ['9zzz_A']}
  with pytest.raises(RuntimeError, match='paired search failed'):
    msa_server.fill_missing_msas(heteromer, template_hits=caller_hits)
  assert caller_hits == {'EXISTING': ['9zzz_A']}

  def fake_query_ok_then_construct_fails(
      seqs, *, use_pairing=False, template_hits=None, **_kw
  ):
    if not use_pairing and template_hits is not None:
      template_hits['ACDE'] = ['1abc_A']
    return [f'>10{i + 1}\n{s}\n' for i, s in enumerate(seqs)]

  with monkeypatch.context() as mp:
    mp.setattr(
        msa_server, '_query_server', fake_query_ok_then_construct_fails
    )
    mp.setattr(
        msa_server.dataclasses,
        'replace',
        mock.Mock(side_effect=RuntimeError('replace failed')),
    )
    with pytest.raises(RuntimeError, match='replace failed'):
      msa_server.fill_missing_msas(heteromer, template_hits=caller_hits)
  assert caller_hits == {'EXISTING': ['9zzz_A']}

  # 4. Whitespace-only paired blocks normalize to '' in fill_missing_msas.
  monkeypatch.setattr(
      msa_server,
      '_query_server',
      lambda seqs, *, use_pairing=False, **_kw: (
          ['  \n ', '\t'] if use_pairing else [f'>101\n{s}\n' for s in seqs]
      ),
  )
  filled_ws = msa_server.fill_missing_msas(heteromer)
  assert all(c.paired_msa == '' for c in filled_ws.protein_chains)

  # 5. Homomer (duplicate protein sequence) does not invoke ticket/pair.
  query_calls: list[tuple[list[str], bool]] = []

  def fake_query_homomer(seqs, *, use_pairing=False, **_kw):
    query_calls.append((list(seqs), use_pairing))
    return [f'>101\n{seqs[0]}\n>h1\n{seqs[0]}\n']

  monkeypatch.setattr(msa_server, '_query_server', fake_query_homomer)
  homomer = folding_input.Input(
      name='homomer',
      chains=[
          folding_input.ProteinChain(
              id='A', sequence='ACDE', ptms=[], unpaired_msa=None, paired_msa=None
          ),
          folding_input.ProteinChain(
              id='B', sequence='ACDE', ptms=[], unpaired_msa=None, paired_msa=None
          ),
      ],
      rng_seeds=[1],
  )
  filled_homomer = msa_server.fill_missing_msas(homomer)
  assert query_calls == [(['ACDE'], False)]
  assert all(c.paired_msa == '' for c in filled_homomer.protein_chains)


def test_a3m_alphabet_uniref_coverage_trailing_slash_and_poll_download_4xx(
    monkeypatch,
):
  """Validate full AF3 A3M alphabet, uniref coverage before env merge, trailing-slash tar names, and poll/download 4xx."""
  sleeps: list[float] = []
  monkeypatch.setattr(msa_server.time, 'sleep', sleeps.append)
  monkeypatch.setattr(
      requests,
      'post',
      lambda *_a, **_kw: _FakeResponse(
          status_code=200, json_data={'status': 'COMPLETE', 'id': 'v7_job'}
      ),
  )

  # 1. Invalid A3M characters (non-UTF-8 -> U+FFFD, stop '*', space, digit) fail
  #    in both paired and unpaired MSAs without committing template_hits.
  for bad_bytes in (b'AC\xffE', b'AC*E', b'A DE', b'AC1E'):
    unpaired_tar = _make_tar({
        'uniref.a3m': b'>101\nACDE\n>h1\n' + bad_bytes + b'\n\x00',
        'pdb70.m8': b'101\t1abc_A\t0.9\n',
    })
    monkeypatch.setattr(
        requests,
        'get',
        lambda *_a, _c=unpaired_tar, **_kw: _FakeResponse(
            status_code=200, content=_c
        ),
    )
    hits: dict[str, list[str]] = {'KEEP': ['9zzz_A']}
    with pytest.raises(RuntimeError, match='unsupported'):
      msa_server._query_server(
          ['ACDE'],
          use_env=False,
          host_url='https://example.test',
          template_hits=hits,
      )
    assert hits == {'KEEP': ['9zzz_A']}

    paired_tar = _make_tar({
        'pair.a3m': (
            b'>101\nACDE\n>s1\n' + bad_bytes + b'\n\x00'
            b'>102\nWYWY\n>s1\nWYWY\n\x00'
        ),
    })
    monkeypatch.setattr(
        requests,
        'get',
        lambda *_a, _c=paired_tar, **_kw: _FakeResponse(
            status_code=200, content=_c
        ),
    )
    with pytest.raises(RuntimeError, match='unsupported'):
      msa_server._query_server(
          ['ACDE', 'WYWY'], use_pairing=True, host_url='https://example.test'
      )

  # 2. Missing query block in uniref.a3m is not masked by bfd env hits.
  masked_tar = _make_tar({
      'uniref.a3m': b'>101\nACDE\n>u1\nACDE\n\x00',
      'bfd.mgnify30.metaeuk30.smag30.a3m': (
          b'>101\nACDE\n>e1\nACDE\n\x00>102\nWYWY\n>e2\nWYWY\n\x00'
      ),
      'pdb70.m8': b'101\t1abc_A\t0.9\n',
  })
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=masked_tar),
  )
  masked_hits: dict[str, list[str]] = {'KEEP': ['9zzz_A']}
  with pytest.raises(
      RuntimeError, match='uniref.a3m missing query blocks \\[102\\]'
  ):
    msa_server._query_server(
        ['ACDE', 'WYWY'],
        use_env=True,
        host_url='https://example.test',
        template_hits=masked_hits,
    )
  assert masked_hits == {'KEEP': ['9zzz_A']}

  # 3. Trailing-slash regular tar member name is rejected by _safe_tar_parts.
  assert msa_server._safe_tar_parts('uniref.a3m/') is None
  slash_tar = _make_tar({'uniref.a3m/': b'>101\nACDE\n\x00'})
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=slash_tar),
  )
  with pytest.raises(RuntimeError, match='missing uniref.a3m'):
    msa_server._query_server(
        ['ACDE'], use_env=False, host_url='https://example.test'
    )

  # 4. Non-retryable 400/404 during poll and download fails fast on first attempt.
  for status_code in (400, 404):
    sleeps.clear()
    poll_calls = 0

    def _poll_4xx(*_a, _sc=status_code, **_kw):
      nonlocal poll_calls
      poll_calls += 1
      return _FakeResponse(status_code=_sc)

    monkeypatch.setattr(
        requests,
        'post',
        lambda *_a, **_kw: _FakeResponse(
            status_code=200, json_data={'status': 'PENDING', 'id': 'p4xx'}
        ),
    )
    monkeypatch.setattr(requests, 'get', _poll_4xx)
    with pytest.raises(RuntimeError, match='poll failed'):
      msa_server._query_server(['ACDE'], host_url='https://example.test')
    assert poll_calls == 1
    assert len(sleeps) == 1

    sleeps.clear()
    dl_calls = 0

    def _dl_4xx(*_a, _sc=status_code, **_kw):
      nonlocal dl_calls
      dl_calls += 1
      return _FakeResponse(status_code=_sc)

    monkeypatch.setattr(
        requests,
        'post',
        lambda *_a, **_kw: _FakeResponse(
            status_code=200, json_data={'status': 'COMPLETE', 'id': 'd4xx'}
        ),
    )
    monkeypatch.setattr(requests, 'get', _dl_4xx)
    with pytest.raises(RuntimeError, match='download failed'):
      msa_server._query_server(['ACDE'], host_url='https://example.test')
    assert dl_calls == 1
    assert sleeps == []


def test_tar_hardening_empty_headers_query_identity_strict_m8_and_http_408(
    monkeypatch,
):
  """Terminal '.', duplicate tar members, size/count limits, empty '>' headers, query identity, strict pdb70.m8 UTF-8, and HTTP 408 retries."""
  sleeps: list[float] = []
  monkeypatch.setattr(msa_server.time, 'sleep', sleeps.append)
  monkeypatch.setattr(msa_server.random, 'randint', lambda _a, _b: 0)

  # 1. _safe_tar_parts rejects terminal '.' segments while normalizing leading/interior '.'.
  for bad_name in ('.', './.', 'uniref.a3m/.', 'sub/uniref.a3m/.', '/uniref.a3m', 'a/../uniref.a3m'):
    assert msa_server._safe_tar_parts(bad_name) is None
  assert msa_server._safe_tar_parts('./uniref.a3m') == ('uniref.a3m',)
  assert msa_server._safe_tar_parts('sub/./uniref.a3m') == ('sub', 'uniref.a3m')

  monkeypatch.setattr(
      requests,
      'post',
      lambda *_a, **_kw: _FakeResponse(
          status_code=200, json_data={'status': 'COMPLETE', 'id': 'v8_job'}
      ),
  )

  # 2. Duplicate equal-path and equal-depth tar members are rejected; shallower member still wins.
  def _make_tar_entries(entries: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tf:
      for name, data in entries:
        info = tarfile.TarInfo(name=name)
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()

  for dup_entries in (
      [('uniref.a3m', b'>101\nACDE\n'), ('uniref.a3m', b'>101\nACDE\n>h\nAC-E\n')],
      [('a/uniref.a3m', b'>101\nACDE\n'), ('b/uniref.a3m', b'>101\nACDE\n>h\nAC-E\n')],
  ):
    dup_tar = _make_tar_entries(dup_entries)
    monkeypatch.setattr(
        requests,
        'get',
        lambda *_a, _c=dup_tar, **_kw: _FakeResponse(status_code=200, content=_c),
    )
    with pytest.raises(RuntimeError, match='ambiguous archive'):
      msa_server._query_server(
          ['ACDE'], use_env=False, host_url='https://example.test'
      )

  shallow_wins = _make_tar_entries([
      ('a/uniref.a3m', b'>101\nACDE\n>h1\nAAAA\n'),
      ('b/uniref.a3m', b'>101\nACDE\n>h2\nCCCC\n'),
      ('uniref.a3m', b'>101\nACDE\n>root\nAC-E\n'),
  ])
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=shallow_wins),
  )
  assert msa_server._query_server(
      ['ACDE'], use_env=False, host_url='https://example.test'
  ) == ['>101\nACDE\n>root\nAC-E\n']

  dup_tpl_tar = _make_tar_entries([
      ('a/1abc.cif', b'data_a\n'),
      ('b/1abc.cif', b'data_b\n'),
  ])
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=dup_tpl_tar),
  )
  with pytest.raises(RuntimeError, match='ambiguous template archive'):
    msa_server.fetch_template('1ABC_A', host_url='https://example.test')

  # 3. Archive size, member count, member size, and template size limits fail loudly.
  big_tar = _make_tar({'uniref.a3m': b'>101\nACDE\n>h1\nAC-E\n'})
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=big_tar),
  )
  with monkeypatch.context() as mp:
    mp.setattr(msa_server, '_MAX_ARCHIVE_BYTES', 4)
    with pytest.raises(RuntimeError, match='archive exceeds 4 bytes'):
      msa_server._query_server(['ACDE'], use_env=False, host_url='https://example.test')
  with monkeypatch.context() as mp:
    mp.setattr(msa_server, '_MAX_MEMBER_BYTES', 4)
    with pytest.raises(RuntimeError, match='member uniref.a3m exceeds 4 bytes'):
      msa_server._query_server(['ACDE'], use_env=False, host_url='https://example.test')
  many_tar = _make_tar({'a.txt': b'1', 'b.txt': b'2', 'uniref.a3m': b'>101\nACDE\n'})
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=many_tar),
  )
  with monkeypatch.context() as mp:
    mp.setattr(msa_server, '_MAX_TAR_MEMBERS', 2)
    with pytest.raises(RuntimeError, match='exceeded 2 tar members'):
      msa_server._query_server(['ACDE'], use_env=False, host_url='https://example.test')

  tpl_tar = _make_tar({'1abc.cif': b'data_1abc_long_payload\n'})
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=tpl_tar),
  )
  with monkeypatch.context() as mp:
    mp.setattr(msa_server, '_MAX_TEMPLATE_BYTES', 8)
    with pytest.raises(RuntimeError, match='template archive exceeds 8 bytes'):
      msa_server.fetch_template('1ABC_A', host_url='https://example.test')

  # 4. Empty FASTA hit headers ('>\n') and direct '#' comment lines fail validation.
  empty_hdr_unpaired = _make_tar({'uniref.a3m': b'>101\nACDE\n>\nAC-E\n\x00'})
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=empty_hdr_unpaired),
  )
  with pytest.raises(RuntimeError, match='empty FASTA header'):
    msa_server._query_server(['ACDE'], use_env=False, host_url='https://example.test')

  empty_hdr_paired = _make_tar({
      'pair.a3m': b'>101\nACDE\n>   \nAC-E\n\x00>102\nWYWY\n>s1\nW-WY\n\x00',
  })
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=empty_hdr_paired),
  )
  with pytest.raises(RuntimeError, match='empty FASTA header'):
    msa_server._query_server(['ACDE', 'WYWY'], use_pairing=True, host_url='https://example.test')

  with pytest.raises(RuntimeError, match='unexpected "#" comment line'):
    msa_server._validate_paired_a3ms(
        ['#4\t1\n>101\nACDE\n', '>102\nWYWY\n'], expected_seqs=['ACDE', 'WYWY']
    )

  # 5. _validate_paired_a3ms enforces exact query identity (not just aligned width).
  with pytest.raises(RuntimeError, match='mismatched query sequence'):
    msa_server._validate_paired_a3ms(
        ['>101\nAAAA\n>s1\nAA-A\n', '>102\nWYWY\n>s1\nW-WY\n'],
        expected_seqs=['ACDE', 'WYWY'],
    )

  # 6. pdb70.m8 requires strict UTF-8 (no silent U+FFFD template IDs) and does not mutate caller hits.
  bad_m8_tar = _make_tar({
      'uniref.a3m': b'>101\nACDE\n>h1\nAC-E\n\x00',
      'pdb70.m8': b'101\t1ab\xff_A\t0.9\n',
  })
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=bad_m8_tar),
  )
  strict_hits: dict[str, list[str]] = {'KEEP': ['9zzz_A']}
  with pytest.raises(RuntimeError, match='invalid UTF-8'):
    msa_server._query_server(
        ['ACDE'],
        use_env=False,
        host_url='https://example.test',
        template_hits=strict_hits,
    )
  assert strict_hits == {'KEEP': ['9zzz_A']}
  for bad_tpl in ('1abc\x00_A', '1ab\ufffd_A', 'a/b_A'):
    with pytest.raises(ValueError, match='Invalid template target'):
      msa_server.fetch_template(bad_tpl, host_url='https://example.test')

  # 7. HTTP 408 Request Timeout is retried across submit, poll, and download.
  ok_tar = _make_tar({'uniref.a3m': b'>101\nACDE\n>h1\nAC-E\n'})
  post_408 = iter([
      _FakeResponse(status_code=408),
      _FakeResponse(status_code=200, json_data={'status': 'RUNNING', 'id': 'j408'}),
  ])
  get_408 = iter([
      _FakeResponse(status_code=408),
      _FakeResponse(status_code=200, json_data={'status': 'COMPLETE'}),
      _FakeResponse(status_code=408),
      _FakeResponse(status_code=200, content=ok_tar),
  ])
  monkeypatch.setattr(requests, 'post', lambda *_a, **_kw: next(post_408))
  monkeypatch.setattr(requests, 'get', lambda *_a, **_kw: next(get_408))
  sleeps.clear()
  assert msa_server._query_server(
      ['ACDE'], use_env=False, host_url='https://example.test'
  ) == ['>101\nACDE\n>h1\nAC-E\n']
  assert len(sleeps) >= 3


def test_streaming_download_limits_response_close_and_cumulative_tar_budget(
    monkeypatch,
):
  """Download uses streaming with reliable close, fails fast on size caps, and bounds cumulative tar decompression."""
  sleeps: list[float] = []
  monkeypatch.setattr(msa_server.time, 'sleep', sleeps.append)
  monkeypatch.setattr(
      requests,
      'post',
      lambda *_a, **_kw: _FakeResponse(
          status_code=200, json_data={'status': 'COMPLETE', 'id': 'stream_job'}
      ),
  )

  # 1. Streaming download passes stream=True, closes response on success, and aborts early on oversized chunks.
  seen_stream_flags: list[bool | None] = []
  ok_tar = _make_tar({'uniref.a3m': b'>101\nACDE\n>h1\nAC-E\n'})
  ok_resp = _FakeResponse(status_code=200, content=ok_tar)

  def _ok_get(_url, **kw):
    seen_stream_flags.append(kw.get('stream'))
    return ok_resp

  monkeypatch.setattr(requests, 'get', _ok_get)
  assert msa_server._query_server(
      ['ACDE'], use_env=False, host_url='https://example.test'
  ) == ['>101\nACDE\n>h1\nAC-E\n']
  assert seen_stream_flags == [True]
  assert ok_resp.closed

  # Chunked overflow stops before draining trailing chunks and closes response without retrying.
  oversized_resp = _FakeResponse(
      status_code=200, chunks=[b'1234', b'5678', b'never_read']
  )
  monkeypatch.setattr(requests, 'get', lambda *_a, **_kw: oversized_resp)
  with monkeypatch.context() as mp:
    mp.setattr(msa_server, '_MAX_ARCHIVE_BYTES', 6)
    with pytest.raises(RuntimeError, match='archive exceeds 6 bytes'):
      msa_server._query_server(
          ['ACDE'], use_env=False, host_url='https://example.test'
      )
  assert oversized_resp.closed
  assert oversized_resp.chunks_yielded == 2

  # Content-Length header fail-fast reads zero chunks and closes response.
  header_resp = _FakeResponse(
      status_code=200,
      headers={'Content-Length': '999'},
      chunks=[b'never_read'],
  )
  monkeypatch.setattr(requests, 'get', lambda *_a, **_kw: header_resp)
  with monkeypatch.context() as mp:
    mp.setattr(msa_server, '_MAX_ARCHIVE_BYTES', 100)
    with pytest.raises(RuntimeError, match='archive exceeds 100 bytes'):
      msa_server._query_server(
          ['ACDE'], use_env=False, host_url='https://example.test'
      )
  assert header_resp.closed
  assert header_resp.chunks_yielded == 0

  # Mid-stream retryable RequestException closes failed response and succeeds on retry.
  broken_resp = _FakeResponse(
      status_code=200,
      chunks=[b'partial'],
      stream_error=requests.exceptions.ChunkedEncodingError('dropped'),
  )
  good_resp = _FakeResponse(status_code=200, content=ok_tar)
  retry_iter = iter([broken_resp, good_resp])
  monkeypatch.setattr(requests, 'get', lambda *_a, **_kw: next(retry_iter))
  sleeps.clear()
  assert msa_server._query_server(
      ['ACDE'], use_env=False, host_url='https://example.test'
  ) == ['>101\nACDE\n>h1\nAC-E\n']
  assert broken_resp.closed
  assert good_resp.closed
  assert len(sleeps) == 1

  # 2. fetch_template streams with stream=True, aborts oversized stream early, and closes response on error and success.
  tpl_ok_tar = _make_tar({'1abc.cif': b'data_1abc\n'})
  tpl_ok_resp = _FakeResponse(status_code=200, content=tpl_ok_tar)
  tpl_stream_flags: list[bool | None] = []

  def _tpl_ok_get(_url, **kw):
    tpl_stream_flags.append(kw.get('stream'))
    return tpl_ok_resp

  monkeypatch.setattr(requests, 'get', _tpl_ok_get)
  assert msa_server.fetch_template('1ABC_A', host_url='https://example.test') == 'data_1abc\n'
  assert tpl_stream_flags == [True]
  assert tpl_ok_resp.closed

  tpl_big_resp = _FakeResponse(
      status_code=200, chunks=[b'aaaa', b'bbbb', b'cccc']
  )
  monkeypatch.setattr(requests, 'get', lambda *_a, **_kw: tpl_big_resp)
  with monkeypatch.context() as mp:
    mp.setattr(msa_server, '_MAX_TEMPLATE_BYTES', 5)
    with pytest.raises(RuntimeError, match='template archive exceeds 5 bytes'):
      msa_server.fetch_template('1ABC_A', host_url='https://example.test')
  assert tpl_big_resp.closed
  assert tpl_big_resp.chunks_yielded == 2

  tpl_err_resp = _FakeResponse(status_code=404)
  monkeypatch.setattr(requests, 'get', lambda *_a, **_kw: tpl_err_resp)
  with pytest.raises(requests.HTTPError):
    msa_server.fetch_template('1ABC_A', host_url='https://example.test')
  assert tpl_err_resp.closed

  # 3. Cumulative decompressed tar budget rejects archives with large skipped members (compressed bomb).
  padded_msa_tar = _make_tar({
      'skip1.bin': b'\x00' * 4096,
      'skip2.bin': b'\x00' * 4096,
      'uniref.a3m': b'>101\nACDE\n',
  })
  assert len(padded_msa_tar) < 1024  # compressed size is tiny
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=padded_msa_tar),
  )
  with monkeypatch.context() as mp:
    mp.setattr(msa_server, '_MAX_TAR_DECOMPRESSED_BYTES', 4096)
    with pytest.raises(RuntimeError, match='decompressed size exceeds 4096 bytes'):
      msa_server._query_server(
          ['ACDE'], use_env=False, host_url='https://example.test'
      )

  padded_tpl_tar = _make_tar({
      'skip1.bin': b'\x00' * 4096,
      'skip2.bin': b'\x00' * 4096,
      '1abc.cif': b'data_1abc\n',
  })
  assert len(padded_tpl_tar) < 1024
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=padded_tpl_tar),
  )
  with monkeypatch.context() as mp:
    mp.setattr(msa_server, '_MAX_TEMPLATE_DECOMPRESSED_BYTES', 4096)
    with pytest.raises(
        RuntimeError, match='template archive decompressed size exceeds 4096 bytes'
    ):
      msa_server.fetch_template('1ABC_A', host_url='https://example.test')

  # 4. Duplicate sequences in paired query still expand correctly while validating unique blocks once.
  pair_tar = _make_tar({
      'pair.a3m': b'>101\nACDE\n>s1\nAC-E\n\x00>102\nWYWY\n>s1\nW-WY\n\x00',
  })
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=pair_tar),
  )
  paired_out = msa_server._query_server(
      ['ACDE', 'ACDE', 'WYWY'],
      use_pairing=True,
      use_env=False,
      host_url='https://example.test',
  )
  assert paired_out == [
      '>101\nACDE\n>s1\nAC-E\n',
      '>101\nACDE\n>s1\nAC-E\n',
      '>102\nWYWY\n>s1\nW-WY\n',
  ]


def test_save_msas_writes_protein_and_rna_files(tmp_path):
  """save_msas writes unpaired and non-empty paired A3M files under output_dir/msas."""
  fold_input = folding_input.Input(
      name='save_test',
      chains=[
          folding_input.ProteinChain(
              id='A',
              sequence='ACDE',
              ptms=[],
              unpaired_msa='>q\nACDE\n',
              paired_msa='>101\nACDE\n>s1\nAC-E\n',
          ),
          folding_input.ProteinChain(
              id='B',
              sequence='WYWY',
              ptms=[],
              unpaired_msa='>q\nWYWY\n',
              paired_msa='',
          ),
          folding_input.RnaChain(
              id='R',
              sequence='ACGU',
              modifications=[],
              unpaired_msa='>q\nACGU\n',
          ),
      ],
      rng_seeds=[1],
  )
  msa_server.save_msas(fold_input, tmp_path)
  msa_dir = tmp_path / 'msas'
  assert (msa_dir / 'A_unpaired.a3m').read_text() == '>q\nACDE\n'
  assert (msa_dir / 'A_paired.a3m').read_text() == '>101\nACDE\n>s1\nAC-E\n'
  assert (msa_dir / 'B_unpaired.a3m').read_text() == '>q\nWYWY\n'
  assert not (msa_dir / 'B_paired.a3m').exists()
  assert (msa_dir / 'R_unpaired.a3m').read_text() == '>q\nACGU\n'


def test_uncompressed_bzh_tar_lzma_alone_cumulative_budget_latin1_cif_and_af3_pairing(
    monkeypatch,
):
  """Verify BZh plain tar, LZMA FORMAT_ALONE, cumulative budget, Latin-1 CIF tolerance, and AF3 pairing."""
  import gzip
  import lzma
  from alphafold3.constants import mmcif_names
  from alphafold3.data import msa as msa_module
  from alphafold3.model import features as model_features
  from alphafold3.model import msa_pairing
  import numpy as np

  monkeypatch.setattr(msa_server.time, 'sleep', lambda _s: None)
  monkeypatch.setattr(
      requests,
      'post',
      lambda *_a, **_kw: _FakeResponse(
          status_code=200, json_data={'id': 'job1', 'status': 'COMPLETE'}
      ),
  )

  # 1. Uncompressed tar whose first member starts with "BZh" falls back to plain tar.
  bzh_plain_tar = _make_tar(
      {
          'BZh-notes.txt': b'not bzip2\n',
          'uniref.a3m': b'>101\nACDE\n>h1\nAC-E\n',
      },
      mode='w:',
  )
  assert bzh_plain_tar.startswith(b'BZh')
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=bzh_plain_tar),
  )
  assert msa_server._query_server(
      ['ACDE'], use_env=False, host_url='https://example.test'
  ) == ['>101\nACDE\n>h1\nAC-E\n']

  # 2. Legacy lzma.FORMAT_ALONE (.tar.lzma) archive opens and remains size-bounded.
  plain_tar = _make_tar({'uniref.a3m': b'>101\nACDE\n>h1\nAC-E\n'}, mode='w:')
  lzma_alone_tar = lzma.compress(plain_tar, format=lzma.FORMAT_ALONE)
  assert not lzma_alone_tar.startswith(b'\xfd7zXZ\x00')
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=lzma_alone_tar),
  )
  assert msa_server._query_server(
      ['ACDE'], use_env=False, host_url='https://example.test'
  ) == ['>101\nACDE\n>h1\nAC-E\n']

  # Bomb wrapped in FORMAT_ALONE still triggers decompressed size cap.
  big_plain = _make_tar({'uniref.a3m': b'>101\nACDE\n' + b'A' * 16384}, mode='w:')
  big_lzma_alone = lzma.compress(big_plain, format=lzma.FORMAT_ALONE)
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=big_lzma_alone),
  )
  with monkeypatch.context() as mp:
    mp.setattr(msa_server, '_MAX_TAR_DECOMPRESSED_BYTES', 4096)
    with pytest.raises(RuntimeError, match='decompressed size exceeds 4096 bytes'):
      msa_server._query_server(
          ['ACDE'], use_env=False, host_url='https://example.test'
      )

  # 3. _BoundedStream caps true cumulative decompressed bytes across backward seeks.
  gz_payload = gzip.compress(b'X' * 2048)
  with gzip.GzipFile(fileobj=io.BytesIO(gz_payload), mode='rb') as gz:
    bs = msa_server._BoundedStream(
        gz, max_bytes=2500, label='archive', is_compressed=True
    )
    assert len(bs.read(1500)) == 1500
    # Initial read buffered all 2048 decompressed bytes; rewinding to 1200
    # re-decompresses 1200 more bytes -> 2048 + 1200 = 3248 > 2500.
    with pytest.raises(RuntimeError, match='decompressed size exceeds 2500 bytes'):
      bs.seek(1200)

  # Single-pass forward extraction reads multiple members within 1x archive budget.
  multi_tar = _make_tar(
      {
          'pdb70.m8': b'101\t1abc_A\t0.9\n',
          'uniref.a3m': b'>101\nACDE\n>h1\nAC-E\n',
          'bfd.mgnify30.metaeuk30.smag30.a3m': b'>101\nACDE\n>b1\nA-DE\n',
      },
      mode='w:gz',
  )
  with gzip.GzipFile(fileobj=io.BytesIO(multi_tar), mode='rb') as gz:
    exact_tar_len = len(gz.read())
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=multi_tar),
  )
  hits: dict[str, list[str]] = {}
  with monkeypatch.context() as mp:
    mp.setattr(msa_server, '_MAX_TAR_DECOMPRESSED_BYTES', exact_tar_len)
    out = msa_server._query_server(
        ['ACDE'],
        use_env=True,
        host_url='https://example.test',
        template_hits=hits,
    )
  assert out == ['>101\nACDE\n>h1\nAC-E\n>b1\nA-DE\n']
  assert hits == {'ACDE': ['1abc_A']}

  # 4. fetch_template tolerates Latin-1 bytes in wwPDB mmCIF metadata (e.g. author names)
  #    while pdb70.m8 enforces strict UTF-8.
  latin1_cif_tar = _make_tar(
      {'1abc.cif': b'data_1abc\n_citation_author.name "M\xfcller"\n'}, mode='w:gz'
  )
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=latin1_cif_tar),
  )
  cif_text = msa_server.fetch_template('1ABC_A', host_url='https://example.test')
  assert 'data_1abc' in cif_text and 'M\ufffdller' in cif_text

  # 5. Paired A3M output from fill_missing_msas survives AF3's downstream
  #    Msa.from_a3m -> _species_by_row_if_unnamed -> msa_pairing.create_paired_features.
  unpaired_tar = _make_tar({
      'uniref.a3m': (
          b'>101\nACDEFG\n>UniRef100_A1\nACDEFW\n\x00'
          b'>102\nWYWYKL\n>UniRef100_B1\nWYWYKM\n\x00'
      ),
  })
  paired_tar = _make_tar({
      'pair.a3m': (
          b'>101\nACDEFG\n'
          b'>UniRef100_UPI0001_9606\nACDE-G\n'
          b'>UniRef100_UPI0002_10090\n------\n'
          b'>UniRef100_UPI0003_7227\nA-DEFG\n\x00'
          b'>102\nWYWYKL\n'
          b'>UniRef100_UPI0001_9606\nWYWY-L\n'
          b'>UniRef100_UPI0002_10090\nWY-YKL\n'
          b'>UniRef100_UPI0003_7227\nW-WYKL\n\x00'
      ),
  })
  dl_seq = iter([unpaired_tar, paired_tar])
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=next(dl_seq)),
  )
  fi = folding_input.Input(
      name='af3_pair_e2e',
      chains=[
          folding_input.ProteinChain(
              id='A', sequence='ACDEFG', ptms=[], unpaired_msa=None, paired_msa=None
          ),
          folding_input.ProteinChain(
              id='B', sequence='WYWYKL', ptms=[], unpaired_msa=None, paired_msa=None
          ),
      ],
      rng_seeds=[1],
  )
  filled = msa_server.fill_missing_msas(fi, host_url='https://example.test')
  np_chains = []
  for asym_id, chain in enumerate(filled.protein_chains, start=1):
    unp = msa_module.Msa.from_a3m(
        query_sequence=chain.sequence,
        chain_poly_type=mmcif_names.PROTEIN_CHAIN,
        a3m=chain.unpaired_msa,
        deduplicate=False,
    ).featurize()
    prd = msa_module.Msa.from_a3m(
        query_sequence=chain.sequence,
        chain_poly_type=mmcif_names.PROTEIN_CHAIN,
        a3m=chain.paired_msa,
        deduplicate=False,
    ).featurize()
    model_features._species_by_row_if_unnamed(prd)
    feats = unp | {f'{k}_all_seq': v for k, v in prd.items()}
    feats['chain_id'] = chain.id
    feats['asym_id'] = np.full(len(chain.sequence), asym_id)
    np_chains.append(feats)
  paired_chains = msa_pairing.create_paired_features(
      np_chains,
      max_paired_sequences=16,
      nonempty_chain_ids={'A', 'B'},
      max_hits_per_species=1,
  )
  # Query row + 2 genuinely paired rows (row1 and row3); row2 was all-gap on chain A so unpaired.
  assert paired_chains[0]['msa_all_seq'].shape == (3, 6)
  assert paired_chains[1]['msa_all_seq'].shape == (3, 6)
  assert np.array_equal(paired_chains[0]['msa_all_seq'][0], np_chains[0]['msa_all_seq'][0])
  assert np.array_equal(paired_chains[1]['msa_all_seq'][0], np_chains[1]['msa_all_seq'][0])
  actual_pairs = {
      (tuple(a.tolist()), tuple(b.tolist()))
      for a, b in zip(
          paired_chains[0]['msa_all_seq'], paired_chains[1]['msa_all_seq'], strict=True
      )
  }
  expected_pairs = {
      (
          tuple(np_chains[0]['msa_all_seq'][idx].tolist()),
          tuple(np_chains[1]['msa_all_seq'][idx].tolist()),
      )
      for idx in (0, 1, 3)
  }
  assert actual_pairs == expected_pairs


def test_paired_uniprot_header_normalization_eof_drain_and_bounded_stream_readahead(
    monkeypatch,
):
  """Verify UniProt paired header neutralization, tar EOF stream drain, and _BoundedStream read-ahead."""
  import gzip
  from alphafold3.constants import mmcif_names
  from alphafold3.cpp import msa_features
  from alphafold3.data import msa as msa_module
  from alphafold3.model import features as model_features
  from alphafold3.model import msa_pairing
  import numpy as np

  monkeypatch.setattr(msa_server.time, 'sleep', lambda _s: None)
  monkeypatch.setattr(
      requests,
      'post',
      lambda *_a, **_kw: _FakeResponse(
          status_code=200, json_data={'id': 'job1', 'status': 'COMPLETE'}
      ),
  )

  # 1. Paired hits with UniProt sp|/tr| headers must be normalized so AF3 keeps ColabFold row pairing.
  unpaired_tar = _make_tar({
      'uniref.a3m': (
          b'>101\nACDEFG\n>UniRef100_A1\nACDEFW\n\x00'
          b'>102\nWYWYKL\n>UniRef100_B1\nWYWYKM\n\x00'
      ),
  })
  paired_tar = _make_tar({
      'pair.a3m': (
          b'>101\nACDEFG\n'
          b'>sp|P0C2L1|A3X1_LOXLA chain A hit\nACDE-G\n'
          b'>  tr|A0A146SKV9|A0A146SKV9_FUNHE\nA-DEFG\n'
          b'>UniRef100_UPI0003_7227\nAC-EFG\n\x00'
          b'>102\nWYWYKL\n'
          b'>UniRef100_UPI0001_9606\nWYWY-L\n'
          b'>sp|P0C2L2|B3X1_HUMAN\nWY-YKL\n'
          b'>UniRef100_UPI0003_7227\nW-WYKL\n\x00'
      ),
  })
  dl_seq = iter([unpaired_tar, paired_tar])
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=next(dl_seq)),
  )
  fi = folding_input.Input(
      name='af3_pair_uniprot_norm',
      chains=[
          folding_input.ProteinChain(
              id='A', sequence='ACDEFG', ptms=[], unpaired_msa=None, paired_msa=None
          ),
          folding_input.ProteinChain(
              id='B', sequence='WYWYKL', ptms=[], unpaired_msa=None, paired_msa=None
          ),
      ],
      rng_seeds=[1],
  )
  filled = msa_server.fill_missing_msas(fi, host_url='https://example.test')
  assert '>row1 sp|P0C2L1|A3X1_LOXLA chain A hit\n' in filled.protein_chains[0].paired_msa
  assert '>row2 tr|A0A146SKV9|A0A146SKV9_FUNHE\n' in filled.protein_chains[0].paired_msa
  assert '>UniRef100_UPI0003_7227\n' in filled.protein_chains[0].paired_msa
  np_chains = []
  for asym_id, chain in enumerate(filled.protein_chains, start=1):
    unp = msa_module.Msa.from_a3m(
        query_sequence=chain.sequence,
        chain_poly_type=mmcif_names.PROTEIN_CHAIN,
        a3m=chain.unpaired_msa,
        deduplicate=False,
    ).featurize()
    prd_msa = msa_module.Msa.from_a3m(
        query_sequence=chain.sequence,
        chain_poly_type=mmcif_names.PROTEIN_CHAIN,
        a3m=chain.paired_msa,
        deduplicate=False,
    )
    assert all(s == b'' for s in msa_features.extract_species_ids(prd_msa.descriptions)[1:])
    prd = prd_msa.featurize()
    model_features._species_by_row_if_unnamed(prd)
    feats = unp | {f'{k}_all_seq': v for k, v in prd.items()}
    feats['chain_id'] = chain.id
    feats['asym_id'] = np.full(len(chain.sequence), asym_id)
    np_chains.append(feats)
  paired_chains = msa_pairing.create_paired_features(
      np_chains,
      max_paired_sequences=16,
      nonempty_chain_ids={'A', 'B'},
      max_hits_per_species=1,
  )
  # Query + all 3 ColabFold-paired rows must survive AF3 pairing with exact row correspondence.
  assert paired_chains[0]['msa_all_seq'].shape == (4, 6)
  assert paired_chains[1]['msa_all_seq'].shape == (4, 6)
  assert np.array_equal(paired_chains[0]['msa_all_seq'][0], np_chains[0]['msa_all_seq'][0])
  assert np.array_equal(paired_chains[1]['msa_all_seq'][0], np_chains[1]['msa_all_seq'][0])
  got_uniprot_pairs = {
      (tuple(a.tolist()), tuple(b.tolist()))
      for a, b in zip(
          paired_chains[0]['msa_all_seq'][1:],
          paired_chains[1]['msa_all_seq'][1:],
          strict=True,
      )
  }
  expected_uniprot_pairs = {
      (
          tuple(np_chains[0]['msa_all_seq'][i].tolist()),
          tuple(np_chains[1]['msa_all_seq'][i].tolist()),
      )
      for i in (1, 2, 3)
  }
  assert got_uniprot_pairs == expected_uniprot_pairs

  # 2. Trailing decompression bomb after valid tar EOF marker (single-stream and
  #    concatenated gzip member) is caught by EOF drain before accepting members.
  small_plain_tar = _make_tar({'uniref.a3m': b'>101\nACDE\n>h1\nAC-E\n'}, mode='w:')
  valid_tar_gz = gzip.compress(small_plain_tar)
  for trailing_bomb_gz in (
      gzip.compress(small_plain_tar + b'\x00' * (128 * 1024)),
      valid_tar_gz + gzip.compress(b'\x00' * (128 * 1024)),
  ):
    monkeypatch.setattr(
        requests,
        'get',
        lambda *_a, _b=trailing_bomb_gz, **_kw: _FakeResponse(
            status_code=200, content=_b
        ),
    )
    with monkeypatch.context() as mp:
      mp.setattr(msa_server, '_MAX_TAR_DECOMPRESSED_BYTES', 32768)
      with pytest.raises(RuntimeError, match='decompressed size exceeds 32768 bytes'):
        msa_server._query_server(
            ['ACDE'], use_env=False, host_url='https://example.test'
        )

  # 3. Corrupted gzip CRC trailer after valid tar EOF marker is caught by EOF drain.
  corrupt_trailer_gz = valid_tar_gz[:-4] + bytes(b ^ 0xFF for b in valid_tar_gz[-4:])
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=corrupt_trailer_gz),
  )
  with pytest.raises((gzip.BadGzipFile, EOFError, OSError)):
    msa_server._query_server(
        ['ACDE'], use_env=False, host_url='https://example.test'
    )

  # 4. _BoundedStream exposes readable()/seekable() and enforces buffered read-ahead bytes.
  big_gz = gzip.compress(b'Z' * 20000)
  with gzip.GzipFile(fileobj=io.BytesIO(big_gz), mode='rb') as gz:
    bs = msa_server._BoundedStream(
        gz, max_bytes=2500, label='archive', is_compressed=True
    )
    assert bs.readable() is True
    assert bs.seekable() is True
    # GzipFile's BufferedReader decompresses 8192 bytes (> 2500) on the first read.
    with pytest.raises(RuntimeError, match='decompressed size exceeds 2500 bytes'):
      bs.read(512)


def test_empty_pair_a3m_empty_template_cif_and_retryable_json_errors(monkeypatch):
  """Empty pair.a3m normalizes to ''; garbage pair.a3m, empty CIF, and non-dict JSON fail fast."""
  import json

  monkeypatch.setattr(msa_server.time, 'sleep', lambda _s: None)
  monkeypatch.setattr(
      requests,
      'post',
      lambda *_a, **_kw: _FakeResponse(
          status_code=200, json_data={'id': 'job_v12', 'status': 'COMPLETE'}
      ),
  )

  # 1. Present empty or comment-only pair.a3m cleanly returns empty paired MSAs end-to-end.
  for empty_pair in (b'', b' \t\r\n\x00', b'# no paired hits\n\x00'):
    unpaired_tar = _make_tar({
        'uniref.a3m': b'>101\nACDE\n\x00>102\nWYWY\n\x00',
    })
    empty_pair_tar = _make_tar({'pair.a3m': empty_pair})
    dl_iter = iter([empty_pair_tar, unpaired_tar, empty_pair_tar])
    monkeypatch.setattr(
        requests,
        'get',
        lambda *_a, _it=dl_iter, **_kw: _FakeResponse(
            status_code=200, content=next(_it)
        ),
    )
    assert msa_server._query_server(
        ['ACDE', 'WYWY'], use_pairing=True, host_url='https://example.test'
    ) == ['', '']
    fi = folding_input.Input(
        name='empty_pair_e2e',
        chains=[
            folding_input.ProteinChain(
                id='A', sequence='ACDE', ptms=[], unpaired_msa=None, paired_msa=None
            ),
            folding_input.ProteinChain(
                id='B', sequence='WYWY', ptms=[], unpaired_msa=None, paired_msa=None
            ),
        ],
        rng_seeds=[1],
    )
    filled = msa_server.fill_missing_msas(fi, host_url='https://example.test')
    assert [c.paired_msa for c in filled.protein_chains] == ['', '']

  # 2. Non-empty corrupt, empty-header, or unknown-ID blocks in pair.a3m fail
  #    loudly both alone and alongside all expected query blocks.
  for bad_pair, expected_msg in (
      (b'corrupt non-fasta payload\n', 'malformed paired MSA block'),
      (b'>\nACDE\n\x00', 'empty paired MSA header'),
      (b'>999\nACDE\n\x00', 'unexpected paired query block'),
      (
          b'>101\nACDE\n>s1\nAC-E\n\x00>102\nWYWY\n>s1\nW-WY\n\x00'
          b'corrupt trailing block\n\x00',
          'malformed paired MSA block',
      ),
      (
          b'>101\nACDE\n>s1\nAC-E\n\x00>102\nWYWY\n>s1\nW-WY\n\x00'
          b'>\nACDE\n\x00',
          'empty paired MSA header',
      ),
      (
          b'>101\nACDE\n>s1\nAC-E\n\x00>102\nWYWY\n>s1\nW-WY\n\x00'
          b'>999\nGGGG\n\x00',
          'unexpected paired query block',
      ),
  ):
    bad_pair_tar = _make_tar({'pair.a3m': bad_pair})
    monkeypatch.setattr(
        requests,
        'get',
        lambda *_a, _b=bad_pair_tar, **_kw: _FakeResponse(status_code=200, content=_b),
    )
    with pytest.raises(RuntimeError, match=expected_msg):
      msa_server._query_server(
          ['ACDE', 'WYWY'], use_pairing=True, host_url='https://example.test'
      )

  # 3. Empty or whitespace-only (ASCII or Unicode) template mmCIF fails loudly.
  for blank_cif in (b'', b'  \t\r\n  ', '\u00a0\u2003\n'.encode('utf-8')):
    blank_cif_tar = _make_tar({'1abc.cif': blank_cif}, mode='w:gz')
    monkeypatch.setattr(
        requests,
        'get',
        lambda *_a, _b=blank_cif_tar, **_kw: _FakeResponse(status_code=200, content=_b),
    )
    with pytest.raises(RuntimeError, match='no structure came back'):
      msa_server.fetch_template('1ABC_A', host_url='https://example.test')

  # 3b. Arbitrary header casing is respected for Content-Length / Content-Encoding.
  oversize_resp = _FakeResponse(
      status_code=200,
      content=b'ok',
      headers={'CONTENT-LENGTH': '999', 'CONTENT-ENCODING': 'IDENTITY'},
  )
  with pytest.raises(RuntimeError, match='exceeds 10 bytes'):
    msa_server._read_bounded_response(oversize_resp, max_bytes=10, label='test')

  # 4. Non-dict JSON fails fast on attempt 1, whereas JSONDecodeError retries and recovers.
  post_calls = 0

  def non_dict_post(*_a, **_kw):
    nonlocal post_calls
    post_calls += 1
    return _FakeResponse(status_code=200, json_data=['unexpected'])

  monkeypatch.setattr(requests, 'post', non_dict_post)
  with pytest.raises(RuntimeError, match='submit failed'):
    msa_server._query_server(['ACDE'], host_url='https://example.test')
  assert post_calls == 1

  json_err_calls = 0

  def flaky_json_post(*_a, **_kw):
    nonlocal json_err_calls
    json_err_calls += 1
    if json_err_calls == 1:
      return _FakeResponse(
          status_code=200, json_data=json.JSONDecodeError('truncated', '{', 1)
      )
    return _FakeResponse(
        status_code=200, json_data={'id': 'job_ok', 'status': 'COMPLETE'}
    )

  monkeypatch.setattr(requests, 'post', flaky_json_post)
  ok_tar = _make_tar({'uniref.a3m': b'>101\nACDE\n'})
  monkeypatch.setattr(
      requests,
      'get',
      lambda *_a, **_kw: _FakeResponse(status_code=200, content=ok_tar),
  )
  assert msa_server._query_server(
      ['ACDE'], use_env=False, host_url='https://example.test'
  ) == ['>101\nACDE\n']
  assert json_err_calls == 2

  # 5. _normalize_paired_a3m_headers strips only ASCII whitespace after '>'.
  normalized = msa_server._normalize_paired_a3m_headers(
      '>101\nACDE\n>\t sp|P1|A\nAC-E\n>\u00a0sp|P2|B\nA-DE\n'
  )
  assert '>row1 sp|P1|A\n' in normalized
  assert '>\u00a0sp|P2|B\n' in normalized
