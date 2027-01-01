"""ColabFold/MMseqs2 MSA server client for AlphaFold3.

Queries https://api.colabfold.com to generate unpaired and paired MSAs for
protein chains. RNA chains receive a query-sequence-only stub (ColabFold
does not have RNA databases).

Adapted from the ColabFold run_mmseqs2 implementation and OpenFold3's
colabfold_msa_server.py.
"""

from __future__ import annotations

import bz2
import contextlib
import dataclasses
import gzip
import io
import json
import logging
import lzma
import random
import re
import tarfile
import time
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

__all__ = ['fetch_template', 'fill_missing_msas', 'save_msas']

if TYPE_CHECKING:
    from alphafold3.common import folding_input

logger = logging.getLogger(__name__)

_MAX_STATUS_WAIT_RETRIES = 60
_MAX_POLL_ATTEMPTS = 720
_MAX_TAR_MEMBERS = 10_000
_DOWNLOAD_CHUNK_BYTES = 64 * 1024
_MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
_MAX_TAR_DECOMPRESSED_BYTES = 1024 * 1024 * 1024
_MAX_MEMBER_BYTES = 512 * 1024 * 1024
_MAX_TEMPLATE_BYTES = 64 * 1024 * 1024
_MAX_TEMPLATE_DECOMPRESSED_BYTES = 128 * 1024 * 1024
_ASCII_WS = ' \t\r\n\v\f'
_ASCII_WS_RE = re.compile(r'[ \t\r\n\v\f]+')
_INVALID_A3M_CHAR_RE = re.compile(r'[^A-Za-z-]')


def _merge_template_hits(
    target: dict[str, list[str]] | None,
    staged: dict[str, list[str]] | None,
) -> None:
    """Append staged pdb70 template hits into the caller's mapping."""
    if target is None or not staged:
        return
    for seq, hit_names in staged.items():
        target.setdefault(seq, []).extend(hit_names)


def _is_retryable_error(exc: Exception) -> bool:
    """Return True if a request/JSON failure is transient and safe to retry."""
    import requests

    if isinstance(exc, requests.HTTPError):
        response = getattr(exc, 'response', None)
        status = getattr(response, 'status_code', None)
        if status is None:
            return True
        return status in (408, 429) or status >= 500
    if isinstance(
        exc,
        (
            requests.exceptions.InvalidURL,
            requests.exceptions.MissingSchema,
            requests.exceptions.InvalidSchema,
            requests.exceptions.InvalidHeader,
            requests.exceptions.URLRequired,
        ),
    ):
        return False
    return isinstance(
        exc, (requests.exceptions.RequestException, json.JSONDecodeError)
    )


def _parse_a3m_records(a3m: str, *, kind: str = 'paired') -> list[str]:
    """Parse normalized A3M block into per-record sequences."""
    records: list[str] = []
    cur: list[str] | None = None
    for line in a3m.replace('\r\n', '\n').replace('\r', '\n').split('\n'):
        stripped = line.strip(_ASCII_WS)
        if not stripped:
            continue
        if stripped.startswith('#'):
            raise RuntimeError(
                f'MSA server returned malformed {kind} MSA: unexpected "#" comment line'
            )
        if stripped.startswith('>'):
            if not stripped[1:].strip(_ASCII_WS):
                raise RuntimeError(
                    f'MSA server returned malformed {kind} MSA: empty FASTA header'
                )
            if cur is not None:
                records.append(''.join(cur))
            cur = []
        elif cur is not None:
            cur.append(stripped)
        else:
            raise RuntimeError(
                f'MSA server returned malformed {kind} MSA: sequence data before header'
            )
    if cur is not None:
        records.append(''.join(cur))
    return records


def _aligned_a3m_width(seq: str) -> int:
    """Count aligned columns (non-lowercase-insertion characters) in an A3M sequence."""
    return sum(1 for ch in seq if not ('a' <= ch <= 'z'))


def _validate_a3m_block(
    block: str,
    *,
    expected_query: str | None = None,
    kind: str = 'paired',
) -> int:
    """Validate one A3M block's FASTA structure, query identity, characters, and aligned width."""
    records = _parse_a3m_records(block, kind=kind)
    if not records:
        raise RuntimeError(
            f'MSA server returned malformed {kind} MSA: block has no FASTA records'
        )
    expected_query_upper = (
        expected_query.upper() if expected_query is not None else None
    )
    if expected_query_upper is not None and records[0] != expected_query_upper:
        raise RuntimeError(
            f'MSA server returned mismatched query sequence in {kind} MSA'
        )
    target_width = (
        len(expected_query_upper)
        if expected_query_upper is not None
        else _aligned_a3m_width(records[0])
    )
    for rec in records:
        if not rec:
            raise RuntimeError(
                f'MSA server returned malformed {kind} MSA: empty sequence record'
            )
        if (bad := _INVALID_A3M_CHAR_RE.search(rec)) is not None:
            raise RuntimeError(
                f'MSA server returned malformed {kind} MSA:'
                f' unsupported "{bad.group(0)}" character'
            )
        width = _aligned_a3m_width(rec)
        if width != target_width:
            raise RuntimeError(
                f'MSA server returned malformed {kind} MSA: sequence width'
                f' {width} does not match expected width {target_width}'
            )
    return len(records)


def _normalize_paired_a3m_headers(block: str) -> str:
    """Neutralize UniProt sp|/tr| prefixes on paired hit headers so AF3 keeps row pairing."""
    out_lines: list[str] = []
    record_idx = -1
    for line in block.split('\n'):
        stripped = line.strip(_ASCII_WS)
        if stripped.startswith('>'):
            record_idx += 1
            if record_idx >= 1:
                header_body = stripped[1:].lstrip(_ASCII_WS)
                if header_body[:3].lower() in ('sp|', 'tr|'):
                    out_lines.append(f'>row{record_idx} {header_body}')
                    continue
        out_lines.append(line)
    return '\n'.join(out_lines)


def _validate_paired_a3ms(
    paired_a3ms: list[str],
    *,
    expected_seqs: list[str] | None = None,
    allow_all_empty: bool = False,
) -> list[str]:
    """Normalize and validate paired A3M blocks for completeness, query identity, width, and alignment."""
    if expected_seqs is not None and len(paired_a3ms) != len(expected_seqs):
        raise RuntimeError(
            'MSA server returned incomplete paired MSA: expected'
            f' {len(expected_seqs)} blocks, got {len(paired_a3ms)}'
        )
    normalized = [
        a.replace('\r\n', '\n').replace('\r', '\n')
        if a and a.strip(_ASCII_WS)
        else ''
        for a in paired_a3ms
    ]
    if not any(normalized):
        if allow_all_empty:
            return normalized
        raise RuntimeError(
            'MSA server returned incomplete paired MSA: missing query blocks'
        )
    if not all(normalized):
        raise RuntimeError(
            'MSA server returned incomplete paired MSA: some protein chains'
            ' received empty paired_msa blocks'
        )
    counts: set[int] = set()
    for idx, block in enumerate(normalized):
        expected_query = expected_seqs[idx] if expected_seqs is not None else None
        counts.add(
            _validate_a3m_block(
                block, expected_query=expected_query, kind='paired'
            )
        )
    if len(counts) > 1:
        raise RuntimeError(
            'MSA server returned misaligned paired MSA: query blocks have'
            f' unequal record counts {sorted(counts)}'
        )
    return [_normalize_paired_a3m_headers(block) for block in normalized]


def _safe_tar_parts(name: str) -> tuple[str, ...] | None:
    """Return normalized relative POSIX path parts for a tar member, or None if unsafe."""
    if not name or '\x00' in name or name.startswith('/') or name.endswith('/'):
        return None
    raw_parts = name.split('/')
    if '..' in raw_parts or raw_parts[-1] in ('', '.'):
        return None
    parts = tuple(part for part in raw_parts if part not in ('', '.'))
    return parts or None


class _BoundedStream:
    """File-like wrapper capping stream offset and cumulative decompressed bytes."""

    def __init__(
        self,
        stream: Any,
        *,
        max_bytes: int,
        label: str,
        is_compressed: bool = True,
    ) -> None:
        self._stream = stream
        self._max_bytes = max_bytes
        self._label = label
        self._is_compressed = is_compressed
        self._pos = 0
        self._total_bytes = 0
        self._last_raw_pos = self._raw_pos() if is_compressed else None

    def _raw_pos(self) -> int | None:
        buf = getattr(self._stream, '_buffer', None)
        raw = (
            getattr(buf, 'raw', None)
            if buf is not None
            else getattr(self._stream, 'raw', None)
        )
        if raw is not None and callable(getattr(raw, 'tell', None)):
            try:
                pos = raw.tell()
            except (OSError, io.UnsupportedOperation):
                return None
            if isinstance(pos, int) and not isinstance(pos, bool):
                return pos
        return None

    def _raise_limit(self) -> None:
        raise RuntimeError(
            f'MSA server {self._label} decompressed size exceeds'
            f' {self._max_bytes} bytes'
        )

    def _check_limit(self, target: int) -> None:
        if target < 0 or target > self._max_bytes or self._total_bytes > self._max_bytes:
            self._raise_limit()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        seekable = getattr(self._stream, 'seekable', None)
        return bool(seekable()) if callable(seekable) else False

    def read(self, size: int = -1) -> bytes:
        buffered_ahead = (
            max(0, self._last_raw_pos - self._pos)
            if self._last_raw_pos is not None
            else 0
        )
        remaining = min(
            self._max_bytes - self._pos,
            buffered_ahead + (self._max_bytes - self._total_bytes),
        )
        if remaining < 0:
            self._raise_limit()
        if size == 0:
            return b''
        if size is None or size < 0:
            to_read = remaining + 1
        else:
            to_read = min(size, remaining + 1)
        chunk = self._stream.read(to_read)
        n = len(chunk)
        self._pos += n
        raw_after = self._raw_pos() if self._last_raw_pos is not None else None
        if raw_after is not None and self._last_raw_pos is not None:
            if raw_after >= self._last_raw_pos:
                self._total_bytes += raw_after - self._last_raw_pos
            else:
                self._total_bytes += raw_after
            self._last_raw_pos = raw_after
        else:
            self._total_bytes += n
        if self._pos > self._max_bytes or self._total_bytes > self._max_bytes:
            self._raise_limit()
        return chunk

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self._pos + offset
        else:
            raise io.UnsupportedOperation(
                'Unsupported seek whence on bounded tar stream'
            )
        if target < 0 or target > self._max_bytes:
            self._raise_limit()
        if target >= self._pos:
            if self._last_raw_pos is not None:
                seek_cost = max(0, target - self._last_raw_pos)
            else:
                seek_cost = target - self._pos
        else:
            # Backward seeks on GzipFile/BZ2File/LZMAFile rewind to 0 and
            # re-decompress `target` bytes from the start of the stream if
            # the target falls outside the internal read-ahead buffer.
            seek_cost = target if self._is_compressed else 0
        if self._total_bytes + seek_cost > self._max_bytes:
            self._raise_limit()
        pos = self._stream.seek(target, io.SEEK_SET)
        raw_after = self._raw_pos() if self._last_raw_pos is not None else None
        if raw_after is not None and self._last_raw_pos is not None:
            if raw_after >= self._last_raw_pos:
                raw_cost = raw_after - self._last_raw_pos
            else:
                raw_cost = raw_after
            self._total_bytes += raw_cost
            self._last_raw_pos = raw_after
        else:
            actual_cost = (
                (pos - self._pos)
                if pos >= self._pos
                else (pos if self._is_compressed else 0)
            )
            self._total_bytes += max(seek_cost, actual_cost)
        self._pos = pos
        self._check_limit(self._pos)
        return pos

    def tell(self) -> int:
        return self._pos

    def close(self) -> None:
        self._stream.close()


@contextlib.contextmanager
def _open_bounded_tar(
    archive_bytes: bytes,
    *,
    max_decompressed_bytes: int,
    label: str,
    require_gzip: bool = False,
) -> Iterator[tarfile.TarFile]:
    """Open a tar archive while bounding decompressed stream bytes."""
    candidates: list[tuple[Any, bool]] = []
    if require_gzip:
        if not archive_bytes.startswith(b'\x1f\x8b'):
            raise tarfile.ReadError('not a gzip file')
        candidates.append((lambda r: gzip.GzipFile(fileobj=r, mode='rb'), True))
    elif archive_bytes.startswith(b'\x1f\x8b'):
        candidates.append((lambda r: gzip.GzipFile(fileobj=r, mode='rb'), True))
        candidates.append((lambda r: r, False))
    elif archive_bytes.startswith(b'BZh'):
        candidates.append((lambda r: bz2.BZ2File(r, mode='rb'), True))
        candidates.append((lambda r: r, False))
    elif archive_bytes.startswith(b'\xfd7zXZ\x00'):
        candidates.append(
            (lambda r: lzma.LZMAFile(r, mode='rb', format=lzma.FORMAT_XZ), True)
        )
        candidates.append((lambda r: r, False))
    else:
        candidates.append((lambda r: r, False))
        candidates.append(
            (lambda r: lzma.LZMAFile(r, mode='rb', format=lzma.FORMAT_ALONE), True)
        )

    last_err: Exception | None = None
    opened: tuple[tarfile.TarFile, _BoundedStream, io.BytesIO] | None = None
    for make_stream, is_compressed in candidates:
        raw = io.BytesIO(archive_bytes)
        decompressor = make_stream(raw)
        bounded = _BoundedStream(
            decompressor,
            max_bytes=max_decompressed_bytes,
            label=label,
            is_compressed=is_compressed,
        )
        try:
            tf = tarfile.open(fileobj=bounded, mode='r:')
            opened = (tf, bounded, raw)
            break
        except (
            tarfile.TarError,
            gzip.BadGzipFile,
            lzma.LZMAError,
            zlib.error,
            EOFError,
            OSError,
        ) as e:
            last_err = e
            bounded.close()
            raw.close()
        except Exception:
            bounded.close()
            raw.close()
            raise

    if opened is None:
        raise tarfile.ReadError(str(last_err)) from last_err

    tf, bounded, raw = opened
    try:
        with tf:
            yield tf
        while bounded.read(_DOWNLOAD_CHUNK_BYTES):
            pass
    finally:
        bounded.close()
        raw.close()


def _extract_bounded_tar_members(
    archive_bytes: bytes,
    wanted: dict[str, bool],
    *,
    max_decompressed_bytes: int,
    max_member_bytes: int,
    label: str,
    require_gzip: bool = False,
    case_insensitive: bool = False,
) -> dict[str, str]:
    """Scan a tar archive in a single forward pass and extract shallowest wanted members."""
    selected: dict[str, tuple[int, bytes | None, int, bool]] = {}
    with _open_bounded_tar(
        archive_bytes,
        max_decompressed_bytes=max_decompressed_bytes,
        label=label,
        require_gzip=require_gzip,
    ) as tf:
        total_member_bytes = 0
        for member_count, member in enumerate(tf, start=1):
            if member_count > _MAX_TAR_MEMBERS:
                raise RuntimeError(
                    f'MSA server {label} exceeded {_MAX_TAR_MEMBERS} tar members'
                )
            if member.size < 0:
                raise RuntimeError(
                    f'MSA server {label} member {member.name!r} has negative size'
                )
            total_member_bytes += member.size
            if (
                total_member_bytes > max_decompressed_bytes
                or member.offset_data + member.size > max_decompressed_bytes
            ):
                raise RuntimeError(
                    f'MSA server {label} decompressed size exceeds'
                    f' {max_decompressed_bytes} bytes'
                )
            if not member.isfile():
                continue
            parts = _safe_tar_parts(member.name)
            if parts is None:
                continue
            key = parts[-1].lower() if case_insensitive else parts[-1]
            if key not in wanted:
                continue
            depth = len(parts)
            prev = selected.get(key)
            if prev is None or depth < prev[0]:
                if member.size > max_member_bytes:
                    selected[key] = (depth, None, 1, True)
                else:
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        selected[key] = (depth, None, 1, False)
                    else:
                        with extracted:
                            raw = extracted.read(max_member_bytes + 1)
                        if len(raw) > max_member_bytes:
                            selected[key] = (depth, None, 1, True)
                        else:
                            selected[key] = (depth, raw, 1, False)
            elif depth == prev[0]:
                selected[key] = (depth, None, prev[2] + 1, False)

    out: dict[str, str] = {}
    for key, (depth, raw, count, oversized) in selected.items():
        if count > 1:
            raise RuntimeError(
                f'MSA server returned ambiguous {label}: multiple {key}'
                f' members at depth {depth}'
            )
        if oversized:
            raise RuntimeError(
                f'MSA server {label} member {key} exceeds {max_member_bytes} bytes'
            )
        if raw is None:
            continue
        if wanted[key]:
            try:
                out[key] = raw.decode('utf-8')
            except UnicodeDecodeError as e:
                raise RuntimeError(
                    f'MSA server {label} member {key} contains invalid UTF-8'
                ) from e
        else:
            out[key] = raw.decode('utf-8', errors='replace')
    return out


def _read_bounded_response(
    response: Any,
    *,
    max_bytes: int,
    label: str,
) -> bytes:
    """Read an HTTP response body with a streaming byte cap and reliable close."""
    try:
        response.raise_for_status()
        headers = getattr(response, 'headers', None)
        if headers is not None and hasattr(headers, 'get'):
            if hasattr(headers, 'items'):
                headers_ci = {
                    str(k).lower(): v for k, v in headers.items()
                }
                encoding = headers_ci.get('content-encoding')
                content_length = headers_ci.get('content-length')
            else:
                encoding = headers.get('Content-Encoding')
                if encoding is None:
                    encoding = headers.get('content-encoding')
                content_length = headers.get('Content-Length')
                if content_length is None:
                    content_length = headers.get('content-length')
            if not encoding or str(encoding).strip().lower() == 'identity':
                if content_length is not None:
                    try:
                        declared = int(str(content_length).strip())
                    except ValueError:
                        declared = None
                    if declared is not None and declared > max_bytes:
                        raise RuntimeError(
                            f'MSA server {label} exceeds {max_bytes} bytes'
                        )
        iter_content = getattr(response, 'iter_content', None)
        if callable(iter_content):
            chunk_size = min(_DOWNLOAD_CHUNK_BYTES, max(1, max_bytes + 1))
            buf = bytearray()
            for chunk in iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                if len(buf) + len(chunk) > max_bytes:
                    raise RuntimeError(
                        f'MSA server {label} exceeds {max_bytes} bytes'
                    )
                buf.extend(chunk)
            return bytes(buf)
        raw = response.content
        if len(raw) > max_bytes:
            raise RuntimeError(
                f'MSA server {label} exceeds {max_bytes} bytes'
            )
        return raw
    finally:
        close = getattr(response, 'close', None)
        if callable(close):
            close()


def _parse_ticket_response(response: Any) -> dict[str, Any]:
    """Validate and decode a JSON ticket response from the ColabFold server."""
    try:
        if getattr(response, 'status_code', None) == 429:
            try:
                data = response.json()
            except ValueError:
                data = None
            if isinstance(data, dict) and data.get('status') == 'RATELIMIT':
                return data
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError(
                f'Expected JSON object from MSA server, got {type(data).__name__}'
            )
        return data
    finally:
        close = getattr(response, 'close', None)
        if callable(close):
            close()


def _query_server(
    sequences: list[str],
    *,
    use_pairing: bool = False,
    use_env: bool = True,
    host_url: str = 'https://api.colabfold.com',
    user_agent: str = 'alphafold3/1.0',
    template_hits: dict[str, list[str]] | None = None,
) -> list[str]:
    """Submit protein sequences to ColabFold and return a3m strings (one per input).

    `template_hits`, when given a dict, is filled with {sequence: [pdb70 hit
    names, best first]} from the `pdb70.m8` the same result tar carries - the
    template hits come free with an unpaired MSA job, and they were being
    extracted and thrown away with the tar.
    """
    if not sequences:
        return []

    import requests

    host_url = host_url.rstrip('/')
    headers = {'User-Agent': user_agent} if user_agent else {}

    if use_pairing:
        mode = 'pairgreedy-env' if use_env else 'pairgreedy'
        endpoint = 'ticket/pair'
    else:
        mode = 'env' if use_env else 'all'
        endpoint = 'ticket/msa'

    # Deduplicate while preserving order; track ColabFold M-indices (start at 101)
    seen: dict[str, int] = {}
    unique_seqs: list[str] = []
    for seq in sequences:
        if seq not in seen:
            seen[seq] = 101 + len(unique_seqs)
            unique_seqs.append(seq)
    m_ids = [seen[seq] for seq in sequences]

    query = ''.join(f'>{101 + i}\n{seq}\n' for i, seq in enumerate(unique_seqs))

    def _post() -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(6):
            try:
                r = requests.post(
                    f'{host_url}/{endpoint}',
                    data={'q': query, 'mode': mode},
                    timeout=6.02,
                    headers=headers,
                )
                return _parse_ticket_response(r)
            except requests.exceptions.Timeout as e:
                last_exc = e
                suffix = ', retrying...' if attempt < 5 else ''
                logger.warning(f'MSA server timeout on submit ({attempt}/5){suffix}')
            except (requests.exceptions.RequestException, ValueError) as e:
                last_exc = e
                logger.warning(f'MSA server submit error ({attempt}/5): {e}')
                if not _is_retryable_error(e):
                    raise RuntimeError(f'MSA server submit failed: {e}') from e
            if attempt < 5:
                time.sleep(5)
        raise RuntimeError('MSA server submit failed after 5 retries') from last_exc

    submit_wait_retries = 0
    out = _post()
    while out.get('status') in ('UNKNOWN', 'RATELIMIT'):
        submit_wait_retries += 1
        if submit_wait_retries > _MAX_STATUS_WAIT_RETRIES:
            raise RuntimeError(
                f'MSA server submit remained in {out["status"]!r} after'
                f' {_MAX_STATUS_WAIT_RETRIES} retries'
            )
        t = 5 + random.randint(0, 5)
        logger.info(f'MSA server: {out["status"]}, sleeping {t}s')
        time.sleep(t)
        out = _post()

    if out.get('status') == 'ERROR':
        raise RuntimeError('MSA server returned ERROR. Check your sequences.')
    if out.get('status') == 'MAINTENANCE':
        raise RuntimeError('MSA server is under maintenance, try later.')

    job_id = out.get('id')
    if (
        isinstance(job_id, bool)
        or not isinstance(job_id, (str, int))
        or not str(job_id).strip()
    ):
        raise RuntimeError(
            f'MSA server returned status {out.get("status")!r} without a job id'
        )
    job_id_str = str(job_id).strip()
    if job_id_str in ('.', '..'):
        raise RuntimeError(
            f'MSA server returned invalid job id {job_id_str!r}'
        )
    encoded_job_id = quote(job_id_str, safe='')
    logger.info(f'MSA job submitted: {job_id_str}')

    poll_errors = 0
    poll_wait_retries = 0
    poll_attempts = 0
    while out.get('status') in ('UNKNOWN', 'RUNNING', 'PENDING', 'RATELIMIT'):
        poll_attempts += 1
        if poll_attempts > _MAX_POLL_ATTEMPTS:
            raise RuntimeError(
                f'MSA server poll exceeded {_MAX_POLL_ATTEMPTS} attempts'
                f' (last status: {out.get("status")!r})'
            )
        t = 5 + random.randint(0, 5)
        logger.info(f'MSA server status: {out["status"]}, waiting {t}s...')
        time.sleep(t)
        try:
            r = requests.get(
                f'{host_url}/ticket/{encoded_job_id}',
                timeout=6.02,
                headers=headers,
            )
            out = _parse_ticket_response(r)
            poll_errors = 0
        except (requests.exceptions.RequestException, ValueError) as e:
            if not _is_retryable_error(e):
                raise RuntimeError(f'MSA server poll failed: {e}') from e
            poll_errors += 1
            logger.warning(f'MSA server poll error ({poll_errors}/6): {e}')
            if poll_errors >= 6:
                raise RuntimeError(
                    f'MSA server poll failed after {poll_errors} consecutive errors: {e}'
                ) from e
            continue
        if out.get('status') in ('UNKNOWN', 'RATELIMIT'):
            poll_wait_retries += 1
            if poll_wait_retries > _MAX_STATUS_WAIT_RETRIES:
                raise RuntimeError(
                    f'MSA server poll remained in {out["status"]!r} after'
                    f' {_MAX_STATUS_WAIT_RETRIES} retries'
                )
        else:
            poll_wait_retries = 0

    if out.get('status') != 'COMPLETE':
        raise RuntimeError(f'MSA server job ended with status: {out.get("status")}')

    logger.info('Downloading MSA results...')
    last_dl_exc: Exception | None = None
    archive_bytes: bytes | None = None
    for attempt in range(6):
        try:
            r = requests.get(
                f'{host_url}/result/download/{encoded_job_id}',
                timeout=60,
                headers=headers,
                stream=True,
            )
            archive_bytes = _read_bounded_response(
                r, max_bytes=_MAX_ARCHIVE_BYTES, label='archive'
            )
            break
        except requests.exceptions.RequestException as e:
            last_dl_exc = e
            logger.warning(f'MSA download error ({attempt}/5): {e}')
            if not _is_retryable_error(e):
                raise RuntimeError(f'MSA result download failed: {e}') from e
            if attempt < 5:
                time.sleep(5)
    else:
        raise RuntimeError('MSA result download failed after 5 retries') from last_dl_exc
    assert archive_bytes is not None

    # Read regular members directly from the tar in a single forward pass
    # (avoiding unsafe extractall and backward-seek re-decompression).
    wanted_members: dict[str, bool] = {}
    if use_pairing:
        wanted_members['pair.a3m'] = False
    else:
        wanted_members['uniref.a3m'] = False
        if use_env:
            wanted_members['bfd.mgnify30.metaeuk30.smag30.a3m'] = False
        if template_hits is not None:
            wanted_members['pdb70.m8'] = True

    extracted_members = _extract_bounded_tar_members(
        archive_bytes,
        wanted_members,
        max_decompressed_bytes=_MAX_TAR_DECOMPRESSED_BYTES,
        max_member_bytes=_MAX_MEMBER_BYTES,
        label='archive',
    )

    valid_id_to_m = {str(101 + i): 101 + i for i in range(len(unique_seqs))}

    staged_template_hits: dict[str, list[str]] = {}
    if template_hits is not None and not use_pairing:
        m8_text = extracted_members.get('pdb70.m8')
        if m8_text is not None:
            for line in (
                m8_text.replace('\x00', '\n')
                .replace('\r\n', '\n')
                .replace('\r', '\n')
                .split('\n')
            ):
                stripped_m8 = line.strip(_ASCII_WS)
                if not stripped_m8:
                    continue
                parts = _ASCII_WS_RE.split(stripped_m8)
                m_hit = valid_id_to_m.get(parts[0]) if len(parts) >= 2 else None
                if m_hit is not None:
                    staged_template_hits.setdefault(
                        unique_seqs[m_hit - 101], []
                    ).append(parts[1])

    if use_pairing:
        if 'pair.a3m' not in extracted_members:
            raise RuntimeError(
                'MSA server returned incomplete paired MSA: missing pair.a3m'
            )
        a3m_names = ['pair.a3m']
    else:
        if 'uniref.a3m' not in extracted_members:
            raise RuntimeError(
                'MSA server returned incomplete archive: missing uniref.a3m'
            )
        a3m_names = ['uniref.a3m']
        if use_env and 'bfd.mgnify30.metaeuk30.smag30.a3m' in extracted_members:
            a3m_names.append('bfd.mgnify30.metaeuk30.smag30.a3m')

    blocks: dict[int, list[str]] = {}
    pair_has_content = False
    for a3m_name in a3m_names:
        text = extracted_members.get(a3m_name)
        if text is None:
            continue
        # ColabFold separates per-query blocks with \x00 bytes.
        # Split on \x00 first so hits from one query never bleed into another.
        for raw_block in text.split('\x00'):
            raw_block = (
                raw_block.replace('\r\n', '\n')
                .replace('\r', '\n')
                .strip(_ASCII_WS)
            )
            if not raw_block:
                continue
            # Split strictly on '\n' (not str.splitlines) so non-ASCII line
            # separators inside FASTA headers cannot split a header into a
            # synthetic hit, drop '#' comment/blank lines, and terminate with '\n'.
            lines = [
                f'{line}\n'
                for line in raw_block.split('\n')
                if (stripped := line.strip(_ASCII_WS))
                and not stripped.startswith('#')
            ]
            if not lines:
                continue
            if use_pairing:
                pair_has_content = True
            first = lines[0].strip(_ASCII_WS)
            if not first.startswith('>'):
                if use_pairing:
                    raise RuntimeError(
                        f'MSA server returned malformed paired MSA block'
                        f' in {a3m_name}'
                    )
                continue
            header_rest = first[1:].lstrip(_ASCII_WS)
            if not header_rest:
                if use_pairing:
                    raise RuntimeError(
                        f'MSA server returned empty paired MSA header'
                        f' in {a3m_name}'
                    )
                continue
            header_tokens = _ASCII_WS_RE.split(header_rest, maxsplit=1)
            m = valid_id_to_m.get(header_tokens[0])
            if m is None:
                if use_pairing:
                    raise RuntimeError(
                        f'MSA server returned unexpected paired query block'
                        f' {header_tokens[0]!r} in {a3m_name}'
                    )
                continue
            first_hit = next(
                (
                    idx
                    for idx, line in enumerate(lines[1:], start=1)
                    if line.lstrip(_ASCII_WS).startswith('>')
                ),
                len(lines),
            )
            query_seq = ''.join(
                line.strip(_ASCII_WS) for line in lines[1:first_hit]
            )
            expected_seq = unique_seqs[m - 101]
            if not query_seq or query_seq != expected_seq.upper():
                raise RuntimeError(
                    f'MSA server returned mismatched query sequence'
                    f' for query {m} in {a3m_name}'
                )
            if m not in blocks:
                blocks[m] = list(lines)
            elif use_pairing:
                raise RuntimeError(
                    f'MSA server returned duplicate paired query block'
                    f' {m} in {a3m_name}'
                )
            else:
                # Merge hits from additional files (e.g. bfd after uniref).
                # Skip the ">M" header and all query sequence lines until
                # the first hit header — a bare sequence line with no
                # preceding header would be concatenated onto the previous
                # hit by AF3's parser.
                blocks[m].extend(lines[first_hit:])
        if not use_pairing and a3m_name == 'uniref.a3m':
            missing_uniref = sorted({m for m in m_ids if not blocks.get(m)})
            if missing_uniref:
                raise RuntimeError(
                    'MSA server returned incomplete unpaired MSA:'
                    f' uniref.a3m missing query blocks {missing_uniref}'
                )

    unique_results = {
        101 + i: ''.join(blocks.get(101 + i, []))
        for i in range(len(unique_seqs))
    }
    if use_pairing:
        unique_paired = [unique_results[101 + i] for i in range(len(unique_seqs))]
        if not any(unique_paired) and not pair_has_content:
            validated_unique = _validate_paired_a3ms(
                unique_paired, expected_seqs=unique_seqs, allow_all_empty=True
            )
        else:
            if not all(unique_paired):
                missing = sorted(
                    101 + i for i, block in enumerate(unique_paired) if not block
                )
                raise RuntimeError(
                    f'MSA server returned incomplete paired MSA: missing query blocks {missing}'
                )
            validated_unique = _validate_paired_a3ms(
                unique_paired, expected_seqs=unique_seqs
            )
        validated_by_m = {
            101 + i: block for i, block in enumerate(validated_unique)
        }
        results = [validated_by_m[m] for m in m_ids]
    else:
        for i, seq in enumerate(unique_seqs):
            _validate_a3m_block(
                unique_results[101 + i], expected_query=seq, kind='unpaired'
            )
        results = [unique_results[m] for m in m_ids]
    _merge_template_hits(template_hits, staged_template_hits)
    return results


def fill_missing_msas(
    fold_input: folding_input.Input,
    *,
    host_url: str = 'https://api.colabfold.com',
    user_agent: str = 'alphafold3/1.0',
    template_hits: dict[str, list[str]] | None = None,
) -> folding_input.Input:
    """Fill missing MSAs in a FoldInput via the ColabFold server.

    Pass a dict as `template_hits` to have it filled with {sequence: [pdb70 hit
    names, best first]} from the same search; `fetch_template` turns a name
    into its mmCIF.

    Protein chains missing `unpaired_msa` are queried in a single batch.
    When multiple unique protein sequences have `paired_msa=None`, paired MSAs
    are also queried from the pairing endpoint for those sequences (otherwise
    chains with `paired_msa=None`—such as single protein chains or homomers—
    receive `paired_msa=''`); mixing `paired_msa=None` with non-empty
    `paired_msa` on another protein chain raises `ValueError`.
    RNA chains get a query-sequence-only stub (ColabFold is protein-only).
    Chains that already have an MSA set (including `paired_msa=''`) are left
    unchanged.

    Call `save_msas(fold_input, output_dir)` afterwards to write the a3m
    files alongside the other output files.

    Args:
        fold_input: A FoldInput object.
        host_url: ColabFold server URL.
        user_agent: HTTP User-Agent string.
        template_hits: Optional dict populated in place with
            `{sequence: [pdb70 hit names, best first]}` from the same search.

    Returns:
        A new FoldInput with MSA fields populated.
    """
    from alphafold3.common import folding_input

    protein_chains = fold_input.protein_chains
    rna_chains = fold_input.rna_chains

    chains_missing_paired = [c for c in protein_chains if c.paired_msa is None]
    if chains_missing_paired and any(
        c.paired_msa and c.paired_msa.strip(_ASCII_WS) for c in protein_chains
    ):
        raise ValueError(
            'Cannot fill missing paired_msa when other protein chains already'
            ' have non-empty paired_msa; provide paired_msa for all protein'
            ' chains or leave paired_msa=None on all of them.'
        )

    protein_seqs_needing_msa: list[str] = []
    for chain in protein_chains:
        if chain.unpaired_msa is None and chain.sequence not in protein_seqs_needing_msa:
            protein_seqs_needing_msa.append(chain.sequence)

    seq_to_a3m: dict[str, str] = {}
    staged_template_hits: dict[str, list[str]] = {}
    if protein_seqs_needing_msa:
        print(
            f'Querying ColabFold MSA server for'
            f' {len(protein_seqs_needing_msa)} unique protein sequence(s)...'
        )
        a3m_results = _query_server(
            protein_seqs_needing_msa,
            host_url=host_url,
            user_agent=user_agent,
            template_hits=staged_template_hits if template_hits is not None else None,
        )
        seq_to_a3m = dict(zip(protein_seqs_needing_msa, a3m_results, strict=True))
        print('MSA query complete.')

    # Paired MSA for multi-protein complexes
    unique_protein_seqs = list(dict.fromkeys(
        c.sequence for c in chains_missing_paired
    ))
    paired_seq_to_a3m: dict[str, str] = {}
    if len(unique_protein_seqs) > 1:
        print(
            f'Querying ColabFold for paired MSA'
            f' ({len(unique_protein_seqs)} unique protein chains)...'
        )
        paired_a3ms = _query_server(
            unique_protein_seqs,
            use_pairing=True,
            host_url=host_url,
            user_agent=user_agent,
        )
        paired_a3ms = _validate_paired_a3ms(
            paired_a3ms,
            expected_seqs=unique_protein_seqs,
            allow_all_empty=True,
        )
        paired_seq_to_a3m = dict(zip(unique_protein_seqs, paired_a3ms, strict=True))

    rna_needing_stub = [c for c in rna_chains if c.unpaired_msa is None]
    if rna_needing_stub:
        print(
            f'Using query-sequence stub for {len(rna_needing_stub)} RNA chain(s)'
            ' (ColabFold does not support RNA).'
        )

    if (
        not protein_seqs_needing_msa
        and not unique_protein_seqs
        and not rna_needing_stub
    ):
        return fold_input

    new_chains = []
    for chain in fold_input.chains:
        if isinstance(chain, folding_input.ProteinChain):
            unpaired = chain.unpaired_msa
            paired = chain.paired_msa
            if unpaired is None:
                fetched = seq_to_a3m.get(chain.sequence)
                unpaired = (
                    fetched
                    if fetched and fetched.strip(_ASCII_WS)
                    else f'>query\n{chain.sequence}\n'
                )
            if paired is None:
                paired = paired_seq_to_a3m.get(chain.sequence, '')
            chain = folding_input.ProteinChain(
                id=chain.id,
                sequence=chain._sequence,
                ptms=chain.ptms,
                description=chain.description,
                unpaired_msa=unpaired,
                paired_msa=paired,
                templates=list(chain.templates) if chain.templates is not None else None,
            )
        elif isinstance(chain, folding_input.RnaChain):
            unpaired = chain.unpaired_msa
            if unpaired is None:
                unpaired = f'>query\n{chain.sequence}\n'
            chain = folding_input.RnaChain(
                id=chain.id,
                sequence=chain._sequence,
                modifications=list(chain.modifications),
                description=chain.description,
                unpaired_msa=unpaired,
            )
        new_chains.append(chain)

    updated_input = dataclasses.replace(fold_input, chains=new_chains)
    _merge_template_hits(template_hits, staged_template_hits)
    return updated_input


def fetch_template(
    target: str,
    *,
    host_url: str = 'https://api.colabfold.com',
    user_agent: str = 'alphafold3/1.0',
) -> str:
    """One pdb70 hit (`1abc_A`) as mmCIF text, from ColabFold's template endpoint.

    Ask with the hit NAME, chain suffix included: the endpoint returns one
    `<entry>.cif` per entry, and asked for the bare entry it answers 200 with a
    tar holding no structure at all.
    """
    import requests

    if not isinstance(target, str):
        raise ValueError(f'Invalid template target: {target!r}')
    target = target.strip()
    if not target or target in ('.', '..') or '\x00' in target or '\ufffd' in target:
        raise ValueError(f'Invalid template target: {target!r}')
    entry = target.split('_')[0].strip().lower()
    if not entry or entry in ('.', '..') or '/' in entry or '\\' in entry:
        raise ValueError(f'Invalid template target: {target!r}')
    headers = {'User-Agent': user_agent} if user_agent else {}
    encoded_target = quote(target, safe='')
    r = requests.get(
        f'{host_url.rstrip("/")}/template/{encoded_target}',
        timeout=120,
        headers=headers,
        stream=True,
    )
    archive_bytes = _read_bounded_response(
        r, max_bytes=_MAX_TEMPLATE_BYTES, label='template archive'
    )
    target_name = f'{entry}.cif'
    extracted = _extract_bounded_tar_members(
        archive_bytes,
        {target_name: False},
        max_decompressed_bytes=_MAX_TEMPLATE_DECOMPRESSED_BYTES,
        max_member_bytes=_MAX_TEMPLATE_BYTES,
        label='template archive',
        require_gzip=True,
        case_insensitive=True,
    )
    cif_text = extracted.get(target_name)
    if cif_text and cif_text.strip():
        return cif_text
    raise RuntimeError(f'no structure came back for the template hit {target}')


def save_msas(
    fold_input: folding_input.Input, output_dir: str | Path
) -> None:
    """Save MSA a3m files from a filled FoldInput to `output_dir/msas/`.

    Call this after `fill_missing_msas` and once the final output directory
    is known, so the files land alongside the other output files.
    """
    from alphafold3.common import folding_input

    msa_dir = Path(output_dir) / 'msas'
    msa_dir.mkdir(parents=True, exist_ok=True)
    for chain in fold_input.chains:
        if isinstance(chain, (folding_input.ProteinChain, folding_input.RnaChain)):
            if chain.unpaired_msa is not None:
                (msa_dir / f'{chain.id}_unpaired.a3m').write_text(chain.unpaired_msa)
        if isinstance(chain, folding_input.ProteinChain):
            if chain.paired_msa:
                (msa_dir / f'{chain.id}_paired.a3m').write_text(chain.paired_msa)
