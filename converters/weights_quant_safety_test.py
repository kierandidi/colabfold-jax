"""Regression tests for converter shard paths, params record bounds, and quantise safety."""

from __future__ import annotations

import io
import json
import os
import struct
import sys
import types

from alphafold3.model import params as af3_params
from converters import common as conv_common
from converters import ofold as ofold_conv
from converters import quantise
import ml_dtypes
import numpy as np
import pytest


@pytest.mark.parametrize(
    'weight_map',
    [
        {'a.weight': '../escape.safetensors'},
        {'a.weight': '../ckpt2/evil.safetensors'},
        {'a.weight': '/tmp/escape.safetensors'},
        {'a.weight': '..\\escape.safetensors'},
        {'a.weight': 'C:\\escape.safetensors'},
        {'a.weight': 'C:evil.safetensors'},
        {'a.weight': '\\\\server\\share\\a.safetensors'},
        {'a.weight': 'ok\x00.safetensors'},
        {'a.weight': ''},
        {'a.weight': '.'},
        {'a.weight': './'},
        {'a.weight': 'ok.safetensors', 'b.weight': 123},
        {'a.weight': None},
    ],
)
def test_ofold_load_state_dict_rejects_unsafe_shard_paths(
    tmp_path, weight_map, monkeypatch
):
  fake_st = types.ModuleType('safetensors')
  fake_st_np = types.ModuleType('safetensors.numpy')
  fake_st_np.load_file = lambda path: {'leaked': np.zeros(1, np.float32)}
  monkeypatch.setitem(sys.modules, 'safetensors', fake_st)
  monkeypatch.setitem(sys.modules, 'safetensors.numpy', fake_st_np)

  ckpt = tmp_path / 'ckpt'
  ckpt.mkdir()
  (ckpt / 'model.safetensors.index.json').write_text(
      json.dumps({'weight_map': weight_map})
  )
  with pytest.raises(ValueError, match='shard'):
    ofold_conv.load_state_dict(ckpt)


def test_ofold_load_state_dict_dedupes_relative_paths_and_allows_hf_symlinks(
    tmp_path, monkeypatch
):
  loaded = []
  fake_st = types.ModuleType('safetensors')
  fake_st_np = types.ModuleType('safetensors.numpy')

  def fake_load_file(path):
    loaded.append(path)
    return {
        'a.weight': np.ones(2, np.float32),
        'b.weight': np.zeros(2, np.float32),
    }

  fake_st_np.load_file = fake_load_file
  monkeypatch.setitem(sys.modules, 'safetensors', fake_st)
  monkeypatch.setitem(sys.modules, 'safetensors.numpy', fake_st_np)

  blobs = tmp_path / 'blobs'
  blobs.mkdir()
  blob = blobs / ('a' * 64)
  blob.write_bytes(b'')
  snap = tmp_path / 'snapshots' / 'rev1'
  snap.mkdir(parents=True)
  os.symlink(os.path.relpath(blob, snap), snap / 'model-00001.safetensors')
  (snap / 'model.safetensors.index.json').write_text(
      json.dumps({
          'weight_map': {
              'a.weight': 'model-00001.safetensors',
              'b.weight': './model-00001.safetensors',
          }
      })
  )

  sd = ofold_conv.load_state_dict(snap)
  assert set(sd) == {'a.weight', 'b.weight'}
  assert loaded == [str(snap / 'model-00001.safetensors')]


@pytest.mark.parametrize(
    'payload',
    [
        struct.pack('<5i', -1, 1, 7, 1, 4),
        struct.pack('<5i', 1, -1, 7, 1, 4),
        struct.pack('<5i', 1, 1, -1, 1, 4),
        struct.pack('<5i', 1, 1, 7, -1, 4),
        struct.pack('<5i', 1, 1, 7, 1, -4) + b'x' * 64,
        struct.pack('<5i', 1, 1, 7, 1, -20) + b'x' * 64,
        struct.pack('<5i', 1, 1, 7, 1, 4)
        + b'\xffbfloat32'
        + struct.pack('<i', 1)
        + b'\x00' * 4,
        struct.pack('<5i', 1, 1, 7, 1, 4)
        + b'abfloat32'
        + struct.pack('<i', -1)
        + b'\x00' * 4,
        struct.pack('<5i', 1, 1, 7, 1, 4)
        + b'abfloat32'
        + struct.pack('<i', -2)
        + b'\x00' * 4,
        struct.pack('<5i', 1, 1, 7, 1, 4)
        + b'abnotadty'
        + struct.pack('<i', 1)
        + b'\x00' * 4,
        struct.pack('<5i', 1, 1, 0, 1, 8)
        + b'ab'
        + struct.pack('<i', 1)
        + b'\x00' * 8,
    ],
)
def test_params_read_record_rejects_malformed_inputs(payload):
  stream = io.BytesIO(payload)
  with pytest.raises(af3_params.RecordError):
    af3_params._read_record(stream)
  if any(v < 0 for v in struct.unpack('<5i', payload[:20])):
    assert stream.tell() == 20


def test_to_bfloat16_rne_and_nan_preservation():
  # Tie-to-even (0x3F808000 -> 0x3F80) and tie-to-odd (0x3F818000 -> 0x3F82).
  ties = np.array([0x3F808000, 0x3F818000], dtype=np.uint32).view(np.float32)
  np.testing.assert_array_equal(
      quantise.to_bfloat16(ties), np.array([0x3F80, 0x3F82], dtype=np.uint16)
  )

  # Subnormal rounding (ties to even, above-half round up, carry to normal).
  subnormals = np.array(
      [0x00008000, 0x00008001, 0x00018000, 0x007F8000], dtype=np.uint32
  ).view(np.float32)
  np.testing.assert_array_equal(
      quantise.to_bfloat16(subnormals),
      np.array([0x0000, 0x0001, 0x0002, 0x0080], dtype=np.uint16),
  )

  # Overflow rounds to +-inf.
  overflows = np.array([0x7F7F8000, 0xFF7F8000], dtype=np.uint32).view(np.float32)
  overflow_bf16 = quantise.to_bfloat16(overflows)
  np.testing.assert_array_equal(
      overflow_bf16, np.array([0x7F80, 0xFF80], dtype=np.uint16)
  )
  np.testing.assert_array_equal(
      quantise.from_bfloat16(overflow_bf16), np.array([np.inf, -np.inf], dtype=np.float32)
  )

  # NaNs (including negative max-payload 0xFFFFFFFF) must remain NaN.
  nans = np.array(
      [0x7FFF8000, 0xFFFF8000, 0x7FC00000, 0x7F800001, 0xFFFFFFFF], dtype=np.uint32
  ).view(np.float32)
  back_f32 = quantise.from_bfloat16(quantise.to_bfloat16(nans))
  assert np.all(np.isnan(back_f32))

  # Infinities and signed zeros are preserved.
  specials = np.array([0.0, -0.0, np.inf, -np.inf], dtype=np.float32)
  np.testing.assert_array_equal(
      quantise.from_bfloat16(quantise.to_bfloat16(specials)).view(np.uint32),
      specials.view(np.uint32),
  )

  # 0-D scalar inputs preserve shape ().
  scalar_bf16 = quantise.to_bfloat16(np.array(1.5, dtype=np.float32))
  assert scalar_bf16.shape == ()
  assert scalar_bf16.dtype == np.uint16
  assert int(scalar_bf16) == 0x3FC0
  assert quantise.to_bfloat16(1.5).shape == ()


def test_dequantise_records_handles_ml_dtypes_bfloat16():
  arr = np.array([[1.0, -2.5], [0.25, 4.0]], dtype=ml_dtypes.bfloat16)
  out = quantise.dequantise_records([('s', 'w', arr)])
  assert len(out) == 1
  scope, name, restored = out[0]
  assert (scope, name) == ('s', 'w')
  assert restored.dtype == np.float32
  np.testing.assert_array_equal(restored, arr.astype(np.float32))


@pytest.mark.parametrize(
    'bad_arr,match',
    [
        (np.array(1.0, dtype=np.float32), '1-D array'),
        (np.zeros((0, 4), dtype=np.float32), 'non-empty'),
        (np.array([[1.0, np.nan]], dtype=np.float32), 'finite'),
        (np.array([[1.0, np.inf]], dtype=np.float32), 'finite'),
        (np.array([[1.0, -np.inf]], dtype=np.float32), 'finite'),
    ],
)
def test_quantise_int8_rejects_invalid_inputs(bad_arr, match):
  with pytest.raises(ValueError, match=match):
    quantise.quantise_int8(bad_arr)


def test_quantise_records_skips_empty_arrays_when_min_elements_zero():
  empty = np.zeros((0, 4), dtype=np.float32)
  recs = quantise.quantise_records([('s', 'empty', empty)], 'int8', min_elements=0)
  assert len(recs) == 1
  assert recs[0][1] == 'empty'
  assert recs[0][2].dtype == np.float16


@pytest.mark.parametrize(
    'target_scheme', ['fp32', 'fp16', 'bf16', 'int8', 'int8-bf16']
)
def test_requantise_blob_dequantises_before_rewriting(tmp_path, target_scheme):
  rng = np.random.default_rng(0)
  w = rng.standard_normal((256, 256)).astype(np.float32)
  b = rng.standard_normal((256,)).astype(np.float32)
  fp32_blob = tmp_path / 'fp32.bin.zst'
  int8_blob = tmp_path / 'int8.bin.zst'
  dst_blob = tmp_path / f'from_int8_to_{target_scheme}.bin.zst'

  conv_common.write_records_blob(
      fp32_blob, [('s', 'w', w), ('s', 'b', b)], identifier='test'
  )
  quantise.requantise_blob(fp32_blob, int8_blob, 'int8')
  quantise.requantise_blob(int8_blob, dst_blob, target_scheme)

  raw_records = list(conv_common.read_blob(dst_blob))
  raw = {(s, n): a for s, n, a in raw_records}
  expected_w_dtype = {
      'fp32': np.float32,
      'fp16': np.float16,
      'bf16': np.uint16,
      'int8': np.int8,
      'int8-bf16': np.int8,
  }[target_scheme]
  expected_b_dtype = {
      'fp32': np.float32,
      'fp16': np.float16,
      'bf16': np.uint16,
      'int8': np.float16,
      'int8-bf16': np.uint16,
  }[target_scheme]
  assert raw[('s', 'w')].dtype == expected_w_dtype
  assert raw[('s', 'b')].dtype == expected_b_dtype
  if not target_scheme.startswith('int8'):
    assert ('s', 'w__q_scale') not in raw

  deq = {(s, n): a for s, n, a in quantise.dequantise_records(raw_records)}
  assert ('s', 'w__q_scale') not in deq
  np.testing.assert_allclose(deq[('s', 'w')], w, atol=0.05)
  np.testing.assert_allclose(deq[('s', 'b')], b, atol=0.02)

  if target_scheme == 'int8':
    inplace_blob = tmp_path / 'inplace.bin.zst'
    conv_common.write_records_blob(
        inplace_blob, [('s', 'w', w)], identifier='test'
    )
    _, ratio = quantise.requantise_blob(inplace_blob, inplace_blob, 'int8')
    assert ratio > 1.5


def test_requantise_blob_creates_nested_parent_and_preserves_inplace_on_error(
    tmp_path, monkeypatch
):
  rng = np.random.default_rng(1)
  w = rng.standard_normal((256, 256)).astype(np.float32)
  b = rng.standard_normal((256,)).astype(np.float32)
  src_blob = tmp_path / 'src.bin.zst'
  conv_common.write_records_blob(
      src_blob, [('s', 'w', w), ('s', 'b', b)], identifier='test'
  )

  nested_dst = tmp_path / 'nested' / 'deep' / 'out.bin.zst'
  size, ratio = quantise.requantise_blob(src_blob, nested_dst, 'int8-bf16')
  assert nested_dst.is_file()
  assert size == nested_dst.stat().st_size
  assert ratio > 1.0

  original_bytes = src_blob.read_bytes()
  real_encode = af3_params.encode_record
  calls = 0

  def failing_encode(scope, name, arr):
    nonlocal calls
    calls += 1
    if calls == 2:
      raise RuntimeError('simulated mid-stream failure')
    return real_encode(scope, name, arr)

  monkeypatch.setattr(af3_params, 'encode_record', failing_encode)
  with pytest.raises(RuntimeError, match='simulated mid-stream failure'):
    quantise.requantise_blob(src_blob, src_blob, 'int8')
  assert src_blob.read_bytes() == original_bytes
  assert [p.name for p in src_blob.parent.iterdir() if '.tmp.' in p.name] == []
