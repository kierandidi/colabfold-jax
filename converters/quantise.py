"""Store a converted blob smaller: bfloat16, or int8 with per-channel scales.

Why this exists: a ported blob is written as float32 (converters/common.
write_params_blob) while the model runs in bfloat16, so two of every four bytes
we ask a Colab user to download are thrown away on load. int8 goes further, at a
cost that has to be measured rather than assumed -- see docs/ported_models.md.

Layout. A quantised array is written as two records: the int8 payload under the
parameter's own name, and its scales under `<name>__q_scale`. Scales are
per-CHANNEL over the last axis, which is the output axis of every Linear in this
graph, so each output feature gets its own range; a single scale per tensor is
markedly worse on the attention projections, whose columns differ in magnitude.
They are also per-BLOCK of rows down the reduction axis, so one outlying row no
longer coarsens a whole column; an older blob has a 1-D scale and still loads.
`dequantise_records` puts them back together, so nothing downstream of the
loader knows the difference. The INVERSE lives in the shipped library
(`alphafold3.model.params.dequantise_int8`) and is imported here: the writer and
the loader have to agree about the block layout, and two copies of an agreement
is how half a fix ships.

Left alone in every scheme:
  * anything that is not float32 -- integer tables and the __meta__ identifier.
  * 1-D arrays. Biases and LayerNorm scales/offsets are a rounding error of the
    total bytes and sit where an error is not attenuated by a matmul average.
  * small arrays (< `min_elements`), for the same reason: the bytes are not
    worth the risk.
"""

import numpy as np

from alphafold3.model.params import dequantise_int8

BF16 = 'bfloat16'
SCALE_SUFFIX = '__q_scale'
MIN_ELEMENTS = 2 ** 16


def to_bfloat16(a):
  """float32 -> the uint16 bit pattern of bfloat16, round-to-nearest-even.

  Stored as uint16 rather than ml_dtypes.bfloat16 so the record dtype string
  stays something numpy can always read back; `dequantise_records` converts.
  """
  arr = np.asarray(a, dtype=np.float32)
  f32 = np.ascontiguousarray(arr)
  u = f32.view(np.uint32)
  nan = np.isnan(f32)
  rounded = (u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) >> 16
  nan_bf16 = (u >> 16) | np.uint32(0x0040)
  return np.where(nan, nan_bf16, rounded).astype(np.uint16).reshape(arr.shape)


def from_bfloat16(u16):
  return (u16.astype(np.uint32) << 16).view(np.float32)


# One scale per channel lets a single outlying ROW set the step for a whole
# column, so scales are also per-block down the reduction axis. 128 rows is the
# starting block; a tensor whose relative error still misses TARGET_RMS gets its
# block halved, which is cheaper in bytes than blocking every tensor finely.
BLOCK_ROWS = 128
TARGET_RMS = 1e-2
FINEST_ROWS = 16


def _layer_block(inner_rows, limit):
  """Largest divisor of `inner_rows` in [FINEST_ROWS, limit], keeping blocks inside a single layer."""
  if not limit:
    return limit
  if inner_rows <= limit:
    return inner_rows
  if inner_rows % limit == 0:
    return limit
  for d in range(limit - 1, FINEST_ROWS - 1, -1):
    if inner_rows % d == 0:
      return d
  # No divisor in [FINEST_ROWS, limit] (e.g. prime inner_rows): keep one block
  # per layer when modest so we never blow up scales to block=1.
  return inner_rows if inner_rows <= 4 * limit else limit


def _next_layer_block(inner_rows, block):
  """Next finer divisor of `inner_rows` below `block` (preferring <= block // 2), or 0 if none >= FINEST_ROWS."""
  target = block // 2
  for d in range(min(target, block - 1), FINEST_ROWS - 1, -1):
    if inner_rows % d == 0:
      return d
  for d in range(block - 1, target, -1):
    if inner_rows % d == 0:
      return d
  return 0


def quantise_int8(a, block_rows=BLOCK_ROWS, target_rms=TARGET_RMS, *, layer_axes=0):
  """symmetric per-channel, per-row-block int8. Returns (int8 array, fp32 scales).

  The block is refined until the dequantised tensor is within `target_rms`
  RELATIVE rms of the original, or the block reaches FINEST_ROWS. Relative, not
  absolute: these tensors span many orders of magnitude and an absolute target
  would block the large ones finely and the small ones not at all.

  When `layer_axes > 0` (Haiku `layer_stack` weights, whose leading axes index
  independent layers), blocks are aligned to divide each layer's inner row
  count so a scale never straddles a layer boundary, and the `target_rms` gate
  is checked per layer as well as globally so a low-norm layer is not masked by
  higher-norm neighbours.
  """
  a = np.asarray(a, dtype=np.float32)
  if a.ndim < 1:
    raise ValueError(f'quantise_int8 requires at least a 1-D array, got shape {a.shape}')
  if a.size == 0:
    raise ValueError(f'quantise_int8 requires a non-empty array, got shape {a.shape}')
  if not np.all(np.isfinite(a)):
    raise ValueError('quantise_int8 requires finite values')
  norm = float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))
  if layer_axes > 0 and a.ndim >= layer_axes + 2:
    n_layers = int(np.prod(a.shape[:layer_axes]))
    inner_rows = int(np.prod(a.shape[layer_axes:-1]))
  else:
    n_layers = 1
    inner_rows = int(np.prod(a.shape[:-1]))
  block = _layer_block(inner_rows, block_rows) if n_layers > 1 else block_rows
  layer_norms = None
  if n_layers > 1:
    layer_norms = np.sqrt(np.mean(a.astype(np.float64).reshape(n_layers, -1) ** 2, axis=1))
  while True:
    q, scale = _quantise_blocked(a, block)
    if not block or target_rms is None or norm < 1e-20 or block <= FINEST_ROWS:
      return q, scale
    rec = dequantise_int8(q, scale)
    diff2 = (a - rec).astype(np.float64) ** 2
    err = float(np.sqrt(np.mean(diff2)))
    ok = err / norm <= target_rms
    if ok and layer_norms is not None:
      l_errs = np.sqrt(np.mean(diff2.reshape(n_layers, -1), axis=1))
      active = layer_norms > max(1e-20, 1e-4 * norm)
      if np.any(active) and float(np.max(l_errs[active] / layer_norms[active])) > target_rms:
        ok = False
    if ok:
      return q, scale
    if n_layers > 1 and inner_rows % block == 0:
      nxt = _next_layer_block(inner_rows, block)
      if not nxt:
        return q, scale
      block = nxt
    else:
      block //= 2


def _quantise_blocked(a, block_rows):
  """The writer's half of the layout `params.dequantise_int8` reads back."""
  a = np.asarray(a, dtype=np.float32)
  flat = a.reshape(-1, a.shape[-1])
  rows, channels = flat.shape
  blocks = 1 if not block_rows else -(-rows // min(block_rows, rows))
  # the loader recovers this as ceil(rows / blocks), so derive it the same way
  g = -(-rows // blocks)
  pad = blocks * g - rows
  if pad:
    flat = np.concatenate([flat, np.zeros((pad, channels), np.float32)])
  v = flat.reshape(blocks, g, channels)
  scale = np.abs(v).max(axis=1) / 127.0
  scale[scale == 0] = 1.0                  # an all-zero block stays all-zero
  q = np.rint(v / scale[:, None, :]).clip(-127, 127).astype(np.int8)
  return q.reshape(-1, channels)[:rows].reshape(a.shape), scale.astype(np.float32)


def to_half(a, half):
  """float32 -> the chosen half-precision storage dtype.

  float16 is the better default despite the name bfloat16 appearing everywhere
  in this graph. Both are two bytes; float16 spends three more of them on the
  mantissa and two fewer on the exponent, and every weight in every ported blob
  fits its range with room to spare (the largest anywhere is chai-1's 70.4,
  against a 65504 ceiling). That buys about 8x the precision -- rms/std 0.0004
  against bfloat16's 0.0031 -- for roughly 19% more compressed bytes, because a
  truncated mantissa is what made bfloat16 compress better in the first place.

  It matters only for the parameters that stay float32 at RUNTIME: the
  bfloat16 getter casts the rest on load, so for those, storing bfloat16 and
  storing float16 give the same number. The ones that remain are the
  `precision='highest'` Linears and the coordinate and chirality projections --
  which is to say the numerically touchy ones.
  """
  if half == 'bf16':
    return to_bfloat16(a)
  return np.asarray(a, dtype=np.float16)


def _is_float(arr):
  """Any floating record, whatever a converter chose to write it as.

  Not every blob is float32: intellifold-2's converter wrote 61% of its bytes as
  bfloat16 already, and an earlier version of this module tested `dtype ==
  float32` and so skipped all of it -- if2 shrank 1.34x where every other model
  shrank 2.4x. Whatever the stored dtype, the material is the same.
  """
  # ml_dtypes.bfloat16 is a numpy EXTENSION dtype: its kind is 'V' (void) and
  # np.issubdtype(..., np.floating) is False for it, so test the name too.
  return (np.issubdtype(arr.dtype, np.floating)
          or arr.dtype.name in ('bfloat16', 'float8_e4m3fn', 'float8_e5m2'))


def _quantisable(arr, min_elements):
  return _is_float(arr) and arr.ndim >= 2 and arr.size > 0 and arr.size >= min_elements


SCHEMES = ('fp32', 'fp16', 'bf16', 'int8', 'int8-bf16')
_FP16_MAX = float(np.finfo(np.float16).max)


def quantise_records(records, scheme, *, min_elements=MIN_ELEMENTS):
  """(scope, name, arr) records -> the same, stored under `scheme`.

    fp32        unchanged, what the converters wrote originally
    fp16/bf16   every float32 array in half precision
    int8        int8 for the big matrices, float16 for the rest
    int8-bf16   the same with bfloat16 for the rest, kept to measure the two
  """
  if scheme not in SCHEMES:
    raise ValueError(f'unknown scheme {scheme!r}, want one of {SCHEMES}')
  if scheme == 'fp32':
    return list(records)
  half = 'bf16' if scheme in ('bf16', 'int8-bf16') else 'fp16'
  use_int8 = scheme.startswith('int8')
  out = []
  for scope, name, arr in records:
    arr = np.asarray(arr)
    if not _is_float(arr):
      out.append((scope, name, arr))       # integer tables, the __meta__ ident
      continue
    if arr.dtype != np.float32:
      arr = arr.astype(np.float32)         # bfloat16 in, from an older converter
    if use_int8 and _quantisable(arr, min_elements):
      q, scale = quantise_int8(arr, layer_axes=scope.count('__layer_stack'))
      out.append((scope, name, q))
      out.append((scope, name + SCALE_SUFFIX, scale))
    elif half == 'fp16' and arr.size and np.abs(arr[np.isfinite(arr)]).max(initial=0) > _FP16_MAX:
      # outside float16's range it would store inf: BioEmu2's time-embedding
      # timescales reach 1e9. Such an array is a constant table, not a weight,
      # so it keeps float32.
      out.append((scope, name, arr))
    else:
      out.append((scope, name, to_half(arr, half)))
  return out


def dequantise_records(records):
  """The inverse: -> (scope, name, float32 array) with the scales consumed.

  Tolerates a blob written in any of the three schemes, so an old fp32 blob and
  a new int8 one load through the same path.
  """
  scales = {}
  payload = []
  for scope, name, arr in records:
    if name.endswith(SCALE_SUFFIX):
      scales[(scope, name[: -len(SCALE_SUFFIX)])] = np.asarray(arr)
    else:
      payload.append((scope, name, np.asarray(arr)))

  out = []
  for scope, name, arr in payload:
    scale = scales.get((scope, name))
    if scale is not None:
      if arr.dtype != np.int8:
        raise ValueError(f'{scope}/{name} has a scale but is {arr.dtype}, not int8')
      out.append((scope, name, dequantise_int8(arr, scale)))
    elif arr.dtype == np.uint16:
      # the only uint16 this format carries is a bfloat16 bit pattern; a real
      # uint16 table would be an integer feature, and there are none.
      out.append((scope, name, from_bfloat16(arr)))
    elif arr.dtype == np.float16 or arr.dtype.name == 'bfloat16':
      out.append((scope, name, arr.astype(np.float32)))
    else:
      out.append((scope, name, arr))
  unused = set(scales) - {(s, n) for s, n, _ in payload}
  if unused:
    raise ValueError(f'{len(unused)} scale records with no payload: '
                     f'{sorted(unused)[:3]}')
  return out


def requantise_blob(src, dst, scheme, *, level=10, min_elements=MIN_ELEMENTS):
  """Rewrite a .bin.zst under a different storage scheme. Returns (bytes, ratio)."""
  import os
  import tempfile
  import zstandard
  from alphafold3.model.params import encode_record
  from converters.common import read_blob

  src = os.path.expanduser(str(src))
  dst = os.path.expanduser(str(dst))
  before = os.path.getsize(src)
  records = quantise_records(
      dequantise_records(read_blob(src)), scheme, min_elements=min_elements
  )
  parent = os.path.dirname(dst)
  if parent:
    os.makedirs(parent, exist_ok=True)
  fd, tmp = tempfile.mkstemp(
      prefix=os.path.basename(dst) + '.tmp.', dir=parent or '.'
  )
  try:
    with os.fdopen(fd, 'wb') as fh:
      fd = None
      with zstandard.ZstdCompressor(level=level).stream_writer(fh, closefd=False) as w:
        for scope, name, arr in records:
          w.write(encode_record(scope, name, arr))
    os.replace(tmp, dst)
  except BaseException:
    if fd is not None:
      os.close(fd)
    try:
      os.unlink(tmp)
    except OSError:
      pass
    raise
  after = os.path.getsize(dst)
  return after, before / after


if __name__ == '__main__':
  import sys
  if len(sys.argv) < 4:
    print(__doc__)
    print('\nusage: python -m converters.quantise <src.bin.zst> <dst.bin.zst> '
          '<' + '|'.join(SCHEMES) + '>')
    raise SystemExit(2)
  size, ratio = requantise_blob(sys.argv[1], sys.argv[2], sys.argv[3])
  print(f'{sys.argv[3]}: {size/1e9:.3f} GB  ({ratio:.2f}x smaller)')
