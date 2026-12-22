"""Regression tests for layer-aligned, per-layer-checked int8 quantisation."""
import numpy as np

from alphafold3.model import params
from converters import quantise


def _rel_rms(a, b):
  norm = float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))
  err = float(np.sqrt(np.mean((a - b).astype(np.float64) ** 2)))
  return err / norm


def test_layer_stack_blocks_do_not_straddle_layer_boundaries():
  # Mol-1 trunk_pairformer shape (40, 320, 320): 320 % 128 == 64, so fixed
  # 128-row blocks straddle adjacent layers. When neighbouring layers differ by
  # 50x-100x in magnitude, straddling crushes the smaller layer (>10% rel RMS).
  rng = np.random.default_rng(0)
  w = rng.standard_normal((8, 320, 320)).astype(np.float32) * 0.05
  w[3] *= 0.01  # 100x smaller layer adjacent to full-scale layers
  scope = 'diffuser/evoformer/__layer_stack_no_per_layer_2/trunk_pairformer'
  records = [(scope, 'weights', w)]

  q_recs = quantise.quantise_records(records, 'int8')
  q_map = {(s, n): a for s, n, a in q_recs}
  q = q_map[(scope, 'weights')]
  scale = q_map[(scope, 'weights' + quantise.SCALE_SUFFIX)]

  # Dequantise through the shipped loader and verify every block sits inside
  # one layer (block rows divides inner_rows=320) and every layer meets target.
  rows = int(np.prod(w.shape[:-1]))
  g = -(-rows // scale.shape[0])
  assert 320 % g == 0, f'block height {g} straddles 320-row layer boundary'

  rec = params.dequantise_int8(q, scale)
  for i in range(w.shape[0]):
    assert _rel_rms(w[i], rec[i]) <= quantise.TARGET_RMS, (
        f'layer {i} rel_rms={_rel_rms(w[i], rec[i]):.4f} > {quantise.TARGET_RMS}'
    )


def test_layer_stack_per_layer_refinement_catches_single_layer_outlier():
  # Even when inner_rows divides 128 (e.g. 256), a low-norm layer with a row
  # outlier can exceed TARGET_RMS while global 8-layer RMS stays well under 1%.
  rng = np.random.default_rng(1)
  w = rng.standard_normal((8, 256, 256)).astype(np.float32) * 0.1
  w[5] *= 0.02
  w[5, 0, :] *= 35.0  # single outlier row inside a low-norm layer
  scope = 'diffuser/evoformer/__layer_stack_no_per_layer_1/trunk_pairformer'

  q_recs = quantise.quantise_records([(scope, 'weights', w)], 'int8')
  rec = dict((n, a) for _, n, a in quantise.dequantise_records(q_recs))['weights']
  assert _rel_rms(w[5], rec[5]) <= quantise.TARGET_RMS


def test_double_nested_layer_stack_aligns_to_inner_layer_rows():
  # Mol-1 diffusion pair_logits_projection shape (6, 4, 448, 16) -> 24 layers of
  # 448 rows each (448 % 128 == 64).
  rng = np.random.default_rng(2)
  w = rng.standard_normal((6, 4, 448, 16)).astype(np.float32) * 0.05
  w[2, 1] *= 0.01
  scope = ('diffuser/~/diffusion_head/transformer/'
           '__layer_stack_no_per_layer/__layer_stack_no_per_layer/proj')

  q_recs = quantise.quantise_records([(scope, 'weights', w)], 'int8')
  q_map = {(s, n): a for s, n, a in q_recs}
  scale = q_map[(scope, 'weights' + quantise.SCALE_SUFFIX)]
  rows = int(np.prod(w.shape[:-1]))
  g = -(-rows // scale.shape[0])
  assert 448 % g == 0, f'block height {g} straddles 448-row layer boundary'

  rec = params.dequantise_int8(q_map[(scope, 'weights')], scale)
  assert _rel_rms(w[2, 1], rec[2, 1]) <= quantise.TARGET_RMS


def test_non_stacked_3d_weight_keeps_default_blocking():
  # diffuser/confidence_head/plddt_logits/weights has shape (384, 24, 50) and
  # is NOT a Haiku layer stack; axis 0 must not force 24-row blocks.
  rng = np.random.default_rng(3)
  w = rng.standard_normal((384, 24, 50)).astype(np.float32) * 0.05
  scope = 'diffuser/confidence_head/plddt_logits'

  q_recs = quantise.quantise_records([(scope, 'weights', w)], 'int8')
  scale = dict((n, a) for _, n, a in q_recs)['weights' + quantise.SCALE_SUFFIX]
  rows = 384 * 24
  g = -(-rows // scale.shape[0])
  assert g == quantise.BLOCK_ROWS


def test_prime_inner_rows_does_not_collapse_to_unit_block():
  # A pathological stacked shape with prime inner_rows > BLOCK_ROWS must not
  # degenerate to block_rows=1 (4x scale blowup).
  rng = np.random.default_rng(4)
  w = rng.standard_normal((4, 131, 160)).astype(np.float32) * 0.05
  q, scale = quantise.quantise_int8(w, layer_axes=1)
  rows = 4 * 131
  g = -(-rows // scale.shape[0])
  assert g >= quantise.FINEST_ROWS
  rec = params.dequantise_int8(q, scale)
  assert _rel_rms(w, rec) <= quantise.TARGET_RMS


def test_bioemu2_layers_stack_aligns_blocks_and_keeps_stacked_biases_fp16():
  # BioEmu2 stores its 4/48/16 stacked transformer layers under one scope
  # (`diffuser/~/bioemu2`) with `/layers/` in the parameter name.
  rng = np.random.default_rng(5)
  scope = 'diffuser/~/bioemu2'
  w = rng.standard_normal((8, 320, 320)).astype(np.float32) * 0.05
  w[2] *= 0.01
  # Stacked 1-D bias across 48 layers: 2-D shape (48, 2048) exceeds MIN_ELEMENTS
  # (98,304 >= 65,536) yet has only 1 non-layer axis so it must stay float16.
  b = rng.standard_normal((48, 2048)).astype(np.float32) * 0.1
  records = [
      (scope, 'structure_module/layers/pair_proj/weight', w),
      (scope, 'sequence_embedder/pairmixer_module/layers/ffn/bias', b),
  ]
  q_recs = quantise.quantise_records(records, 'int8')
  q_map = {(s, n): a for s, n, a in q_recs}

  q = q_map[(scope, 'structure_module/layers/pair_proj/weight')]
  scale = q_map[(scope, 'structure_module/layers/pair_proj/weight' + quantise.SCALE_SUFFIX)]
  rows = int(np.prod(w.shape[:-1]))
  g = -(-rows // scale.shape[0])
  assert 320 % g == 0, f'block height {g} straddles BioEmu2 320-row layer boundary'
  rec = params.dequantise_int8(q, scale)
  assert _rel_rms(w[2], rec[2]) <= quantise.TARGET_RMS

  bias_key = (scope, 'sequence_embedder/pairmixer_module/layers/ffn/bias')
  assert bias_key[1] + quantise.SCALE_SUFFIX not in {n for _, n in q_map}
  assert q_map[bias_key].dtype == np.float16
