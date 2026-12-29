"""Regression tests for OpenDDE float32 average_pde, RF3 output_asym_id, and Chai-1 clash/ipTM rules."""
from __future__ import annotations

from types import SimpleNamespace

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from alphafold3.constants import mmcif_names
from alphafold3.model import confidences
from alphafold3.model import features
from alphafold3.model.network import opendde_confidence


def test_opendde_confidence_average_pde_does_not_overflow_float16_at_large_s():
  # S = 260 -> S^2 = 67600 > 65504 (float16 max).
  # Summing float16 pair_mask overflows to +inf -> average_pde becomes 0.0 instead of ~16.0.
  from alphafold3.model import model_config

  s = 260
  gc = model_config.GlobalConfig(
      bfloat16='all',
      half_dtype='float16',
      flash_attention_implementation='xla',
      glu_kernel='xla',
  )

  def _run():
    head = opendde_confidence.OpenDDEConfidenceHead(
        c_s=16, c_z=32, c_s_inputs=16, global_config=gc, n_blocks=0, max_atoms_per_token=1
    )
    out = head(
        s_inputs=jnp.zeros((s, 16), dtype=jnp.float32),
        s_trunk=jnp.zeros((s, 16), dtype=jnp.float32),
        z_trunk=jnp.zeros((s, s, 32), dtype=jnp.float32),
        x_pred_rep_coords=jnp.zeros((s, 3), dtype=jnp.float32),
        atom_to_token_idx=jnp.arange(s, dtype=jnp.int32),
        atom_to_tokatom_idx=jnp.zeros((s,), dtype=jnp.int32),
        seq_mask=jnp.ones((s,), dtype=jnp.float32),
    )
    return out['average_pde']

  fn = hk.transform(_run)
  params = fn.init(jax.random.PRNGKey(0))
  avg_pde = float(np.asarray(fn.apply(params, jax.random.PRNGKey(1))))
  assert np.isfinite(avg_pde)
  assert avg_pde > 1.0


def test_has_clash_chai1_uses_inclusive_thresholds_and_ignores_nonfinite_coords():
  # Exactly 100 atoms in chain A and 200 in chain B, with 100 pairs < 1.1 A (ratio = 1.0, count = 100).
  # Also test 2 atoms in A and 4 in B with 1 clashing pair -> ratio = 0.5 exactly:
  # HelixFold3 (> 0.5) returns 0.0, Chai-1 (>= 0.5) returns 1.0.
  coords = np.array([
      [0.0, 0.0, 0.0],
      [10.0, 0.0, 0.0],
      [0.5, 0.0, 0.0],
      [20.0, 0.0, 0.0],
      [30.0, 0.0, 0.0],
      [40.0, 0.0, 0.0],
  ], dtype=np.float32)
  chain_id = np.array(['A', 'A', 'B', 'B', 'B', 'B'], dtype=object)
  chain_type = np.array([mmcif_names.PROTEIN_CHAIN] * 6, dtype=object)
  struc = SimpleNamespace(coords=coords, chain_id=chain_id, chain_type=chain_type)
  assert confidences.has_clash_helixfold3(struc) == 0.0
  assert confidences.has_clash_chai1(struc) == 1.0


def test_token_features_carries_output_asym_id():
  batch = {
      'seq_length': np.asarray(2, dtype=np.int32),
      'residue_index': np.array([1, 2], dtype=np.int32),
      'token_index': np.array([0, 1], dtype=np.int32),
      'aatype': np.array([0, 0], dtype=np.int32),
      'seq_mask': np.array([1, 1], dtype=np.int32),
      'asym_id': np.array([1, 1], dtype=np.int32),
      'entity_id': np.array([1, 1], dtype=np.int32),
      'sym_id': np.array([1, 1], dtype=np.int32),
      'is_protein': np.array([1, 0], dtype=np.int32),
      'is_rna': np.array([0, 0], dtype=np.int32),
      'is_dna': np.array([0, 0], dtype=np.int32),
      'is_ligand': np.array([0, 1], dtype=np.int32),
      'is_nonstandard_polymer_chain': np.array([0, 0], dtype=np.int32),
      'is_water': np.array([0, 0], dtype=np.int32),
      'output_asym_id': np.array([1, 2], dtype=np.int32),
  }
  tf = features.TokenFeatures.from_data_dict(batch)
  np.testing.assert_array_equal(tf.output_asym_id, [1, 2])
  np.testing.assert_array_equal(tf.as_data_dict()['output_asym_id'], [1, 2])


def test_confidence_head_positional_token_features_stays_compatible():
  import inspect
  from alphafold3.model.network import confidence_head

  params = list(inspect.signature(confidence_head.ConfidenceHead.__call__).parameters)
  assert params.index('token_features') == 6
  assert params[-1] == 'output_asym_id'


def test_has_clash_rf3_ratio_is_over_the_number_of_samples():
  # foundry CountClashingChains divides a chain pair's clashing-atom-pair count by
  # max(chain_i.coord.shape[0], chain_j.coord.shape[0]) of an AtomArrayStack: D, the
  # number of samples. Two chains of 40 atoms with 3 clashing pairs: with 5 samples
  # 3 / 5 > 0.5 clashes, with 6 samples 3 / 6 does not (and HelixFold3's
  # per-smaller-chain ratio, 3 / 40, never would).
  a = np.stack([np.arange(40, dtype=np.float32) * 5.0, np.zeros(40), np.zeros(40)], -1)
  b = a + np.array([0.0, 50.0, 0.0], dtype=np.float32)
  b[:3] = a[:3] + np.array([0.5, 0.0, 0.0], dtype=np.float32)
  coords = np.concatenate([a, b]).astype(np.float32)
  chain_id = np.array(['A'] * 40 + ['B'] * 40, dtype=object)
  chain_type = np.array([mmcif_names.PROTEIN_CHAIN] * 80, dtype=object)
  struc = SimpleNamespace(coords=coords, chain_id=chain_id, chain_type=chain_type)
  assert confidences.has_clash_rf3(struc, num_samples=5) == 1.0
  assert confidences.has_clash_rf3(struc, num_samples=6) == 0.0
  assert confidences.has_clash_helixfold3(struc) == 0.0
  # one polymer chain never clashes
  one = SimpleNamespace(coords=a, chain_id=chain_id[:40], chain_type=chain_type[:40])
  assert confidences.has_clash_rf3(one, num_samples=1) == 0.0
