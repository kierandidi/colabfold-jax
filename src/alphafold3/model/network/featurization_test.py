"""Regression tests for cyclic relative-position wrapping and MSA subsampling."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alphafold3.model import features
from alphafold3.model.network import featurization
from alphafold3.model.network import ofold


def _seq_features(residue_index, asym_id, cyclic_period=None, mask=None):
  n = len(residue_index)
  return SimpleNamespace(
      token_index=jnp.arange(n, dtype=jnp.int32),
      residue_index=jnp.asarray(residue_index, dtype=jnp.int32),
      asym_id=jnp.asarray(asym_id, dtype=jnp.int32),
      entity_id=jnp.asarray(asym_id, dtype=jnp.int32),
      sym_id=jnp.zeros((n,), dtype=jnp.int32),
      mask=(
          jnp.ones((n,), dtype=jnp.float32) if mask is None
          else jnp.asarray(mask, dtype=jnp.float32)
      ),
      cyclic_period=(
          None if cyclic_period is None
          else jnp.asarray(cyclic_period, dtype=jnp.int32)
      ),
  )


def test_relative_encoding_non_cyclic_large_gap_does_not_wrap():
  """Non-cyclic tokens (cyclic_period == 0) must not wrap offsets past 5000."""
  res = [0, 6000, 10000]
  asym = [1, 1, 1]
  max_rel = 32
  sf_none = _seq_features(res, asym, cyclic_period=None)
  sf_zero = _seq_features(res, asym, cyclic_period=[0, 0, 0])

  enc_none = featurization.create_relative_encoding(sf_none, max_rel, 2)
  enc_zero = featurization.create_relative_encoding(sf_zero, max_rel, 2)
  np.testing.assert_array_equal(np.asarray(enc_zero), np.asarray(enc_none))

  # Also check partial-row mode (`rows=`) and the gather-index helper stay in sync.
  enc_rows_none = featurization.create_relative_encoding(
      sf_none, max_rel, 2, rows=jnp.asarray([0, 2])
  )
  enc_rows_zero = featurization.create_relative_encoding(
      sf_zero, max_rel, 2, rows=jnp.asarray([0, 2])
  )
  np.testing.assert_array_equal(
      np.asarray(enc_rows_zero), np.asarray(enc_rows_none)
  )

  (pos_none, _), *_ = featurization.relative_encoding_segments(sf_none, max_rel, 2)
  (pos_zero, _), *_ = featurization.relative_encoding_segments(sf_zero, max_rel, 2)
  np.testing.assert_array_equal(np.asarray(pos_zero), np.asarray(pos_none))
  # (2, 0) has offset +10000 -> clips to 2 * max_rel (64), NOT 0 (bucket 32).
  assert int(pos_zero[2, 0]) == 2 * max_rel
  # (1, 0) has offset +6000 -> clips to 2 * max_rel (64), NOT -4000 (bucket 0).
  assert int(pos_zero[1, 0]) == 2 * max_rel
  assert int(pos_zero[0, 1]) == 0


def test_relative_encoding_mixed_cyclic_and_gapped_non_cyclic_chains():
  """Cyclic chain wraps modulo its period while sibling non-cyclic chain stays unwrapped."""
  # Chain 1: cyclic 6-mer (residues 0..5). Chain 2: non-cyclic gapped (1, 6001, 10001).
  res = [0, 1, 2, 3, 4, 5, 1, 6001, 10001]
  asym = [1, 1, 1, 1, 1, 1, 2, 2, 2]
  cyc = [6, 6, 6, 6, 6, 6, 0, 0, 0]
  max_rel = 32
  sf = _seq_features(res, asym, cyclic_period=cyc)

  (pos_idx, n_idx), *_ = featurization.relative_encoding_segments(sf, max_rel, 2)
  enc = featurization.create_relative_encoding(sf, max_rel, 2)
  # One-hot block in create_relative_encoding must match relative_encoding_indices.
  np.testing.assert_array_equal(
      np.asarray(jnp.argmax(enc[..., :n_idx], axis=-1)), np.asarray(pos_idx)
  )
  # Cyclic chain termini: residue 0 vs residue 5 has wrapped offset +1 (bucket 33).
  assert int(pos_idx[0, 5]) == max_rel + 1
  assert int(pos_idx[5, 0]) == max_rel - 1
  # Non-cyclic chain gapped residues: +6000 and +10000 stay clamped to +max_rel.
  assert int(pos_idx[7, 6]) == 2 * max_rel
  assert int(pos_idx[8, 6]) == 2 * max_rel
  assert int(pos_idx[6, 7]) == 0


def test_ofold_relative_buckets_non_cyclic_large_gap_does_not_wrap():
  base_f = {
      'residue_index': jnp.asarray([0, 6000, 10000, 0, 1, 2, 3, 4, 5], dtype=jnp.int32),
      'chain_index': jnp.asarray([1, 1, 1, 2, 2, 2, 2, 2, 2], dtype=jnp.int32),
      'entity_index': jnp.asarray([1, 1, 1, 2, 2, 2, 2, 2, 2], dtype=jnp.int32),
      'symmetry_index': jnp.zeros((9,), dtype=jnp.int32),
      'token_index': jnp.arange(9, dtype=jnp.int32),
  }
  out_absent = ofold.relative_buckets(base_f)
  out_mixed = ofold.relative_buckets(
      {**base_f, 'cyclic_period': jnp.asarray([0, 0, 0, 6, 6, 6, 6, 6, 6], dtype=jnp.int32)}
  )
  # Non-cyclic chain 1 (indices 0..2) must match absent cyclic_period identically.
  np.testing.assert_array_equal(
      np.asarray(out_mixed['residue'][:3, :3]),
      np.asarray(out_absent['residue'][:3, :3]),
  )
  # Cyclic chain 2 termini (indices 3 and 8) must wrap to +1 / -1.
  assert int(out_mixed['residue'][3, 8]) == ofold.MAX_REL_RES + 1
  assert int(out_mixed['residue'][8, 3]) == ofold.MAX_REL_RES - 1


def _make_msa(n_rows: int, n_tokens: int = 5, n_live: int | None = None) -> features.MSA:
  if n_live is None:
    n_live = n_rows
  rows = jnp.arange(n_rows * n_tokens, dtype=jnp.int32).reshape(n_rows, n_tokens)
  mask = jnp.where(
      jnp.arange(n_rows)[:, None] < n_live,
      jnp.ones((n_rows, n_tokens), dtype=jnp.float32),
      jnp.zeros((n_rows, n_tokens), dtype=jnp.float32),
  )
  del_mat = rows.astype(jnp.float32) * 0.1
  return features.MSA(
      rows=rows,
      mask=mask,
      deletion_matrix=del_mat,
      profile=jnp.zeros((n_tokens, 32), dtype=jnp.float32),
      deletion_mean=jnp.zeros((n_tokens,), dtype=jnp.float32),
      num_alignments=jnp.asarray(n_live, dtype=jnp.int32),
  )


@pytest.mark.parametrize(
    ('n_rows', 'num_msa'),
    [(1, 1024), (1, 8), (3, 8), (7, 8), (8, 8)],
)
def test_subsample_msa_keep_query_when_depth_le_num_msa(n_rows: int, num_msa: int):
  """When n <= num_msa, keep all n rows in order without duplicating row 0."""
  msa = _make_msa(n_rows)
  key = jax.random.PRNGKey(0)
  out, next_key = jax.jit(
      featurization.subsample_msa_keep_query, static_argnums=(2,)
  )(key, msa, num_msa)

  assert out.rows.shape == (n_rows, 5)
  assert out.mask.shape == (n_rows, 5)
  assert out.deletion_matrix.shape == (n_rows, 5)
  np.testing.assert_array_equal(np.asarray(out.rows), np.asarray(msa.rows))
  np.testing.assert_array_equal(np.asarray(out.mask), np.asarray(msa.mask))
  np.testing.assert_array_equal(
      np.asarray(out.deletion_matrix), np.asarray(msa.deletion_matrix)
  )
  assert not np.array_equal(np.asarray(next_key), np.asarray(key))


def test_subsample_msa_keep_query_when_depth_gt_num_msa():
  """When n > num_msa, keep query at row 0 plus num_msa - 1 unique sorted homologs."""
  msa = _make_msa(n_rows=20, n_live=12)
  out, _ = jax.jit(
      featurization.subsample_msa_keep_query, static_argnums=(2,)
  )(jax.random.PRNGKey(7), msa, 8)

  assert out.rows.shape == (8, 5)
  kept_ids = np.asarray(out.rows[:, 0]) // 5
  assert kept_ids[0] == 0
  # Strictly increasing (unique, sorted in original a3m order) and live rows only.
  assert np.all(np.diff(kept_ids) > 0)
  assert np.all(kept_ids < 12)

  # num_msa == 1 keeps only the query row.
  out1, _ = featurization.subsample_msa_keep_query(jax.random.PRNGKey(7), msa, 1)
  assert out1.rows.shape == (1, 5)
  np.testing.assert_array_equal(np.asarray(out1.rows), np.asarray(msa.rows[:1]))


def test_gapped_cyclic_numbering_uses_chain_span_across_encoders():
  """Gapped cyclic chains must wrap by span (max-min+1), ignoring padding & other chains."""
  # Chain 1: 6-residue gapped cyclic chain [1, 2, 3, 7, 8, 9] with atomized res 7
  # (two tokens sharing residue_index 7); span = 9 - 1 + 1 = 9 despite cyclic_period = 6.
  # Chain 2: 4-residue contiguous cyclic chain [10, 11, 12, 13] with cropped period 12 > span 4.
  # Token 11: padded token (mask=0) carrying a bogus huge residue_index on chain 1.
  res = [1, 2, 3, 7, 7, 8, 9, 10, 11, 12, 13, 9999]
  asym = [1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 1]
  period = [6, 6, 6, 6, 6, 6, 6, 12, 12, 12, 12, 6]
  mask = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0]
  max_rel = 32

  sf = _seq_features(res, asym, cyclic_period=period, mask=mask)
  (pos_idx, _), _, _, _ = featurization.relative_encoding_segments(sf, max_rel, 2)
  enc = featurization.create_relative_encoding(sf, max_rel, 2)
  enc_rows = featurization.create_relative_encoding(
      sf, max_rel, 2, rows=jnp.asarray([0, 6])
  )
  np.testing.assert_array_equal(
      np.asarray(enc_rows), np.asarray(enc[jnp.asarray([0, 6])])
  )
  enc_pos_idx = np.argmax(np.asarray(enc[..., : 2 * max_rel + 2]), axis=-1)
  np.testing.assert_array_equal(enc_pos_idx, np.asarray(pos_idx))

  # Chain 1 (span = 9):
  # (res 1, res 7): d = -6 -> -6 - 9 * round(-6/9) = +3 (no self-collision at 0!)
  assert int(pos_idx[0, 3]) == max_rel + 3
  assert int(pos_idx[0, 4]) == max_rel + 3
  # (res 1, res 9): d = -8 -> +1 (head-to-tail adjacency); (res 9, res 1): -1
  assert int(pos_idx[0, 6]) == max_rel + 1
  assert int(pos_idx[6, 0]) == max_rel - 1
  # Chain 2 (cropped period = 12 > span = 4): (10, 13) -> d = -3 stays -3 (not +1)
  assert int(pos_idx[7, 10]) == max_rel - 3

  # Verify ofold.relative_buckets matches the exact same buckets.
  n = len(res)
  of_buckets = ofold.relative_buckets({
      'residue_index': jnp.asarray(res, dtype=jnp.int32),
      'chain_index': jnp.asarray(asym, dtype=jnp.int32),
      'entity_index': jnp.asarray(asym, dtype=jnp.int32),
      'symmetry_index': jnp.zeros((n,), dtype=jnp.int32),
      'token_index': jnp.arange(n, dtype=jnp.int32),
      'token_mask': jnp.asarray(mask, dtype=bool),
      'cyclic_period': jnp.asarray(period, dtype=jnp.int32),
  })
  assert int(of_buckets['residue'][0, 3]) == ofold.MAX_REL_RES + 3
  assert int(of_buckets['residue'][0, 6]) == ofold.MAX_REL_RES + 1
  assert int(of_buckets['residue'][6, 0]) == ofold.MAX_REL_RES - 1
  assert int(of_buckets['residue'][7, 10]) == ofold.MAX_REL_RES - 3

  # Empty token array (N == 0) must not crash under jax.jit.
  empty = jax.jit(featurization.wrap_cyclic_offset)(
      jnp.zeros((0, 0), dtype=jnp.int32),
      jnp.zeros((0,), dtype=jnp.int32),
      residue_index=jnp.zeros((0,), dtype=jnp.int32),
      asym_id=jnp.zeros((0,), dtype=jnp.int32),
      token_mask=jnp.zeros((0,), dtype=bool),
  )
  assert empty.shape == (0, 0)
