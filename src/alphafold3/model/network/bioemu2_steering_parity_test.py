"""Regression tests for BioEmu-2 steering non-divisible particles, sigma_tolerance, and paired MSA query."""
from __future__ import annotations

import json

import jax.numpy as jnp
import numpy as np
import pytest

from alphafold3.common import folding_input
from alphafold3.model.network import bioemu2_steering as net_steer
from alphafold3.model.pipeline import bioemu2_features
from alphafold3.model.pipeline import bioemu2_steering as pipe_steer


def test_grouped_softmax_and_systematic_resample_handle_non_divisible_particles():
  # P = 5 particles with group size 4 -> groups of size [4, 1].
  logw = jnp.array([0.0, 1.0, 2.0, 3.0, 5.0], dtype=jnp.float32)
  w = np.asarray(net_steer.grouped_softmax(logw, 4))
  assert w.shape == (5,)
  np.testing.assert_allclose(w[:4].sum(), 1.0, atol=1e-5)
  np.testing.assert_allclose(w[4], 1.0, atol=1e-5)

  idx = np.asarray(net_steer.systematic_resample(jnp.asarray(w), 4, jnp.array([0.25, 0.75])))
  assert idx.shape == (5,)
  assert np.all((idx[:4] >= 0) & (idx[:4] < 4))
  assert idx[4] == 4


@pytest.mark.parametrize('bad_tol', [-1.0, float('nan'), float('inf'), True])
def test_sigma_tolerance_rejects_negative_nonfinite_or_bool(tmp_path, bad_tol):
  with pytest.raises(ValueError, match='sigma_tolerance'):
    pipe_steer.geometry_bounds((1.2, 1.5, 0.05), bad_tol)

  if not isinstance(bad_tol, float) or np.isfinite(bad_tol):
    p = tmp_path / 'pot.json'
    p.write_text(json.dumps([
        {'kind': 'BondLengthPotential', 'parameters': {'k': 1.0}, 'sigma_tolerance': bad_tol}
    ]))
    with pytest.raises(ValueError, match='sigma_tolerance'):
      net_steer.load_potentials(str(p))


def test_bioemu2_paired_msa_rejects_mismatched_query():
  fi = folding_input.Input(
      name='bioemu2_bad_paired',
      rng_seeds=[1],
      chains=[
          folding_input.ProteinChain(
              id='A', sequence='ACDEF', ptms=[],
              unpaired_msa='>q\nACDEF\n>h1\nGCDEF\n',
              paired_msa='>q\nZZZZZ\n>h1\nGCDEF\n',
              templates=[],
          ),
          folding_input.ProteinChain(
              id='B', sequence='GHIKL', ptms=[],
              unpaired_msa='>q\nGHIKL\n>h1\nAHIKL\n',
              paired_msa='>q\nGHIKL\n>h1\nAHIKL\n',
              templates=[],
          ),
      ],
  )
  from alphafold3.constants import decoded_ccd
  with pytest.raises(ValueError, match='Paired MSA query'):
    bioemu2_features.featurise(fi, decoded_ccd.get_ccd())
