"""Regression tests for >16 chains in create_msa_feat and short-chain Chai-1 MSAs."""
from __future__ import annotations

import json

import jax.numpy as jnp
import numpy as np

from alphafold3.common import folding_input
from alphafold3.constants import decoded_ccd
from alphafold3.constants import residue_names
from alphafold3.data import featurisation
from alphafold3.model import features
from alphafold3.model import model_registry
from alphafold3.model.network import featurization
from alphafold3.model.pipeline import model_features


def test_create_msa_feat_paired_mask_does_not_alias_chains_above_16():
  # 20 chains (asym_id 1..20), 1 token each; row 1 has a hit on chain 1 and chain 18 ONLY,
  # while chain 16 and chain 19 are GAP in row 1. Clipping asym_id to [0, 15] aliases
  # chains 16..20 into bucket 15 and falsely marks chains 16, 17, 19, 20 as paired!
  gap = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP).index(residue_names.GAP)
  ala = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP).index('ALA')
  n_tok = 20
  rows = np.full((3, n_tok), gap, dtype=np.int32)
  rows[0, :] = ala
  rows[1, 0] = ala     # chain 1 hit in paired row 1
  rows[1, 17] = ala    # chain 18 hit in paired row 1
  rows[2, 18] = ala    # chain 19 hit in unpaired row 2 only
  mask = np.ones((3, n_tok), dtype=bool)
  msa = features.MSA(
      rows=jnp.asarray(rows),
      mask=jnp.asarray(mask),
      deletion_matrix=jnp.zeros((3, n_tok), dtype=jnp.int32),
      profile=jnp.zeros((n_tok, 32), dtype=jnp.float32),
      deletion_mean=jnp.zeros((n_tok,), dtype=jnp.float32),
      num_alignments=jnp.asarray(3, dtype=jnp.int32),
      num_paired=jnp.asarray(2, dtype=jnp.int32),
  )
  asym_id = jnp.arange(1, n_tok + 1, dtype=jnp.int32)
  feat = np.asarray(featurization.create_msa_feat(msa, chai1=True, asym_id=asym_id))
  # In Chai-1 msa_feat layout, channel 0 is IsPairedMSA.
  # Row 1 has hits on chain 1 (idx 0) and chain 18 (idx 17) ONLY.
  # Chains 16 (idx 15) and 19 (idx 18) have GAP in row 1 so IsPairedMSA must be 0.0,
  # whereas clipping asym_id to [0, 15] aliases chains 16..20 into bucket 15 and sets them to 1.0.
  assert feat[1, 0, 0] == 1.0
  assert feat[1, 17, 0] == 1.0
  assert feat[1, 15, 0] == 0.0
  assert feat[1, 18, 0] == 0.0


def test_chai1_short_chain_msa_rows_preserved():
  job = {
      'name': 'chai_short_msa',
      'dialect': 'alphafold3',
      'version': 3,
      'modelSeeds': [1],
      'sequences': [
          {
              'protein': {
                  'id': 'A',
                  'sequence': 'ACDE',
                  'modifications': [],
                  'pairedMsa': '',
                  'unpairedMsa': '>q\nACDE\n>UniRef100_X\nGCDE\n>bfd_1\nACDF\n',
                  'templates': [],
              }
          },
      ],
  }
  fi = folding_input.Input.from_json(json.dumps(job))
  spec = model_registry.get('chai1')
  fi = model_features.prepare_input(fi, spec)

  def raw():
    return featurisation.featurise_input(
        fold_input=fi, buckets=None, ccd=decoded_ccd.get_ccd(), **model_registry.featurise_kwargs(spec)
    )

  (batch,) = raw()
  out = model_features.apply(batch, spec, fold_input=fi, has_msa=True, seed=1, refeaturise=raw)
  n_live = int(np.asarray(out['msa_mask']).any(-1).sum())
  assert n_live >= 3
  assert int(np.asarray(out['num_alignments'])) >= 3
