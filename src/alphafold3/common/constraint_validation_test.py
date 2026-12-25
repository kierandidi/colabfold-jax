"""Regression tests for constraint maxDistance finiteness and Chai-1 residue bounds."""
from __future__ import annotations

import json

import pytest

from alphafold3.common import folding_input
from alphafold3.constants import decoded_ccd
from alphafold3.data import featurisation
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features


@pytest.mark.parametrize('bad_distance', [float('inf'), float('nan'), 1e39, 1e308])
def test_parse_constraint_rejects_nonfinite_or_f32_overflow_max_distance(bad_distance):
  raw = {'contact': {'token1': ['A', 1], 'token2': ['B', 1], 'maxDistance': bad_distance}}
  with pytest.raises(ValueError, match='maxDistance'):
    folding_input._parse_constraint(raw, 0)


def test_json_rejects_float32_overflow_max_distance():
  job = {
      'name': 'bad_max_distance',
      'dialect': 'alphafold3',
      'version': 4,
      'modelSeeds': [1],
      'sequences': [
          {'protein': {'id': 'A', 'sequence': 'ACDEF', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}},
          {'protein': {'id': 'B', 'sequence': 'GHIKL', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}},
      ],
      'constraints': [
          {'contact': {'token1': ['A', 1], 'token2': ['B', 1], 'maxDistance': 1e39}},
      ],
  }
  with pytest.raises(ValueError, match='maxDistance'):
    folding_input.Input.from_json(json.dumps(job))


@pytest.mark.parametrize('bad_res', [0, 6, -1])
def test_input_and_chai1_constraints_reject_out_of_range_residue(bad_res):
  with pytest.raises(ValueError, match='positive integer|beyond chain'):
    folding_input.Input(
        name='chai_oob',
        rng_seeds=[1],
        chains=[
            folding_input.ProteinChain(id='A', sequence='ACDEF', ptms=[], unpaired_msa='', paired_msa='', templates=[]),
            folding_input.ProteinChain(id='B', sequence='GHIKL', ptms=[], unpaired_msa='', paired_msa='', templates=[]),
        ],
        constraints=(
            folding_input.ContactConstraint(token1=('A', bad_res), token2=('B', 1), max_distance=8.0),
        ),
    )

  # Direct call to _chai1_constraints with bypassed Input validation must also reject.
  fi = folding_input.Input(
      name='chai_ok',
      rng_seeds=[1],
      chains=[
          folding_input.ProteinChain(id='A', sequence='ACDEF', ptms=[], unpaired_msa='', paired_msa='', templates=[]),
          folding_input.ProteinChain(id='B', sequence='GHIKL', ptms=[], unpaired_msa='', paired_msa='', templates=[]),
      ],
  )
  spec = model_registry.get('chai1')
  fi = model_features.prepare_input(fi, spec)
  (batch,) = featurisation.featurise_input(
      fold_input=fi, buckets=None, ccd=decoded_ccd.get_ccd(), **model_registry.featurise_kwargs(spec)
  )
  object.__setattr__(
      fi,
      'constraints',
      (folding_input.ContactConstraint(token1=('A', bad_res), token2=('B', 1), max_distance=8.0),),
  )
  with pytest.raises(ValueError, match='out of range'):
    model_features._chai1_constraints(batch, fi)
