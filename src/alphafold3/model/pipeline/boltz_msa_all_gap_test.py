"""Regression test for dropping all-gap rows in _boltz_msa (Boltz-2 & IntelliFold-2)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from alphafold3.common import folding_input
from alphafold3.constants import decoded_ccd
from alphafold3.constants import residue_names
from alphafold3.data import featurisation
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features


@pytest.mark.parametrize('model', ['boltz2', 'intellifold2'])
def test_boltz_msa_drops_all_gap_paired_rows(model):
  job = {
      'name': 'boltz_msa_all_gap',
      'dialect': 'alphafold3',
      'version': 3,
      'modelSeeds': [1],
      'sequences': [
          {
              'protein': {
                  'id': 'A',
                  'sequence': 'MKTISVGD',
                  'modifications': [],
                  'pairedMsa': '>q\nMKTISVGD\n>h1\nAKTISVGD\n>h2\nMKTISVGE\n',
                  'unpairedMsa': '>q\nMKTISVGD\n>u1\nLKTISVGD\n',
                  'templates': [],
              }
          },
          {
              'protein': {
                  'id': 'B',
                  'sequence': 'ADGKLNPQ',
                  'modifications': [],
                  'pairedMsa': '>q\nADGKLNPQ\n>h1\nGDGKLNPQ\n>h2\n--------\n',
                  'unpairedMsa': '>q\nADGKLNPQ\n>u1\nSDGKLPNQ\n',
                  'templates': [],
              }
          },
          {
              'protein': {
                  'id': 'C',
                  'sequence': 'VWYFIMKT',
                  'modifications': [],
                  'pairedMsa': '>q\nVWYFIMKT\n>h1\n--------\n>h2\nAWYFIMKT\n',
                  'unpairedMsa': '>q\nVWYFIMKT\n>u1\nLWYFIMKT\n',
                  'templates': [],
              }
          },
      ],
  }
  gap = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP).index(residue_names.GAP)
  fi = folding_input.Input.from_json(json.dumps(job))
  spec = model_registry.get(model)
  fi = model_features.prepare_input(fi, spec)

  def raw():
    return featurisation.featurise_input(
        fold_input=fi,
        buckets=None,
        ccd=decoded_ccd.get_ccd(),
        **model_registry.featurise_kwargs(spec),
    )

  (batch,) = raw()
  out = model_features.apply(batch, spec, fold_input=fi, has_msa=True, seed=1, refeaturise=raw)
  n_tok = int(np.asarray(out['seq_mask']).sum())
  n_rows = int(np.asarray(out['num_alignments']))
  msa = np.asarray(out['msa'])[:n_rows, :n_tok]

  assert n_rows == 7
  assert not np.all(msa[2, 16:24] == gap)
  assert not np.all(msa[3, 8:16] == gap)
  msa_paired = np.asarray(out['msa_paired'])[:n_rows, :n_tok]
  assert np.all(msa_paired[2, 16:24] == 0)
  assert np.all(msa_paired[3, 8:16] == 0)
  if model == 'intellifold2':
    profile = np.asarray(out['profile'])[:n_tok]
    np.testing.assert_allclose(profile[:, gap], 0.0, atol=1e-6)


@pytest.mark.parametrize('model', ['boltz2', 'intellifold2'])
def test_boltz_msa_keeps_an_all_gap_unpaired_row(model):
  """parse_csv keeps the first all-gap row it meets (its `visited` set starts empty); only compute_msa's PAIRED rows
  are filtered for being all gaps."""
  def depth(unpaired):
    job = {
        'name': 'boltz_msa_unpaired_gap', 'dialect': 'alphafold3', 'version': 3, 'modelSeeds': [1],
        'sequences': [{'protein': {'id': 'A', 'sequence': 'MKTISVGD', 'modifications': [], 'pairedMsa': '',
                                   'unpairedMsa': unpaired, 'templates': []}}],
    }
    fi = model_features.prepare_input(folding_input.Input.from_json(json.dumps(job)), model_registry.get(model))
    spec = model_registry.get(model)
    raw = lambda: featurisation.featurise_input(fold_input=fi, buckets=None, ccd=decoded_ccd.get_ccd(),
                                                **model_registry.featurise_kwargs(spec))
    (batch,) = raw()
    out = model_features.apply(batch, spec, fold_input=fi, has_msa=True, seed=1, refeaturise=raw)
    return int(np.asarray(out['num_alignments']))

  plain = depth('>q\nMKTISVGD\n>u1\nLKTISVGD\n')
  assert depth('>q\nMKTISVGD\n>u1\nLKTISVGD\n>g\n--------\n>g2\n--------\n') == plain + 1
