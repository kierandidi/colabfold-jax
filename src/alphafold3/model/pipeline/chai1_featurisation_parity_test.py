"""Regression tests for Chai-1 featurisation parity (W7F-09, W7F-10, W7F-11)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from alphafold3.common import folding_input as fi
from alphafold3.constants import decoded_ccd
from alphafold3.constants import residue_names
from alphafold3.data import featurisation
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features


def _featurise_chai1(sequences):
  job = dict(
      name='chai1_parity',
      modelSeeds=[1],
      dialect='alphafold3',
      version=1,
      sequences=sequences,
  )
  inp = fi.Input.from_json(json.dumps(job))
  ccd = decoded_ccd.get_ccd(user_ccd=inp.user_ccd)
  spec = model_registry.get('chai1')
  prepared = model_features.prepare_input(inp, spec, ccd=ccd)
  (batch,) = featurisation.featurise_input(
      fold_input=prepared,
      ccd=ccd,
      buckets=None,
      **model_registry.featurise_kwargs(spec),
  )
  batch = model_features.apply(
      batch,
      spec,
      fold_input=prepared,
      has_msa=model_features.input_has_msa(prepared, spec),
      seed=1,
  )
  return prepared, spec, batch


@pytest.mark.parametrize(
    ('kind', 'sequence', 'code', 'position', 'expected_class'),
    [
        ('dna', 'CGGA', '6MA', 4, 20),
        ('rna', 'CGCA', '5MC', 3, 20),
        ('dna', 'CGCA', '5CM', 3, 30),
        ('rna', 'CGUA', 'PSU', 3, 30),
    ],
)
def test_w7f09_atomized_nucleic_aatype_matches_gemmi_table(
    kind, sequence, code, position, expected_class
):
  entry = {
      'id': 'A',
      'sequence': sequence,
      'modifications': [{'modificationType': code, 'basePosition': position}],
  }
  if kind == 'rna':
    entry['unpairedMsa'] = ''
  _, _, batch = _featurise_chai1([{kind: entry}])
  n_tok = int(np.asarray(batch['seq_mask']).sum())
  aatype = np.asarray(batch['aatype'])[:n_tok]
  res_idx = np.asarray(batch['residue_index'])[:n_tok]
  mod_tokens = aatype[res_idx == position]
  assert mod_tokens.size > 1
  np.testing.assert_array_equal(mod_tokens, expected_class)


@pytest.mark.parametrize(
    ('unpaired_msa', 'expected_col'),
    [
        ('>q\nPAYRKDY\n>h0\nPAYRKDF\n>h1\nPAYRKDV\n', [18, 13, 19]),
        ('>q\nPAYRKDY\n>h0\nM-YEQD-\n>h1\nPAYRKDF\n', [18, 21, 13]),
    ],
)
def test_w7f10_atomized_ptm_preserves_msa_rows_and_profile(
    unpaired_msa, expected_col
):
  _, _, batch = _featurise_chai1([{
      'protein': {
          'id': 'A',
          'sequence': 'PAYRKDY',
          'modifications': [{'ptmType': 'PTR', 'ptmPosition': 7}],
          'unpairedMsa': unpaired_msa,
          'pairedMsa': '',
          'templates': [],
      },
  }])
  n_tok = int(np.asarray(batch['seq_mask']).sum())
  res_idx = np.asarray(batch['residue_index'])[:n_tok]
  ptr_cols = np.flatnonzero(res_idx == 7)
  assert ptr_cols.size > 1
  np.testing.assert_array_equal(np.asarray(batch['aatype'])[ptr_cols], 20)

  mask = np.asarray(batch['msa_mask'])[:, :n_tok].astype(bool)
  live = np.flatnonzero(mask.any(axis=1))
  assert live.size == len(expected_col)
  msa = np.asarray(batch['msa'])[np.ix_(live, ptr_cols)]
  expected = np.broadcast_to(np.asarray(expected_col)[:, None], msa.shape)
  np.testing.assert_array_equal(msa, expected)

  profile = np.asarray(batch['profile'])[ptr_cols]
  for cls in expected_col:
    np.testing.assert_allclose(profile[:, cls], 1.0 / len(expected_col))


@pytest.mark.parametrize(
    'sequences',
    [
        [{
            'protein': {
                'id': 'A',
                'sequence': 'WRYMHQESLY',
                'unpairedMsa': '>q\nWRYMHQESLY\n>dup\nWRYMHQESLY\n',
                'pairedMsa': '',
                'templates': [],
            },
        }],
        [{
            'protein': {
                'id': 'A',
                'sequence': 'WRYMHQESLY',
                'unpairedMsa': '>q\nWRYMHQESLY\n>ins\nWRYMHaaQESLY\n',
                'pairedMsa': '',
                'templates': [],
            },
        }],
        [{
            'protein': {
                'id': 'A',
                'sequence': 'WRYMHQESLY',
                'unpairedMsa': '',
                'pairedMsa': '>101\nWRYMHQESLY\n>gap\n----------\n',
                'templates': [],
            },
        }],
        [{
            'rna': {
                'id': 'A',
                'sequence': 'GCAUG',
                'unpairedMsa': '>q\nGCAUG\n>h1\nG-AUG\n',
            },
        }],
    ],
)
def test_w7f11a_no_effective_protein_msa_uses_zero_msa(sequences):
  prepared, spec, batch = _featurise_chai1(sequences)
  assert not model_features.input_has_msa(prepared, spec)
  n_tok = int(np.asarray(batch['seq_mask']).sum())
  assert int(np.asarray(batch['msa_mask'])[:, :n_tok].astype(bool).any(axis=1).sum()) == 0
  np.testing.assert_array_equal(batch['profile'], 0)
  np.testing.assert_array_equal(batch['deletion_mean'], 0)
  assert 'msa_source' not in batch


@pytest.mark.parametrize(
    ('unpaired_msa', 'partner', 'expected_rows'),
    [
        (
            '>q\nYRHYDHKQ\n>h0\nW-HDLH-I\n>h1\nYRHI-KH-\n',
            {'dna': {'id': 'B', 'sequence': 'GTGTC'}},
            3,
        ),
        (
            '>q\nYRHYDHKQ\n>dup\nYRHYDHKQ\n>h1\nW-HDLH-I\n',
            {'dna': {'id': 'B', 'sequence': 'GTGTC'}},
            3,
        ),
        (
            '>q\nYRHYDHKQ\n>h0\nW-HDLH-I\n>h1\nYRHI-KH-\n',
            {'ligand': {'id': 'L', 'ccdCodes': ['EDO']}},
            3,
        ),
        (
            '>q\nYRHYDHKQ\n>dup\nYRHYDHKQ\n>h1\nW-HDLH-I\n',
            {'ligand': {'id': 'L', 'ccdCodes': ['EDO']}},
            3,
        ),
    ],
)
def test_w7f11b_aligned_protein_with_non_protein_drops_af3_duplicate_query(
    unpaired_msa, partner, expected_rows
):
  _, _, batch = _featurise_chai1([
      {
          'protein': {
              'id': 'A',
              'sequence': 'YRHYDHKQ',
              'unpairedMsa': unpaired_msa,
              'pairedMsa': '',
              'templates': [],
          },
      },
      partner,
  ])
  n_tok = int(np.asarray(batch['seq_mask']).sum())
  mask = np.asarray(batch['msa_mask'])[:, :n_tok].astype(bool)
  live = np.flatnonzero(mask.any(axis=1))
  assert live.size == expected_rows
  assert np.asarray(batch['msa_source'])[live[0]] == 4


def test_w7f11c_homodimer_reordering_preserves_rows_and_msa_source():
  _, _, batch = _featurise_chai1([{
      'protein': {
          'id': ['A', 'B'],
          'sequence': 'YRHYDHKQ',
          'unpairedMsa': '>q\nYRHYDHKQ\n>h0\nW-HDLH-I\n>UniRef90_1\nYRHI-KH-\n>g\n--------\n',
          'pairedMsa': '',
          'templates': [],
      },
  }])
  n_tok = int(np.asarray(batch['seq_mask']).sum())
  msa = np.asarray(batch['msa'])[:, :n_tok]
  mask = np.asarray(batch['msa_mask'])[:, :n_tok].astype(bool)
  src = np.asarray(batch['msa_source'])
  live = np.flatnonzero(mask.any(axis=1))
  assert live.size == 4
  assert list(src[live]) == [4, 2, 0, 2]
  # Row 0 is query; UniRef90_1 (source 2) precedes BFD h0 (source 0) after _chai_unpaired_order, and all-gap stays last
  gap = residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP.index(residue_names.GAP)
  vocab = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP)
  w_cls = vocab.index(residue_names.PROTEIN_COMMON_ONE_TO_THREE['W'])
  y_cls = vocab.index(residue_names.PROTEIN_COMMON_ONE_TO_THREE['Y'])
  assert msa[live[1], 0] == y_cls and msa[live[2], 0] == w_cls
  assert (msa[live[-1]] == gap).all()


@pytest.mark.parametrize(
    ('sequences', 'expected_rows', 'expected_sources'),
    [
        # Homodimer + deeper RNA MSA must not leak synthetic all-GAP protein rows
        (
            [
                {
                    'protein': {
                        'id': ['A', 'B'],
                        'sequence': 'YRHYDHKQ',
                        'unpairedMsa': '>q\nYRHYDHKQ\n>h0\nW-HDLH-I\n',
                        'pairedMsa': '',
                        'templates': [],
                    },
                },
                {
                    'rna': {
                        'id': 'R',
                        'sequence': 'GCAUG',
                        'unpairedMsa': '>q\nGCAUG\n>r1\nG-AUG\n>r2\nGCA-G\n>r3\nGCAUC\n',
                    },
                },
            ],
            2,
            [4, 0],
        ),
        # Heteromer where chain A hits continue fallback + deeper RNA MSA must still clear synthetic all-GAP rows
        (
            [
                {
                    'protein': {
                        'id': 'A',
                        'sequence': 'YRHYDHKQ',
                        'pairedMsa': '>q\nYRHYDHKQ\n>p1\nW-HDLH-I\n',
                        'unpairedMsa': '>q\nYRHYDHKQ\n>u1\nW-HDaaLH-I\n',
                        'templates': [],
                    },
                },
                {
                    'protein': {
                        'id': 'B',
                        'sequence': 'ACDEFGHK',
                        'pairedMsa': '>q\nACDEFGHK\n>p1\nACDEFGHR\n',
                        'unpairedMsa': '>q\nACDEFGHK\n>u1\nACDEFGHM\n',
                        'templates': [],
                    },
                },
                {
                    'rna': {
                        'id': 'R',
                        'sequence': 'GCAUG',
                        'unpairedMsa': '>q\nGCAUG\n>r1\nG-AUG\n>r2\nGCA-G\n>r3\nGCAUC\n',
                    },
                },
            ],
            3,
            [4, 0, 0],
        ),
        # Protein + deeper RNA + ligand must not leave an all-PAD ligand-only ghost row live
        (
            [
                {
                    'protein': {
                        'id': 'A',
                        'sequence': 'YRHYDHKQ',
                        'unpairedMsa': '>q\nYRHYDHKQ\n>h0\nW-HDLH-I\n',
                        'pairedMsa': '',
                        'templates': [],
                    },
                },
                {
                    'rna': {
                        'id': 'R',
                        'sequence': 'GCAUG',
                        'unpairedMsa': '>q\nGCAUG\n>r1\nG-AUG\n>r2\nGCA-G\n>r3\nGCAUC\n',
                    },
                },
                {'ligand': {'id': 'L', 'ccdCodes': ['EDO']}},
            ],
            2,
            [4, 0],
        ),
    ],
)
def test_w7f11d_synthetic_gap_and_ligand_ghost_rows_cleared(
    sequences, expected_rows, expected_sources
):
  _, _, batch = _featurise_chai1(sequences)
  n_tok = int(np.asarray(batch['seq_mask']).sum())
  msa = np.asarray(batch['msa'])[:, :n_tok]
  mask = np.asarray(batch['msa_mask'])[:, :n_tok].astype(bool)
  src = np.asarray(batch['msa_source'])
  live = np.flatnonzero(mask.any(axis=1))
  assert live.size == expected_rows
  assert list(src[live]) == expected_sources
  pad = residue_names.POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP
  for r in live:
    assert not (msa[r] == pad).all()
