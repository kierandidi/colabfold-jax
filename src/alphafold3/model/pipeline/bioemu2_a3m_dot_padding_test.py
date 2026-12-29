"""Regression tests for Stockholm '.' insertion-column padding in BioEmu2 A3M parsing."""

import json
from absl.testing import absltest
from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.model.pipeline import bioemu2_features as bf
import numpy as np


def _job(chains):
  return folding_input.Input.from_json(json.dumps({
      'dialect': 'alphafold3',
      'version': 1,
      'name': 'bioemu2_a3m_dot',
      'modelSeeds': [1],
      'sequences': chains,
  }))


class BioEmu2A3mDotPaddingTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.ccd = chemical_components.Ccd()

  def test_encode_rows_skips_dot_padding_parity(self):
    dotted = [
        'A..cdCDEF',
        'Acd..CDEF',
        'Ac.dCDEF',
        '..A....C-EF..',
        '---...--',
        'ab..ACDEF',
        'Acd.-DEF',
        'ACDEFcd..',
    ]
    clean = [
        'AcdCDEF',
        'AcdCDEF',
        'AcdCDEF',
        'AC-EF',
        '-----',
        'abACDEF',
        'Acd-DEF',
        'ACDEFcd',
    ]
    self.assertEqual(bf._encode_rows(dotted), bf._encode_rows(clean))
    # Lowercase insertion counts must survive dots between or adjacent to insertions.
    enc = bf._encode_rows(dotted)
    self.assertEqual(enc[0][1], {1: 2})
    self.assertEqual(enc[1][1], {1: 2})
    self.assertEqual(enc[2][1], {1: 2})
    self.assertEqual(enc[3][1], {})
    self.assertEqual(enc[4][1], {})
    self.assertEqual(enc[5][1], {0: 2})
    self.assertEqual(enc[6][1], {1: 2})
    self.assertEqual(enc[7][1], {})

  def test_monomer_a3m_dot_padding_matches_clean(self):
    a3m_dot = (
        '>q\nA..CDEF\n'
        '>h1\nA..cdCDEF\n'
        '>h2\n..A....C-EF..\n'
        '>h3\n---...--\n'
    )
    a3m_clean = (
        '>q\nACDEF\n'
        '>h1\nAcdCDEF\n'
        '>h2\nAC-EF\n'
        '>h3\n-----\n'
    )
    f_dot, _ = bf.featurise(
        _job([{'protein': {'id': 'A', 'sequence': 'ACDEF', 'unpairedMsa': a3m_dot}}]),
        self.ccd,
    )
    f_clean, _ = bf.featurise(
        _job([{'protein': {'id': 'A', 'sequence': 'ACDEF', 'unpairedMsa': a3m_clean}}]),
        self.ccd,
    )
    for k in ('msa', 'msa_paired', 'deletion_value', 'has_deletion', 'deletion_mean', 'profile', 'msa_mask'):
      np.testing.assert_array_equal(f_dot[k], f_clean[k], err_msg=f'mismatch in {k}')

  def test_heteromer_paired_and_unpaired_dot_padding_matches_clean(self):
    a_paired_dot = '>q\nA..CDEF\n>p1\nA..C-EF\n>allgap\n---...--\n'
    b_paired_dot = '>q\nG.HP\n>p1\nG.a-P\n>allgap\n-.-.\n'
    a_unpaired_dot = '>q\nA..CDEF\n>u1\nAc.dCDEF\n'
    b_unpaired_dot = '>q\nG.HP\n>u1\nG..HP\n'

    a_paired_clean = '>q\nACDEF\n>p1\nAC-EF\n>allgap\n-----\n'
    b_paired_clean = '>q\nGHP\n>p1\nGa-P\n>allgap\n---\n'
    a_unpaired_clean = '>q\nACDEF\n>u1\nAcdCDEF\n'
    b_unpaired_clean = '>q\nGHP\n>u1\nGHP\n'

    f_dot, _ = bf.featurise(
        _job([
            {'protein': {'id': 'A', 'sequence': 'ACDEF',
                         'pairedMsa': a_paired_dot, 'unpairedMsa': a_unpaired_dot}},
            {'protein': {'id': 'B', 'sequence': 'GHP',
                         'pairedMsa': b_paired_dot, 'unpairedMsa': b_unpaired_dot}},
        ]),
        self.ccd,
    )
    f_clean, _ = bf.featurise(
        _job([
            {'protein': {'id': 'A', 'sequence': 'ACDEF',
                         'pairedMsa': a_paired_clean, 'unpairedMsa': a_unpaired_clean}},
            {'protein': {'id': 'B', 'sequence': 'GHP',
                         'pairedMsa': b_paired_clean, 'unpairedMsa': b_unpaired_clean}},
        ]),
        self.ccd,
    )
    # Row count must not include the all-gap/dot paired row or a duplicated query row.
    self.assertEqual(f_dot['msa'].shape[0], 3)
    for k in ('msa', 'msa_paired', 'deletion_value', 'has_deletion', 'deletion_mean', 'profile', 'msa_mask'):
      np.testing.assert_array_equal(f_dot[k], f_clean[k], err_msg=f'mismatch in {k}')

  def test_invalid_characters_still_rejected(self):
    with self.assertRaises(KeyError):
      bf._encode_rows(['A..*DEF'])


if __name__ == '__main__':
  absltest.main()
