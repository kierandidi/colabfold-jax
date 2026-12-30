# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0. To view a copy of
# this license, visit https://creativecommons.org/licenses/by-nc-sa/4.0/

"""Tests for ccd_fetch.codes_for_input."""

from types import SimpleNamespace
from absl.testing import absltest
from alphafold3.common import folding_input
from alphafold3.constants import ccd_fetch


class CcdFetchTest(absltest.TestCase):

  def test_codes_for_input_collects_all_folding_input_chain_types(self):
    fold_in = folding_input.Input(
        name='ccd_fetch_test',
        chains=[
            folding_input.ProteinChain(
                id='A',
                sequence='MKTAY',
                ptms=[('SEP', 2), ('TPO', 3)],
                unpaired_msa='',
                paired_msa='',
                templates=[],
            ),
            folding_input.RnaChain(
                id='B',
                sequence='ACGU',
                modifications=[('PSU', 4)],
                unpaired_msa='',
            ),
            folding_input.DnaChain(
                id='C',
                sequence='ACGT',
                modifications=[('5CM', 2)],
            ),
            folding_input.Ligand(
                id='D',
                ccd_ids=['ATP', 'MG', 'NAG'],
            ),
            folding_input.Ligand(
                id='E',
                smiles='CCO',
            ),
        ],
        rng_seeds=[1],
    )
    codes = ccd_fetch.codes_for_input(fold_in, extra=('ccd_zn', ' hem '))
    self.assertIsInstance(codes, list)
    self.assertEqual(codes, sorted(set(codes)))
    self.assertEqual(
        set(codes) - set(ccd_fetch._STANDARD),
        {'ATP', 'MG', 'NAG', 'SEP', 'TPO', 'PSU', '5CM', 'ZN', 'HEM'},
    )

  def test_codes_for_input_normalizes_duck_typed_and_edge_inputs(self):
    duck_input = SimpleNamespace(
        chains=[
            SimpleNamespace(
                ccd_ids=('ccd_atp', 'CCD_MG', 'CCD_', 'ccd_', '  ', '', None),
                ccd_codes=(' ccd_nad ', 'FAD'),
                ptms=[
                    ('ccd_sep', 2),
                    SimpleNamespace(ptm_type='CCD_TPO'),
                    SimpleNamespace(ptm_type='CCD_'),
                    ('', 1),
                    (None, 2),
                ],
                modifications=[
                    ('ccd_psu', 1),
                    SimpleNamespace(modification_type='ccd_5cm'),
                    SimpleNamespace(modification_type='   '),
                ],
            )
        ]
    )
    codes = ccd_fetch.codes_for_input(
        duck_input, extra=('ccd_hem', 'CCD_', 'ccd_', '  ', '', None, 123)
    )
    self.assertEqual(codes, sorted(set(codes)))
    self.assertNotIn('', codes)
    self.assertEqual(
        set(codes) - set(ccd_fetch._STANDARD),
        {'ATP', 'MG', 'NAD', 'FAD', 'SEP', 'TPO', 'PSU', '5CM', 'HEM', '123'},
    )

  def test_codes_for_input_handles_none_inputs(self):
    expected = sorted(set(ccd_fetch._STANDARD))
    self.assertEqual(ccd_fetch.codes_for_input(None, extra=None), expected)
    self.assertEqual(
        ccd_fetch.codes_for_input(SimpleNamespace(chains=None), extra=None),
        expected,
    )


if __name__ == '__main__':
  absltest.main()
