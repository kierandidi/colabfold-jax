"""BioEmu2 featurisation and preservation of supplied conditioning."""

import json
import dataclasses
from unittest import mock
import numpy as np

from absl.testing import absltest, parameterized
from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.model.pipeline import bioemu2_features as bf


def _input(sequences, bonds=None):
  j = {'name': 't', 'modelSeeds': [1], 'dialect': 'alphafold3', 'version': 2,
       'sequences': sequences}
  if bonds:
    j['bondedAtomPairs'] = bonds
  return folding_input.Input.from_json(json.dumps(j))


class BioEmu2FeaturesTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.ccd = chemical_components.Ccd()

  def test_deuterium_is_hydrogen(self):
    t = bf.ccd_template(self.ccd, 'DOD')
    self.assertEqual(t.names, ['O'])

  def test_single_heavy_atom_without_reference_coordinates_is_centered(self):
    for missing in ('nan', '?'):
      with self.subTest(missing=missing):
        component = dict(self.ccd['MG'])
        for axis in 'xyz':
          component[f'_chem_comp_atom.pdbx_model_Cartn_{axis}_ideal'] = [missing]
          component.pop(f'_chem_comp_atom.model_Cartn_{axis}', None)
        template = bf.ccd_template({'MG': component}, 'MG')
        np.testing.assert_array_equal(template.coords, np.zeros((1, 3)))
        self.assertEqual(template.names, ['MG'])
        np.testing.assert_array_equal(template.element, [12])

  def test_multiatom_nonfinite_reference_coordinates_are_rejected(self):
    component = dict(self.ccd['ALA'])
    for axis in 'xyz':
      component[f'_chem_comp_atom.pdbx_model_Cartn_{axis}_ideal'] = ['nan'] * len(
          component['_chem_comp_atom.atom_id'])
      component.pop(f'_chem_comp_atom.model_Cartn_{axis}', None)
    with self.assertRaisesRegex(ValueError, 'multiple heavy atoms'):
      bf.ccd_template({'ALA': component}, 'ALA')

  def test_nonfinite_ideal_coordinates_fall_back_to_model_coordinates(self):
    component = dict(self.ccd['ALA'])
    coords = np.arange(3 * len(component['_chem_comp_atom.atom_id'])).reshape(-1, 3)
    for axis, values in zip('xyz', coords.T):
      component[f'_chem_comp_atom.pdbx_model_Cartn_{axis}_ideal'] = ['nan'] * len(values)
      component[f'_chem_comp_atom.model_Cartn_{axis}'] = values.astype(str).tolist()
    kept = coords[[s.upper() not in ('H', 'D') for s in component['_chem_comp_atom.type_symbol']]]
    template = bf.ccd_template({'ALA': component}, 'ALA')
    np.testing.assert_array_equal(template.coords, kept - kept.mean(0))

  def test_glycan_leaving_atoms_per_entity(self):
    # a chitobiose written as two single-NAG chains: one entity, and C's C1
    # donates, so O1 goes from B as well (all_atom_structure's asym_set)
    fi = _input([{'protein': {'id': 'A', 'sequence': 'GSGS', 'unpairedMsa': '>q\nGSGS\n',
                              'pairedMsa': '', 'templates': []}},
                 {'ligand': {'id': 'B', 'ccdCodes': ['NAG']}},
                 {'ligand': {'id': 'C', 'ccdCodes': ['NAG']}}],
                [[['B', 1, 'O4'], ['C', 1, 'C1']]])
    _, keys = bf.featurise(fi, self.ccd)
    names = [(c, a) for c, _, a in keys if c in 'BC']
    self.assertNotIn(('B', 'O1'), names)
    self.assertNotIn(('C', 'O1'), names)
    self.assertIn(('B', 'O4'), names)

  def test_heteromer_unpaired_msa_survives_a_query_only_chain(self):
    a3m = '>query\nAA\n' + ''.join(f'>hit{i}\nAG\n' for i in range(999))
    fi = _input([{'protein': {'id': 'A', 'sequence': 'AA', 'unpairedMsa': a3m,
                              'pairedMsa': '', 'templates': []}},
                 {'protein': {'id': 'C', 'sequence': 'GG', 'unpairedMsa': '',
                              'pairedMsa': '', 'templates': []}}])
    features, _ = bf.featurise(fi, self.ccd)
    msa = features['msa'].argmax(-1)
    self.assertEqual(msa.shape, (1000, 4))
    np.testing.assert_array_equal(msa[1:, :2], np.tile([bf._PROT['A'], bf._PROT['G']], (999, 1)))
    np.testing.assert_array_equal(msa[1:, 2:], bf.GAP)
    self.assertFalse(features['msa_paired'][1:].any())

  def test_heteromer_unpaired_tails_are_not_paired_by_row(self):
    fi = _input([{'protein': {'id': 'A', 'sequence': 'AA', 'unpairedMsa': '>q\nAA\n>a\nAG\n',
                              'pairedMsa': '>q\nAA\n>p\nAV\n', 'templates': []}},
                 {'protein': {'id': 'B', 'sequence': 'GG', 'unpairedMsa': '>q\nGG\n>b\nGL\n',
                              'pairedMsa': '>q\nGG\n>p\nGI\n', 'templates': []}}])
    features, _ = bf.featurise(fi, self.ccd)
    msa = features['msa'].argmax(-1)
    self.assertEqual(msa.shape, (4, 4))
    np.testing.assert_array_equal(msa[1], [bf._PROT[x] for x in 'AVGI'])
    np.testing.assert_array_equal(msa[2], [bf._PROT['A'], bf._PROT['G'], bf.GAP, bf.GAP])
    np.testing.assert_array_equal(msa[3], [bf.GAP, bf.GAP, bf._PROT['G'], bf._PROT['L']])
    self.assertTrue(features['msa_paired'][1].all())
    self.assertFalse(features['msa_paired'][2:].any())

  def test_heteromer_unpaired_rows_share_the_msa_cap(self):
    fi = _input([{'protein': {'id': 'A', 'sequence': 'AA',
                              'unpairedMsa': '>q\nAA\n' + '>a\nAG\n' * 20,
                              'pairedMsa': '', 'templates': []}},
                 {'protein': {'id': 'B', 'sequence': 'GG',
                              'unpairedMsa': '>q\nGG\n' + '>b\nGL\n' * 3,
                              'pairedMsa': '', 'templates': []}}])
    with mock.patch.object(bf, 'MAX_SEQS', 5):
      features, _ = bf.featurise(fi, self.ccd)
    msa = features['msa'].argmax(-1)
    self.assertEqual(msa.shape, (5, 4))
    np.testing.assert_array_equal(msa[1:, 0] != bf.GAP, [True, False, True, False])
    np.testing.assert_array_equal(msa[1:, 2] != bf.GAP, [False, True, False, True])
    self.assertFalse(features['msa_paired'][1:].any())

  @parameterized.named_parameters(
      ('partial_paired', '>q\nAA\n>a\nAV\n', '', 'every protein chain'),
      ('unequal_paired', '>q\nAA\n>a\nAV\n>b\nAL\n', '>q\nGG\n>a\nGI\n', 'equal row counts'),
      ('wrong_paired_query', '>q\nVV\n>a\nAV\n', '>q\nGG\n>a\nGI\n', 'Paired MSA query'),
  )
  def test_invalid_paired_msa_contract_is_refused(self, paired_a, paired_c, message):
    fi = _input([{'protein': {'id': ident, 'sequence': seq, 'unpairedMsa': '',
                              'pairedMsa': paired, 'templates': []}}
                 for ident, seq, paired in [('A', 'AA', paired_a), ('C', 'GG', paired_c)]])
    with self.assertRaisesRegex(ValueError, message):
      bf.featurise(fi, self.ccd)

  @parameterized.named_parameters(('monomer', 1), ('homomer', 2))
  def test_nonheteromer_paired_msa_is_refused(self, chain_count):
    fi = _input([{'protein': {'id': ident, 'sequence': 'AA', 'unpairedMsa': '',
                              'pairedMsa': '>q\nAA\n>a\nAG\n', 'templates': []}}
                 for ident in 'AC'[:chain_count]])
    with self.assertRaisesRegex(ValueError, 'use unpaired MSAs'):
      bf.featurise(fi, self.ccd)

  @parameterized.named_parameters(
      ('paired_gap_rows', 'GG', ('', ''),
       ('>q\nAA\n>a\nAV\n>b\nAL\n', '>q\nGG\n>a\n--\n>b\nGI\n'),
       ['AAGG', 'AV--', 'ALGI'], [1, 0, 1]),
      ('unequal_homomer', 'AA', ('>q\nAA\n>a\nAG\n', ''), ('', ''),
       ['AAAA', 'AG--'], [1, 0]),
      ('distinct_homomer', 'AA', ('>q\nAA\n>a\nAG\n', '>q\nAA\n>a\nAT\n'), ('', ''),
       ['AAAA', 'AG--', '--AT'], [1, 0, 0]),
      ('identical_homomer', 'AA', ('>q\nAA\n>a\nAG\n', '>q\nAA\n>a\nAG\n'), ('', ''),
       ['AAAA', 'AGAG'], [1, 1]),
  )
  def test_msa_rows_preserve_supplied_partners(self, seq_c, unpaired, paired, rows, flags):
    fi = _input([{'protein': {'id': ident, 'sequence': seq, 'unpairedMsa': unpaired[i],
                              'pairedMsa': paired[i], 'templates': []}}
                 for i, (ident, seq) in enumerate([('A', 'AA'), ('C', seq_c)])])
    features, _ = bf.featurise(fi, self.ccd)
    expected = [[bf.GAP if residue == '-' else bf._PROT[residue] for residue in row] for row in rows]
    np.testing.assert_array_equal(features['msa'].argmax(-1), expected)
    np.testing.assert_array_equal(features['msa_paired'], np.repeat(np.array(flags)[:, None], 4, axis=1))

  def test_authored_ids_and_crop_gaps_have_separate_model_positions(self):
    fi = _input([{'protein': {'id': 'A', 'sequence': 'AGA', 'unpairedMsa': '>q\nAGA\n',
                              'pairedMsa': '', 'templates': []}}])
    fi = dataclasses.replace(fi, residue_numbering={'A': (3, 6, 9)},
        model_residue_numbering={'A': (1, 2, 5)},
        bonded_atom_pairs=((('A', 3, 'C'), ('A', 6, 'N')),))
    features, keys, topology = bf.featurise(fi, self.ccd, return_topology=True)
    np.testing.assert_array_equal(features['residue_index'], [0, 1, 4])
    self.assertEqual({key[1] for key in keys}, {3, 6, 9})
    self.assertEqual(features['token_bonds'][0, 1, 0], 1)
    self.assertEqual(features['token_bonds'][1, 2, 0], 0)
    from alphafold3.model.pipeline.bioemu2_steering import Graph
    bonds = set(Graph(topology, self.ccd).bonds)
    edge = lambda a, b: tuple(sorted((keys.index(a), keys.index(b))))
    self.assertIn(edge(('A', 3, 'C'), ('A', 6, 'N')), bonds)
    self.assertNotIn(edge(('A', 6, 'C'), ('A', 9, 'N')), bonds)


if __name__ == '__main__':
  absltest.main()
