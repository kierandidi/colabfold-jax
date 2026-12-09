"""BioEmu2 featurisation corner cases, each fixed against the stock vendor."""

import json
import dataclasses
import numpy as np

from absl.testing import absltest
from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.model.pipeline import bioemu2_features as bf


def _input(sequences, bonds=None):
  j = {'name': 't', 'modelSeeds': [1], 'dialect': 'alphafold3', 'version': 2,
       'sequences': sequences}
  if bonds:
    j['bondedAtomPairs'] = bonds
  return folding_input.Input.from_json(json.dumps(j))


class BioEmu2FeaturesTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.ccd = chemical_components.Ccd()

  def test_deuterium_is_hydrogen(self):
    t = bf.ccd_template(self.ccd, 'DOD')
    self.assertEqual(t.names, ['O'])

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
