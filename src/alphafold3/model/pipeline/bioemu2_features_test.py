"""BioEmu2 featurisation corner cases, each fixed against the stock vendor."""

import json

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


if __name__ == '__main__':
  absltest.main()
