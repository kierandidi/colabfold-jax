"""Regression tests for rf3_link_chemistry."""

from absl.testing import absltest
from alphafold3.model.pipeline import rf3_link_chemistry as lc


class Rf3LinkChemistryTest(absltest.TestCase):

  def test_default_valence_recognizes_uppercase_chlorine_and_bromine(self):
    for raw_sym, upper_sym in (('Cl', 'CL'), ('Br', 'BR')):
      with self.subTest(element=upper_sym):
        self.assertEqual(lc._DEFAULT_VALENCE.get(upper_sym), 1)
        entry = {
            '_chem_comp_atom.atom_id': ['C1', 'X1', 'C2'],
            '_chem_comp_atom.type_symbol': ['C', raw_sym, 'C'],
            '_chem_comp_bond.atom_id_1': ['C1', 'X1'],
            '_chem_comp_bond.atom_id_2': ['X1', 'C2'],
            '_chem_comp_bond.value_order': ['SING', 'SING'],
        }
        res = lc.residue_from_ccd('HAL', entry, finite=True)
        g = lc._Graph([res], [])
        self.assertFalse(g.overvalent(1, [1, 1, 1]))
        self.assertTrue(g.overvalent(1, g.degrees()))


if __name__ == '__main__':
  absltest.main()
