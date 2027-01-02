# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the
# License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from absl.testing import absltest
from alphafold3.model.scoring import chirality
import rdkit.Chem as rd_chem


def _mol_with_named_atoms(
    smiles: str, name_overrides: dict[int, str] | None = None
) -> rd_chem.Mol:
  mol = rd_chem.MolFromSmiles(smiles)
  assert mol is not None
  counts: dict[str, int] = {}
  for atom in mol.GetAtoms():
    idx = atom.GetIdx()
    if name_overrides and idx in name_overrides:
      atom.SetProp('atom_name', name_overrides[idx])
    else:
      sym = atom.GetSymbol().upper()
      counts[sym] = counts.get(sym, 0) + 1
      atom.SetProp('atom_name', f'{sym}{counts[sym]}')
  return mol


class ChiralityTest(absltest.TestCase):

  def test_find_chiral_centres_filters_by_element_not_atom_name_prefix(self):
    # Silicon and selenium atom names start with 'S', but neither Si nor Se is in
    # _CHIRAL_ELEMENTS ({'C', 'S'}).
    si_r = _mol_with_named_atoms('C[Si@](F)(Cl)Br')
    si_s = _mol_with_named_atoms('C[Si@@](F)(Cl)Br')
    self.assertEmpty(chirality._find_chiral_centres(si_r))
    self.assertTrue(chirality._chiral_match(si_r, si_s))

    se_r = _mol_with_named_atoms('C[Se@](=O)CC')
    self.assertEmpty(chirality._find_chiral_centres(se_r))

    # A true carbon stereocenter whose atom name does not start with 'C' must
    # still be detected.
    c_r = _mol_with_named_atoms('C[C@H](F)Cl', name_overrides={1: 'X1'})
    c_s = _mol_with_named_atoms('C[C@@H](F)Cl', name_overrides={1: 'X1'})
    self.assertEqual(chirality._find_chiral_centres(c_r), {'X1': 'R'})
    self.assertFalse(chirality._chiral_match(c_r, c_s))

    # Standard chiral sulfur is still detected.
    s_r = _mol_with_named_atoms('C[S@](=O)CC')
    self.assertEqual(chirality._find_chiral_centres(s_r), {'S1': 'R'})


if __name__ == '__main__':
  absltest.main()
