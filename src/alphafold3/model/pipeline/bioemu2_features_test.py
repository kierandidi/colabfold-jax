"""BioEmu2 featurisation corner cases, each fixed against the stock vendor."""

import dataclasses
import json

import numpy as np
import pytest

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

  def test_heteromer_unpaired_msa_preserved_without_paired_msa(self):
    # Matches stock bioemu2 get_msa() for heteromers with 0 paired hits (e.g. 2w3o_msa):
    # chain A has deep unpaired MSA, chain B is a short peptide with 0 unpaired hits, pairedMsa="".
    msa_a = '>q\nACDEF\n>h1\nACDEG\n>h2\nACDEH\n>h3\nACDEI\n>h4\nACDEK\n'
    fi = _input([
        {'protein': {'id': 'A', 'sequence': 'ACDEF', 'unpairedMsa': msa_a,
                     'pairedMsa': '', 'templates': []}},
        {'protein': {'id': 'B', 'sequence': 'GHP', 'unpairedMsa': '',
                     'pairedMsa': '', 'templates': []}},
    ])
    features, _ = bf.featurise(fi, self.ccd)
    self.assertEqual(features['msa'].shape, (5, 8, bf.NUM_TOKENS))
    np.testing.assert_array_equal(features['msa_paired'][0], np.ones(8, np.int64))
    np.testing.assert_array_equal(features['msa_paired'][1:], np.zeros((4, 8), np.int64))
    # Chain B (tokens 5..7) is GAP in unpaired rows 1..4; chain A retains all 4 hits.
    self.assertTrue(np.all(features['msa'][1:, 5:, bf.GAP] == 1))
    self.assertTrue(np.all(features['msa'][1:, :5, bf.GAP] == 0))

  def test_physicality_respects_model_residue_gaps(self):
    from alphafold3.model.pipeline import bioemu2_physicality as bp
    from alphafold3.model.pipeline.bioemu2_steering import Graph
    fi = _input([{'protein': {'id': 'A', 'sequence': 'GGG', 'unpairedMsa': '>q\nGGG\n',
                              'pairedMsa': '', 'templates': []}}])
    fi = dataclasses.replace(fi, residue_numbering={'A': (1, 2, 10)},
                             model_residue_numbering={'A': (1, 2, 10)})
    _, keys, topology = bf.featurise(fi, self.ccd, return_topology=True)
    bonds = Graph(topology, self.ccd).bonds
    # Build valid peptide geometry for res 1-2, and place res 10 far away across the gap.
    coords = np.zeros((len(keys), 3), np.float32)
    res_coords = {
        1: {'N': [0.0, 0.0, 0.0], 'CA': [1.45, 0.0, 0.0], 'C': [2.80, 0.50, 0.0], 'O': [3.00, 1.70, 0.0]},
        2: {'N': [3.85, -0.10, 0.0], 'CA': [5.20, 0.30, 0.0], 'C': [6.60, 0.0, 0.0], 'O': [7.00, 1.20, 0.0]},
        10: {'N': [25.0, 0.0, 0.0], 'CA': [26.45, 0.0, 0.0], 'C': [27.80, 0.50, 0.0], 'O': [28.00, 1.70, 0.0]},
    }
    for i, (_, r, name) in enumerate(keys):
      coords[i] = res_coords[r][name]
    ok, reasons, stats = bp.check(topology, bonds, self.ccd, coords[None], mode='no_violations')
    self.assertEqual(int(stats['bonds_mismatch'][0]), 0)
    self.assertEqual(int(stats['bad_bonds_backbone'][0]), 0)
    self.assertTrue(bool(ok[0]), (reasons, stats))

  def test_branched_leaving_atom_uses_authored_residue_numbering(self):
    fi = _input([{'ligand': {'id': 'B', 'ccdCodes': ['NAG', 'NAG']}}])
    fi = dataclasses.replace(
        fi,
        residue_numbering={'B': (10, 20)},
        bonded_atom_pairs=((('B', 10, 'C1'), ('B', 20, 'O4')),),
    )
    _, keys = bf.featurise(fi, self.ccd)
    res10_atoms = {name for c, r, name in keys if c == 'B' and r == 10}
    res20_atoms = {name for c, r, name in keys if c == 'B' and r == 20}
    self.assertNotIn('O1', res10_atoms)
    self.assertIn('O1', res20_atoms)


if __name__ == '__main__':
  absltest.main()


@pytest.mark.parametrize('kind,modified', [('protein', False), ('protein', True), ('rna', False), ('dna', False)])
@pytest.mark.parametrize('topology', [False, True])
def test_backbone_projection_preserves_chemical_topology(kind, modified, topology):
  payload = {'id': 'A', 'sequence': 'SA' if kind == 'protein' else 'AC'}
  if kind == 'protein':
    payload.update(unpairedMsa='', pairedMsa='', templates=[])
    if modified:
      payload['modifications'] = [{'ptmType': 'SEP', 'ptmPosition': 1}]
  atoms = ('C', 'N') if kind == 'protein' else ("O3'", 'P')
  pair = (('A', 1, atoms[0]), ('A', 2, atoms[1]))
  inp = dataclasses.replace(_input([{kind: payload}], [pair]),
      bonded_atom_types=('covale',), bonded_atom_orders=('sing',), bonds_are_topology=topology)
  before = inp.to_json()
  features, keys, chemical = bf.featurise(inp, chemical_components.Ccd(), return_topology=True)
  left, right = (int(features['token_idx_at_atom'][keys.index(atom)]) for atom in pair)
  assert bool(features['token_bonds'][left, right, 0]) == (not topology or modified)
  assert bool(features['token_bonds'][right, left, 0]) == (not topology or modified)
  assert (keys.index(pair[0]), keys.index(pair[1])) in set(map(tuple, chemical['bond_index'].T))
  assert inp.to_json() == before
