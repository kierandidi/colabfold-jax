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


def _extended_backbone(n, shift):
  """An ideal, fully extended glycine backbone of `n` residues, {atom: xyz} each."""
  def place(a, b, c, length, angle, torsion):
    t, x = np.radians(angle), np.radians(torsion)
    bc = (c - b) / np.linalg.norm(c - b)
    nv = np.cross(b - a, bc)
    nv /= np.linalg.norm(nv)
    m = np.cross(nv, bc)
    d = (-length * np.cos(t), length * np.sin(t) * np.cos(x), length * np.sin(t) * np.sin(x))
    return c + d[0] * bc + d[1] * m + d[2] * nv
  t = np.radians(111.2)
  N, CA = np.array([0.0, shift, 0.0]), np.array([1.458, shift, 0.0])
  C = np.array([1.458 - 1.525 * np.cos(t), shift + 1.525 * np.sin(t), 0.0])
  out = []
  for _ in range(n):
    out.append({'N': N, 'CA': CA, 'C': C, 'O': place(N, CA, C, 1.231, 120.5, 0)})
    nxt = place(N, CA, C, 1.329, 116.2, 180)
    nxt_ca = place(CA, C, nxt, 1.458, 121.7, 180)
    C, N, CA = place(C, nxt, nxt_ca, 1.525, 111.2, 180), nxt, nxt_ca
  return out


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

  def test_crop_gaps_physicality(self):
    # colabfold-cpp's featurise/bioemu2_crop_test.cpp: an 11-residue crop of a
    # 19-residue glycine chain (model positions 2-5, 10-13, 17-19) and a whole
    # 5-residue one, on an ideal extended backbone laid out at the WHOLE chain's
    # positions, so a link inferred across a gap is a C-N of 14-19 A.
    from alphafold3.model.pipeline import bioemu2_physicality as ph
    from alphafold3.model.pipeline.bioemu2_steering import Graph
    kept = (2, 3, 4, 5, 10, 11, 12, 13, 17, 18, 19)
    chains = {'A': _extended_backbone(19, 0.0), 'B': _extended_backbone(5, 30.0)}
    for cropped in (False, True):
      fi = _input([{'protein': {'id': 'A', 'sequence': 'G' * 11, 'unpairedMsa': '',
                                'pairedMsa': '', 'templates': []}},
                   {'protein': {'id': 'B', 'sequence': 'G' * 5, 'unpairedMsa': '',
                                'pairedMsa': '', 'templates': []}}])
      if cropped:
        fi = dataclasses.replace(fi, residue_numbering={'A': tuple(range(1, 12))},
                                 model_residue_numbering={'A': kept})
      _, keys, topology = bf.featurise(fi, self.ccd, return_topology=True)
      bonds = Graph(topology, self.ccd).bonds
      peptides = sum(1 for a, b in bonds if topology['residue_idx'][a] != topology['residue_idx'][b])
      self.assertEqual(peptides, 12 if cropped else 14)
      coords = np.array([[chains[c][(kept[r - 1] if c == 'A' else r) - 1][n] for c, r, n in keys]])
      ok, _, stats = ph.check(topology, bonds, self.ccd, coords, 'no_violations')
      self.assertEqual(int(stats['bad_bonds_backbone'][0]), 0 if cropped else 2)
      self.assertEqual(int(stats['bonds_mismatch'][0]), 0)
      self.assertEqual(bool(ok[0]), cropped)
      if cropped:
        # a link across a gap is an unexpected bond, and a lost real one a missing bond
        c5, n10 = keys.index(('A', 4, 'C')), keys.index(('A', 5, 'N'))
        p = ph._Protein(topology, bonds + [(c5, n10)], self.ccd)
        self.assertEqual(ph._check_topology(p, set())['bonds_mismatch'], 1)
        lost = [b for b in bonds if b != (keys.index(('A', 1, 'C')), keys.index(('A', 2, 'N')))]
        p = ph._Protein(topology, lost, self.ccd)
        self.assertEqual(ph._check_topology(p, set())['bonds_mismatch'], 1)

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

  def test_bioemu2_af3_output_layout_keeps_non_donor_glycan_o1(self):
    from alphafold3.model import feat_batch, model_registry
    from alphafold3.model.pipeline import pipeline as af3_pipeline

    opts = model_registry.featurise_kwargs(model_registry.get('bioemu2'))
    self.assertFalse(opts['drop_ligand_leaving_atoms'])
    fi = _input([
        {'protein': {'id': 'A', 'sequence': 'GSGS', 'unpairedMsa': '>q\nGSGS\n',
                     'pairedMsa': '', 'templates': []}},
        {'ligand': {'id': 'H', 'ccdCodes': ['GLC']}},
    ])
    _, keys = bf.featurise(fi, self.ccd)
    self.assertIn(('H', 1, 'O1'), keys)
    cfg = af3_pipeline.WholePdbPipeline.Config(
        drop_ligand_leaving_atoms=opts['drop_ligand_leaving_atoms'],
    )
    out = af3_pipeline.WholePdbPipeline(config=cfg).process_item(
        fold_input=fi,
        ccd=self.ccd,
        random_state=np.random.RandomState(0),
        random_seed=0,
    )
    s = feat_batch.Batch.from_data_dict(out).convert_model_output.empty_output_struc
    af3_keys = set(zip(s.chain_id.tolist(), s.res_id.astype(int).tolist(), s.atom_name.tolist()))
    self.assertEqual(set(keys) - af3_keys, set())

  def test_aliased_monatomic_ion_shares_entity_with_free_copy(self):
    def ion_cif(code: str, charge: int) -> str:
      return '\n'.join([
          f'data_{code}',
          f'_chem_comp.id {code}',
          f"_chem_comp.name '{code}'",
          "_chem_comp.type 'NON-POLYMER'",
          '_chem_comp.mon_nstd_parent_comp_id ?',
          '_chem_comp.formula Ca',
          '_chem_comp.formula_weight 40.078',
          '_chem_comp.pdbx_synonyms ?',
          'loop_',
          '_chem_comp_atom.comp_id',
          '_chem_comp_atom.atom_id',
          '_chem_comp_atom.type_symbol',
          '_chem_comp_atom.charge',
          '_chem_comp_atom.pdbx_leaving_atom_flag',
          '_chem_comp_atom.pdbx_model_Cartn_x_ideal',
          '_chem_comp_atom.pdbx_model_Cartn_y_ideal',
          '_chem_comp_atom.pdbx_model_Cartn_z_ideal',
          f'{code} CA CA {charge} N 0.0 0.0 0.0',
      ])

    user_ccd = ion_cif('L:0', 2) + '\n' + ion_cif('L:1', 1) + '\n'
    fi = _input([
        {'protein': {'id': 'A', 'sequence': 'GGG', 'unpairedMsa': '>q\nGGG\n',
                     'pairedMsa': '', 'templates': []}},
        {'ligand': {'id': 'E', 'ccdCodes': ['L:0']}},
        {'ligand': {'id': 'F', 'ccdCodes': ['CA']}},
        {'ligand': {'id': 'G', 'ccdCodes': ['L:1']}},
    ])
    fi = dataclasses.replace(
        fi,
        user_ccd=user_ccd,
        residue_type_aliases=(('L:0', 'CA'), ('L:1', 'CA')),
    )
    ccd = chemical_components.Ccd(user_ccd=user_ccd)
    feats, keys = bf.featurise(fi, ccd)
    e_tok = feats['token_idx_at_atom'][keys.index(('E', 1, 'CA'))]
    f_tok = feats['token_idx_at_atom'][keys.index(('F', 1, 'CA'))]
    g_tok = feats['token_idx_at_atom'][keys.index(('G', 1, 'CA'))]
    # Identical monatomic ion alias L:0 merges with free CA into one entity.
    self.assertEqual(int(feats['entity_id'][e_tok]), int(feats['entity_id'][f_tok]))
    np.testing.assert_array_equal(feats['sym_id'][[e_tok, f_tok]], [0, 1])
    # Charge-mismatched alias L:1 stays a distinct entity.
    self.assertNotEqual(int(feats['entity_id'][g_tok]), int(feats['entity_id'][f_tok]))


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
