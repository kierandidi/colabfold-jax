"""AF2's protein-only refusal holds on the path run_alphafold.py takes (a batch)."""

import dataclasses
import json
import numpy as np

from absl.testing import absltest
from absl.testing import parameterized
from alphafold3.af2 import features as af2_features
from alphafold3.af2.common import residue_constants as rc
from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.data import featurisation
from alphafold3.model import feat_batch

_SEQ = 'GSWKELAAKLAKEAAEKGDPEVAKRALE'


def _protein(chain_id, **kw):
  return {'protein': {'id': chain_id, 'sequence': _SEQ, 'modifications': [],
                      'unpairedMsa': '', 'pairedMsa': '', 'templates': [], **kw}}


def _batch(*sequences, buckets=None):
  fold_input = folding_input.Input.from_json(json.dumps({
      'name': 'af2_scope', 'modelSeeds': [1], 'dialect': 'alphafold3',
      'version': 3, 'sequences': list(sequences)}))
  data = featurisation.featurise_input(
      fold_input, ccd=chemical_components.Ccd(), buckets=buckets)[0]
  return feat_batch.Batch.from_data_dict(data)


class FromAf3BatchScopeTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('linear', ('A',), None, None, (('A', 1, 2), ('A', 2, 3))),
      ('multichain', ('A', 'B'), None, None,
       (('A', 1, 2), ('A', 2, 3), ('B', 1, 2), ('B', 2, 3))),
      ('authored_labels', ('A',), {'A': (3, 6, 9)}, {'A': (1, 2, 3)},
       (('A', 3, 6), ('A', 6, 9))),
      ('model_gap', ('A',), {'A': (3, 6, 9)}, {'A': (1, 2, 5)}, (('A', 3, 6),)),
      ('default_gap', ('A',), {'A': (1, 2, 5)}, None, (('A', 1, 2),)),
  )
  def test_output_keeps_peptide_links_and_true_crop_gaps(
      self, chains, residue_numbering, model_residue_numbering, links):
    from alphafold3.af2 import output as af2_output
    from alphafold3.common import output_cif
    from alphafold3.structure import mmcif
    pairs = tuple(((chain, left, 'C'), (chain, right, 'N'))
                  for chain, left, right in links)
    fi = folding_input.Input(name='peptide_links', rng_seeds=(1,), chains=[
        folding_input.ProteinChain(id=chain, sequence='AGA', ptms=(),
            unpaired_msa='', paired_msa='', templates=()) for chain in chains],
        residue_numbering=residue_numbering, model_residue_numbering=model_residue_numbering)
    data = featurisation.featurise_input(fi, ccd=chemical_components.Ccd(), buckets=(64,))[0]
    output = af2_output.predicted_structure(
        {'structure_module': {
            'final_atom_positions': np.zeros((3 * len(chains), 37, 3), np.float32),
            'final_atom_mask': rc.STANDARD_ATOM_MASK[
                [rc.restype_order[aa] for aa in 'AGA' * len(chains)]]}},
        feat_batch.Batch.from_data_dict(data), model_residue_index=data.get('model_residue_index'))
    self.assertNotIn('OXT', output.atom_name)
    self.assertEqual(tuple(tuple((atom['chain_id'], atom['res_id'], atom['atom_name'])
                                for atom in (bond.from_atom, bond.dest_atom))
                           for bond in output.iter_bonds()), pairs)
    written = mmcif.from_string(output_cif.finalize_prediction_cif(
        output.unstack()[0].to_mmcif(), fi))
    for partner in (1, 2):
      for field, index in (('label_asym_id', 0), ('label_seq_id', 1), ('label_atom_id', 2)):
        self.assertEqual(list(written[f'_struct_conn.ptnr{partner}_{field}']),
                         [str(pair[partner - 1][index]) for pair in pairs])
    self.assertEqual(list(written['_struct_conn.conn_type_id']), ['covale'] * len(pairs))
    self.assertEqual(list(written['_struct_conn.pdbx_value_order']), ['?'] * len(pairs))

  @parameterized.parameters(False, True)
  def test_output_omits_masked_atoms_and_their_bonds(self, different_model_labels):
    from alphafold3.af2 import output as af2_output
    batch = _batch(_protein('A', sequence='AS'), buckets=(64,))
    if different_model_labels:
      batch = dataclasses.replace(batch, token_features=dataclasses.replace(
          batch.token_features, residue_index=batch.token_features.residue_index + 100))
    atom37 = np.ones((2, 37, 3), np.float32)
    atom37[0, rc.atom_order['CA']] = 0  # A real atom may be at the origin.
    mask = rc.STANDARD_ATOM_MASK[[rc.restype_order[aa] for aa in 'AS']].copy()
    mask[0, rc.atom_order['C']] = 0  # Masked atoms may have nonzero slots.
    predicted = af2_output.predicted_structure({
        'structure_module': {'final_atom_positions': atom37, 'final_atom_mask': mask},
        'plddt': np.array([80, 90], np.float32)}, batch)
    identities = list(zip(predicted.res_id, predicted.atom_name, strict=True))
    self.assertNotIn((1, 'C'), identities)
    self.assertNotIn((2, 'OXT'), identities)
    self.assertIn((1, 'CA'), identities)
    self.assertEmpty(tuple(predicted.iter_bonds()))
    for index, (residue, atom) in enumerate(identities):
      np.testing.assert_array_equal(
          predicted.coords[0, index], atom37[residue - 1, rc.atom_order[atom]])
      self.assertEqual(predicted.atom_b_factor[0, index], 80 if residue == 1 else 90)
      self.assertEqual(predicted.atom_occupancy[0, index], 1)

  def test_protein_is_featurised(self):
    inputs, seq = af2_features.from_af3_batch(_batch(_protein('A'), _protein('B')))
    self.assertEqual(seq, _SEQ * 2)
    self.assertLen(inputs['residue_index'], 2 * len(_SEQ))

  def test_non_protein_chain_is_refused(self):
    for other in ({'rna': {'id': 'B', 'sequence': 'GCGGAU', 'unpairedMsa': ''}},
                  {'dna': {'id': 'B', 'sequence': 'GCGATC'}},
                  {'ligand': {'id': 'B', 'ccdCodes': ['ATP']}}):
      with self.subTest(next(iter(other))):
        with self.assertRaisesRegex(ValueError, 'protein-only'):
          af2_features.from_af3_batch(_batch(_protein('A'), other))

  def test_modified_residue_is_refused(self):
    batch = _batch(_protein('A', modifications=[{'ptmType': 'SEP', 'ptmPosition': 3}]))
    with self.assertRaisesRegex(ValueError, 'modified residue'):
      af2_features.from_af3_batch(batch)

  @parameterized.named_parameters(
      ('topology_linear_authored', True, ((('A', 3, 'C'), ('A', 6, 'N')),),
       ('covale',), ('sing',), {'A': (3, 6, 9)}, {'A': (1, 2, 3)}, True),
      ('topology_reversed_endpoints', True, ((('A', 6, 'N'), ('A', 3, 'C')),),
       ('covale',), ('sing',), {'A': (3, 6, 9)}, {'A': (1, 2, 3)}, True),
      ('non_topology_rejects_peptide', False, ((('A', 1, 'C'), ('A', 2, 'N')),),
       ('covale',), ('sing',), None, None, False),
      ('topology_model_gap_rejected', True, ((('A', 6, 'C'), ('A', 9, 'N')),),
       ('covale',), ('sing',), {'A': (3, 6, 9)}, {'A': (1, 2, 5)}, False),
      ('topology_double_order_rejected', True, ((('A', 1, 'C'), ('A', 2, 'N')),),
       ('covale',), ('doub',), None, None, False),
      ('topology_disulfide_rejected', True, ((('A', 1, 'SG'), ('A', 3, 'SG')),),
       ('covale',), ('sing',), None, None, False),
      ('topology_cycle_rejected', True, ((('A', 3, 'C'), ('A', 1, 'N')),),
       ('covale',), ('sing',), None, None, False),
  )
  def test_topology_bonds_policy(
      self, bonds_are_topology, pairs, types, orders, numbering, model_num, accepted):
    fi = folding_input.Input(
        name='af2_topology_bonds',
        rng_seeds=(1,),
        chains=[folding_input.ProteinChain(
            id='A', sequence='ACA', ptms=(),
            unpaired_msa='', paired_msa='', templates=())],
        bonded_atom_pairs=pairs,
        bonded_atom_types=types,
        bonded_atom_orders=orders,
        bonds_are_topology=bonds_are_topology,
        residue_numbering=numbering,
        model_residue_numbering=model_num,
    )
    if accepted:
      chains = af2_features.protein_chains(fi)
      self.assertLen(chains, 1)
    else:
      with self.assertRaisesRegex(ValueError, 'bonded atom pair'):
        af2_features.protein_chains(fi)


if __name__ == '__main__':
  absltest.main()
