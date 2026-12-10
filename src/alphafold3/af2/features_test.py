"""AF2's protein-only refusal holds on the path run_alphafold.py takes (a batch)."""

import json
import numpy as np

from absl.testing import absltest
from absl.testing import parameterized
from alphafold3.af2 import features as af2_features
from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.data import featurisation
from alphafold3.model import feat_batch

_SEQ = 'GSWKELAAKLAKEAAEKGDPEVAKRALE'


def _protein(chain_id, **kw):
  return {'protein': {'id': chain_id, 'sequence': _SEQ, 'modifications': [],
                      'unpairedMsa': '', 'pairedMsa': '', 'templates': [], **kw}}


def _batch(*sequences):
  fold_input = folding_input.Input.from_json(json.dumps({
      'name': 'af2_scope', 'modelSeeds': [1], 'dialect': 'alphafold3',
      'version': 3, 'sequences': list(sequences)}))
  data = featurisation.featurise_input(
      fold_input, ccd=chemical_components.Ccd(), buckets=None)[0]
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
        {'structure_module': {'final_atom_positions': np.zeros((3 * len(chains), 37, 3), np.float32)}},
        feat_batch.Batch.from_data_dict(data), model_residue_index=data.get('model_residue_index'))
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


if __name__ == '__main__':
  absltest.main()
