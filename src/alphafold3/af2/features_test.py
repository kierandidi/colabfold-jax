"""AF2's protein-only refusal holds on the path run_alphafold.py takes (a batch)."""

import json
import numpy as np

from absl.testing import absltest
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


class FromAf3BatchScopeTest(absltest.TestCase):

  def test_numbered_output_keeps_peptide_links_and_true_crop_gaps(self):
    from alphafold3.af2 import output as af2_output
    fi = folding_input.Input(name='numbered', rng_seeds=(1,), chains=[
        folding_input.ProteinChain(id='A', sequence='AGA', ptms=(),
            unpaired_msa='', paired_msa='', templates=())],
        residue_numbering={'A': (3, 6, 9)}, model_residue_numbering={'A': (1, 2, 5)})
    data = featurisation.featurise_input(fi, ccd=chemical_components.Ccd(), buckets=(64,))[0]
    output = af2_output.predicted_structure(
        {'structure_module': {'final_atom_positions': np.zeros((3, 37, 3), np.float32)}},
        feat_batch.Batch.from_data_dict(data), model_residue_index=data['model_residue_index'])
    bonds = list(output.iter_bonds())
    self.assertLen(bonds, 1)
    self.assertEqual((bonds[0].from_atom['res_id'], bonds[0].dest_atom['res_id']), (3, 6))
    self.assertEqual((bonds[0].from_atom['atom_name'], bonds[0].dest_atom['atom_name']), ('C', 'N'))
    from alphafold3.structure import mmcif
    written = mmcif.from_string(output.unstack()[0].to_mmcif())
    self.assertEqual(list(written['_struct_conn.ptnr1_label_seq_id']), ['3'])
    self.assertEqual(list(written['_struct_conn.ptnr2_label_seq_id']), ['6'])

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
