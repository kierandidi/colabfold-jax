"""AF2's protein-only refusal holds on the path run_alphafold.py takes (a batch)."""

import json

import numpy as np

from absl.testing import absltest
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


class FromAf3BatchScopeTest(absltest.TestCase):

  def test_output_omits_masked_atoms_and_their_bonds(self):
    from alphafold3.af2 import output as af2_output
    batch = _batch(_protein('A', sequence='AS'), buckets=(64,))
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


if __name__ == '__main__':
  absltest.main()
