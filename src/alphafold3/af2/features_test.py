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

  def test_featurise_input_uses_model_residue_index_and_keeps_author_numbering(self):
    inp = folding_input.Input(
        name='crop',
        rng_seeds=[1],
        chains=[folding_input.ProteinChain(
            id='A', sequence=_SEQ[:6], ptms=(),
            unpaired_msa='', paired_msa='', templates=())],
        residue_numbering={'A': (102, 103, 104, 108, 109, 110)},
        model_residue_numbering={'A': (1, 2, 3, 7, 8, 9)},
    )
    inputs, seq, output = af2_features.featurise_input(inp, num_templates=1)
    self.assertEqual(seq, _SEQ[:6])
    np.testing.assert_array_equal(inputs['residue_index'], [1, 2, 3, 7, 8, 9])
    np.testing.assert_array_equal(
        output.token_features.residue_index[:6], [102, 103, 104, 108, 109, 110])


class CyclicOffsetTest(absltest.TestCase):
  """AF2's cyclic chain: ColabDesign's add_cyclic_offset, through the batch."""

  @staticmethod
  def _colabdesign(L):
    # colabdesign/af/prep.py add_cyclic_offset(bug_fix=True), verbatim
    i = np.arange(L)
    ij = np.stack([i, i + L], -1)
    offset = i[:, None] - i[None, :]
    c_offset = np.abs(ij[:, None, :, None] - ij[None, :, None, :]).min((2, 3))
    a = c_offset < np.abs(offset)
    c_offset[a] = -c_offset[a]
    return c_offset * np.sign(offset)

  def test_formula_is_colabdesigns(self):
    for L in (2, 5, 6, 13, 14, 29, 64, 65):
      np.testing.assert_array_equal(
          af2_features.cyclic_offset(np.arange(L) + 1, np.full(L, L)),
          self._colabdesign(L))

  def test_only_the_cyclic_block_wraps(self):
    from alphafold3.model.pipeline import model_features
    batch_dict = featurisation.featurise_input(
        folding_input.Input.from_json(json.dumps({
            'name': 'af2_cyclic', 'modelSeeds': [1], 'dialect': 'alphafold3',
            'version': 3, 'sequences': [_protein('A'), _protein('B')]})),
        ccd=chemical_components.Ccd(), buckets=None)[0]
    plain, _ = af2_features.from_af3_batch(
        feat_batch.Batch.from_data_dict(dict(batch_dict)))
    self.assertNotIn('offset', plain)   # no ring, the graph it always had
    model_features.cyclic_period(batch_dict, {1: len(_SEQ)})
    inputs, _ = af2_features.from_af3_batch(
        feat_batch.Batch.from_data_dict(batch_dict))
    L = len(_SEQ)
    off = inputs['offset']
    np.testing.assert_array_equal(off[:L, :L], self._colabdesign(L))
    ri = inputs['residue_index']
    np.testing.assert_array_equal(off[L:, L:], ri[L:, None] - ri[None, L:])
    self.assertEqual(off[L - 1, 0], -1)   # the C terminus precedes the N

  def test_non_cyclic_large_residue_span_never_wraps(self):
    ri = np.array([1, 6000, 12000], dtype=np.int64)
    period = np.zeros(3, dtype=np.int64)
    off = af2_features.cyclic_offset(ri, period)
    np.testing.assert_array_equal(off, ri[:, None] - ri[None, :])

    # Mixed cyclic chain (period 5) and non-cyclic chain spanning > 5000.
    ri_mix = np.array([1, 2, 3, 4, 5, 1, 6001], dtype=np.int64)
    per_mix = np.array([5, 5, 5, 5, 5, 0, 0], dtype=np.int64)
    off_mix = af2_features.cyclic_offset(ri_mix, per_mix)
    np.testing.assert_array_equal(off_mix[:5, :5], self._colabdesign(5))
    np.testing.assert_array_equal(
        off_mix[5:, 5:], ri_mix[5:, None] - ri_mix[None, 5:])

  def test_featurise_input_wires_cyclic_chains_and_gapped_span(self):
    inp = folding_input.Input(
        name='cyclic_gapped',
        rng_seeds=[1],
        chains=[
            folding_input.ProteinChain(
                id='A', sequence=_SEQ[:6], ptms=(),
                unpaired_msa='', paired_msa='', templates=()),
            folding_input.ProteinChain(
                id='B', sequence=_SEQ[:4], ptms=(),
                unpaired_msa='', paired_msa='', templates=()),
        ],
        cyclic_chains=('A',),
        residue_numbering={'A': (101, 102, 103, 107, 108, 109)},
        model_residue_numbering={'A': (1, 2, 3, 7, 8, 9)},
    )
    inputs, seq, _ = af2_features.featurise_input(inp, num_templates=1)
    self.assertEqual(len(seq), 10)
    self.assertIn('offset', inputs)
    off = inputs['offset']
    # Span for chain A is 9 - 1 + 1 = 9: residue 9 wraps to offset -1 from residue 1.
    self.assertEqual(off[5, 0], -1)
    self.assertEqual(off[0, 5], 1)
    # Internal gap 3 -> 7 stays +4 (shorter than wrapping -5).
    self.assertEqual(off[3, 2], 4)
    # Non-cyclic chain B stays unwrapped.
    ri_b = inputs['residue_index'][6:]
    np.testing.assert_array_equal(off[6:, 6:], ri_b[:, None] - ri_b[None, :])

  def test_blank_features_all_atom_positions_shape_is_L_not_N(self):
    feats = af2_features.blank_features(L=7, N=3, T=2, eN=4)
    self.assertEqual(feats['all_atom_positions'].shape, (7, 37, 3))


if __name__ == '__main__':
  absltest.main()
