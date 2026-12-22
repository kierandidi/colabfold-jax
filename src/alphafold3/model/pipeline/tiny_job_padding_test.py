"""A job padded to fewer atoms than one atom cross-attention key subset (128).

With buckets=None a dipeptide pads to 48 atoms and a lone Na+ to 24, and the key gather of
AtomCrossAtt read a whole key subset out of the padded flat layout: IndexError (index 64 is
out of bounds for axis 0 with size 64, 32 for 32). Jobs padded to 128 atoms or more take the
same path as before.
"""

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.model.pipeline import pipeline

_CASES = dict(
    dipeptide=[folding_input.ProteinChain(id='A', sequence='GA', ptms=[], unpaired_msa='', paired_msa='',
                                          templates=[])],
    sodium=[folding_input.Ligand(id='A', ccd_ids=['NA'])],
    modified_rna=[folding_input.RnaChain(id='A', sequence='AGA', modifications=[('2MG', 2)], unpaired_msa='')],
)


class TinyJobPaddingTest(parameterized.TestCase):

  @parameterized.parameters('dipeptide', 'sodium', 'modified_rna')
  def test_buckets_none(self, case):
    cfg = pipeline.WholePdbPipeline.Config(buckets=None, flatten_non_standard_residues=False)
    feats = pipeline.WholePdbPipeline(config=cfg).process_item(
        fold_input=folding_input.Input(name=case, chains=_CASES[case], rng_seeds=[0]),
        random_state=np.random.RandomState(0), ccd=chemical_components.Ccd())
    idxs = np.asarray(feats['queries_to_keys:gather_idxs'])
    mask = np.asarray(feats['queries_to_keys:gather_mask']).astype(bool)
    rows, cols = (int(x) for x in feats['queries_to_keys:input_shape'])
    self.assertEqual(idxs.shape[-1], cfg.atom_cross_att_keys_subset_size)
    self.assertLess(int(idxs[mask].max()), rows * cols)
    # carry the atom mask token atoms -> queries -> keys: every query subset sees every real atom as a key once
    # (fewer than 128 atoms, so one key window holds them all), padding as none
    def gather(values, name):
      g = np.asarray(feats[name + ':gather_idxs'])
      return np.where(np.asarray(feats[name + ':gather_mask']), values.reshape(-1)[g], 0)
    real = np.asarray(feats['ref_mask']).astype(np.int32)
    keys = gather(gather(real, 'token_atoms_to_queries'), 'queries_to_keys')
    np.testing.assert_array_equal(keys.sum(-1), [real.sum()] * keys.shape[0])


if __name__ == '__main__':
  absltest.main()
