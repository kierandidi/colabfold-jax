"""The Protenix family's no-alignment MSA and free standard residue, held to the stock featurisers.

Read off genuine Protenix v2.0.0 (get_inference_dataloader, the protenix-v2 and the v1.0.0 checkpoint's configs) and
Mol-1 bfc01fa on the same jobs, a 76-residue ubiquitin with no alignment:

  * the MSA is the query TWICE, as AF3's paired + unpaired: msa (2, 76) for protenix2, protenix1 and mol1.
  * a free GLU ligand is ONE token (the v2.0.0 parser on either checkpoint): 77 tokens, msa (2, 77), the GLU column
    UNK in both rows. It is a ligand to the MSA featuriser, so it does not make the job a heteromer to be paired.

And OpenDDE v1.1.0 and 2.0.0 (the same parser), ubiquitin with a 3-row unpaired alignment plus a free GLU: msa (4, 77),
the query as the paired row then the three unpaired - left unpaired as Protenix does it (pairing over the free residue
too would give 3 rows).
"""

import json

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from alphafold3.common import folding_input
from alphafold3.constants import decoded_ccd
from alphafold3.data import featurisation
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features

_UBIQUITIN = 'MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG'


def _batch(model, sequences):
  job = dict(name='px_msa', dialect='alphafold3', version=3, modelSeeds=[1], sequences=sequences)
  spec = model_registry.get(model)
  fold_input = model_features.prepare_input(folding_input.Input.from_json(json.dumps(job)), spec)
  def raw():
    return featurisation.featurise_input(
        fold_input=fold_input, buckets=None, ccd=decoded_ccd.get_ccd(user_ccd=fold_input.user_ccd),
        **model_registry.featurise_kwargs(spec))
  (batch,) = raw()
  return model_features.apply(batch, spec, fold_input=fold_input, has_msa=False, seed=1, refeaturise=raw)


def _depth_and_tokens(batch):
  real = np.asarray(batch['seq_mask']).astype(bool)
  live = np.asarray(batch['msa_mask'])[:, real].any(-1)
  return int(live.sum()), int(real.sum())


_PROTEIN = {'protein': dict(id='A', sequence=_UBIQUITIN, unpairedMsa='', pairedMsa='', templates=[])}


class ProtenixNoAlignmentMsaTest(parameterized.TestCase):

  @parameterized.parameters('protenix2', 'protenix1', 'mol1')
  def test_monomer_is_the_query_twice(self, model):
    self.assertEqual(_depth_and_tokens(_batch(model, [_PROTEIN])), (2, 76))

  @parameterized.parameters('protenix2', 'protenix1', 'mol1')
  def test_free_glu_is_one_token_and_leaves_the_msa_unpaired(self, model):
    batch = _batch(model, [_PROTEIN, {'ligand': dict(id='B', ccdCodes=['GLU'])}])
    self.assertEqual(_depth_and_tokens(batch), (2, 77))
    real = np.asarray(batch['seq_mask']).astype(bool)
    rows = np.asarray(batch['msa'])[:2][:, real]
    np.testing.assert_array_equal(rows[0], rows[1])
    self.assertEqual(rows[0, -1], 20)            # the GLU column is UNK, as protenix gives a ligand

  @parameterized.parameters('opendde', 'opendde_v2', 'protenix2')
  def test_free_glu_does_not_pair_an_alignment(self, model):
    q = _UBIQUITIN
    a3m = '>q\n%s\n>h1\n%s\n>h2\n%s\n' % (q, q[:10] + 'A' + q[11:30] + 'G' + q[31:], 'K' + q[1:50] + 'E' + q[51:])
    protein = {'protein': dict(_PROTEIN['protein'], unpairedMsa=a3m)}
    batch = _batch(model, [protein, {'ligand': dict(id='B', ccdCodes=['GLU'])}])
    self.assertEqual(_depth_and_tokens(batch), (4, 77))


if __name__ == '__main__':
  absltest.main()
