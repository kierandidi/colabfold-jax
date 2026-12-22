"""Per-chain confidences are the job's chains, in job order, whatever a family does to asym_id.

RoseTTAFold3 numbers asym_id as atomworks does - pn_unit ids ranked as TEXT ('AA_1' < 'A_1'), and ligand chains
joined by a bond one unit - so summaries built over np.unique(asym_id) put chain AA first and gave a 3x3 matrix
for a 4-chain job (the bonded NAG-NAG interface unscored). Each summary is checked against a PAE whose value
names the job chains of its two tokens.
"""

import json

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from alphafold3.common import folding_input
from alphafold3.constants import decoded_ccd
from alphafold3.data import featurisation
from alphafold3.model import model as af3_model
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features


def _protein(cid, seq):
  return {'protein': dict(id=cid, sequence=seq, unpairedMsa='', pairedMsa='', templates=[])}


_CASES = {
    'text_sorted_ids': dict(sequences=[_protein('A', 'GSKTAM'), _protein('B', 'MKVLA'), _protein('AA', 'GAGSW')]),
    'bonded_glycan': dict(
        sequences=[_protein('A', 'GSNTAM'), _protein('D', 'MKVLA'),
                   {'ligand': dict(id='B', ccdCodes=['NAG'])}, {'ligand': dict(id='C', ccdCodes=['NAG'])}],
        bondedAtomPairs=[[['A', 3, 'ND2'], ['B', 1, 'C1']], [['B', 1, 'O4'], ['C', 1, 'C1']]]),
}


def _inference(model, case):
  job = dict(name=case, dialect='alphafold3', version=3, modelSeeds=[1], **_CASES[case])
  spec = model_registry.get(model)
  fold_input = model_features.prepare_input(folding_input.Input.from_json(json.dumps(job)), spec)

  def raw():
    return featurisation.featurise_input(
        fold_input=fold_input, buckets=None, ccd=decoded_ccd.get_ccd(user_ccd=fold_input.user_ccd),
        **model_registry.featurise_kwargs(spec))
  (batch,) = raw()
  batch = model_features.apply(batch, spec, fold_input=fold_input, has_msa=False, seed=1, refeaturise=raw)
  layout = batch['token_atoms_layout']
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  # the job's chains in the order AlphaFold 3 numbers them (its asym_id), which is the written structure's order
  job_chains = list(dict.fromkeys(str(c) for c in layout.chain_id[:int(np.asarray(batch['seq_mask']).sum()), 0]))
  n = int(np.asarray(batch['seq_mask']).sum())
  pad = np.asarray(batch['seq_mask']).shape[0]
  chain_of = np.zeros(pad, int)
  chain_of[:n] = [job_chains.index(str(c)) for c in layout.chain_id[:n, 0]]
  # PAE[i, j] = 10 * job chain of i + job chain of j: every chain pair has its own value
  pae = (10.0 * chain_of[:, None] + chain_of[None, :])[None].astype(np.float32)
  atoms = np.asarray(batch['pred_dense_atom_mask']).shape
  result = {
      'diffusion_samples': {'atom_positions': np.zeros((1, *atoms, 3), np.float32)},
      'predicted_lddt': np.full((1, *atoms), 80.0, np.float32),
      'full_pae': pae, 'full_pde': pae,
      'tmscore_adjusted_pae_global': np.full((1, pad, pad), 0.5, np.float32),
      'tmscore_adjusted_pae_interface': np.full((1, pad, pad), 0.5, np.float32),
      'distogram': {'contact_probs': np.ones((pad, pad), np.float32)},
      '__identifier__': model.encode(),
  }
  (res,) = af3_model.Model.get_inference_result(batch=batch, result=result, model_name=model)
  return job_chains, res, n


class PerChainConfidenceTest(parameterized.TestCase):

  @parameterized.product(model=['rosettafold3', 'alphafold3'], case=list(_CASES))
  def test_job_chains_in_job_order(self, model, case):
    job_chains, res, n = _inference(model, case)
    k = len(job_chains)
    expected = 10.0 * np.arange(k)[:, None] + np.arange(k)[None, :]
    md = res.metadata
    self.assertEqual(list(res.predicted_structure.chains), job_chains)
    self.assertEqual(list(dict.fromkeys(md['token_chain_ids'])), job_chains)
    np.testing.assert_array_equal(md['chain_pair_pae_min'], expected)
    np.testing.assert_array_equal(md['chain_pair_pde_min'], expected)
    self.assertEqual(md['chain_pair_iptm'].shape, (k, k))
    self.assertEqual(np.shape(md['iptm_ichain']), (k,))
    self.assertEqual(np.shape(md['iptm_xchain']), (k,))
    self.assertLen(md['token_chain_ids'], n)


if __name__ == '__main__':
  absltest.main()
