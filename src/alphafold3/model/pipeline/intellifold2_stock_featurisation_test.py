"""IntelliFold-2's declared polymer bonds and modified-residue MSA profile, held to stock IntelliFold v2.0.4.

Every expected value was read off IntelliFold's own featuriser (run_intellifold.py's process_inputs and
get_inference_dataloader) on the same job:

  * its tokeniser (tokenize/boltz.py) makes every declared bond a token bond, polymer-polymer included: a head-to-tail
    A1 N - A8 C is (0, 7), a disulfide A3 - A10 is (2, 9), an inter-chain A3 - B2 is (2, 10).
  * with an alignment on the protein and a modified residue (SEP) and modified bases (5CM in DNA, PSU in RNA), every
    nucleic token's profile is its query letter, one-hot 1.0: each chain is profiled over its own rows.
"""

import json

from absl.testing import absltest
import numpy as np

from alphafold3.common import folding_input
from alphafold3.constants import decoded_ccd
from alphafold3.data import featurisation
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features


def _protein(cid, seq, msa='', mods=()):
  return {'protein': dict(id=cid, sequence=seq, unpairedMsa=msa, pairedMsa='', templates=[],
                          modifications=[dict(ptmType=c, ptmPosition=p) for c, p in mods])}


def _batch(sequences, bonds=None):
  job = dict(name='if2', dialect='alphafold3', version=3, modelSeeds=[1], sequences=sequences)
  if bonds:
    job['bondedAtomPairs'] = bonds
  spec = model_registry.get('intellifold2')
  fold_input = model_features.prepare_input(folding_input.Input.from_json(json.dumps(job)), spec)
  (batch,) = featurisation.featurise_input(
      fold_input=fold_input, buckets=None, ccd=decoded_ccd.get_ccd(user_ccd=fold_input.user_ccd),
      **model_registry.featurise_kwargs(spec))
  return model_features.apply(batch, spec, fold_input=fold_input,
                              has_msa=model_features.input_has_msa(fold_input), seed=1)


def _token_bonds(batch):
  out = set()
  for k in ('tokens_to_polymer_ligand_bonds', 'tokens_to_ligand_ligand_bonds'):
    idxs = np.asarray(batch[f'{k}:gather_idxs'])
    mask = np.asarray(batch[f'{k}:gather_mask']).all(-1)
    out |= {tuple(sorted(int(v) for v in p)) for p, m in zip(idxs, mask) if m and p[0] != p[1]}
  return out


class Intellifold2StockFeaturisationTest(absltest.TestCase):

  def test_declared_polymer_bonds_are_token_bonds(self):
    self.assertEqual(_token_bonds(_batch([_protein('A', 'ACDEFGHK')], [[['A', 1, 'N'], ['A', 8, 'C']]])), {(0, 7)})
    self.assertEqual(_token_bonds(_batch([_protein('A', 'MKCLLAAGECKE')], [[['A', 3, 'SG'], ['A', 10, 'SG']]])),
                     {(2, 9)})
    self.assertEqual(_token_bonds(_batch([_protein('A', 'MKCLLAAGE'), _protein('B', 'GCSHMKE')],
                                         [[['A', 3, 'SG'], ['B', 2, 'SG']]])), {(2, 10)})

  def test_modified_residues_keep_each_chains_own_profile(self):
    seq = 'MKTSYIAKQRQISFVK'
    msa = f'>q\n{seq}\n>h1\nMKTSYIAKQRQLSFVK\n>h2\nMRTSYIAKQ-QISFVK\n'
    batch = _batch([
        _protein('A', seq, msa, mods=[('SEP', 4)]),
        {'dna': dict(id='B', sequence='GACTCG', modifications=[dict(modificationType='5CM', basePosition=3)])},
        {'rna': dict(id='C', sequence='GAUUCG', unpairedMsa='',
                     modifications=[dict(modificationType='PSU', basePosition=3)])},
    ])
    real = np.asarray(batch['seq_mask']).astype(bool)
    nucleic = real & ~np.asarray(batch['is_protein']).astype(bool) & ~np.asarray(batch['is_ligand']).astype(bool)
    self.assertTrue(nucleic.any())
    profile = np.asarray(batch['profile'])[nucleic]
    np.testing.assert_allclose(profile.max(-1), 1.0)
    np.testing.assert_array_equal(profile.argmax(-1), np.asarray(batch['msa'])[0][nucleic])


if __name__ == '__main__':
  absltest.main()
