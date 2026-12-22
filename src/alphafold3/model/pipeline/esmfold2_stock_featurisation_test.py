"""ESMFold2's leaving atoms, homomer MSA pairing and selenomethionine, held to stock esm 3.4.1.

Every expected value was read off esm's own featuriser (ESMFold2InputBuilder.prepare_input) on the same job:

  * a CCD ligand chain named in a declared bond loses every CCD leaving atom (tokenize_ligand_ccd,
    has_covalent_bond): CAC bonded at AS keeps AS C1 C2 (25 tokens with a 22-residue protein); unbonded, all five.
  * esm keys MSA rows across every protein chain, so a homodimer's copies are paired: 10 paired and 11 unpaired hits
    give msa (22, 16) -- 12 rows when, as AF3, identical chains are not paired.
  * a selenomethionine is outside esm's 20 residues and is atomised: MSE at 1 and 20 of a 33-mer is 47 tokens
    (33 with each MSE on one token, as AF3).
"""

import json

from absl.testing import absltest
import numpy as np

from alphafold3.common import folding_input
from alphafold3.constants import decoded_ccd
from alphafold3.data import featurisation
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features


def _protein(cid, seq, unpaired='', paired='', mods=()):
  return {'protein': dict(id=cid, sequence=seq, unpairedMsa=unpaired, pairedMsa=paired, templates=[],
                          modifications=[dict(ptmType=c, ptmPosition=p) for c, p in mods])}


def _batch(sequences, bonds=None):
  job = dict(name='esm', dialect='alphafold3', version=3, modelSeeds=[1], sequences=sequences)
  if bonds:
    job['bondedAtomPairs'] = bonds
  spec = model_registry.get('esmfold2')
  fold_input = model_features.prepare_input(folding_input.Input.from_json(json.dumps(job)), spec)
  (batch,) = featurisation.featurise_input(
      fold_input=fold_input, buckets=None, ccd=decoded_ccd.get_ccd(user_ccd=fold_input.user_ccd),
      **model_registry.featurise_kwargs(spec))
  return model_features.apply(batch, spec, fold_input=fold_input,
                              has_msa=model_features.input_has_msa(fold_input), seed=1)


def _chain_atoms(batch, chain):
  layout = batch['token_atoms_layout']
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  return sorted(str(n) for c, n in zip(layout.chain_id.ravel(), layout.atom_name.ravel()) if str(c) == chain and str(n))


def _tokens(batch):
  return int(np.asarray(batch['seq_mask']).sum())


_P = 'MKTAYIACQRQISFVKSHFSRQ'


class Esmfold2StockFeaturisationTest(absltest.TestCase):

  def test_bonded_ligand_chain_loses_every_leaving_atom(self):
    seqs = [_protein('A', _P), {'ligand': dict(id='B', ccdCodes=['CAC'])}]
    bonded = _batch(seqs, bonds=[[['A', 8, 'SG'], ['B', 1, 'AS']]])
    self.assertEqual(_chain_atoms(bonded, 'B'), ['AS', 'C1', 'C2'])
    self.assertEqual(_tokens(bonded), 25)
    free = _batch(seqs)
    self.assertEqual(_chain_atoms(free, 'B'), ['AS', 'C1', 'C2', 'O1', 'O2'])

  def test_homodimer_msa_is_paired(self):
    seq = 'GSAKLVEE'
    paired = '\n'.join(['>q', seq] + [f'>tr|P{i:04d}|SYN_SP{i:02d}\n{"ACDEFHIKLM"[i]}{seq[1:]}'
                                      for i in range(10)]) + '\n'
    unpaired = '\n'.join(['>q', seq] + [f'>u{i}\n{seq[:1]}{"ACDEFGHIKLM"[i]}{seq[2:]}' for i in range(11)]) + '\n'
    batch = _batch([_protein(c, seq, unpaired, paired) for c in 'AB'])
    real = np.asarray(batch['seq_mask']).astype(bool)
    self.assertEqual(int(np.asarray(batch['msa_mask'])[:, real].any(-1).sum()), 22)

  def test_selenomethionine_is_atomised(self):
    batch = _batch([_protein('A', 'MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ', mods=[('MSE', 1), ('MSE', 20)])])
    self.assertEqual(_tokens(batch), 47)


if __name__ == '__main__':
  absltest.main()
