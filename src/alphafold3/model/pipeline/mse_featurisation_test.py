"""Selenomethionine, each model as its own featuriser reads it.

A 17-mer with MSE at 6, featurised by each stock vendor (2026-12-22):
  * MET, one token [N CA C O CB CG SD CE]: Boltz-2 2.2.1, IntelliFold v2.0.4, Protenix v2.0.0 (protenix-v2 and v1.0.0),
    Mol-1 bfc01fa, OpenDDE v1.1.0 and v2 -- 17 tokens.
  * one token an atom: RoseTTAFold3 (atomworks 2.2.1), chai-1 0.6.1, esm 3.4.1 -- 24 tokens; OpenFold3 / OpenBind-0
    by its tokeniser (a non-canonical polymer residue is atomised).
  * AlphaFold 3 keeps one MSE token.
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

_SEQ = 'GSKTAMIAKQRQISFVK'


def _job(bonds=None, mse=True):
  seqs = [{'protein': dict(id='A', sequence=_SEQ, unpairedMsa='', pairedMsa='', templates=[],
                           modifications=[dict(ptmType='MSE', ptmPosition=6)] if mse else [])}]
  if bonds:
    seqs.append({'ligand': dict(id='B', ccdCodes=['BNZ'])})
  job = dict(name='mse', dialect='alphafold3', version=3, modelSeeds=[1], sequences=seqs)
  if bonds:
    job['bondedAtomPairs'] = bonds
  return folding_input.Input.from_json(json.dumps(job))


def _batch(model, fold_input):
  spec = model_registry.get(model)
  fold_input = model_features.prepare_input(fold_input, spec)

  def raw():
    return featurisation.featurise_input(
        fold_input=fold_input, buckets=None, ccd=decoded_ccd.get_ccd(user_ccd=fold_input.user_ccd),
        **model_registry.featurise_kwargs(spec))
  (batch,) = raw()
  return model_features.apply(batch, spec, fold_input=fold_input, has_msa=False, seed=1, refeaturise=raw)


def _residue_6(batch):
  layout = batch['token_atoms_layout']
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  real = np.asarray(batch['seq_mask']).astype(bool)
  toks = [t for t in np.flatnonzero(real) if int(layout.res_id[t, 0]) == 6 and str(layout.chain_id[t, 0]) == 'A']
  names = [str(n) for t in toks for n in layout.atom_name[t] if str(n)]
  return int(real.sum()), len(toks), {str(layout.res_name[t, 0]) for t in toks}, names


_MET = ['N', 'CA', 'C', 'O', 'CB', 'CG', 'SD', 'CE']
_MSE = ['N', 'CA', 'C', 'O', 'CB', 'CG', 'SE', 'CE']


class MseFeaturisationTest(parameterized.TestCase):

  @parameterized.parameters('boltz2', 'intellifold2', 'protenix2', 'protenix1', 'mol1', 'opendde', 'opendde_v2')
  def test_folded_as_met(self, model):
    self.assertEqual(_residue_6(_batch(model, _job())), (17, 1, {'MET'}, _MET))

  @parameterized.parameters('rosettafold3', 'chai1', 'openfold3', 'openbind0', 'esmfold2')
  def test_atomised(self, model):
    tokens, toks, names, atoms = _residue_6(_batch(model, _job()))
    self.assertEqual((tokens, toks, names, sorted(atoms)), (24, 8, {'MSE'}, sorted(_MSE)))

  def test_alphafold3_keeps_one_mse_token(self):
    self.assertEqual(_residue_6(_batch('alphafold3', _job())), (17, 1, {'MSE'}, _MSE))

  def test_conversion_is_per_job(self):
    spec = model_registry.get('protenix2')
    converted = model_features.prepare_input(_job(), spec)
    self.assertEqual(converted.chains[0].ptms, ())
    self.assertEqual(converted.chains[0].sequence, _SEQ)
    # the next job, and the caller's own input, are untouched
    self.assertEqual(_job().chains[0].ptms, (('MSE', 6),))
    self.assertEqual(_residue_6(_batch('alphafold3', _job())), (17, 1, {'MSE'}, _MSE))

  def test_a_bond_to_the_selenium_follows_to_sd(self):
    spec = model_registry.get('boltz2')
    converted = model_features.prepare_input(_job(bonds=[[['A', 6, 'SE'], ['B', 1, 'C1']]]), spec)
    self.assertEqual(tuple(converted.bonded_atom_pairs[0][0]), ('A', 6, 'SD'))


if __name__ == '__main__':
  absltest.main()
