"""Selenomethionine, each model as its own featuriser reads it.

A 17-mer with MSE at 6, featurised by each stock vendor (2026-12-22):
  * MET, one token [N CA C O CB CG SD CE]: Boltz-2 2.2.1, IntelliFold v2.0.4, Protenix v2.0.0 (protenix-v2 and v1.0.0),
    Mol-1 bfc01fa, OpenDDE v1.1.0 and v2 -- 17 tokens.
  * one token an atom: RoseTTAFold3 (atomworks 2.2.1), chai-1 0.6.1, esm 3.4.1 -- 24 tokens; OpenFold3 / OpenBind-0
    by its tokeniser (a non-canonical polymer residue is atomised).
  * AlphaFold 3 keeps one MSE token.

A free MSE LIGAND (the GSKTAMIAKQ 10-mer + ligand MSE): Protenix v2.0.0 (protenix-v2 and v1.0.0), OpenDDE v1.1.0 and
v2 make it ONE free MET token, is_protein, restype MET, its atoms in MSE's order [N CA C O OXT CB CG SD CE] with SD a
sulphur -- 11 tokens. Their parser renames MSE before it types the free residue (json_to_feature.mse_to_met).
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


  @parameterized.parameters('protenix2', 'protenix1', 'mol1', 'opendde', 'opendde_v2')
  def test_free_mse_ligand_is_one_met_token(self, model):
    job = dict(name='free_mse', dialect='alphafold3', version=3, modelSeeds=[1], sequences=[
        {'protein': dict(id='A', sequence='GSKTAMIAKQ', unpairedMsa='', pairedMsa='', templates=[])},
        {'ligand': dict(id='B', ccdCodes=['MSE'])}])
    batch = _batch(model, folding_input.Input.from_json(json.dumps(job)))
    layout = batch['token_atoms_layout']
    layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
    real = np.asarray(batch['seq_mask']).astype(bool)
    (t,) = [t for t in np.flatnonzero(real) if str(layout.chain_id[t, 0]) == 'B']
    live = np.asarray(batch['ref_mask'][t]).astype(bool)
    names = [''.join(chr(int(c) + 32) for c in row).strip() for row in np.asarray(batch['ref_atom_name_chars'][t])[live]]
    self.assertEqual(int(real.sum()), 11)
    self.assertEqual(names, ['N', 'CA', 'C', 'O', 'OXT', 'CB', 'CG', 'SD', 'CE'])
    self.assertEqual(np.asarray(batch['ref_element'][t])[live].tolist(), [7, 6, 6, 8, 8, 6, 6, 16, 6])
    self.assertEqual((int(batch['aatype'][t]), bool(batch['is_protein'][t]), bool(batch['is_ligand'][t])),
                     (12, True, False))
    # the pseudo-beta and the centre follow their atoms: CB in slot 5, CA in slot 1
    self.assertEqual(int(batch['token_atoms_to_pseudo_beta:gather_idxs'][t]) % live.size, 5)
    self.assertEqual(int(batch['residue_center_index'][t]), 1)


  @parameterized.parameters('opendde', 'opendde_v2')
  def test_free_mse_ligand_structural_tokens_round_trip(self, model):
    # OpenDDE's structural batch is built from a second featurisation in MET's order; every residue slot must still
    # read its own atom back through structbook/residue_atom_gather (main's fix read OXT->CB, CB->CG ... CE->OXT), and
    # the structural tokens must be stock's: OpenDDE v1.1.0 and 2.0.0 put the MSE's atoms in structural tokens 19
    # [N CA C O OXT] and 20 [CB CG SD CE] of 21, slots in that order.
    job = dict(name='free_mse', dialect='alphafold3', version=3, modelSeeds=[1], sequences=[
        {'protein': dict(id='A', sequence='GSKTAMIAKQ', unpairedMsa='', pairedMsa='', templates=[])},
        {'ligand': dict(id='B', ccdCodes=['MSE'])}])
    batch = _batch(model, folding_input.Input.from_json(json.dumps(job)))
    layout = batch['token_atoms_layout']
    layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
    struct_names = np.asarray(batch['struct/ref_atom_name_chars'])
    slots = struct_names.shape[1]
    flat_names = [''.join(chr(int(c) + 32) for c in row).strip() for row in struct_names.reshape(-1, 4)]
    gather = np.asarray(batch['structbook/residue_atom_gather'])
    real = np.asarray(batch['seq_mask']).astype(bool)
    mask = np.asarray(batch['ref_mask']).astype(bool)
    for t in np.flatnonzero(real):
      for s in np.flatnonzero(mask[t]):
        self.assertEqual(flat_names[int(gather[t, s])], str(layout.atom_name[t, s]), (t, s))
    (t,) = [t for t in np.flatnonzero(real) if str(layout.chain_id[t, 0]) == 'B']
    where = [(int(gather[t, s]) // slots, int(gather[t, s]) % slots) for s in np.flatnonzero(mask[t])]
    self.assertEqual(where, [(19, 0), (19, 1), (19, 2), (19, 3), (19, 4), (20, 0), (20, 1), (20, 2), (20, 3)])
    struct_mask = np.asarray(batch['struct/ref_mask']).astype(bool)
    self.assertEqual(int(struct_mask.any(-1).sum()), 21)
    for k, want in ((19, ['N', 'CA', 'C', 'O', 'OXT']), (20, ['CB', 'CG', 'SD', 'CE'])):
      self.assertEqual([flat_names[k * slots + s] for s in np.flatnonzero(struct_mask[k])], want)


if __name__ == '__main__':
  absltest.main()
