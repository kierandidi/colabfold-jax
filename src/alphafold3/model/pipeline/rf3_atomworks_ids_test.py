"""RoseTTAFold3's ligand restype, ligand atom names and chain ids, held to stock RF3.

Every expected value here was read off stock RF3's own featuriser (foundry 4010e3e2e, atomworks 2.2.1,
rf3 inference engine, use_element_for_atom_names_of_atomized_tokens as the engine sets it) on the same job:

  * atomworks types every token by its residue name, so a free GLU / A / DA / TRP ligand keeps its own restype
    (ATP stays UNK), and every ligand token -- standard residue name or not -- is named by its element.
  * asym_id and sym_id rank pn_unit_iid strings sorted as TEXT, so chain 'AA' ('AA_1') comes before 'A' ('A_1').
  * entities are numbered over the chain ids sorted as text.
  * a residue bonded to two ligand units ends in the unit of the LAST declared bond, whatever the ligand order.
  * ligand chains joined by a bond are one pn_unit (one asym, one copy), and a polymer chain that lost a residue to it
    is still the same entity as an identical chain that did not.
Stock ids count from 0; ours from 1.
"""

import json

from absl.testing import absltest
import numpy as np

from alphafold3.common import folding_input
from alphafold3.constants import decoded_ccd
from alphafold3.constants import residue_names
from alphafold3.data import featurisation
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features


def _protein(cid, seq):
  return {'protein': dict(id=cid, sequence=seq, unpairedMsa='', pairedMsa='', templates=[])}


def _ligand(cid, code):
  return {'ligand': dict(id=cid, ccdCodes=[code])}


def _batch(sequences, bonds=None):
  job = dict(name='rf3_ids', dialect='alphafold3', version=3, modelSeeds=[1], sequences=sequences)
  if bonds:
    job['bondedAtomPairs'] = bonds
  spec = model_registry.get('rosettafold3')
  fold_input = model_features.prepare_input(folding_input.Input.from_json(json.dumps(job)), spec)
  (batch,) = featurisation.featurise_input(
      fold_input=fold_input, buckets=None, ccd=decoded_ccd.get_ccd(user_ccd=fold_input.user_ccd),
      **model_registry.featurise_kwargs(spec))
  return model_features.apply(batch, spec, fold_input=fold_input, has_msa=False, seed=1)


def _per_chain(batch, key):
  """chain id -> sorted set of `key` values over that chain's tokens (layout chain, so a moved residue counts)."""
  layout = batch['token_atoms_layout']
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  mask = np.asarray(batch['ref_mask']).astype(bool)
  real = np.asarray(batch['seq_mask']).astype(bool)
  out = {}
  for t in np.flatnonzero(real):
    c = str(layout.chain_id[t, mask[t].argmax()])
    out.setdefault(c, set()).add(int(np.asarray(batch[key])[t]))
  return {c: sorted(v) for c, v in out.items()}


def _chain_tokens(batch, chain):
  layout = batch['token_atoms_layout']
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  mask = np.asarray(batch['ref_mask']).astype(bool)
  return np.array([t for t in np.flatnonzero(np.asarray(batch['seq_mask']))
                   if str(layout.chain_id[t, mask[t].argmax()]) == chain])


class Rf3FreeResidueLigandTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.batch = _batch([_protein('A', 'GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGG')]
                       + [_ligand(c, x) for c, x in zip('BCDEF', ['GLU', 'A', 'DA', 'ATP', 'TRP'])])

  def test_free_standard_residue_ligands_keep_their_restype(self):
    vocab = residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP
    aatype = np.asarray(self.batch['aatype'])
    got = {c: {vocab[a] for a in aatype[_chain_tokens(self.batch, c)]} for c in 'BCDEF'}
    self.assertEqual(got, {'B': {'GLU'}, 'C': {'A'}, 'D': {'DA'}, 'E': {'UNK'}, 'F': {'TRP'}})

  def test_ligand_atoms_are_named_by_element(self):
    chars = np.asarray(self.batch['ref_atom_name_chars'])
    mask = np.asarray(self.batch['ref_mask']).astype(bool)
    for c in 'BCDF':
      names = {''.join(chr(int(x) + 32) for x in chars[t, s]).strip()
               for t in _chain_tokens(self.batch, c) for s in np.flatnonzero(mask[t])}
      self.assertLessEqual(names, {'C', 'N', 'O', 'P'}, c)


class Rf3PnUnitIdsTest(absltest.TestCase):

  def test_chain_ids_sort_as_text(self):
    batch = _batch([_protein('B', 'MKVLAAGE'), _protein('AA', 'MKVLAAGE'), _protein('A', 'MKVLAAGE')])
    # stock: asym 1, 0, 2 and sym 1, 0, 2 for A, AA, B
    self.assertEqual(_per_chain(batch, 'asym_id'), {'A': [2], 'AA': [1], 'B': [3]})
    self.assertEqual(_per_chain(batch, 'sym_id'), {'A': [2], 'AA': [1], 'B': [3]})
    self.assertEqual(_per_chain(batch, 'entity_id'), {'A': [1], 'AA': [1], 'B': [1]})

  def test_entities_number_over_sorted_chain_ids(self):
    batch = _batch([_protein('C', 'MKVLAAGE'), _protein('A', 'GSHMKE'), _ligand('B', 'ATP'),
                    _protein('AA', 'GSHMKE')])
    self.assertEqual(_per_chain(batch, 'entity_id'), {'A': [1], 'AA': [1], 'B': [2], 'C': [3]})
    self.assertEqual(_per_chain(batch, 'asym_id'), {'A': [2], 'AA': [1], 'B': [3], 'C': [4]})
    self.assertEqual(_per_chain(batch, 'sym_id'), {'A': [2], 'AA': [1], 'B': [1], 'C': [1]})

  def test_a_bridging_residue_joins_the_last_declared_bond(self):
    sg_b = [['A', 3, 'SG'], ['B', 1, 'C1']]
    cb_c = [['A', 3, 'CB'], ['C', 1, 'C1']]
    for ligands, bonds, unit in (
        (['B', 'C'], [sg_b, cb_c], 3),        # stock: CYS3 in C_1
        (['C', 'B'], [sg_b, cb_c], 3),        # ligand order does not matter
        (['B', 'C'], [cb_c, sg_b], 2)):       # bond order does: CYS3 in B_1
      with self.subTest(ligands=ligands, bonds=bonds):
        batch = _batch([_protein('A', 'MKCVLAAGE')] + [_ligand(c, 'BNZ') for c in ligands], bonds)
        asym = np.asarray(batch['asym_id'])
        sym = np.asarray(batch['sym_id'])
        layout = batch['token_atoms_layout']
        layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
        moved = [t for t in _chain_tokens(batch, 'A') if int(layout.res_id[t, 0]) == 3]
        self.assertLen(moved, 6)
        self.assertEqual(set(asym[moved]), {unit})
        self.assertEqual(set(sym[moved]), {2})       # entity 1's second unit, after A_1
        self.assertEqual(_per_chain(batch, 'asym_id')['B'], [2])
        self.assertEqual(_per_chain(batch, 'asym_id')['C'], [3])
        self.assertEqual(_per_chain(batch, 'sym_id'), {'A': [1, 2], 'B': [1], 'C': [2]})

  def test_bonded_ligand_chains_are_one_unit(self):
    batch = _batch([_protein('A', 'MKNVTAGE'), _protein('D', 'MKNVTAGE'), _ligand('B', 'NAG'), _ligand('C', 'NAG')],
                   [[['A', 3, 'ND2'], ['B', 1, 'C1']], [['B', 1, 'O4'], ['C', 1, 'C1']]])
    # stock: A_1, 'B_1,C_1' (with ASN3), D_1; A and D one entity
    self.assertEqual(_per_chain(batch, 'asym_id'), {'A': [1, 2], 'B': [2], 'C': [2], 'D': [3]})
    self.assertEqual(_per_chain(batch, 'entity_id'), {'A': [1], 'B': [2], 'C': [2], 'D': [1]})
    self.assertEqual(_per_chain(batch, 'sym_id'), {'A': [1, 2], 'B': [1], 'C': [1], 'D': [3]})


if __name__ == '__main__':
  absltest.main()
