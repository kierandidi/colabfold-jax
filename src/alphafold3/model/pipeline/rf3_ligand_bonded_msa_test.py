"""RoseTTAFold3's MSA for a chain whose FIRST residue is bonded to a ligand.

atomworks atomises a residue bonded to a ligand and moves it into the ligand's pn_unit, so its tokens carry the
ligand's asym_id (_ligand_bonded_units) while keeping chain id A. The port found a chain's asym_id from its first
token, which for such a chain is the ligand's: every non-atomised token of chain A was missed, its alignment reached
no column, and col.max() over the empty selection raised. atomworks places a chain's alignment by chain_id on that
chain's non-atomised residues (atomworks ml/transforms/msa/msa.py:644-697), so residues 2.. carry the alignment and
the atomised residue 1 none.
"""

import json

from absl.testing import absltest
import numpy as np

from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.constants import residue_names
from alphafold3.data import featurisation
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features

_SEQ = 'CKVLAAGE'
_ROWS = [('101', _SEQ), ('u1', 'CRVLAAGE'), ('u2', 'C-VLSAGE')]


def _batch():
  a3m = ''.join(f'>{n}\n{s}\n' for n, s in _ROWS)
  job = dict(name='rf3_bonded_first', dialect='alphafold3', version=3, modelSeeds=[1], sequences=[
      {'protein': dict(id='A', sequence=_SEQ, unpairedMsa=a3m, pairedMsa='', templates=[])},
      {'ligand': dict(id='B', ccdCodes=['EDO'])},
  ], bondedAtomPairs=[[['A', 1, 'SG'], ['B', 1, 'C1']]])
  spec = model_registry.get('rosettafold3')
  fold_input = model_features.prepare_input(folding_input.Input.from_json(json.dumps(job)), spec)
  (batch,) = featurisation.featurise_input(
      fold_input=fold_input, buckets=None, ccd=chemical_components.Ccd(),
      **model_registry.featurise_kwargs(spec))
  return model_features.apply(batch, spec, fold_input=fold_input, has_msa=True)


class Rf3LigandBondedMsaTest(absltest.TestCase):

  def test_alignment_reaches_the_chain_past_the_moved_residue(self):
    batch = _batch()
    lay = batch['token_atoms_layout']
    lay = lay.item() if getattr(lay, 'ndim', None) == 0 else lay
    chain = np.asarray(lay.chain_id)[:, 0].astype(str)
    resi = np.asarray(batch['residue_index'])
    asym = np.asarray(batch['asym_id'])
    first = np.flatnonzero((chain == 'A') & (resi == 1))
    rest = np.flatnonzero((chain == 'A') & (resi > 1))
    self.assertGreater(first.size, 1)                                  # atomised
    self.assertTrue((asym[first] == asym[chain == 'B'][0]).all())      # moved into the ligand's unit
    vocab = residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP
    letters = lambda row: ''.join(residue_names.PROTEIN_COMMON_THREE_TO_ONE.get(vocab[c], '-')
                                  for c in np.asarray(batch['msa'])[row, rest])
    self.assertEqual([letters(r) for r in range(3)], [s[1:] for _, s in _ROWS])


if __name__ == '__main__':
  absltest.main()
