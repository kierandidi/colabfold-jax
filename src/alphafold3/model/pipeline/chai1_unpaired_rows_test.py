"""chai-1's unpaired MSA block when one chain has no unpaired rows of its own.

A heteromer whose chain B lists, as its unpaired alignment, only rows already in its paired alignment. chai-lab's
pair_and_merge_msas takes each chain's rows not used by the pairing (chai_lab 0.6.1 data/dataset/msas/preprocess.py:
113-121), which for B is none, and merge_main_msas_by_chain pads B to the deepest chain's depth (MSAContext.pad: the
':' pad class, mask False, no deletion). So past the paired block every one of B's cells is padding while chain A
keeps its own unpaired rows. The port reordered each chain's unpaired rows with np.asarray(order) and, for B's empty
order, indexed with a float array and raised IndexError.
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


def _a3m(rows):
  return ''.join(f'>{name}\n{seq}\n' for name, seq in rows)


_A = 'MKVLAAGIVGLL'
_B = 'GSHMKLEW'
_A_PAIRED = [('101', _A), ('p1', 'MKVLSAGIVGLL'), ('p2', 'MRVLAAGIIGLL')]
_A_UNPAIRED = _A_PAIRED + [('u1', 'MKVIAAGLVGLL'), ('u2', 'MKALAAGIVGVL')]
_B_PAIRED = [('101', _B), ('p1', 'GSHMRLEW'), ('p2', 'GAHMKLEF')]


def _batch():
  job = dict(name='chai_no_unpaired', dialect='alphafold3', version=3, modelSeeds=[1], sequences=[
      {'protein': dict(id='A', sequence=_A, unpairedMsa=_a3m(_A_UNPAIRED), pairedMsa=_a3m(_A_PAIRED), templates=[])},
      {'protein': dict(id='B', sequence=_B, unpairedMsa=_a3m(_B_PAIRED), pairedMsa=_a3m(_B_PAIRED), templates=[])},
  ])
  spec = model_registry.get('chai1')
  fold_input = model_features.prepare_input(folding_input.Input.from_json(json.dumps(job)), spec)
  (batch,) = featurisation.featurise_input(
      fold_input=fold_input, buckets=None, ccd=chemical_components.Ccd(),
      **model_registry.featurise_kwargs(spec))
  return model_features.apply(batch, spec, fold_input=fold_input, has_msa=True)


class Chai1UnpairedRowsTest(absltest.TestCase):

  def test_chain_without_unpaired_rows_is_padding(self):
    batch = _batch()
    n_paired = int(batch['num_paired_alignments'])
    n_rows = int(batch['num_alignments'])
    asym = np.asarray(batch['asym_id'])
    a, b = np.flatnonzero(asym == 1), np.flatnonzero(asym == 2)
    self.assertEqual(n_rows - n_paired, 2)           # A's two own rows
    pad = residue_names.POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP
    msa, mask, dele = (np.asarray(batch[k])[n_paired:n_rows] for k in ('msa', 'msa_mask', 'deletion_matrix'))
    np.testing.assert_array_equal(msa[:, b], pad)
    self.assertFalse(mask[:, b].any())
    self.assertFalse(dele[:, b].any())
    self.assertTrue(mask[:, a].all())


if __name__ == '__main__':
  absltest.main()
