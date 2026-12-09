"""chai-1's template coverage on a real featurised batch, against chai-lab's own mask.

test_data/chai1_template_1brs_AD.json.gz is barnase (1BRS chain A, 108 residues) and barstar (chain D as B, 87),
each templated on its own crystal chain. chai-lab 0.6.1 featurising the same pair (chai_lab
make_all_atom_feature_context, templates from an m8 of the same hits) gives a slot-0 template mask covering all 195
tokens - 38,025 pairs, within and across chains.

The variant deletes the atoms of chain A's template residues at label_seq_id 12-16 (query residues 10-14) while
keeping them in SEQRES and in the alignment: a resolved-less aligned residue. chai-lab's hit sequence skips
unresolved residues (parse_m8_to_template_hits), so those five read GAP in its template restype and drop out of its
mask: 190 covered tokens, 36,100 pairs. Our featuriser keeps their restype with an all-zero atom mask, so coverage
must come from the atoms; `templates.aatype != GAP` would count them (38,025).
"""

import gzip
import json
import os

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.data import featurisation
from alphafold3.model import model_registry
from alphafold3.model.network import template_modules
from alphafold3.model.pipeline import model_features

_JOB = os.path.join(os.path.dirname(__file__), 'test_data', 'chai1_template_1brs_AD.json.gz')
_UNRESOLVED = range(12, 17)        # chain A template label_seq_id; query residues 10-14 (tokens 9-13)


def _batch(unresolve):
  with gzip.open(_JOB, 'rt') as f:
    job = json.load(f)
  if unresolve:
    t = job['sequences'][0]['protein']['templates'][0]
    keep = []
    for line in t['mmcif'].split('\n'):
      p = line.split()
      if p and p[0] == 'ATOM' and p[6] == 'A' and int(p[8]) in _UNRESOLVED:
        continue
      keep.append(line)
    t['mmcif'] = '\n'.join(keep)
  spec = model_registry.get('chai1')
  fold_input = model_features.prepare_input(folding_input.Input.from_json(json.dumps(job)), spec)
  (batch,) = featurisation.featurise_input(
      fold_input=fold_input, buckets=None, ccd=chemical_components.Ccd(),
      **model_registry.featurise_kwargs(spec))
  return model_features.apply(batch, spec, fold_input=fold_input, has_msa=False)


class Chai1TemplateCoverageTest(parameterized.TestCase):

  @parameterized.parameters((False, 195, 38025), (True, 190, 36100))
  def test_matches_chai_lab(self, unresolve, tokens, pairs):
    batch = _batch(unresolve)
    aatype = np.asarray(batch['template_aatype'])
    atom_mask = np.asarray(batch['template_atom_mask'])
    covered = np.asarray(template_modules.chai1_template_covered(atom_mask))
    gapped = np.where(covered, aatype, 21)    # the embedder's restype rewrite, on the same coverage
    self.assertEqual(int(covered[0].sum()), tokens)
    self.assertEqual(int((covered[0][:, None] & covered[0][None, :]).sum()), pairs)
    self.assertFalse(covered[1:].any())                # empty slots
    self.assertEqual(int(covered.any(-1).sum()), 1)    # `present`: one real template
    unresolved = [9, 10, 11, 12, 13]
    if unresolve:
      # The featuriser keeps the aligned residue's own restype; chai sees GAP.
      self.assertTrue((aatype[0, unresolved] != 21).all())
      np.testing.assert_array_equal(gapped[0, unresolved], 21)
    np.testing.assert_array_equal(gapped[0, covered[0]], aatype[0, covered[0]])
    np.testing.assert_array_equal(gapped[1:], 21)


if __name__ == '__main__':
  absltest.main()
