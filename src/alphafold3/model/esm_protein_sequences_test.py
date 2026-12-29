"""Regression tests for alphafold3.model.esm.protein_sequences."""

import json
import pathlib

from absl.testing import absltest
from alphafold3.model import esm


class EsmProteinSequencesTest(absltest.TestCase):

  def test_protein_sequences_reads_json_and_masks_ptms_to_x(self):
    job = {
        'name': 'ptm_cli',
        'modelSeeds': [1],
        'sequences': [
            {
                'protein': {
                    'id': 'A',
                    'sequence': 'AMSGK',
                    'modifications': [
                        {'ptmType': 'SEP', 'ptmPosition': 3},
                        {'ptmType': 'MLY', 'ptmPosition': 5},
                    ],
                    'unpairedMsa': '',
                    'pairedMsa': '',
                    'templates': [],
                }
            },
            {
                'ligand': {
                    'id': 'B',
                    'ccdCodes': ['ATP'],
                }
            },
            {
                'protein': {
                    'id': 'C',
                    'sequence': 'ACDE',
                    'unpairedMsa': '',
                    'pairedMsa': '',
                    'templates': [],
                }
            },
        ],
        'dialect': 'alphafold3',
        'version': 2,
    }
    json_path = pathlib.Path(self.create_tempdir().full_path) / 'job.json'
    json_path.write_text(json.dumps(job))

    seqs, rows = esm.protein_sequences(str(json_path))
    self.assertEqual(seqs, ['AMXGX', 'ACDE'])
    self.assertEqual(rows, list(range(9)))
    # chai-1's ESM2 reads gemmi's parent letter where it has one (SEP -> S,
    # MLY -> K), as the fold path does.
    seqs, _ = esm.protein_sequences(str(json_path), family='esm2')
    self.assertEqual(seqs, ['AMSGK', 'ACDE'])

  def test_cli_json_matches_the_fold_path(self):
    # The cache the CLI writes is the rows a fold embeds: stub the tower and
    # compare the --json output with run_alphafold._embed_proteins.
    import numpy as np
    from unittest import mock
    import run_alphafold
    from alphafold3.common import folding_input

    job = {'name': 'cli', 'modelSeeds': [1], 'dialect': 'alphafold3', 'version': 2,
           'sequences': [{'protein': {'id': 'A', 'sequence': 'AMSGK',
                                      'modifications': [{'ptmType': 'SEP', 'ptmPosition': 3}],
                                      'unpairedMsa': '', 'pairedMsa': '', 'templates': []}}]}
    json_path = pathlib.Path(self.create_tempdir().full_path) / 'job.json'
    json_path.write_text(json.dumps(job))
    seen = []

    def fake_embed(seqs, *a, **k):
      seen.append(list(seqs))
      return np.arange(sum(map(len, seqs)), dtype=np.float32)[:, None]

    out = pathlib.Path(self.create_tempdir().full_path) / 'out.npz'
    with mock.patch.object(esm, 'embed', fake_embed):
      esm.main(['--json', str(json_path), '--out', str(out)])
      fold = run_alphafold._embed_proteins(
          folding_input.Input.from_json(json.dumps(job)), None, 'esmc')
    self.assertEqual(seen[0], seen[1])
    np.testing.assert_array_equal(np.load(out)['lm_hidden'], fold)


if __name__ == '__main__':
  absltest.main()
