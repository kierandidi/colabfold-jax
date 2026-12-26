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

    seqs = esm.protein_sequences(str(json_path))
    self.assertEqual(seqs, ['AMXGX', 'ACDE'])


if __name__ == '__main__':
  absltest.main()
