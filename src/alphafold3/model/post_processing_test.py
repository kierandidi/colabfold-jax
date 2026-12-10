# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the
# License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# To request access to the AlphaFold 3 model parameters, follow the process set
# out at https://github.com/google-deepmind/alphafold3. You may only use these
# if received directly from Google. Use is subject to terms of use available at
# https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md

import os

from absl.testing import absltest
from absl.testing import parameterized
from alphafold3 import structure
from alphafold3.common import resources
from alphafold3.model import confidence_types
from alphafold3.model import model
from alphafold3.model import post_processing
from alphafold3.structure import mmcif
from etils import epath
import numpy as np
import zstandard
import dataclasses
import json
from alphafold3.model import confidences
import pytest

_DATA_ROOT = resources.ROOT / 'test_data/miniature_databases/pdb_mmcif'


def _create_structure(protein_name: str, ligand: bool) -> structure.Structure:
  cif_path = os.path.join(_DATA_ROOT, f'{protein_name}.cif')
  cif_str = resources.open_resource(cif_path, mode='rt').read()
  struc = structure.from_mmcif(cif_str, fix_arginines=True, include_bonds=False)
  return struc.filter_to_entity_type(protein=True, ligand=ligand)


class PostProcessingTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()

    self.inference_result = model.InferenceResult(
        predicted_structure=_create_structure(
            protein_name='6d0i', ligand=False
        ),
        numerical_data={
            'full_pde': np.zeros((6, 6), dtype=np.float32),
            'full_pae': np.zeros((6, 6), dtype=np.float32),
            'contact_probs': np.zeros((6, 6), dtype=np.float32),
        },
        metadata={
            'predicted_distance_error': 0.0,
            'predicted_dist': np.zeros((6, 6), dtype=np.float32),
            'ranking_score': 0.0,
            'fraction_disordered': 0.0,
            'has_clash': False,
            'chain_pair_pde_mean': np.zeros((4, 4), dtype=np.float64),
            'chain_pair_pde_min': np.zeros((4, 4), dtype=np.float64),
            'intra_chain_single_pde': np.array([0.0, 0.0, 0.0, 0.0]),
            'cross_chain_single_pde': np.array([0.0, 0.0, 0.0, 0.0]),
            'chain_pair_pae_mean': np.zeros((4, 4), dtype=np.float64),
            'chain_pair_pae_min': np.zeros((4, 4), dtype=np.float64),
            'chain_pair_iptm': np.zeros((4, 4), dtype=np.float64),
            'ptm': 0.0,
            'iptm': 0.0,
            'iptm_ichain': np.array([0.0, 0.0, 0.0, 0.0]),
            'iptm_xchain': np.array([0.0, 0.0, 0.0, 0.0]),
            'token_chain_ids': ['A', 'A', 'B', 'B', 'C', 'D'],  # pyrefly: ignore[bad-assignment]
            'token_res_ids': [1, 2, 1, 2, 1, 1],  # pyrefly: ignore[bad-assignment]
        },
        debug_outputs={},
    )
    self._output_dir = epath.Path(self.create_tempdir())

  @parameterized.named_parameters(
      dict(
          testcase_name='compress',
          compress=True,
          cif_path='model.cif.zst',
          confidences_path='confidences.json.zst',
          opener=zstandard.open,
          keep_license=True,
      ),
      dict(
          testcase_name='no_compress',
          compress=False,
          cif_path='model.cif',
          confidences_path='confidences.json',
          opener=open,
          keep_license=True,
      ),
      dict(
          testcase_name='no_keep_license',
          compress=False,
          cif_path='model.cif',
          confidences_path='confidences.json',
          opener=open,
          keep_license=False,
      ),
  )
  def test_write_output(
      self,
      compress: bool,
      cif_path: str,
      confidences_path: str,
      opener,
      keep_license: bool,
  ):
    post_processing.write_output(
        self.inference_result,
        output_dir=self._output_dir,
        terms_of_use='ALPHAFOLD 3 OUTPUT TERMS OF USE',
        compress=compress,
        keep_license=keep_license,
    )

    with self.subTest('expected_files'):
      self.assertSameElements(
          os.listdir(self._output_dir),
          [
              cif_path,
              'summary_confidences.json',
              confidences_path,
              'TERMS_OF_USE.md',
          ],
      )

    with self.subTest('cif_file'):
      with opener(self._output_dir / cif_path, 'rt') as f:
        pred_cif = f.read()
      pred_cif_dict = mmcif.from_string(pred_cif)
      self.assertEqual(pred_cif_dict['_entry.id'], ['6D0I'])
      license_text = 'Non-commercial use only'
      comment_text = 'By using this file you agree to the legally binding terms'
      if keep_license:
        self.assertIn(license_text, pred_cif)
        self.assertIn(comment_text, pred_cif)
      else:
        self.assertNotIn(license_text, pred_cif)
        self.assertNotIn(comment_text, pred_cif)

    with self.subTest('summary_file'):
      with open(self._output_dir / 'summary_confidences.json', 'rt') as f:
        pred_summary = f.read()
      structure_confidence_summary = (
          confidence_types.StructureConfidenceSummary.from_json(pred_summary)
      )
      self.assertEqual(structure_confidence_summary.ptm, 0.0)
      self.assertEqual(structure_confidence_summary.iptm, 0.0)
      self.assertEqual(structure_confidence_summary.ranking_score, 0.0)

    with self.subTest('full_data_file'):
      with opener(self._output_dir / confidences_path, 'rt') as f:
        pred_full_data = f.read()
      full_data = confidence_types.StructureConfidenceFull.from_json(
          pred_full_data
      )
      self.assertEqual(set(full_data.atom_chain_ids), {'A', 'B', 'C', 'D'})

    with self.subTest('terms_of_use_file'):
      with open(self._output_dir / 'TERMS_OF_USE.md', 'rt') as f:
        terms_of_use = f.read()
      self.assertEqual(terms_of_use, 'ALPHAFOLD 3 OUTPUT TERMS OF USE')

  def test_write_embeddings(self):
    mock_embeddings = {'a': np.array([1, 2, 3]), 'b': np.array([4, 5, 6])}
    post_processing.write_embeddings(
        mock_embeddings,
        output_dir=self._output_dir,
        name='test',
    )

    npz_path = self._output_dir / 'test_embeddings.npz'
    self.assertTrue(os.path.exists(npz_path))
    with np.load(npz_path) as data:
      self.assertCountEqual(data.files, ['a', 'b'])
      np.testing.assert_array_equal(data['a'], mock_embeddings['a'])
      np.testing.assert_array_equal(data['b'], mock_embeddings['b'])

  @parameterized.named_parameters(
      ('keep_license', True), ('discard_license', True)
  )
  def test_post_process_inference_result(self, keep_license: bool):
    result = post_processing.post_process_inference_result(
        self.inference_result, keep_license=keep_license
    )

    with self.subTest('cif file'):
      pred_cif_dict = mmcif.from_string(result.cif)
      self.assertEqual(pred_cif_dict['_entry.id'], ['6D0I'])
      cif_str = result.cif.decode('utf-8')
      comment_str = 'By using this file you agree to the legally binding terms'
      if keep_license:
        self.assertIn(comment_str, cif_str)
      else:
        self.assertNotIn(comment_str, cif_str)
    with self.subTest('summary file'):
      structure_confidence_summary = (
          confidence_types.StructureConfidenceSummary.from_json(
              result.structure_confidence_summary_json.decode('utf-8')
          )
      )
      self.assertEqual(structure_confidence_summary.ptm, 0.0)
      self.assertEqual(structure_confidence_summary.iptm, 0.0)
      self.assertEqual(structure_confidence_summary.ranking_score, 0.0)
    with self.subTest('full data file'):
      full_data = confidence_types.StructureConfidenceFull.from_json(
          result.structure_full_data_json.decode('utf-8')
      )
      self.assertEqual(set(full_data.atom_chain_ids), {'A', 'B', 'C', 'D'})
    with self.subTest('mean conf1d'):
      self.assertAlmostEqual(result.mean_confidence_1d, 18.052, places=3)

# This fork's own tests: Confidence-free structures must not acquire zero-valued pLDDT on export.
@pytest.fixture
def structure_only_result(monkeypatch):
  struc = structure.from_atom_arrays(
      name='structure_only', res_id=np.array([3, 3, 3], np.int32),
      chain_id=np.array(['A'] * 3, object),
      res_name=np.array(['ALA'] * 3, object),
      atom_name=np.array(['N', 'CA', 'C'], object),
      atom_element=np.array(['N', 'C', 'C'], object),
      atom_x=np.array([1., 2., 3.], np.float32),
      atom_y=np.array([4., 5., 6.], np.float32),
      atom_z=np.array([7., 8., 9.], np.float32))
  monkeypatch.setattr(confidences, 'has_clash', lambda _: False)
  monkeypatch.setattr(confidences, 'fraction_disordered', lambda _: 0.25)
  result = next(model._structure_only_results(
      {'distogram': {'contact_probs': np.array([[0.75]], np.float32)},
       '__identifier__': b'bioemu2'},
      structure.stack([struc]), 1, ['A'], np.array([3])))
  result.metadata['physicality'] = {'status': 'passed', 'stats': {'bond_max': 1.4}}
  return result, struc


def test_structure_only_confidence_is_missing_in_json_and_cif(structure_only_result):
  result, original = structure_only_result
  assert result.metadata['has_confidence'] is False
  np.testing.assert_array_equal(result.predicted_structure.coords, original.coords)

  processed = post_processing.post_process_inference_result(result)
  full = json.loads(processed.structure_full_data_json)
  summary = json.loads(processed.structure_confidence_summary_json)
  assert full['atom_plddts'] == [None] * 3
  assert full['pae'] == [[None]]
  assert full['contact_probs'] == [[0.75]]
  assert summary['fraction_disordered'] == 0.25
  assert summary['has_clash'] == 0.
  assert summary['ptm'] is None
  assert np.isnan(processed.mean_confidence_1d)
  written = mmcif.from_string(processed.cif.decode())
  assert list(written['_atom_site.B_iso_or_equiv']) == ['?'] * 3
  assert not any(key.startswith('_ma_qa_metric') for key in written)
  assert result.metadata['physicality']['stats'] == {'bond_max': 1.4}


def test_confidence_head_values_remain_present(structure_only_result):
  result, original = structure_only_result
  metadata = {k: v for k, v in result.metadata.items() if k != 'has_confidence'}
  result = dataclasses.replace(result, metadata=metadata,
      predicted_structure=original.copy_and_update_atoms(
          atom_b_factor=np.full(3, 80., np.float32)))
  processed = post_processing.post_process_inference_result(result)
  assert json.loads(processed.structure_full_data_json)['atom_plddts'] == [80.] * 3
  assert processed.mean_confidence_1d == 80.
  written = mmcif.from_string(processed.cif.decode())
  assert list(written['_ma_qa_metric_global.metric_value']) == ['80.00']

if __name__ == '__main__':
  absltest.main()
