"""Confidence-free structures must not acquire zero-valued pLDDT on export."""

import dataclasses
import json

from alphafold3 import structure
from alphafold3.model import confidences
from alphafold3.model import model
from alphafold3.model import post_processing
from alphafold3.structure import mmcif
import numpy as np
import pytest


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
