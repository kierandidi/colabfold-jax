"""Shared summaries and compact output work through the public writer."""

import dataclasses
import json
import numpy as np
import pytest
from alphafold3 import structure
from alphafold3.model import confidence_types, confidences, model, post_processing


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
  result = dataclasses.replace(result, predicted_structure=struc.copy_and_update_atoms(
      atom_b_factor=np.full(3, 80., np.float32)))
  result.metadata['has_confidence'] = True
  return result, struc


def test_aggregate_confidences_uses_atom_and_token_weights():
  full = dict(token_chain_ids=['B', 'A', 'A'], atom_chain_ids=['A', 'A', 'B'],
              atom_plddts=[60., 100., 90.], pae=[[1., 2., 4.], [5., 6., 8.], [7., 10., 12.]])
  summary = confidence_types.aggregate_confidences(full)
  assert summary == dict(chain_ids=['B', 'A'], chain_plddt=[.9, .8],
                         chain_pae=[1., 9.], chain_pair_pae=[[1., 3.], [6., 9.]],
                         overall_plddt=.8333, overall_pae=6.1111)
  assert confidence_types.aggregate_confidences(full, has_confidence=False)['overall_plddt'] is None


@pytest.mark.parametrize('full_outputs', [False, True])
def test_shared_writer_supports_compact_outputs(tmp_path, structure_only_result, full_outputs):
  from alphafold3 import inference
  from alphafold3.common import folding_input

  result, _ = structure_only_result
  fold_input = folding_input.Input(name='compact', rng_seeds=(1,), chains=[
      folding_input.ProteinChain(id='A', sequence='A', ptms=(), unpaired_msa='', paired_msa='', templates=())])
  results = [inference.ResultsForSeed(seed=1, inference_results=[result], full_fold_input=fold_input)]
  inference.write_outputs(results, tmp_path, 'compact', model_name='bioemu2',
                          save_full_outputs=full_outputs, save_terms_of_use=False)
  assert (tmp_path / 'compact_model.cif').is_file()
  assert (tmp_path / 'compact_summary_confidences.json').is_file()
  assert (tmp_path / 'compact_confidences.json').exists() == full_outputs
  assert (tmp_path / 'seed-1_sample-0').exists() == full_outputs
  if not full_outputs:
    assert json.loads((tmp_path / 'compact_physicality.json').read_text()) == result.metadata['physicality']


@pytest.mark.parametrize('full_outputs', [False, True])
@pytest.mark.parametrize('empty_seeds', [False, True])
def test_shared_writer_rejects_no_samples(tmp_path, full_outputs, empty_seeds):
  from alphafold3 import inference

  results = [] if empty_seeds else [inference.ResultsForSeed(
      seed=1, inference_results=[], full_fold_input=None)]
  with pytest.raises(ValueError, match='No inference samples'):
    inference.write_outputs(results, tmp_path, 'empty', model_name='bioemu2',
                            save_full_outputs=full_outputs, save_terms_of_use=False)


def test_compact_writer_skips_full_confidence_serialization(tmp_path, structure_only_result, monkeypatch):
  result, _ = structure_only_result

  def unexpected_full_json(_self):
    raise AssertionError('Compact output must not serialize full confidence arrays')

  monkeypatch.setattr(confidence_types.StructureConfidenceFull, 'to_json', unexpected_full_json)
  post_processing.write_output(result, tmp_path, name='compact', save_full_confidences=False)
  assert (tmp_path / 'compact_summary_confidences.json').is_file()
  assert not (tmp_path / 'compact_confidences.json').exists()
