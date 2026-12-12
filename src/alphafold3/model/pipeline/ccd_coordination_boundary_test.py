"""Model admission is stricter than generic CCD molecule round trips."""

import dataclasses
import gzip
import json
from pathlib import Path

from alphafold3.common import annotated_cif, ccd_coordination, folding_input
from alphafold3.constants import decoded_ccd
from alphafold3.cpp import cif_dict
from alphafold3.data import featurisation
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features, pipeline
import numpy as np
import pytest


def _ccd(code='TST', flag='Y', pi='N'):
  entry = {'data_': [code]}
  for key, value in {'id': code, 'name': code, 'type': 'NON-POLYMER',
      'formula': 'N Zn', 'mon_nstd_parent_comp_id': '?', 'pdbx_synonyms': '?',
      'formula_weight': '79.4'}.items():
    entry['_chem_comp.' + key] = [value]
  for key, value in {'comp_id': [code] * 2, 'atom_id': ['N1', 'ZN'],
      'type_symbol': ['N', 'ZN'], 'charge': ['0', '2'],
      'pdbx_leaving_atom_flag': ['N', 'N'],
      'pdbx_model_Cartn_x_ideal': ['0', '2'],
      'pdbx_model_Cartn_y_ideal': ['0', '0'],
      'pdbx_model_Cartn_z_ideal': ['0', '0']}.items():
    entry['_chem_comp_atom.' + key] = value
  for key, value in {'comp_id': code, 'atom_id_1': 'N1', 'atom_id_2': 'ZN',
      'value_order': 'SING', 'pdbx_aromatic_flag': 'N',
      'pdbx_metal_coordination_flag': flag, 'pdbx_metal_pi_flag': pi}.items():
    entry['_chem_comp_bond.' + key] = [value]
  return cif_dict.CifDict(entry).to_string()


def _input(kind='ligand', code='TST', flag='Y', pi='N', *, structural=True):
  if kind == 'ligand':
    chain = {'ligand': {'id': 'A', 'ccdCodes': [code]}}
  elif kind == 'protein':
    chain = {'protein': {'id': 'A', 'sequence': 'AGA', 'modifications': [
        {'ptmType': code, 'ptmPosition': 2}], 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}}
  elif kind in ('rna', 'dna'):
    chain = {kind: {'id': 'A', 'sequence': 'ACA', 'modifications': [
        {'modificationType': code, 'basePosition': 2}]}}
    if kind == 'rna':
      chain[kind]['unpairedMsa'] = ''
  elif kind in ('unused', 'sequence'):
    chain = {'protein': {'id': 'A', 'sequence': 'AG', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}}
  else:
    chain = {'ligand': {'id': 'A', 'smiles': 'CCO'}}
  inp = folding_input.Input.from_json(json.dumps({
      'name': 'metal_boundary', 'dialect': 'alphafold3', 'version': 4,
      'modelSeeds': [7], 'sequences': [chain], 'userCCD': _ccd(code, flag, pi)}))
  return dataclasses.replace(inp, bonds_are_topology=structural)


@pytest.mark.parametrize('model', [*model_registry.MODEL_SPECS, *model_registry.AF2_SPECS])
@pytest.mark.parametrize('kind', ['ligand', 'protein', 'rna', 'dna', 'sequence'])
def test_all_model_inputs_refuse_required_flagged_components(model, kind):
  inp = _input(kind, code='ALA' if kind == 'sequence' else 'TST')
  with pytest.raises(ValueError, match='model featurisation cannot preserve explicit CCD'):
    model_features.prepare_input(inp, model_registry.get(model))


@pytest.mark.parametrize('kind', ['ligand', 'protein', 'rna', 'dna'])
def test_direct_feature_entry_cannot_bypass_refusal(kind):
  inp = _input(kind)
  ccd = decoded_ccd.get_ccd(user_ccd=inp.user_ccd)
  with pytest.raises(ValueError, match='model featurisation cannot preserve explicit CCD'):
    featurisation.featurise_input(inp, ccd, buckets=(32,))


def test_required_unresolved_sequence_residue_is_checked_before_structure_build(monkeypatch):
  inp = dataclasses.replace(_input('protein'), residue_numbering={'A': (3, 6, 9)},
                            model_residue_numbering={'A': (1, 4, 7)})
  def no_structure(*args, **kwargs):
    raise AssertionError('Structure building must not run for unsupported chemistry')
  monkeypatch.setattr(folding_input.Input, 'to_structure', no_structure)
  processor = pipeline.WholePdbPipeline(config=pipeline.WholePdbPipeline.Config(buckets=(32,)))
  with pytest.raises(ValueError, match='TST: model featurisation'):
    processor.process_item(inp, np.random.RandomState(7), decoded_ccd.get_ccd(user_ccd=inp.user_ccd))


@pytest.mark.parametrize('kind', ['unused', 'smiles'])
def test_unused_inline_definition_does_not_block_input(kind):
  inp = _input(kind, structural=False)
  prepared = model_features.prepare_input(inp, model_registry.get('alphafold3'))
  assert prepared is inp
  # Exercise actual common feature construction, including the ordinary SMILES path.
  batch, = featurisation.featurise_input(inp, decoded_ccd.get_ccd(user_ccd=inp.user_ccd), buckets=(32,))
  assert np.asarray(batch['seq_mask']).sum() > 0
  control = dataclasses.replace(inp, user_ccd=None)
  expected, = featurisation.featurise_input(control, decoded_ccd.get_ccd(), buckets=(32,))
  assert batch.keys() == expected.keys()
  compared = 0
  for key in batch:
    value = np.asarray(batch[key])
    if value.dtype.kind == 'O':
      continue  # Structure/layout objects are outside this numeric-array control.
    assert np.array_equal(value, expected[key], equal_nan=value.dtype.kind in 'fc'), key
    compared += 1
  assert compared >= 50


@pytest.mark.parametrize('model', [*model_registry.MODEL_SPECS, *model_registry.AF2_SPECS])
def test_unused_definition_preserves_each_models_input_conventions(model):
  inp = _input('unused', structural=False)
  control = dataclasses.replace(inp, user_ccd=None)
  spec = model_registry.get(model)
  actual = json.loads(model_features.prepare_input(inp, spec).to_json())
  expected = json.loads(model_features.prepare_input(control, spec).to_json())
  actual.pop('userCCD', None)
  expected.pop('userCCD', None)
  assert actual == expected


def test_multiresidue_ligand_checks_every_requested_component():
  inp = _input()
  inp = dataclasses.replace(inp, chains=[folding_input.Ligand(id='A', ccd_ids=('GLY', 'TST'))])
  with pytest.raises(ValueError, match='TST: model featurisation'):
    model_features.prepare_input(inp, model_registry.get('alphafold3'))


def test_only_referenced_dictionary_entries_are_read():
  inp = _input('unused')
  class RequestedOnly:
    def __init__(self): self.requested = []
    def get(self, code):
      assert code in {'ALA', 'GLY'}, 'Read an unrelated dictionary component'
      self.requested.append(code)
      return {}
    def __iter__(self):
      raise AssertionError('Must not scan the shared dictionary')
  dictionary = RequestedOnly()
  ccd_coordination.validate_model_input(inp, dictionary)
  assert set(dictionary.requested) == {'ALA', 'GLY'}


@pytest.mark.parametrize(('flag', 'pi'), [('N', 'N'), ('?', '?'), ('.', '.')])
def test_nonaffirmative_flags_keep_existing_admission(flag, pi):
  inp = _input(flag=flag, pi=pi)
  assert model_features.prepare_input(inp, model_registry.get('alphafold3')) is inp


def test_explicit_pi_also_refuses():
  inp = _input(flag='N', pi='Y')
  with pytest.raises(ValueError, match='model featurisation cannot preserve explicit CCD'):
    model_features.prepare_input(inp, model_registry.get('alphafold3'))


@pytest.mark.parametrize('code', ['HEM', 'HEA', 'CLA'])
def test_flagged_ccd_refusal_only_applies_to_structural_input(code, tmp_path):
  path = (Path(__file__).parents[2] / 'common/test_data/metal_coordination'
          / f'{code}-metalcoord-2026.cif.gz')
  with gzip.open(path, 'rt') as handle:
    raw = handle.read()
  entry = cif_dict.from_string(raw)
  assert entry['_chem_comp_bond.pdbx_metal_coordination_flag'].count('Y') == 4
  if code in ('HEM', 'HEA'):
    iron = entry['_chem_comp_atom.atom_id'].index('FE')
    assert entry['_chem_comp_atom.charge'][iron] == '?'
  inp = dataclasses.replace(_input(), user_ccd=raw,
      chains=[folding_input.Ligand(id='L', ccd_ids=(code,))])
  with pytest.raises(ValueError, match=f'{code}: model featurisation'):
    model_features.prepare_input(inp, model_registry.get('alphafold3'))
  inp = dataclasses.replace(inp, bonds_are_topology=False)
  assert model_features.prepare_input(inp, model_registry.get('alphafold3')) is inp
  path = tmp_path / 'input.cif'
  annotated_cif.write_fold_input_cif(inp, path)
  restored = annotated_cif.annotated_cif_to_input(path)
  assert not restored.bonds_are_topology
  assert restored.to_json() == inp.to_json()
  batch, = featurisation.featurise_input(inp, decoded_ccd.get_ccd(user_ccd=raw), buckets=(128,))
  assert batch['seq_mask'].sum() > 0
