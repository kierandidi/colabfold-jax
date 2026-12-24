"""JSON/CIF differential tests through the actual model feature transformations."""

import dataclasses
import json

import numpy as np
import pytest

pytest.importorskip('atomworks')
from atomworks.io import CIFWriteConfig, atom_array_to_file
from biotite.structure import BondType, concatenate
from biotite.structure.info import residue
from biotite.structure.io.pdbx import CIFCategory, CIFFile

from alphafold3.common import annotated_cif as ac, folding_input as fi, input_controls
from alphafold3.constants import decoded_ccd, residue_names
from alphafold3.data.featurisation import featurise_input
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features, template_policy

SEQUENCE = 'AKGSKAAGSKGA'
HIT = 'AKGSKAAGSKGG'


def _atoms(sequence=SEQUENCE, *, offset=0):
  parts = []
  for number, letter in enumerate(sequence, 1):
    atoms = residue(residue_names.PROTEIN_COMMON_ONE_TO_THREE[letter])
    atoms = atoms[(atoms.element != 'H') & (atoms.atom_name != 'OXT')]
    atoms.chain_id[:] = 'A'
    atoms.res_id[:] = number + offset
    atoms.coord += [number * 4, 0, 0]
    atoms.set_annotation('occupancy', np.ones(len(atoms)))
    atoms.set_annotation('b_factor', np.zeros(len(atoms)))
    parts.append(atoms)
  atoms = concatenate(parts)
  for number in range(1, len(sequence)):
    left = np.flatnonzero((atoms.res_id == number + offset) & (atoms.atom_name == 'C'))[0]
    right = np.flatnonzero((atoms.res_id == number + 1 + offset) & (atoms.atom_name == 'N'))[0]
    atoms.bonds.add_bond(left, right, BondType.SINGLE)
  return atoms


@pytest.fixture
def request_files(tmp_path):
  atom_array_to_file(_atoms(HIT), tmp_path / 'template.cif', config=CIFWriteConfig(
      id='external_template', include_entity_categories=True,
      extra_categories={'pdbx_audit_revision_history': {'revision_date': ['2020-01-01']}}))
  (tmp_path / 'unpaired.a3m').write_text(f'>query\n{SEQUENCE}\n>hit\n{HIT}\n')
  (tmp_path / 'paired.a3m').write_text(f'>query\n{SEQUENCE}\n>UniRef100_X TaxID=42\n{HIT}\n')
  return dict(unpairedMsaPath='unpaired.a3m', pairedMsaPath='paired.a3m', templates=[
      dict(mmcifPath='template.cif', queryIndices=list(range(12)), templateIndices=list(range(12)))])


def _json_input(fields, path, **extra):
  raw = dict(name='parity', dialect='alphafold3', version=4, modelSeeds=[7],
      sequences=[{'protein': dict(id='A', sequence=SEQUENCE, **fields)}], **extra)
  return fi.Input.from_json(json.dumps(raw), json_path=path)


def _features(inp, model):
  spec = model_registry.get(model)
  inp = model_features.prepare_input(inp, spec)
  ccd = decoded_ccd.get_ccd(user_ccd=inp.user_ccd)
  def raw():
    return featurise_input(inp, ccd, buckets=(64,), **model_registry.featurise_kwargs(spec))
  batch = raw()[0]
  model_features.check_template_features_supported(inp, batch)
  np.random.seed(7)
  return model_features.apply(batch, spec, fold_input=inp, refeaturise=raw,
                              has_msa=model_features.input_has_msa(inp), seed=7)


def _equal_features(left, right):
  assert left.keys() == right.keys()
  count = 0
  for key in left:
    a, b = np.asarray(left[key]), np.asarray(right[key])
    if a.dtype.kind in 'bifu':
      np.testing.assert_array_equal(a, b, err_msg=key)
      count += 1
  assert count > 40


@pytest.mark.parametrize('model', model_registry.MODEL_SPECS)
def test_full_json_cif_transport_model_features(tmp_path, request_files, model):
  spec = model_registry.get(model)
  fields = dict(unpairedMsa='', pairedMsa='', templates=[])
  if 'protein' in spec.msa_chain_types:
    fields = {k: v for k, v in request_files.items() if k != 'templates'} | {'templates': []}
  if spec.supports_templates:
    fields['templates'] = request_files['templates']
  inp = _json_input(fields, tmp_path / 'request.json')
  path = tmp_path / 'request.cif'
  ac.write_fold_input_cif(inp, path)
  reread = ac.annotated_cif_to_input(path, model=model)
  assert json.loads(reread.to_json()) == json.loads(inp.to_json())
  _equal_features(_features(inp, model), _features(reread, model))


@pytest.mark.parametrize('model', ['alphafold3', 'boltz2', 'chai1', 'protenix2', 'opendde_v2'])
def test_structural_controls_match_json_conditioning(tmp_path, request_files, model):
  path = tmp_path / 'input.cif'
  atom_array_to_file(_atoms(), path, config=CIFWriteConfig(include_entity_categories=True,
      extra_categories={input_controls.CATEGORY: input_controls.category({'chains': {'A': request_files}, 'modelSeeds': [7]})}))
  annotated = ac.annotated_cif_to_input(path, model=model)
  ordinary = _json_input(request_files, tmp_path / 'input.json')
  a, b = _features(annotated, model), _features(ordinary, model)
  # Topology and reference chemistry deliberately have their own policies.
  # Compare the conditioning actually consumed after each model's rewrites.
  keys = [k for k in a if any(word in k for word in ('msa', 'template', 'profile', 'deletion'))]
  assert keys
  for key in keys:
    np.testing.assert_array_equal(a[key], b[key], err_msg=key)


@pytest.mark.parametrize('seeds', [[1.5], [True], [1, 1], [], [-1], [2**32], ['1'], '12', None, [0, 2**32-1]])
def test_structural_control_seeds_are_unique_integers(tmp_path, seeds):
  path = tmp_path / 'input.cif'
  ac.write_annotated_cif(_atoms(), path, folding_controls={'modelSeeds': seeds})
  if seeds == [0, 2**32-1]:
    assert ac.annotated_cif_to_input(path).rng_seeds == tuple(seeds)
  else:
    with pytest.raises(ValueError, match='modelSeeds'):
      ac.annotated_cif_to_input(path)


def test_coordinate_and_external_template_policy_and_prepared_roundtrip(tmp_path, request_files):
  atoms = _atoms()
  atoms.set_annotation('condition_coordinate_1_atom', atoms.coord.copy())
  path, prepared = tmp_path / 'input.cif', tmp_path / 'prepared.cif'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True,
      extra_categories={input_controls.CATEGORY: input_controls.category({'chains': {'A': request_files}})}))
  inp = ac.annotated_cif_to_input(path, model='protenix2', rng_seeds=(7,), prepared_path=prepared)
  assert [t.coordinate_target for t in inp.protein_chains[0].templates] == [True, False]
  filtered = template_policy.apply(inp, {'prefilter': True})
  assert len(filtered.protein_chains[0].templates) == 2
  # A coordinate target cannot hide an external hit that the model discards.
  bad = dataclasses.replace(inp, chains=[fi.ProteinChain(id='A', sequence=SEQUENCE, ptms=(),
      unpaired_msa='', paired_msa='', templates=[inp.protein_chains[0].templates[0],
          fi.Template(mmcif=inp.protein_chains[0].templates[0].mmcif, query_to_template_map={i: i for i in range(12)})])])
  assert len(template_policy.apply(bad, {'prefilter': True}).protein_chains[0].templates) == 1
  # Prepared files inline resolved paths; moving/deleting source files is safe.
  for file in ('unpaired.a3m', 'paired.a3m', 'template.cif'):
    (tmp_path / file).unlink()
  reread = ac.annotated_cif_to_input(prepared, model='protenix2')
  left, right = json.loads(inp.to_json()), json.loads(reread.to_json())
  for a, b in zip(left['sequences'][0]['protein']['templates'],
                  right['sequences'][0]['protein']['templates'], strict=True):
    # AtomWorks stamps each newly exported template with wall-clock time.
    # Compare every CIF value except those export timestamps, then all JSON
    # controls and the full model features below (without numeric tolerances).
    def content(template):
      block = CIFFile.deserialize(template.pop('mmcif')).block
      return {(name, field): column.as_array(str).tolist()
              for name, category in block.items() for field, column in category.items()
              if (name, field) not in {('entry', 'time'), ('entry', 'date')}}
    assert content(a) == content(b)
  assert left == right
  _equal_features(_features(inp, 'protenix2'), _features(reread, 'protenix2'))


@pytest.mark.parametrize('model', ['boltz2', 'chai1', 'bioemu2'])
def test_constraints_use_sequence_positions_with_authored_numbering(tmp_path, model):
  constraints = [{'contact': dict(token1=['A', 2], token2=['A', 9], maxDistance=8)}]
  if model != 'bioemu2':
    constraints.append({'pocket': dict(binder='A', contacts=[['A', 3]], maxDistance=9)})
  path = tmp_path / 'input.cif'
  ac.write_annotated_cif(_atoms(offset=100), path, folding_controls={'constraints': constraints})
  inp = ac.annotated_cif_to_input(path, model=model, rng_seeds=(7,))
  ordinary = _json_input(dict(unpairedMsa='', pairedMsa='', templates=[]), path, constraints=constraints)
  a, b = _features(inp, model), _features(ordinary, model)
  keys = [k for k in a if any(word in k for word in ('restraint', 'contact_', 'pocket'))]
  assert keys
  for key in keys:
    np.testing.assert_array_equal(a[key], b[key], err_msg=key)


def test_crosslinks_keep_numbering_templates_and_topology(tmp_path):
  path = tmp_path / 'input.cif'
  atoms = _atoms(offset=100)
  atoms.set_annotation('condition_coordinate_1_atom', atoms.coord.copy())
  ac.write_annotated_cif(atoms, path, folding_controls={'crosslinks': [
      {'name': 'DSSO', 'residue_pairs': [[['A', 2], ['A', 5]]]}]})
  inp = ac.annotated_cif_to_input(path)
  expanded, dropped = inp.expand_crosslinks()
  assert not dropped and not expanded.crosslinks
  assert expanded.bonds_are_topology
  assert expanded.residue_numbering == inp.residue_numbering
  assert expanded.model_residue_numbering == inp.model_residue_numbering
  assert expanded.protein_chains[0] is inp.protein_chains[0]
  assert expanded.protein_chains[0].templates[0].coordinate_target
  assert {a for pair in expanded.bonded_atom_pairs[-2:] for a in pair if a[0] == 'A'} == {
      ('A', 102, 'NZ'), ('A', 105, 'NZ')}
  assert len(expanded.ligands) == 1
  assert expanded.expand_crosslinks()[0] is expanded


def test_sequence_smiles_and_search_null_roundtrip(tmp_path):
  inp = fi.Input.from_json(json.dumps(dict(name='sequence_only', dialect='alphafold3', version=4,
      modelSeeds=[11, 13], sequences=[{'protein': {'id': 'A', 'sequence': SEQUENCE}},
                                    {'ligand': {'id': 'L', 'smiles': 'CCO'}}])))
  path = tmp_path / 'sequence.cif.gz'
  ac.write_fold_input_cif(inp, path)
  reread = ac.annotated_cif_to_input(path)
  assert json.loads(reread.to_json()) == json.loads(inp.to_json())
  assert reread.protein_chains[0].unpaired_msa is None
  assert reread.protein_chains[0].templates is None
  assert reread.ligands[0].smiles == 'CCO'


@pytest.mark.parametrize('fields,error', [
    ({'sequence': 'AA'}, 'Unexpected JSON keys'),
    ({'unpairedMsa': '', 'unpairedMsaPath': 'x'}, 'use only one'),
    ({'pairedMsa': '>query\nAKGSKAAGSKGA\n>hit\nAA\n'}, 'aligned length'),
    ({'templates': [{'mmcif': 'data_x', 'queryIndices': [0, 1], 'templateIndices': [0]}]}, 'equal lengths'),
    ({'templates': [{'mmcif': 'data_x', 'queryIndices': [0, 0], 'templateIndices': [0, 1]}]}, 'unique'),
])
def test_controls_reject_malformed_and_structural_overrides(tmp_path, fields, error):
  path = tmp_path / 'input.cif'
  ac.write_annotated_cif(_atoms(), path, folding_controls={'chains': {'A': fields}})
  with pytest.raises(ValueError, match=error):
    ac.annotated_cif_to_input(path)


def test_controls_search_is_explicit(tmp_path):
  path = tmp_path / 'input.cif'
  ac.write_annotated_cif(_atoms(), path, folding_controls={'chains': {'A': {
      'unpairedMsa': None, 'pairedMsa': None, 'templates': None}}})
  inp = ac.annotated_cif_to_input(path)
  assert inp.protein_chains[0].unpaired_msa is None
  assert inp.protein_chains[0].paired_msa is None
  assert inp.protein_chains[0].templates is None


def test_json_mode_cannot_discard_structural_annotations(tmp_path):
  path = tmp_path / 'input.cif'
  inp = _json_input(dict(unpairedMsa='', pairedMsa='', templates=[]), path)
  ac.write_fold_input_cif(inp, path)
  cif = CIFFile.read(path)
  cif.block['condition_coordinate_1_atom'] = CIFCategory({'idx0': [0], 'val0': [1], 'val1': [2], 'val2': [3]})
  cif.write(path)
  with pytest.raises(ValueError, match='must contain only folding_input'):
    ac.annotated_cif_to_input(path)


@pytest.mark.parametrize('model', model_registry.AF2_SPECS)
def test_af2_json_and_structural_controls(tmp_path, request_files, model):
  from alphafold3.af2 import features
  path = tmp_path / 'input.cif'
  atom_array_to_file(_atoms(), path, config=CIFWriteConfig(include_entity_categories=True,
      extra_categories={input_controls.CATEGORY: input_controls.category({'chains': {'A': request_files}})}))
  annotated = ac.annotated_cif_to_input(path, model=model, rng_seeds=(7,))
  ordinary = _json_input(request_files, path)
  a, seq_a, _ = features.featurise_input(annotated, num_seq=4, num_templates=2)
  b, seq_b, _ = features.featurise_input(ordinary, num_seq=4, num_templates=2)
  assert seq_a == seq_b == SEQUENCE
  assert a.keys() == b.keys()
  for key in a:
    np.testing.assert_array_equal(a[key], b[key], err_msg=key)


def test_coordinate_targets_can_request_template_search(tmp_path):
  from alphafold3.data.featurisation import validate_fold_input
  path, prepared = tmp_path / 'input.cif', tmp_path / 'prepared.cif'
  atoms = _atoms()
  atoms.set_annotation('condition_coordinate_1_atom', atoms.coord.copy())
  ac.write_annotated_cif(atoms, path, folding_controls={'chains': {'A': {'templates': None}}})
  inp = ac.annotated_cif_to_input(path, prepared_path=prepared)
  assert inp.template_search_chains == ('A',)
  assert inp.protein_chains[0].templates[0].coordinate_target
  with pytest.raises(ValueError, match='search is pending'):
    validate_fold_input(inp)
  assert ac.annotated_cif_to_input(prepared).template_search_chains == ('A',)


@pytest.mark.parametrize('model', [*model_registry.MODEL_SPECS])
def test_internal_crop_preserves_source_positions(tmp_path, model):
  path, prepared = tmp_path / 'crop.cif', tmp_path / 'prepared.cif'
  full = _atoms(offset=100)
  keep = [1, 2, 3, 7, 8, 9]
  atoms = full[np.isin(full.res_id, 101 + np.array(keep))]
  codes = [residue_names.PROTEIN_COMMON_ONE_TO_THREE[a] for a in SEQUENCE]
  context = dict(residues=codes, indices=keep)
  ac.write_annotated_cif(atoms, path, folding_controls={
      'chains': {'A': {'proteinContext': context}}})
  inp = ac.annotated_cif_to_input(path, model=model, prepared_path=prepared)
  assert list(inp.residue_numbering['A']) == [102, 103, 104, 108, 109, 110]
  assert list(inp.model_residue_numbering['A']) == [1, 2, 3, 7, 8, 9]
  assert inp.protein_chains[0].sequence == ''.join(SEQUENCE[i] for i in keep)
  assert inp.protein_context == {'A': (tuple(codes), tuple(keep))}
  assert ac.annotated_cif_to_input(prepared, model=model).protein_context == inp.protein_context
  batch = _features(inp, model)
  assert np.count_nonzero(batch['seq_mask']) == len(keep)
  np.testing.assert_array_equal(batch['model_residue_index'][:6], [1, 2, 3, 7, 8, 9])


@pytest.mark.parametrize('context', [
    None, {}, {'residues': ['ALA', 'GLY'], 'indices': [0, 1], 'extra': 1},
    *[dict(residues=['ALA', 'GLY', 'ALA'], indices=indices) for indices in
      ([0], [0, 3], [-1, 1], [False, 1], [0, 0], [2, 1], [0, 2])],
    dict(residues=['ALA', 'GLY', 'bad'], indices=[0, 1]),
])
def test_invalid_crop_mapping_fails_before_tower(context, tmp_path):
  inp = fi.Input(name='crop', rng_seeds=[1], chains=[fi.ProteinChain(id='A', sequence='AG', ptms=[])])
  with pytest.raises(ValueError, match='proteinContext'):
    input_controls.apply(inp, {'chains': {'A': {'proteinContext': context}}}, path=tmp_path / 'input.cif')


def test_json_round_trip_keeps_distinct_contexts_for_identical_visible_chains(tmp_path):
  inp = fi.Input(name='crop', rng_seeds=[1], chains=[
      fi.ProteinChain(id=label, sequence='AG', ptms=[]) for label in 'ABCD'])
  common = dict(residues=['ALA', 'LYS', 'GLY'], indices=[0, 2])
  different = dict(residues=['ALA', 'SER', 'GLY'], indices=[0, 2])
  inp = input_controls.apply(inp, {'chains': {
      'A': {'proteinContext': common}, 'B': {'proteinContext': common},
      'C': {'proteinContext': different}}}, path=tmp_path / 'in.cif')
  serialized = json.loads(inp.to_json())
  assert [entry['protein']['id'] for entry in serialized['sequences']] == [['A', 'B'], 'C', 'D']
  assert fi.Input.from_json(inp.to_json()).protein_context == inp.protein_context
  serialized['sequences'][0]['protein']['proteinContext']['indices'] = [0, 1]
  with pytest.raises(ValueError, match='proteinContext'):
    fi.Input.from_json(json.dumps(serialized))


def test_crop_checks_source_identities_before_linked_residue_aliases(tmp_path):
  atoms = _atoms('CAC')
  atoms.bonds.add_bond(*np.flatnonzero(atoms.atom_name == 'SG'), BondType.SINGLE)
  context = dict(residues=['GLY', 'CYS', 'ALA', 'CYS'], indices=[1, 2, 3])
  path, prepared = tmp_path / 'input.cif', tmp_path / 'prepared.cif'
  ac.write_annotated_cif(atoms, path, folding_controls={
      'chains': {'A': {'proteinContext': context}}})
  inp = ac.annotated_cif_to_input(path, model='openbind0', prepared_path=prepared)
  assert inp.residue_type_aliases
  assert ac.annotated_cif_to_input(prepared, model='openbind0').protein_context == inp.protein_context
  assert fi.Input.from_json(inp.to_json()).protein_context == inp.protein_context


@pytest.mark.parametrize('model', ['esmfold2_1_fast', 'chai1'])
def test_asymmetric_homomer_crops_share_entity_id(tmp_path, model):
  codes = [residue_names.PROTEIN_COMMON_ONE_TO_THREE[a] for a in SEQUENCE]
  keep_a, keep_b = [0, 1, 2, 3], [2, 3, 4, 5, 6]
  full_a = _atoms()
  crop_a = full_a[np.isin(full_a.res_id, 1 + np.array(keep_a))]
  full_b = _atoms()
  full_b.chain_id[:] = 'B'
  full_b.coord += [0, 12, 0]
  crop_b = full_b[np.isin(full_b.res_id, 1 + np.array(keep_b))]
  chain_c = _atoms('GGG')
  chain_c.chain_id[:] = 'C'
  chain_c.coord += [0, 24, 0]
  path = tmp_path / 'homomer.cif'
  ac.write_annotated_cif(concatenate([crop_a, crop_b, chain_c]), path, folding_controls={'chains': {
      'A': {'proteinContext': dict(residues=codes, indices=keep_a)},
      'B': {'proteinContext': dict(residues=codes, indices=keep_b)},
  }})
  inp = ac.annotated_cif_to_input(path, model=model)
  batch = _features(inp, model)
  n = len(keep_a) + len(keep_b) + 3
  np.testing.assert_array_equal(batch['entity_id'][:n], [1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2])
  np.testing.assert_array_equal(batch['sym_id'][:n], [1, 1, 1, 1, 2, 2, 2, 2, 2, 1, 1, 1])
