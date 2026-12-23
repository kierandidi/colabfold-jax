"""Raw input guards and public publication preserve authored chemistry."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('atomworks')
from alphafold3.common import annotated_cif
from atomworks.io import CIFWriteConfig, atom_array_to_file
from atomworks.enums import ChainType
from atomworks.io.utils.io_utils import read_any
from biotite.structure import concatenate
from biotite.structure.info import residue
from biotite.structure.io.pdb import PDBFile
from biotite.structure.io.pdbx import CIFCategory, CIFFile


@pytest.mark.parametrize('case', [
    'non_leaving_reference', 'authored_terminal', 'coordinate_only_terminal',
    'internal', 'internal_extra_h', 'swapped_h', 'cross_residue_h',
    'double_h_bond', 'missing_h_parent', 'missing_heavy_neighbor', 'missing_remote_heavy', 'unknown_parent_bond',
    'missing_previous_c', 'extra_h_missing_previous_c', 'extra_h_missing_ca',
    'unknown_h_name', 'h_element', 'h_isotope', 'h_charge', 'parent_charge',
    'lys_implicit_charge', 'lys_explicit_charge', 'lys_zero_charge', 'lys_changed_charge',
    'arg_explicit_charge', 'nh4_explicit_charge', 'nh4_zero_charge', 'phe_aromatic',
])
def test_catalogue_hydrogens_require_parent_attachment_and_valence(case):
  from alphafold3.common import structure_io
  from atomworks.io.utils.ccd import get_ccd_component_from_biotite
  from biotite.structure import BondType
  code = {'lys': 'LYS', 'arg': 'ARG', 'nh4': 'NH4', 'phe': 'PHE'}.get(case.split('_')[0], 'ALA')
  reference = get_ccd_component_from_biotite(code).copy()
  atoms = reference.copy()
  if case not in ('authored_terminal', 'coordinate_only_terminal'):
    atoms = atoms[~((atoms.element == 'H') & atoms.is_leaving_atom)]
  atoms.chain_id[:] = 'A'
  atoms.res_id[:] = 1
  if case in ('internal', 'internal_extra_h', 'cross_residue_h', 'missing_previous_c',
              'extra_h_missing_previous_c', 'extra_h_missing_ca'):
    first = atoms[~np.isin(atoms.atom_name, ('OXT', 'HXT'))]
    second = reference[reference.atom_name != 'HXT'] if case in (
        'internal_extra_h', 'extra_h_missing_previous_c', 'extra_h_missing_ca') else atoms
    second = second.copy()
    second.chain_id[:] = 'A'
    second.res_id[:] = 2
    atoms = concatenate([first, second])
    carbon = int(np.flatnonzero((atoms.res_id == 1) & (atoms.atom_name == 'C'))[0])
    nitrogen = int(np.flatnonzero((atoms.res_id == 2) & (atoms.atom_name == 'N'))[0])
    atoms.bonds.add_bond(carbon, nitrogen, BondType.SINGLE)
    if case in ('missing_previous_c', 'extra_h_missing_previous_c'):
      atoms = atoms[~((atoms.res_id == 1) & (atoms.atom_name == 'C'))]
    elif case == 'extra_h_missing_ca':
      atoms = atoms[~((atoms.res_id == 2) & np.isin(atoms.atom_name, ('CA', 'HA')))]
  def index(name, residue=1):
    return int(np.flatnonzero((atoms.atom_name == name) & (atoms.res_id == residue))[0])
  if case == 'swapped_h':
    atoms.bonds.remove_bond(index('N'), index('H'))
    atoms.bonds.remove_bond(index('CB'), index('HB1'))
    atoms.bonds.add_bond(index('CB'), index('H'), BondType.SINGLE)
    atoms.bonds.add_bond(index('N'), index('HB1'), BondType.SINGLE)
  elif case == 'cross_residue_h':
    for residue in (1, 2):
      atoms.bonds.remove_bond(index('N', residue), index('H', residue))
      atoms.bonds.add_bond(index('N', 3 - residue), index('H', residue), BondType.SINGLE)
  elif case == 'double_h_bond':
    atoms.bonds.add_bond(index('N'), index('H'), BondType.DOUBLE)
  elif case == 'unknown_parent_bond':
    atoms.bonds.add_bond(index('N'), index('CA'), BondType.ANY)
  elif case == 'missing_h_parent':
    atoms = atoms[atoms.atom_name != 'N']
  elif case == 'missing_heavy_neighbor':
    atoms = atoms[~np.isin(atoms.atom_name, ('CA', 'HA'))]
  elif case == 'missing_remote_heavy':
    atoms = atoms[atoms.atom_name != 'O']
  elif case == 'unknown_h_name':
    atoms.atom_name[index('H')] = 'HXEX'
  elif case in ('h_element', 'h_isotope'):
    atoms.element[index('H')] = 'C' if case == 'h_element' else 'D'
  charges = [None] * len(atoms)
  if case.endswith('explicit_charge'):
    charges = list(map(int, atoms.charge))
  elif case == 'h_charge':
    charges[index('H')] = 1
  elif case == 'parent_charge':
    charges[index('N')] = 1
  elif case in ('lys_zero_charge', 'lys_changed_charge'):
    charges[index('NZ')] = 0 if case == 'lys_zero_charge' else 2
  elif case == 'nh4_zero_charge':
    charges[index('N')] = 0
  accepted = case in ('non_leaving_reference', 'authored_terminal', 'internal', 'missing_remote_heavy', 'lys_implicit_charge',
                      'lys_explicit_charge', 'arg_explicit_charge', 'nh4_explicit_charge', 'phe_aromatic')
  block = None
  if case == 'authored_terminal':
    block = CIFFile.deserialize(atom_array_to_file(atoms, config=CIFWriteConfig(
        include_entity_categories=True, ccd_entries={code: reference}))).block
  original = atoms.copy()
  if accepted:
    structure_io._validate_structure_chemistry(atoms, block, charges)
  else:
    with pytest.raises(ValueError, match='atom_site chemistry|Cannot validate catalogue hydrogen context'):
      structure_io._validate_structure_chemistry(atoms, block, charges)
  for field in ('coord', 'charge', 'atom_name', 'element'):
    np.testing.assert_array_equal(getattr(atoms, field), getattr(original, field))
  np.testing.assert_array_equal(atoms.bonds.as_array(), original.bonds.as_array())


@pytest.mark.parametrize('flags', ['absent', 'unknown'])
def test_catalogue_hydrogen_requires_supported_leaving_flags(flags):
  from alphafold3.common import structure_io
  reference = structure_io._catalogue_references('ALA', include_hydrogens=True)[0].copy()
  atoms = reference[~((reference.element == 'H') & reference.is_leaving_atom)]
  indices = list(map(int, np.flatnonzero(atoms.element == 'H')))
  if flags == 'absent':
    reference.del_annotation('is_leaving_atom')
  else:
    reference.set_annotation('is_leaving_atom', np.full(len(reference), '?'))
  assert not structure_io._hydrogens_match_reference(atoms, reference, indices)


def _source(tmp_path, suffix='.cif'):
  atoms = residue('ALA')
  atoms = atoms[(atoms.element != 'H') & (atoms.atom_name != 'OXT')]
  atoms.chain_id[:] = 'A'
  atoms.res_id[:] = 1
  path = tmp_path / ('input' + suffix)
  atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True))
  return atoms, path


@pytest.mark.parametrize('change,match', [
    ('multiple_models', 'Multiple structure models'),
    ('variable_models', 'Multiple structure models'),
    ('duplicate_atom', 'Duplicate chem_comp_atom'),
    ('conflicting_bond', 'Conflicting chem_comp_bond'),
    ('invalid_stereo', 'Invalid chem_comp_atom stereochemistry'),
    ('duplicate_site', 'ambiguous atom identities'),
    ('absent_chain', 'refers to absent chains'),
    ('missing_reference', 'needs a readable file'),
    ('site_charge', 'atom_site chemistry'),
])
def test_raw_guards(tmp_path, change, match):
  atoms, path = _source(tmp_path)
  if change in ('multiple_models', 'variable_models'):
    second = atoms.copy()
    second.res_id[:] = 2
    if change == 'variable_models':
      second = concatenate([atoms, second])
    atom_array_to_file([atoms, second], path, model_ids=[5, 12])
  cif = CIFFile.read(path)
  block = cif.block
  if change in ('duplicate_atom', 'conflicting_bond'):
    name = 'chem_comp_atom' if change == 'duplicate_atom' else 'chem_comp_bond'
    table = block[name]
    block[name] = CIFCategory({key: np.concatenate([value.as_array(str), value.as_array(str)[:1]])
                              for key, value in table.items()})
    if change == 'conflicting_bond':
      values = block[name]['value_order'].as_array(str)
      values[-1] = 'trip' if values[0].lower() != 'trip' else 'sing'
      block[name]['value_order'] = values
  elif change == 'invalid_stereo':
    values = np.full(block['chem_comp_atom'].row_count, 'N')
    values[0] = 'X'
    block['chem_comp_atom']['pdbx_stereo_config'] = values
  elif change == 'duplicate_site':
    values = block['atom_site']['label_atom_id'].as_array(str)
    values[1] = values[0]
    block['atom_site']['label_atom_id'] = values
  elif change in ('absent_chain', 'missing_reference'):
    block['msa_paths_by_chain_id'] = CIFCategory({'B' if change == 'absent_chain' else 'A': 'missing.a3m'})
  elif change == 'site_charge':
    values = block['atom_site']['pdbx_formal_charge'].as_array(str)
    values[0] = '4'
    block['atom_site']['pdbx_formal_charge'] = values
  cif.write(path)
  with pytest.raises(ValueError, match=match):
    annotated_cif.read_annotated_structure(path)


@pytest.mark.parametrize('suffix', ['.cif', '.bcif'])
@pytest.mark.parametrize('model_column', ['explicit', 'implicit', 'ambiguous', 'alternate'])
def test_cif_atom_identity_does_not_depend_on_serials(tmp_path, suffix, model_column):
  atoms, path = _source(tmp_path, suffix)
  cif = read_any(path)
  cif.block['atom_site']['id'] = ['1'] * len(atoms)
  category = type(cif.block['atom_site'])
  cif.block['condition_coordinate_1_atom'] = category({
      'idx0': [0], **{f'val{i}': [float(atoms.coord[0, i])] for i in range(3)}})
  msa = tmp_path / 'query.a3m'
  msa.write_text('>query\nA\n')
  cif.block['msa_paths_by_chain_id'] = category({'A': ['query.a3m']})
  if model_column == 'alternate':
    sites = cif.block['atom_site']
    extend = lambda values: np.concatenate([values, values[:1]])
    # BinaryCIF missing values are masks, not literal '?' strings.
    cif.block['atom_site'] = category({
        key: type(value)(extend(value.data.array), mask=(
            None if value.mask is None else extend(value.mask.array)))
        if suffix == '.bcif' else extend(value.as_array(str))
        for key, value in sites.items()})
    altloc = np.full(len(atoms) + 1, '.')
    altloc[0], altloc[-1] = 'A', 'B'
    cif.block['atom_site']['label_alt_id'] = altloc
  cif.write(path)
  expected = annotated_cif.read_annotated_structure(path).atom_array
  if model_column != 'explicit':
    del cif.block['atom_site']['pdbx_PDB_model_num']
  if model_column == 'ambiguous':
    names = cif.block['atom_site']['label_atom_id'].as_array(str)
    names[1] = names[0]
    cif.block['atom_site']['label_atom_id'] = names
  cif.write(path)
  original_bytes = path.read_bytes()
  if model_column == 'ambiguous':
    with pytest.raises(ValueError, match='ambiguous atom identities'):
      annotated_cif.read_annotated_structure(path)
  else:
    parsed = annotated_cif.read_annotated_structure(path)
    np.testing.assert_array_equal(parsed.atom_array.atom_name, atoms.atom_name)
    assert parsed.atom_array.get_annotation_categories() == expected.get_annotation_categories()
    for name in expected.get_annotation_categories():
      np.testing.assert_array_equal(parsed.atom_array.get_annotation(name), expected.get_annotation(name))
    np.testing.assert_array_equal(parsed.atom_array.coord, expected.coord)
    np.testing.assert_array_equal(parsed.atom_array.bonds.as_array(), expected.bonds.as_array())
    assert parsed.references['msa_paths_by_chain_id'] == {'A': msa.resolve()}
    assert ('pdbx_PDB_model_num' in parsed.cif_block['atom_site']) == (model_column == 'explicit')
  assert path.read_bytes() == original_bytes


def test_duplicate_pdb_serials(tmp_path):
  atoms, _ = _source(tmp_path)
  pdb = PDBFile()
  pdb.set_structure(atoms)
  lines = list(pdb.lines)
  records = [i for i, line in enumerate(lines) if line.startswith(('ATOM  ', 'HETATM'))]
  line = lines[records[1]]
  lines[records[1]] = line[:6] + lines[records[0]][6:11] + line[11:]
  path = tmp_path / 'duplicate.pdb'
  path.write_text('\n'.join(lines) + '\n')
  with pytest.raises(ValueError, match='PDB atom serials'):
    annotated_cif.read_annotated_structure(path)


def test_reader_returns_materialized_asymmetric_unit(tmp_path):
  atoms, path = _source(tmp_path)
  cif = CIFFile.read(path)
  cif.block['pdbx_struct_assembly'] = CIFCategory({'id': ['1'], 'details': ['dimer']})
  cif.block['pdbx_struct_assembly_gen'] = CIFCategory({
      'assembly_id': ['1'], 'oper_expression': ['1,2'], 'asym_id_list': ['A']})
  operators = {'id': ['1', '2'], 'type': ['identity operation', 'crystal symmetry operation']}
  for i in range(1, 4):
    operators[f'vector[{i}]'] = [0., 20. if i == 1 else 0.]
    for j in range(1, 4):
      operators[f'matrix[{i}][{j}]'] = [float(i == j)] * 2
  cif.block['pdbx_struct_oper_list'] = CIFCategory(operators)
  cif.write(path)
  parsed = annotated_cif.read_annotated_structure(path)
  assert len(parsed.atom_array) == len(atoms)
  np.testing.assert_allclose(parsed.atom_array.coord, atoms.coord, atol=.001)
  assert 'pdbx_struct_assembly' in parsed.cif_block


@pytest.mark.parametrize('suffix', ['.cif', '.cif.gz', '.cif.zst'])
def test_published_references_and_complete_ccd(tmp_path, suffix):
  atoms, _ = _source(tmp_path)
  ligand = residue('NAG')
  ligand = ligand[ligand.element != 'H']
  ligand.chain_id[:] = 'B'
  source = concatenate([atoms, ligand])
  msa = tmp_path / 'a.a3m'
  msa.write_text('>query\nA\n')
  output = tmp_path / ('published' + suffix)
  annotated_cif.write_annotated_cif(source, output, msa_paths_by_chain_id={'A': msa})
  parsed = annotated_cif.read_annotated_structure(output)
  assert parsed.references['msa_paths_by_chain_id'] == {'A': msa.resolve()}
  np.testing.assert_array_equal(parsed.atom_array.atom_name, source.atom_name)
  assert 'NAG' in parsed.cif_block['chem_comp_atom']['comp_id'].as_array(str)


@pytest.mark.parametrize('suffix', ['.cif', '.bcif'])
@pytest.mark.parametrize('mask', [1, 2], ids=['inapplicable', 'unknown'])
@pytest.mark.parametrize('field', [
    'index', 'group', 'partial', 'unset', 'internal', 'fallback', 'origin',
])
def test_masked_template_fields(tmp_path, suffix, mask, field):
  _, path = _source(tmp_path, suffix)
  cif = read_any(path)
  category = type(cif.block['atom_site'])
  column = type(cif.block['atom_site']['id'])

  def scalar(value, missing=False):
    return column([value], mask=[mask if missing else 0])

  # Atom 0 and (0, 0, 0) are valid. A missing value must not select either.
  internal = field in ('internal', 'fallback')
  if internal or field == 'group':
    cif.block['condition_CoordinateGroup_1_atom'] = category({
        'idx0': [0], 'val': scalar(7 if internal else 0, field == 'group')})
  kind = 'InternalCoordinate' if internal else 'coordinate'
  cif.block[f'condition_{kind}_1_atom'] = category({
      'idx0': scalar(0, field == 'index'),
      **{f'val{i}': scalar(0., field in ('unset', 'fallback') or
                           (i == 1 and field in ('partial', 'internal')))
         for i in range(3)}})
  cif.write(path)
  if field in ('index', 'group', 'partial', 'internal'):
    with pytest.raises(ValueError, match='indices|group|Partially|incomplete'):
      annotated_cif.annotated_cif_to_input(path)
    return
  templates = annotated_cif.annotated_cif_to_input(path).protein_chains[0].templates
  if field == 'unset':
    assert not templates
    return
  template, = templates
  sites = CIFFile.deserialize(template.mmcif).block['atom_site']
  xyz = [sites[f'Cartn_{axis}'].as_array(float)[0] for axis in 'xyz']
  expected = [0., 0., 0.] if field == 'origin' else [
      cif.block['atom_site'][f'Cartn_{axis}'].as_array(float)[0] for axis in 'xyz']
  np.testing.assert_allclose(xyz, expected, atol=.001)


@pytest.mark.parametrize('payload', ['saved', 'fallback', 'partial', 'mixed'])
def test_raw_internal_coordinate_normalization(tmp_path, payload):
  atoms, path = _source(tmp_path)
  selected = np.isin(atoms.atom_name, ['N', 'CA', 'C', 'O'])
  indices = np.flatnonzero(selected)
  targets = atoms.coord[indices] + [12, -5, 2]
  cif = CIFFile.read(path)
  groups = np.full(len(indices), 7)
  if payload == 'mixed':
    groups[-1] = 8
  cif.block['condition_CoordinateGroup_1_atom'] = CIFCategory({'idx0': indices, 'val': groups})
  if payload != 'fallback':
    if payload == 'partial':
      targets[0, 0] = np.nan
    cif.block['condition_InternalCoordinate_1_atom'] = CIFCategory({
        'idx0': indices, **{f'val{i}': targets[:, i] for i in range(3)}})
  cif.write(path)
  if payload in ('partial', 'mixed'):
    with pytest.raises(ValueError, match='incomplete targets|multiple independent coordinate frames'):
      annotated_cif.annotated_cif_to_input(path)
    return
  result = annotated_cif.annotated_cif_to_input(path, rng_seeds=(1,))
  template, = result.protein_chains[0].templates
  sites = CIFFile.deserialize(template.mmcif).block['atom_site']
  observed = np.column_stack([sites[f'Cartn_{axis}'].as_array(float) for axis in 'xyz'])
  np.testing.assert_allclose(observed, targets if payload == 'saved' else atoms.coord[indices], atol=.001)


@pytest.mark.parametrize('code,names', [('SEP', ['P']), ('SEP', ['N', 'CA', 'C', 'O', 'P']),
                                       ('MSE', ['N', 'CA', 'C', 'O', 'SE'])])
def test_template_selection_keeps_encodable_ptm_atoms(tmp_path, code, names):
  atoms = residue(code)
  atoms = atoms[(atoms.element != 'H') & (atoms.atom_name != 'OXT')]
  atoms.chain_id[:] = 'A'
  atoms.res_id[:] = 1
  atoms.set_annotation('chain_type', np.full(len(atoms), int(ChainType.POLYPEPTIDE_L)))
  indices = np.flatnonzero(np.isin(atoms.atom_name, names))
  path = tmp_path / 'ptm.cif'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True, extra_categories={
      'condition_coordinate_1_atom': {'idx0': indices, **{f'val{i}': atoms.coord[indices, i] for i in range(3)}}}))
  if names == ['P']:
    with pytest.raises(ValueError, match='No encodable template atoms'):
      annotated_cif.annotated_cif_to_input(path)
    return
  inp = annotated_cif.annotated_cif_to_input(path)
  template, = inp.protein_chains[0].templates
  observed = set(CIFFile.deserialize(template.mmcif).block['atom_site']['label_atom_id'].as_array(str))
  assert observed == set(names) - {'P'}
  assert set(annotated_cif.read_annotated_structure(path).atom_array.atom_name) == set(atoms.atom_name)
  from alphafold3.constants import decoded_ccd
  from alphafold3.data.featurisation import featurise_input
  batch, = featurise_input(inp, ccd=decoded_ccd.get_ccd(user_ccd=inp.user_ccd), buckets=(64,))
  assert np.any(batch['template_atom_mask'])
  # Count named ATOM37 slots before the pipeline maps them to its dense token grid.
  from alphafold3 import structure
  from alphafold3.data import templates
  encoded = templates.get_polymer_features(
      chain=structure.from_mmcif(template.mmcif, fix_mse_residues=True), chain_poly_type='polypeptide(L)',
      query_sequence_length=1, query_to_hit_mapping={0: 0})
  assert encoded['template_all_atom_masks'].sum() == len(observed)


@pytest.mark.parametrize('model,extra_code', [('chai1', 'ALA'), ('chai1', 'SEP'), ('alphafold3', 'SEP')])
def test_external_template_policy_cannot_silently_drop_every_hit(tmp_path, monkeypatch, model, extra_code):
  atoms, path = _source(tmp_path)
  extra = residue(extra_code)
  extra = extra[(extra.element != 'H') & (extra.atom_name != 'OXT')]
  extra.chain_id[:] = 'A'
  extra.res_id[:] = 2
  extra.coord += 5
  mirror = tmp_path / 'mirror'
  mirror.mkdir()
  template_path = mirror / 'fake.cif'
  template_atoms = concatenate([atoms, extra])
  template_atoms.set_annotation('occupancy', np.ones(len(template_atoms)))
  template_atoms.set_annotation('b_factor', np.zeros(len(template_atoms)))
  atom_array_to_file(template_atoms, template_path,
                     config=CIFWriteConfig(include_entity_categories=True, extra_categories={
                         'pdbx_audit_revision_history': {'revision_date': '2020-01-01'}}))
  (tmp_path / 'hits.a3m').write_text('>fake_A\nA\n')
  cif = CIFFile.read(path)
  cif.block['template_hits_by_chain_id'] = CIFCategory({'A': ['hits.a3m']})
  cif.write(path)
  monkeypatch.setenv('PDB_MIRROR_PATH', str(mirror))
  hits = SimpleNamespace()
  hits.filter = lambda **_: hits
  hits.get_hits_with_structures = lambda: [(SimpleNamespace(query_to_hit_mapping={0: 0}),
                                           SimpleNamespace(to_mmcif=lambda: template_path.read_text()))]
  monkeypatch.setattr(annotated_cif.template_search.Templates, 'from_hmmsearch_a3m', lambda **_: hits)
  if model == 'chai1' and extra_code == 'SEP':
    with pytest.raises(ValueError, match='template policy removes all supplied hits'):
      annotated_cif.annotated_cif_to_input(path, model=model)
    return
  inp = annotated_cif.annotated_cif_to_input(path, model=model)
  from alphafold3.constants import decoded_ccd
  from alphafold3.data.featurisation import featurise_input
  from alphafold3.model import model_registry
  from alphafold3.model.pipeline import model_features
  spec = model_registry.get(model)
  prepared = model_features.prepare_input(inp, spec)
  batch, = featurise_input(prepared, ccd=decoded_ccd.get_ccd(user_ccd=inp.user_ccd), buckets=(64,),
                          **model_registry.featurise_kwargs(spec))
  # The upstream <=4-token skip also applies to supplied short hits.
  assert not np.any(batch['template_atom_mask'])
  with pytest.raises(ValueError, match='supplied templates have no encoded coordinates'):
    model_features.check_template_features_supported(inp, batch)
