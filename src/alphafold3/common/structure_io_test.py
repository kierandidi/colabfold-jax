"""Raw input guards and public publication preserve authored chemistry."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('atomworks')
from alphafold3.common import annotated_cif
from atomworks.io import CIFWriteConfig, atom_array_to_file
from atomworks.enums import ChainType
from biotite.structure import concatenate
from biotite.structure.info import residue
from biotite.structure.io.pdb import PDBFile
from biotite.structure.io.pdbx import CIFCategory, CIFFile


def _source(tmp_path):
  atoms = residue('ALA')
  atoms = atoms[(atoms.element != 'H') & (atoms.atom_name != 'OXT')]
  atoms.chain_id[:] = 'A'
  atoms.res_id[:] = 1
  path = tmp_path / 'input.cif'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True))
  return atoms, path


@pytest.mark.parametrize('change,match', [
    ('duplicate_atom', 'Duplicate chem_comp_atom'),
    ('conflicting_bond', 'Conflicting chem_comp_bond'),
    ('invalid_stereo', 'Invalid chem_comp_atom stereochemistry'),
    ('duplicate_site', 'ambiguous atom identities'),
    ('absent_chain', 'refers to absent chains'),
    ('missing_reference', 'needs a readable file'),
    ('site_charge', 'atom_site chemistry'),
])
def test_raw_guards(tmp_path, change, match):
  _, path = _source(tmp_path)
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


def test_cif_atom_identity_does_not_depend_on_serials(tmp_path):
  atoms, path = _source(tmp_path)
  cif = CIFFile.read(path)
  cif.block['atom_site']['id'] = ['1'] * len(atoms)
  cif.write(path)
  parsed = annotated_cif.read_annotated_structure(path)
  np.testing.assert_array_equal(parsed.atom_array.atom_name, atoms.atom_name)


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
  assert np.any(batch['template_atom_mask'])
