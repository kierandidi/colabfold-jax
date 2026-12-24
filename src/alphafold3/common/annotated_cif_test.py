"""The shared adapter preserves numbered inputs and rejects unsupported conditioning."""

import datetime
import gzip
import json
from pathlib import Path

import biotite.structure as struc
import numpy as np
import pytest

pytest.importorskip('atomworks')
from atomworks.io import CIFWriteConfig, atom_array_to_file
from biotite.structure import concatenate
from biotite.structure.info import residue
from biotite.structure.io.pdbx import CIFCategory, CIFFile

from alphafold3.common import annotated_cif, folding_input
from alphafold3.common.annotated_cif import annotated_cif_to_input, explicit_bond_categories
from alphafold3.constants import decoded_ccd
from alphafold3.data.featurisation import featurise_input
from alphafold3.model import model_registry
from alphafold3.model.components import utils
from alphafold3.model.pipeline import model_features


def _residues(codes, *, numbers=None, step=5):
  """Heavy atoms on chain A, with explicit numbering and coordinate spacing."""
  numbers = range(1, len(codes) + 1) if numbers is None else numbers
  parts = []
  for number, code in zip(numbers, codes, strict=True):
    atoms = residue(code)
    atoms = atoms[(atoms.element != 'H') & (atoms.atom_name != 'OXT')]
    atoms.chain_id[:] = 'A'
    atoms.res_id[:] = number
    atoms.coord += number * np.asarray(step)
    parts.append(atoms)
  return concatenate(parts)


@pytest.mark.parametrize('code', ['BTN', 'FUM'])
@pytest.mark.parametrize('case', ['literal', 'absent', 'unknown', 'duplicate_atom',
                                  'duplicate_bond', 'conflict'])
def test_authored_stereo_survives_full_adapter_and_prepared_cif(tmp_path, code, case):
  from alphafold3.common.stereo_boundary_test import _custom

  path, _ = _custom(tmp_path, code=code, declare=case != 'absent', contradict=case == 'conflict')
  cif = CIFFile.read(path)
  if case == 'unknown':
    for category in ('chem_comp_atom', 'chem_comp_bond'):
      table = cif.block[category]
      labels = table['pdbx_stereo_config'].as_array(str)
      indices = np.flatnonzero(labels == 'N')[:2]
      assert len(indices) == 2
      labels[indices] = ['?', '.']
      table['pdbx_stereo_config'] = labels
  if case.startswith('duplicate_'):
    category = 'chem_comp_' + case.removeprefix('duplicate_')
    cif.block[category] = CIFCategory({
        key: np.append(column.as_array(str), column.as_array(str)[0])
        for key, column in cif.block[category].items()})
  cif.write(path)
  original = path.read_bytes()
  prepared = tmp_path / 'prepared.cif'
  if case in ('duplicate_atom', 'duplicate_bond', 'conflict'):
    message = 'Duplicate' if case.startswith('duplicate_') else 'declared stereochemistry conflicts'
    with pytest.raises(ValueError, match=message):
      annotated_cif_to_input(path, rng_seeds=(1,), prepared_path=prepared)
    assert not prepared.exists()
  else:
    result = annotated_cif_to_input(path, rng_seeds=(1,), prepared_path=prepared)
    outputs = (CIFFile.deserialize(result.user_ccd)['ZSTQ'], CIFFile.read(prepared).block)
    assert 'pdbx_audit_revision_history' not in outputs[0]

    def rows(table):
      # Ignore ordering, but keep duplicate rows and compare every named column.
      keys = sorted(table)
      return keys, sorted(zip(*(table[key].as_array(str) for key in keys), strict=True))

    for category in ('chem_comp_atom', 'chem_comp_bond'):
      expected = rows(cif.block[category])
      for output in outputs:
        assert rows(output[category]) == expected
        assert ('pdbx_stereo_config' in output[category]) == (case != 'absent')
  assert path.read_bytes() == original


@pytest.mark.parametrize('cutoff', [None, '2020-01-01', '2020-01-02', '2020-01-03'])
def test_supplied_template_release_cutoff(tmp_path, monkeypatch, cutoff):
  for code, filename, extra in [
      ('GLY', '1abc.cif', {'pdbx_audit_revision_history': {'revision_date': ['2020-01-02']}}),
      ('ALA', 'query.cif', {'template_hits_by_chain_id': {'A': 'hits.a3m'}}),
  ]:
    atoms = _residues([code] * 12)
    atoms.set_annotation('occupancy', np.ones(len(atoms)))
    atoms.set_annotation('b_factor', np.zeros(len(atoms)))
    atom_array_to_file(atoms, tmp_path / filename,
        config=CIFWriteConfig(id=filename.removesuffix('.cif'), include_entity_categories=True, extra_categories=extra))
  (tmp_path / 'hits.a3m').write_text('>1abc_A/1-12 [subseq from] mol:protein length:12\nGGGGGGGGGGGG\n')
  monkeypatch.setenv('PDB_MIRROR_PATH', str(tmp_path))
  kwargs = {} if cutoff is None else {'max_template_date': datetime.date.fromisoformat(cutoff)}
  if cutoff == '2020-01-01':
    with pytest.raises(ValueError, match='No usable templates'):
      annotated_cif_to_input(tmp_path / 'query.cif', **kwargs)
  else:
    template, = annotated_cif_to_input(tmp_path / 'query.cif', **kwargs).protein_chains[0].templates
    assert template.query_to_template_map == {i: i for i in range(12)}


@pytest.mark.parametrize('model', [*model_registry.MODEL_SPECS, *model_registry.AF2_SPECS])
@pytest.mark.parametrize('conditioning', ['none', 'coordinates', 'msa'])
def test_annotated_input(tmp_path, model, conditioning):
  atoms = _residues(('ALA', 'GLY', 'ALA'), numbers=(3, 6, 9))
  selected = (atoms.res_id != 6) & np.isin(atoms.atom_name, ['N', 'CA', 'C', 'O'])
  targets = atoms.coord[selected] + [13, -4, 2]
  extra = {}
  if conditioning == 'coordinates':
    extra['condition_coordinate_1_atom'] = {
        'idx0': np.flatnonzero(selected), **{f'val{i}': targets[:, i] for i in range(3)},
    }
  if conditioning == 'msa':
    (tmp_path / 'chain.a3m').write_text('>query\nAGA\n')
    extra['msa_paths_by_chain_id'] = {'A': 'chain.a3m'}
  path = tmp_path / 'input.cif.zst'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True, extra_categories=extra))
  spec = model_registry.get(model)
  unsupported = ((not spec.supports_templates and conditioning == 'coordinates')
                 or (not spec.msa_chain_types and conditioning == 'msa'))
  if unsupported:
    with pytest.raises(ValueError, match='has no encoder'):
      annotated_cif_to_input(path, model=model)
    return
  result = annotated_cif_to_input(path, model=model, rng_seeds=(7,))
  assert result.bonds_are_topology
  chain, = result.protein_chains
  assert chain.sequence == 'AGA'
  assert result.rng_seeds == (7,)
  assert result.residue_numbering['A'] == (3, 6, 9)
  assert chain.unpaired_msa == ('>query\nAGA\n' if conditioning == 'msa' else '')
  if conditioning == 'coordinates':
    template, = chain.templates
    assert template.query_to_template_map == {0: 0, 2: 2}
    block = CIFFile.deserialize(template.mmcif).block
    sites = block['atom_site']
    np.testing.assert_array_equal(block['entity_poly_seq']['num'].as_array(int), [1, 2, 3])
    assert set(sites['label_seq_id'].as_array(int)) == {1, 3}
    observed = np.column_stack([sites[f'Cartn_{axis}'].as_array(float) for axis in 'xyz'])
    np.testing.assert_allclose(observed, targets, atol=0.001)
  else:
    assert not chain.templates


@pytest.mark.parametrize('code', ['DA', 'MG'])
def test_reject_msa_for_unsupported_chain(tmp_path, code):
  atoms = residue(code)
  atoms = atoms[atoms.element != 'H']
  atoms.chain_id[:] = 'A'
  (tmp_path / 'chain.a3m').write_text('>query\nA\n')
  path = tmp_path / 'input.cif'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(
      include_entity_categories=True,
      extra_categories={'msa_paths_by_chain_id': {'A': 'chain.a3m'}},
  ))
  with pytest.raises(ValueError, match='MSAs are supported only for protein and RNA chains'):
    annotated_cif_to_input(path)


@pytest.mark.parametrize('codes', [('ALA', 'GLY', 'ALA'), ('A', 'G', 'A'), ('CYS', 'GLY', 'CYS')],
                         ids=['protein', 'rna', 'atomized_disulfide'])
@pytest.mark.parametrize('a3m,error', [
    ('>query\nAGA\n>hit\nAaGbbA\n', None),
    ('>query\nAAA\n>hit\nAGA\n', 'First MSA sequence'),
    ('>query\nAG-A\n>hit\nAG-A\n', 'First MSA sequence'),
    ('>query\nAGA\n>hit\nAG\n', 'aligned length 2; expected 3'),
    ('>query\nAGA\n>hit\nAGAA\n', 'aligned length 4; expected 3'),
    ('>query\nAGA\n' + '>hit\nAGA\n' * 1024 + '>late\nAG\n', 'aligned length 2; expected 3'),
], ids=['insertions', 'wrong_query', 'gapped_query', 'short_row', 'long_row', 'late_short_row'])
def test_external_msa_alignment_contract(tmp_path, codes, a3m, error):
  atoms = _residues(codes)
  atoms.res_id *= 3
  atomized = codes[0] == 'CYS'
  if atomized:
    sulfurs = np.flatnonzero(atoms.atom_name == 'SG')
    atoms.bonds.add_bond(*sulfurs, struc.BondType.SINGLE)
    a3m = a3m.replace('A', 'C')
  model = 'openbind0' if atomized else 'alphafold3'
  (tmp_path / 'chain.a3m').write_text(a3m)
  path = tmp_path / 'input.cif'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(
      include_entity_categories=True,
      extra_categories={'msa_paths_by_chain_id': {'A': 'chain.a3m'}},
  ))
  if error:
    with pytest.raises(ValueError, match=error):
      annotated_cif_to_input(path, model=model, rng_seeds=(1,))
  else:
    result = annotated_cif_to_input(path, model=model, rng_seeds=(1,))
    chain, = result.chains
    assert chain.to_dict()['protein' if codes[0] != 'A' else 'rna']['sequence'] == ('CGC' if atomized else 'AGA')
    assert chain.unpaired_msa == a3m
    assert result.residue_numbering['A'] == (3, 6, 9)


def test_annotated_cif_reads_gzipped_msa(tmp_path):
  atoms = residue('ALA')
  atoms = atoms[(atoms.element != 'H') & (atoms.atom_name != 'OXT')]
  atoms.chain_id[:] = 'A'
  atoms.res_id[:] = 1
  a3m = '>query\nA\n>hit\nA\n'
  (tmp_path / 'chain.a3m.gz').write_bytes(gzip.compress(a3m.encode('utf-8')))
  path = tmp_path / 'input.cif'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(
      include_entity_categories=True,
      extra_categories={'msa_paths_by_chain_id': {'A': 'chain.a3m.gz'}},
  ))
  result = annotated_cif_to_input(path, model='alphafold3', rng_seeds=(1,))
  assert result.protein_chains[0].unpaired_msa == a3m


@pytest.mark.parametrize('order', [struc.BondType.SINGLE, struc.BondType.DOUBLE, struc.BondType.COORDINATION])
@pytest.mark.parametrize('kind', ['protein', 'dna', 'rna'])
def test_model_positions_preserve_unlinked_gaps(order, kind):
  atoms = struc.AtomArray(6)
  atoms.chain_id[:] = 'A'
  atoms.res_id = np.repeat([3, 6, 9], 2)
  atoms.atom_name = np.tile(['N', 'C'] if kind == 'protein' else ['P', "O3'"], 3)
  atoms.bonds = struc.BondList(6, np.array([[2, 1, order]]))
  chain = (folding_input.ProteinChain(id='A', sequence='AAA', ptms=()) if kind == 'protein'
           else getattr(folding_input, kind.title() + 'Chain')(id='A', sequence='AAA', modifications=()))
  inp = folding_input.Input(name='gaps', rng_seeds=(1,), chains=[chain],
      residue_numbering={'A': (3, 6, 9)})
  expected = (1, 2, 5) if order == struc.BondType.SINGLE else (1, 4, 7)
  assert annotated_cif._model_residue_numbering(atoms, inp) == {'A': expected}


def _numbering_fixture():
  residues = []
  for chain, codes in [('A', ['ALA', 'SEP', 'GLY']), ('B', ['ALA', 'GLY'])]:
    for number, code in enumerate(codes, 1):
      atoms = residue(code)
      atoms = atoms[(atoms.element != 'H') & (atoms.atom_name != 'OXT')]
      atoms.chain_id[:] = chain
      atoms.res_id[:] = number
      atoms.coord += [number * 5, 20 * (chain == 'B'), 0]
      residues.append(atoms)
  source = concatenate(residues)
  for chain, length in [('A', 3), ('B', 2)]:
    for number in range(1, length):
      left = np.flatnonzero((source.chain_id == chain) & (source.res_id == number) & (source.atom_name == 'C'))[0]
      right = np.flatnonzero((source.chain_id == chain) & (source.res_id == number + 1) & (source.atom_name == 'N'))[0]
      source.bonds.add_bond(left, right, struc.BondType.SINGLE)
  return source


@pytest.mark.parametrize('code,letter', [('SEP', 'S'), ('TPO', 'T'), ('PCA', 'Q'), ('CA', '?')])
def test_generated_reference_preserves_ccd_one_letter_code(tmp_path, code, letter):
  atoms = residue(code)
  atoms = atoms[(atoms.element != 'H') & (atoms.atom_name != 'OXT')]
  atoms.chain_id[:] = 'A'
  path = tmp_path / 'modified.cif'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True))
  inp = annotated_cif_to_input(path, model='protenix2')
  ccd = CIFFile.deserialize(inp.user_ccd)
  assert ccd[code]['chem_comp']['one_letter_code'].as_item() == letter


@pytest.mark.parametrize('letter', ['X', '?', '.'])
def test_authored_reference_one_letter_code_takes_precedence(letter):
  atoms = residue('SEP')
  atoms.chain_id[:] = 'A'
  source = CIFCategory({'id': ['SEP'], 'one_letter_code': [letter]})
  ccd = CIFFile.deserialize(annotated_cif._build_user_ccd_string(atoms, source_chem_comp=source))
  assert ccd['SEP']['chem_comp']['one_letter_code'].as_item() == letter


def test_custom_shadow_does_not_inherit_named_ccd_one_letter_code():
  from atomworks.io.utils.atom_array_plus import as_atom_array
  atoms = as_atom_array(residue('SEP'))
  atoms.chain_id[:] = 'A'
  reference = atoms.copy()
  reference.set_annotation('charge', np.zeros(len(reference), dtype=int))
  reference.charge[reference.atom_name == 'P'] = 1
  atoms._custom_ccd_registry = {'SEP': reference}
  ccd = CIFFile.deserialize(annotated_cif._build_user_ccd_string(atoms))
  assert 'one_letter_code' not in ccd['SEP']['chem_comp']


@pytest.mark.parametrize('code,case', [
    ('HOH', 'authored'), ('HOH', 'heavy'), ('GOL', 'rows'),
    ('BTN', 'authored'), ('FUM', 'authored'), ('BTN', 'heavy'),
    ('HOH', 'linked_first'), ('HOH', 'linked_second'),
    ('HOH', 'linked_heavy_first'), ('HOH', 'linked_heavy_second'),
    ('HOH', 'missing'), ('HOH', 'bundled'),
    ('GOL', 'charge'), ('GOL', 'bond'),
])
def test_alias_reference_authority(monkeypatch, code, case):
  from atomworks.enums import ChainType
  from atomworks.io.utils.atom_array_plus import as_atom_array
  from atomworks.io.utils.ccd import atom_array_from_ccd_code, build_ccd_entries_from_cif_block
  template = atom_array_from_ccd_code(code).copy()
  if case == 'heavy' or case.startswith('linked_heavy'):
    template = template[~np.isin(template.element, ('H', 'D'))]
  observed = template[~np.isin(template.element, ('H', 'D'))].copy()
  observed.coord[:, 0] *= -1
  observed.coord += [20, -10, 5]
  observed.res_name[:] = 'ZAL'
  observed.chain_id[:] = 'A'
  observed.set_annotation('chain_type', np.full(len(observed), int(ChainType.NON_POLYMER)))
  copies = [observed.copy(), observed.copy()]
  for number, atoms in enumerate(copies, 1):
    atoms.res_id[:] = number
    atoms.coord += number * 7
  if case.startswith('linked'):
    spectator = copies[0][:1].copy()
    spectator.res_name[:] = 'ZEXT'
    spectator.res_id[:] = 3
    copies.append(spectator)
  atoms = as_atom_array(concatenate(copies))
  if case.startswith('linked'):
    atoms.bonds.add_bond(0 if case.endswith('first') else len(observed), len(atoms) - 1, 1)
  if case == 'charge':
    atoms.charge[0] += 1
  if case == 'bond':
    left, right, _ = atoms.bonds.as_array()[0]
    atoms.bonds.add_bond(int(left), int(right), 2)
  if case == 'rows':
    template = template[np.arange(len(template))[::-1]]
  if case == 'missing':
    template.coord[:] = np.nan
  atoms._custom_ccd_registry = {} if case == 'bundled' else {code: template}
  def fallback(*args, **kwargs):
    raise RuntimeError('reference fallback selected')
  monkeypatch.setattr(annotated_cif, '_alias_reference_ccd', fallback)
  if case in ('linked_first', 'linked_second', 'missing', 'bundled', 'charge', 'bond'):
    with pytest.raises(RuntimeError, match='reference fallback selected'):
      annotated_cif._build_user_ccd_string(atoms, {'ZAL': code})
    return
  if code == 'BTN' and case == 'heavy':
    with pytest.raises(ValueError, match='Cannot preserve authored CCD stereochemistry'):
      annotated_cif._build_user_ccd_string(atoms, {'ZAL': code})
    return
  block = CIFFile.deserialize(annotated_cif._build_user_ccd_string(atoms, {'ZAL': code}))['ZAL']
  encoded = build_ccd_entries_from_cif_block(block, on_mismatch='ignore')['ZAL']
  indices = {str(name): i for i, name in enumerate(template.atom_name)}
  assert set(encoded.atom_name) == set(template.atom_name)
  np.testing.assert_allclose(encoded.coord, template.coord[[indices[str(name)] for name in encoded.atom_name]])


@pytest.mark.parametrize('code', ['CYS', 'ASN', 'LYS', 'NAG', 'FUM'])
@pytest.mark.parametrize('mirror_reference', [False, True])
def test_alias_uses_unchanged_reference_geometry(code, mirror_reference):
  from atomworks.io.utils.ccd import get_ccd_component_from_biotite

  template = get_ccd_component_from_biotite(code).copy()
  if mirror_reference:
    template.coord[:, 0] *= -1  # Preserve an authored shadow rather than catalogue L chemistry.
    template.stereo = np.where(template.stereo == "R", "S", np.where(template.stereo == "S", "R", template.stereo))
  omitted = ('OXT', 'O1') if code == 'NAG' else ('OXT',)
  observed = template[(template.element != 'H') & ~np.isin(template.atom_name, omitted)].copy()
  observed.res_name[:] = 'ZAL'
  kwargs = dict(authored_reference=code in ('NAG', 'FUM'))
  bonds = {(str(observed.chain_id[0]), int(observed.res_id[0]), 'C1'): 1} if code == 'NAG' else {}
  reference = annotated_cif._alias_reference_ccd(observed, template, bonds, **kwargs)
  unlabelled = template.copy()
  unlabelled.del_annotation('stereo')
  inferred = annotated_cif._alias_reference_ccd(observed, unlabelled, bonds, **kwargs)
  assert 'stereo' not in unlabelled.get_annotation_categories()
  for category in ('chem_comp_atom', 'chem_comp_bond'):
    assert inferred[category].serialize() == reference[category].serialize()
  observed.coord[:, 0] = np.arange(len(observed)) * 3 + 1000
  changed = annotated_cif._alias_reference_ccd(observed, template, bonds, **kwargs)
  for category in ('chem_comp_atom', 'chem_comp_bond'):
    assert set(reference[category]) == set(changed[category])
    for key in reference[category]:
      np.testing.assert_array_equal(reference[category][key].as_array(str),
                                    changed[category][key].as_array(str))
  atoms = reference['chem_comp_atom']
  names = atoms['atom_id'].as_array(str)
  for name in observed.atom_name:
    expected = template.coord[template.atom_name == name][0]
    actual = [atoms[f'pdbx_model_Cartn_{axis}_ideal'].as_array(float)[names == name][0]
              for axis in 'xyz']
    np.testing.assert_allclose(actual, expected, atol=.001)


@pytest.mark.parametrize('code', ['TYR', 'PHE'])
@pytest.mark.parametrize('alternate', [False, True])
def test_alias_preserves_aromatic_bond_orders(code, alternate):
  from atomworks.io.utils.ccd import get_ccd_component_from_biotite, build_ccd_entries_from_cif_block

  template = get_ccd_component_from_biotite(code)
  observed = template[template.element != 'H'].copy()
  observed.res_name[:] = 'ZAR'
  if alternate:
    edges = observed.bonds.as_array()
    single = edges[:, 2] == struc.BondType.AROMATIC_SINGLE
    double = edges[:, 2] == struc.BondType.AROMATIC_DOUBLE
    edges[single, 2] = struc.BondType.AROMATIC_DOUBLE
    edges[double, 2] = struc.BondType.AROMATIC_SINGLE
    observed.bonds = struc.BondList(len(observed), edges)
  original = observed.copy()
  block = annotated_cif._alias_reference_ccd(observed, template, {})
  annotated_cif.rdkit_utils.mol_from_ccd_cif(
      annotated_cif.cif_dict.from_string(CIFFile({'ZAR': block}).serialize()))
  generated = build_ccd_entries_from_cif_block(block, on_mismatch='ignore')['ZAR']
  aligned = generated[[np.flatnonzero(generated.atom_name == name)[0] for name in observed.atom_name]]
  assert aligned.bonds.as_set() == observed.bonds.as_set()
  np.testing.assert_array_equal(aligned.charge, observed.charge)
  assert annotated_cif.component_stereochemistry(aligned) == annotated_cif.component_stereochemistry(observed)
  assert observed.bonds.as_set() == original.bonds.as_set()
  np.testing.assert_array_equal(observed.coord, original.coord)


@pytest.mark.parametrize('model', list(model_registry.MODEL_SPECS))
def test_authored_numbering_preserves_model_features(tmp_path, model):
  source = _numbering_fixture()
  spec = model_registry.get(model)
  (tmp_path / 'chain.a3m').write_text('>query\nASG\n>hit\nATG\n')
  batches = []
  for scale in (1, 3):
    atoms = source.copy()
    atoms.res_id *= scale
    extra = explicit_bond_categories(atoms)
    if spec.msa_chain_types:
      extra['msa_paths_by_chain_id'] = {'A': 'chain.a3m'}
    if spec.supports_templates:
      selected = np.flatnonzero(atoms.chain_id == 'B')
      extra['condition_coordinate_1_atom'] = {
          'idx0': selected, **{f'val{i}': atoms.coord[selected, i] for i in range(3)}}
    path = tmp_path / f'input_{scale}.cif'
    atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True, extra_categories=extra))
    inp = annotated_cif_to_input(path, model=model, name='numbered', rng_seeds=(7,))
    spec = model_registry.get(model)
    inp = model_features.prepare_input(inp, spec)
    ccd = decoded_ccd.get_ccd(user_ccd=inp.user_ccd)
    def featurise():
      return featurise_input(inp, ccd, buckets=(64,),
          ref_max_modified_date=datetime.date(2021, 9, 30), **model_registry.featurise_kwargs(spec))
    batch = model_features.apply(featurise()[0], spec, refeaturise=featurise,
        fold_input=inp, has_msa=bool(spec.msa_chain_types), seed=7,
        lm_pair=np.arange(25, dtype=np.float32).reshape(5, 5, 1), lm_pair_input_order=True)
    authored = batch['residue_index'].copy()
    batches.append(utils.remove_invalidly_typed_feats(batch))
    np.testing.assert_array_equal(batch['residue_index'], authored)
    assert set(batch['empty_output_struc'].item().res_id) == {scale, 2 * scale, 3 * scale}
  assert batches[0].keys() == batches[1].keys()
  for key in batches[0]:
    np.testing.assert_array_equal(batches[0][key], batches[1][key], err_msg=key)


@pytest.mark.parametrize('model', list(model_registry.AF2_SPECS))
@pytest.mark.parametrize('link', ['peptide', 'disulfide', 'cycle', 'double', 'absent'])
def test_af2_preserves_explicit_chemistry(tmp_path, model, link):
  atoms = _residues(['CYS'] * 3, numbers=(3, 6, 9))
  endpoints = {'peptide': ((3, 'C'), (6, 'N')), 'double': ((3, 'C'), (6, 'N')),
               'disulfide': ((3, 'SG'), (9, 'SG')), 'cycle': ((9, 'C'), (3, 'N'))}
  if link != 'absent':
    indices = [np.flatnonzero((atoms.res_id == n) & (atoms.atom_name == a))[0]
               for n, a in endpoints[link]]
    atoms.bonds.add_bond(*indices, struc.BondType.DOUBLE if link == 'double' else struc.BondType.SINGLE)
  path = tmp_path / 'input.cif'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(
      include_entity_categories=True, extra_categories=explicit_bond_categories(atoms)))
  if link not in ('peptide', 'absent'):
    with pytest.raises(ValueError, match='AlphaFold 2 is protein-only'):
      annotated_cif_to_input(path, model=model)
    return
  inp = annotated_cif_to_input(path, model=model)
  assert not inp.bonded_atom_pairs
  assert inp.residue_numbering['A'] == (3, 6, 9)
  assert inp.model_residue_numbering['A'] == ((1, 2, 5) if link == 'peptide' else (1, 4, 7))


@pytest.mark.parametrize('model', ['bioemu2', 'chai1', 'boltz2', 'intellifold2', 'rosettafold3'])
def test_supplied_rna_alignment_capability(tmp_path, model):
  atoms = residue('A')
  atoms = atoms[atoms.element != 'H']
  atoms.chain_id[:] = 'R'
  (tmp_path / 'rna.a3m').write_text('>query\nA\n')
  path = tmp_path / 'rna.cif'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True,
      extra_categories={'msa_paths_by_chain_id': {'R': 'rna.a3m'}}))
  if model == 'rosettafold3':
    inp = annotated_cif_to_input(path, model=model)
    assert inp.rna_chains[0].unpaired_msa == '>query\nA\n'
    return
  with pytest.raises(ValueError, match='no encoder for supplied RNA MSAs'):
    annotated_cif_to_input(path, model=model)


@pytest.mark.parametrize('model', ['openfold3', 'openbind0'])
@pytest.mark.parametrize('templated', [False, True])
@pytest.mark.parametrize('parent,link_atom,sequence', [('CYS', 'SG', 'CAC'), ('GLY', 'N', 'GAG')])
def test_of3_linked_residue_aliases_preserve_queries_and_templates(tmp_path, model, templated, parent, link_atom, sequence):
  atoms = _residues((parent, 'ALA', parent))
  for a, b in (((1, 'C'), (2, 'N')), ((2, 'C'), (3, 'N')), ((1, link_atom), (3, link_atom))):
    indices = [np.flatnonzero((atoms.res_id == n) & (atoms.atom_name == name))[0] for n, name in (a, b)]
    atoms.bonds.add_bond(*indices, struc.BondType.SINGLE)
  if templated:
    targets = atoms.coord.copy()
    if parent == 'GLY':
      targets[~((atoms.res_name == parent) & (atoms.atom_name == 'CA'))] = np.nan
    atoms.set_annotation('condition_coordinate_1_atom', targets)
  path = tmp_path / 'disulfide.cif'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True,
      extra_categories=explicit_bond_categories(atoms)))
  prepared = tmp_path / 'prepared.cif'
  inp = annotated_cif_to_input(path, model=model, prepared_path=prepared)
  for _ in range(2):
    reread = annotated_cif_to_input(prepared, model=model, prepared_path=prepared)
    assert reread.protein_chains[0]._sequence == inp.protein_chains[0]._sequence
    assert reread.residue_type_aliases == inp.residue_type_aliases
    assert reread.bonded_atom_pairs == inp.bonded_atom_pairs
    assert reread.protein_chains[0].templates == inp.protein_chains[0].templates
  chain, = inp.protein_chains
  assert chain._sequence == sequence  # Query sequence, before modifications become X.
  assert {pos for _, pos in chain.ptms} == {1, 3}
  assert all(code == parent for _, code in inp.residue_type_aliases)
  assert (('A', 1, link_atom), ('A', 3, link_atom)) in inp.bonded_atom_pairs
  for field, value in [('model', 'alphafold3'), ('comp_id', 'absent'), ('parent_comp_id', '?')]:
    invalid = CIFFile.read(prepared)
    category = invalid.block['folding_residue_aliases']
    category[field] = [value] * category.row_count
    invalid.write(tmp_path / 'invalid.cif')
    with pytest.raises(ValueError, match='residue alias'):
      annotated_cif_to_input(tmp_path / 'invalid.cif', model=model)


@pytest.mark.parametrize('model', ['boltz2', 'chai1', 'bioemu2'])
@pytest.mark.parametrize('backbone,disulfide', [(True, None), (True, 2), (False, 2), (True, 3)])
def test_reject_collapsed_residue_pair_links(tmp_path, model, backbone, disulfide):
  atoms = _residues(['CYS'] * 3, step=8)
  links = [((1, 'C'), (2, 'N')), ((2, 'C'), (3, 'N'))] if backbone else []
  if disulfide:
    links.append(((1, 'SG'), (disulfide, 'SG')))
  for pair in links:
    indices = [np.flatnonzero((atoms.res_id == n) & (atoms.atom_name == name))[0] for n, name in pair]
    atoms.bonds.add_bond(*indices, struc.BondType.SINGLE)
  path = tmp_path / 'links.cif'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True,
      extra_categories=explicit_bond_categories(atoms)))
  if disulfide == 2:
    # AtomWorks supplies ordinary peptide links even when the source omits them.
    with pytest.raises(ValueError, match=f'{model} cannot represent multiple atom links.*A:1 and A:2'):
      annotated_cif_to_input(path, model=model)
  else:
    inp = annotated_cif_to_input(path, model=model)
    if disulfide:
      assert (('A', 1, 'SG'), ('A', disulfide, 'SG')) in inp.bonded_atom_pairs


@pytest.mark.parametrize('model', [name for name in (*model_registry.MODEL_SPECS, *model_registry.AF2_SPECS)
                                  if model_registry.get(name).supports_templates])
def test_short_coordinate_templates_keep_upstream_skip_and_refuse_prediction(tmp_path, model):
  atoms = _residues(['ALA'] * 3, step=(8, 3, 0))
  targets = atoms.coord + [13, -4, 2]
  path = tmp_path / 'short_template.cif'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True,
      extra_categories={'condition_coordinate_1_atom': {
          'idx0': np.arange(len(atoms)), **{f'val{i}': targets[:, i] for i in range(3)},
      }}))
  spec = model_registry.get(model)
  inp = model_features.prepare_input(annotated_cif_to_input(path, model=model), spec)
  batch = featurise_input(inp, decoded_ccd.get_ccd(user_ccd=inp.user_ccd), buckets=(64,),
                         **model_registry.featurise_kwargs(spec))[0]
  assert not batch['template_atom_mask'].any()
  with pytest.raises(ValueError, match='supplied templates have no encoded coordinates'):
    model_features.check_template_features_supported(inp, batch)


@pytest.mark.parametrize('bonds_are_topology', [False, True])
def test_af3_modified_peptide_topology_keeps_declared_links_and_gaps(bonds_are_topology):
  from alphafold3.model import feat_batch
  from alphafold3.model.network import evoformer

  # ALA--GLY--SEP--TPO--ASP, followed by a disconnected ALA crop fragment.
  # AF3 retains terminal atoms, but annotated peptide links must still reach
  # its atomized modified residues. Ordinary JSON retains released semantics.
  links = tuple((('C', left, 'C'), ('C', right, 'N'))
                for left, right in ((30, 40), (40, 50), (50, 60)))
  standard_link = (('C', 20, 'C'), ('C', 30, 'N'))
  inp = folding_input.Input(
      name='modified_peptide', rng_seeds=(1,), chains=[
          folding_input.ProteinChain(id='C', sequence='AGSTDA',
              ptms=(('SEP', 3), ('TPO', 4)),
              unpaired_msa='', paired_msa='', templates=()),
      ], residue_numbering={'C': (20, 30, 40, 50, 60, 90)},
      model_residue_numbering={'C': (1, 2, 3, 4, 5, 8)},
      bonded_atom_pairs=(standard_link, *links), bonds_are_topology=bonds_are_topology)
  spec = model_registry.get('alphafold3')
  inp = model_features.prepare_input(inp, spec)
  batch = featurise_input(inp, decoded_ccd.get_ccd(user_ccd=inp.user_ccd),
                         buckets=(64,), **model_registry.featurise_kwargs(spec))[0]
  layout = batch['token_atoms_layout'].item()
  token_of = {(str(layout.chain_id[t, s]), int(layout.res_id[t, s]), str(layout.atom_name[t, s])): t
              for t, s in zip(*np.nonzero(batch['ref_mask']))}
  consumed = np.asarray(evoformer.token_bond_matrix(
      feat_batch.Batch.from_data_dict(utils.remove_invalidly_typed_feats(batch)), symmetrize=True))
  for left, right in links:
    a, b = token_of[left], token_of[right]
    assert consumed[a, b] == consumed[b, a] == int(bonds_are_topology)
  for left, right in (standard_link, (('C', 60, 'C'), ('C', 90, 'N'))):
    a, b = token_of[left], token_of[right]
    assert consumed[a, b] == consumed[b, a] == 0


def test_rf3_retinal_atomization_preserves_peptide_edges():
  from alphafold3.model import feat_batch
  from alphafold3.model.network import evoformer

  inp = folding_input.Input(name='retinal', rng_seeds=(1,), chains=[
      folding_input.ProteinChain(id='A', sequence='AKV', ptms=(),
                                 unpaired_msa='', paired_msa='', templates=()),
      folding_input.Ligand(id='P', ccd_ids=('RET',)),
  ], residue_numbering={'A': (206, 207, 208)}, bonded_atom_pairs=(
      (('A', 206, 'C'), ('A', 207, 'N')),
      (('A', 207, 'C'), ('A', 208, 'N')),
      (('A', 207, 'NZ'), ('P', 1, 'C15')),
  ), bonded_atom_orders=('sing', 'sing', 'doub'))  # the Schiff base is C=N: atomworks refuses it single
  spec = model_registry.get('rosettafold3')
  inp = model_features.prepare_input(inp, spec)
  ccd = decoded_ccd.get_ccd(user_ccd=inp.user_ccd)
  def featurise():
    return featurise_input(inp, ccd, buckets=(64,), **model_registry.featurise_kwargs(spec))
  batch = model_features.apply(featurise()[0], spec, refeaturise=featurise,
                              fold_input=inp, has_msa=False, seed=1)
  layout = batch['token_atoms_layout'].item()
  token_of = {(str(layout.chain_id[t, s]), int(layout.res_id[t, s]), str(layout.atom_name[t, s])): t
              for t, s in zip(*np.nonzero(batch['ref_mask']))}
  consumed = np.asarray(evoformer.token_bond_matrix(
      feat_batch.Batch.from_data_dict(utils.remove_invalidly_typed_feats(batch)), symmetrize=True))
  for left, right in inp.bonded_atom_pairs:
    a, b = token_of[left], token_of[right]
    assert consumed[a, b] == consumed[b, a] == 1


@pytest.mark.parametrize('model', ['alphafold3', 'chai1', 'rosettafold3', 'boltz2', 'af2_ptm'])
@pytest.mark.parametrize('code,atom_name', [('ALA', 'O'), ('ALA', 'CA'), ('GLY', 'CA'),
                                          ('MSE', 'SE'), ('SEP', 'P'), ('TPO', 'O1P')])
def test_sparse_coordinate_geometry_refusals(tmp_path, model, code, atom_name):
  atoms = residue(code)
  atoms = atoms[(atoms.element != 'H') & (atoms.atom_name != 'OXT')]
  atoms.res_id[:] = 2
  if code in ('MSE', 'SEP', 'TPO'):
    flanks = [residue('ALA'), residue('GLY')]
    for number, flank in zip((1, 3), flanks, strict=True):
      flank.res_id[:] = number
    atoms = concatenate([flanks[0], atoms, flanks[1]])
    atoms = atoms[(atoms.element != 'H') & (atoms.atom_name != 'OXT')]
    for number in (1, 2):
      left = np.flatnonzero((atoms.res_id == number) & (atoms.atom_name == 'C'))[0]
      right = np.flatnonzero((atoms.res_id == number + 1) & (atoms.atom_name == 'N'))[0]
      atoms.bonds.add_bond(left, right, struc.BondType.SINGLE)
  atoms.chain_id[:] = 'A'
  selected = np.flatnonzero((atoms.res_id == 2) & (atoms.atom_name == atom_name))
  path = tmp_path / 'sparse.cif'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True,
      extra_categories={'condition_coordinate_1_atom': {
          'idx0': selected, **{f'val{i}': atoms.coord[selected, i] for i in range(3)},
      }}))
  unsupported = atom_name == 'O' or (code == 'ALA' and model not in ('rosettafold3', 'boltz2'))
  if code in ('SEP', 'TPO') and model != 'rosettafold3':
    with pytest.raises(ValueError, match='No encodable template atoms'):
      annotated_cif_to_input(path, model=model)
  elif code == 'MSE' and model == 'af2_ptm':
    with pytest.raises(ValueError, match='AlphaFold 2 is protein-only'):
      annotated_cif_to_input(path, model=model)
  elif unsupported:
    with pytest.raises(ValueError, match=f'{model} cannot consume coordinate geometry for chain A'):
      annotated_cif_to_input(path, model=model)
  else:
    template, = annotated_cif_to_input(path, model=model).protein_chains[0].templates
    sites = CIFFile.deserialize(template.mmcif).block['atom_site']
    assert sites['label_atom_id'].as_array(str).tolist() == [atom_name]
    np.testing.assert_allclose(
        np.column_stack([sites[f'Cartn_{axis}'].as_array(float) for axis in 'xyz']),
        atoms.coord[selected], atol=.001)




@pytest.mark.parametrize('suffix', ['.cif', '.cif.gz', '.cif.zst'])
def test_prepared_input_keeps_reference_only_leaving_atoms(tmp_path, suffix):
  protein = residue('ASN')
  protein = protein[(protein.element != 'H') & (protein.atom_name != 'OXT')]
  protein.chain_id[:] = 'A'
  ligand = residue('NAG')
  ligand = ligand[(ligand.element != 'H') & (ligand.atom_name != 'O1')]
  ligand.chain_id[:] = 'B'
  atoms = concatenate([protein, ligand])
  left = np.flatnonzero((atoms.chain_id == 'A') & (atoms.atom_name == 'ND2'))[0]
  right = np.flatnonzero((atoms.chain_id == 'B') & (atoms.atom_name == 'C1'))[0]
  atoms.bonds.add_bond(left, right, struc.BondType.SINGLE)
  source = tmp_path / 'glycan.cif'
  atom_array_to_file(atoms, source, config=CIFWriteConfig(include_entity_categories=True,
      extra_categories=explicit_bond_categories(atoms)))
  path = tmp_path / ('prepared' + suffix)
  plain = annotated_cif_to_input(source, model='boltz2', rng_seeds=(1,))
  written = annotated_cif_to_input(source, model='boltz2', rng_seeds=(1,), prepared_path=path)
  normalized = []
  for inp in (plain, written):
    data = json.loads(inp.to_json())
    ccd = CIFFile.deserialize(data['userCCD'])
    for component in ccd.values():
      # AtomWorks stamps each export; this metadata is not model conditioning.
      if 'entry' in component and 'time' in component['entry']:
        del component['entry']['time']
    data['userCCD'] = ccd.serialize()
    normalized.append(data)
  assert normalized[0] == normalized[1]
  block = annotated_cif.read_any(path).block
  assert block['atom_site'].row_count == len(atoms)
  assert 'O1' not in block['atom_site']['label_atom_id'].as_array(str)
  code = written.ligands[0].ccd_ids[0]
  ccd_atoms = block['chem_comp_atom']
  reference_o1 = ((ccd_atoms['comp_id'].as_array(str) == code)
                  & (ccd_atoms['atom_id'].as_array(str) == 'O1'))
  assert reference_o1.sum() == 1
  assert ccd_atoms['pdbx_leaving_atom_flag'].as_array(str)[reference_o1].item() == 'Y'


@pytest.mark.parametrize('codes,chains,names,order,supported', [
    (('ALA', 'GLY'), ('A', 'A'), ('C', 'N'), struc.BondType.SINGLE, True),
    (('A', 'U'), ('A', 'A'), ("O3'", 'P'), struc.BondType.SINGLE, True),
    (('DA', 'DT'), ('A', 'A'), ("O3'", 'P'), struc.BondType.SINGLE, True),
    (('ALA', 'SEP'), ('A', 'A'), ('C', 'N'), struc.BondType.SINGLE, True),
    (('CYS', 'EDO'), ('A', 'L'), ('SG', 'C2'), struc.BondType.SINGLE, True),
    (('CYS', 'ZN'), ('A', 'Z'), ('SG', 'ZN'), struc.BondType.COORDINATION, True),
    (('CYS', 'CYS'), ('A', 'A'), ('SG', 'SG'), struc.BondType.SINGLE, False),
    (('CYS', 'CYS'), ('A', 'B'), ('SG', 'SG'), struc.BondType.SINGLE, False),
    (('A', 'U'), ('A', 'A'), ('N6', 'O4'), struc.BondType.SINGLE, False),
    (('ALA', 'GLY'), ('A', 'A'), ('N', 'C'), struc.BondType.SINGLE, False),
    (('ALA', 'GLY'), ('A', 'A'), ('C', 'N'), struc.BondType.DOUBLE, False),
    (('ALA', 'GLY'), ('A', 'B'), ('C', 'N'), struc.BondType.SINGLE, False),
    (('CYS', 'CYS'), ('A', 'A'), ('SG', 'SG'), struc.BondType.COORDINATION, False),
])
def test_rf3_standard_residue_links(tmp_path, codes, chains, names, order, supported):
  parts, indices = [], []
  for index, (code, chain, name) in enumerate(zip(codes, chains, names, strict=True)):
    atoms = residue(code)
    atoms = atoms[(atoms.element != 'H') & (atoms.atom_name != 'OXT')]
    atoms.chain_id[:] = chain
    # Backbone adjacency follows source positions, including author-number gaps.
    atoms.res_id[:] = (3, 6)[index] if chains[0] == chains[1] else 1
    atoms.coord += index * 8
    indices.append(sum(len(part) for part in parts) + np.flatnonzero(atoms.atom_name == name)[0])
    parts.append(atoms)
  atoms = concatenate(parts)
  atoms.bonds.add_bond(*indices, order)
  path = tmp_path / 'links.cif'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True,
      extra_categories=explicit_bond_categories(atoms)))
  original = path.read_bytes()
  if supported:
    inp = annotated_cif_to_input(path, model='rosettafold3')
    assert inp.bonds_are_topology
    assert inp.bonded_atom_pairs
  else:
    kind = 'coordination' if order == struc.BondType.COORDINATION else 'noncanonical'
    with pytest.raises(ValueError, match=f'RoseTTAFold3 cannot encode {kind}.*residue tokens'):
      annotated_cif_to_input(path, model='rosettafold3')
  assert path.read_bytes() == original


def test_rf3_standard_link_with_modified_endpoint_is_supported(tmp_path):
  parts = []
  for code, chain, number in (('CYS', 'A', 1), ('CYS', 'A', 2), ('EDO', 'L', 1)):
    atoms = residue(code)
    atoms = atoms[(atoms.element != 'H') & (atoms.atom_name != 'OXT')]
    atoms.chain_id[:] = chain
    atoms.res_id[:] = number
    atoms.coord += len(parts) * 8
    parts.append(atoms)
  atoms = concatenate(parts)
  pairs = ((('A', 1, 'SG'), ('A', 2, 'SG')), (('A', 1, 'SG'), ('L', 1, 'C2')))
  for pair in pairs:
    indices = [np.flatnonzero((atoms.chain_id == c) & (atoms.res_id == r) & (atoms.atom_name == n))[0]
               for c, r, n in pair]
    atoms.bonds.add_bond(*indices, struc.BondType.SINGLE)
  path = tmp_path / 'modified.cif'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True,
      extra_categories=explicit_bond_categories(atoms)))
  inp = annotated_cif_to_input(path, model='rosettafold3')
  assert all(pair in inp.bonded_atom_pairs for pair in pairs)


def test_rf3_json_mode_disulfide_is_unchanged(tmp_path):
  inp = folding_input.Input(name='json_disulfide', rng_seeds=(7,), chains=(
      folding_input.ProteinChain(id='A', sequence='CC', ptms=(),
          unpaired_msa='', paired_msa='', templates=()),),
      bonded_atom_pairs=((('A', 1, 'SG'), ('A', 2, 'SG')),))
  path = tmp_path / 'json.cif'
  annotated_cif.write_fold_input_cif(inp, path)
  result = annotated_cif_to_input(path, model='rosettafold3')
  assert result.to_json() == inp.to_json()


@pytest.mark.parametrize('code,change', [
    (code, change) for code in ('HEM', 'HEA', 'CLA')
    for change in ('none', 'charge', 'element', 'bond_order', 'aromatic', 'topology',
                   'missing_atom', 'donor', 'custom_reference', 'linked_second', 'encoded_stereo')
    if change != 'encoded_stereo' or code != 'HEM'
])
def test_coordination_alias_reference_authority(monkeypatch, code, change):
  from atomworks.enums import ChainType
  from atomworks.io._pipeline import _retype_metal_bonds_to_coordination
  from atomworks.io.utils.atom_array_plus import as_atom_array
  from atomworks.io.utils.ccd import build_ccd_entries_from_cif_block
  # This tests the supplied legacy reference, independent of the ambient CCD
  # release. New explicit MetalCoord declarations have separate refusal tests.
  path = (Path(__file__).with_name('test_data') / 'metal_coordination'
          / f'{code}-legacy.cif.gz')
  with gzip.open(path, 'rt') as handle:
    block = CIFFile.read(handle).block
  template = build_ccd_entries_from_cif_block(block, on_mismatch='ignore')[code]
  observed = template[~np.isin(template.element, ('H', 'D', 'T'))].copy()
  observed.res_name[:] = 'ZAL'
  observed.chain_id[:] = 'A'
  observed.set_annotation('chain_type', np.full(len(observed), int(ChainType.NON_POLYMER)))
  _retype_metal_bonds_to_coordination(observed)
  metal = int(np.flatnonzero(np.isin(observed.element, ('FE', 'MG')))[0])
  nitrogen = int(np.flatnonzero(observed.atom_name == 'NA')[0])
  if change == 'charge':
    observed.charge[nitrogen] += 1
  elif change == 'element':
    observed.element[nitrogen] = 'O'
  elif change in ('bond_order', 'topology'):
    left, right, _ = next(b for b in observed.bonds.as_array()
                         if metal not in b[:2] and b[2] == struc.BondType.SINGLE)
    if change == 'topology':
      observed.bonds.remove_bond(int(left), int(right))
    else:
      observed.bonds.add_bond(int(left), int(right), struc.BondType.DOUBLE)
  elif change == 'aromatic':
    left, right, _ = next(b for b in observed.bonds.as_array()
                         if b[2] in (struc.BondType.AROMATIC_SINGLE, struc.BondType.AROMATIC_DOUBLE))
    observed.bonds.add_bond(int(left), int(right), struc.BondType.SINGLE)
  elif change == 'missing_atom':
    missing = int(np.flatnonzero(observed.element == 'O')[0])
    observed = observed[np.arange(len(observed)) != missing]
  elif change == 'donor':
    carbon = int(np.flatnonzero(observed.atom_name == 'CHA')[0])
    observed.bonds.remove_bond(nitrogen, metal)
    observed.bonds.add_bond(carbon, metal, struc.BondType.COORDINATION)
  elif change == 'custom_reference':
    template.charge[template.atom_name == 'NA'] += 1
  copies = [observed.copy(), observed.copy()]
  for number, atoms in enumerate(copies, 1):
    atoms.res_id[:] = number
  if change == 'linked_second':
    spectator = observed[:1].copy()
    spectator.res_name[:] = 'ZEXT'
    spectator.res_id[:] = 3
    copies.append(spectator)
  atoms = as_atom_array(concatenate(copies))
  if change == 'linked_second':
    atoms.bonds.add_bond(len(observed), len(atoms) - 1, struc.BondType.SINGLE)
  atoms._custom_ccd_registry = {code: template}
  original = atoms.copy()
  reference_original = template.copy()
  def fallback(*args, **kwargs):
    raise RuntimeError('reference reconstruction selected')
  monkeypatch.setattr(annotated_cif, '_alias_reference_ccd', fallback)
  if change == 'encoded_stereo':
    original_reader = annotated_cif.rdkit_utils.mol_from_ccd_cif
    def conflicting_stereo(*args, **kwargs):
      mol = original_reader(*args, **kwargs)
      atom = next(a for a in mol.GetAtoms() if a.HasProp('_CIPCode')
                  and a.GetProp('_CIPCode') in ('R', 'S'))
      atom.SetProp('_CIPCode', 'S' if atom.GetProp('_CIPCode') == 'R' else 'R')
      return mol
    monkeypatch.setattr(annotated_cif.rdkit_utils, 'mol_from_ccd_cif', conflicting_stereo)
    with pytest.raises(ValueError, match='Cannot preserve authored CCD stereochemistry'):
      annotated_cif._build_user_ccd_string(atoms, {'ZAL': code})
    return
  if change != 'none':
    with pytest.raises(RuntimeError, match='reference reconstruction selected'):
      annotated_cif._build_user_ccd_string(atoms, {'ZAL': code})
    return
  block = CIFFile.deserialize(annotated_cif._build_user_ccd_string(atoms, {'ZAL': code}))['ZAL']
  encoded = build_ccd_entries_from_cif_block(block, on_mismatch='ignore')['ZAL']
  # All authored atoms, including Hs and stereo context, survive intact.
  expected = template[np.argsort(template.atom_name)]
  actual = encoded[np.argsort(encoded.atom_name)]
  for field in ('atom_name', 'element', 'charge'):
    np.testing.assert_array_equal(actual.get_annotation(field), expected.get_annotation(field))
  np.testing.assert_allclose(actual.coord, expected.coord)
  assert actual.bonds.as_set() == expected.bonds.as_set()
  assert annotated_cif.component_stereochemistry(actual) == annotated_cif.component_stereochemistry(expected)
  np.testing.assert_array_equal(atoms.bonds.as_array(), original.bonds.as_array())
  np.testing.assert_array_equal(template.bonds.as_array(), reference_original.bonds.as_array())


def test_changed_authored_reference_warns_on_stereo_drop(tmp_path, caplog):
  from alphafold3.common.stereo_boundary_test import _custom
  path, _ = _custom(tmp_path, code='BTN', declare=True)
  original = CIFFile.read(path).block
  generated = CIFFile.read(path).block
  del generated['chem_comp_atom']['charge']
  annotated_cif._preserve_authored_stereo(generated, original, 'ZSTQ')
  assert 'Cannot retain authored stereo columns for ZSTQ' in caplog.text


def test_generated_ccd_and_coordinate_templates_ignore_writer_clock(tmp_path, monkeypatch):
  from atomworks.enums import ChainType
  from atomworks.io.utils import io_utils
  from atomworks.io.utils.ccd import atom_array_from_ccd_code
  from alphafold3.common.stereo_boundary_test import _custom

  source, _ = _custom(tmp_path, code='BTN', declare=True)
  atoms = atom_array_from_ccd_code('ALA')
  atoms = atoms[atoms.element != 'H']
  atoms.chain_id[:] = 'A'
  atoms.res_id[:] = 1
  atoms.set_annotation('chain_type', np.full(len(atoms), int(ChainType.POLYPEPTIDE_L)))
  atoms.set_annotation('condition_coordinate_1_atom', atoms.coord.copy())
  payloads = []
  for when in (datetime.datetime(2020, 2, 3, 4, 5, 6), datetime.datetime(2030, 4, 5, 6, 7, 8)):
    class Clock:
      @staticmethod
      def now():
        return when

    with monkeypatch.context() as patch:
      patch.setattr(io_utils, 'datetime', Clock)
      ccd = annotated_cif_to_input(source, rng_seeds=(1,)).user_ccd
      template = annotated_cif._coordinate_templates(atoms, np.ones(len(atoms), bool))['A']
    assert template.query_to_template_map == {0: 0}
    assert template.coordinate_target
    payloads.append((ccd, template.mmcif))
  assert payloads[0] == payloads[1]
  ccd_block, template_block = [CIFFile.deserialize(text).block for text in payloads[0]]
  assert 'pdbx_audit_revision_history' not in ccd_block
  assert template_block['pdbx_audit_revision_history']['revision_date'].as_item() == '1970-01-01'


@pytest.mark.parametrize('case', [
    '?', '.', '0', '1', 'no_metadata', 'missing_key', 'permutation',
    'copies', 'reacted', 'shadow', 'extra_H',
])
def test_alias_charge_requires_source_provenance(tmp_path, case):
  from atomworks.enums import ChainType
  from atomworks.io.utils.ccd import get_ccd_component_from_biotite
  from rdkit import Chem
  from alphafold3.data.tools import rdkit_utils

  refs = {code: get_ccd_component_from_biotite(code).copy() for code in ('ASN', 'LYS')}
  lys = refs['LYS']
  if case == 'shadow':
    lys.charge[lys.atom_name == 'NZ'] = 0
  elif case == 'extra_H':
    extra = lys[lys.atom_name == 'HZ3'].copy()
    extra.atom_name[:] = 'HZ4'
    refs['LYS'] = struc.concatenate([lys, extra])
    refs['LYS'].bonds.add_bond(int(np.flatnonzero(lys.atom_name == 'NZ')[0]), len(lys), struc.BondType.SINGLE)
  parts = []
  for chain in ('A', 'B') if case == 'copies' else ('A',):
    for code, chain_id in (('ASN', 'X' + chain), ('LYS', chain)):
      a = refs[code][(refs[code].element != 'H') & ~np.isin(refs[code].atom_name, ('OXT', 'ND2'))].copy()
      a.chain_id[:] = chain_id
      a.res_id[:] = 1
      a.set_annotation('chain_type', np.full(len(a), ChainType.POLYPEPTIDE_L))
      a.charge[:] = 0
      parts.append(a)
  atoms = struc.concatenate(parts)
  for chain in ('A', 'B') if case == 'copies' else ('A',):
    indices = [int(np.flatnonzero((atoms.chain_id == ch) & (atoms.atom_name == name))[0])
               for ch, name in [('X' + chain, 'CG'), (chain, 'NZ' if case == 'reacted' else 'N')]]
    atoms.bonds.add_bond(*indices, struc.BondType.SINGLE)
  if case in ('no_metadata', 'missing_key'):
    residue = atoms[atoms.chain_id == 'A'].copy()
    residue.res_name[:] = 'ZLY'
    kwargs = {} if case == 'no_metadata' else {'authored_charges': {}}
    with pytest.raises(ValueError, match='Explicit valence'):
      annotated_cif._alias_reference_ccd(residue, lys, {}, **kwargs)
    return
  path = tmp_path / 'charge.cif'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True,
      ccd_entries=refs, extra_categories=annotated_cif.explicit_bond_categories(atoms)))
  cif = CIFFile.read(path)
  sites = cif.block['atom_site']
  q = np.full(sites.row_count, '?', dtype='U1')
  nz = (sites['label_comp_id'].as_array(str) == 'LYS') & (sites['label_atom_id'].as_array(str) == 'NZ')
  q[nz] = case if case in ('?', '.', '0', '1') else '0' if case == 'reacted' else '?'
  if case == 'copies':
    q[nz & (sites['label_asym_id'].as_array(str) == 'B')] = '1'
  sites['pdbx_formal_charge'] = q
  if case == 'permutation':
    for category in ('chem_comp_atom', 'chem_comp_bond', 'atom_site'):
      table = cif.block[category]
      order = np.arange(table.row_count)[::-1]
      cif.block[category] = CIFCategory({key: value.as_array()[order] for key, value in table.items()})
  cif.write(path)
  for model in ('openfold3', 'openbind0'):
    if case in ('0', 'shadow', 'extra_H'):
      with pytest.raises(ValueError):
        annotated_cif.annotated_cif_to_input(path, model=model)
      continue
    inp = annotated_cif.annotated_cif_to_input(path, model=model)
    found = []
    entries = annotated_cif.cif_dict.parse_multi_data_cif(inp.user_ccd)
    for chain in inp.protein_chains:
      if chain.id not in ('A', 'B'):
        continue
      code = dict((position, code) for code, position in chain.ptms)[1]
      mol = rdkit_utils.mol_from_ccd_cif(entries[code], force_parse=False, remove_hydrogens=False)
      Chem.SanitizeMol(mol)
      for atom in mol.GetAtoms():
        if atom.GetProp('atom_name') == 'NZ':
          found.append((atom.GetFormalCharge(), sum(n.GetAtomicNum() == 1 for n in atom.GetNeighbors())))
    assert found == ([(0, 2)] if case == 'reacted' else [(1, 3)] * (2 if case == 'copies' else 1))


@pytest.mark.parametrize('model', ['openfold3', 'openbind0'])
@pytest.mark.parametrize('code,atom,kind', [('EDO', 'C2', struc.BondType.SINGLE),
    ('EDO', 'C2', struc.BondType.COORDINATION), ('ZN', 'ZN', struc.BondType.COORDINATION)])
@pytest.mark.parametrize('reverse', [False, True])
def test_annotated_coordination_does_not_atomize_protein(tmp_path, model, code, atom, kind, reverse):
  from alphafold3.model.pipeline.typed_bond_features_test import _features

  parts = []
  for name, chain, number in [('CYS', 'A', 1), ('ALA', 'A', 2), (code, 'L', 1)]:
    atoms = residue(name)
    atoms = atoms[~np.isin(atoms.element, ['H', 'D']) & (atoms.atom_name != 'OXT')]
    atoms.chain_id[:] = chain
    atoms.res_id[:] = number
    atoms.coord += len(parts) * 7
    parts.append(atoms)
  atoms = struc.concatenate(parts)
  pair = [('A', 1, 'SG'), ('L', 1, atom)]
  if reverse:
    pair.reverse()
  indices = [np.flatnonzero((atoms.chain_id == chain) & (atoms.res_id == number) & (atoms.atom_name == name))[0]
             for chain, number, name in pair]
  atoms.bonds.add_bond(*indices, kind)
  path = tmp_path / 'contact.cif'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True,
      extra_categories=annotated_cif.explicit_bond_categories(atoms)))
  inp = annotated_cif.annotated_cif_to_input(path, model=model)
  assert bool(inp.protein_chains[0].ptms) == (kind == struc.BondType.SINGLE)
  assert ('metalc' in (inp.bonded_atom_types or ())) == (kind == struc.BondType.COORDINATION)
  _, _, tokens, matrix = _features(inp, model)
  protein_tokens = {t for (chain, number, _), t in tokens.items() if chain == 'A' and number == 1}
  assert (len(protein_tokens) > 1) == (kind == struc.BondType.SINGLE)
  left, right = (tokens[e] for e in pair)
  assert bool(matrix[left, right] or matrix[right, left]) == (kind == struc.BondType.SINGLE)


@pytest.mark.parametrize('model', ['openfold3', 'openbind0'])
@pytest.mark.parametrize('code', ['G', 'DT'])
@pytest.mark.parametrize('numbers,reverse', [((1, 2), False), ((5, 19), True)])
@pytest.mark.parametrize('link', ['backbone', 'base', 'five_prime'])
def test_of3_nucleic_links_follow_native_atomization(tmp_path, model, code, numbers, reverse, link):
  from alphafold3.model.pipeline.typed_bond_features_test import _features

  parts = []
  for number in numbers:
    atoms = residue(code)
    atoms = atoms[~np.isin(atoms.element, ['H', 'D']) & ~np.isin(atoms.atom_name, ['OP3', 'O3P'])]
    atoms.chain_id[:] = 'R'
    atoms.res_id[:] = number
    atoms.coord += len(parts) * 8
    parts.append(atoms)
  atoms = struc.concatenate(parts)
  names = (("O3'", 'P') if link == 'backbone' else ("O5'", 'P') if link == 'five_prime'
           else ('N2', 'N2') if code == 'G' else ('C7', 'C7'))
  endpoints = [('R', number, name) for number, name in zip(numbers, names, strict=True)]
  if reverse:
    endpoints.reverse()
  indices = [np.flatnonzero((atoms.res_id == number) & (atoms.atom_name == name))[0]
             for _, number, name in endpoints]
  atoms.bonds.add_bond(*indices, struc.BondType.SINGLE)
  path = tmp_path / 'nucleic.cif'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True,
      extra_categories=annotated_cif.explicit_bond_categories(atoms)))
  if link == 'five_prime':
    with pytest.raises(ValueError, match='cannot encode noncanonical nucleic link'):
      annotated_cif.annotated_cif_to_input(path, model=model)
    return
  inp = annotated_cif.annotated_cif_to_input(path, model=model)
  _, _, tokens, matrix = _features(inp, model)
  for number in numbers:
    residue_tokens = {t for (chain, res, _), t in tokens.items() if chain == 'R' and res == number}
    assert (len(residue_tokens) > 1) == (link == 'base')
  left, right = [tokens[e] for e in endpoints]
  assert bool(matrix[left, right] or matrix[right, left]) == (link == 'base')
  if link == 'backbone':
    assert tuple(inp.model_residue_id('R', number) for number in numbers) == (1, 2)


@pytest.mark.parametrize('order', [struc.BondType.SINGLE, struc.BondType.DOUBLE, struc.BondType.COORDINATION])
def test_nucleic_atomization_uses_covalent_links_only(order):
  parts = []
  for number in (1, 2):
    atoms = residue('DT')
    atoms.chain_id[:] = 'R'
    atoms.res_id[:] = number
    parts.append(atoms)
  atoms = struc.concatenate(parts)
  indices = [np.flatnonzero((atoms.res_id == number) & (atoms.atom_name == 'C5'))[0] for number in (1, 2)]
  atoms.bonds.add_bond(*indices, order)
  renamed = annotated_cif._atomize_linked_residues(atoms, ligand_bonds=True)
  assert bool(np.all(renamed.res_name != 'DT')) == (order != struc.BondType.COORDINATION)
  assert np.all(atoms.res_name == 'DT')


@pytest.mark.parametrize('custom', [0, 1, 2])
def test_noncanonical_backbone_link_needs_both_atomized_endpoints(custom):
  parts = []
  for number in (1, 2):
    atoms = residue('G')
    atoms.chain_id[:] = 'R'
    atoms.res_id[:] = number
    atoms.set_annotation('is_nucleic_acid', np.ones(len(atoms), dtype=bool))
    if number <= custom:
      atoms.res_name[:] = f'XAA{number}'
    parts.append(atoms)
  atoms = struc.concatenate(parts)
  indices = [np.flatnonzero((atoms.res_id == number) & (atoms.atom_name == name))[0]
             for number, name in [(1, "O5'"), (2, 'P')]]
  atoms.bonds.add_bond(*indices, struc.BondType.SINGLE)
  if custom == 2:
    annotated_cif._validate_openbind_nucleic_links(atoms)
  else:
    with pytest.raises(ValueError, match='cannot encode noncanonical nucleic link'):
      annotated_cif._validate_openbind_nucleic_links(atoms)


@pytest.mark.parametrize('model', ['alphafold3', 'openfold3', 'rosettafold3'])
@pytest.mark.parametrize('code', ['N', 'DN'])
@pytest.mark.parametrize('other_chain', [False, True])
def test_entirely_unknown_nucleic_chain_is_refused(tmp_path, model, code, other_chain):
  atoms = struc.AtomArray(2)
  atoms.res_name[:] = code
  atoms.atom_name[:] = 'P'
  atoms.element[:] = 'P'
  atoms.chain_id[:] = 'R'
  atoms.res_id[:] = [1, 2]
  atoms.coord[:] = [[0, 0, 0], [6, 0, 0]]
  atoms.bonds = struc.BondList(2)
  if other_chain:
    protein = residue('ALA')
    protein = protein[protein.element != 'H']
    protein.chain_id[:] = 'A'
    atoms = struc.concatenate([atoms, protein])
  path = tmp_path / 'unknown.cif'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True))
  with pytest.raises(ValueError, match='Entirely unknown nucleic sequence in chains.*R'):
    annotated_cif_to_input(path, model=model)


@pytest.mark.parametrize('codes', [('N', 'A'), ('DN', 'DA'), ('PSU',)])
def test_identified_or_modified_nucleic_chain_is_retained(tmp_path, codes):
  parts = []
  for number, code in enumerate(codes, 1):
    if code in ('N', 'DN'):
      atoms = struc.AtomArray(1)
      atoms.res_name[:] = code
      atoms.atom_name[:] = 'P'
      atoms.element[:] = 'P'
      atoms.bonds = struc.BondList(1)
    else:
      atoms = residue(code)
      atoms = atoms[~np.isin(atoms.element, ['H', 'D'])]
    atoms.chain_id[:] = 'R'
    atoms.res_id[:] = number
    atoms.coord += number * 8
    parts.append(atoms)
  path = tmp_path / 'identified.cif'
  atom_array_to_file(struc.concatenate(parts), path, config=CIFWriteConfig(include_entity_categories=True))
  inp = annotated_cif_to_input(path, model='alphafold3')
  assert len(inp.chains) == 1
  assert inp.chains[0].id == 'R'


def test_amide_leaving_atom_skips_backbone_carbon():
  asn = residue('ASN')
  asn = asn[(asn.element != 'H') & ~np.isin(asn.atom_name, ('OXT', 'ND2'))]
  asn.chain_id[:] = 'A'
  asn.res_id[:] = 1
  lys = residue('LYS')
  lys = lys[(lys.element != 'H') & (lys.atom_name != 'OXT')]
  lys.chain_id[:] = 'A'
  lys.res_id[:] = 2
  atoms = struc.concatenate([asn, lys])
  cg = int(np.flatnonzero((atoms.res_id == 1) & (atoms.atom_name == 'CG'))[0])
  c = int(np.flatnonzero((atoms.res_id == 1) & (atoms.atom_name == 'C'))[0])
  n = int(np.flatnonzero((atoms.res_id == 2) & (atoms.atom_name == 'N'))[0])
  nz = int(np.flatnonzero((atoms.res_id == 2) & (atoms.atom_name == 'NZ'))[0])
  atoms.bonds.add_bond(c, n, struc.BondType.SINGLE)
  atoms.bonds.add_bond(cg, nz, struc.BondType.SINGLE)
  # Backbone carbonyl C never produces a leaving amide nitrogen, whereas reacted ASN CG detects ND2.
  assert annotated_cif._amide_leaving_atom(atoms, c, n) is None
  assert annotated_cif._amide_leaving_atom(atoms, cg, nz) == 'ND2'


def test_aromatic_kekule_guard_rolls_back_partial_or_invalid_orders(monkeypatch):
  phe = residue('PHE')
  phe = phe[phe.element != 'H']
  phe.res_name[:] = 'ZPH'
  phe.chain_id[:] = 'A'
  phe.res_id[:] = 1
  cif = annotated_cif._build_user_ccd_string(phe, {'ZPH': 'PHE'})
  assert 'data_ZPH' in cif
  # If a malformed Kekulé rewrite drops bond sanitization, _build_user_ccd_string must roll back rather than emit invalid CCD.
  from alphafold3.data.tools import rdkit_utils
  orig_mol = rdkit_utils.mol_from_ccd_cif
  calls = []

  def fail_first_rewritten(cif_obj, *args, **kwargs):
    calls.append(list(cif_obj.get('_chem_comp_bond.value_order', ())))
    if len(calls) == 1:
      raise ValueError('bad kekule')
    return orig_mol(cif_obj, *args, **kwargs)

  monkeypatch.setattr(rdkit_utils, 'mol_from_ccd_cif', fail_first_rewritten)
  rolled_back = annotated_cif._build_user_ccd_string(phe, {'ZPH': 'PHE'})
  assert 'data_ZPH' in rolled_back
  assert len(calls) >= 1


def _water_fixture(tmp_path, waters):
  """ALA-GLY with HOH and DOD on their own water chains, as an RCSB entry carries them."""
  parts = [_residues(['ALA', 'GLY'])]
  for number, (chain, code) in enumerate(waters, 101):
    water = residue('HOH')
    water = water[water.element != 'H']
    water.res_name[:] = code
    water.chain_id[:] = chain
    water.res_id[:] = number
    water.hetero[:] = True
    water.coord += [number % 100 * 3, 9, 9]
    parts.append(water)
  path = tmp_path / f'water{len(waters)}.cif'
  atom_array_to_file(concatenate(parts), path, config=CIFWriteConfig(include_entity_categories=True))
  return path


@pytest.mark.parametrize('model', ['alphafold3', 'boltz2'])
def test_structure_input_drops_waters_and_says_so(tmp_path, caplog, model):
  # 1UBQ.cif folded its 58 waters as a ligand chain (134 tokens, not 76); stock AF3 reads
  # structures with include_water=False. A JSON job naming a water is not filtered here.
  plain = annotated_cif_to_input(_water_fixture(tmp_path, []), name='x', model=model)
  caplog.clear()
  with caplog.at_level('WARNING'):
    wet = annotated_cif_to_input(
        _water_fixture(tmp_path, [('W', 'HOH'), ('W', 'HOH'), ('V', 'DOD')]), name='x', model=model)
  assert [type(c).__name__ for c in wet.chains] == ['ProteinChain']
  assert wet.chains == plain.chains
  assert 'dropped 3 waters, as AlphaFold 3 does' in caplog.text
