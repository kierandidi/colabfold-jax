"""Custom CCD stereo is either retained from its reference or refused."""

import numpy as np
import pytest
import biotite.structure as struc
from alphafold3.common.annotated_cif import _build_user_ccd_string, annotated_cif_to_input, read_annotated_structure
from alphafold3.common.structure_io import component_stereochemistry
from alphafold3.cpp import cif_dict
from alphafold3.data.tools import rdkit_utils
from atomworks.enums import ChainType
from atomworks.io import CIFWriteConfig, atom_array_to_file
from atomworks.io.utils.ccd import atom_array_from_ccd_code, get_ccd_component_from_biotite
from atomworks.io.utils.atom_array_plus import as_atom_array
from biotite.structure.io.pdbx import CIFCategory, CIFFile


def _custom(tmp_path, *, code='BTN', heavy_only=False, mirror_reference=False,
            mirror_sites=False, declare=True, contradict=False, reference=None):
  reference = (get_ccd_component_from_biotite(code) if reference is None else reference).copy()
  if heavy_only:
    reference = reference[~np.isin(reference.element, ('H', 'D'))]
  reference.res_name[:] = 'ZSTQ'
  reference.res_id[:] = 1
  reference.chain_id[:] = 'A'
  reference.hetero[:] = True
  reference.set_annotation('chain_type', np.full(len(reference), int(ChainType.NON_POLYMER)))
  observed = reference[~np.isin(reference.element, ('H', 'D'))].copy()
  if mirror_reference:
    reference.coord[:, 0] *= -1
  if mirror_sites:
    observed.coord[:, 0] *= -1
  expected = component_stereochemistry(reference) or {}
  path = tmp_path / 'custom.cif'
  atom_array_to_file(observed, path, config=CIFWriteConfig(
      include_entity_categories=True, ccd_entries={'ZSTQ': reference}))
  if declare:
    cif = CIFFile.read(path)
    table = cif.block['chem_comp_atom']
    labels = {key[1]: value for key, value in expected.items() if key[0] == 'atom'}
    if contradict:
      labels = {name: {'R': 'S', 'S': 'R'}[value] for name, value in labels.items()}
    table['pdbx_stereo_config'] = [labels.get(name, 'N') for name in table['atom_id'].as_array(str)]
    if 'chem_comp_bond' in cif.block:
      bonds = cif.block['chem_comp_bond']
      labels = {key[1:]: value for key, value in expected.items() if key[0] == 'bond'}
      if contradict:
        labels = {names: {'E': 'Z', 'Z': 'E'}[value] for names, value in labels.items()}
      bonds['pdbx_stereo_config'] = [labels.get(tuple(sorted(pair)), 'N') for pair in zip(
          bonds['atom_id_1'].as_array(str), bonds['atom_id_2'].as_array(str), strict=True)]
    cif.write(path)
  return path, expected


def _encoded_stereo(inp):
  code, = inp.ligands[0].ccd_ids
  block = cif_dict.parse_multi_data_cif(inp.user_ccd)[code]
  encoded = rdkit_utils.mol_from_ccd_cif(block)
  result = {('atom', atom.GetProp('atom_name')): atom.GetProp('_CIPCode')
            for atom in encoded.GetAtoms() if atom.HasProp('_CIPCode')}
  result.update({('bond', *sorted((bond.GetBeginAtom().GetProp('atom_name'),
                                  bond.GetEndAtom().GetProp('atom_name')))):
                 str(bond.GetStereo()).removeprefix('STEREO')
                 for bond in encoded.GetBonds() if str(bond.GetStereo()) != 'STEREONONE'})
  return result


@pytest.mark.parametrize('heavy_only', [False, True])
@pytest.mark.parametrize('code', ['BTN', 'FUM'])
def test_conflicting_custom_declarations_refuse_before_conversion(tmp_path, heavy_only, code):
  path, expected = _custom(tmp_path, code=code, heavy_only=heavy_only, contradict=True)
  assert len(expected) == (3 if code == 'BTN' else 1)
  with pytest.raises(ValueError, match='declared stereochemistry conflicts'):
    read_annotated_structure(path)


@pytest.mark.parametrize('declare', [False, True])
@pytest.mark.parametrize('mirror', [False, True])
def test_heavy_only_stereo_cannot_silently_disappear(tmp_path, declare, mirror):
  path, expected = _custom(tmp_path, heavy_only=True, declare=declare,
                           mirror_reference=mirror, mirror_sites=mirror)
  assert len(expected) == 3
  read_annotated_structure(path)  # Reference declarations themselves are coherent.
  with pytest.raises(ValueError, match='Cannot preserve authored CCD stereochemistry'):
    annotated_cif_to_input(path, rng_seeds=(1,))


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('code', ['BTN', 'FUM'])
def test_complete_reference_preserves_custom_stereo(tmp_path, mirror, code):
  path, expected = _custom(tmp_path, code=code, mirror_reference=mirror, mirror_sites=mirror)
  assert expected
  inp = annotated_cif_to_input(path, rng_seeds=(1,))
  assert _encoded_stereo(inp) == expected


@pytest.mark.parametrize('reference,sites', [(True, False), (False, True)])
def test_unconditioned_sites_do_not_override_authored_reference(tmp_path, reference, sites):
  path, expected = _custom(tmp_path, mirror_reference=reference, mirror_sites=sites)
  inp = annotated_cif_to_input(path, rng_seeds=(1,))
  assert _encoded_stereo(inp) == expected


def test_achiral_heavy_only_component_stays_supported(tmp_path):
  path, expected = _custom(tmp_path, code='GOL', heavy_only=True)
  assert not expected
  assert annotated_cif_to_input(path, rng_seeds=(1,)).ligands


@pytest.mark.parametrize('heavy_only', [False, True])
@pytest.mark.parametrize('categories', [
    ('chem_comp_atom',), ('chem_comp_bond',), ('chem_comp_atom', 'chem_comp_bond')])
def test_reference_row_order_cannot_bypass_preservation(tmp_path, heavy_only, categories):
  path, expected = _custom(tmp_path, heavy_only=heavy_only)
  cif = CIFFile.read(path)
  for category in categories:
    table = cif.block[category]
    order = np.random.default_rng(42).permutation(table.row_count)
    cif.block[category] = CIFCategory({k: v.as_array()[order] for k, v in table.items()})
  cif.write(path)
  if heavy_only:
    with pytest.raises(ValueError, match='Cannot preserve authored CCD stereochemistry'):
      annotated_cif_to_input(path, rng_seeds=(1,))
  else:
    assert _encoded_stereo(annotated_cif_to_input(path, rng_seeds=(1,))) == expected


@pytest.mark.parametrize('atom_count', [1, 2])
def test_single_atom_and_bondless_custom_components(tmp_path, atom_count):
  reference = struc.concatenate([get_ccd_component_from_biotite('NA').copy()
                                 for _ in range(atom_count)])
  reference.res_name[:] = 'ZION'
  reference.res_id[:] = 1
  reference.chain_id[:] = 'A'
  reference.atom_name = np.asarray([f'NA{i}' for i in range(atom_count)])
  reference.coord = np.asarray([[4.0 * i, 0.0, 0.0] for i in range(atom_count)], dtype=np.float32)
  reference.set_annotation('chain_type', np.full(atom_count, int(ChainType.NON_POLYMER)))
  reference.bonds = struc.BondList(atom_count)
  assert component_stereochemistry(reference) == {}
  path = tmp_path / 'bondless.cif'
  atom_array_to_file(reference, path, config=CIFWriteConfig(
      include_entity_categories=True, ccd_entries={'ZION': reference}))
  if atom_count == 1:
    inp = annotated_cif_to_input(path, rng_seeds=(1,))
    code, = inp.ligands[0].ccd_ids
    user_ccd = inp.user_ccd
  else:
    # The existing annotated reader refuses multi-atom CCDs without a bond
    # table. Its direct CCD builder and JSON consumer support bondless graphs.
    with pytest.raises(ValueError, match='incomplete authored chemistry'):
      read_annotated_structure(path)
    atoms = as_atom_array(reference)
    atoms._custom_ccd_registry = {'ZION': reference}
    code, user_ccd = 'ZION', _build_user_ccd_string(atoms)
  mol = rdkit_utils.mol_from_ccd_cif(cif_dict.parse_multi_data_cif(user_ccd)[code])
  assert mol.GetNumAtoms() == atom_count
  assert mol.GetNumBonds() == 0


def test_square_planar_center_does_not_claim_tetrahedral_r_s(tmp_path):
  # Use a fixed bundled definition, independent of the configured CCD mirror.
  # Heavy atoms isolate the square-planar geometry from acid protonation.
  reference = get_ccd_component_from_biotite('HEM')
  from alphafold3.common.structure_io import _retype_metal_bonds_to_coordination
  reference = _retype_metal_bonds_to_coordination(reference[reference.element != 'H'])
  path, expected = _custom(tmp_path, reference=reference)
  assert ('atom', 'FE') not in expected
  # CCD serialization cannot retain these dative edges through the baseline
  # production reader. Refuse instead of changing runtime RDKit or chemistry.
  with pytest.raises(ValueError, match='Explicit valence'):
    annotated_cif_to_input(path, rng_seeds=(1,))
  cif = CIFFile.read(path)
  table = cif.block['chem_comp_atom']
  labels = table['pdbx_stereo_config'].as_array(str)
  labels[table['atom_id'].as_array(str) == 'FE'] = 'R'
  table['pdbx_stereo_config'] = labels
  cif.write(path)
  with pytest.raises(ValueError, match='Explicit valence|declared stereochemistry conflicts'):
    read_annotated_structure(path)


def test_invalid_protonated_oxygen_reference_refuses():
  reference = get_ccd_component_from_biotite('GOL').copy()
  reference.charge[reference.atom_name == 'O1'] = -1  # Retain its C and H bonds.
  with pytest.raises(ValueError, match='Explicit valence'):
    component_stereochemistry(reference)


@pytest.mark.parametrize('case', [
    'complete', 'partial', 'partial_implicit', 'all_missing', 'missing_center',
    'missing_H1', 'missing_O1', 'planar', 'coincident_center', 'coincident_neighbors',
    'infinite_center', 'infinite_remote', 'all_infinite', 'remote_stereo', 'double_bond',
])
def test_partial_reference_requires_complete_tetrahedral_frames(case):
  reference = get_ccd_component_from_biotite('A1H7V').copy()
  expected = {('atom', name): value for name, value in
              {'C1': 'R', 'C2': 'R', 'C3': 'S', 'C4': 'S', 'C5': 'R'}.items()}
  if case == 'partial_implicit':
    reference = reference[reference.element != 'H']
  if case != 'complete':
    reference.coord[np.isin(reference.atom_name, ['CA' + letter for letter in 'CDEFGHIJKL'])] = np.nan
  def index(name):
    return int(np.flatnonzero(reference.atom_name == name)[0])
  if case == 'all_missing':
    reference.coord[:] = np.nan
  elif case == 'all_infinite':
    reference.coord[:] = np.inf
  elif case.startswith('missing_'):
    reference.coord[index('C1' if case == 'missing_center' else case.removeprefix('missing_'))] = np.nan
  elif case == 'planar':
    neighbors, _ = reference.bonds.get_bonds(index('C1'))
    reference.coord[[index('C1'), *neighbors], 2] = 0
  elif case.startswith('coincident_'):
    reference.coord[index('H1')] = reference.coord[index('C1' if case == 'coincident_center' else 'O1')]
  elif case.startswith('infinite_'):
    reference.coord[index('C1' if case == 'infinite_center' else 'CAC')] = np.inf
  elif case == 'remote_stereo':
    remote = get_ccd_component_from_biotite('BTN').copy()
    remote.atom_name = np.asarray(['remote_' + str(name) for name in remote.atom_name])
    remote.coord[:] = np.nan
    reference = struc.concatenate([reference, remote])
  elif case == 'double_bond':
    reference = get_ccd_component_from_biotite('FUM').copy()
    reference.coord[0] = np.nan
  original = reference.copy()
  for order in (np.arange(len(reference)), np.random.default_rng(7).permutation(len(reference))):
    if case == 'all_missing':
      assert component_stereochemistry(reference[order]) is None
    elif case in ('complete', 'partial', 'partial_implicit'):
      assert component_stereochemistry(reference[order]) == expected
    else:
      with pytest.raises(ValueError, match='Cannot validate authored component stereochemistry'):
        component_stereochemistry(reference[order])
  np.testing.assert_array_equal(reference.coord, original.coord)
  np.testing.assert_array_equal(reference.charge, original.charge)
  np.testing.assert_array_equal(reference.bonds.as_array(), original.bonds.as_array())


@pytest.mark.parametrize('code', ['ALA', 'SIA', 'SAM', 'FUM'])
@pytest.mark.parametrize('change', [
    'catalogue', 'heavy_only', 'absent_charge', 'unknown_charge', 'dot_charge', 'zero_charge', 'changed_charge',
    'changed_graph', 'changed_element', 'changed_stereo', 'custom_code', 'partial_frame', 'missing_atom',
    'hydrogen_delete', 'hydrogen_add', 'hydrogen_swap', 'hydrogen_charge', 'hydrogen_d', 'hydrogen_t',
])
def test_missing_reference_stereo_requires_exact_catalogue(tmp_path, code, change):
  from alphafold3.common import structure_io
  cached = [entry for include in (False, True)
            for entry in structure_io._catalogue_references(code, include_hydrogens=include)]
  originals = [entry.copy() for entry in cached]
  reference = get_ccd_component_from_biotite(code).copy()
  path, _ = _custom(tmp_path, reference=reference)
  block = CIFFile.read(path).block
  for category, field in [('chem_comp', 'id'), ('chem_comp_atom', 'comp_id'), ('chem_comp_bond', 'comp_id')]:
    block[category][field] = [code] * block[category].row_count
  atoms, bonds = block['chem_comp_atom'], block['chem_comp_bond']
  if change == 'partial_frame':
    center = next(iter(component_stereochemistry(reference)))[1]
    for axis in 'xyz':
      values = atoms[f'pdbx_model_Cartn_{axis}_ideal'].as_array(float)
      values[atoms['atom_id'].as_array(str) == center] = np.nan
      atoms[f'pdbx_model_Cartn_{axis}_ideal'] = values
  else:
    for axis in 'xyz':
      del atoms[f'pdbx_model_Cartn_{axis}_ideal']
  if change == 'heavy_only':
    names = atoms['atom_id'].as_array(str)[atoms['type_symbol'].as_array(str) != 'H']
    keep_atoms = np.isin(atoms['atom_id'].as_array(str), names)
    keep_bonds = (np.isin(bonds['atom_id_1'].as_array(str), names)
                  & np.isin(bonds['atom_id_2'].as_array(str), names))
    block['chem_comp_atom'] = CIFCategory({key: value.as_array(str)[keep_atoms] for key, value in atoms.items()})
    block['chem_comp_bond'] = CIFCategory({key: value.as_array(str)[keep_bonds] for key, value in bonds.items()})
  elif change == 'absent_charge':
    del atoms['charge']
  elif change in ('unknown_charge', 'dot_charge', 'zero_charge'):
    atoms['charge'] = [{'unknown_charge': '?', 'dot_charge': '.', 'zero_charge': '0'}[change]] * atoms.row_count
  elif change == 'changed_charge':
    values = atoms['charge'].as_array(int)
    values[0] += 1
    atoms['charge'] = values
  elif change == 'changed_graph':
    block['chem_comp_bond'] = CIFCategory({key: value.as_array(str)[1:] for key, value in bonds.items()})
  elif change == 'changed_element':
    values = atoms['type_symbol'].as_array(str)
    values[0] = 'S' if values[0] != 'S' else 'C'
    atoms['type_symbol'] = values
  elif change == 'changed_stereo':
    for table in (atoms, bonds):
      table['pdbx_stereo_config'] = [{'R': 'S', 'S': 'R', 'E': 'Z', 'Z': 'E'}.get(value, value)
                                    for value in table['pdbx_stereo_config'].as_array(str)]
  elif change == 'custom_code':
    for category, field in [('chem_comp', 'id'), ('chem_comp_atom', 'comp_id'), ('chem_comp_bond', 'comp_id')]:
      block[category][field] = ['ZSTQ'] * block[category].row_count
    reference.res_name[:] = 'ZSTQ'
  elif change == 'missing_atom':
    heavy = reference[reference.element != 'H']
    stereo_atoms = {key[1] for key in component_stereochemistry(reference) if key[0] == 'atom'}
    missing = next(str(name) for i, name in enumerate(heavy.atom_name)
                   if name not in stereo_atoms and len(heavy.bonds.get_bonds(i)[0]) == 1)
    keep_atoms = atoms['atom_id'].as_array(str) != missing
    keep_bonds = ((bonds['atom_id_1'].as_array(str) != missing)
                  & (bonds['atom_id_2'].as_array(str) != missing))
    block['chem_comp_atom'] = CIFCategory({key: value.as_array(str)[keep_atoms] for key, value in atoms.items()})
    block['chem_comp_bond'] = CIFCategory({key: value.as_array(str)[keep_bonds] for key, value in bonds.items()})
    reference = reference[reference.atom_name != missing]
  elif change.startswith('hydrogen_'):
    hydrogens = np.flatnonzero(reference.element == 'H')
    hydrogen = int(hydrogens[0])
    name = str(reference.atom_name[hydrogen])
    if change == 'hydrogen_delete':
      keep_atoms = atoms['atom_id'].as_array(str) != name
      keep_bonds = ((bonds['atom_id_1'].as_array(str) != name)
                    & (bonds['atom_id_2'].as_array(str) != name))
      block['chem_comp_atom'] = CIFCategory({key: value.as_array(str)[keep_atoms] for key, value in atoms.items()})
      block['chem_comp_bond'] = CIFCategory({key: value.as_array(str)[keep_bonds] for key, value in bonds.items()})
    elif change == 'hydrogen_add':
      index = int(np.flatnonzero(atoms['atom_id'].as_array(str) == name)[0])
      columns = {key: list(value.as_array(str)) + [value.as_array(str)[index]] for key, value in atoms.items()}
      columns['atom_id'][-1] = 'HXEX'
      block['chem_comp_atom'] = CIFCategory(columns)
    elif change == 'hydrogen_swap':
      parent = reference.bonds.get_bonds(hydrogen)[0][0]
      second = next(int(i) for i in hydrogens if reference.bonds.get_bonds(int(i))[0][0] != parent)
      other = str(reference.atom_name[second])
      for field in ('atom_id_1', 'atom_id_2'):
        bonds[field] = [other if value == name else name if value == other else value
                        for value in bonds[field].as_array(str)]
    elif change == 'hydrogen_charge':
      values = atoms['charge'].as_array(int)
      values[atoms['atom_id'].as_array(str) == name] = 1
      atoms['charge'] = values
    else:
      values = atoms['type_symbol'].as_array(str)
      values[atoms['atom_id'].as_array(str) == name] = 'D' if change == 'hydrogen_d' else 'T'
      atoms['type_symbol'] = values
  observed = reference[reference.element != 'H']
  original = observed.copy()
  original_block = block.serialize()
  accepted = change in ('catalogue', 'heavy_only', 'absent_charge') or (change == 'zero_charge' and code != 'SAM')
  if accepted:
    structure_io._validate_structure_chemistry(observed, block, [None] * len(observed))
  else:
    with pytest.raises(ValueError):
      structure_io._validate_structure_chemistry(observed, block, [None] * len(observed))
  np.testing.assert_array_equal(observed.coord, original.coord)
  np.testing.assert_array_equal(observed.charge, original.charge)
  np.testing.assert_array_equal(observed.bonds.as_array(), original.bonds.as_array())
  assert block.serialize() == original_block
  for entry, original in zip(cached, originals, strict=True):
    for field in ('coord', 'charge', 'atom_name', 'element'):
      np.testing.assert_array_equal(getattr(entry, field), getattr(original, field))
    np.testing.assert_array_equal(entry.bonds.as_array(), original.bonds.as_array())


# The wwPDB dictionary's labels at a lone pair: SAM's sulfonium SD (three
# neighbours) and benzamidine's imine C=N1 (one substituent on N1). RDKit's
# legacy ranking gave SD R from the ideal coordinates; the full CIP rules, with
# the lone pair lowest, give the dictionary's S.
_LONE_PAIR_LABELS = {
    'SAM': {('atom', 'SD'): 'S'},
    'BEN': {('bond', 'C', 'N1'): 'E'},
}
# Dictionary labels, by atom name or sorted bond pair, as the wwPDB CCD declares them.
_DECLARED = {
    'SAM': {'CA': 'S', 'SD': 'S', "C4'": 'S', "C3'": 'S', "C2'": 'R', "C1'": 'R'},
    'BEN': {('C', 'N1'): 'E'},
    # Methionine sulfoxide: S has one terminal O, so it stays a checked centre.
    'SME': {'CA': 'S', 'S': 'R'},
    # A dinucleotide polyphosphate: its three P carry two terminal O each.
    'G1G': {'C41': 'R', 'C42': 'R', 'C43': 'R', 'C44': 'R', 'PA': 'R', 'PB': 'R', 'PG': 'S',
            'C24': 'R', 'C23': 'S', 'C22': 'R', 'C21': 'R'},
}


@pytest.mark.parametrize('code', sorted(_LONE_PAIR_LABELS))
def test_lone_pair_stereo_matches_the_dictionary(code):
  labels = component_stereochemistry(get_ccd_component_from_biotite(code))
  for key, value in _LONE_PAIR_LABELS[code].items():
    assert labels[key] == value


def _deposited(tmp_path, code, swap=()):
  """A ligand as RCSB deposits it: chem_comp rows with labels, no ideal coordinates."""
  reference = get_ccd_component_from_biotite(code)
  observed = reference[~np.isin(reference.element, ('H', 'D'))].copy()
  observed.res_id[:] = 1
  observed.chain_id[:] = 'A'
  observed.hetero[:] = True
  observed.set_annotation('chain_type', np.full(len(observed), int(ChainType.NON_POLYMER)))
  path = tmp_path / f'{code}.cif'
  atom_array_to_file(observed, path, config=CIFWriteConfig(
      include_entity_categories=True, warn_on_ccd_without_registry=False))
  cif = CIFFile.read(path)
  flip = {'R': 'S', 'S': 'R', 'E': 'Z', 'Z': 'E'}
  declared = _DECLARED[code]
  label = lambda key: flip[declared[key]] if key in swap else declared.get(key, 'N')
  atoms = cif.block['chem_comp_atom']
  cif.block['chem_comp_atom'] = CIFCategory({
      **{key: atoms[key].as_array(str) for key in ('comp_id', 'atom_id', 'type_symbol', 'pdbx_aromatic_flag')},
      'pdbx_stereo_config': [label(name) for name in atoms['atom_id'].as_array(str)]})
  bonds = cif.block['chem_comp_bond']
  bonds['pdbx_stereo_config'] = [label(tuple(sorted(pair))) for pair in zip(
      bonds['atom_id_1'].as_array(str), bonds['atom_id_2'].as_array(str), strict=True)]
  cif.write(path)
  return path


@pytest.mark.parametrize('code,swap', [('SAM', 'SD'), ('BEN', ('C', 'N1')), ('SME', 'S')])
def test_deposited_lone_pair_stereo_converts_and_its_opposite_refuses(tmp_path, code, swap):
  # 1VID (SAM) was refused; the opposite label at the same atom still is. A
  # sulfoxide S (one terminal O) is checked, not passed by the phosphate rule.
  assert annotated_cif_to_input(_deposited(tmp_path, code), rng_seeds=(1,)).ligands
  with pytest.raises(ValueError, match=f'Cannot validate {code} declared stereochemistry'):
    annotated_cif_to_input(_deposited(tmp_path, code, swap=(swap,)), rng_seeds=(1,))


@pytest.mark.parametrize('swap', [(), ('PB',), ('PA', 'PB', 'PG')])
def test_phosphate_labels_are_not_enforced(tmp_path, caplog, swap):
  # A P with two terminal oxygens is no stereocentre: =O and OH/O- are one by
  # resonance, so G1G's PB reads either way depending on the drawing. Either
  # label converts, and the skip is logged; its real centres are still checked.
  assert annotated_cif_to_input(_deposited(tmp_path, 'G1G', swap=swap), rng_seeds=(1,)).ligands
  assert 'Not enforcing declared R at G1G:PB' in caplog.text or 'Not enforcing declared S at G1G:PB' in caplog.text
  with pytest.raises(ValueError, match='Cannot validate G1G declared stereochemistry'):
    annotated_cif_to_input(_deposited(tmp_path, 'G1G', swap=(*swap, 'C42')), rng_seeds=(1,))


def test_known_rdkit_labeler_defect_v0a():
  # RDKit's new CIP labeler gives Z at V0A's C24=C25, where the dictionary's E
  # is correct (hand ranking and Indigo). It needs a pyrroledione ring holding
  # a C=N; the minimal reproduction is below. This records the defect: when
  # RDKit fixes it this test fails, and the expectation should become 'E'.
  from rdkit import Chem
  from rdkit.Chem import rdCIPLabeler
  mol = Chem.MolFromSmiles('C/C(O)=C1/C(=O)C=NC1=O')
  rdCIPLabeler.AssignCIPLabels(mol)
  bond = mol.GetBondBetweenAtoms(1, 3)
  assert bond.GetProp('_CIPCode') == 'Z'  # (the correct label is E)


@pytest.mark.parametrize('code', sorted(_LONE_PAIR_LABELS))
def test_authored_lone_pair_reference_converts_and_its_opposite_refuses(tmp_path, code):
  path, expected = _custom(tmp_path, code=code)
  for key, value in _LONE_PAIR_LABELS[code].items():
    assert expected[key] == value
  assert annotated_cif_to_input(path, rng_seeds=(1,)).ligands
  path, _ = _custom(tmp_path, code=code, contradict=True)
  with pytest.raises(ValueError, match='declared stereochemistry conflicts'):
    read_annotated_structure(path)
