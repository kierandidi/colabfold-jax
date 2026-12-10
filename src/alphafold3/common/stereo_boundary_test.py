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
  # The bundled HEM has protons on formally negative carboxyl oxygens.
  # RDKit 2025.9.4 correctly rejects that valence; the heavy-atom reference
  # isolates the square-planar metal geometry without changing its charge.
  reference = atom_array_from_ccd_code('HEM')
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


def test_invalid_protonated_carboxylate_reference_refuses():
  # Do not upgrade RDKit or silently repair a supplied invalid reference graph.
  reference = atom_array_from_ccd_code('HEM')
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
