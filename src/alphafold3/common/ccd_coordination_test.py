"""Explicit CCD coordination is directional and must survive serialization."""

import copy
import builtins

from alphafold3.common import ccd_coordination
from alphafold3.common import structure_io
from alphafold3.cpp import cif_dict
from alphafold3.data.tools import rdkit_utils
from alphafold3.model import features
from alphafold3.model.pipeline import chiral_features
from alphafold3.model.scoring import chirality
from biotite.structure.io.pdbx import CIFCategory, CIFFile
import pytest
from rdkit import Chem


def _entry():
  return {
      '_chem_comp.id': ['TST'],
      '_chem_comp_atom.atom_id': ['N1', 'ZN'],
      '_chem_comp_atom.type_symbol': ['N', 'ZN'],
      '_chem_comp_atom.charge': ['0', '2'],
      '_chem_comp_atom.pdbx_leaving_atom_flag': ['N', 'N'],
      '_chem_comp_atom.pdbx_model_Cartn_x_ideal': ['0', '2'],
      '_chem_comp_atom.pdbx_model_Cartn_y_ideal': ['0', '0'],
      '_chem_comp_atom.pdbx_model_Cartn_z_ideal': ['0', '0'],
      '_chem_comp_bond.atom_id_1': ['ZN'],
      '_chem_comp_bond.atom_id_2': ['N1'],
      '_chem_comp_bond.value_order': ['SING'],
      '_chem_comp_bond.pdbx_aromatic_flag': ['N'],
      '_chem_comp_bond.pdbx_metal_coordination_flag': ['Y'],
      '_chem_comp_bond.pdbx_metal_pi_flag': ['N'],
  }


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('sort', [False, True])
def test_declared_coordination_round_trip(reverse, sort):
  entry = _entry()
  if reverse:
    entry['_chem_comp_bond.atom_id_1'], entry['_chem_comp_bond.atom_id_2'] = (
        entry['_chem_comp_bond.atom_id_2'], entry['_chem_comp_bond.atom_id_1'])
  mol = rdkit_utils.mol_from_ccd_cif(entry, sort_alphabetically=sort)
  for _ in range(2):
    Chem.SanitizeMol(mol)
    bond = mol.GetBondWithIdx(0)
    assert bond.GetBondType() == Chem.BondType.DATIVE
    assert bond.GetBeginAtom().GetProp('atom_name') == 'N1'
    assert bond.GetEndAtom().GetProp('atom_name') == 'ZN'
    assert {a.GetProp('atom_name'): a.GetFormalCharge() for a in mol.GetAtoms()} == {'N1': 0, 'ZN': 2}
    encoded = rdkit_utils.mol_to_ccd_cif(mol, 'TST', include_hydrogens=False)
    assert encoded['_chem_comp_bond.pdbx_metal_coordination_flag'] == ['Y']
    assert encoded['_chem_comp_bond.pdbx_metal_pi_flag'] == ['N']
    mol = rdkit_utils.mol_from_ccd_cif(encoded)


@pytest.mark.parametrize('flag', [None, 'N', '?', '.'])
def test_ordinary_ccd_bond_type_unchanged(flag):
  entry = _entry()
  if flag is None:
    del entry['_chem_comp_bond.pdbx_metal_coordination_flag']
    del entry['_chem_comp_bond.pdbx_metal_pi_flag']
  else:
    entry['_chem_comp_bond.pdbx_metal_coordination_flag'] = [flag]
  assert rdkit_utils.parse_bond_data(entry, False)[2] == [Chem.BondType.SINGLE]


@pytest.mark.parametrize(('field', 'value'), [
    ('_chem_comp_bond.pdbx_metal_pi_flag', ['Y']),
    ('_chem_comp_bond.pdbx_metal_pi_flag', ['?']),
    ('_chem_comp_bond.pdbx_metal_coordination_flag', ['bad']),
    ('_chem_comp_bond.pdbx_metal_coordination_flag', []),
    ('_chem_comp_bond.pdbx_aromatic_flag', ['Y']),
    ('_chem_comp_bond.value_order', ['DOUB']),
    ('_chem_comp_atom.atom_id', ['ZN', 'ZN']),
    ('_chem_comp_atom.type_symbol', ['ZN', 'FE']),
    ('_chem_comp_atom.type_symbol', ['N', 'C']),
    ('_chem_comp_atom.type_symbol', ['X', 'ZN']),
    ('_chem_comp_bond.atom_id_1', ['missing']),
    ('_chem_comp_bond.atom_id_1', ['N1']),
    ('_chem_comp_atom.charge', ['0', '?']),
    ('_chem_comp_atom.charge', ['.', '2']),
])
@pytest.mark.parametrize('force_parse', [False, True])
def test_ambiguous_coordination_refused(field, value, force_parse):
  entry = copy.deepcopy(_entry())
  entry[field] = value
  with pytest.raises((ValueError, rdkit_utils.MolFromMmcifError)):
    rdkit_utils.mol_from_ccd_cif(entry, force_parse=force_parse)


def test_legacy_unmarked_dative_serialization_unchanged():
  mol = rdkit_utils.mol_from_ccd_cif(_entry())
  bond = mol.GetBondWithIdx(0)
  for name in list(bond.GetPropNames(includePrivate=True)):
    if name.startswith('_ccd_'):
      bond.ClearProp(name)
  encoded = rdkit_utils.mol_to_ccd_cif(mol, 'TST', include_hydrogens=False)
  assert encoded['_chem_comp_bond.value_order'] == ['SING']
  assert '_chem_comp_bond.pdbx_metal_coordination_flag' not in encoded


def test_changed_declared_coordination_cannot_silently_serialize_as_covalent():
  mol = rdkit_utils.mol_from_ccd_cif(_entry())
  mol.GetBondWithIdx(0).SetBondType(Chem.BondType.SINGLE)
  with pytest.raises(rdkit_utils.UnsupportedMolBondError):
    rdkit_utils.mol_to_ccd_cif(mol, 'TST', include_hydrogens=False)


@pytest.mark.parametrize('case', ['charge', 'pi', 'sanitize'])
@pytest.mark.parametrize('consumer', ['reader', 'reference', 'scoring', 'chiral'])
def test_explicit_chemistry_does_not_enter_reference_fallback(case, consumer, monkeypatch):
  entry = _entry()
  if case == 'charge':
    entry['_chem_comp_atom.charge'] = ['0', '?']
  elif case == 'pi':
    entry['_chem_comp_bond.pdbx_metal_pi_flag'] = ['Y']
  else:
    # A neutral N with four explicit covalent hydrogens is over-valent.
    additions = {
        'atom_id': ['H1', 'H2', 'H3', 'H4'], 'type_symbol': ['H'] * 4,
        'charge': ['0'] * 4, 'pdbx_leaving_atom_flag': ['N'] * 4,
        'pdbx_model_Cartn_x_ideal': ['1', '0', '-1', '0'],
        'pdbx_model_Cartn_y_ideal': ['0', '1', '0', '-1'],
        'pdbx_model_Cartn_z_ideal': ['0'] * 4,
    }
    for field, values in additions.items():
      entry['_chem_comp_atom.' + field].extend(values)
    for field, values in {
        'atom_id_1': ['N1'] * 4, 'atom_id_2': additions['atom_id'],
        'value_order': ['SING'] * 4, 'pdbx_aromatic_flag': ['N'] * 4,
        'pdbx_metal_coordination_flag': ['N'] * 4, 'pdbx_metal_pi_flag': ['N'] * 4,
    }.items():
      entry['_chem_comp_bond.' + field].extend(values)
  monkeypatch.setattr(chirality.chemical_components, 'Ccd', lambda: {'TST': entry})
  calls = {
      'reader': lambda: rdkit_utils.mol_from_ccd_cif(entry, force_parse=True),
      'reference': lambda: features._reference_mol('TST', None, {'TST': entry}),
      'scoring': lambda: chirality._maybe_mol_from_ccd('TST'),
      'chiral': lambda: chiral_features._cif_centres(entry),
  }
  with pytest.raises(rdkit_utils.MolFromMmcifError) as error:
    calls[consumer]()
  assert isinstance(error.value, ValueError)


def test_unflagged_reference_fallback_unchanged(monkeypatch):
  entry = _entry()
  del entry['_chem_comp_bond.pdbx_metal_coordination_flag']
  del entry['_chem_comp_bond.pdbx_metal_pi_flag']
  entry['_chem_comp_atom.charge'] = ['0', '?']
  mol, source = features._reference_mol('TST', None, {'TST': entry})
  assert mol is None and source is entry
  monkeypatch.setattr(chirality.chemical_components, 'Ccd', lambda: {'TST': entry})
  assert chirality._maybe_mol_from_ccd('TST') is None
  assert chiral_features._cif_centres(entry) == ()


@pytest.mark.parametrize('case', ['known', 'unknown', 'pi'])
def test_annotated_reader_refuses_before_atomworks_can_drop_flags(tmp_path, case):
  entry = _entry()
  entry['data_'] = ['TST']
  entry['_chem_comp_atom.comp_id'] = ['TST', 'TST']
  entry['_chem_comp_bond.comp_id'] = ['TST']
  error = 'flag transport is unsupported'
  if case == 'unknown':
    entry['_chem_comp_atom.charge'] = ['0', '?']
    error = 'unknown formal charge'
  elif case == 'pi':
    entry['_chem_comp_bond.pdbx_metal_pi_flag'] = ['Y']
    error = 'metal-pi'
  cif = CIFFile.deserialize(cif_dict.CifDict(entry).to_string())
  # Only the header is needed: the guard must run before atom-site parsing.
  cif.block['atom_site'] = CIFCategory({'id': ['1'], 'label_asym_id': ['A'], 'label_comp_id': ['TST']})
  path = tmp_path / 'flagged.cif'
  cif.write(path)
  with pytest.raises(ValueError, match=error):
    structure_io.read_annotated_structure(path)


@pytest.mark.parametrize('required', ['unused', 'observed', 'polymer', 'polymer_scheme', 'branch', 'nonpoly'])
def test_annotated_guard_only_checks_required_components(required):
  entry = _entry()
  entry['data_'] = ['TST']
  entry['_chem_comp_atom.comp_id'] = ['TST', 'TST']
  entry['_chem_comp_bond.comp_id'] = ['TST']
  entry['_chem_comp_atom.charge'] = ['0', '?']
  block = CIFFile.deserialize(cif_dict.CifDict(entry).to_string()).block
  block['atom_site'] = CIFCategory({'label_asym_id': ['A'], 'label_comp_id': ['TST' if required == 'observed' else 'GLY']})
  block['struct_asym'] = CIFCategory({'id': ['A', 'B'], 'entity_id': ['1', '2']})
  # A sequence belonging only to an unused entity must not affect this job.
  block['entity_poly_seq'] = CIFCategory({'entity_id': ['1' if required == 'polymer' else '2'], 'mon_id': ['TST']})
  block['pdbx_poly_seq_scheme'] = CIFCategory({'asym_id': ['A' if required == 'polymer_scheme' else 'B'], 'mon_id': ['TST']})
  block['pdbx_entity_branch_list'] = CIFCategory({'entity_id': ['1' if required == 'branch' else '2'], 'comp_id': ['TST']})
  block['pdbx_nonpoly_scheme'] = CIFCategory({'asym_id': ['A' if required == 'nonpoly' else 'B'], 'mon_id': ['TST']})
  if required == 'unused':
    ccd_coordination.validate_annotated_block(block)
  else:
    with pytest.raises(ValueError, match='unknown formal charge'):
      ccd_coordination.validate_annotated_block(block)


@pytest.mark.parametrize('unknown', ['?', '.'])
def test_writer_preserves_unknown_flags_on_other_metal_bonds(unknown):
  entry = _entry()
  for field, value in {'atom_id': 'N2', 'type_symbol': 'N', 'charge': '0',
      'pdbx_leaving_atom_flag': 'N', 'pdbx_model_Cartn_x_ideal': '4',
      'pdbx_model_Cartn_y_ideal': '0', 'pdbx_model_Cartn_z_ideal': '0'}.items():
    entry['_chem_comp_atom.' + field].append(value)
  for field, value in {'atom_id_1': 'ZN', 'atom_id_2': 'N2', 'value_order': 'SING',
      'pdbx_aromatic_flag': 'N', 'pdbx_metal_coordination_flag': unknown,
      'pdbx_metal_pi_flag': unknown}.items():
    entry['_chem_comp_bond.' + field].append(value)
  mol = rdkit_utils.mol_from_ccd_cif(entry)
  for _ in range(2):
    encoded = rdkit_utils.mol_to_ccd_cif(mol, 'TST', include_hydrogens=False)
    assert encoded['_chem_comp_bond.pdbx_metal_coordination_flag'] == ['Y', unknown]
    assert encoded['_chem_comp_bond.pdbx_metal_pi_flag'] == ['N', unknown]
    mol = rdkit_utils.mol_from_ccd_cif(encoded)


def test_writer_refuses_reversed_marked_dative():
  mol = Chem.RWMol(rdkit_utils.mol_from_ccd_cif(_entry()))
  indices = {a.GetProp('atom_name'): a.GetIdx() for a in mol.GetAtoms()}
  donor, metal = indices['N1'], indices['ZN']
  mol.RemoveBond(donor, metal)
  mol.AddBond(metal, donor, Chem.BondType.DATIVE)
  mol.GetBondBetweenAtoms(metal, donor).SetBoolProp('_ccd_declared_coordination', True)
  with pytest.raises(rdkit_utils.UnsupportedMolBondError, match='donor to metal'):
    rdkit_utils.mol_to_ccd_cif(mol, 'TST', include_hydrogens=False)


def test_generic_coordination_does_not_import_optional_atomworks(monkeypatch):
  from atomworks.constants import METAL_ELEMENTS
  assert ccd_coordination._METAL_ELEMENTS == METAL_ELEMENTS
  original = builtins.__import__
  def reject_atomworks(name, *args, **kwargs):
    if name == 'atomworks' or name.startswith('atomworks.'):
      raise ModuleNotFoundError('AtomWorks is not installed')
    return original(name, *args, **kwargs)
  monkeypatch.setattr(builtins, '__import__', reject_atomworks)
  mol = rdkit_utils.mol_from_ccd_cif(_entry())
  encoded = rdkit_utils.mol_to_ccd_cif(mol, 'TST', include_hydrogens=False)
  assert encoded['_chem_comp_bond.pdbx_metal_coordination_flag'] == ['Y']
