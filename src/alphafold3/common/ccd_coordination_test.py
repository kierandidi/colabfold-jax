"""Explicit CCD coordination is directional and must survive serialization."""

import builtins
import collections
import copy

from alphafold3.common import ccd_coordination
from alphafold3.common import folding_input
from alphafold3.common import structure_io
from alphafold3.constants import chemical_components
from alphafold3.constants import decoded_ccd
from alphafold3.cpp import cif_dict
from alphafold3.data.tools import rdkit_utils
from alphafold3.model import features
from alphafold3.model.pipeline import chiral_features
from alphafold3.model.scoring import chirality
from biotite.structure.io.pdbx import CIFCategory, CIFFile
import msgpack
import numpy as np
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
def test_explicit_chemistry_is_not_repaired_by_force_parse(case):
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
  with pytest.raises(rdkit_utils.MolFromMmcifError) as error:
    rdkit_utils.mol_from_ccd_cif(entry, force_parse=True)
  assert isinstance(error.value, ValueError)


@pytest.mark.parametrize('flagged', [False, True])
def test_model_reference_fallback_unchanged(monkeypatch, flagged):
  entry = _entry()
  if not flagged:
    del entry['_chem_comp_bond.pdbx_metal_coordination_flag']
    del entry['_chem_comp_bond.pdbx_metal_pi_flag']
  entry['_chem_comp_atom.charge'] = ['0', '?']
  mol, source = features._reference_mol('TST', None, {'TST': entry})
  assert mol is None and source is entry
  monkeypatch.setattr(chirality.chemical_components, 'Ccd', lambda: {'TST': entry})
  assert chirality._maybe_mol_from_ccd('TST') is None
  assert chiral_features._cif_centres(entry) == ()


def test_model_reference_keeps_legacy_bond_orders():
  entry = _entry()
  mol, source = features._reference_mol('TST', None, {'TST': entry})
  assert source is entry
  assert mol.GetBondWithIdx(0).GetBondType() == Chem.BondType.SINGLE
  strict = rdkit_utils.mol_from_ccd_cif(entry)
  assert strict.GetBondWithIdx(0).GetBondType() == Chem.BondType.DATIVE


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


def _clean_entry(code: str) -> dict[str, list[str]]:
  return {
      '_chem_comp.id': [code],
      '_chem_comp_bond.pdbx_metal_coordination_flag': ['N'],
      '_chem_comp_bond.pdbx_metal_pi_flag': ['N'],
  }


def _flagged_entries() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
  flagged = {
      '_chem_comp.id': ['HEM'],
      '_chem_comp_bond.pdbx_metal_coordination_flag': ['Y'],
      '_chem_comp_bond.pdbx_metal_pi_flag': ['N'],
  }
  pi_flagged = {
      '_chem_comp.id': ['HEM'],
      '_chem_comp_bond.pdbx_metal_coordination_flag': ['N'],
      '_chem_comp_bond.pdbx_metal_pi_flag': ['Y'],
  }
  return flagged, pi_flagged


@pytest.mark.parametrize('aliases', [
    (('L:0', 'HEM'),),
    (('L:0', 'L:1'), ('L:1', 'HEM')),
    (('L:0', 'L:1'), ('L:1', 'L:0'), ('L:1', 'HEM')),
    (('L:0', 'ALA'), ('L:0', 'HEM')),
])
@pytest.mark.parametrize('use_pi', [False, True])
def test_validate_model_input_follows_residue_type_aliases(aliases, use_pi):
  flagged, pi_flagged = _flagged_entries()
  ccd = {
      'L:0': _clean_entry('L:0'),
      'L:1': _clean_entry('L:1'),
      'ALA': _clean_entry('ALA'),
      'HEM': pi_flagged if use_pi else flagged,
  }
  chains = [
      folding_input.Ligand(id='B', ccd_ids=['L:0']),
      folding_input.ProteinChain(
          id='A', sequence='AGA', ptms=[('L:0', 2)],
          unpaired_msa='', paired_msa='', templates=[],
      ),
      folding_input.RnaChain(
          id='R', sequence='ACU', modifications=[('L:0', 2)], unpaired_msa='',
      ),
      folding_input.DnaChain(
          id='D', sequence='ACT', modifications=[('L:0', 2)],
      ),
  ]
  for chain in chains:
    inp = folding_input.Input(
        name='aliased',
        rng_seeds=[1],
        chains=[chain],
        bonds_are_topology=True,
        residue_type_aliases=aliases,
    )
    with pytest.raises(
        ValueError,
        match='HEM: model featurisation cannot preserve explicit CCD metal-coordination flags',
    ):
      ccd_coordination.validate_model_input(inp, ccd)

  non_topo = folding_input.Input(
      name='non_topo',
      rng_seeds=[1],
      chains=[chains[0]],
      bonds_are_topology=False,
      residue_type_aliases=aliases,
  )
  ccd_coordination.validate_model_input(non_topo, ccd)


def test_validate_model_input_ignores_unused_aliases_and_does_not_mutate_defaultdict():
  flagged, _ = _flagged_entries()
  ccd = collections.defaultdict(dict, {'ALA': _clean_entry('ALA'), 'HEM': flagged})
  inp = folding_input.Input(
      name='unused_and_missing',
      rng_seeds=[1],
      chains=[folding_input.Ligand(id='B', ccd_ids=['ALA', 'MISSING'])],
      bonds_are_topology=True,
      residue_type_aliases=(('UNUSED', 'HEM'), ('ALA', 'MISSING_PARENT')),
  )
  ccd_coordination.validate_model_input(inp, ccd)
  assert set(ccd.keys()) == {'ALA', 'HEM'}

  # A defaultdict top layer in a ChainMap must not swallow or mutate lookups before a flagged lower layer.
  top = collections.defaultdict(dict, {'ALA': _clean_entry('ALA')})
  layered = collections.ChainMap(top, {'HEM': flagged})
  direct_hem = folding_input.Input(
      name='chainmap_defaultdict_fallthrough',
      rng_seeds=[1],
      chains=[folding_input.Ligand(id='C', ccd_ids=['HEM'])],
      bonds_are_topology=True,
  )
  with pytest.raises(ValueError, match='HEM: model featurisation cannot preserve'):
    ccd_coordination.validate_model_input(direct_hem, layered)
  assert set(top.keys()) == {'ALA'}


def test_validate_model_input_handles_cifdict_none_cycles_and_flag_formats():
  flagged, _ = _flagged_entries()
  flagged_cif = cif_dict.CifDict({'data_': ['HEM'], **flagged}).to_string()
  parsed_cif = cif_dict.parse_multi_data_cif(flagged_cif)
  inp = folding_input.Input(
      name='cifdict',
      rng_seeds=[1],
      chains=[folding_input.Ligand(id='B', ccd_ids=['HEM'])],
      bonds_are_topology=True,
  )
  for ccd_obj in (parsed_cif, decoded_ccd._DecodedCcd(parsed_cif)):
    with pytest.raises(ValueError, match='HEM: model featurisation cannot preserve'):
      ccd_coordination.validate_model_input(inp, ccd_obj)

  with pytest.raises(TypeError, match='ccd must not be None'):
    ccd_coordination.validate_model_input(inp, None)

  # Clean pure alias cycle and self-alias terminate cleanly without raising.
  clean_cycle = folding_input.Input(
      name='clean_cycle',
      rng_seeds=[1],
      chains=[folding_input.Ligand(id='B', ccd_ids=['L:0'])],
      bonds_are_topology=True,
      residue_type_aliases=(('L:0', 'L:0'), ('L:0', 'L:1'), ('L:1', 'L:0')),
  )
  ccd_coordination.validate_model_input(
      clean_cycle, {'L:0': _clean_entry('L:0'), 'L:1': _clean_entry('L:1')}
  )

  # Scalar str, padded bytes, numpy arrays, and non-ASCII bytes are handled accurately.
  for val in (' y ', b' Y ', [b'N', b'y'], np.array(['N', 'Y'])):
    ccd_flag = {'HEM': {'_chem_comp_bond.pdbx_metal_coordination_flag': val}}
    with pytest.raises(ValueError, match='HEM: model featurisation cannot preserve'):
      ccd_coordination.validate_model_input(inp, ccd_flag)
  ccd_coordination.validate_model_input(
      inp, {'HEM': {'_chem_comp_bond.pdbx_metal_coordination_flag': [b'\xffY', 'N']}}
  )


def test_validate_model_input_unwraps_shadowed_aliased_parents_and_respects_overrides(tmp_path):
  flagged, _ = _flagged_entries()
  msgpack_path = tmp_path / 'flagged_ccd.msgpack'
  msgpack_path.write_bytes(msgpack.packb({'HEM': flagged, 'FE2': flagged}))
  user_ccd = '\n'.join((
      cif_dict.CifDict({'data_': ['L:0'], **_clean_entry('L:0')}).to_string(),
      cif_dict.CifDict({'data_': ['HEM'], **_clean_entry('HEM')}).to_string(),
  ))
  raw_ccd = chemical_components.Ccd(ccd_msgpack_path=msgpack_path, user_ccd=user_ccd)
  layered_ccd = decoded_ccd._DecodedCcd(raw_ccd)

  direct_hem = folding_input.Input(
      name='direct_override',
      rng_seeds=[1],
      chains=[folding_input.Ligand(id='C', ccd_ids=['HEM'])],
      bonds_are_topology=True,
  )
  ccd_coordination.validate_model_input(direct_hem, layered_ccd)
  assert layered_ccd._cache == {}

  # Direct code absent from user_ccd still falls through to flagged bundled layer.
  direct_fe2 = folding_input.Input(
      name='direct_fallthrough',
      rng_seeds=[1],
      chains=[folding_input.Ligand(id='D', ccd_ids=['FE2'])],
      bonds_are_topology=True,
  )
  with pytest.raises(ValueError, match='FE2: model featurisation cannot preserve'):
    ccd_coordination.validate_model_input(direct_fe2, layered_ccd)

  # Aliased parent (both alone and when also present directly) checks all layers.
  aliased_hem = folding_input.Input(
      name='aliased_shadowed',
      rng_seeds=[1],
      chains=[folding_input.Ligand(id='B', ccd_ids=['L:0'])],
      bonds_are_topology=True,
      residue_type_aliases=(('L:0', 'HEM'),),
  )
  with pytest.raises(ValueError, match='HEM: model featurisation cannot preserve'):
    ccd_coordination.validate_model_input(aliased_hem, layered_ccd)

  both_direct_and_aliased = folding_input.Input(
      name='both_direct_and_aliased',
      rng_seeds=[1],
      chains=[folding_input.Ligand(id='B', ccd_ids=['L:0', 'HEM'])],
      bonds_are_topology=True,
      residue_type_aliases=(('L:0', 'HEM'),),
  )
  with pytest.raises(ValueError, match='HEM: model featurisation cannot preserve'):
    ccd_coordination.validate_model_input(both_direct_and_aliased, layered_ccd)

  # Flagged user_ccd overriding a clean bundled entry for an aliased parent is also rejected.
  clean_bundled = tmp_path / 'clean_ccd.msgpack'
  clean_bundled.write_bytes(msgpack.packb({'HEM': _clean_entry('HEM')}))
  flagged_user = '\n'.join((
      cif_dict.CifDict({'data_': ['L:0'], **_clean_entry('L:0')}).to_string(),
      cif_dict.CifDict({'data_': ['HEM'], **flagged}).to_string(),
  ))
  flagged_user_ccd = decoded_ccd._DecodedCcd(
      chemical_components.Ccd(ccd_msgpack_path=clean_bundled, user_ccd=flagged_user)
  )
  with pytest.raises(ValueError, match='HEM: model featurisation cannot preserve'):
    ccd_coordination.validate_model_input(aliased_hem, flagged_user_ccd)

  # Deep and cyclic ChainMap/UserDict wrappers must not hit RecursionError.
  cm_cyclic = collections.ChainMap()
  cm_cyclic.maps[:] = [
      decoded_ccd._DecodedCcd(cm_cyclic),
      collections.UserDict({'L:0': _clean_entry('L:0'), 'HEM': _clean_entry('HEM')}),
      {'HEM': flagged},
  ]
  with pytest.raises(ValueError, match='HEM: model featurisation cannot preserve'):
    ccd_coordination.validate_model_input(aliased_hem, cm_cyclic)
  ccd_coordination.validate_model_input(direct_hem, cm_cyclic)
