"""Regression tests for chirality scoring with custom user_ccd components."""

from alphafold3 import structure
from alphafold3.constants import chemical_components
from alphafold3.constants import decoded_ccd
from alphafold3.cpp import cif_dict
from alphafold3.model.scoring import chirality
import pytest


def _custom_chiral_user_ccd(code: str = 'ZZZ99') -> str:
  """Builds a custom chiral CCD component cloned from L-alanine."""
  base = chemical_components.Ccd()['ALA']
  custom = {}
  for key, values in base.items():
    if key in (
        'data_',
        '_chem_comp.id',
        '_chem_comp_atom.comp_id',
        '_chem_comp_bond.comp_id',
    ):
      custom[key] = [code] * len(values)
    else:
      custom[key] = list(values)
  return cif_dict.CifDict(custom).to_string()


def _ligand_structure_from_ccd(
    code: str,
    ccd: chemical_components.Ccd,
    *,
    invert: bool = False,
) -> structure.Structure:
  """Builds a resolved single-residue heavy-atom ligand Structure from CCD."""
  entry = ccd[code]
  lines = [
      'data_custom_chirality',
      '_entry.id custom_chirality',
      'loop_',
      '_entity.id',
      '_entity.type',
      '1 non-polymer',
      'loop_',
      '_atom_site.group_PDB',
      '_atom_site.id',
      '_atom_site.type_symbol',
      '_atom_site.label_atom_id',
      '_atom_site.label_alt_id',
      '_atom_site.label_comp_id',
      '_atom_site.label_asym_id',
      '_atom_site.label_entity_id',
      '_atom_site.label_seq_id',
      '_atom_site.pdbx_PDB_ins_code',
      '_atom_site.Cartn_x',
      '_atom_site.Cartn_y',
      '_atom_site.Cartn_z',
      '_atom_site.occupancy',
      '_atom_site.B_iso_or_equiv',
      '_atom_site.auth_seq_id',
      '_atom_site.auth_asym_id',
      '_atom_site.pdbx_PDB_model_num',
  ]
  atom_idx = 0
  for atom_name, elem, x, y, z in zip(
      entry['_chem_comp_atom.atom_id'],
      entry['_chem_comp_atom.type_symbol'],
      entry['_chem_comp_atom.pdbx_model_Cartn_x_ideal'],
      entry['_chem_comp_atom.pdbx_model_Cartn_y_ideal'],
      entry['_chem_comp_atom.pdbx_model_Cartn_z_ideal'],
      strict=True,
  ):
    if elem in ('H', 'D'):
      continue
    atom_idx += 1
    z_val = -float(z) if invert else float(z)
    lines.append(
        f'HETATM {atom_idx} {elem} {atom_name} . {code} L 1 . ?'
        f' {float(x):.3f} {float(y):.3f} {z_val:.3f} 1.0 0.0 1 L 1'
    )
  return structure.from_mmcif('\n'.join(lines) + '\n')


@pytest.mark.parametrize(
    'build_ccd',
    [
        lambda user_ccd: chemical_components.Ccd(user_ccd=user_ccd),
        lambda user_ccd: decoded_ccd.get_ccd(user_ccd=user_ccd),
    ],
    ids=['Ccd', 'decoded_ccd'],
)
def test_maybe_mol_from_ccd_resolves_user_ccd(build_ccd):
  user_ccd = _custom_chiral_user_ccd('ZZZ99')
  ccd = build_ccd(user_ccd)

  assert chirality._maybe_mol_from_ccd('ZZZ99') is None
  mol = chirality._maybe_mol_from_ccd('ZZZ99', ccd=ccd)
  assert mol is not None
  assert chirality._find_chiral_centres(mol) == {'CA': 'S'}


@pytest.mark.parametrize('invert,expected', [(False, True), (True, False)])
def test_compare_chirality_uses_supplied_user_ccd(invert, expected):
  user_ccd = _custom_chiral_user_ccd('ZZZ99')
  ccd = chemical_components.Ccd(user_ccd=user_ccd)
  struc = _ligand_structure_from_ccd('ZZZ99', ccd, invert=invert)

  assert chirality.compare_chirality(struc) == {}
  assert chirality.compare_chirality(struc, ccd=ccd) == {'L': expected}


def test_maybe_mol_from_ccd_default_still_resolves_builtin():
  mol = chirality._maybe_mol_from_ccd('ALA')
  assert mol is not None
  assert chirality._find_chiral_centres(mol) == {'CA': 'S'}
