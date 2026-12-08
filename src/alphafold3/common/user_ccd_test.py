"""Bondless CCD components remain valid without weakening incomplete-table checks."""

import pytest

from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.cpp import cif_dict


@pytest.mark.parametrize('code', ['NA', 'CL', 'ZN'])
@pytest.mark.parametrize('table', ['absent', 'partial_bonds', 'missing_atom_field'])
def test_user_ccd_without_bonds(code, table):
  fields = dict(chemical_components.Ccd()[code])
  fields = {key: value for key, value in fields.items() if not key.startswith('_chem_comp_bond.')}
  fields['data_'] = [code]
  if table == 'partial_bonds':
    fields['_chem_comp_bond.atom_id_1'] = [code]
  elif table == 'missing_atom_field':
    del fields['_chem_comp_atom.type_symbol']
  user_ccd = cif_dict.CifDict(fields).to_string()

  def make_input():
    return folding_input.Input(name='ion', rng_seeds=(1,), user_ccd=user_ccd,
        chains=(folding_input.Ligand(id='A', ccd_ids=(code,)),))

  if table != 'absent':
    with pytest.raises(ValueError, match='missing these keys'):
      make_input()
    return
  inp = make_input()
  structure = inp.to_structure(chemical_components.Ccd(user_ccd=user_ccd))
  assert list(structure.atom_name) == [code]
  assert list(structure.res_name) == [code]
  assert folding_input.Input.from_json(inp.to_json()) == inp
