"""Alias references distinguish unknown charges from authored neutral atoms."""

import numpy as np
import pytest
import biotite.structure as struc
from atomworks.enums import ChainType
from atomworks.io import CIFWriteConfig, atom_array_to_file
from atomworks.io.utils.ccd import get_ccd_component_from_biotite
from biotite.structure.io.pdbx import CIFCategory, CIFFile
from rdkit import Chem

from alphafold3.common import annotated_cif as ac
from alphafold3.data.tools import rdkit_utils


@pytest.mark.parametrize('case', [
    '?', '.', '0', '1', 'no_metadata', 'missing_key', 'permutation',
    'copies', 'reacted', 'shadow', 'extra_H',
])
def test_alias_charge_requires_source_provenance(tmp_path, case):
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
      ac._alias_reference_ccd(residue, lys, {}, **kwargs)
    return
  path = tmp_path / 'charge.cif'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True,
      ccd_entries=refs, extra_categories=ac.explicit_bond_categories(atoms)))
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
        ac.annotated_cif_to_input(path, model=model)
      continue
    inp = ac.annotated_cif_to_input(path, model=model)
    found = []
    entries = ac.cif_dict.parse_multi_data_cif(inp.user_ccd)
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
