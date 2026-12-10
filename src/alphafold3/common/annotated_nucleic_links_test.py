"""Native OF3 nucleotide tokenization preserves supported annotated links."""
import numpy as np
import pytest
import biotite.structure as struc
from biotite.structure.info import residue
from atomworks.io import CIFWriteConfig, atom_array_to_file
from alphafold3.common import annotated_cif
from alphafold3.model.pipeline.typed_bond_features_test import _features


@pytest.mark.parametrize('model', ['openfold3', 'openbind0'])
@pytest.mark.parametrize('code', ['G', 'DT'])
@pytest.mark.parametrize('numbers,reverse', [((1, 2), False), ((5, 19), True)])
@pytest.mark.parametrize('link', ['backbone', 'base', 'five_prime'])
def test_of3_nucleic_links_follow_native_atomization(tmp_path, model, code, numbers, reverse, link):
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
