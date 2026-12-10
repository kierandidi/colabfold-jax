"""Coordination must not trigger covalent-product aliases before model preparation."""
import numpy as np
import pytest
import biotite.structure as struc
from biotite.structure.info import residue
from atomworks.io import CIFWriteConfig, atom_array_to_file
from alphafold3.common import annotated_cif
from alphafold3.model.pipeline.typed_bond_features_test import _features


@pytest.mark.parametrize('model', ['openfold3', 'openbind0'])
@pytest.mark.parametrize('code,atom,kind', [('EDO', 'C2', struc.BondType.SINGLE),
    ('EDO', 'C2', struc.BondType.COORDINATION), ('ZN', 'ZN', struc.BondType.COORDINATION)])
@pytest.mark.parametrize('reverse', [False, True])
def test_annotated_coordination_does_not_atomize_protein(tmp_path, model, code, atom, kind, reverse):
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
