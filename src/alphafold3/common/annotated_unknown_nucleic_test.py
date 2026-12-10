"""An authored unknown nucleotide chain must not silently disappear in cleanup."""
import numpy as np
import pytest
import biotite.structure as struc
from biotite.structure.info import residue
from atomworks.io import CIFWriteConfig, atom_array_to_file
from alphafold3.common.annotated_cif import annotated_cif_to_input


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
  with pytest.raises(ValueError, match="Entirely unknown nucleic sequence in chains.*R"):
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
