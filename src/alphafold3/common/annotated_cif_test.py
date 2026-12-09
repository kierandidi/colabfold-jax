"""The shared adapter preserves numbered inputs and rejects unsupported conditioning."""

import numpy as np
import pytest

pytest.importorskip('atomworks')
from atomworks.io import CIFWriteConfig, atom_array_to_file
from biotite.structure import concatenate
from biotite.structure.info import residue
from biotite.structure.io.pdbx import CIFFile

from alphafold3.common.annotated_cif import annotated_cif_to_input


@pytest.mark.parametrize('model', ['alphafold3', 'openbind0', 'protenix2', 'opendde_v2', 'esmfold2', 'esmfold2_fast'])
@pytest.mark.parametrize('conditioning', ['none', 'coordinates', 'msa'])
def test_annotated_input(tmp_path, model, conditioning):
  residues = []
  for number, code in zip((3, 6, 9), ('ALA', 'GLY', 'ALA'), strict=True):
    atoms = residue(code)
    atoms = atoms[(atoms.element != 'H') & (atoms.atom_name != 'OXT')]
    atoms.chain_id[:] = 'A'
    atoms.res_id[:] = number
    atoms.coord += number * 5
    residues.append(atoms)
  atoms = concatenate(residues)
  selected = (atoms.res_id != 6) & np.isin(atoms.atom_name, ['N', 'CA', 'C', 'O'])
  targets = atoms.coord[selected] + [13, -4, 2]
  extra = {}
  if conditioning == 'coordinates':
    extra['condition_coordinate_1_atom'] = {
        'idx0': np.flatnonzero(selected), **{f'val{i}': targets[:, i] for i in range(3)},
    }
  if conditioning == 'msa':
    (tmp_path / 'chain.a3m').write_text('>query\nAGA\n')
    extra['msa_paths_by_chain_id'] = {'A': 'chain.a3m'}
  path = tmp_path / 'input.cif.zst'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True, extra_categories=extra))
  unsupported = ((model.startswith('esmfold2') and conditioning == 'coordinates')
                 or (model == 'esmfold2_fast' and conditioning == 'msa'))
  if unsupported:
    with pytest.raises(ValueError, match='has no encoder'):
      annotated_cif_to_input(path, model=model)
    return
  result = annotated_cif_to_input(path, model=model, rng_seeds=(7,))
  chain, = result.protein_chains
  assert chain.sequence == 'AGA'
  assert result.rng_seeds == (7,)
  assert result.residue_numbering['A'] == (3, 6, 9)
  assert chain.unpaired_msa == ('>query\nAGA\n' if conditioning == 'msa' else '')
  if conditioning == 'coordinates':
    template, = chain.templates
    assert template.query_to_template_map == {0: 0, 2: 2}
    block = CIFFile.deserialize(template.mmcif).block
    sites = block['atom_site']
    np.testing.assert_array_equal(block['entity_poly_seq']['num'].as_array(int), [1, 2, 3])
    assert set(sites['label_seq_id'].as_array(int)) == {1, 3}
    observed = np.column_stack([sites[f'Cartn_{axis}'].as_array(float) for axis in 'xyz'])
    np.testing.assert_allclose(observed, targets, atol=0.001)
  else:
    assert not chain.templates


@pytest.mark.parametrize('code', ['DA', 'MG'])
def test_reject_msa_for_unsupported_chain(tmp_path, code):
  atoms = residue(code)
  atoms = atoms[atoms.element != 'H']
  atoms.chain_id[:] = 'A'
  (tmp_path / 'chain.a3m').write_text('>query\nA\n')
  path = tmp_path / 'input.cif'
  atom_array_to_file(atoms, path, config=CIFWriteConfig(
      include_entity_categories=True,
      extra_categories={'msa_paths_by_chain_id': {'A': 'chain.a3m'}},
  ))
  with pytest.raises(ValueError, match='MSAs are supported only for protein and RNA chains'):
    annotated_cif_to_input(path)
