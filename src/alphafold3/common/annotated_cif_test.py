"""The shared adapter preserves numbered inputs and rejects unsupported conditioning."""

import datetime

import biotite.structure as struc
import numpy as np
import pytest

pytest.importorskip('atomworks')
from atomworks.io import CIFWriteConfig, atom_array_to_file
from biotite.structure import concatenate
from biotite.structure.info import residue
from biotite.structure.io.pdbx import CIFFile

from alphafold3.common import annotated_cif, folding_input
from alphafold3.common.annotated_cif import annotated_cif_to_input, explicit_bond_categories
from alphafold3.constants import decoded_ccd
from alphafold3.data.featurisation import featurise_input
from alphafold3.model import model_registry
from alphafold3.model.components import utils
from alphafold3.model.pipeline import model_features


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


@pytest.mark.parametrize('order', [struc.BondType.SINGLE, struc.BondType.DOUBLE, struc.BondType.COORDINATION])
@pytest.mark.parametrize('kind', ['protein', 'dna', 'rna'])
def test_model_positions_preserve_unlinked_gaps(order, kind):
  atoms = struc.AtomArray(6)
  atoms.chain_id[:] = 'A'
  atoms.res_id = np.repeat([3, 6, 9], 2)
  atoms.atom_name = np.tile(['N', 'C'] if kind == 'protein' else ['P', "O3'"], 3)
  atoms.bonds = struc.BondList(6, np.array([[2, 1, order]]))
  chain = (folding_input.ProteinChain(id='A', sequence='AAA', ptms=()) if kind == 'protein'
           else getattr(folding_input, kind.title() + 'Chain')(id='A', sequence='AAA', modifications=()))
  inp = folding_input.Input(name='gaps', rng_seeds=(1,), chains=[chain],
      residue_numbering={'A': (3, 6, 9)})
  expected = (1, 2, 5) if order == struc.BondType.SINGLE else (1, 4, 7)
  assert annotated_cif._model_residue_numbering(atoms, inp) == {'A': expected}


def _numbering_fixture():
  residues = []
  for chain, codes in [('A', ['ALA', 'SEP', 'GLY']), ('B', ['ALA', 'GLY'])]:
    for number, code in enumerate(codes, 1):
      atoms = residue(code)
      atoms = atoms[(atoms.element != 'H') & (atoms.atom_name != 'OXT')]
      atoms.chain_id[:] = chain
      atoms.res_id[:] = number
      atoms.coord += [number * 5, 20 * (chain == 'B'), 0]
      residues.append(atoms)
  source = concatenate(residues)
  for chain, length in [('A', 3), ('B', 2)]:
    for number in range(1, length):
      left = np.flatnonzero((source.chain_id == chain) & (source.res_id == number) & (source.atom_name == 'C'))[0]
      right = np.flatnonzero((source.chain_id == chain) & (source.res_id == number + 1) & (source.atom_name == 'N'))[0]
      source.bonds.add_bond(left, right, struc.BondType.SINGLE)
  return source


@pytest.mark.parametrize('model', ['alphafold3', 'openbind0', 'protenix2', 'opendde_v2', 'esmfold2', 'esmfold2_fast'])
def test_authored_numbering_preserves_model_features(tmp_path, model):
  source = _numbering_fixture()
  (tmp_path / 'chain.a3m').write_text('>query\nASG\n>hit\nATG\n')
  batches = []
  for scale in (1, 3):
    atoms = source.copy()
    atoms.res_id *= scale
    extra = explicit_bond_categories(atoms)
    if model != 'esmfold2_fast':
      extra['msa_paths_by_chain_id'] = {'A': 'chain.a3m'}
    if not model.startswith('esmfold2'):
      selected = np.flatnonzero(atoms.chain_id == 'B')
      extra['condition_coordinate_1_atom'] = {
          'idx0': selected, **{f'val{i}': atoms.coord[selected, i] for i in range(3)}}
    path = tmp_path / f'input_{scale}.cif'
    atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True, extra_categories=extra))
    inp = annotated_cif_to_input(path, model=model, name='numbered', rng_seeds=(7,))
    spec = model_registry.get(model)
    inp = model_features.prepare_input(inp, spec)
    ccd = decoded_ccd.get_ccd(user_ccd=inp.user_ccd)
    def featurise():
      return featurise_input(inp, ccd, buckets=(64,),
          ref_max_modified_date=datetime.date(2021, 9, 30), **model_registry.featurise_kwargs(spec))
    batch = model_features.apply(featurise()[0], spec, refeaturise=featurise,
        fold_input=inp, has_msa=model != 'esmfold2_fast', seed=7,
        lm_pair=np.arange(25, dtype=np.float32).reshape(5, 5, 1), lm_pair_input_order=True)
    authored = batch['residue_index'].copy()
    batches.append(utils.remove_invalidly_typed_feats(batch))
    np.testing.assert_array_equal(batch['residue_index'], authored)
    assert set(batch['empty_output_struc'].item().res_id) == {scale, 2 * scale, 3 * scale}
  assert batches[0].keys() == batches[1].keys()
  for key in batches[0]:
    np.testing.assert_array_equal(batches[0][key], batches[1][key], err_msg=key)
