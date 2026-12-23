"""Compare OpenFold3 tokenization, residue types, bond matrices and coordinate templates."""

import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from alphafold3.common.annotated_cif import read_annotated_structure
from alphafold3.model import feat_batch, protein_data_processing
from alphafold3.model.components.utils import remove_invalidly_typed_feats
from alphafold3.model.network import evoformer
from alphafold3.model.scoring import scoring
from converters.openfold3 import _AF3_TO_OF3_AATYPE
from dev.atomworks_matrix import cases
from dev.atomworks_matrix.check_jax import load, make_batch


MODEL = os.environ['FOLD_MATRIX_MODEL']
if MODEL not in ('openbind0', 'openfold3'):
  raise pytest.UsageError('Set FOLD_MATRIX_MODEL to openbind0 or openfold3')


@pytest.fixture(scope='module')
def vendor(root, tmp_path_factory, request):
  directory = tmp_path_factory.mktemp('of3')
  for item in request.session.items:
    if item.module is not request.module:
      continue
    name = item.callspec.params['name']
    source = read_annotated_structure(root / f'{name}.cif')
    atoms, block = source.atom_array, source.cif_block
    table = block['entity_poly']
    types = {'polypeptide(L)': 'PROTEIN', 'polydeoxyribonucleotide': 'DNA',
             'polyribonucleotide': 'RNA'}
    # Assembly copies can share a polymer entity even if only one copy is
    # named in pdbx_strand_id. Read the actual atom-to-entity assignment.
    polymers = dict(zip(table['entity_id'].as_array(str), table['type'].as_array(str), strict=True))
    sites = block['atom_site']
    assignments = set(zip(sites['label_asym_id'].as_array(str),
                          sites['label_entity_id'].as_array(str), strict=True))
    entities = dict(assignments)
    assert len(entities) == len(assignments)
    kinds = {ch: types[polymers[e]] if e in polymers else 'LIGAND' for ch, e in assignments}
    np.savez(directory / f'{name}.input.npz', chain_id=atoms.chain_id,
             res_id=atoms.res_id, atom_name=atoms.atom_name, res_name=atoms.res_name,
             element=atoms.element, bonds=atoms.bonds.as_array(),
             kind=np.array([kinds[ch] for ch in atoms.chain_id]))
    if name in cases.TARGETS:
      job = load(root, MODEL, name)
      for chain in job.protein_chains:
        if chain.id in cases.TARGETS[name]:
          [target] = chain.templates
          assert target.coordinate_target
          assert target.query_to_template_map == {i: i for i in range(len(chain.sequence))}
          (directory / f'{name}.input.{chain.id}.cif').write_text(target.mmcif)
  source = Path(os.environ['OF3_TEST_SOURCE']).resolve(strict=True)
  subprocess.run([os.environ['OF3_TEST_PYTHON'], Path(__file__).with_name('of3_topology.py'),
                  source, directory], check=True,
                 env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': str(source)})
  return directory


def check_coordinates(batch, order, stock):
  types = batch['template_aatype'][:, order]
  np.testing.assert_array_equal(_AF3_TO_OF3_AATYPE[types], stock['template_types'])
  # As in SingleTemplateEmbedding, read UNK backbone geometry from ALA slots.
  geometry = np.where(types == 20, 0, types)
  xyz = batch['template_atom_positions'][:, order]
  mask = batch['template_atom_mask'][:, order]
  beta, present = scoring.pseudo_beta_fn(geometry, xyz, mask, use_jax=False)
  np.testing.assert_array_equal(np.where(present[..., None], beta, np.nan), stock['beta'])
  # Group zero is C, CA, N. OpenFold3 stores N, CA, C.
  indices = protein_data_processing.RESTYPE_RIGIDGROUP_DENSE_ATOM_IDX[geometry][..., 0, ::-1]
  coords = np.where(mask[..., None], xyz, np.nan)
  frames = np.take_along_axis(coords, indices.astype(int)[..., None], axis=2)
  np.testing.assert_array_equal(frames, stock['frames'])


@pytest.mark.parametrize('name', cases.CASES)
def test_token_topology(root, vendor, name, record_property):
  batch = make_batch(load(root, MODEL, name), MODEL)
  layout = batch['token_atoms_layout'].item()
  tokens, slots = np.nonzero(batch['ref_mask'])
  index = (tokens, slots)
  by_atom = dict(zip(zip(layout.chain_id[index], layout.res_id[index],
                         layout.atom_name[index], strict=True), tokens, strict=True))
  assert len(by_atom) == len(tokens)
  with np.load(vendor / f'{name}.input.native.npz') as stock:
    # Every observed atom must be represented. JAX can add unresolved atoms
    # inside existing tokens, but it cannot add or remove a token.
    keys = list(zip(stock['chain_id'], stock['res_id'], stock['atom_name'], strict=True))
    assert len(keys) == len(set(keys))
    mapped = np.array([by_atom[key] for key in keys])
    record_property('additional_atoms', len(tokens) - len(keys))
    ids, starts = np.unique(stock['token'], return_index=True)
    order = mapped[starts]
    np.testing.assert_array_equal(ids, np.arange(len(ids)))
    np.testing.assert_array_equal(order[stock['token']], mapped)
    np.testing.assert_array_equal(np.sort(order), np.flatnonzero(batch['seq_mask']))
    np.testing.assert_array_equal(_AF3_TO_OF3_AATYPE[batch['aatype'][order]], stock['restype'])
    typed = feat_batch.Batch.from_data_dict(remove_invalidly_typed_feats(batch))
    matrix = np.asarray(evoformer.token_bond_matrix(typed, symmetrize=True))
    np.testing.assert_array_equal(matrix[np.ix_(order, order)], stock['bonds'])
    if name in cases.TARGETS:
      check_coordinates(batch, order, stock)
