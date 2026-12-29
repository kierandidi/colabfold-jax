"""Opt-in comparison against Biohub and FastPLMs CPU features. See README.md."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from alphafold3.constants import esmfold2_ref_pos
from alphafold3.model import config_factory, feat_batch, model_config, model_registry
from alphafold3.model.components import utils
from alphafold3.model.network import evoformer
from biotite.structure.io.pdbx import CIFFile
from dev.atomworks_matrix import esmfold2_1_native as biohub_21
from dev.atomworks_matrix.check_jax import load, make_batch
from dev.atomworks_matrix.esmfold2_fastplms import CHECKPOINTS
from dev.atomworks_matrix.esmfold2_native import (
    CUSTOM, MODELS, NAMES, SCHEDULES, native_job, prediction_paths, read_export,
)

# (chain, first sequence position after a break, missing positions). The
# annotated fixtures retain these physical gaps, unlike a dense stock job.
# Author number jumps across *bonded* residues never appear in this table.
BREAKS = {
    '3wbm': [('A', 74, 7), ('B', 72, 7), ('C', 74, 7)],
    '4ndz': [('B', 173, 3), ('C', 173, 3)],
    '5w40': [('A', 207, 1), ('A', 287, 7)],
    '6mtg': [('A', 28, 2), ('A', 74, 3), ('B', 28, 3)],
}


def model_positions(name, chains, native_indices):
  dense = native_indices + 1
  positions = dense.copy()
  for chain, start, gap in BREAKS.get(name, ()):
    after = (chains == chain) & (dense >= start)
    assert np.any(after & (dense == start))
    positions[after] += gap
  return positions


@pytest.mark.parametrize('model', [*MODELS, *biohub_21.CHECKPOINTS])
def test_biohub_jax_schedule(model):
  is_21 = model in biohub_21.CHECKPOINTS
  schedules = biohub_21.SCHEDULES if is_21 else SCHEDULES
  loops, points, dropout, column_mask = schedules['jax']
  spec = model_registry.get(model)
  config = config_factory.make_model_config(model_name=model, bfloat16='intermediate')
  assert loops == spec.default_num_recycles == 20
  assert points == config.heads.diffusion.eval.steps == 200
  assert config.heads.diffusion.eval.max_sigma == 256.
  assert dropout == model_config.LM_PAIR_DROPOUT[model] == .3
  assert column_mask == 0.  # AF3_ESM_COLUMN_MASK is opt-in.
  assert config.heads.diffusion.eval.num_samples == 5


@pytest.mark.parametrize('filename', ['linear_protein_model.cif', 'reference.json'])
def test_saved_reference_is_protected(tmp_path, filename):
  (tmp_path / filename).touch()
  with pytest.raises(FileExistsError, match='Reference already exists'):
    prediction_paths(tmp_path, 'linear_protein')


@pytest.mark.parametrize('field,value', [
    ('model', 'esmfold2'), ('name', 'crambin'), ('modelSeeds', [2]),
])
def test_mismatched_export(tmp_path, field, value):
  data = dict(model='esmfold2_fast', job=dict(name='linear_protein', modelSeeds=[1]))
  target = data if field == 'model' else data['job']
  target[field] = value
  (tmp_path / 'input.json').write_text(json.dumps(data))
  with pytest.raises(ValueError, match='matching model, case and seed'):
    read_export(tmp_path, 'linear_protein', 'esmfold2_fast')


def shared_atoms(root, name, layout, indices):
  # Both native builders drop every leaving group in a ligand with any declared bond.
  # In 4ndz this removes atoms unrelated to the link. Require the full set
  # from the source CIF in the port. Only compare common tokens with the native builder.
  keep = np.ones(len(indices[0]), bool)
  if name == '4ndz':
    extra = {(c, 1, 'O1') for c in ('H', 'J')}
    extra.update((c, 1, a) for c in ('R', 'T') for a in ('N1', 'O2', 'O3'))
    sites = CIFFile.read(root / '4ndz.cif').block['atom_site']
    source = set(zip(sites['label_asym_id'].as_array(str), sites['auth_seq_id'].as_array(int),
                     sites['label_atom_id'].as_array(str), strict=True))
    assert extra <= source
    ids = list(zip(layout.chain_id[indices], layout.res_id[indices], layout.atom_name[indices],
                   strict=True))
    keep = np.array([a not in extra for a in ids])
    assert {a for a, k in zip(ids, keep, strict=True) if not k} == extra
    assert np.count_nonzero(~keep) == len(extra)
  return keep


@pytest.mark.parametrize('name', NAMES)
def test_native_features(root, name):
  folder = Path(os.environ['FOLD_MATRIX_OUTPUT']) / name
  model = os.environ.get('FOLD_MATRIX_MODEL', 'esmfold2')
  assert model in MODELS or model in CHECKPOINTS or model in biohub_21.CHECKPOINTS
  job = load(root, model, name)
  record = json.loads((folder / 'input.json').read_text())
  assert record['model'] == model
  assert record['job'] == native_job(job)
  assert record['author_ids'] == {k: list(v) for k, v in (job.residue_numbering or {}).items()}
  if name in CUSTOM:
    assert (folder / 'refusal.txt').read_text() == f'CCD component {CUSTOM[name]} not found'
    assert not (folder / 'native.npz').exists()
    return

  batch = make_batch(job, model)
  if model in CHECKPOINTS:
    # ExperimentalModel.forward zeros both tensors before the input embedder.
    for key in ('profile', 'deletion_mean'):
      np.testing.assert_array_equal(batch[key], 0, err_msg=key)
  numeric = utils.remove_invalidly_typed_feats(batch)
  typed = feat_batch.Batch.from_data_dict(numeric)
  bonds = np.asarray(evoformer.token_bond_matrix(
      typed, symmetrize=model in model_config.SYMMETRIC_TOKEN_BONDS,
      link_atomised_residues=model in model_config.SYMMETRIC_TOKEN_BONDS))
  layout = batch['token_atoms_layout'].item()
  indices = np.nonzero(batch['ref_mask'])
  keep = shared_atoms(root, name, layout, indices)
  indices = tuple(i[keep] for i in indices)
  tokens, atom_token = np.unique(indices[0], return_inverse=True)
  with np.load(folder / 'native.npz') as native:
    np.testing.assert_array_equal(layout.chain_id[indices], native['chain_id'])
    np.testing.assert_array_equal(layout.atom_name[indices], native['atom_name'])
    np.testing.assert_array_equal(atom_token, native['atom_token'])
    for key in ('ref_element', 'ref_charge'):
      np.testing.assert_array_equal(batch[key][indices], native[key], err_msg=key)
    for key in ('asym_id', 'entity_id', 'sym_id'):
      np.testing.assert_array_equal(numeric[key][tokens] - 1, native[key], err_msg=key)
    # Normalise the native sequence ordinals to the same author numbering
    # as the CIF. Physical chain breaks can introduce gaps in model positions.
    author = job.residue_numbering or {}
    pos = native['residue_index'][native['atom_token']]
    expected = [author[c][i] if c in author else i + 1
                for c, i in zip(native['chain_id'], pos, strict=True)]
    np.testing.assert_array_equal(layout.res_id[indices], expected)
    positions = model_positions(name, native['chain_id'], pos)
    np.testing.assert_array_equal(numeric['residue_index'][indices[0]], positions)
    np.testing.assert_array_equal(bonds[np.ix_(tokens, tokens)], native['token_bonds'])
    # Only the standard-residue table is shared. The two implementations
    # use different conformer sources for ligands and modified residues.
    standard = np.isin(layout.res_name[indices], list(esmfold2_ref_pos.REF_POS))
    assert standard.any()
    np.testing.assert_allclose(batch['ref_pos'][indices][standard], native['ref_pos'][standard],
                               atol=1e-6, rtol=0)
