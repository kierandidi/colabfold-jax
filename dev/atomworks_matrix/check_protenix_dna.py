"""Protenix and Mol-1 DNA unknown class in 7PSX and in converted checkpoints."""

import jax.numpy as jnp
import numpy as np
import pytest
from alphafold3.model import model as network, model_config, params
from alphafold3.model.network import evoformer
from converters import protenix2
from converters.openfold3 import _AF3_TO_OF3_MSA
from dev.atomworks_matrix.check_jax import load, make_batch
from dev.atomworks_matrix.check_protenix import MODELS, digest, stock, stock_python


@pytest.mark.parametrize('model', MODELS)
def test_protenix_modified_dna(root, model, tmp_path):
  job = load(root, model, '7psx')
  batch = make_batch(job, model)
  # 5HC has a DNA CCD type and no one-letter code. All 21 atom tokens
  # at C:7 use the same DNA unknown as the stock featuriser.
  dna = batch['is_dna'].astype(bool)
  unknown = np.arange(85, 106)
  np.testing.assert_array_equal(np.flatnonzero(dna & (batch['aatype'] == 30)), unknown)
  assert model in model_config.TARGET_DN_CLASS
  base = np.concatenate([np.eye(31)[batch['aatype']], batch['profile']], axis=1)
  target = network.hf3_dn_columns(jnp.asarray(base), jnp.asarray(dna))
  restype = np.asarray(target[:, [*range(31), 62]])[:, np.argsort(_AF3_TO_OF3_MSA)]
  profile = np.asarray(target[:, [*range(31, 62), 63]])[:, np.argsort(_AF3_TO_OF3_MSA)]
  live = batch['msa_mask'].any(-1)
  msa = _AF3_TO_OF3_MSA[evoformer.protenix_msa_rows(batch['msa'][live], dna)]
  for values in (restype, profile):
    assert digest(values) == '33c3faf6f53099e38ec93f17b29ffda324a7ec8be08a6c4501791f33b803e030'
  assert digest(msa) == '72ee551b7fef8aa9c93e45d0987f0f6cd6957e8d78e7df72eba69b260e98fe12'
  if stock_python(model):
    with stock(job, model, tmp_path) as native:
      np.testing.assert_array_equal(restype, native['feat.restype'])
      np.testing.assert_array_equal(profile, native['feat.profile'])
      np.testing.assert_array_equal(msa, native['feat.msa'])


@pytest.mark.parametrize('keep_dn', [True, False])
@pytest.mark.parametrize('pair_mixer', [True, False])
def test_protenix_checkpoint_rows(keep_dn, pair_mixer):
  # Index-valued projections reveal swapped or duplicated rows.
  evo = 'diffuser/evoformer'
  conf = 'diffuser/confidence_head'
  scopes = [f'{evo}/{k}' for k in (
      'single_activations', 'left_single', 'right_single', 'extra_msa_target_feat')]
  scopes += [f'{conf}/~_embed_features/{k}_target_feat_project' for k in ('left', 'right')]
  blob = {f'{conf}/input_single_norm': {}}
  if pair_mixer:
    # Mol-1's PairMixer operates downstream of the same 449-channel input.
    blob[f'{evo}/trunk_pair_in'] = {}
    assert 'mol1' in model_config.TARGET_DN_CLASS
  original = np.arange(449, dtype=np.float32)[:, None]
  for scope in scopes:
    protenix2._set_target_projection(blob, scope, original, keep_dn=keep_dn)
    assert blob[scope]['weights'].shape == (447, 1)
  if keep_dn:
    partial = {**blob, scopes[0]: {'weights': blob[scopes[0]]['weights']}}
    with pytest.raises(ValueError, match='Incomplete Protenix'):
      params._restore_protenix_dn_rows(partial)
    params._restore_protenix_dn_rows(blob)
    for scope in scopes:
      matrix = blob[scope]['weights']
      assert matrix.shape == (449, 1)
      np.testing.assert_array_equal(matrix[jnp.array([30, 61]), 0], [409, 441])
      np.testing.assert_array_equal(matrix[-2:, 0], [414, 446])
  else:
    with pytest.raises(ValueError, match='lack the DNA-unknown projection rows'):
      params._restore_protenix_dn_rows(blob)


def test_protenix_unknown_nucleotide_routing():
  # The same input class can belong to RNA or DNA. Gaps stay gaps.
  dna = jnp.array([True, False, True])
  rows = jnp.array([[30, 30, 21]])
  np.testing.assert_array_equal(evoformer.protenix_msa_rows(rows, dna), [[31, 30, 21]])
  blocks = jnp.zeros((3, 62)).at[:, 30].set(1).at[:, 61].set(.25)
  actual = network.hf3_dn_columns(blocks, dna)
  np.testing.assert_array_equal(actual[:, jnp.array([30, 61, 62, 63])],
                                [[0, 0, 1, .25], [1, .25, 0, 0], [0, 0, 1, .25]])


def test_helico_keeps_shared_restype():
  # Helico uses the same confidence head but retains 447-wide targets.
  projection = 'diffuser/evoformer/single_activations'
  original = np.zeros((447, 1), dtype=np.float32)
  blob = {'diffuser/confidence_head/input_single_norm': {}, 'contact_conditioning': {},
          projection: {'weights': original}}
  params._restore_protenix_dn_rows(blob)
  assert blob[projection]['weights'] is original
