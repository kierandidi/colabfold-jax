"""The DNA-unknown input rows of Protenix, Mol-1 and OpenDDE: written beside the
447-row matrices by the converters, restored to 449 by the loader, refused when absent."""
import jax.numpy as jnp
import numpy as np
import pytest

from alphafold3.model import model as network, model_config, params
from alphafold3.model.network import evoformer
from converters import opendde, protenix2

EVO = 'diffuser/evoformer'
CONF = 'diffuser/confidence_head'


@pytest.mark.parametrize('keep_dn', [True, False])
def test_protenix_checkpoint_rows(keep_dn):
  # Index-valued projections reveal swapped or duplicated rows.
  scopes = [f'{EVO}/{k}' for k in (
      'single_activations', 'left_single', 'right_single', 'extra_msa_target_feat')]
  scopes += [f'{CONF}/~_embed_features/{k}_target_feat_project' for k in ('left', 'right')]
  blob = {f'{CONF}/input_single_norm': {}}
  original = np.arange(449, dtype=np.float32)[:, None]      # protenix [atom 384 | restype 32 | profile 32 | del]
  for scope in scopes:
    protenix2._set_target_projection(blob, scope, original, keep_dn=keep_dn)
    assert blob[scope]['weights'].shape == (447, 1)
  if not keep_dn:
    with pytest.raises(ValueError, match='lack the DNA-unknown'):
      params._restore_protenix_dn_rows(blob)
    return
  partial = {**blob, scopes[0]: {'weights': blob[scopes[0]]['weights']}}
  with pytest.raises(ValueError, match='Incomplete Protenix'):
    params._restore_protenix_dn_rows(partial)
  params._restore_protenix_dn_rows(blob)
  for scope in scopes:
    matrix = blob[scope]['weights']
    assert matrix.shape == (449, 1)
    # our nucleic unknown N (restype 30, profile 61) is protenix's RNA N (409, 441);
    # the two appended rows are its DN (384 + 30, 416 + 30)
    np.testing.assert_array_equal(matrix[jnp.array([30, 61]), 0], [409, 441])
    np.testing.assert_array_equal(matrix[-2:, 0], [414, 446])


def test_opendde_checkpoint_rows():
  scopes = (f'{EVO}/single_activations', f'{EVO}/extra_msa_target_feat',
            f'{CONF}/linear_no_bias_s1', f'{CONF}/linear_no_bias_s2')
  torch_weights = np.arange(449, dtype=np.float32)[None, :]  # (out, 449), opendde order
  blob = {scope: opendde._target_projection(torch_weights) for scope in scopes}
  roles = np.stack([torch_weights[0], torch_weights[0] + 1000])
  blob['diffuser/structural_token_expander'] = opendde._target_roles(roles)
  for scope in scopes:
    assert blob[scope]['weights'].shape == (447, 1)
  params._restore_opendde_dn_rows(blob)
  for scope in scopes:
    matrix = blob[scope]['weights']
    assert matrix.shape == (449, 1)
    np.testing.assert_array_equal(matrix[jnp.array([30, 61]), 0], [409, 441])
    np.testing.assert_array_equal(matrix[-2:, 0], [414, 446])
  embedding = blob['diffuser/structural_token_expander']['single_input_role_embedding']
  assert embedding.shape == (2, 449)
  np.testing.assert_array_equal(embedding[:, -2:], [[414, 446], [1414, 1446]])


def test_opendde_without_rows_is_refused():
  blob = {f'{EVO}/single_activations': {'weights': np.zeros((447, 1))},
          f'{EVO}/extra_msa_target_feat': {'weights': np.zeros((447, 1))},
          f'{CONF}/linear_no_bias_s1': {'weights': np.zeros((447, 1))},
          f'{CONF}/linear_no_bias_s2': {'weights': np.zeros((447, 1))},
          'diffuser/structural_token_expander': {'single_input_role_embedding': np.zeros((7, 447))}}
  with pytest.raises(ValueError, match='lack the DNA-unknown'):
    params._restore_opendde_dn_rows(blob)


def test_unknown_nucleotide_routing():
  # The same input class can belong to RNA or DNA. Gaps stay gaps.
  dna = jnp.array([True, False, True])
  rows = jnp.array([[30, 30, 21]])
  np.testing.assert_array_equal(evoformer.protenix_msa_rows(rows, dna), [[31, 30, 21]])
  blocks = jnp.zeros((3, 62)).at[:, 30].set(1).at[:, 61].set(.25)
  actual = network.hf3_dn_columns(blocks, dna)
  np.testing.assert_array_equal(actual[:, jnp.array([30, 61, 62, 63])],
                                [[0, 0, 1, .25], [1, .25, 0, 0], [0, 0, 1, .25]])
  for model in ('protenix2', 'mol1', 'opendde'):
    assert model in model_config.TARGET_DN_CLASS


def test_helico_keeps_shared_restype():
  # Helico uses the same confidence head but keeps 447-wide inputs.
  projection = f'{EVO}/single_activations'
  original = np.zeros((447, 1), dtype=np.float32)
  blob = {f'{CONF}/input_single_norm': {}, 'contact_conditioning': {},
          projection: {'weights': original}}
  params._restore_protenix_dn_rows(blob)
  assert blob[projection]['weights'] is original
