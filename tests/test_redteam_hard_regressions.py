"""Hard red-team regression suite across all JAX model families.

Covers every registered AF3-family model spec (20 specs across 15 families) plus
both AlphaFold 2 specs (af2_ptm, af2_multimer), exercising multi-modal
featurization invariants, maintainer policy contracts, adversarial edge cases,
and landed parity/correctness regressions without requiring model weights or GPU.
"""
from __future__ import annotations

import json
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alphafold3.af2 import features as af2_features
from alphafold3.af2 import runner as af2_runner
from alphafold3.af2.model import msa as af2_msa
from alphafold3.common import folding_input
from alphafold3.constants import decoded_ccd
from alphafold3.data import featurisation
from alphafold3.model import confidences
from alphafold3.model import config_factory
from alphafold3.model import esm as esm_mod
from alphafold3.model import model as model_mod
from alphafold3.model import model_registry
from alphafold3.model.pipeline import bioemu2_features
from alphafold3.model.pipeline import bioemu2_physicality
from alphafold3.model.pipeline import model_features


ALL_AF3_MODELS = tuple(model_registry.MODEL_SPECS.keys())
ALL_AF2_MODELS = tuple(model_registry.AF2_SPECS.keys())

_CORE_FAMILIES = (
    'alphafold3',
    'boltz2',
    'chai1',
    'openfold3',
    'openbind0',
    'protenix1',
    'protenix2',
    'rosettafold3',
    'helixfold3',
    'intellifold2',
    'opendde',
    'opendde_v2',
    'mol1',
    'esmfold2',
    'bioemu2',
)


def _featurise_job(job: dict, model_name: str, *, has_msa: bool = True) -> dict:
  """Runs the full AF3 pipeline + per-model featurisation on a JSON dict."""
  fi = folding_input.Input.from_json(json.dumps(job))
  spec = model_registry.get(model_name)
  fi = model_features.prepare_input(fi, spec)
  ccd = decoded_ccd.get_ccd()

  def raw():
    return featurisation.featurise_input(
        fold_input=fi,
        buckets=None,
        ccd=ccd,
        **model_registry.featurise_kwargs(spec),
    )

  (batch,) = raw()
  return model_features.apply(
      batch, spec, fold_input=fi, has_msa=has_msa, seed=1, refeaturise=raw
  )


def _multimodal_complex_job() -> dict:
  """Adversarial complex: modified protein + paired/unpaired MSA + DNA + RNA + ATP + MG."""
  return {
      'name': 'redteam_multimodal',
      'dialect': 'alphafold3',
      'version': 4,
      'modelSeeds': [1],
      'sequences': [
          {
              'protein': {
                  'id': 'A',
                  'sequence': 'ACSEFGHIK',
                  'modifications': [{'ptmType': 'SEP', 'ptmPosition': 3}],
                  'pairedMsa': '>q\nACSEFGHIK\n>p1\nACSEFGHIK\n>p2\nAC-EFGHIK\n',
                  'unpairedMsa': (
                      '>q\nACSEFGHIK\n'
                      '>UniRef100_1\nACSEFGHIK\n'
                      '>bfd_1\nACSEFaaGHIK\n'
                      '>bfd_2\n---------\n'
                  ),
                  'templates': [],
              }
          },
          {'dna': {'id': 'B', 'sequence': 'ACGT'}},
          {'rna': {'id': 'C', 'sequence': 'ACGU', 'unpairedMsa': ''}},
          {'ligand': {'id': 'D', 'ccdCodes': ['ATP']}},
          {'ligand': {'id': 'E', 'ccdCodes': ['MG']}},
      ],
  }


def _homomer_covalent_job() -> dict:
  """Multi-copy homomer with disulfide bond and ligand."""
  return {
      'name': 'redteam_homomer_covalent',
      'dialect': 'alphafold3',
      'version': 4,
      'modelSeeds': [7],
      'sequences': [
          {
              'protein': {
                  'id': ['A', 'B', 'C'],
                  'sequence': 'ACDEFGC',
                  'unpairedMsa': '>q\nACDEFGC\n>h1\nACDEFGC\n',
                  'pairedMsa': '>q\nACDEFGC\n>p1\nACDEFGC\n',
                  'templates': [],
              }
          },
          {'ligand': {'id': 'D', 'ccdCodes': ['HEM']}},
      ],
      'bondedAtomPairs': [
          [['A', 2, 'SG'], ['B', 7, 'SG']],
      ],
  }


# ---------------------------------------------------------------------------
# 1. Cross-family registry, config, and zero-weight featurization matrix
# ---------------------------------------------------------------------------


def test_all_expected_model_families_are_registered():
  for name in _CORE_FAMILIES:
    assert name in model_registry.MODEL_SPECS
  for name in ('af2_ptm', 'af2_multimer'):
    assert name in model_registry.AF2_SPECS
  assert len(ALL_AF3_MODELS) >= 20


@pytest.mark.parametrize('model_name', ALL_AF3_MODELS)
def test_config_factory_builds_valid_config_with_default_10_recycles(model_name):
  cfg = config_factory.make_model_config(
      model_name=model_name,
      flash_attention_implementation='xla',
      glu_kernel='xla',
      bfloat16='none',
  )
  assert cfg.model_name == model_name
  assert cfg.num_recycles == 10
  assert cfg.global_config.model == model_registry.get(model_name).family
  assert cfg.heads.diffusion.eval.steps > 0
  assert cfg.evoformer.num_msa >= 1


@pytest.mark.parametrize('model_name', ALL_AF3_MODELS)
def test_config_factory_sampling_steps_override_survives_spec_configure(model_name):
  # Regression guard: num_sampling_steps must override spec's sampler constants.
  cfg = config_factory.make_model_config(
      model_name=model_name,
      num_sampling_steps=13,
      flash_attention_implementation='xla',
      glu_kernel='xla',
      bfloat16='none',
  )
  assert cfg.heads.diffusion.eval.steps == 13


@pytest.mark.parametrize('bad_num_msa', [0, -1])
def test_config_factory_rejects_nonpositive_num_msa_and_caps_oversized(bad_num_msa):
  with pytest.raises(ValueError):
    config_factory.make_model_config(
        model_name='alphafold3',
        num_msa=bad_num_msa,
        flash_attention_implementation='xla',
        glu_kernel='xla',
        bfloat16='none',
    )
  capped = config_factory.make_model_config(
      model_name='alphafold3',
      num_msa=99999,
      flash_attention_implementation='xla',
      glu_kernel='xla',
      bfloat16='none',
  )
  assert capped.evoformer.num_msa == 16384


@pytest.mark.parametrize('model_name', ALL_AF3_MODELS)
def test_multimodal_complex_featurises_finitely_across_every_model_spec(model_name):
  batch = _featurise_job(_multimodal_complex_job(), model_name)
  seq_mask = np.asarray(batch['seq_mask']).astype(bool)
  assert seq_mask.any(), f'{model_name}: empty seq_mask'
  n_live = int(seq_mask.sum())
  assert n_live >= 20, f'{model_name}: unexpectedly few tokens ({n_live})'

  asym = np.asarray(batch['asym_id'])[seq_mask]
  entity = np.asarray(batch['entity_id'])[seq_mask]
  assert (asym >= 1).all(), f'{model_name}: non-positive asym_id on live token'
  assert (entity >= 1).all(), f'{model_name}: non-positive entity_id on live token'

  # Every floating-point array in the batch must be completely finite.
  for key, val in batch.items():
    arr = np.asarray(val)
    if np.issubdtype(arr.dtype, np.floating):
      assert np.isfinite(arr).all(), f'{model_name}: non-finite values in {key}'

  # Profile probabilities on live tokens must be nonnegative and bounded.
  if 'profile' in batch:
    prof = np.asarray(batch['profile'])[seq_mask]
    assert (prof >= -1e-6).all(), f'{model_name}: negative profile mass'
    row_sums = prof.sum(axis=-1)
    assert (row_sums <= 1.0 + 1e-4).all(), f'{model_name}: profile sum > 1 ({row_sums.max()})'


@pytest.mark.parametrize('model_name', _CORE_FAMILIES)
def test_homomer_covalent_complex_preserves_chain_and_entity_invariants(model_name):
  batch = _featurise_job(_homomer_covalent_job(), model_name)
  seq_mask = np.asarray(batch['seq_mask']).astype(bool)
  asym = np.asarray(batch['asym_id'])[seq_mask]
  is_prot = np.asarray(batch['is_protein']).astype(bool)[seq_mask]
  # Three identical protein copies must keep at least 3 distinct protein asym_ids.
  prot_asyms = np.unique(asym[is_prot])
  assert len(prot_asyms) >= 3, f'{model_name}: expected >=3 protein chains, got {prot_asyms}'
  for key, val in batch.items():
    arr = np.asarray(val)
    if np.issubdtype(arr.dtype, np.floating):
      assert np.isfinite(arr).all(), f'{model_name}: non-finite {key}'


# ---------------------------------------------------------------------------
# 2. Maintainer policy & contract guards (#59, num_recycles=10, ESM cache)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('forbidden_key,forbidden_val', [
    ('model', 'boltz2'),
    ('residueNumbering', {'A': [1, 2, 3]}),
])
def test_json_refusal_policy_rejects_non_af3_top_level_keys(forbidden_key, forbidden_val):
  payload = {
      'name': 'policy_check',
      'dialect': 'alphafold3',
      'version': 4,
      'modelSeeds': [1],
      'sequences': [{'protein': {'id': 'A', 'sequence': 'ACD'}}],
      forbidden_key: forbidden_val,
  }
  with pytest.raises(ValueError):
    folding_input.Input.from_json(json.dumps(payload))


def test_default_model_config_keeps_10_recycles():
  assert model_mod.Model.Config().num_recycles == 10


def test_esm_device_cache_is_opt_in_only(monkeypatch):
  esm_mod.release_device_cache()
  params = {'w': np.ones((2,), dtype=np.float32)}

  monkeypatch.delenv('AF3_ESM_DEVICE_CACHE', raising=False)
  out = esm_mod._to_device(params, 'redteam_test_key')
  assert out is params
  assert 'redteam_test_key' not in esm_mod._DEVICE_CACHE

  monkeypatch.setenv('AF3_ESM_DEVICE_CACHE', '0')
  out0 = esm_mod._to_device(params, 'redteam_test_key')
  assert out0 is params
  assert 'redteam_test_key' not in esm_mod._DEVICE_CACHE

  monkeypatch.setenv('AF3_ESM_DEVICE_CACHE', '1')
  try:
    cached = esm_mod._to_device(params, 'redteam_test_key')
    assert 'redteam_test_key' in esm_mod._DEVICE_CACHE
    assert esm_mod._to_device(params, 'redteam_test_key') is cached
  finally:
    esm_mod.release_device_cache()
  assert not esm_mod._DEVICE_CACHE


@pytest.mark.parametrize('model_name,kind,supported', [
    ('boltz2', 'pocket', True),
    ('chai1', 'pocket', True),
    ('alphafold3', 'pocket', False),
    ('openfold3', 'pocket', False),
    ('boltz2', 'contact', True),
    ('chai1', 'contact', True),
    ('bioemu2', 'contact', True),
    ('alphafold3', 'contact', False),
])
def test_constraint_model_support_gating(model_name, kind, supported):
  if kind == 'pocket':
    c = {'pocket': {'binder': 'B', 'contacts': [['A', 1]], 'maxDistance': 6.0}}
  else:
    c = {'contact': {'token1': ['A', 1], 'token2': ['B', 1], 'maxDistance': 8.0}}
  job = {
      'name': 'constraint_gate',
      'dialect': 'alphafold3',
      'version': 4,
      'modelSeeds': [1],
      'sequences': [
          {'protein': {'id': 'A', 'sequence': 'ACDEF', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}},
          {'protein': {'id': 'B', 'sequence': 'GHIKL', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}},
      ],
      'constraints': [c],
  }
  fi = folding_input.Input.from_json(json.dumps(job))
  spec = model_registry.get(model_name)
  if supported:
    model_features.check_constraints_supported(fi, spec)
  else:
    with pytest.raises(ValueError):
      model_features.check_constraints_supported(fi, spec)


# ---------------------------------------------------------------------------
# 3. AlphaFold 2 (af2_ptm, af2_multimer) hard regressions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('af2_name', ALL_AF2_MODELS)
def test_af2_specs_and_configs_build_cleanly(af2_name):
  spec = model_registry.AF2_SPECS[af2_name]
  assert spec.name == af2_name
  model_type = 'alphafold2_multimer_v3' if 'multimer' in af2_name else 'alphafold2_ptm'
  cfg = af2_runner.make_config(model_type, num_recycle=3)
  assert cfg.model.num_recycle == 3


def test_af2_multimer_chain_break_and_masked_cluster_profile_finite():
  # Chain-break residue_index jump on 2-chain complex (#45)
  bf = af2_features.blank_features(6, N=2, T=1, eN=2)
  assert bf['aatype'].shape == (6,)
  assert bf['msa_mask'].shape == (2, 6)

  # All-masked extra MSA must never produce NaN in cluster_profile / cluster_deletion_mean.
  batch = {
      'msa': jax.nn.one_hot(jnp.zeros((2, 4), dtype=jnp.int32), 23, dtype=jnp.float32),
      'msa_mask': jnp.ones((2, 4), dtype=jnp.float32),
      'deletion_matrix': jnp.zeros((2, 4), dtype=jnp.float32),
      'extra_msa': jax.nn.one_hot(jnp.zeros((2, 4), dtype=jnp.int32), 23, dtype=jnp.float32),
      'extra_msa_mask': jnp.zeros((2, 4), dtype=jnp.float32),
      'extra_deletion_matrix': jnp.zeros((2, 4), dtype=jnp.float32),
  }
  af2_msa.nearest_neighbor_clusters(batch)
  assert np.isfinite(np.asarray(batch['cluster_profile'])).all()
  assert np.isfinite(np.asarray(batch['cluster_deletion_mean'])).all()


# ---------------------------------------------------------------------------
# 4. Landed hard parity & bug-fix guards (#44, #64, #65, #66, #69)
# ---------------------------------------------------------------------------


def test_bioemu2_features_and_crop_gap_physicality():
  # Verifies BioEmu2 featurization + #64 crop-gap guard on non-consecutive residue_index.
  job = {
      'name': 'bioemu2_heteromer',
      'dialect': 'alphafold3',
      'version': 4,
      'modelSeeds': [1],
      'sequences': [
          {
              'protein': {
                  'id': 'A',
                  'sequence': 'ACDEF',
                  'pairedMsa': '>q\nACDEF\n>p1\nACDEF\n',
                  'unpairedMsa': '>q\nACDEF\n>u1\nACDEF\n',
                  'templates': [],
              }
          },
          {
              'protein': {
                  'id': 'B',
                  'sequence': 'GHIKL',
                  'pairedMsa': '>q\nGHIKL\n>p1\nGHIKL\n',
                  'unpairedMsa': '>q\nGHIKL\n>u1\nGHIKL\n',
                  'templates': [],
              }
          },
      ],
  }
  fi = folding_input.Input.from_json(json.dumps(job))
  feats, atom_ids = bioemu2_features.featurise(fi, decoded_ccd.get_ccd())
  assert 'msa' in feats and 'asym_id' in feats
  assert len(atom_ids) > 0
  for k, v in feats.items():
    arr = np.asarray(v)
    if np.issubdtype(arr.dtype, np.floating):
      assert np.isfinite(arr).all(), f'bioemu2 feature {k} non-finite'

  # Crop gap (#64): _Protein tracks model_residue_idx so internal gaps are preserved.
  ccd = decoded_ccd.get_ccd()
  topo = {
      'names': ['N', 'CA', 'C', 'O', 'N', 'CA', 'C', 'O'],
      'labels': ['GLY'] * 8,
      'residue_idx': [0, 0, 0, 0, 1, 1, 1, 1],
      'model_residue_idx': [0, 0, 0, 0, 5, 5, 5, 5],
      'atom_asym': [0] * 8,
      'element': [7, 6, 6, 8, 7, 6, 6, 8],
  }
  prot = bioemu2_physicality._Protein(topo, [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)], ccd)
  assert prot.position.tolist() == [0, 0, 0, 0, 5, 5, 5, 5]


def test_openbind0_drops_declared_metal_bond_from_token_bonds():
  # Regression guard for #69: declared residue-to-metal bond must not produce a token bond.
  job = {
      'name': 'openbind0_metal_bond',
      'dialect': 'alphafold3',
      'version': 4,
      'modelSeeds': [1],
      'sequences': [
          {'protein': {'id': 'A', 'sequence': 'ACDEF', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}},
          {'ligand': {'id': 'B', 'ccdCodes': ['MG']}},
      ],
      'bondedAtomPairs': [
          [['A', 3, 'OD1'], ['B', 1, 'MG']],
      ],
  }
  out = _featurise_job(job, 'openbind0')
  asym = np.asarray(out['asym_id'])
  mg_toks = set(np.flatnonzero(asym == 2).tolist())
  assert len(mg_toks) == 1
  for key in ('tokens_to_polymer_ligand_bonds', 'tokens_to_ligand_ligand_bonds'):
    idxs = np.asarray(out[f'{key}:gather_idxs']).reshape(-1, 2)
    mask = np.asarray(out[f'{key}:gather_mask']).astype(bool).reshape(-1, 2).all(-1)
    for x, y in idxs[mask]:
      assert not (int(x) in mg_toks or int(y) in mg_toks), (
          f'openbind0 kept metal token bond ({x}, {y}) in {key}'
      )


def test_stock_parity_settings_for_opendde_v2_helixfold3_mol1_intellifold2():
  # Regression guards for #65 and #66.
  od2 = config_factory.make_model_config(
      model_name='opendde_v2', flash_attention_implementation='xla', glu_kernel='xla', bfloat16='none'
  )
  assert od2.heads.distogram.num_bins == 96
  assert od2.global_config.pair_transition_shard_spec is not None
  assert od2.global_config.pair_attention_chunk_size is not None

  hf3 = config_factory.make_model_config(
      model_name='helixfold3', flash_attention_implementation='xla', glu_kernel='xla', bfloat16='none'
  )
  assert hf3.heads.confidence.max_error_bin == 32.0
  assert hf3.heads.confidence.pae.max_error_bin == 32.0

  mol1 = config_factory.make_model_config(
      model_name='mol1', flash_attention_implementation='xla', glu_kernel='xla', bfloat16='none'
  )
  assert mol1.evoformer.pair_channel == 448
  assert mol1.evoformer.pairmixer.num_layer == 8

  if2 = config_factory.make_model_config(
      model_name='intellifold2', flash_attention_implementation='xla', glu_kernel='xla', bfloat16='none'
  )
  assert if2.global_config.model == 'intellifold2'


# ---------------------------------------------------------------------------
# 5. Adversarial numerical & structural invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('n_real', [1, 15, 31, 32, 33, 129])
def test_padded_key_window_handles_arbitrary_atom_counts(n_real):
  q_size, k_size = 32, 128
  n_sub = (n_real + q_size - 1) // q_size
  n_pad = n_sub * q_size
  flat = np.arange(n_pad, dtype=np.int32)
  mask = flat < n_real
  batch = {
      'token_atoms_to_queries:gather_idxs': flat.reshape(n_sub, q_size),
      'token_atoms_to_queries:gather_mask': mask.reshape(n_sub, q_size),
      'queries_to_keys:gather_idxs': np.zeros((n_sub, k_size), np.int32),
      'queries_to_keys:gather_mask': np.zeros((n_sub, k_size), bool),
      'tokens_to_queries:gather_idxs': (flat // 4).reshape(n_sub, q_size),
      'tokens_to_queries:gather_mask': mask.reshape(n_sub, q_size),
      'tokens_to_keys:gather_idxs': np.zeros((n_sub, k_size), np.int32),
      'tokens_to_keys:gather_mask': np.zeros((n_sub, k_size), bool),
  }
  out = model_features._padded_key_window(batch)
  k_idxs = np.asarray(out['queries_to_keys:gather_idxs'])
  k_mask = np.asarray(out['queries_to_keys:gather_mask']).astype(bool)
  assert k_idxs.shape == (n_sub, k_size)
  assert k_mask.shape == (n_sub, k_size)
  if k_mask.any():
    assert (k_idxs[k_mask] >= 0).all()
    assert (k_idxs[k_mask] < n_real).all()


def test_confidence_metrics_monomer_dimer_and_frameless_edge_cases():
  # Monomer: Protenix ipTM must be 0.0 (not NaN) and pTM in [0, 1].
  tm_mono = np.full((1, 6, 6), 0.75, dtype=np.float32)
  frames_mono = np.ones((6,), dtype=bool)
  asym_mono = np.ones((6,), dtype=np.int32)
  ptm, iptm = confidences.protenix_ptm_iptm(tm_mono, frames_mono, asym_mono)
  np.testing.assert_allclose(ptm, [0.75], atol=1e-5)
  np.testing.assert_allclose(iptm, [0.0], atol=1e-5)

  # Dimer with frameless second chain: Protenix ipTM uses framed rows over other chain.
  tm_dimer = np.full((1, 6, 6), 0.6, dtype=np.float32)
  frames_dimer = np.array([True, True, True, False, False, False])
  asym_dimer = np.array([1, 1, 1, 2, 2, 2], dtype=np.int32)
  ptm_d, iptm_d = confidences.protenix_ptm_iptm(tm_dimer, frames_dimer, asym_dimer)
  assert np.isfinite(ptm_d).all() and np.isfinite(iptm_d).all()
  np.testing.assert_allclose(iptm_d, [0.6], atol=1e-5)

  # Chai ipTM on 2-chain complex returns finite score in [0, 1].
  chai_val = confidences.chai_iptm(tm_dimer, frames_dimer, asym_dimer)
  assert np.isfinite(chai_val).all()
  np.testing.assert_allclose(chai_val, [0.6], atol=1e-5)
