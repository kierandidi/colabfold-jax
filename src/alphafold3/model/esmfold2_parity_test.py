"""CPU parity regression tests for ESMFold2 / ESMFold2.1-Fast / LM-tier."""
import json
import math
from types import SimpleNamespace
from unittest import mock

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alphafold3.common import folding_input
from alphafold3.constants import chemical_components, esmfold2_ref_pos
from alphafold3.data import featurisation
from alphafold3.model import features, model, model_config, model_registry
from alphafold3.model.pipeline import model_features
from alphafold3.structure import chemical_components as scc
from converters import esmfold2 as esmfold2_conv


def _featurise_esmfold2(fold_input, model_name='esmfold2_1_fast'):
  spec = model_registry.get(model_name)
  ccd = chemical_components.Ccd()
  kw = model_registry.featurise_kwargs(spec)
  batch = featurisation.featurise_input(
      fold_input=fold_input, ccd=ccd, buckets=(64,), **kw
  )[0]
  return model_features.apply(
      batch,
      spec,
      has_msa=False,
      fold_input=fold_input,
      refeaturise=lambda **extra: featurisation.featurise_input(
          fold_input=fold_input, ccd=ccd, buckets=(64,), **{**kw, **extra}
      ),
  )


def test_esmfold2_default_trunk_passes_match_stock_num_loops_plus_one():
  """Biohub ESMFold2 runs num_loops=20 (21 passes); Synthyra LM-tier runs num_loops=3 (4 passes)."""
  for name in model_config.ESMFOLD2_SSM_RECYCLE:
    spec = model_registry.get(name)
    assert spec.default_num_recycles == 20, name
    assert model.num_trunk_passes(spec.default_num_recycles, spec.family) == 21
  for name in model_config.ESMFOLD2_EXPERIMENTAL:
    spec = model_registry.get(name)
    assert spec.default_num_recycles == 3, name
    assert model.num_trunk_passes(spec.default_num_recycles, spec.family) == 4


def test_check_release_config_validates_num_loops_and_steps(tmp_path):
  """check_release_config must catch num_loops and steps drift against each release family."""
  base_21 = {
      'num_loops': 20,
      'structure_head': {
          'inference_num_steps': 68,
          'gamma_0': 0.8,
          'gamma_min': 1.0,
          'noise_scale': 1.003,
          'step_scale': 1.5,
          'inference_s_min': 0.0004,
          'inference_s_max': 160.0,
          'inference_p': 7.0,
      },
  }
  (tmp_path / 'config.json').write_text(json.dumps(base_21))
  esmfold2_conv.check_release_config(str(tmp_path), 'esmfold2_1_fast')

  # A release config whose num_loops disagrees with 2.1's registry must fail.
  (tmp_path / 'config.json').write_text(json.dumps({**base_21, 'num_loops': 24}))
  with pytest.raises(ValueError, match='num_loops'):
    esmfold2_conv.check_release_config(str(tmp_path), 'esmfold2_1_fast')

  # Biohub 2.0 config.json carries training num_loops=3 and inference_num_steps=14.
  base_20 = {
      'num_loops': 3,
      'structure_head': {**base_21['structure_head'], 'inference_num_steps': 14},
  }
  (tmp_path / 'config.json').write_text(json.dumps(base_20))
  esmfold2_conv.check_release_config(str(tmp_path), 'esmfold2_fast')

  # Synthyra's 600M config.json carries num_loops=3 and inference_num_steps=15.
  syn_cfg = {
      'num_loops': 3,
      'structure_head': {
          'inference_num_steps': 15,
          'gamma_0': 0.605,
          'gamma_min': 1.107,
          'noise_scale': 0.901,
          'step_scale': 1.638,
          'inference_s_min': 0.0004,
          'inference_s_max': 160.0,
          'inference_p': 8.0,
      },
  }
  (tmp_path / 'config.json').write_text(json.dumps(syn_cfg))
  esmfold2_conv.check_release_config(str(tmp_path), 'esmfold2_lm600m')

  (tmp_path / 'config.json').write_text(json.dumps({**syn_cfg, 'num_loops': 20}))
  with pytest.raises(ValueError, match='num_loops'):
    esmfold2_conv.check_release_config(str(tmp_path), 'esmfold2_lm600m')


def _embed_stage_pair_pre_coda(monkeypatch, model_name, seed, num_res=16, c=64,
                               injected=None):
  cfg = model.Model.Config(num_recycles=20)
  cfg.evoformer.pair_channel = c
  cfg.evoformer.seq_channel = c
  cfg.global_config.model = model_name
  target = jnp.zeros((num_res, c), dtype=jnp.float32)
  monkeypatch.setattr(
      model, 'create_target_feat_embedding', mock.Mock(return_value=target)
  )
  batch_dict = {'num_res': num_res}
  if injected is not None:
    batch_dict['inject/pair_state0'] = injected
  monkeypatch.setattr(
      model.feat_batch.Batch,
      'from_data_dict',
      staticmethod(lambda d: SimpleNamespace(num_res=d['num_res'])),
  )

  def fn(b):
    m = model.Model(cfg)
    return m(b, stage='embed')

  transformed = hk.transform(fn)
  params = transformed.init(jax.random.PRNGKey(0), batch_dict)
  emb, _ = transformed.apply(params, jax.random.PRNGKey(seed), batch_dict)
  return np.asarray(emb['pair_pre_coda'])


def test_parcae_pair_pre_coda_uses_trunc_normal_while_experimental_zeros(monkeypatch):
  """Parcae ESMFold2 models draw trunc_normal(std=sqrt(2/(5C)), +-3*std); experimental zeros."""
  c = 64
  std = math.sqrt(2.0 / (5.0 * c))
  z1 = _embed_stage_pair_pre_coda(monkeypatch, 'esmfold2_1_fast', seed=1, num_res=24, c=c)
  z2 = _embed_stage_pair_pre_coda(monkeypatch, 'esmfold2_1_fast', seed=2, num_res=24, c=c)

  assert z1.shape == (24, 24, c)
  assert np.max(np.abs(z1)) > 0.0
  assert np.max(np.abs(z1)) <= 3.0 * std + 1e-6
  # Truncated N(0, std^2) on [-3*std, 3*std] has std ~ 0.9866 * std.
  assert abs(float(np.std(z1)) - 0.9866 * std) < 0.05 * std
  assert abs(float(np.mean(z1))) < 0.05 * std
  assert not np.allclose(z1, z2)

  # Injection still takes precedence when supplied.
  fixed = np.full((24, 24, c), 0.123, dtype=np.float32)
  z_inj = _embed_stage_pair_pre_coda(
      monkeypatch, 'esmfold2_1_fast', seed=1, num_res=24, c=c, injected=fixed
  )
  np.testing.assert_allclose(z_inj, fixed)

  # Non-Parcae experimental models zero-initialise z (experimental.py:1077).
  z_exp = _embed_stage_pair_pre_coda(monkeypatch, 'esmfold2_lm600m', seed=1, num_res=16, c=c)
  np.testing.assert_array_equal(z_exp, np.zeros((16, 16, c), dtype=np.float32))


def test_parcae_pair_pre_coda_staged_matches_fused(monkeypatch):
  """Staged (embed -> trunk) must draw the exact same pair_pre_coda and RNG key as fused."""
  c = 32
  num_res = 8
  cfg = model.Model.Config(num_recycles=1)
  cfg.evoformer.pair_channel = c
  cfg.evoformer.seq_channel = c
  cfg.global_config.model = 'esmfold2_1_fast'
  target = jnp.zeros((num_res, c), dtype=jnp.float32)
  monkeypatch.setattr(
      model, 'create_target_feat_embedding', mock.Mock(return_value=target)
  )
  monkeypatch.setattr(
      model.feat_batch.Batch,
      'from_data_dict',
      staticmethod(lambda d: SimpleNamespace(num_res=d['num_res'])),
  )

  # Stub Evoformer and DistogramHead to record the exact incoming pair_pre_coda and subkey.
  class _StubEvoformer:
    def __init__(self, config, global_config, *args, **kwargs):
      self.config = config
      self.global_config = global_config

    def __call__(self, batch, prev, target_feat, key, use_dropout=False):
      noise = jax.random.normal(key, prev['pair_pre_coda'].shape) * 0.01
      out_pre = prev['pair_pre_coda'] + noise
      return {
          'pair': out_pre,
          'pair_pre_coda': out_pre,
          'single': prev['single'],
          'target_feat': target_feat,
      }

  class _StubDistogram:
    def __init__(self, *args, **kwargs):
      pass

    def __call__(self, batch, embeddings, return_distogram=False):
      return {'contact_probs': jnp.zeros((num_res, num_res), dtype=jnp.float32)}

  monkeypatch.setattr(model.evoformer_network, 'Evoformer', _StubEvoformer)
  monkeypatch.setattr(model.distogram_head, 'DistogramHead', _StubDistogram)

  batch_dict = {'num_res': num_res}

  def run_embed(b, k):
    return model.Model(cfg)(b, key=k, stage='embed')

  def run_trunk(b, k, carry):
    return model.Model(cfg)(b, key=k, stage='trunk', recycle_carry=carry)

  def run_direct(b, k):
    return model.Model(cfg)(b, key=k, stage='trunk')

  k_init = jax.random.PRNGKey(42)
  t_embed = hk.transform(run_embed)
  t_trunk = hk.transform(run_trunk)
  t_direct = hk.transform(run_direct)
  p_embed = t_embed.init(jax.random.PRNGKey(0), batch_dict, k_init)
  emb0, key0 = t_embed.apply(p_embed, jax.random.PRNGKey(0), batch_dict, k_init)
  p_trunk = t_trunk.init(jax.random.PRNGKey(0), batch_dict, key0, emb0)
  emb1_staged, key1_staged, _ = t_trunk.apply(
      p_trunk, jax.random.PRNGKey(0), batch_dict, key0, emb0
  )

  p_direct = t_direct.init(jax.random.PRNGKey(0), batch_dict, k_init)
  emb1_direct, key1_direct, _ = t_direct.apply(
      p_direct, jax.random.PRNGKey(0), batch_dict, k_init
  )

  np.testing.assert_allclose(
      np.asarray(emb1_staged['pair_pre_coda']),
      np.asarray(emb1_direct['pair_pre_coda']),
      atol=1e-6,
  )
  np.testing.assert_array_equal(np.asarray(key1_staged), np.asarray(key1_direct))


def test_esmfold2_ref_pos_unaugmented_for_ions_ligands_and_ptms(monkeypatch):
  """ESMFold2 uses unaugmented conformers (no random rotation/translation)."""
  spec = model_registry.get('esmfold2_1_fast')
  assert model_registry.featurise_kwargs(spec)['augment_ref_pos'] is False
  assert model_registry.featurise_kwargs(model_registry.get('alphafold3'))['augment_ref_pos'] is True

  # random_augmentation must never be called when featurising for ESMFold2.
  aug_calls = []
  orig_aug = features.random_augmentation

  def _spy_aug(*args, **kwargs):
    aug_calls.append(True)
    return orig_aug(*args, **kwargs)

  monkeypatch.setattr(features, 'random_augmentation', _spy_aug)

  # Single-atom ion MG must stay at [0, 0, 0] across seeds.
  for seed in (1, 7):
    fi_mg = folding_input.Input(
        name='lig_mg',
        rng_seeds=[seed],
        chains=[
            folding_input.ProteinChain(
                id='A', sequence='ACDEFGHIKLMN', ptms=[],
                unpaired_msa='', paired_msa='', templates=[]
            ),
            folding_input.Ligand(id='B', ccd_ids=['MG']),
        ],
    )
    b = _featurise_esmfold2(fi_mg)
    mask = np.asarray(b['ref_mask']) > 0
    is_lig = np.asarray(b['is_ligand']) > 0
    mg_pos = np.asarray(b['ref_pos'])[is_lig][mask[is_lig]]
    assert mg_pos.shape == (1, 3)
    np.testing.assert_allclose(mg_pos, np.zeros((1, 3), dtype=np.float32), atol=1e-6)

  # Multi-atom ligand ATP and PTM SEP must skip random_augmentation.
  ccd = chemical_components.Ccd()
  ref_sep, _, _ = features.get_reference(
      res_name='SEP',
      chemical_components_data=scc.ChemicalComponentsData(ccd),
      ccd=ccd,
      random_state=np.random.RandomState(1),
      ref_max_modified_date=None,
      conformer_max_iterations=None,
      augment_ref_pos=False,
  )
  assert len(ref_sep) > 0

  fi_atp = folding_input.Input(
      name='lig_atp',
      rng_seeds=[1],
      chains=[
          folding_input.ProteinChain(
              id='A', sequence='ACDEFGHIKLMN', ptms=[],
              unpaired_msa='', paired_msa='', templates=[]
          ),
          folding_input.Ligand(id='B', ccd_ids=['ATP']),
      ],
  )
  b_atp = _featurise_esmfold2(fi_atp)
  mask = np.asarray(b_atp['ref_mask']) > 0
  is_lig = np.asarray(b_atp['is_ligand']) > 0
  atp_pos = np.asarray(b_atp['ref_pos'])[is_lig][mask[is_lig]]
  assert atp_pos.shape[0] == 31
  assert aug_calls == []


def test_esmfold2_unknown_nucleotide_ref_pos_zeroed():
  """Unknown RNA/DNA nucleotides (N/DN) have zero ref_pos; unknown protein X keeps REF_POS['UNK']."""
  for kind, seq in (
      ('rna', 'ACGUNNNNACGU'),
      ('dna', 'ACGTNNNNACGT'),
  ):
    chain = (
        folding_input.RnaChain(id='A', sequence=seq, modifications=[], unpaired_msa='')
        if kind == 'rna'
        else folding_input.DnaChain(id='A', sequence=seq, modifications=[])
    )
    fi = folding_input.Input(name=f'unk_{kind}', rng_seeds=[1], chains=[chain])
    b = _featurise_esmfold2(fi)
    pos = np.asarray(b['ref_pos'])
    mask = np.asarray(b['ref_mask']) > 0
    # Tokens 4..7 are the unknown N residues.
    unk_pos = pos[4:8][mask[4:8]]
    assert unk_pos.shape[0] > 0
    np.testing.assert_array_equal(unk_pos, np.zeros_like(unk_pos))
    # Standard nucleotides 0..3 remain non-zero from esmfold2_ref_pos.
    std_pos = pos[0:4][mask[0:4]]
    assert np.max(np.abs(std_pos)) > 1.0

  # Unknown protein X keeps REF_POS['UNK'] (non-zero internal backbone + CB coordinates).
  fi_prot = folding_input.Input(
      name='unk_prot',
      rng_seeds=[1],
      chains=[
          folding_input.ProteinChain(
              id='A', sequence='ACDEXXXXACDE', ptms=[],
              unpaired_msa='', paired_msa='', templates=[]
          )
      ],
  )
  b_prot = _featurise_esmfold2(fi_prot)
  pos = np.asarray(b_prot['ref_pos'])
  mask = np.asarray(b_prot['ref_mask']) > 0
  unk_prot_pos = pos[4:8][mask[4:8]]
  expected_max = max(
      abs(x)
      for name in ('N', 'CA', 'C', 'O', 'CB')
      for x in esmfold2_ref_pos.REF_POS['UNK'][name]
  )
  assert np.max(np.abs(unk_prot_pos)) == pytest.approx(expected_max, abs=1e-5)


def test_esmfold2_prefetch_replays_unaugmented_draws(monkeypatch):
  """With augment_ref_pos off the serial loop draws no rotation, so the prefetch must not either.

  Otherwise every conformer after the first is embedded under a seed nobody asks for and each
  ligand is embedded twice. The seeds the loop requests must all have been prefetched.
  """
  from alphafold3.data.tools import rdkit_utils

  prefetched, requested = [], []
  real_conformer = rdkit_utils.get_random_conformer

  def record_prefetch(jobs, max_workers):
    prefetched.extend(seed for _, seed, _, _ in jobs)

  def record_request(mol, random_seed, max_iterations, logging_name):
    requested.append(random_seed)
    return real_conformer(mol=mol, random_seed=random_seed,
                          max_iterations=max_iterations, logging_name=logging_name)

  monkeypatch.setattr(rdkit_utils, 'prefetch_conformers', record_prefetch)
  monkeypatch.setattr(rdkit_utils, 'get_random_conformer', record_request)
  fi = folding_input.Input(
      name='prefetch',
      rng_seeds=[3],
      chains=[
          folding_input.ProteinChain(
              id='A', sequence='ACDG', ptms=[],
              unpaired_msa='', paired_msa='', templates=[]
          ),
          folding_input.Ligand(id='B', ccd_ids=['ATP']),
          folding_input.Ligand(id='C', ccd_ids=['GOL']),
      ],
  )
  _featurise_esmfold2(fi)
  assert len(requested) > 1
  assert set(requested) <= set(prefetched), (requested, prefetched)
