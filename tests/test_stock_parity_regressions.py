"""Parameterized stock-parity regression tests across all ported model families."""

from __future__ import annotations

import json
import math
import types
from unittest import mock

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alphafold3.af2 import features as af2_features
from alphafold3.af2.model import modules as af2_modules
from alphafold3.af2.model import msa as af2_msa
from alphafold3.af2.runner import AF2Runner
from alphafold3.common import folding_input as fi
from alphafold3.constants import decoded_ccd
from alphafold3.constants import mmcif_names
from alphafold3.data import featurisation
from alphafold3.data import msa as msa_module
from alphafold3.model import confidences
from alphafold3.model import feat_batch
from alphafold3.model import model as af3_model
from alphafold3.model import model_config
from alphafold3.model import model_registry
from alphafold3.model import params as af3_params
from alphafold3.model.components.utils import remove_invalidly_typed_feats
from alphafold3.model.network import bioemu2_steering as be2_net_steer
from alphafold3.model.network import confidence_head
from alphafold3.model.network import evoformer
from alphafold3.model.network import featurization as net_feat
from alphafold3.model.network import template_modules
from alphafold3.model.pipeline import bioemu2_features as be2_feat
from alphafold3.model.pipeline import bioemu2_steering as be2_pipe_steer
from alphafold3.model.pipeline import chiral_features
from alphafold3.model.pipeline import model_features
from alphafold3.model.pipeline import template_policy
from converters import openfold3 as of3_conv
from converters import protenix2 as px2_conv
from converters import rfd4p as rfd4p_conv
from converters import rosettafold3 as rf3_conv

_CCD = decoded_ccd.get_ccd()


def _featurise(job: dict, model_name: str, *, buckets=(64,), seed: int = 1) -> dict:
  spec = model_registry.get(model_name)
  payload = {'dialect': 'alphafold3', 'version': 1, **job}
  inp = model_features.prepare_input(fi.Input.from_json(json.dumps(payload)), spec)

  def _raw():
    return featurisation.featurise_input(
        fold_input=inp, ccd=_CCD, buckets=buckets, **model_registry.featurise_kwargs(spec)
    )

  return model_features.apply(
      _raw()[0],
      spec,
      fold_input=inp,
      has_msa=model_features.input_has_msa(inp),
      seed=seed,
      refeaturise=_raw,
  )


def _protein_template_cif(residues: list[tuple[str, list[tuple[str, tuple[float, float, float]]]]],
                          *, date: str = '2020-01-01') -> str:
  lines = [
      'data_tpl',
      '#',
      '_entry.id tpl',
      f'_pdbx_audit_revision_history.revision_date {date}',
      '#',
      'loop_',
      '_entity.id',
      '_entity.type',
      '1 polymer',
      '#',
      'loop_',
      '_entity_poly.entity_id',
      '_entity_poly.type',
      '_entity_poly.pdbx_strand_id',
      '1 polypeptide(L) A',
      '#',
      'loop_',
      '_entity_poly_seq.entity_id',
      '_entity_poly_seq.num',
      '_entity_poly_seq.mon_id',
      '_entity_poly_seq.hetero',
  ]
  for idx, (comp, _) in enumerate(residues, start=1):
    lines.append(f'1 {idx} {comp} n')
  lines.extend([
      '#',
      'loop_',
      '_struct_asym.id',
      '_struct_asym.entity_id',
      'A 1',
      '#',
      'loop_',
      '_atom_site.group_PDB',
      '_atom_site.id',
      '_atom_site.type_symbol',
      '_atom_site.label_atom_id',
      '_atom_site.label_alt_id',
      '_atom_site.label_comp_id',
      '_atom_site.label_asym_id',
      '_atom_site.label_entity_id',
      '_atom_site.label_seq_id',
      '_atom_site.pdbx_PDB_ins_code',
      '_atom_site.Cartn_x',
      '_atom_site.Cartn_y',
      '_atom_site.Cartn_z',
      '_atom_site.occupancy',
      '_atom_site.B_iso_or_equiv',
      '_atom_site.auth_seq_id',
      '_atom_site.auth_comp_id',
      '_atom_site.auth_asym_id',
      '_atom_site.auth_atom_id',
      '_atom_site.pdbx_PDB_model_num',
  ])
  atom_id = 1
  for seq_id, (comp, atoms) in enumerate(residues, start=1):
    group = 'HETATM' if comp in ('MSE', 'SEP') else 'ATOM'
    for name, (x, y, z) in atoms:
      elem = 'SE' if name == 'SE' else name[0]
      lines.append(
          f'{group} {atom_id} {elem} {name} . {comp} A 1 {seq_id} ? '
          f'{x:.3f} {y:.3f} {z:.3f} 1.00 10.00 {seq_id} {comp} A {name} 1'
      )
      atom_id += 1
  lines.append('#')
  return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------------------
# 1. RFD4-Proteina & Protenix2 converters
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'recycle_cfg,feats_cond,expected_dim',
    [
        (None, ['time_emb_bb_ca'], 0),
        ({'enabled': False}, ['recycle_remaining'], 0),
        ({'enabled': True, 'grad': 'last2', 'conditioning_dim': 2}, ['time_emb_bb_ca'], 0),
        ({'enabled': True, 'grad': 'last'}, ['time_emb_bb_ca', 'recycle_remaining'], 1),
        ({'enabled': True, 'grad': 'last2'}, ['recycle_remaining'], 2),
        ({'enabled': True, 'grad': 'all', 'training_max_recycles': 4}, ['recycle_remaining'], 4),
        ({'enabled': True, 'conditioning_dim': 3}, ['recycle_remaining'], 3),
    ],
)
def test_rfd4p_manifest_modes_and_recycle_dim(recycle_cfg, feats_cond, expected_dim):
  cfg = {
      'nn': {
          'token_dim': 64,
          'nheads': 4,
          'nlayers': 2,
          'pair_repr_dim': 32,
          'dim_cond': 16,
          'update_pair_repr': True,
          'use_tri_mult': True,
          'feats_cond_seq': feats_cond,
          'recycle': recycle_cfg,
      },
      'autoencoder_config': {
          'nn_ae': {
              'decoder': {
                  'token_dim': 32,
                  'nheads': 4,
                  'nlayers': 1,
                  'pair_repr_dim': 0,
                  'dim_cond': 16,
              },
          },
      },
  }
  tree = {
      'nn.transformer_layers.0.mhba.mha.to_bias': {'weight': np.zeros((4, 32))},
      'nn.transformer_layers.1.mhba.mha.to_bias': {'weight': np.zeros((4, 32))},
      'nn.pair_update_layers.0.linear_a_p': {'weight': np.zeros((32, 32)), 'bias': np.zeros((32,))},
  }
  manifest = rfd4p_conv.build_manifest(cfg, tree)
  meta = manifest['meta']
  modes = manifest['trunk']['modes']
  assert modes['norm'] == 'layernorm'
  assert modes['pair_write'] == 'sum'
  assert modes['tri_mult_bias'] is True
  assert modes['attn_pair_bias'] is True
  assert modes['output_parameterization'] == {'bb_ca': 'v', 'local_latents': 'v'}
  assert modes['recycle_conditioning_dim'] == expected_dim
  assert meta['recycle_cond_dim'] == expected_dim
  assert manifest['autoencoder']['decoder']['modes']['abs_coors'] is True
  assert meta['abs_coors'] is True


@pytest.mark.parametrize(
    'bad_recycle,match',
    [
        ({'enabled': True, 'conditioning_dim': -1}, 'conditioning_dim'),
        ({'enabled': True, 'conditioning_dim': 0}, 'conditioning_dim'),
        ({'enabled': True, 'conditioning_dim': True}, 'conditioning_dim'),
        ({'enabled': True, 'grad': 'bad', 'conditioning_dim': 3}, 'recycle.grad'),
        ({'enabled': True, 'grad': 'all', 'training_max_recycles': 0, 'conditioning_dim': 3}, 'training_max_recycles'),
        ({'enabled': True, 'grad': 'last', 'training_max_recycles': 0, 'conditioning_dim': 3}, 'training_max_recycles'),
        ({'enabled': True, 'grad': 'last2', 'training_max_recycles': 0, 'conditioning_dim': 3}, 'training_max_recycles'),
        ({'enabled': True, 'grad': 'all'}, 'training_max_recycles'),
    ],
)
def test_rfd4p_rejects_invalid_recycle_config(bad_recycle, match):
  cfg = {
      'nn': {
          'token_dim': 16,
          'nheads': 4,
          'nlayers': 1,
          'pair_repr_dim': 8,
          'dim_cond': 8,
          'feats_cond_seq': ['recycle_remaining'],
          'recycle': bad_recycle,
      }
  }
  with pytest.raises(ValueError, match=match):
    rfd4p_conv.build_manifest(cfg)
  with pytest.raises(ValueError, match=match):
    rfd4p_conv.validate_shapes({}, cfg)


@pytest.mark.parametrize(
    'bad_param',
    [
        'x_1',
        None,
        {'bb_ca': None, 'local_latents': 'v'},
        {'bb_ca': 'eps', 'local_latents': 'v'},
    ],
)
def test_rfd4p_rejects_invalid_output_parameterization(bad_param):
  cfg = {
      'nn': {
          'token_dim': 16,
          'nheads': 4,
          'nlayers': 1,
          'pair_repr_dim': 8,
          'dim_cond': 8,
          'output_parameterization': bad_param,
      }
  }
  with pytest.raises(ValueError, match='output_parameterization'):
    rfd4p_conv.build_manifest(cfg)
  with pytest.raises(ValueError, match='output_parameterization'):
    rfd4p_conv.validate_shapes({}, cfg)


@pytest.mark.parametrize('tpre', ['nn.transformer_layers.0.transition.transition', 'nn.transformer_layers.0.transition'])
def test_rfd4p_validate_shapes_checks_pair_cond_and_swiglu_transitions(tpre):
  cfg = {
      'nn': {
          'token_dim': 768,
          'nheads': 12,
          'nlayers': 1,
          'pair_repr_dim': 256,
          'dim_cond': 256,
          't_emb_dim': 256,
          'feats_pair_cond': ['time_emb_bb_ca', 'time_emb_local_latents'],
      }
  }
  good_tree = {
      'nn.pair_repr_builder.cond_factory.linear_out': {'weight': np.zeros((256, 512), np.float32)},
      'nn.transformer_layers.0.mhba.mha.to_bias': {'weight': np.zeros((12, 256), np.float32)},
      f'{tpre}.swish_linear.0': {'weight': np.zeros((6144, 768), np.float32)},
      f'{tpre}.linear_out': {'weight': np.zeros((768, 3072), np.float32)},
  }
  rfd4p_conv.validate_shapes(good_tree, cfg)

  bad_pair_cond = {
      'nn.pair_repr_builder.cond_factory.linear_out': {'weight': np.zeros((256, 511), np.float32)},
  }
  with pytest.raises(ValueError, match='cond_factory'):
    rfd4p_conv.validate_shapes(bad_pair_cond, cfg)

  bad_swiglu_inner = {
      f'{tpre}.swish_linear.0': {'weight': np.zeros((6144, 768), np.float32)},
      f'{tpre}.linear_out': {'weight': np.zeros((768, 3071), np.float32)},
  }
  with pytest.raises(ValueError, match='transition'):
    rfd4p_conv.validate_shapes(bad_swiglu_inner, cfg)


@pytest.mark.parametrize(
    'feats_pair_cond,good_in_dim,bad_in_dim',
    [
        (['na_ss_pair'], 2, 3),
        (['time_emb_bb_ca'], 256, 999),
    ],
)
def test_rfd4p_pair_cond_default_t_emb_and_na_ss_pair_width(feats_pair_cond, good_in_dim, bad_in_dim):
  # Omitted t_emb_dim defaults to 256 and na_ss_pair encodes [value, mask] in 2 channels.
  cfg = {
      'nn': {
          'token_dim': 16,
          'nheads': 4,
          'nlayers': 1,
          'pair_repr_dim': 8,
          'dim_cond': 8,
          'feats_pair_cond': feats_pair_cond,
      }
  }
  good_tree = {'nn.pair_repr_builder.cond_factory.linear_out': {'weight': np.zeros((8, good_in_dim), np.float32)}}
  rfd4p_conv.validate_shapes(good_tree, cfg)
  bad_tree = {'nn.pair_repr_builder.cond_factory.linear_out': {'weight': np.zeros((8, bad_in_dim), np.float32)}}
  with pytest.raises(ValueError, match='cond_factory'):
    rfd4p_conv.validate_shapes(bad_tree, cfg)


@pytest.mark.parametrize(
    'use_attn_pair_bias,tree',
    [
        (True, {'nn.init_repr_factory.linear_out': {'weight': np.zeros((16, 10), np.float32)}}),
        (True, {'nn.transformer_layers.0.mhba.adaln.to_beta': {'weight': np.zeros((16, 8), np.float32)}}),
        (
            None,
            {
                'nn.transformer_layers.0.mhba.adaln.to_beta': {'weight': np.zeros((16, 8), np.float32)},
                'nn.transformer_layers.1.mhba.mha.to_bias': {'weight': np.zeros((4, 8), np.float32)},
            },
        ),
        (None, {'nn.transformer_layers.1.mhba.mha.to_bias': {'weight': np.zeros((4, 8), np.float32)}}),
    ],
)
def test_rfd4p_attn_pair_bias_checks_all_configured_layers(use_attn_pair_bias, tree):
  # Every configured layer index must agree on to_bias.weight presence regardless of which other keys exist.
  nn_cfg = {
      'token_dim': 16,
      'nheads': 4,
      'nlayers': 2,
      'pair_repr_dim': 8,
      'dim_cond': 8,
  }
  if use_attn_pair_bias is not None:
    nn_cfg['use_attn_pair_bias'] = use_attn_pair_bias
  cfg = {'nn': nn_cfg}
  with pytest.raises(ValueError, match='to_bias'):
    rfd4p_conv.validate_shapes(tree, cfg)
  with pytest.raises(ValueError, match='to_bias'):
    rfd4p_conv.build_manifest(cfg, tree)


@pytest.mark.parametrize('explicit_tri_bias', [None, False])
def test_rfd4p_rejects_inconsistent_to_bias_and_stray_tri_mult_bias(explicit_tri_bias):
  nn_cfg = {
      'token_dim': 16,
      'nheads': 4,
      'nlayers': 2,
      'pair_repr_dim': 8,
      'dim_cond': 8,
      'update_pair_repr': True,
      'use_tri_mult': True,
      'tri_mult_c': 8,
  }
  if explicit_tri_bias is not None:
    nn_cfg['tri_mult_bias'] = explicit_tri_bias
  cfg = {'nn': nn_cfg}

  missing_layer0_bias = {
      'nn.transformer_layers.0.mhba.mha.to_qkv': {'weight': np.zeros((48, 16), np.float32)},
      'nn.transformer_layers.1.mhba.mha.to_qkv': {'weight': np.zeros((48, 16), np.float32)},
      'nn.transformer_layers.1.mhba.mha.to_bias': {'weight': np.zeros((4, 8), np.float32)},
  }
  with pytest.raises(ValueError, match='to_bias'):
    rfd4p_conv.validate_shapes(missing_layer0_bias, cfg)
  with pytest.raises(ValueError, match='to_bias'):
    rfd4p_conv.build_manifest(cfg, missing_layer0_bias)

  stray_tri_bias = {
      'nn.pair_update_layers.0.tri_mult_out.linear_a_p': {
          'weight': np.zeros((8, 8), np.float32),
          'bias': np.zeros((8,), np.float32),
      },
      'nn.pair_update_layers.0.tri_mult_out.linear_a_g': {'weight': np.zeros((8, 8), np.float32)},
      'nn.pair_update_layers.1.tri_mult_out.linear_a_p': {'weight': np.zeros((8, 8), np.float32)},
  }
  with pytest.raises(ValueError, match='tri_mult_bias'):
    rfd4p_conv.validate_shapes(stray_tri_bias, cfg)
  with pytest.raises(ValueError, match='tri_mult_bias'):
    rfd4p_conv.build_manifest(cfg, stray_tri_bias)


def test_protenix2_converter_delegates_to_protenix2_family():
  with mock.patch.object(px2_conv, '_convert_protenix', return_value='ok') as patched:
    assert px2_conv.convert_protenix2_weights('ckpt.pt', 'out_dir') == 'ok'
    patched.assert_called_once_with('ckpt.pt', 'out_dir', 'protenix2')


# ---------------------------------------------------------------------------
# 2. BioEmu-2 steering, geometry graph, and paired MSA validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('bad_tol', [-0.1, float('nan'), float('inf'), True, '1.0'])
def test_bioemu2_rejects_invalid_sigma_tolerance(tmp_path, bad_tol):
  with pytest.raises(ValueError, match='sigma_tolerance'):
    be2_pipe_steer.geometry_bounds((1.0, 2.0, 0.1), bad_tol)
  if not isinstance(bad_tol, float) or math.isfinite(bad_tol):
    cfg_path = tmp_path / 'pot.yaml'
    cfg_path.write_text(json.dumps({'potentials': [{
        '_target_': 'bioemu2.steering.potentials.BondLengthPotential',
        'parameters': {'guidance_interval': 1, 'guidance_weight': 0.05, 'resampling_weight': 0.1},
        'sigma_tolerance': bad_tol,
    }]}))
    with pytest.raises(ValueError, match='sigma_tolerance'):
      be2_net_steer.load_potentials(str(cfg_path))


@pytest.mark.parametrize('n_particles,group', [(5, 2), (7, 3), (4, 4)])
def test_bioemu2_grouped_softmax_and_resample_indivisible_particles(n_particles, group):
  logw = jnp.linspace(0.0, 1.0, n_particles)
  w = be2_net_steer.grouped_softmax(logw, group)
  assert w.shape == (n_particles,)
  assert jnp.all(jnp.isfinite(w))
  for start in range(0, n_particles, group):
    assert float(w[start:start + group].sum()) == pytest.approx(1.0, abs=1e-5)
  n_groups = (n_particles + group - 1) // group
  idx = be2_net_steer.systematic_resample(w, group, jnp.full((n_groups,), 0.5))
  assert idx.shape == (n_particles,)
  assert int(idx.min()) >= 0 and int(idx.max()) < n_particles


def test_bioemu2_graph_uses_model_residue_idx_and_paired_msa_validates_query():
  # Non-sequential authored residue_idx (10, 25) with contiguous model_residue_idx (0, 1).
  topo = {
      'names': np.array(['N', 'CA', 'C', 'O', 'N', 'CA', 'C', 'O']),
      'labels': np.array(['ALA'] * 8),
      'atom_asym': np.zeros(8, dtype=np.int32),
      'residue_idx': np.array([10, 10, 10, 10, 25, 25, 25, 25], dtype=np.int32),
      'model_residue_idx': np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32),
      'mol_type': np.zeros(8, dtype=np.int32),
      'residue_type': np.zeros(8, dtype=np.int32),
      'token_idx_at_atom': np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32),
      'bond_index': np.zeros((2, 0), dtype=np.int32),
  }
  g = be2_pipe_steer.Graph(topo, _CCD)
  assert (2, 4) in g.bonds

  c_a = fi.ProteinChain(id='A', sequence='ACDE', ptms=[], unpaired_msa='>q\nACDE\n', paired_msa='>q\nWWWW\n>h\nACDE\n')
  c_b = fi.ProteinChain(id='B', sequence='FGHI', ptms=[], unpaired_msa='>q\nFGHI\n', paired_msa='>q\nFGHI\n>h\nFGHI\n')
  with pytest.raises(ValueError, match='Paired MSA query'):
    be2_feat._msa_features(
        [0, 1],
        [(c_a, 'protein', 'ACDE'), (c_b, 'protein', 'FGHI')],
        {'residue_type': np.zeros(8, dtype=np.int32)},
        np.arange(8, dtype=np.int32),
        8,
    )


# ---------------------------------------------------------------------------
# 3. AlphaFold 2 template masking, design gradients, MSA clustering, and dedup
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'model_type,rm_ic,expected',
    [
        ('alphafold2_multimer_v3', None, True),
        ('alphafold2_multimer_v3', False, False),
        ('alphafold2_ptm', None, False),
    ],
)
def test_af2_multimer_interchain_template_mask_default(model_type, rm_ic, expected):
  runner = AF2Runner(model_type=model_type, use_templates=True, num_recycle=0, model_params=[{}])
  inputs = af2_features.blank_features(4, N=1, T=1)
  opt = {'alpha': 1.0, 'temp': 1.0, 'soft': 0.0, 'hard': 0.0, 'weights': {}}
  if rm_ic is not None:
    opt['template'] = {'rm_ic': rm_ic}
  inputs['opt'] = opt
  feat, _ = runner.features(runner.init_seq(4, mode='zeros'), inputs, jax.random.PRNGKey(0))
  assert bool(feat['mask_template_interchain']) is expected


def test_af2_zeros_init_preserves_gradients_and_x_keeps_21ch_target_feat():
  runner = AF2Runner(model_type='alphafold2_ptm', use_templates=False, num_recycle=0, model_params=[{}])
  inputs = af2_features.blank_features(4, N=1, T=1)
  inputs['opt'] = {'alpha': 1.0, 'temp': 1.0, 'soft': 0.0, 'hard': 0.0, 'weights': {}}

  def _loss(params):
    feat, _ = runner.features(params, inputs, jax.random.PRNGKey(0))
    return (
        jnp.sum(feat['msa_feat'] * jnp.arange(1, 50, dtype=jnp.float32))
        + jnp.sum(feat['target_feat'] * jnp.arange(1, 22, dtype=jnp.float32))
    )

  g_zero = jax.grad(_loss)(runner.init_seq(4, mode='zeros'))['seq']
  g_norm = jax.grad(_loss)(runner.init_seq(4, mode='normal', rng=np.random.default_rng(0)))['seq']
  assert float(jnp.max(jnp.abs(g_zero))) > 0.0
  np.testing.assert_allclose(g_zero, g_norm)

  x = np.zeros((1, 4, 20), np.float32)
  x[0, 0, 0] = x[0, 2, 7] = x[0, 3, 4] = 1.0
  inp_x = {**inputs, 'unk_mask': np.array([False, True, False, False])}
  feat_x, _ = runner.features({'seq': jnp.asarray(x)}, inp_x, jax.random.PRNGKey(0))
  assert feat_x['target_feat'].shape == (4, 21)
  assert float(feat_x['target_feat'][1, 20]) == 1.0


@pytest.mark.parametrize(
    'is_multimer,tied,exp_c0_a,exp_c1_n',
    [
        (False, False, 0.5, 0.0),
        (False, True, 0.5, 0.0),
        (True, False, 1.0 / 101.0, 0.0),
        (True, True, 1.0 / 51.0, 50.0 / 51.0),
    ],
)
def test_af2_nearest_neighbor_clusters_monomer_vs_multimer(is_multimer, tied, exp_c0_a, exp_c1_n):
  length = 100
  c0 = np.zeros(length, dtype=np.int32)
  c1 = np.zeros(length, dtype=np.int32) if tied else np.ones(length, dtype=np.int32)
  c1[0] = 1
  e0 = np.zeros(length, dtype=np.int32)
  e0[0] = 2
  batch = {
      'msa': jax.nn.one_hot(jnp.stack([c0, c1]), 23),
      'msa_mask': jnp.ones((2, length), dtype=jnp.float32),
      'extra_msa': jax.nn.one_hot(jnp.stack([e0]), 23),
      'extra_msa_mask': jnp.ones((1, length), dtype=jnp.float32),
      'deletion_matrix': jnp.zeros((2, length), dtype=jnp.float32),
      'extra_deletion_matrix': jnp.zeros((1, length), dtype=jnp.float32),
  }
  af2_msa.nearest_neighbor_clusters(batch, is_multimer=is_multimer)
  assert float(batch['cluster_profile'][0, 0, 0]) == pytest.approx(exp_c0_a, abs=1e-4)
  assert float(batch['cluster_profile'][1, 0, 2]) == pytest.approx(exp_c1_n, abs=1e-4)


def test_af2_from_af3_batch_deduplicates_homolog_rows():
  q = np.array([0, 1, 2, 3, 4], dtype=np.int32)
  h = np.array([0, 1, 2, 3, 0], dtype=np.int32)
  rows = np.stack([q, q, h, h, h], axis=0)
  fake_batch = types.SimpleNamespace(
      token_features=types.SimpleNamespace(
          aatype=q, mask=np.ones(5, dtype=np.float32), residue_index=np.arange(5, dtype=np.int32),
          asym_id=np.ones(5, dtype=np.int32), entity_id=np.ones(5, dtype=np.int32),
          sym_id=np.ones(5, dtype=np.int32), is_protein=np.ones(5, dtype=bool),
          is_rna=np.zeros(5, dtype=bool), is_dna=np.zeros(5, dtype=bool),
          is_ligand=np.zeros(5, dtype=bool), is_nonstandard_polymer_chain=np.zeros(5, dtype=bool),
      ),
      msa=types.SimpleNamespace(
          rows=rows,
          deletion_matrix=np.zeros_like(rows, dtype=np.float32),
          num_alignments=np.array(len(rows), dtype=np.int32),
      ),
      templates=None,
  )
  inp, _ = af2_features.from_af3_batch(fake_batch, num_seq=1, num_templates=0, use_msa=True)
  assert inp['msa_extra'].shape[0] == 1


# ---------------------------------------------------------------------------
# 4. Boltz-2 & IntelliFold-2 cyclic periods, templates, and unclipped deletions
# ---------------------------------------------------------------------------

def test_boltz2_cyclic_period_and_template_mapped_without_frame():
  job = {
      'name': 'b2_cyclic',
      'modelSeeds': [1],
      'sequences': [{'protein': {'id': 'A', 'sequence': 'ACDEF', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}}],
      'bondedAtomPairs': [[['A', 1, 'N'], ['A', 5, 'C']]],
  }
  batch = _featurise(job, 'boltz2')
  real = np.asarray(batch['seq_mask'], dtype=bool)
  assert set(np.asarray(batch['cyclic_period'])[real].tolist()) == {5}

  # Boltz2TemplateEmbedding._features separates mapped (aatype != 21) from valid backbone frame.
  def _run(aatype, pos, mask):
    emb = template_modules.Boltz2TemplateEmbedding(
        template_modules.TemplateEmbedding.Config(),
        global_config=af3_model.Model.Config().global_config,
    )
    return emb._features(aatype, pos, mask, jnp.ones((2, 2), jnp.float32))

  fn = hk.without_apply_rng(hk.transform(_run))
  aa = jnp.array([0, 21], dtype=jnp.int32)  # token 0 mapped ALA with no resolved atoms; token 1 unmapped GAP
  pos = jnp.zeros((2, 24, 3), dtype=jnp.float32)
  mask = jnp.zeros((2, 24), dtype=jnp.float32)
  out = fn.apply(fn.init(jax.random.PRNGKey(0), aa, pos, mask), aa, pos, mask)
  # One-hot restype_i starts at channel 43 (38 disto + 1 b_cb + 3 uvec + 1 b_fr): ALA -> idx 2, GAP -> idx 0.
  assert float(out[0, 0, 43 + 2]) == 1.0
  assert float(out[1, 1, 43 + 0]) == 1.0


def test_intellifold2_preserves_unclipped_int32_msa_deletions():
  long_del = 'A' + ('a' * 130) + 'CDE'
  job = {
      'name': 'if2_del',
      'modelSeeds': [1],
      'sequences': [{
          'protein': {
              'id': 'A',
              'sequence': 'ACDE',
              'unpairedMsa': f'>q\nACDE\n>h\n{long_del}\n',
              'pairedMsa': '',
              'templates': [],
          }
      }],
  }
  batch = _featurise(job, 'intellifold2')
  assert batch['deletion_matrix'].dtype == np.int32
  assert int(batch['deletion_matrix'].max()) == 130


# ---------------------------------------------------------------------------
# 5. RoseTTAFold3 / OpenFold3 / OpenBind0 chirality and target_feat DN columns
# ---------------------------------------------------------------------------

def test_rf3_smiles_chiral_centres_perceived_for_unspecified_tetrahedral():
  # Unspecified tetrahedral centre (2-butanol) perceived via 3D embed; planar benzene yields none.
  assert len(chiral_features._smiles_centres('CCC(C)O')) == 1
  assert len(chiral_features._smiles_centres('c1ccccc1')) == 0


@pytest.mark.parametrize('keep_dn,expected_rows', [(True, 449), (False, 447)])
def test_of3_rf3_target_feat_449_row_preservation(keep_dn, expected_rows):
  w = np.arange(449 * 4, dtype=np.float32).reshape(449, 4)
  reordered = of3_conv._reorder_target_feat_weights(w, keep_dn=keep_dn)
  assert reordered.shape == (expected_rows, 4)
  rf3_w = rf3_conv._rf3_target_feat(w)
  assert rf3_w.shape == (449, 4)
  for fam in ('openfold3', 'openbind0', 'rosettafold3'):
    assert fam in model_config.PROTENIX_DN_CLASS
    assert fam in model_config.TARGET_DN_CLASS
  assert not hasattr(af3_params, '_target_feat_project_absent')


# ---------------------------------------------------------------------------
# 6. Chai-1 & ESMFold2 clash thresholds, MSA features, and global confidence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'n_close,expected_clash',
    [(1, 0.0), (2, 1.0)],
)
def test_chai1_inclusive_clash_threshold(n_close, expected_clash):
  # Two 4-atom polymer chains: 2/4 == 0.5 clashes in Chai-1 (>=0.5) and not in HelixFold3 (>0.5).
  coords = np.zeros((8, 3), dtype=np.float32)
  coords[:4, 0] = np.arange(4) * 10.0
  coords[4:, 0] = np.arange(4) * 10.0
  coords[4 + n_close:, 2] = 5.0
  struc = types.SimpleNamespace(
      coords=coords,
      chain_id=np.array(['A'] * 4 + ['B'] * 4),
      chain_type=np.array([mmcif_names.PROTEIN_CHAIN] * 8),
  )
  assert confidences.has_clash_chai1(struc) == expected_clash
  assert confidences.has_clash_helixfold3(struc) == 0.0


def test_chai1_short_chain_alphabet_uint8_deletions_and_16_chain_pairing():
  job = {
      'name': 'chai_msa',
      'modelSeeds': [1],
      'sequences': [{
          'protein': {
              'id': 'A',
              'sequence': 'ACDE',
              'unpairedMsa': '>q\nACDE\n>h1\nA' + ('a' * 130) + 'CDF\n>h2\nBZOU\n',
              'pairedMsa': '',
              'templates': [],
          }
      }],
  }
  b = _featurise(job, 'chai1', buckets=None)
  real = b['seq_mask'].astype(bool)
  live = b['msa_mask'][:, real].any(-1)
  rows = b['msa'][live][:, real]
  dels = b['deletion_matrix'][live][:, real]
  assert rows.shape[0] == 3
  assert int(dels.max()) == 130
  assert rows[-1].tolist() == [20, 20, 20, 20]

  # 16 chains: pairing hash must stay collision-free beyond 15 chains.
  n_chains = 16
  msa_arr = jnp.zeros((2, n_chains), dtype=jnp.int32)
  msa_mask = jnp.ones((2, n_chains), dtype=jnp.bool_)
  msa_mask = msa_mask.at[1, 1:14].set(False).at[1, 15].set(False)
  msa_ns = types.SimpleNamespace(
      rows=msa_arr,
      mask=msa_mask,
      deletion_matrix=jnp.zeros((2, n_chains), dtype=jnp.int32),
      num_paired=2,
      source=None,
  )
  feats = net_feat.create_msa_feat(
      msa=msa_ns,
      chai1=True,
      asym_id=jnp.arange(1, n_chains + 1, dtype=jnp.int32),
  )
  # Column 0 is IsPairedMSA: chains 1 and 15 (indices 0 and 14) pair; chain 16 (index 15) stays unpaired.
  paired = np.asarray(feats[0, :, 0])
  assert paired[0] == 1.0 and paired[14] == 1.0 and paired[15] == 0.0


@pytest.mark.parametrize('model_name,expect_unclipped', [('esmfold2_lm600m', True), ('alphafold3', False)])
def test_esmfold2_unclipped_deletions_and_c1_prime_fallback_isolated(model_name, expect_unclipped):
  kw = model_registry.featurise_kwargs(model_registry.get(model_name))
  assert kw['clip_msa_deletions'] is (not expect_unclipped)
  assert kw['nucleic_c1_prime_fallback'] is expect_unclipped
  job = {
      'name': 'ef2_del',
      'modelSeeds': [1],
      'sequences': [
          {
              'protein': {
                  'id': 'A',
                  'sequence': 'ACDEF',
                  'unpairedMsa': '>q\nACDEF\n>h\nA' + ('a' * 130) + 'CDEF\n',
                  'pairedMsa': '',
                  'templates': [],
              }
          },
          {'rna': {'id': 'B', 'sequence': 'AN', 'unpairedMsa': ''}},
      ],
  }
  b = _featurise(job, model_name, buckets=None)
  assert int(b['deletion_matrix'].max()) == (130 if expect_unclipped else 127)
  # Token 6 is RNA 'N': ESMFold2 falls back to C1' while AF3 falls back to first valid atom (P).
  layout = b['token_atoms_layout'].item()
  pb = feat_batch.Batch.from_data_dict(remove_invalidly_typed_feats(b)).pseudo_beta_info
  pb_idx = int(np.asarray(pb.token_atoms_to_pseudo_beta.gather_idxs)[6])
  assert layout.atom_name.reshape(-1)[pb_idx] == ("C1'" if expect_unclipped else 'P')


@pytest.mark.parametrize(
    'model_name,exp_iptm,exp_rank_is_02_ptm',
    [
        ('chai1', 0.0, True),
        ('rosettafold3', 0.0, False),
        ('esmfold2_lm600m', 0.0, False),
    ],
)
def test_monomer_global_iptm_and_ranking_score(model_name, exp_iptm, exp_rank_is_02_ptm):
  job = {
      'name': 'mono_conf',
      'modelSeeds': [1],
      'sequences': [{'protein': {'id': 'A', 'sequence': 'ACDE', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}}],
  }
  raw = _featurise(job, model_name, buckets=None)
  pad = np.asarray(raw['seq_mask']).shape[0]
  atoms = np.asarray(raw['pred_dense_atom_mask']).shape
  pos = np.zeros((1, *atoms, 3), np.float32)
  pos[0, ..., 0] = np.arange(int(np.prod(atoms)), dtype=np.float32).reshape(atoms) * 5.0
  res = {
      'diffusion_samples': {'atom_positions': pos},
      'predicted_lddt': np.full((1, *atoms), 80.0, np.float32),
      'full_pae': np.full((1, pad, pad), 2.0, np.float32),
      'full_pde': np.full((1, pad, pad), 2.0, np.float32),
      'tmscore_adjusted_pae_global': np.full((1, pad, pad), 0.75, np.float32),
      'tmscore_adjusted_pae_interface': np.full((1, pad, pad), 0.75, np.float32),
      'tmscore_adjusted_pae_others': np.full((1, pad, pad), 0.75, np.float32),
      'distogram': {'contact_probs': np.zeros((pad, pad), np.float32)},
      '__identifier__': model_name.encode(),
  }
  with mock.patch.object(confidences, 'fraction_disordered', return_value=0.0):
    (out,) = af3_model.Model.get_inference_result(batch=raw, result=res, model_name=model_name)
  meta = out.metadata
  assert float(meta['iptm']) == pytest.approx(exp_iptm, abs=1e-6)
  expected_rank = 0.2 * float(meta['ptm']) if exp_rank_is_02_ptm else float(meta['ptm'])
  assert float(meta['ranking_score']) == pytest.approx(expected_rank, abs=1e-5)


@pytest.mark.parametrize(
    'model_name,mask_mode,exp_iptm',
    [
        ('chai1', 'valid', 0.75),
        ('chai1', 'chain_b_unframed', 0.75),
        ('chai1', 'all_unframed', 0.0),
        ('rosettafold3', 'valid', 0.75),
        ('esmfold2_lm600m', 'valid', 0.75),
        ('alphafold3', 'valid', 0.75),
    ],
)
def test_global_interface_empty_check_multichain_and_masked_frames(model_name, mask_mode, exp_iptm):
  job = {
      'name': 'dimer_conf',
      'modelSeeds': [1],
      'sequences': [
          {'protein': {'id': 'A', 'sequence': 'ACDE', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}},
          {'protein': {'id': 'B', 'sequence': 'FGHI', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}},
      ],
  }
  raw = _featurise(job, model_name, buckets=None)
  if mask_mode == 'chain_b_unframed':
    fm = np.asarray(raw['frames_mask']).copy()
    fm[4:] = 0
    raw['frames_mask'] = fm
  elif mask_mode == 'all_unframed':
    raw['frames_mask'] = np.zeros_like(raw['frames_mask'])
  pad = np.asarray(raw['seq_mask']).shape[0]
  atoms = np.asarray(raw['pred_dense_atom_mask']).shape
  pos = np.zeros((1, *atoms, 3), np.float32)
  pos[0, ..., 0] = np.arange(int(np.prod(atoms)), dtype=np.float32).reshape(atoms) * 5.0
  res = {
      'diffusion_samples': {'atom_positions': pos},
      'predicted_lddt': np.full((1, *atoms), 80.0, np.float32),
      'full_pae': np.full((1, pad, pad), 2.0, np.float32),
      'full_pde': np.full((1, pad, pad), 2.0, np.float32),
      'tmscore_adjusted_pae_global': np.full((1, pad, pad), 0.75, np.float32),
      'tmscore_adjusted_pae_interface': np.full((1, pad, pad), 0.75, np.float32),
      'tmscore_adjusted_pae_others': np.full((1, pad, pad), 0.75, np.float32),
      'distogram': {'contact_probs': np.zeros((pad, pad), np.float32)},
      '__identifier__': model_name.encode(),
  }
  with mock.patch.object(confidences, 'fraction_disordered', return_value=0.0):
    (out,) = af3_model.Model.get_inference_result(batch=raw, result=res, model_name=model_name)
  assert float(out.metadata['iptm']) == pytest.approx(exp_iptm, abs=1e-6)


# ---------------------------------------------------------------------------
# 7. Protenix v1/v2 & Mol-1 featurization, MSA, conformer, and template policy
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('model_name', ['protenix1', 'protenix2', 'mol1'])
def test_protenix_rna_dedup_unknown_chains_free_residues_bonded_cys_and_ligonly(model_name):
  # RNA unpaired MSA deduplication.
  rna_job = {
      'name': 'px_rna',
      'modelSeeds': [1],
      'sequences': [{'rna': {'id': 'A', 'sequence': 'ACGUA', 'unpairedMsa': '>q\nACGUA\n>h1\nACaGAA\n>h2\nACaGAA\n'}}],
  }
  b_rna = _featurise(rna_job, model_name, buckets=None)
  real = b_rna['seq_mask'].astype(bool)
  assert int(b_rna['msa_mask'][:, real].any(-1).sum()) == 3  # query + paired-dup + 1 unique hit

  # Unknown-only chain retained; free UNK/N/DN and bonded CYS stay single tokens.
  mix_job = {
      'name': 'px_mix',
      'modelSeeds': [1],
      'sequences': [
          {'protein': {'id': 'A', 'sequence': 'ACDEF', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}},
          {'protein': {'id': 'B', 'sequence': 'XXXXX', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}},
          {'ligand': {'id': 'C', 'ccdCodes': ['UNK']}},
          {'ligand': {'id': 'D', 'ccdCodes': ['CYS']}},
      ],
      'bondedAtomPairs': [[['A', 2, 'SG'], ['D', 1, 'SG']]],
  }
  b_mix = _featurise(mix_job, model_name, buckets=None)
  real = b_mix['seq_mask'].astype(bool)
  assert int(real.sum()) == 12  # 5 + 5 + 1 (UNK) + 1 (bonded CYS)
  typed = feat_batch.Batch.from_data_dict(remove_invalidly_typed_feats(b_mix))
  bonds = np.asarray(evoformer.token_bond_matrix(typed, symmetrize=True))
  assert bonds[1, 11] == 1 and bonds[11, 1] == 1

  # Query MSE becomes MET/SD while MSA/profile preserves authored 'X'.
  mse_job = {
      'name': 'px_mse',
      'modelSeeds': [1],
      'sequences': [{
          'protein': {
              'id': 'A',
              'sequence': 'AXCDE',
              'modifications': [{'ptmType': 'MSE', 'ptmPosition': 2}],
              'unpairedMsa': '',
              'pairedMsa': '',
              'templates': [],
          }
      }],
  }
  b_mse = _featurise(mse_job, model_name, buckets=None)
  real = b_mse['seq_mask'].astype(bool)
  assert int(b_mse['aatype'][real][1]) == 12  # MET
  assert int(b_mse['msa'][0, real][1]) == 20  # authored X preserved in MSA

  # NME retains non-OXT heavy atoms; NH2 has no backbone peptide bond.
  nme_job = {
      'name': 'px_nme',
      'modelSeeds': [1],
      'sequences': [{
          'protein': {
              'id': 'A',
              'sequence': 'AAAAX',
              'modifications': [{'ptmType': 'NME', 'ptmPosition': 5}],
              'unpairedMsa': '',
              'pairedMsa': '',
              'templates': [],
          }
      }],
  }
  b_nme = _featurise(nme_job, model_name, buckets=None)
  assert int(b_nme['ref_mask'].sum()) == 23  # 4*5 (ALA w/o OXT on inner) + 2 (NME N,C) + 1 OXT on pos 4

  nh2_job = {
      'name': 'px_nh2',
      'modelSeeds': [1],
      'sequences': [{
          'protein': {
              'id': 'A',
              'sequence': 'AAAAX',
              'modifications': [{'ptmType': 'NH2', 'ptmPosition': 5}],
              'unpairedMsa': '',
              'pairedMsa': '',
              'templates': [],
          }
      }],
  }
  b_nh2 = _featurise(nh2_job, model_name, buckets=None)
  typed_nh2 = feat_batch.Batch.from_data_dict(remove_invalidly_typed_feats(b_nh2))
  assert int(np.asarray(evoformer.token_bond_matrix(typed_nh2, symmetrize=True)).sum()) == 0

  # Ligand-only job gets 2 identical UNK rows with zero deletions.
  lig_job = {
      'name': 'px_lig',
      'modelSeeds': [1],
      'sequences': [{'ligand': {'id': 'A', 'ccdCodes': ['NAG']}}],
  }
  b_lig = _featurise(lig_job, model_name, buckets=None)
  real = b_lig['seq_mask'].astype(bool)
  live = b_lig['msa_mask'][:, real].any(-1)
  assert int(live.sum()) == 2
  assert np.all(b_lig['msa'][live][:, real] == 20)
  assert np.all(b_lig['deletion_matrix'][live][:, real] == 0)


def test_protenix_uniref_species_conformer_cache_rotation_and_template_policy():
  # UniRef100 species extraction stops before '/' or whitespace descriptions.
  msa_obj = msa_module.Msa.from_a3m(
      query_sequence='ACDE',
      chain_poly_type=mmcif_names.PROTEIN_CHAIN,
      a3m=(
          '>query\nACDE\n'
          '>UniRef100_A0A001_9606 protein A\nACDF\n'
          '>UniRef100_A0A002_9606 protein B\nACDG\n'
          '>UniRef100_A0A003_10090/1-4 mouse hit\nACDH\n'
      ),
      deduplicate=False,
  )
  without_ur = msa_obj.featurize(include_uniref_species=False)['msa_species_identifiers'].tolist()
  with_ur = msa_obj.featurize(include_uniref_species=True)['msa_species_identifiers'].tolist()
  assert without_ur == [b'', b'', b'', b'']
  assert with_ur == [b'', b'9606', b'9606', b'10090']

  # Cached conformer per res_name with rotated translation `(centered + shift) @ R.T`.
  rot_job = {
      'name': 'px_rot',
      'modelSeeds': [1],
      'sequences': [{'protein': {'id': 'A', 'sequence': 'A' * 60, 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}}],
  }
  b_rot = _featurise(rot_job, 'protenix2', buckets=None)
  m = b_rot['ref_mask'].astype(bool)
  pos = b_rot['ref_pos'][m]
  uid = b_rot['ref_space_uid'][m]
  centres = np.array([pos[uid == u].mean(0) for u in np.unique(uid)])
  # Pure U(-1, 1) translation never exceeds 1.0 on any axis; rotating U(-1, 1) regularly exceeds 1.0.
  assert float(np.abs(centres).max()) > 1.0
  # All 60 ALA residues share identical internal pairwise distances (cached conformer per res_name).
  d0 = np.linalg.norm(pos[uid == 0][0] - pos[uid == 0][1])
  d_all = np.array([np.linalg.norm(pos[uid == u][0] - pos[uid == u][1]) for u in np.unique(uid)])
  assert float(d_all.max() - d_all.min()) < 1e-5 and d0 > 1.0

  # Template filtering (<5 atom37 dropped, >=5 kept), MSE -> UNK, and kalign fallback.
  four_atoms = [('N', (0, 0, 0)), ('CA', (1.4, 0, 0)), ('C', (2.0, 1.4, 0)), ('O', (1.5, 2.5, 0))]
  five_atoms = four_atoms + [('CB', (1.9, -0.5, 1.2))]
  res_list = [('ALA', four_atoms)] + [('MSE', [])] + [(c, []) for c in ('CYS', 'ASP', 'GLU', 'PHE', 'GLY', 'HIS', 'ILE', 'LYS')]
  cif4 = _protein_template_cif(res_list)
  cif5 = _protein_template_cif([('ALA', five_atoms)] + res_list[1:])
  qmap = {i: i for i in range(10)}
  seq = 'AMCD' + 'EFGHIKLM'
  inp4 = fi.Input(name='t4', rng_seeds=[1], chains=[
      fi.ProteinChain(id='A', sequence=seq, ptms=[], unpaired_msa='', paired_msa='',
                      templates=[fi.Template(mmcif=cif4, query_to_template_map=qmap)])
  ])
  inp5 = fi.Input(name='t5', rng_seeds=[1], chains=[
      fi.ProteinChain(id='A', sequence=seq, ptms=[], unpaired_msa='', paired_msa='',
                      templates=[fi.Template(mmcif=cif5, query_to_template_map=qmap)])
  ])
  pol = model_registry.TEMPLATE_POLICIES['protenix2']
  assert len(template_policy.apply(inp4, pol).protein_chains[0].templates) == 0
  kept = template_policy.apply(inp5, pol).protein_chains[0].templates
  assert len(kept) == 1
  seqres_mse, _ = template_policy.template_seqres(cif5, 'X', mse_as_unk=True)
  assert seqres_mse[1] == 'X'
  assert template_policy.kalign_align('ACDEFGHIKL', 'ACDEFGHIKL') == {i: i for i in range(10)}
