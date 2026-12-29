"""Regression tests for Boltz-2 template frame fallback, GAP padding, query sanitization and cyclic ligands."""
from __future__ import annotations

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from alphafold3.model import model_registry
from alphafold3.model.network import template_modules
from alphafold3.model.pipeline import template_policy


def test_boltz2_template_padding_restype_is_gap():
  spec = model_registry.get('boltz2')
  kwargs = model_registry.featurise_kwargs(spec)
  assert kwargs['template_padding_restype'] == 21


def test_boltz2_template_embed_resets_missing_backbone_frame_and_keeps_mapped_restype():
  # Token 0: valid standard ALA with N/CA/C/CB.
  # Token 1: mapped standard GLY (aatype=7) with only CA (missing N/C -> frame_mask=0).
  # Token 2: mapped standard ALA (aatype=0) with zero resolved atoms (atom_mask=0).
  # Token 3: unmapped/padded GAP (aatype=21) with zero resolved atoms.
  aatype = jnp.array([0, 7, 0, 21], dtype=jnp.int32)
  pos = np.zeros((4, 24, 3), dtype=np.float32)
  mask = np.zeros((4, 24), dtype=np.float32)
  # ALA group 0 order is [C, CA, N] in slots 0, 1, 2 (or via pseudo_beta/rigid_group).
  # Populate N/CA/C/CB slots with non-degenerate coordinates for token 0 and only CA for token 1.
  pos[0, 0] = [0.0, 0.0, 0.0]
  pos[0, 1] = [1.46, 0.0, 0.0]
  pos[0, 2] = [2.0, 1.4, 0.0]
  pos[0, 3] = [1.5, -0.5, 1.2]
  mask[0, :4] = 1.0
  # Token 1 has only a single atom at (10, 20, 30) so backbone frame is invalid (frame_mask=0)
  pos[1, 1] = [10.0, 20.0, 30.0]
  mask[1, 1] = 1.0
  asym_mask_2d = jnp.ones((4, 4), dtype=jnp.float32)

  def _run(a, p, m, am):
    emb = template_modules.Boltz2TemplateEmbedding(config=None, global_config=None)
    return emb._features(a, p, m, am)

  fn = hk.without_apply_rng(hk.transform(_run))
  params = fn.init(jax.random.PRNGKey(0), aatype, jnp.asarray(pos), jnp.asarray(mask), asym_mask_2d)
  out = np.asarray(fn.apply(params, aatype, jnp.asarray(pos), jnp.asarray(mask), asym_mask_2d))

  # Channels: disto(38) + b_cb(1) + uvec(3) + b_fr(1) = 43; then rt_i(33) + rt_j(33) = 66 (total 109).
  # Token 2 (mapped ALA, aatype=0, uncovered) must encode tok=2 (aatype+2), NOT tok=0 (GAP).
  rt_i = out[:, 0, 43:76]
  assert rt_i[2, 2] == 1.0
  assert rt_i[2, 0] == 0.0
  # Token 3 (GAP, aatype=21) must encode tok=0.
  assert rt_i[3, 0] == 1.0

  # Token 1 has invalid frame -> R_1 = I, t_1 = 0, so uvec[0, 1] = sign(I @ (ca_0 - 0))
  # = sign(ca_0) = [1, 0, 0], NOT sign(R_1^T @ (ca_0 - (10, 20, 30))).
  uvec_0_to_1 = out[0, 1, 39:42]
  np.testing.assert_allclose(uvec_0_to_1, np.sign(pos[0, 1]), atol=1e-6)


def test_boltz_offset_map_handles_non_blastp_alphabet_characters():
  mapping = template_policy.boltz_offset_map('mkt?acd', 'MKT?ACD')
  assert mapping
  assert mapping[0] == 0
  assert mapping[6] == 6


def test_cyclic_period_true_leaves_ligands_non_cyclic():
  from alphafold3.model.pipeline import model_features

  batch = {
      'asym_id': np.array([1, 1, 1, 1, 2, 2, 2], dtype=np.int32),
      'residue_index': np.array([0, 1, 2, 3, 0, 0, 0], dtype=np.int32),
      'is_ligand': np.array([0, 0, 0, 0, 1, 1, 1], dtype=np.int32),
  }
  out = model_features.cyclic_period(batch, chains=True)
  np.testing.assert_array_equal(out['cyclic_period'][:4], [4, 4, 4, 4])
  np.testing.assert_array_equal(out['cyclic_period'][4:], [0, 0, 0])


def test_boltz2_terminal_bond_is_a_bond_not_a_cyclic_chain():
  # Stock Boltz-2 sets cyclic_period only from an entity's `cyclic: true`
  # (boltz/data/parse/schema.py); a declared first-to-last bond is a token bond
  # and nothing more. Cyclic folds here go through the `cyclic` option.
  import json
  from alphafold3.common import folding_input
  from alphafold3.constants import decoded_ccd
  from alphafold3.data import featurisation
  from alphafold3.model.pipeline import model_features

  job = {
      'name': 'terminal_bond',
      'dialect': 'alphafold3',
      'version': 4,
      'modelSeeds': [1],
      'sequences': [
          {'protein': {'id': 'A', 'sequence': 'ACDEF', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}},
      ],
      'bondedAtomPairs': [[['A', 1, 'N'], ['A', 5, 'C']]],
  }
  fi = folding_input.Input.from_json(json.dumps(job))
  spec = model_registry.get('boltz2')
  fi = model_features.prepare_input(fi, spec)

  def raw():
    return featurisation.featurise_input(
        fold_input=fi, buckets=None, ccd=decoded_ccd.get_ccd(), **model_registry.featurise_kwargs(spec)
    )

  (batch,) = raw()
  out = model_features.apply(batch, spec, fold_input=fi, has_msa=False, seed=1, refeaturise=raw)
  assert not np.any(np.asarray(out.get('cyclic_period', 0)))
