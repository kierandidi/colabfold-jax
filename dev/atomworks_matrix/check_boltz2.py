"""Boltz-2 features checked against the upstream TemplateV2Module projection."""

import hashlib
import os
from pathlib import Path
import subprocess

import haiku as hk
import jax.numpy as jnp
import numpy as np
import pytest
from alphafold3.model import model_registry
from alphafold3.model.network.template_modules import Boltz2TemplateEmbedding
from alphafold3.model.pipeline import model_features
from dev.atomworks_matrix.check_jax import load, make_batch

# jwohlwend/boltz b1ebfc46ecf57f5414e0d1a6f9027bbb122c53bc, CPU,
# TemplateV2Module.a_proj input. Set BOLTZ2_PYTHON to verify them live.
# The counts are per-residue pseudo-beta and frame coverage, respectively.
STOCK = {
    'internal_backbone': (4, 46, 'a759f28ba201a1ce8e6c0e7f36875484897cea043628f48156e5935489088e9b'),
    'crambin_template': (46, 46, 'fc0aa56302f1433967109c1297943f81c21ac8590a2b0e2e18abad738da8858b'),
    'template_hit': (287, 287, 'ddafd35ff31d347e630c11eca94570c2e73e5cfcb72dc6efc63bf270d0bbd98a'),
}


def test_boltz2_hit_offset(root):
  job = load(root, 'boltz2', 'template_hit')
  [original] = job.protein_chains[0].templates
  alignment = original.query_to_template_map
  assert len(alignment) == 284 and 0 not in alignment and 182 not in alignment
  native = model_features.prepare_input(job, model_registry.get('boltz2'))
  [hit] = native.protein_chains[0].templates
  # Locally aligned [77,185) -> [81,189). Boltz extends the offset by 4
  # all the way to the ends, including query positions 0 and 182.
  assert hit.query_to_template_map == {i: i + 4 for i in range(287)}
  assert original.query_to_template_map == alignment
  # Feeding the resolved prealignment back to the adapter is idempotent.
  resolved = model_features.prepare_input(native, model_registry.get('boltz2'))
  [replayed] = resolved.protein_chains[0].templates
  assert replayed.query_to_template_map == hit.query_to_template_map


@hk.transform
def project_inputs(aatype, positions, mask, asym):
  return Boltz2TemplateEmbedding(None, None)._features(
      aatype, positions, mask, asym[:, None] == asym[None, :])


@pytest.mark.parametrize('case', STOCK)
def test_boltz2_projection_inputs(root, tmp_path, case):
  job = load(root, 'boltz2', case)
  batch = make_batch(job, 'boltz2')
  assert not batch['template_atom_mask'][1:].any()
  inputs = [jnp.asarray(batch['template_' + k][0]) for k in ('aatype', 'atom_positions', 'atom_mask')]
  rows = np.asarray(project_inputs.apply({}, None, *inputs, jnp.asarray(batch['asym_id'])))
  count = len(job.protein_chains[0].sequence)
  assert rows.shape == (count, count, 109)
  cb, frames, sha = STOCK[case]
  assert rows[:, :, 38].sum() == cb**2
  assert rows[:, :, 42].sum() == frames**2
  # The native channels are all one-hots, masks or component signs.
  packed = rows.astype(np.int8)
  np.testing.assert_array_equal(rows, packed)
  assert hashlib.sha256(packed.tobytes()).hexdigest() == sha

  if python := os.environ.get('BOLTZ2_PYTHON'):
    runner = Path(__file__).resolve().parents[1] / 'oracles/boltz2_upstream_runner.py'
    job_path = tmp_path / 'job.json'
    job_path.write_text(job.to_json())
    subprocess.run([python, '-I', runner, 'template_features', job_path, tmp_path / 'stock'],
                   check=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
    stock = np.load(tmp_path / 'stock/a_tij.npy')
    np.testing.assert_array_equal(rows[None], stock)
