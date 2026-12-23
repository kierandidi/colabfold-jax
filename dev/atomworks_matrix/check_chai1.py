"""Check Chai-1 distance classes against the upstream template generator."""

import hashlib
import os
from pathlib import Path
import subprocess

from alphafold3.model.network import template_modules
from alphafold3.model.scoring import scoring
from dev.atomworks_matrix.check_jax import load, make_batch
import jax.numpy as jnp
import numpy as np
import pytest

# chaidiscovery/chai-lab 8d5ac0f (v0.6.1), TemplateDistogramGenerator on
# CPU, using the saved alignment. Values are pseudo-beta count and SHA256
# of the entire row-major uint8 class matrix. Set CHAI1_PYTHON to replay.
STOCK = {
    'internal_backbone': (4, 'a8125bdb8ab113619d60a135dfe5db50b2bc928c07b1f8842e60d871cf18f138'),
    'crambin_template': (46, '52155e4d692d111112640a38c212f9d1b60ee3b3f8fb0f32114bd8e83caeb613'),
    'template_hit': (284, '2d2c5db09baa1b7947c8e6a61fe195ae5fc9a8a28de991545de42905ec14dea5'),
}


@pytest.mark.parametrize('case', STOCK)
def test_template_distogram(root, tmp_path, case):
  job = load(root, 'chai1', case)
  batch = make_batch(job, 'chai1')
  aa, pos, mask = [jnp.asarray(batch['template_' + k][0])
                   for k in ('aatype', 'atom_positions', 'atom_mask')]
  beta, valid = scoring.pseudo_beta_fn(aa, pos * mask[..., None], mask)
  asym = jnp.asarray(batch['asym_id'])
  same = asym[:, None] == asym[None, :]
  bins = template_modules.chai1_template_bins(
      beta, valid, template_modules.chai1_template_covered(mask), same)
  actual = np.asarray(bins, dtype=np.uint8)
  count, digest = STOCK[case]
  assert int(valid.sum()) == count
  assert actual.shape == (len(aa), len(aa))
  if case == 'internal_backbone':
    assert np.count_nonzero(actual == 37) == 2100
  if case == 'template_hit':
    assert actual[182, 100] == 37  # inside the aligned span
    assert actual[0, 100] == actual[286, 100] == 0  # flanking gaps
  assert hashlib.sha256(actual.tobytes()).hexdigest() == digest

  if python := os.environ.get('CHAI1_PYTHON'):
    runner = Path(__file__).resolve().parents[1] / 'oracles/chai1_template_bins.py'
    job_path = tmp_path / 'job.json'
    job_path.write_text(job.to_json())
    output = tmp_path / 'distogram.npy'
    extra = [root / '5ocm.hits.a3m'] if case == 'template_hit' else []
    subprocess.run([python, '-I', runner, job_path, output, *extra],
                   check=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
    np.testing.assert_array_equal(actual, np.load(output))


def test_template_chain_boundaries():
  same = jnp.asarray([1, 1, 1, 1, 1, 2])
  bins = template_modules.chai1_template_bins(
      jnp.zeros((6, 3)), jnp.asarray([0, 0, 0, 1, 0, 1]),
      jnp.asarray([False, True, False, True, False, True]),
      same[:, None] == same[None, :])
  np.testing.assert_array_equal(bins[:, 3], [0, 37, 37, 0, 0, 38])


def test_7psx_unknown_nucleotide(root):
  """Chai-lab 0.6.1 sees 5HC as X on all its atom tokens."""
  batch = make_batch(load(root, 'chai1', '7psx'), 'chai1')
  layout = batch['token_atoms_layout'].item()
  tokens, slots = np.nonzero((layout.res_name == '5HC') & batch['ref_mask'])
  assert len(np.unique(tokens)) == len(tokens) == 21
  assert 'C5M' in layout.atom_name[tokens, slots]
  np.testing.assert_array_equal(batch['aatype'][tokens], 20)
