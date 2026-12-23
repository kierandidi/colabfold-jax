"""AF2 inference, seeded MSA features and per-chain confidence outputs."""
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from alphafold3.af2 import inference, runner
from alphafold3.af2.model import msa
from alphafold3.model import confidences, model_registry


@pytest.mark.parametrize(('num_recycles', 'sampling_keys', 'masked_indices'), [
    (0, [(2960338688, 3619941692)], [(8, 20, 22, 26, 30)]),
    (3, [(2780117661, 950772651), (194216165, 3880610208),
         (593775746, 2435627973), (3662210842, 4140919803)],
     [(8, 20, 21, 25, 29), (2, 11, 19, 22, 30, 36),
      (15, 20, 24, 25, 27, 39), (4, 6)]),
])
def test_multimer_inference_uses_native_msa_draws(
    monkeypatch, num_recycles, sampling_keys, masked_indices):
  """Captured from DeepMind c77e5d2 modules_multimer.AlphaFold at seed 1.

  The final pass uses the key remaining after recycling. Comparing just the
  last pass, or supplying identical keys to both MSA builders, misses a
  different random draw in the first three passes.
  """
  sequence = 'NLYIQWLKDGGPSSGRPPPS' * 2  # linear_protein_dimer
  inputs = inference.af2_features.blank_features(len(sequence))
  monkeypatch.setattr(inference.af2_features, 'from_af3_batch',
                      lambda *args, **kwargs: (inputs, sequence))
  monkeypatch.setattr(runner, 'load_params', lambda *args, **kwargs: [{}])
  monkeypatch.delenv('AF2_MLM', raising=False)
  predictor = inference.AF2ModelRunner(
      model_registry.get('af2_multimer'), device=None, model_dir='/unused',
      num_recycles=num_recycles, use_bfloat16=False)
  observed_keys, observed_masks = [], []
  sample = msa.sample_msa

  def sample_msa(key, batch, max_seq):
    observed_keys.append(tuple(np.asarray(key)))
    return sample(key, batch, max_seq)

  def observe(params, key, batch):
    del params, key
    observed_masks.append(tuple(np.flatnonzero(batch['bert_mask'][0])))
    return {'prev': batch['prev']}

  monkeypatch.setattr(msa, 'sample_msa', sample_msa)
  monkeypatch.setattr(predictor._runner._runner, 'apply', observe)
  with jax.threefry_partitionable(True):
    predictor.forward(None, key=jax.random.PRNGKey(1))
  assert observed_keys == sampling_keys
  assert observed_masks == masked_indices


@pytest.mark.parametrize('model', ['af2_ptm', 'af2_multimer'])
@pytest.mark.parametrize('num_chains', [1, 2, 3])
def test_unknown_pair_summaries_match_output_chains(monkeypatch, model, num_chains):
  n = 2 * num_chains
  asym_id = np.repeat(np.arange(1, num_chains + 1), 2)
  fb = SimpleNamespace(token_features=SimpleNamespace(
      asym_id=asym_id, residue_index=np.tile([7, 9], num_chains)))
  structure = SimpleNamespace(chains=list('ABC')[:num_chains], unstack=lambda: [object()])
  monkeypatch.setattr(inference.af2_features, 'num_real_tokens', lambda batch: n)
  monkeypatch.setattr(inference.af2_output, 'predicted_structure', lambda *args, **kw: structure)
  monkeypatch.setattr(confidences, 'has_clash', lambda structure: False)
  monkeypatch.setattr(confidences, 'fraction_disordered', lambda structure: .25)
  logits = np.zeros((n, n, 4), np.float32)
  result = {'__batch__': fb, '__identifier__': b'test',
            'predicted_lddt': {'logits': np.zeros((n, 50), np.float32)},
            'predicted_aligned_error': {'logits': logits, 'breaks': np.array([0., 1., 2.])}}
  runner = inference.AF2ModelRunner(model_registry.get(model), device=None, model_dir='/unused')
  output, = runner.extract_inference_results({}, result, 'test')
  metadata = output.metadata
  for name in ('chain_pair_pde_mean', 'chain_pair_pde_min', 'chain_pair_pae_min', 'chain_pair_iptm'):
    assert metadata[name].shape == (num_chains, num_chains)
    assert np.isnan(metadata[name]).all()
  assert metadata['token_chain_ids'] == list(np.repeat(list('ABC')[:num_chains], 2))
  np.testing.assert_array_equal(metadata['token_res_ids'], np.tile([7, 9], num_chains))
  assert np.isfinite(metadata['ptm'])
  if num_chains > 1:
    assert np.isfinite(metadata['iptm'])
    assert metadata['ranking_score'] == .8 * metadata['iptm'] + .2 * metadata['ptm']
  else:
    assert np.isnan(metadata['iptm'])
  assert output.numerical_data['full_pae'].shape == (n, n)
