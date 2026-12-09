"""AF2 confidence output retains chain axes without fabricating pair scores."""
from types import SimpleNamespace

import numpy as np
import pytest

from alphafold3.af2 import inference
from alphafold3.model import confidences, model_registry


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
