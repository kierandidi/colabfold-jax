"""Regression tests for CLI flag bounds and NaN-safe ranking in run_alphafold."""

from __future__ import annotations

import json
from unittest import mock

from absl import flags
from absl.testing import flagsaver
from alphafold3.common import folding_input
from alphafold3.constants import decoded_ccd
from alphafold3.model import model as af3_model
import numpy as np
import pytest
import run_alphafold


def _simple_protein_input(name: str = 'job') -> folding_input.Input:
  return folding_input.Input(
      name=name,
      chains=[
          folding_input.ProteinChain(
              id='A',
              sequence='ACDEF',
              ptms=[],
              unpaired_msa='',
              paired_msa='',
              templates=[],
          )
      ],
      rng_seeds=[1],
  )


def test_flag_lower_bounds_reject_invalid_values():
  with flagsaver.flagsaver():
    with pytest.raises(flags.IllegalFlagValueError):
      flags.FLAGS(['run_alphafold', '--gpu_device=-1'], known_only=True)
    with pytest.raises(flags.IllegalFlagValueError):
      flags.FLAGS(
          ['run_alphafold', '--sample_crosslink_combinations=0'],
          known_only=True,
      )


def test_cli_gpu_device_and_sample_crosslink_bounds(tmp_path):
  in_json = tmp_path / 'simple.json'
  in_json.write_text(
      json.dumps({
          'dialect': 'alphafold3',
          'version': 4,
          'name': 'simple',
          'modelSeeds': [1],
          'sequences': [{
              'protein': {
                  'id': 'A',
                  'sequence': 'AKDEK',
                  'unpairedMsa': '',
                  'pairedMsa': '',
                  'templates': [],
              }
          }],
          'crosslinks': [{'name': 'DSSO', 'residue_pairs': [[['A', 2], ['A', 5]]]}],
      })
  )

  with mock.patch.object(run_alphafold.absl_logging, 'set_verbosity'):
    # Out-of-range --gpu_device raises ValueError (not IndexError).
    with (
        flagsaver.flagsaver(
            json_path=str(in_json),
            output_dir=tmp_path / 'out_cpu',
            run_data_pipeline=False,
            run_inference=True,
            jax_backend=run_alphafold.JaxBackend.CPU,
            flash_attention_implementation='xla',
            gpu_device=99,
        ),
        pytest.raises(ValueError, match='--gpu_device=99 is out of range'),
    ):
      run_alphafold.main([])

    # GPU compute-capability check also rejects out-of-range --gpu_device.
    fake_gpu = mock.MagicMock(compute_capability='8.0', device_kind='Fake GPU')
    with (
        flagsaver.flagsaver(
            json_path=str(in_json),
            output_dir=tmp_path / 'out_gpu',
            run_data_pipeline=False,
            run_inference=True,
            jax_backend=run_alphafold.JaxBackend.GPU,
            flash_attention_implementation='xla',
            gpu_device=99,
        ),
        mock.patch('jax.local_devices', return_value=[fake_gpu]),
        pytest.raises(ValueError, match='--gpu_device=99 is out of range'),
    ):
      run_alphafold.main([])

    # Programmatic --sample_crosslink_combinations < 1 is rejected even when no
    # input carries crosslinks.
    no_xl_json = tmp_path / 'no_xl.json'
    no_xl_json.write_text(
        json.dumps({
            'dialect': 'alphafold3',
            'version': 4,
            'name': 'no_xl',
            'modelSeeds': [1],
            'sequences': [{
                'protein': {
                    'id': 'A',
                    'sequence': 'AKDEK',
                    'unpairedMsa': '',
                    'pairedMsa': '',
                    'templates': [],
                }
            }],
        })
    )
    for json_file, bad_k in ((in_json, 0), (no_xl_json, 0), (no_xl_json, -1)):
      fake_flag = mock.MagicMock()
      fake_flag.value = bad_k
      with (
          flagsaver.flagsaver(
              json_path=str(json_file),
              output_dir=tmp_path / f'out_xl_{json_file.stem}_{bad_k}',
              run_data_pipeline=False,
              run_inference=True,
              jax_backend=run_alphafold.JaxBackend.CPU,
              flash_attention_implementation='xla',
          ),
          mock.patch.object(
              run_alphafold, '_SAMPLE_CROSSLINK_COMBINATIONS', fake_flag
          ),
          mock.patch.object(
              run_alphafold, 'make_model_runner', return_value=mock.MagicMock()
          ),
          pytest.raises(ValueError, match='--sample_crosslink_combinations'),
      ):
        run_alphafold.main([])


@pytest.mark.parametrize(
    'scores,expected,expected_idx',
    [
        ([float('nan'), 0.92], 0.92, 1),
        ([float('inf'), 0.50], 0.50, 1),
        ([float('nan'), float('-inf'), -1.0], -1.0, 2),
        ([0.8, 0.8], 0.8, 0),
        ([0.5, float('nan'), float('inf'), float('-inf')], 0.5, 0),
        ([-0.2, float('nan')], -0.2, 0),
        ([float('nan'), float('nan')], None, 0),
    ],
)
def test_write_outputs_prefers_finite_ranking_score_over_non_finite(
    tmp_path, scores, expected, expected_idx
):
  ccd = decoded_ccd.get_ccd()
  fi = _simple_protein_input(name='nan_rank')
  base_struc = fi.to_structure(ccd)

  results = []
  for idx, score in enumerate(scores):
    results.append(
        af3_model.InferenceResult(
            predicted_structure=base_struc,
            numerical_data={
                'full_pae': np.zeros((5, 5), dtype=np.float32),
                'contact_probs': np.zeros((5, 5), dtype=np.float32),
            },
            metadata={
                'ranking_score': score,
                'ptm': score,
                'iptm': float('nan'),
                'fraction_disordered': round(0.1 * (idx + 1), 2),
                'has_clash': 0.0,
                'iptm_ichain': np.array([score], dtype=np.float32),
                'iptm_xchain': np.array([float('nan')], dtype=np.float32),
                'chain_pair_iptm': np.array([[score]], dtype=np.float32),
                'chain_pair_pae_min': np.array([[0.0]], dtype=np.float32),
                'token_chain_ids': np.array(['A'] * 5),
                'token_res_ids': np.array([1, 2, 3, 4, 5]),
            },
            model_id=b'test',
        )
    )

  rfs = run_alphafold.ResultsForSeed(
      seed=1, inference_results=results, full_fold_input=fi
  )
  run_alphafold.write_outputs(
      [rfs],
      tmp_path,
      job_name='nan_rank',
      save_terms_of_use=False,
      model_name='alphafold3',
  )
  summary = json.loads(
      (tmp_path / 'nan_rank_summary_confidences.json').read_text()
  )
  if expected is None:
    assert summary['ranking_score'] is None
  else:
    assert summary['ranking_score'] == pytest.approx(expected)
  assert summary['fraction_disordered'] == pytest.approx(
      round(0.1 * (expected_idx + 1), 2)
  )
