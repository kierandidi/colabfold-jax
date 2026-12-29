"""Regression tests for structural_features.opendde_predicted_structure."""

import json
import numpy as np
import pytest

from alphafold3.common import folding_input as fi
from alphafold3.constants import decoded_ccd
from alphafold3.data import featurisation
from alphafold3.model import feat_batch
from alphafold3.model import model as af3_model
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features
from alphafold3.model.pipeline import structural_features


def _featurise_opendde(seq: str, bucket: int) -> dict:
  inp = fi.Input.from_json(json.dumps({
      'dialect': 'alphafold3',
      'version': 2,
      'name': f'opendde_{len(seq)}_{bucket}',
      'modelSeeds': [1],
      'sequences': [{
          'protein': {
              'id': 'A',
              'sequence': seq,
              'unpairedMsa': '',
              'pairedMsa': '',
              'templates': [],
          }
      }],
  }))
  spec = model_registry.get('opendde_v2')
  ccd = decoded_ccd.get_ccd(user_ccd=inp.user_ccd)
  fi_p = model_features.prepare_input(inp, spec, ccd=ccd)

  def _feat():
    return featurisation.featurise_input(
        fold_input=fi_p,
        buckets=(bucket,),
        ccd=ccd,
        verbose=False,
        **model_registry.featurise_kwargs(spec),
    )

  batch = _feat()[0]
  return model_features.apply(batch, spec, fold_input=fi_p, refeaturise=_feat)


@pytest.mark.parametrize(
    ('seq', 'bucket'),
    [
        ('AKDE', 64),            # n_res=64 (64 % 24 != 0), n_struct_padded=32
        ('AKDE', 48),            # n_res=48 (48 % 24 == 0), n_struct_padded=32
        ('AKDE' * 6 + 'A', 64),  # 25 residues -> n_struct=50, n_struct_padded=64 == n_res
    ],
)
def test_opendde_predicted_structure_accepts_runner_residue_layout(seq: str, bucket: int):
  """AF3Runner.predict returns already-scattered residue coords and reduced [0, 100] pLDDT."""
  aug = _featurise_opendde(seq, bucket)
  g = np.asarray(aug['structbook/residue_atom_gather'])
  n_res, max_atoms = g.shape
  assert n_res == bucket

  rng = np.random.RandomState(42)
  res_pos = rng.randn(2, n_res, max_atoms, 3).astype(np.float32) * 10.0
  res_pos = np.where((g >= 0)[None, :, :, None], res_pos, 0.0)
  res_plddt = np.where(
      (g >= 0)[None, :, :],
      rng.uniform(15.0, 98.0, size=(2, n_res, max_atoms)).astype(np.float32),
      0.0,
  )

  result = {
      'diffusion_samples': {'atom_positions': res_pos},
      'predicted_lddt': res_plddt,
  }
  pred = structural_features.opendde_predicted_structure(result, aug, sample=1)

  residue_batch = feat_batch.Batch.from_data_dict(
      {k: v for k, v in aug.items() if '/' not in k}
  )
  expected = af3_model.get_predicted_structure(
      {
          'diffusion_samples': {'atom_positions': res_pos[1]},
          'predicted_lddt': res_plddt[1],
      },
      residue_batch,
  )

  np.testing.assert_allclose(pred.atom_x, expected.atom_x, atol=1e-5)
  np.testing.assert_allclose(pred.atom_y, expected.atom_y, atol=1e-5)
  np.testing.assert_allclose(pred.atom_z, expected.atom_z, atol=1e-5)
  np.testing.assert_allclose(pred.atom_b_factor, expected.atom_b_factor, atol=1e-5)

  # Single-sample (unbatched) residue layout also works identically.
  pred_single = structural_features.opendde_predicted_structure(
      {
          'diffusion_samples': {'atom_positions': res_pos[1]},
          'predicted_lddt': res_plddt[1],
      },
      aug,
  )
  np.testing.assert_allclose(pred_single.atom_x, expected.atom_x, atol=1e-5)
  np.testing.assert_allclose(pred_single.atom_b_factor, expected.atom_b_factor, atol=1e-5)


@pytest.mark.parametrize(
    ('seq', 'bucket'),
    [
        ('AKDE', 64),            # n_struct_padded=32 != n_res=64
        ('AKDE' * 6 + 'A', 64),  # n_struct_padded=64 == n_res=64
    ],
)
def test_opendde_predicted_structure_preserves_raw_structural_layout(seq: str, bucket: int):
  """Legacy raw structural coords + flat pLDDT logits still scatter cleanly to residue layout."""
  aug = _featurise_opendde(seq, bucket)
  g = np.asarray(aug['structbook/residue_atom_gather'])
  n_res, max_atoms = g.shape
  n_struct_padded = np.asarray(aug['struct/seq_mask']).shape[0]
  n_bins = 50

  rng = np.random.RandomState(7)
  struct_pos = rng.randn(2, n_struct_padded, max_atoms, 3).astype(np.float32) * 5.0
  # Pick one sharp bin per structural atom slot so expected pLDDT equals that bin's centre.
  chosen_bins = rng.randint(0, n_bins, size=(2, n_struct_padded * max_atoms))
  logits = np.full((2, n_struct_padded * max_atoms, n_bins), -40.0, dtype=np.float32)
  for s in range(2):
    logits[s, np.arange(n_struct_padded * max_atoms), chosen_bins[s]] = 40.0

  raw_result = {
      'diffusion_samples': {'atom_positions': struct_pos},
      'predicted_lddt': logits,
  }
  pred = structural_features.opendde_predicted_structure(raw_result, aug, sample=1)

  expected_pos = structural_features.structural_to_residue_positions(struct_pos[1], g)
  bin_centres = (np.arange(n_bins, dtype=np.float32) + 0.5) * (100.0 / n_bins)
  expected_plddt = structural_features._gather_struct_feature(
      bin_centres[chosen_bins[1]].reshape(n_struct_padded, max_atoms), g
  )
  residue_batch = feat_batch.Batch.from_data_dict(
      {k: v for k, v in aug.items() if '/' not in k}
  )
  expected = af3_model.get_predicted_structure(
      {
          'diffusion_samples': {'atom_positions': expected_pos},
          'predicted_lddt': expected_plddt,
      },
      residue_batch,
  )

  np.testing.assert_allclose(pred.atom_x, expected.atom_x, atol=1e-5)
  np.testing.assert_allclose(pred.atom_y, expected.atom_y, atol=1e-5)
  np.testing.assert_allclose(pred.atom_z, expected.atom_z, atol=1e-5)
  np.testing.assert_allclose(pred.atom_b_factor, expected.atom_b_factor, atol=1e-3)
