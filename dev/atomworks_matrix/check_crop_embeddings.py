"""Optional real tower test. Load one local checkpoint, never download it."""

import os
from pathlib import Path

import numpy as np
import pytest

from alphafold3 import inference
from alphafold3.common import annotated_cif
from alphafold3.model import esm
from dev.atomworks_matrix.check_jax import load


def test_cropped_rows_match_uncropped_tower(root, tmp_path):
  tower = os.environ['FOLD_MATRIX_TOWER']
  if tower not in ('esmc', 'esmc_300m', 'esmc_600m', 'esm2'):
    raise pytest.UsageError(f'Unknown ESM tower {tower!r}')
  path = Path(os.environ['FOLD_MATRIX_WEIGHTS']).resolve(strict=True)
  assert (path / f'{tower}.bin.zst').is_file()
  family = 'esm2' if tower == 'esm2' else 'esmc'
  model = 'chai1' if family == 'esm2' else 'esmfold2'
  full = load(root, model, 'linear_protein_dimer')
  first, second = full.protein_chains
  keep = [1, 2, 3, 8, 9, 10, 15, 17]
  atoms = annotated_cif.read_annotated_structure(root / 'linear_protein_dimer.cif').atom_array
  mask = (atoms.chain_id == second.id) | np.isin(atoms.res_id, np.array(keep) + 1)
  context = dict(residues=first.to_ccd_sequence(), indices=keep)
  annotated_cif.write_annotated_cif(atoms[mask], tmp_path / 'crop.cif', folding_controls={
      'chains': {first.id: {'proteinContext': context}}})
  crop = load(tmp_path, model, 'crop')
  assert [c.id for c in crop.protein_chains] == [first.id, second.id]
  reference = esm.embed([first.sequence, second.sequence], path, family, tower)
  hidden = inference._embed_proteins(crop, path, family, tower)
  expected = keep + list(range(len(first.sequence), len(reference)))
  np.testing.assert_array_equal(hidden, reference[expected])

  # The visible sequence is a negative control for the cropped chain. It must
  # not affect the untouched chain's rows or their offset in the output.
  visible = esm.embed([c.sequence for c in crop.protein_chains], path, family, tower)
  np.testing.assert_array_equal(hidden[len(keep):], visible[len(keep):])
  assert not np.allclose(visible[:len(keep)], hidden[:len(keep)])
