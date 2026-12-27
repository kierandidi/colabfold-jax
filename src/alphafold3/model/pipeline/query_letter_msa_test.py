"""Regression tests for nucleic query-letter MSA and per-chain profile scoping."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from alphafold3.common import folding_input
from alphafold3.constants import residue_names
from alphafold3.model.pipeline import chiral_features
from alphafold3.model.pipeline import model_features


def _make_batch(*, protein_msa_rows: int = 0, rna_homolog: bool = False):
  vocab = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP)
  gap = vocab.index(residue_names.GAP)
  c_rna = vocab.index('C')
  g_rna = vocab.index('G')
  a_rna = vocab.index('A')
  dc_dna = vocab.index('DC')
  dt_dna = vocab.index('DT')
  ala = vocab.index('ALA')
  n_rows = 2 + protein_msa_rows + (1 if rna_homolog else 0)
  msa = np.full((n_rows, 5), gap, dtype=np.int32)
  msa[0] = [ala, a_rna, c_rna, c_rna, dc_dna]
  if protein_msa_rows == 0 and not rna_homolog:
    msa[1] = msa[0]
  else:
    for r in range(1, 1 + protein_msa_rows):
      msa[r, 0] = vocab.index('GLY')
    if rna_homolog:
      msa[n_rows - 1, 1:4] = [vocab.index('U'), c_rna, c_rna]
    msa[1, 4] = dc_dna if protein_msa_rows == 0 else gap
  msa_mask = np.ones((n_rows, 5), dtype=bool)
  profile = np.zeros((5, len(vocab)), dtype=np.float32)
  for t in range(5):
    if t == 0:
      r_idx = np.arange(1 + max(protein_msa_rows, 1))
    elif t in (1, 2, 3):
      r_idx = (
          np.array([0, n_rows - 1])
          if rna_homolog
          else (np.array([0, 1]) if protein_msa_rows == 0 else np.array([0]))
      )
    else:
      r_idx = np.array([0, 1]) if protein_msa_rows == 0 else np.array([0])
    for r in r_idx:
      profile[t, msa[r, t]] += 1.0 / len(r_idx)
  layout = SimpleNamespace(
      chain_id=np.array([['A'], ['C'], ['C'], ['C'], ['D']], dtype=object),
      res_id=np.array([[1], [1], [2], [2], [1]], dtype=np.int32),
      res_name=np.array([['ALA'], ['A'], ['OMC'], ['OMC'], ['5CM']], dtype=object),
  )
  batch = {
      'token_atoms_layout': layout,
      'ref_mask': np.ones((5, 1), dtype=bool),
      'asym_id': np.array([1, 2, 2, 2, 3], dtype=np.int32),
      'is_protein': np.array([True, False, False, False, False]),
      'is_rna': np.array([False, True, True, True, False]),
      'is_dna': np.array([False, False, False, False, True]),
      'msa': msa,
      'msa_mask': msa_mask,
      'profile': profile,
  }
  prot_msa = '>q\nA\n' + ''.join(f'>h{i}\nG\n' for i in range(protein_msa_rows))
  fi = folding_input.Input(
      name='qletter',
      chains=(
          folding_input.ProteinChain(id='A', sequence='A', ptms=(), unpaired_msa=prot_msa),
          folding_input.RnaChain(id='C', sequence='AG', modifications=(('OMC', 2),)),
          folding_input.DnaChain(id='D', sequence='T', modifications=(('5CM', 1),)),
      ),
      rng_seeds=(1,),
  )
  return batch, fi, (c_rna, g_rna, dc_dna, dt_dna)


def test_nucleic_disabled_leaves_rna_and_dna_unchanged():
  batch, fi, (c_rna, _, dc_dna, _) = _make_batch()
  out = chiral_features.apply_query_letter_on_atomized(batch, fi, nucleic=False)
  np.testing.assert_array_equal(out['msa'][:, 2:4], c_rna)
  np.testing.assert_array_equal(out['msa'][:, 4], dc_dna)


def test_nucleic_enabled_rewrites_rna_and_dna_query_letter_and_profile():
  batch, fi, (c_rna, g_rna, dc_dna, dt_dna) = _make_batch()
  out = chiral_features.apply_query_letter_on_atomized(batch, fi, nucleic=True)
  np.testing.assert_array_equal(out['msa'][:, 2:4], g_rna)
  np.testing.assert_array_equal(out['msa'][:, 4], dt_dna)
  np.testing.assert_allclose(out['profile'][2:4, g_rna], 1.0)
  np.testing.assert_allclose(out['profile'][2:4, c_rna], 0.0)
  np.testing.assert_allclose(out['profile'][4, dt_dna], 1.0)
  np.testing.assert_allclose(out['profile'][4, dc_dna], 0.0)


def test_nucleic_profile_uses_chain_non_gap_rows_beside_deep_protein_msa():
  batch, fi, (c_rna, g_rna, dc_dna, dt_dna) = _make_batch(protein_msa_rows=10)
  out = chiral_features.apply_query_letter_on_atomized(batch, fi, nucleic=True)
  assert int(out['msa'][0, 2]) == g_rna
  assert int(out['msa'][0, 4]) == dt_dna
  np.testing.assert_allclose(out['profile'][2:4, g_rna], 1.0)
  np.testing.assert_allclose(out['profile'][2:4, c_rna], 0.0)
  np.testing.assert_allclose(out['profile'][4, dt_dna], 1.0)
  np.testing.assert_allclose(out['profile'][4, dc_dna], 0.0)


def test_nucleic_homolog_not_overwritten_when_query_letter_changes():
  batch, fi, (c_rna, g_rna, _, _) = _make_batch(protein_msa_rows=1, rna_homolog=True)
  out = chiral_features.apply_query_letter_on_atomized(batch, fi, nucleic=True)
  assert int(out['msa'][0, 2]) == g_rna
  assert int(out['msa'][-1, 2]) == c_rna
  np.testing.assert_allclose(out['profile'][2, g_rna], 0.5)
  np.testing.assert_allclose(out['profile'][2, c_rna], 0.5)


def test_fold_input_has_msa_helper():
  _, fi_no, _ = _make_batch(protein_msa_rows=0)
  _, fi_yes, _ = _make_batch(protein_msa_rows=3)
  assert not model_features._fold_input_has_msa(fi_no)
  assert model_features._fold_input_has_msa(fi_yes)


def test_apply_query_letter_preserves_exact_float32_profile_row_sum():
  vocab = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP)
  ser = vocab.index('SER')
  cys = vocab.index('CYS')
  obs = [ser, ser, vocab.index('GLU'), vocab.index('GLY'), vocab.index('THR'), vocab.index('TRP')]
  msa = np.tile(np.array([[0, ser, 3, 6]], np.int32), (6, 1))
  msa[:, 1] = obs
  prof = np.zeros((4, len(vocab)), np.float32)
  for cls_idx in obs:
    prof[1, cls_idx] += 1.0
  prof[1] /= np.float32(len(obs))
  assert float(prof[1].sum()) == 1.0
  layout = SimpleNamespace(
      chain_id=np.array([['A']] * 4, dtype=object),
      res_id=np.array([[1], [2], [3], [4]], dtype=np.int32),
      res_name=np.array([['ALA'], ['SEP'], ['ASP'], ['GLU']], dtype=object),
  )
  fi = folding_input.Input(
      name='f32_rowsum',
      chains=(folding_input.ProteinChain(id='A', sequence='ACDE', ptms=(('SEP', 2),)),),
      rng_seeds=(1,),
  )
  batch = {
      'is_protein': np.ones(4, np.int32),
      'is_rna': np.zeros(4, np.int32),
      'ref_mask': np.ones((4, 1), np.int32),
      'token_atoms_layout': layout,
      'msa_mask': np.ones((6, 4), np.int32),
      'msa': msa,
      'profile': prof,
  }
  out = chiral_features.apply_query_letter_on_atomized(batch, fi)
  row = out['profile'][1]
  assert float(row[ser]) == 0.0
  np.testing.assert_allclose(float(row[cys]), 2.0 / 6.0)
  assert row.sum() <= np.float32(1.0)
  assert float(row.sum()) == 1.0
