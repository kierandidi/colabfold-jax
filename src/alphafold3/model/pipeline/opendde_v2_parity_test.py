"""Regression tests for OpenDDE v2.0.0 parity fixes in colabfold-jax."""

import json
import numpy as np
import pytest

from alphafold3.common import folding_input as fi
from alphafold3.constants import decoded_ccd
from alphafold3.data import featurisation
from alphafold3.model import model as af3_model
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features


def _featurise_opendde_v2(fold_input: fi.Input) -> dict:
  spec = model_registry.get('opendde_v2')
  ccd = decoded_ccd.get_ccd(user_ccd=fold_input.user_ccd)
  fi_p = model_features.prepare_input(fold_input, spec, ccd=ccd)

  def _feat():
    return featurisation.featurise_input(
        fold_input=fi_p,
        buckets=(64,),
        ccd=ccd,
        verbose=False,
        **model_registry.featurise_kwargs(spec),
    )

  batch = _feat()[0]
  return model_features.apply(batch, spec, fold_input=fi_p, refeaturise=_feat)


def _token_bond_edges(batch: dict) -> set[tuple[int, int]]:
  edges = set()
  for prefix in (
      'tokens_to_polymer_ligand_bonds',
      'tokens_to_ligand_ligand_bonds',
  ):
    mask = np.asarray(batch[f'{prefix}:gather_mask']).all(axis=1)
    idxs = np.asarray(batch[f'{prefix}:gather_idxs'])[mask]
    for a, b in idxs:
      edges.add((int(a), int(b)))
  return edges


def test_bug1_unknown_masked_only_masks_true_unknowns_not_caps():
  """_unknown_masked must mask res_name in ('UNK','N','DN'), not ACE/DIY caps."""
  inp = fi.Input.from_json(json.dumps({
      'dialect': 'alphafold3',
      'version': 2,
      'name': 'ace_cap_vs_unk',
      'modelSeeds': [1],
      'sequences': [{
          'protein': {
              'id': 'A',
              'sequence': 'AYEXA',
              'modifications': [{'ptmType': 'ACE', 'ptmPosition': 1}],
              'unpairedMsa': '>q\nXYEXA\n>h1\nMYEKA\n',
              'pairedMsa': '',
              'templates': [],
          }
      }],
  }))
  batch = _featurise_opendde_v2(inp)
  layout = batch['token_atoms_layout'].item()
  real = np.asarray(batch['seq_mask']).astype(bool)
  n_real = int(real.sum())
  res_names = [str(layout.res_name[t, 0]) for t in range(n_real)]
  ace_cols = [t for t, r in enumerate(res_names) if r == 'ACE']
  unk_cols = [t for t, r in enumerate(res_names) if r == 'UNK']
  assert len(ace_cols) == 3  # ACE is atomised into 3 heavy atoms (C, O, CH3)
  assert len(unk_cols) == 1

  # True UNK position is masked: template_aatype becomes UNK(20), MSA rows >0 GAP(21).
  taa = np.asarray(batch['template_aatype'])
  msa = np.asarray(batch['msa'])
  assert (taa[:, unk_cols] == 20).all()
  assert (msa[1, unk_cols] == 21).all()

  # Non-UNK modified cap (ACE) must NOT be treated as a masked design position:
  # empty template slots remain GAP(21) and non-query MSA rows are preserved.
  assert (taa[:, ace_cols] == 21).all()
  assert not (msa[1, ace_cols] == 21).all()


def test_bug3_mse_converted_to_met_for_opendde_v2():
  """OpenDDE converts MSE -> MET (SE->SD, element 34->16) and splits into 2 structural tokens."""
  inp = fi.Input.from_json(json.dumps({
      'dialect': 'alphafold3',
      'version': 2,
      'name': 'mse_probe',
      'modelSeeds': [1],
      'sequences': [{
          'protein': {
              'id': 'A',
              'sequence': 'AMAA',
              'modifications': [{'ptmType': 'MSE', 'ptmPosition': 2}],
              'unpairedMsa': '',
              'pairedMsa': '',
              'templates': [],
          }
      }],
  }))
  batch = _featurise_opendde_v2(inp)
  real = np.asarray(batch['seq_mask']).astype(bool)
  ref_mask = np.asarray(batch['ref_mask']).astype(bool) & real[:, None]
  elems = np.asarray(batch['ref_element'])[ref_mask]
  assert 34 not in elems  # Se converted to S
  assert 16 in elems

  s_mask = np.asarray(batch['struct/seq_mask']).astype(bool)
  roles = np.asarray(batch['structbook/subtoken_role_id'])[s_mask]
  parents = np.asarray(batch['structbook/parent_residue_idx'])[s_mask]
  # 4 standard residues (A, MET, A, A) -> 8 structural tokens, none role 0.
  assert roles.shape[0] == 8
  assert (roles != 0).all()
  assert roles[parents == 1].tolist() == [1, 2]

  # Output structure retains MSE/SE/SE identity so downstream mmCIF checks match the input.
  out = batch['empty_output_struc'].item()
  res2 = (out.chain_id == 'A') & (out.res_id == 2)
  assert set(out.res_name[res2]) == {'MSE'}
  assert 'SE' in set(out.atom_name[res2])
  assert 'SD' not in set(out.atom_name[res2])
  se_mask = res2 & (out.atom_name == 'SE')
  assert set(out.atom_element[se_mask]) == {'SE'}


def test_bug6_declared_nonpolymer_cap_bonds_preserved():
  """Adjacent same-chain NON-POLYMER cap bonds declared in bondedAtomPairs must be kept."""
  inp = fi.Input.from_json(json.dumps({
      'dialect': 'alphafold3',
      'version': 2,
      'name': 'ace_diy_caps',
      'modelSeeds': [1],
      'sequences': [{
          'protein': {
              'id': 'A',
              'sequence': 'AYEA',
              'modifications': [
                  {'ptmType': 'ACE', 'ptmPosition': 1},
                  {'ptmType': 'DIY', 'ptmPosition': 4},
              ],
              'unpairedMsa': '',
              'pairedMsa': '',
              'templates': [],
          }
      }],
      'bondedAtomPairs': [
          [['A', 1, 'C'], ['A', 2, 'N']],
          [['A', 3, 'C'], ['A', 4, 'N1']],
      ],
  }))
  batch = _featurise_opendde_v2(inp)
  layout = batch['token_atoms_layout'].item()
  ref_mask = np.asarray(batch['ref_mask']).astype(bool)
  tok_of = {}
  for t, a in zip(*np.nonzero(ref_mask)):
    tok_of[(str(layout.chain_id[t, a]), int(layout.res_id[t, a]), str(layout.atom_name[t, a]))] = int(t)
  edges = _token_bond_edges(batch)
  t_ace_c = tok_of[('A', 1, 'C')]
  t_tyr_n = tok_of[('A', 2, 'N')]
  t_glu_c = tok_of[('A', 3, 'C')]
  t_diy_n1 = tok_of[('A', 4, 'N1')]
  assert (t_ace_c, t_tyr_n) in edges or (t_tyr_n, t_ace_c) in edges
  assert (t_glu_c, t_diy_n1) in edges or (t_diy_n1, t_glu_c) in edges


def test_bug7_get_inference_result_uses_opendde_scoring_for_opendde_v2():
  """opendde_v2 must use OpenDDE/Protenix pTM/ipTM/clash/ranking_score, matching opendde."""
  inp = fi.Input.from_json(json.dumps({
      'dialect': 'alphafold3',
      'version': 2,
      'name': 'monomer_score',
      'modelSeeds': [1],
      'sequences': [{
          'protein': {
              'id': 'A',
              'sequence': 'AAAA',
              'unpairedMsa': '',
              'pairedMsa': '',
              'templates': [],
          }
      }],
  }))
  batch = _featurise_opendde_v2(inp)
  n_tok = batch['aatype'].shape[0]
  n_atoms = batch['ref_pos'].shape[1]
  rng = np.random.default_rng(42)
  tm_pae = rng.uniform(0.3, 0.9, size=(1, n_tok, n_tok)).astype(np.float32)
  result = {
      '__identifier__': b'test',
      'diffusion_samples': {
          'atom_positions': np.asarray(batch['ref_pos'], dtype=np.float32)[None],
      },
      'atom_plddts': np.full((1, n_tok, n_atoms), 80.0, dtype=np.float32),
      'full_pae': np.full((1, n_tok, n_tok), 2.0, dtype=np.float32),
      'full_pde': np.full((1, n_tok, n_tok), 1.0, dtype=np.float32),
      'average_pde': np.array([1.0], dtype=np.float32),
      'tmscore_adjusted_pae_global': tm_pae,
      'tmscore_adjusted_pae_interface': tm_pae,
      'distogram': {
          'contact_probs': np.full((n_tok, n_tok), 0.1, dtype=np.float32),
      },
  }
  r_v1 = list(af3_model.Model.get_inference_result(
      batch=batch, result=result, target_name='monomer_score', model_name='opendde'
  ))[0]
  r_v2 = list(af3_model.Model.get_inference_result(
      batch=batch, result=result, target_name='monomer_score', model_name='opendde_v2'
  ))[0]
  assert r_v2.metadata['iptm'] == pytest.approx(0.0)
  assert r_v2.metadata['ptm'] == pytest.approx(r_v1.metadata['ptm'])
  assert r_v2.metadata['ranking_score'] == pytest.approx(r_v1.metadata['ranking_score'])
