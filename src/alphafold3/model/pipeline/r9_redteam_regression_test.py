"""Regression tests for non-OFold red-team findings J07-J10."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alphafold3.common import folding_input as fi
from alphafold3.constants import chai1_conformers
from alphafold3.constants import decoded_ccd
from alphafold3.constants import esmfold2_ref_pos
from alphafold3.constants import intellifold2_conformers
from alphafold3.constants import residue_names
from alphafold3.data import featurisation
from alphafold3.model import model_registry
from alphafold3.model.network import bioemu2_steering
from alphafold3.model.pipeline import model_features


def _window_batch(num_subsets: int, n_real: int, q_size: int = 32, k_size: int = 128) -> dict:
  n_padded = num_subsets * q_size
  flat = np.arange(n_padded, dtype=np.int32)
  mask = flat < n_real
  return {
      'token_atoms_to_queries:gather_idxs': flat.reshape(num_subsets, q_size),
      'token_atoms_to_queries:gather_mask': mask.reshape(num_subsets, q_size),
      'queries_to_keys:gather_idxs': np.zeros((num_subsets, k_size), np.int32),
      'queries_to_keys:gather_mask': np.zeros((num_subsets, k_size), bool),
      'tokens_to_queries:gather_idxs': (flat // 4).reshape(num_subsets, q_size),
      'tokens_to_queries:gather_mask': mask.reshape(num_subsets, q_size),
      'tokens_to_keys:gather_idxs': np.zeros((num_subsets, k_size), np.int32),
      'tokens_to_keys:gather_mask': np.zeros((num_subsets, k_size), bool),
  }


# ---------------------------------------------------------------------------
# J07: _key_window slide_qblock <128 atoms crash + chai1 wrap C-term leak
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('policy', ['slide_qblock', 'slide'])
@pytest.mark.parametrize('num_subsets,n_real', [(2, 40), (3, 75)])
def test_j07_slide_policies_do_not_crash_below_k_size(policy, num_subsets, n_real):
  batch = _window_batch(num_subsets=num_subsets, n_real=n_real, q_size=32, k_size=128)
  out = model_features._key_window(batch, policy)
  idxs = np.asarray(out['queries_to_keys:gather_idxs'])
  q_keep = np.asarray(out['queries_to_keys:gather_mask'])
  t_keep = np.asarray(out['tokens_to_keys:gather_mask'])
  n_padded = num_subsets * 32
  assert idxs.shape == (num_subsets, 128)
  assert (idxs >= 0).all() and (idxs < n_padded).all()
  # Slots >= n_real (including slots >= n_padded) must be masked off.
  assert q_keep[:, :n_real].all()
  assert not q_keep[:, n_real:].any()
  assert not t_keep[:, n_real:].any()


@pytest.mark.parametrize('n_real', [189, 192])
def test_j07_wrap_policy_masks_wrapped_edge_keys(n_real):
  batch = _window_batch(num_subsets=6, n_real=n_real, q_size=32, k_size=128)
  out = model_features._circular_key_window(batch)
  q_keep = np.asarray(out['queries_to_keys:gather_mask'])
  t_keep = np.asarray(out['tokens_to_keys:gather_mask'])
  # Block 0's leading 48 wrapped slots must never leak real C-terminal atoms.
  assert not q_keep[0, :48].any()
  assert not t_keep[0, :48].any()
  # Last block's trailing 48 wrapped slots must never leak real N-terminal atoms.
  assert not q_keep[-1, -48:].any()
  assert not t_keep[-1, -48:].any()


# ---------------------------------------------------------------------------
# J08: OpenDDE attach_structural_batch masks padded query slots & syncs struct/aatype
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('model_name', ['opendde', 'opendde_v2'])
def test_j08_opendde_structural_masks_padded_queries_and_preserves_ccd_restype(model_name):
  spec = model_registry.get(model_name)
  inp = fi.Input(
      name=f'j08_{model_name}',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(
              id='A',
              sequence='EGSAV',
              ptms=(('PCA', 1),),
              unpaired_msa='',
              paired_msa='',
              templates=(),
          ),
      ),
  )
  ccd = decoded_ccd.get_ccd()
  inp_p = model_features.prepare_input(inp, spec, ccd=ccd)

  def _feat():
    return featurisation.featurise_input(
        fold_input=inp_p,
        buckets=(64,),
        ccd=ccd,
        verbose=False,
        **model_registry.featurise_kwargs(spec),
    )

  batch = model_features.apply(_feat()[0], spec, fold_input=inp_p, refeaturise=_feat)

  # 1) No padded query slot in struct/ may remain live.
  ref_flat = np.asarray(batch['struct/ref_mask']).astype(bool).reshape(-1)
  q_idx = np.asarray(batch['struct/token_atoms_to_queries:gather_idxs'])
  q_mask = np.asarray(batch['struct/token_atoms_to_queries:gather_mask']).astype(bool)
  leaked = q_mask & ~ref_flat[np.clip(q_idx, 0, ref_flat.size - 1)]
  assert int(leaked.sum()) == 0
  assert int(q_mask.sum()) == int(ref_flat.sum())

  # 2) struct/aatype must match residue-level _ccd_restype (PCA -> GLN, not AF3 parent GLU).
  gln_idx = residue_names.POLYMER_TYPES_ORDER_WITH_UNKNOWN_AND_GAP['GLN']
  parent = np.asarray(batch['structbook/parent_residue_idx'])
  s_mask = np.asarray(batch['struct/seq_mask']).astype(bool)
  s_aatype = np.asarray(batch['struct/aatype'])
  r_aatype = np.asarray(batch['aatype'])
  np.testing.assert_array_equal(s_aatype[s_mask], r_aatype[parent[s_mask]])
  assert int(s_aatype[0]) == gln_idx


# ---------------------------------------------------------------------------
# J09: Single-atom ion/water ligands (CA, HOH, NH4) keep own ref_pos, not UNK backbone
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('lig_code,atom_name', [('CA', 'CA'), ('HOH', 'O'), ('NH4', 'N')])
@pytest.mark.parametrize('model_name', ['chai1', 'esmfold2', 'intellifold2'])
def test_j09_single_atom_ligand_ref_pos_not_overwritten_by_unk_backbone(
    lig_code, atom_name, model_name,
):
  ccd = decoded_ccd.get_ccd()
  spec = model_registry.get(model_name)
  inp = fi.Input(
      name=f'j09_{model_name}_{lig_code}',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(
              id='A', sequence='AXSA', ptms=(), unpaired_msa='', paired_msa='', templates=(),
          ),
          fi.Ligand(id='B', ccd_ids=[lig_code]),
      ),
  )
  inp_p = model_features.prepare_input(inp, spec, ccd=ccd)
  raw = featurisation.featurise_input(
      fold_input=inp_p,
      buckets=(32,),
      ccd=ccd,
      verbose=False,
      **model_registry.featurise_kwargs(spec),
  )[0]
  is_lig = np.asarray(raw['is_ligand']).astype(bool)
  raw_mask = np.asarray(raw['ref_mask']).astype(bool)
  raw_lig_pos = np.array(raw['ref_pos'])[is_lig][raw_mask[is_lig]]

  conf_table = {
      'chai1': chai1_conformers.as_conformers()['UNK'],
      'esmfold2': esmfold2_ref_pos.as_conformers()['UNK'],
      'intellifold2': intellifold2_conformers.as_conformers()['UNK'],
  }[model_name]
  unk_atom_pos = conf_table[1][list(conf_table[0]).index(atom_name)]

  applied = model_features.apply(raw, spec, fold_input=inp_p, seed=1)
  mask = np.asarray(applied['ref_mask']).astype(bool)
  lig_pos = np.asarray(applied['ref_pos'])[is_lig][mask[is_lig]]

  if model_name in ('esmfold2', 'chai1'):
    np.testing.assert_allclose(lig_pos, raw_lig_pos, atol=1e-6)
    assert np.linalg.norm(lig_pos[0] - unk_atom_pos) > 0.1
  else:
    # For intellifold2, _override_ref_conformers runs before a single global rigid transform.
    # Verify directly on _override_ref_conformers that the ligand stays at raw_lig_pos, not UNK.
    raw2 = featurisation.featurise_input(
        fold_input=inp_p,
        buckets=(32,),
        ccd=ccd,
        verbose=False,
        **model_registry.featurise_kwargs(spec),
    )[0]
    before = np.array(raw2['ref_pos'])[is_lig][raw_mask[is_lig]]
    model_features._override_ref_conformers(raw2, intellifold2_conformers.as_conformers())
    after = np.asarray(raw2['ref_pos'])[is_lig][raw_mask[is_lig]]
    np.testing.assert_allclose(after, before, atol=1e-6)


# ---------------------------------------------------------------------------
# J10: BioEmu2 _dihedral collinear NaN gradient + cyclic_period(chains=True) on ligands
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'coords',
    [
        # Collinear (i, j, k)
        np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0]]], np.float32),
        # Collinear (j, k, l)
        np.array([[[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]], np.float32),
        # All 4 collinear
        np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]], np.float32),
        # Coincident j == k
        np.array([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 1.0, 0.0]]], np.float32),
    ],
)
def test_j10_bioemu2_dihedral_gradient_finite_on_degenerate_atoms(coords):
  idx = jnp.array([[0], [1], [2], [3]], dtype=jnp.int32)
  val, grad = jax.value_and_grad(lambda c: bioemu2_steering._dihedral(c, idx).sum())(jnp.asarray(coords))
  assert np.isfinite(np.asarray(val)).all()
  assert np.isfinite(np.asarray(grad)).all()


def test_j10_cyclic_period_true_does_not_wrap_nonpolymer_ligands():
  ccd = decoded_ccd.get_ccd()
  inp = fi.Input(
      name='j10_cyclic_lig',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(
              id='A', sequence='AGSAV', ptms=(), unpaired_msa='', paired_msa='', templates=(),
          ),
          fi.Ligand(id='B', ccd_ids=['ATP']),
      ),
  )
  batch = featurisation.featurise_input(
      fold_input=inp, buckets=(64,), ccd=ccd, verbose=False,
  )[0]
  model_features.cyclic_period(batch, chains=True, fold_input=inp)
  period = np.asarray(batch['cyclic_period'])
  is_prot = np.asarray(batch['is_protein']).astype(bool)
  is_lig = np.asarray(batch['is_ligand']).astype(bool)
  assert (period[is_prot] == 5).all()
  assert (period[is_lig] == 0).all()


@pytest.mark.parametrize('own_residue_only', [False, True])
def test_j09_j10_water_excluded_from_override_and_cyclic_period(own_residue_only):
  # HOH has is_ligand=False, is_water=True, aatype=20 ('UNK'), atom 'O'.
  o_chars = np.zeros((1, 1, 4), np.int32)
  o_chars[0, 0, 0] = ord('O') - 32
  orig_pos = np.array([[[0.25, -0.5, 0.75]]], np.float32)
  batch = {
      'asym_id': np.array([1], np.int32),
      'residue_index': np.array([1], np.int32),
      'aatype': np.array([20], np.int32),
      'is_ligand': np.array([0], np.int32),
      'is_water': np.array([1], np.int32),
      'ref_pos': orig_pos.copy(),
      'ref_mask': np.array([[1]], np.int32),
      'ref_atom_name_chars': o_chars,
  }
  model_features._override_ref_conformers(
      batch, chai1_conformers.as_conformers(), own_residue_only=own_residue_only
  )
  np.testing.assert_allclose(batch['ref_pos'], orig_pos, atol=1e-6)
  model_features.cyclic_period(batch, chains=True)
  assert int(batch['cyclic_period'][0]) == 0
