"""Regression tests for OFold red-team findings J01-J06."""

import dataclasses
import json
import os
from unittest import mock

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alphafold3.common import folding_input as fi
from alphafold3.constants import decoded_ccd
from alphafold3.data import featurisation
from alphafold3.model import model as af3_model
from alphafold3.model import model_registry
from alphafold3.model.network import ofold as ofold_network
from alphafold3.model.pipeline import model_features
from alphafold3.model.pipeline import ofold_features as of


_DUMMY_STAR_CCD = """data_DUM
_chem_comp.id DUM
_chem_comp.name DUMMY
_chem_comp.type non-polymer
_chem_comp.formula "C1"
_chem_comp.mon_nstd_parent_comp_id ?
_chem_comp.pdbx_synonyms ?
_chem_comp.formula_weight 12.011
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
DUM C1 C 0 N 0.000 0.000 0.000
DUM R1 * 0 N 1.500 0.000 0.000
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
DUM C1 R1 SING N
"""


_USER_PARENT_CCD = """data_Z99
_chem_comp.id Z99
_chem_comp.name Z99_TRP
_chem_comp.type "L-peptide linking"
_chem_comp.formula "C3 N1 O2"
_chem_comp.mon_nstd_parent_comp_id TRP
_chem_comp.pdbx_synonyms ?
_chem_comp.formula_weight 82.0
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
Z99 N N 0 N -1.458 0.000 0.000
Z99 CA C 0 N 0.000 0.000 0.000
Z99 C C 0 N 0.500 1.400 0.000
Z99 O O 0 N 1.700 1.600 0.000
Z99 CB C 0 N 0.500 -0.750 -1.200
Z99 OXT O 0 Y -0.300 2.400 0.000
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
Z99 N CA SING N
Z99 CA C SING N
Z99 C O DOUB N
Z99 CA CB SING N
Z99 C OXT SING N
"""


def _template_mmcif_with_leading_mg(res_names=('ALA', 'GLY', 'SER', 'VAL', 'LEU')) -> str:
  """Multi-chain mmCIF whose first _atom_site chain is HETATM MG (chain A) before protein chain B."""
  poly_seq_lines = [
      f'2 {i} {rn} n' for i, rn in enumerate(res_names, start=1)
  ]
  atom_lines = [
      'HETATM 1 MG MG . MG A 1 . ? 10.000 10.000 10.000 1.00 10.00 ? 1 MG A MG 1',
  ]
  atom_id = 2
  for i, rn in enumerate(res_names, start=1):
    x0 = float(i) * 3.8
    for an, sym, dx, dy, dz in (
        ('N', 'N', -1.2, 0.0, 0.0),
        ('CA', 'C', 0.0, 0.0, 0.0),
        ('C', 'C', 1.2, 0.5, 0.0),
        ('CB', 'C', 0.0, -1.2, 0.8),
    ):
      if rn == 'GLY' and an == 'CB':
        continue
      atom_lines.append(
          f'ATOM {atom_id} {sym} {an} . {rn} B 2 {i} ? '
          f'{x0 + dx:.3f} {dy:.3f} {dz:.3f} 1.00 10.00 ? {i} {rn} B {an} 1'
      )
      atom_id += 1
  return '\n'.join([
      'data_tmpl',
      '_entry.id tmpl',
      '_pdbx_audit_revision_history.revision_date 2020-01-01',
      'loop_',
      '_entity.id',
      '_entity.type',
      '1 non-polymer',
      '2 polymer',
      'loop_',
      '_entity_poly.entity_id',
      '_entity_poly.type',
      '_entity_poly.pdbx_strand_id',
      '2 "polypeptide(L)" B',
      'loop_',
      '_entity_poly_seq.entity_id',
      '_entity_poly_seq.num',
      '_entity_poly_seq.mon_id',
      '_entity_poly_seq.hetero',
      *poly_seq_lines,
      'loop_',
      '_struct_asym.id',
      '_struct_asym.entity_id',
      'A 1',
      'B 2',
      'loop_',
      '_atom_site.group_PDB',
      '_atom_site.id',
      '_atom_site.type_symbol',
      '_atom_site.label_atom_id',
      '_atom_site.label_alt_id',
      '_atom_site.label_comp_id',
      '_atom_site.label_asym_id',
      '_atom_site.label_entity_id',
      '_atom_site.label_seq_id',
      '_atom_site.pdbx_PDB_ins_code',
      '_atom_site.Cartn_x',
      '_atom_site.Cartn_y',
      '_atom_site.Cartn_z',
      '_atom_site.occupancy',
      '_atom_site.B_iso_or_equiv',
      '_atom_site.pdbx_formal_charge',
      '_atom_site.auth_seq_id',
      '_atom_site.auth_comp_id',
      '_atom_site.auth_asym_id',
      '_atom_site.auth_atom_id',
      '_atom_site.pdbx_PDB_model_num',
      *atom_lines,
      '#',
  ])


# ---------------------------------------------------------------------------
# J01: Element 'X' crashes RDKit; dummy atom '*' wraps to Z=128
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('ccd_code', ['ASX', 'GLX', 'UNX'])
def test_j01_element_x_does_not_crash_and_encodes_zero_element(ccd_code):
  ccd = decoded_ccd.get_ccd()
  inp = fi.Input(
      name=f'j01_{ccd_code}',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(id='A', sequence='AGSA', ptms=(), unpaired_msa='', paired_msa='', templates=()),
          fi.Ligand(id='B', ccd_ids=[ccd_code]),
      ),
  )
  feats, keys = of.featurise(inp, ccd, augment=False, seed=0)
  elem_block = feats['atom_features'][:, 1 : 1 + of.ELEMENT_VOCAB]
  d = ccd[ccd_code]
  x_names = {
      n.strip()
      for n, s in zip(d['_chem_comp_atom.atom_id'], d['_chem_comp_atom.type_symbol'])
      if s.strip().upper() == 'X'
  }
  assert x_names
  x_indices = [i for i, (c, _, name) in enumerate(keys) if c == 'B' and name in x_names]
  assert x_indices
  for idx in x_indices:
    np.testing.assert_array_equal(elem_block[idx], np.zeros(of.ELEMENT_VOCAB, np.float32))


def test_j01_dummy_star_atom_encodes_zero_not_z128():
  ccd = decoded_ccd.get_ccd(user_ccd=_DUMMY_STAR_CCD)
  inp = fi.Input(
      name='j01_star',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(id='A', sequence='AGSA', ptms=(), unpaired_msa='', paired_msa='', templates=()),
          fi.Ligand(id='B', ccd_ids=['DUM']),
      ),
      user_ccd=_DUMMY_STAR_CCD,
  )
  feats, keys = of.featurise(inp, ccd, augment=False, seed=0)
  r1_idx = keys.index(('B', 1, 'R1'))
  elem_row = feats['atom_features'][r1_idx, 1 : 1 + of.ELEMENT_VOCAB]
  assert elem_row[-1] == 0.0
  np.testing.assert_array_equal(elem_row, np.zeros(of.ELEMENT_VOCAB, np.float32))


# ---------------------------------------------------------------------------
# J02: _template_chain selects first polymer chain and respects user_ccd
# ---------------------------------------------------------------------------

def test_j02_template_skips_leading_hetatm_chain_and_uses_user_ccd():
  mmcif = _template_mmcif_with_leading_mg(('ALA', 'Z99', 'SER', 'VAL', 'LEU'))
  ccd = decoded_ccd.get_ccd(user_ccd=_USER_PARENT_CCD)
  tmpl = fi.Template(mmcif=mmcif, query_to_template_map={0: 0, 1: 1, 2: 2, 3: 3, 4: 4})
  inp = fi.Input(
      name='j02_tmpl',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(
              id='A',
              sequence='AWSVL',
              ptms=(),
              unpaired_msa='',
              paired_msa='',
              templates=(tmpl,),
          ),
      ),
      user_ccd=_USER_PARENT_CCD,
  )
  feats, _ = of.featurise(inp, ccd, augment=False, seed=0)
  tmpl_out = feats['template']
  assert tmpl_out['residue_type_ids'][0, 1] == of.TOKEN_INDEX['W']
  assert tmpl_out['pseudo_beta_mask'][0].sum() > 0


def test_j02_template_out_of_range_index_raises_value_error():
  mmcif = _template_mmcif_with_leading_mg(('ALA', 'GLY', 'SER', 'VAL', 'LEU'))
  ccd = decoded_ccd.get_ccd()
  tmpl = fi.Template(mmcif=mmcif, query_to_template_map={0: 0, 1: 9})
  inp = fi.Input(
      name='j02_oob',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(
              id='A',
              sequence='AGSVL',
              ptms=(),
              unpaired_msa='',
              paired_msa='',
              templates=(tmpl,),
          ),
      ),
  )
  with pytest.raises(ValueError, match='out of range'):
    of.featurise(inp, ccd, augment=False, seed=0)


# ---------------------------------------------------------------------------
# J03: _msa_features comment/annotation-only A3M, pairedMsa-only, width check, num_msa
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'a3m',
    [
        '# comment only\n; semicolon comment\n\n',
        '>ss_pred\nCCCCC\n>aa_consensus\nAGSVL\n',
    ],
)
def test_j03_comment_or_annotation_only_a3m_does_not_crash(a3m):
  ccd = decoded_ccd.get_ccd()
  inp = fi.Input(
      name='j03_empty_a3m',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(
              id='A', sequence='AGSVL', ptms=(), unpaired_msa=a3m, paired_msa='', templates=(),
          ),
      ),
  )
  feats, _ = of.featurise(inp, ccd, augment=False, seed=0)
  assert feats['msa_tokens'].shape == (1, 5)


def test_j03_paired_msa_only_heteromer_is_preserved():
  ccd = decoded_ccd.get_ccd()
  inp = fi.Input(
      name='j03_paired_only',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(
              id='A',
              sequence='AGSVL',
              ptms=(),
              unpaired_msa='',
              paired_msa='>qA\nAGSVL\n>p1\nAGSIL\n>p2\nTGSVL\n',
              templates=(),
          ),
          fi.ProteinChain(
              id='B',
              sequence='MKLAG',
              ptms=(),
              unpaired_msa='',
              paired_msa='>qB\nMKLAG\n>p1\nMKLVG\n>p2\nIKLAG\n',
              templates=(),
          ),
      ),
  )
  feats, _ = of.featurise(inp, ccd, augment=False, seed=0)
  assert feats['msa_tokens'].shape[0] == 3
  assert feats['msa_tokens'][1, 3] == of.TOKEN_INDEX['I']
  assert feats['msa_tokens'][1, 8] == of.TOKEN_INDEX['V']


@pytest.mark.parametrize(
    'unpaired,paired',
    [
        ('>q\nAGSV\n>h\nAGST\n', ''),
        ('>q\nAGSVL\n', '>q\nAGSV\n>h\nAGST\n'),
    ],
)
def test_j03_misaligned_msa_width_raises_value_error(unpaired, paired):
  ccd = decoded_ccd.get_ccd()
  inp = fi.Input(
      name='j03_width',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(
              id='A', sequence='AGSVL', ptms=(), unpaired_msa=unpaired, paired_msa=paired, templates=(),
          ),
      ),
  )
  with pytest.raises(ValueError, match='width'):
    of.featurise(inp, ccd, augment=False, seed=0)


def test_j03_apply_forwards_num_msa_to_ofold_max_msa_depth():
  ccd = decoded_ccd.get_ccd()
  rows = ['>q\nAGSVL'] + [f'>h{i}\nAGSV' + 'ACDEFGHIKLMNPQRSTVWY'[i % 20] for i in range(12)]
  inp = fi.Input(
      name='j03_num_msa',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(
              id='A',
              sequence='AGSVL',
              ptms=(),
              unpaired_msa='\n'.join(rows) + '\n',
              paired_msa='',
              templates=(),
          ),
      ),
  )
  spec = model_registry.get('ofold')
  raw = featurisation.featurise_input(
      fold_input=inp, buckets=(16,), ccd=ccd, verbose=False, **model_registry.featurise_kwargs(spec),
  )[0]
  applied = model_features.apply(raw, spec, fold_input=inp, seed=1, num_msa=4)
  assert applied['ofold/msa_tokens'].shape[0] <= 4


# ---------------------------------------------------------------------------
# J04: ofold confidence bridge pTM/PDE inflation, embeddings/distogram, trajectory
# ---------------------------------------------------------------------------

def test_j04_ofold_confidence_bridge_embeddings_distogram_and_trajectory():
  ccd = decoded_ccd.get_ccd()
  # Protein (4 residues) + free TRP ligand (14 AF3 tokens -> 1 OFold token).
  inp = fi.Input(
      name='j04_bridge',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(
              id='A', sequence='AGSV', ptms=(), unpaired_msa='', paired_msa='', templates=(),
          ),
          fi.Ligand(id='B', ccd_ids=['TRP']),
      ),
  )
  spec = model_registry.get('ofold')
  raw = featurisation.featurise_input(
      fold_input=inp, buckets=(32,), ccd=ccd, verbose=False, **model_registry.featurise_kwargs(spec),
  )[0]
  batch = model_features.apply(raw, spec, fold_input=inp, seed=1)

  T = int(batch['ofold/token_mask'].shape[0])
  A = int(batch['ofold/atom_mask'].shape[0])
  # Sanity: AF3 atomizes free TRP into 15 tokens, OFold keeps it as 1 token (T=5 vs 19 AF3 tokens).
  assert T == 5
  assert int(batch['seq_mask'].sum()) == 19

  # Controlled PAE/PDE logits on native T tokens:
  # bin 0 (0.25 A) on diagonal, bin 50 (~25.25 A) off-diagonal -> very low true pTM!
  pae_native = np.full((T, T, 64), -20.0, dtype=np.float32)
  pde_native = np.full((T, T, 64), -20.0, dtype=np.float32)
  for i in range(T):
    for j in range(T):
      pae_native[i, j, 0 if i == j else 50] = 20.0
      pde_native[i, j, 0 if i == j else 40] = 20.0
  plddt_native = np.zeros((A, 50), dtype=np.float32)
  resolved_native = np.zeros((A, 2), dtype=np.float32)

  s_native = np.arange(T * 8, dtype=np.float32).reshape(T, 8)
  z_native = np.arange(T * T * 4, dtype=np.float32).reshape(T, T, 4)
  d_native = np.zeros((T, T, 64), dtype=np.float32)
  d_native[..., 5] = 10.0

  cfg = af3_model.Model.Config()
  cfg.global_config.model = 'ofold'
  cfg.num_recycles = 0
  cfg.return_embeddings = True
  cfg.return_distogram = True
  cfg.heads.diffusion.eval.num_samples = 1
  cfg.heads.diffusion.eval.steps = 2
  cfg.heads.diffusion.eval.return_trajectory = True

  with (
      mock.patch.object(ofold_network.OFold, 'params', return_value={'coordinate_denoiser': {}}),
      mock.patch.object(ofold_network, 'routing_context', return_value=(None, None, None)),
      mock.patch.object(
          ofold_network,
          'trunk_init',
          return_value=(jnp.zeros((T, 8)), jnp.asarray(s_native), jnp.asarray(z_native), None),
      ),
      mock.patch.object(
          ofold_network, 'trunk_pass', return_value=(jnp.asarray(s_native), jnp.asarray(z_native)),
      ),
      mock.patch.object(ofold_network, 'distogram', return_value=jnp.asarray(d_native)),
      mock.patch.object(ofold_network, 'denoise_context', return_value=None),
      mock.patch.object(
          ofold_network, 'denoise', side_effect=lambda pd, f, ctx, x, nl, r, q, k: jnp.zeros_like(x),
      ),
      mock.patch.object(
          ofold_network,
          'confidence',
          return_value=(
              jnp.asarray(plddt_native),
              jnp.asarray(pae_native),
              jnp.asarray(pde_native),
              jnp.asarray(resolved_native),
          ),
      ),
  ):
    def _fwd(b, k):
      return af3_model.Model(cfg)(b, k)

    fn = hk.transform(_fwd)
    jbatch = {
        k: jnp.asarray(v) if isinstance(v, np.ndarray) and v.dtype != object else v
        for k, v in batch.items()
    }
    params = fn.init(jax.random.PRNGKey(0), jbatch, jax.random.PRNGKey(0))
    result = fn.apply(params, jax.random.PRNGKey(0), jbatch, jax.random.PRNGKey(0))

  # 1) Embeddings and distogram must be populated in AF3-token layout.
  num_af3 = int(batch['seq_mask'].sum())
  assert 'single_embeddings' in result
  assert 'pair_embeddings' in result
  assert 'distogram' in result['distogram']
  assert 'bin_edges' in result['distogram']
  assert result['distogram']['bin_edges'].shape == (63,)
  assert result['single_embeddings'][:num_af3].shape == (num_af3, 8)
  assert result['pair_embeddings'][:num_af3, :num_af3].shape == (num_af3, num_af3, 4)
  assert result['distogram']['distogram'][:num_af3, :num_af3].shape == (num_af3, num_af3, 64)

  # 2) Trajectory must be remapped to AF3 (steps, samples, N_af3, max_atoms, 3).
  traj = result['diffusion_samples']['trajectory']
  n_af3, max_atoms = batch['ofold/af3_index'].shape
  assert traj.shape == (2, 1, n_af3, max_atoms, 3)

  # 3) Native pTM and average_pde must NOT be inflated by the 14x duplicated TRP token.
  # True 5-token pTM: 1 diagonal entry (~0.799) + 4 off-diagonal (~0.0004) divided by 5 -> ~0.16.
  # Duplicated 18-token pTM had 14 diagonal copies out of 18 -> ~0.78!
  result = jax.tree_util.tree_map(np.asarray, result)
  result['__identifier__'] = 'test'
  inf = list(af3_model.Model.get_inference_result(batch=batch, result=result, model_name='ofold'))[0]
  assert inf.metadata['ptm'] < 0.25, f"pTM inflated by duplicate tokens: {inf.metadata['ptm']}"

  # True native average_pde: (5*0.25 + 20*20.25) / 25 = 16.25; duplicated 18-token was ~6.3.
  assert abs(float(result['average_pde'][0]) - 16.25) < 0.5


# ---------------------------------------------------------------------------
# J05: XLE atomizes into >1 tokens and preserves all internal token_bonds
# ---------------------------------------------------------------------------

def test_j05_xle_preserves_internal_token_bonds():
  ccd = decoded_ccd.get_ccd()
  inp = fi.Input(
      name='j05_xle',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(
              id='A',
              sequence='AGSA',
              ptms=(('XLE', 2),),
              unpaired_msa='',
              paired_msa='',
              templates=(),
          ),
      ),
  )
  feats, keys = of.featurise(inp, ccd, augment=False, seed=0)
  xle_atoms = [i for i, (_, rid, _) in enumerate(keys) if rid == 2]
  xle_tokens = sorted({int(feats['atom_to_token'][i]) for i in xle_atoms})
  assert len(xle_tokens) > 1
  sub = feats['token_bonds'][np.ix_(xle_tokens, xle_tokens)]
  # At least a spanning tree of internal bonds (len - 1 undirected edges -> 2*(len - 1) entries).
  assert int(sub.sum()) >= 2 * (len(xle_tokens) - 1)


# ---------------------------------------------------------------------------
# J06: model_residue_numbering / crop gaps + shard path traversal guard
# ---------------------------------------------------------------------------

def test_j06_model_residue_numbering_and_crop_gap_leaving_atoms():
  ccd = decoded_ccd.get_ccd()
  inp = fi.Input(
      name='j06_crop',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(
              id='A', sequence='AGA', ptms=(), unpaired_msa='', paired_msa='', templates=(),
          ),
      ),
      residue_numbering={'A': (3, 6, 9)},
      model_residue_numbering={'A': (1, 2, 5)},
  )
  feats, keys = of.featurise(inp, ccd, augment=False, seed=0)
  np.testing.assert_array_equal(feats['residue_index'], [0, 1, 4])
  # Residue 3 -> 6 is contiguous (1 -> 2), so residue 3 drops OXT.
  assert ('A', 3, 'OXT') not in keys
  # Residue 6 -> 9 crosses a crop gap (2 -> 5), so residue 6 keeps OXT.
  assert ('A', 6, 'OXT') in keys
  # Terminal residue 9 keeps OXT.
  assert ('A', 9, 'OXT') in keys


@pytest.mark.parametrize(
    'weight_map',
    [
        {'a.weight': '../escape.safetensors'},
        {'a.weight': '/tmp/escape.safetensors'},
        {'a.weight': ''},
        {'a.weight': '.'},
        {'a.weight': './'},
        {'a.weight': 'ok.safetensors', 'b.weight': 123},
        {'a.weight': None},
    ],
)
def test_j06_converter_rejects_shard_path_traversal(tmp_path, weight_map, monkeypatch):
  import sys
  import types
  from converters import ofold as ofold_conv

  fake_st = types.ModuleType('safetensors')
  fake_st_np = types.ModuleType('safetensors.numpy')
  fake_st_np.load_file = lambda path: {'leaked': np.zeros(1)}
  monkeypatch.setitem(sys.modules, 'safetensors', fake_st)
  monkeypatch.setitem(sys.modules, 'safetensors.numpy', fake_st_np)

  ckpt = tmp_path / 'ckpt'
  ckpt.mkdir()
  (ckpt / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weight_map}))
  with pytest.raises(ValueError, match='shard'):
    ofold_conv.load_state_dict(ckpt)


def test_j06_converter_accepts_hf_hub_snapshot_blob_symlinks(tmp_path, monkeypatch):
  import sys
  import types
  from converters import ofold as ofold_conv

  loaded = []
  fake_st = types.ModuleType('safetensors')
  fake_st_np = types.ModuleType('safetensors.numpy')
  fake_st_np.load_file = lambda path: (loaded.append(path), {'a.weight': np.ones(2, np.float32)})[1]
  monkeypatch.setitem(sys.modules, 'safetensors', fake_st)
  monkeypatch.setitem(sys.modules, 'safetensors.numpy', fake_st_np)

  blobs = tmp_path / 'blobs'
  blobs.mkdir()
  blob = blobs / ('a' * 64)
  blob.write_bytes(b'')
  snap = tmp_path / 'snapshots' / 'rev1'
  snap.mkdir(parents=True)
  os.symlink(os.path.relpath(blob, snap), snap / 'model-00001.safetensors')
  (snap / 'model.safetensors.index.json').write_text(
      json.dumps({'weight_map': {'a.weight': 'model-00001.safetensors'}})
  )
  sd = ofold_conv.load_state_dict(snap)
  assert 'a.weight' in sd
  assert loaded == [str(snap / 'model-00001.safetensors')]
