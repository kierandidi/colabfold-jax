"""Regression tests for Wave 5D red-team and Wave 5F parity findings."""

from __future__ import annotations

import datetime
import io
import pathlib
import types
from unittest import mock

from alphafold3.common import folding_input
from alphafold3.common import output_cif
from alphafold3.constants import chemical_components
from alphafold3.constants import decoded_ccd
from alphafold3.constants import mmcif_names
from alphafold3.constants import residue_names
from alphafold3.cpp import cif_dict
from alphafold3.data import featurisation
from alphafold3.data import parsers
from alphafold3.data import templates
from alphafold3.model import confidences
from alphafold3.model import features
from alphafold3.model import model_registry
from alphafold3.model import msa_pairing
from alphafold3.model.atom_layout import atom_layout
from alphafold3.model.components import attention
from alphafold3.model.network import atom_cross_attention
from alphafold3.model.network import diffusion_head
from alphafold3.model.pipeline import model_features
from alphafold3.model.scoring import chirality
from alphafold3.structure import bioassemblies
from alphafold3.structure import mmcif
from converters import helico
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import rdkit.Chem as rd_chem


# ---------------------------------------------------------------------------
# W5J-01: _cudnn_dot_product_attention odd-length masking, 2D mask, fp16 bias
# ---------------------------------------------------------------------------


def _ref_attention(q, k, v, *, mask=None, bias=None, scale=None):
  q32 = q.astype(jnp.float32)
  k32 = k.astype(jnp.float32)
  v32 = v.astype(jnp.float32)
  s = scale if scale is not None else float(q.shape[-1]) ** -0.5
  logits = jnp.einsum('...qhd,...khd->...hqk', q32, k32) * s
  if bias is not None:
    logits = logits + bias.astype(jnp.float32)
  if mask is not None:
    logits = jnp.where(mask, logits, -1e9)
  probs = jax.nn.softmax(logits, axis=-1)
  return jnp.einsum('...hqk,...khd->...qhd', probs, v32).astype(q.dtype)


@pytest.mark.parametrize(
    'case',
    [
        'unmasked_odd_4d',
        'unmasked_odd_3d',
        'key_broadcast_bias',
        'mask_2d_odd',
        'fp16_bias',
    ],
)
def test_w5j01_cudnn_attention_odd_padding(case: str) -> None:
  captured: dict[str, object] = {}

  def fake_dpa(q, k, v, *, mask=None, bias=None, implementation=None, scale=None):
    captured['q_shape'] = q.shape
    captured['mask'] = mask
    captured['bias'] = bias
    return _ref_attention(q, k, v, mask=mask, bias=bias, scale=scale)

  rng = np.random.default_rng(7)
  dtype = jnp.float16 if case == 'fp16_bias' else jnp.bfloat16
  shape = (5, 4, 16) if case == 'unmasked_odd_3d' else (1, 5, 4, 16)
  q = jnp.asarray(rng.normal(-2.0, 0.5, shape), dtype=dtype)
  k = jnp.asarray(rng.normal(2.0, 0.5, shape), dtype=dtype)
  v = jnp.asarray(np.full(shape, 5.0), dtype=dtype)

  mask = None
  bias = None
  if case == 'key_broadcast_bias':
    bias = jnp.asarray(rng.normal(0.0, 0.2, (1, 1, 5, 1)), dtype=dtype)
  elif case == 'mask_2d_odd':
    mask = jnp.ones((1, 1, 5, 5), dtype=bool)
  elif case == 'fp16_bias':
    bias = jnp.asarray(rng.normal(0.0, 0.2, (1, 4, 5, 5)), dtype=dtype)

  expected = _ref_attention(q, k, v, mask=mask, bias=bias)
  with mock.patch.object(attention, 'tokamax') as mock_tokamax:
    mock_tokamax.dot_product_attention.side_effect = fake_dpa
    out = attention.dot_product_attention(
        q, k, v, mask=mask, bias=bias, implementation='cudnn'
    )

  assert out.shape == expected.shape
  np.testing.assert_allclose(
      np.asarray(out, dtype=np.float32),
      np.asarray(expected, dtype=np.float32),
      atol=2e-2,
  )
  if captured['mask'] is not None:
    assert captured['mask'].ndim == q.ndim
  if case == 'fp16_bias':
    padded_bias = np.asarray(captured['bias'], dtype=np.float32)
    assert np.all(np.isfinite(padded_bias))


# ---------------------------------------------------------------------------
# W5J-02: _horn_rotation Jacobi sweep at theta == 0.0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'rot_matrix',
    [
        np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32),
        np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32),
        np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float32),
        np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=np.float32),
        np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
    ],
)
def test_w5j02_horn_rotation_exact_symmetries(rot_matrix: np.ndarray) -> None:
  rng = np.random.default_rng(42)
  x = rng.normal(size=(32, 3)).astype(np.float32)
  y = x @ rot_matrix.T
  h = y.T @ x
  r_est = np.asarray(diffusion_head._horn_rotation(jnp.asarray(h)))
  np.testing.assert_allclose(r_est, rot_matrix, atol=1e-4)


# ---------------------------------------------------------------------------
# W5J-03 & W5J-09: DNA template gap encoding & _filter_hits(max_hits=0)
# ---------------------------------------------------------------------------


def test_w5j03_dna_template_gap_encoded_as_gap() -> None:
  gap_idx = residue_names.POLYMER_TYPES_ORDER_WITH_UNKNOWN_AND_GAP[
      residue_names.GAP
  ]
  unk_idx = residue_names.POLYMER_TYPES_ORDER_WITH_UNKNOWN_AND_GAP[
      residue_names.UNK_NUCLEIC_ONE_LETTER
  ]
  encoded = templates._encode_restype(mmcif_names.DNA_CHAIN, 'A-GN')
  assert encoded[1] == gap_idx
  assert encoded[3] == unk_idx


@pytest.mark.parametrize('max_hits,expected_len', [(0, 0), (-1, 0), (1, 1), (None, 3)])
def test_w5j09_filter_hits_max_hits_zero(
    max_hits: int | None, expected_len: int
) -> None:
  hits = [
      types.SimpleNamespace(
          output_templates_sequence=f'SEQ{i}', keep=lambda **_: True
      )
      for i in range(3)
  ]
  out = templates._filter_hits(
      hits=hits,
      release_date_cutoff=datetime.date(2025, 1, 1),
      max_subsequence_ratio=None,
      min_align_ratio=None,
      min_hit_length=None,
      deduplicate_sequences=False,
      max_hits=max_hits,
  )
  assert len(out) == expected_len


def test_w5j09_msa_pairing_edge_cases() -> None:
  unpaired = np.zeros((20, 4), dtype=np.int32)
  paired = np.zeros((15, 4), dtype=np.int32)
  u_size, p_size = msa_pairing.choose_paired_unpaired_msa_crop_sizes(
      unpaired_msa=unpaired,
      paired_msa=paired,
      total_msa_crop_size=10,
      max_paired_sequences=12,
  )
  assert int(u_size) == 0
  assert int(p_size) == 10

  chains = [{'asym_id': np.array([1.0]), 'msa_all_seq': np.zeros((3, 4))}]
  out = msa_pairing.remove_all_gapped_rows_from_all_seqs(chains, asym_ids=[99.0])
  assert out is chains


# ---------------------------------------------------------------------------
# W5J-04: helico_to_vendor(verify=True) catches zero, NaN, sign-flip, flat NaN
# ---------------------------------------------------------------------------


class _FakeTensor:

  def __init__(self, arr: np.ndarray) -> None:
    self._arr = np.asarray(arr, dtype=np.float32)
    self.shape = self._arr.shape

  def float(self) -> '_FakeTensor':
    return self

  def numpy(self) -> np.ndarray:
    return self._arr


@pytest.mark.parametrize('corrupt_kind', ['zero', 'nan', 'neg', 'flat_nan', 'flat_far'])
def test_w5j04_helico_verify_rejects_corrupt_tensors(
    tmp_path: pathlib.Path, corrupt_kind: str
) -> None:
  src_dir = tmp_path / 'src' / 'helico'
  src_dir.mkdir(parents=True)
  (src_dir / 'load_protenix.py').write_text(
      'def build_mapping(ven): return {"linear.weight": "h_linear.weight", "flat.weight": "h_flat.weight"}\n'
      'def build_pairformer_mapping(ven): return {}, {}\n'
      'def build_msa_mapping(ven): return {}, {}\n'
      'def build_trunk_init_mapping(ven): return {}\n'
      'def build_input_embedder_mapping(ven): return {}\n'
      'def build_template_mapping(ven): return {}, {}\n'
      'def build_confidence_mapping(ven): return {}, {}\n'
      'def build_distogram_mapping(ven): return {}\n'
  )
  rng = np.random.default_rng(0)
  v_w = rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float32)
  v_f = np.ones((16,), dtype=np.float32)
  ven = {'linear.weight': _FakeTensor(v_w), 'flat.weight': _FakeTensor(v_f)}

  h_w, h_f = v_w.copy(), v_f.copy()
  if corrupt_kind == 'zero':
    h_w = np.zeros_like(v_w)
  elif corrupt_kind == 'nan':
    h_w[0, 0] = np.nan
  elif corrupt_kind == 'neg':
    h_w = -v_w
  elif corrupt_kind == 'flat_nan':
    h_f = np.full_like(v_f, np.nan)
  elif corrupt_kind == 'flat_far':
    h_f = np.full_like(v_f, 100.0)

  hel = {'h_linear.weight': _FakeTensor(h_w), 'h_flat.weight': _FakeTensor(h_f)}
  with pytest.raises(ValueError, match='rebuilt tensors do not look like'):
    helico.helico_to_vendor(hel, ven, str(tmp_path), verify=True)


# ---------------------------------------------------------------------------
# W5J-05 & W5J-11: confidences.py reduce_chain_pair & windowed SASA
# ---------------------------------------------------------------------------


def test_w5j05_reduce_chain_pair_min_returns_nan_without_1e8_sentinel() -> None:
  mono = np.array([[[2.5]]])
  ichain, xchain = confidences.reduce_chain_pair(
      chain_pair_met=mono,
      num_chain_tokens=np.array([10]),
      agg_over_col=True,
      agg_type='min',
      weight_method='per_chain',
  )
  np.testing.assert_allclose(ichain, [[2.5]])
  assert np.isnan(xchain[0, 0])

  two_nan = np.array([[[2.5, np.nan], [np.nan, 3.0]]])
  ichain2, xchain2 = confidences.reduce_chain_pair(
      chain_pair_met=two_nan,
      num_chain_tokens=np.array([10, 10]),
      agg_over_col=True,
      agg_type='min',
      weight_method='per_chain',
  )
  np.testing.assert_allclose(ichain2, [[2.5, 3.0]])
  assert np.all(np.isnan(xchain2))


@pytest.mark.parametrize('n_res,window', [(0, 5), (10, 10), (10, 4), (7, 3)])
def test_w5j11_windowed_sasa_empty_and_even_windows(
    n_res: int, window: int
) -> None:
  rows = [
      f'{i:5d} {i:4d} A A  ' + ' ' * 19 + f'{50:3d} '
      for i in range(1, n_res + 1)
  ]
  fake_dssp = '  #  RESIDUE AA\n' + '\n'.join(rows) if n_res else '  #  RESIDUE AA\n'
  with mock.patch.object(confidences.mkdssp, 'get_dssp', return_value=fake_dssp):
    out = confidences.windowed_solvent_accessible_area('dummy', window=window)
  assert out.shape == (n_res,)


# ---------------------------------------------------------------------------
# W5J-06: bioassemblies.py filtering, alphanumeric chain IDs, oper parse, default
# ---------------------------------------------------------------------------


def _make_bio_cif(
    asym_lists=('A,B', 'C'),
    assembly_ids=None,
    oper_mat_11='1.0',
) -> mmcif.Mmcif:
  if assembly_ids is None:
    assembly_ids = ['1'] * len(asym_lists)
  uniq_ids = list(dict.fromkeys(assembly_ids))
  asm_rows = '\n'.join(f'{aid} author_defined_assembly ? monomeric 1' for aid in uniq_ids)
  gen_rows = '\n'.join(
      f'{aid} 1 {al}' for aid, al in zip(assembly_ids, asym_lists, strict=True)
  )
  cif_str = f"""data_test
loop_
_pdbx_struct_assembly.id
_pdbx_struct_assembly.details
_pdbx_struct_assembly.method_details
_pdbx_struct_assembly.oligomeric_details
_pdbx_struct_assembly.oligomeric_count
{asm_rows}
loop_
_pdbx_struct_assembly_gen.assembly_id
_pdbx_struct_assembly_gen.oper_expression
_pdbx_struct_assembly_gen.asym_id_list
{gen_rows}
loop_
_pdbx_struct_oper_list.id
_pdbx_struct_oper_list.type
_pdbx_struct_oper_list.name
_pdbx_struct_oper_list.symmetry_operation
_pdbx_struct_oper_list.matrix[1][1]
_pdbx_struct_oper_list.matrix[1][2]
_pdbx_struct_oper_list.matrix[1][3]
_pdbx_struct_oper_list.vector[1]
_pdbx_struct_oper_list.matrix[2][1]
_pdbx_struct_oper_list.matrix[2][2]
_pdbx_struct_oper_list.matrix[2][3]
_pdbx_struct_oper_list.vector[2]
_pdbx_struct_oper_list.matrix[3][1]
_pdbx_struct_oper_list.matrix[3][2]
_pdbx_struct_oper_list.matrix[3][3]
_pdbx_struct_oper_list.vector[3]
1 identity 1_555 x,y,z {oper_mat_11} 0 0 0 0 1 0 0 0 0 1 0
"""
  return mmcif.from_string(cif_str)


def test_w5j06_bioassemblies_hardening() -> None:
  bio = bioassemblies.BioassemblyData.from_mmcif(_make_bio_cif(('A,B', 'C')))
  renamed = bio.rename_label_asym_ids({}, present_chains={'A', 'B'})
  transforms = renamed.get_transforms('1')
  assert len(transforms) == 1
  assert transforms[0].chain_ids == ['A', 'B']

  # Partial assembly drop round-trips cleanly via to_mmcif_dict -> from_mmcif.
  bio_two = bioassemblies.BioassemblyData.from_mmcif(
      _make_bio_cif(('A,B', 'C'), assembly_ids=['1', '2'])
  )
  renamed_partial = bio_two.rename_label_asym_ids({}, present_chains={'A', 'B'})
  assert list(renamed_partial.assembly_ids) == ['1']
  rt_partial = bioassemblies.BioassemblyData.from_mmcif(
      mmcif.Mmcif({'data_': ['test'], **renamed_partial.to_mmcif_dict()})
  )
  assert list(rt_partial.assembly_ids) == ['1']
  assert rt_partial.get_transforms('1')[0].chain_ids == ['A', 'B']

  # Dropping all chains drops all assemblies cleanly and emits an empty mmCIF dict.
  empty_renamed = bio_two.rename_label_asym_ids({}, present_chains=set())
  assert list(empty_renamed.assembly_ids) == []
  assert empty_renamed.to_mmcif_dict() == {}
  with pytest.raises(bioassemblies.MissingBioassemblyDataError):
    bioassemblies.BioassemblyData.from_mmcif(
        mmcif.Mmcif({'data_': ['test'], **empty_renamed.to_mmcif_dict()})
    )

  for cid in ('A1', '1', 'a'):
    bio_cid = bioassemblies.BioassemblyData.from_mmcif(_make_bio_cif((cid,)))
    t = bio_cid.get_transforms('1')
    assert t[0].chain_ids == [cid]

  with pytest.raises(bioassemblies.MissingBioassemblyDataError):
    bioassemblies.BioassemblyData.from_mmcif(_make_bio_cif(oper_mat_11='?'))

  bio_num = bioassemblies.BioassemblyData.from_mmcif(
      _make_bio_cif(('A', 'B', 'C'), assembly_ids=['10', '2', '²'])
  )
  assert bio_num.get_default_assembly_id() == '2'


# ---------------------------------------------------------------------------
# W5J-07: mmcif.py get_release_date, get_resolution, parse_oper_expr
# ---------------------------------------------------------------------------


def test_w5j07_mmcif_release_date_resolution_and_oper_expr() -> None:
  assert (
      mmcif.get_release_date(
          {'_pdbx_audit_revision_history.revision_date': ['2020-05-01', '.', '?', '2021-01-01']}
      )
      == '2020-05-01'
  )
  assert mmcif.get_release_date({'_pdbx_audit_revision_history.revision_date': ['.', '?']}) is None

  assert mmcif.get_resolution({'_refine.ls_d_res_high': ['?', '2.1']}) == 2.1
  assert (
      mmcif.get_resolution(
          {'_refine.ls_d_res_high': ['nan'], '_reflns.d_resolution_high': ['1.8']}
      )
      == 1.8
  )
  assert mmcif.parse_oper_expr('(1)(2)(3)') == [('1', '2', '3')]
  assert len(mmcif.parse_oper_expr('(1,2)(3,4)(5,6)')) == 8
  with pytest.raises(ValueError, match='reversed range'):
    mmcif.parse_oper_expr('3-1')


# ---------------------------------------------------------------------------
# W5J-08: data/parsers.py A3M <-> Stockholm edge cases
# ---------------------------------------------------------------------------


def test_w5j08_parsers_stockholm_a3m_edge_cases() -> None:
  assert parsers.convert_a3m_to_stockholm('') == '# STOCKHOLM 1.0\n//'
  assert parsers.convert_a3m_to_stockholm('>q\nACDE\n', max_seqs=0) == '# STOCKHOLM 1.0\n//'

  sto = '# STOCKHOLM 1.0\nseq1 ACDE\nseq2 AC-E\n//\n'
  assert parsers.convert_stockholm_to_a3m(io.StringIO(sto), max_sequences=0) == ''

  sto_orphan = (
      '# STOCKHOLM 1.0\n'
      '#=GS orphan DE should be ignored\n'
      '#=GS seq1 DE real one\n'
      '#=GS seq2 DE real two\n'
      'seq1 ACDE\n'
      'seq2 AC-E\n'
      '//\n'
      '# STOCKHOLM 1.0\n'
      'seq1 ZZZZ\n'
      'seq3 YYYY\n'
      '//\n'
  )
  a3m = parsers.convert_stockholm_to_a3m(io.StringIO(sto_orphan))
  assert a3m == '>seq1 real one\nACDE\n>seq2 real two\nAC-E\n'


# ---------------------------------------------------------------------------
# W5J-10: scoring/chirality.py element symbol check
# ---------------------------------------------------------------------------


def test_w5j10_chirality_uses_element_symbol_not_atom_name_prefix() -> None:
  mol_si = rd_chem.MolFromSmiles('F[Si@](Cl)(Br)C')
  for i, atom in enumerate(mol_si.GetAtoms()):
    atom.SetProp('atom_name', f'{atom.GetSymbol().upper()}{i + 1}')
  assert chirality._find_chiral_centres(mol_si) == {}

  mol_se = rd_chem.MolFromSmiles('C[Se@](=O)CC')
  for i, atom in enumerate(mol_se.GetAtoms()):
    atom.SetProp('atom_name', f'{atom.GetSymbol().upper()}{i + 1}')
  assert chirality._find_chiral_centres(mol_se) == {}

  mol_c = rd_chem.MolFromSmiles('F[C@](Cl)(Br)I')
  for i, atom in enumerate(mol_c.GetAtoms()):
    atom.SetProp(
        'atom_name',
        '1C' if atom.GetSymbol() == 'C' else f'{atom.GetSymbol().upper()}{i + 1}',
    )
  res_c = chirality._find_chiral_centres(mol_c)
  assert set(res_c) == {'1C'}


# ---------------------------------------------------------------------------
# W5J-12: atom_cross_attention._per_atom_conditioning(global_config=None)
# ---------------------------------------------------------------------------


def test_w5j12_per_atom_conditioning_none_global_config() -> None:
  cfg = atom_cross_attention.AtomCrossAttEncoderConfig()
  ref = types.SimpleNamespace(
      positions=jnp.zeros((2, 4, 3), dtype=jnp.float32),
      mask=jnp.ones((2, 4), dtype=jnp.bool_),
      element=jnp.ones((2, 4), dtype=jnp.int32),
      charge=jnp.zeros((2, 4), dtype=jnp.float32),
      atom_name_chars=jnp.zeros((2, 4, 4), dtype=jnp.int32),
      ref_space_uid=jnp.zeros((2, 4), dtype=jnp.int32),
  )
  batch = types.SimpleNamespace(ref_structure=ref)

  def fn():
    return atom_cross_attention._per_atom_conditioning(
        cfg, batch, name='test', global_config=None, need_pair=False
    )

  init_fn, apply_fn = hk.without_apply_rng(hk.transform(fn))
  params = init_fn(jax.random.PRNGKey(0))
  act, pair = apply_fn(params)
  assert act.shape == (2, 4, cfg.per_atom_channels)
  assert pair is None


# ---------------------------------------------------------------------------
# W5P-03 & W5P-11: user_ccd keying (_chem_comp.id), DATA_, closing ; trailing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'header',
    ['data_comp_MYL', 'DATA_MYL', 'Data_comp_MYL', '# comment\nDATA_comp_MYL'],
)
def test_w5p03_user_ccd_block_name_and_case_insensitive_data(header: str) -> None:
  base_ccd = chemical_components.Ccd()
  gly = dict(base_ccd['GLY'].items())
  gly['_chem_comp.id'] = ['MYL']
  gly['_chem_comp_atom.comp_id'] = ['MYL'] * len(gly['_chem_comp_atom.atom_id'])
  gly['_chem_comp_bond.comp_id'] = ['MYL'] * len(gly['_chem_comp_bond.atom_id_1'])
  body = cif_dict.CifDict(gly).to_string().split('\n', 1)[1]
  user_ccd = f'{header}\n{body}'

  fi = folding_input.Input(
      name='user_ccd_test',
      chains=[
          folding_input.ProteinChain(
              id='A', sequence='ACDE', ptms=[], unpaired_msa='>q\nACDE\n',
              paired_msa='', templates=[],
          ),
          folding_input.Ligand(id='B', ccd_ids=['MYL']),
      ],
      rng_seeds=[1],
      user_ccd=user_ccd,
  )
  ccd = decoded_ccd.get_ccd(user_ccd=fi.user_ccd)
  assert 'MYL' in ccd
  batch = featurisation.featurise_input(fi, ccd=ccd, buckets=None)[0]
  assert int(batch['token_atoms_to_pseudo_beta:gather_mask'].sum()) > 4

  # Verify output_cif also resolves MYL from data_comp_MYL / DATA_ headers.
  finalized = output_cif.finalize_prediction_cif_dict(
      {
          'data_': ['pred'],
          '_atom_site.id': ['1', '2'],
          '_atom_site.label_asym_id': ['A', 'B'],
          '_atom_site.label_seq_id': ['1', '.'],
          '_atom_site.label_atom_id': ['CA', 'CA'],
          '_atom_site.label_comp_id': ['ALA', 'MYL'],
      },
      fi,
  )
  assert 'MYL' in finalized.get('_chem_comp.id', ())


def test_w5p03_user_ccd_comp_list_and_duplicate_id() -> None:
  # CCP4/Refmac data_comp_list summary block is skipped without colliding with data_comp_MYL.
  refmac_cif = (
      'data_comp_list\n'
      'loop_\n'
      '_chem_comp.id\n'
      'MYL\n'
      'data_comp_MYL\n'
      '_chem_comp.id MYL\n'
      '_chem_comp_atom.atom_id C1\n'
  )
  parsed = chemical_components.parse_user_ccd(refmac_cif)
  assert set(parsed) == {'MYL'}
  assert parsed['MYL']['_chem_comp_atom.atom_id'] == ['C1']

  # True duplicate _chem_comp.id raises ValueError deterministically.
  dup_cif = (
      'data_MYL\n'
      '_chem_comp.id MYL\n'
      '_chem_comp_atom.atom_id C1\n'
      'data_comp_MYL\n'
      '_chem_comp.id MYL\n'
      '_chem_comp_atom.atom_id C2\n'
  )
  with pytest.raises(ValueError, match='Duplicate component ID'):
    chemical_components.parse_user_ccd(dup_cif)


def test_w5p11_mmcif_uppercase_data_and_semicolon_trailing_token() -> None:
  single = mmcif.from_string(
      'DATA_UPPER\nloop_\n_a.x\n_a.y\n;hello\nworld\n; trailing_tok\n'
  )
  assert single.get_data_name() == 'UPPER'
  assert single['_a.x'] == ['hello\nworld']
  assert single['_a.y'] == ['trailing_tok']

  multi = mmcif.parse_multi_data_cif(
      '# lead comment\nDATA_ONE\n_a.b 1\nData_TWO\n_a.b 2\n'
  )
  assert set(multi) == {'ONE', 'TWO'}
  assert multi['ONE']['_a.b'] == ['1']
  assert multi['TWO']['_a.b'] == ['2']

  # UTF-8 bytes containing U+0085 byte (\xc3\x85 = 'Å') must not be split on NEL,
  # both on the fast path (standard multiline) and slow path (uppercase DATA_ + trailing ;).
  fast_bytes = (
      b'data_1abc\n'
      b'_citation.title "Structure at 2.5 \xc3\x85 resolution"\n'
      b'_seq\n;ACDE\n;\n'
  )
  assert mmcif._normalize_cif_text(fast_bytes) is fast_bytes
  parsed_fast = mmcif.from_string(fast_bytes)
  assert parsed_fast['_citation.title'] == ['Structure at 2.5 Å resolution']
  assert parsed_fast['_seq'] == ['ACDE']

  slow_bytes = (
      b'DATA_1abc\n'
      b'_citation.title "Structure at 2.5 \xc3\x85 resolution"\n'
      b'loop_\n_a.x\n_a.y\n;ACDE\n; trailing\n'
  )
  parsed_slow = mmcif.from_string(slow_bytes)
  assert parsed_slow.get_data_name() == '1abc'
  assert parsed_slow['_citation.title'] == ['Structure at 2.5 Å resolution']
  assert parsed_slow['_a.x'] == ['ACDE']
  assert parsed_slow['_a.y'] == ['trailing']

  # Comment-only input behaves consistently with and without a trailing newline.
  for comment_only in ('# comment only', '# comment only\n'):
    with pytest.raises(ValueError, match="must start with 'data_'"):
      mmcif.parse_multi_data_cif(comment_only)


# ---------------------------------------------------------------------------
# W5P-04b: openbind0 homodimer paired_msa must not add duplicate query row
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'unpaired_msa,expected_rows',
    [
        ('>q\nACDEFG\n', 2),
        ('>q\nACDEFG\n>UniRef100_U1\nAC--FG\n>UniRef100_U2\nACDEFA\n', 4),
    ],
)
def test_w5p04b_openbind0_homodimer_no_duplicate_paired_query_row(
    unpaired_msa: str, expected_rows: int
) -> None:
  paired = (
      '>q\nACDEFG\n'
      '>tr|P1|P1_HUMAN OS=Homo sapiens OX=9606\nACDE-G\n'
      '>tr|P2|P2_MOUSE OS=Mus musculus OX=10090\nVCDEFG\n'
  )
  fi = folding_input.Input(
      name='homodimer_openbind0',
      chains=[
          folding_input.ProteinChain(
              id='A', sequence='ACDEFG', ptms=[],
              unpaired_msa=unpaired_msa, paired_msa=paired, templates=[],
          ),
          folding_input.ProteinChain(
              id='B', sequence='ACDEFG', ptms=[],
              unpaired_msa=unpaired_msa, paired_msa=paired, templates=[],
          ),
      ],
      rng_seeds=[1],
  )
  spec = model_registry.get('openbind0')
  ccd = decoded_ccd.get_ccd()
  fi_pre = model_features.prepare_input(fi, spec, ccd=ccd)
  batch = featurisation.featurise_input(
      fi_pre, ccd=ccd, buckets=None, **model_registry.featurise_kwargs(spec)
  )[0]
  before_rows = int(np.asarray(batch['msa_mask']).any(-1).sum())
  batch = model_features.apply(
      batch, spec, has_msa=model_features.input_has_msa(fi_pre),
      fold_input=fi_pre, seed=1,
  )
  live_rows = int(np.asarray(batch['msa_mask']).any(-1).sum())
  assert live_rows == before_rows == expected_rows


# ---------------------------------------------------------------------------
# W5P-15: Frames.compute_features dead ligand atoms must not yield valid frames
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'coords,ref_mask,expected_frame_mask',
    [
        ([[1, 0, 0], [0, 1, 0], [0, 0, 0]], [True, True, False], [False, False, False]),
        ([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]], [True, True, True, False], [True, True, True, False]),
    ],
)
def test_w5p15_ligand_frame_mask_excludes_dead_atoms(
    coords: list[list[int]],
    ref_mask: list[bool],
    expected_frame_mask: list[bool],
) -> None:
  n = len(coords)
  toks = atom_layout.AtomLayout(
      atom_name=np.array([f'C{i}' for i in range(n)], dtype=object),
      atom_element=np.array(['C'] * n, dtype=object),
      res_id=np.array([1] * n, dtype=int),
      res_name=np.array(['LIG'] * n, dtype=object),
      chain_id=np.array(['A'] * n, dtype=object),
      chain_type=np.array(['non-polymer'] * n, dtype=object),
  )
  tok_atoms = atom_layout.AtomLayout(
      atom_name=toks.atom_name[:, None],
      atom_element=toks.atom_element[:, None],
      res_id=toks.res_id[:, None],
      res_name=toks.res_name[:, None],
      chain_id=toks.chain_id[:, None],
      chain_type=toks.chain_type[:, None],
  )
  ref = types.SimpleNamespace(
      positions=np.array(coords, dtype=np.float32)[:, None, :],
      mask=np.array(ref_mask, dtype=bool)[:, None],
  )
  frames = features.Frames.compute_features(
      all_tokens=toks,
      all_token_atoms_layout=tok_atoms,
      ref_structure=ref,
      padding_shapes=features.PaddingShapes(
          num_tokens=n, msa_size=1, num_chains=1, num_templates=0, num_atoms=n
      ),
  )
  assert frames.mask.tolist() == expected_frame_mask
