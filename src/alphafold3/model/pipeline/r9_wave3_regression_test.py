"""Regression tests for Wave 3D red-team findings (W3J-01 through W3J-15)."""

from __future__ import annotations

import inspect
import io
import json
import pathlib
import struct
import tarfile
from unittest import mock

from absl.testing import flagsaver
from alphafold3.common import crosslinks
from alphafold3.common import folding_input
from alphafold3.common import output_cif
from alphafold3.constants import chemical_components
from alphafold3.constants import decoded_ccd
from alphafold3.cpp import cif_dict
from alphafold3.data import msa_server
from alphafold3.model import model as af3_model
from alphafold3.model import model_registry
from alphafold3.model import params as af3_params
from alphafold3.model.pipeline import ofold_features
from converters import CONVERTERS
from converters import bioemu2 as bioemu2_conv
from converters import common as conv_common
from converters import ofold as ofold_conv
from converters import quantise
from converters import sources as conv_sources
import ml_dtypes
import numpy as np
import pytest
import run_alphafold


def _simple_protein_input(
    name: str = 'job',
    seq: str = 'ACDEF',
    *,
    unpaired_msa: str | None = '',
    paired_msa: str | None = '',
    templates: list | None = None,
) -> folding_input.Input:
  return folding_input.Input(
      name=name,
      chains=[
          folding_input.ProteinChain(
              id='A',
              sequence=seq,
              ptms=[],
              unpaired_msa=unpaired_msa,
              paired_msa=paired_msa,
              templates=[] if templates is None else templates,
          )
      ],
      rng_seeds=[1],
  )


# ---------------------------------------------------------------------------
# W3J-01: --num_recycles defaults to None so each model uses its own default
# ---------------------------------------------------------------------------

def test_w3j01_num_recycles_default_respects_model_spec():
  assert run_alphafold._NUM_RECYCLES.default is None
  for name in ('alphafold3', 'boltz2', 'chai1', 'esmfold2', 'ofold'):
    spec = model_registry.get(name)
    cfg = run_alphafold.make_model_config(
        model_name=name,
        num_recycles=spec.default_num_recycles,
    )
    assert cfg.num_recycles == spec.default_num_recycles
  assert model_registry.get('alphafold3').default_num_recycles == 10
  assert model_registry.get('boltz2').default_num_recycles != 10
  assert model_registry.get('chai1').default_num_recycles != 10


# ---------------------------------------------------------------------------
# W3J-02: converters/quantise.py RNE, NaN preservation, guards, requantise_blob
# ---------------------------------------------------------------------------

def test_w3j02_to_bfloat16_rne_and_nan_preservation():
  # Tie-to-even (0x3f808000 -> 0x3f80) and tie-to-odd (0x3f818000 -> 0x3f82).
  ties = np.array([0x3F808000, 0x3F818000], dtype=np.uint32).view(np.float32)
  bf16 = quantise.to_bfloat16(ties)
  np.testing.assert_array_equal(bf16, np.array([0x3F80, 0x3F82], dtype=np.uint16))

  # NaNs must remain NaN (never wrap into 0.0 or +-inf).
  nans = np.array(
      [0x7FFF8000, 0xFFFF8000, 0x7FC00000, 0x7F800001], dtype=np.uint32
  ).view(np.float32)
  bf16_nans = quantise.to_bfloat16(nans)
  back_f32 = (bf16_nans.astype(np.uint32) << 16).view(np.float32)
  assert np.all(np.isnan(back_f32))


@pytest.mark.parametrize(
    'bad_arr',
    [
        np.array(1.0, dtype=np.float32),
        np.zeros((0, 4), dtype=np.float32),
        np.array([[1.0, np.nan]], dtype=np.float32),
        np.array([[1.0, np.inf]], dtype=np.float32),
    ],
)
def test_w3j02_quantise_int8_rejects_invalid_inputs(bad_arr):
  with pytest.raises(ValueError):
    quantise.quantise_int8(bad_arr)


@pytest.mark.parametrize('target_scheme', ['fp32', 'fp16', 'bf16', 'int8'])
def test_w3j02_requantise_blob_dequantises_before_rewriting(tmp_path, target_scheme):
  rng = np.random.default_rng(0)
  w = rng.standard_normal((256, 256)).astype(np.float32)
  b = rng.standard_normal((256,)).astype(np.float32)
  fp32_blob = tmp_path / 'fp32.bin.zst'
  int8_blob = tmp_path / 'int8.bin.zst'
  dst_blob = tmp_path / f'from_int8_to_{target_scheme}.bin.zst'

  conv_common.write_records_blob(fp32_blob, [('s', 'w', w), ('s', 'b', b)], identifier='test')
  quantise.requantise_blob(fp32_blob, int8_blob, 'int8')
  quantise.requantise_blob(int8_blob, dst_blob, target_scheme)

  deq = dict(((s, n), a) for s, n, a in quantise.dequantise_records(conv_common.read_blob(dst_blob)))
  assert ('s', 'w__q_scale') not in deq
  np.testing.assert_allclose(deq[('s', 'w')], w, atol=0.05)
  np.testing.assert_allclose(deq[('s', 'b')], b, atol=0.02)

  # In-place requantise reports true pre-overwrite compression ratio (not 1.0).
  if target_scheme == 'int8':
    inplace_blob = tmp_path / 'inplace.bin.zst'
    conv_common.write_records_blob(inplace_blob, [('s', 'w', w)], identifier='test')
    _, ratio = quantise.requantise_blob(inplace_blob, inplace_blob, 'int8')
    assert ratio > 1.5


# ---------------------------------------------------------------------------
# W3J-03: msa_server Tar-Slip guard + preserve paired_msa when unpaired set
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('bad_member', ['/tmp/tarslip_escape.txt', '../../tarslip_escape.txt'])
def test_w3j03_msa_server_rejects_tar_slip(tmp_path, bad_member):
  buf = io.BytesIO()
  with tarfile.open(fileobj=buf, mode='w:gz') as tf:
    a3m = b'>101\nACDEF\n'
    ti1 = tarfile.TarInfo('uniref.a3m')
    ti1.size = len(a3m)
    tf.addfile(ti1, io.BytesIO(a3m))
    payload = b'pwned'
    ti2 = tarfile.TarInfo(bad_member)
    ti2.size = len(payload)
    tf.addfile(ti2, io.BytesIO(payload))

  fake_post = mock.MagicMock()
  fake_post.json.return_value = {'id': 'job1', 'status': 'COMPLETE'}
  fake_dl = mock.MagicMock()
  fake_dl.content = buf.getvalue()

  with (
      mock.patch('requests.post', return_value=fake_post),
      mock.patch('requests.get', return_value=fake_dl),
      pytest.raises(ValueError, match='Unsafe tar archive member'),
  ):
    msa_server._query_server(['ACDEF'], use_env=False, host_url='http://mock.invalid')


def test_w3j03_fill_missing_msas_keeps_fetched_paired_msa():
  fi = folding_input.Input(
      name='heteromer',
      chains=[
          folding_input.ProteinChain(
              id='A', sequence='ACDEF', ptms=[],
              unpaired_msa='>q\nACDEF\n', paired_msa=None, templates=[],
          ),
          folding_input.ProteinChain(
              id='B', sequence='GHIKL', ptms=[],
              unpaired_msa='>q\nGHIKL\n', paired_msa=None, templates=[],
          ),
      ],
      rng_seeds=[1],
  )
  fake_query = lambda seqs, **kw: [f'>{101 + i}\n{s}\n>hit\n{s}\n' for i, s in enumerate(seqs)]
  with mock.patch.object(msa_server, '_query_server', side_effect=fake_query):
    out = msa_server.fill_missing_msas(fi)
  assert out.chains[0].paired_msa == '>101\nACDEF\n>hit\nACDEF\n'
  assert out.chains[1].paired_msa == '>102\nGHIKL\n>hit\nGHIKL\n'


# ---------------------------------------------------------------------------
# W3J-04: sanitised_name() & write_outputs() path traversal rejection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('bad_name', ['.', '..', '...', '../..'])
def test_w3j04_input_rejects_dot_only_names(bad_name):
  with pytest.raises(ValueError, match='Input name must be non-empty'):
    _simple_protein_input(name=bad_name)


@pytest.mark.parametrize('bad_job_name', ['', '.', '..', 'a/b', 'a\\b'])
def test_w3j04_write_outputs_rejects_unsafe_job_name(tmp_path, bad_job_name):
  with pytest.raises(ValueError, match='Unsafe job_name'):
    run_alphafold.write_outputs(
        [], tmp_path, job_name=bad_job_name, save_terms_of_use=False, model_name='alphafold3'
    )


# ---------------------------------------------------------------------------
# W3J-05: write_outputs NaN ranking_score handling
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'scores,expected',
    [
        ([float('nan'), 0.92], 0.92),
        ([0.92, float('nan')], 0.92),
        ([float('nan'), float('nan')], None),
    ],
)
def test_w3j05_write_outputs_prefers_finite_ranking_score_over_nan(tmp_path, scores, expected):
  ccd = decoded_ccd.get_ccd()
  fi = _simple_protein_input(name='nan_rank')
  base_struc = fi.to_structure(ccd)

  results = []
  for score in scores:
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
                'fraction_disordered': 0.0,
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

  rfs = run_alphafold.ResultsForSeed(seed=1, inference_results=results, full_fold_input=fi)
  run_alphafold.write_outputs(
      [rfs], tmp_path, job_name='nan_rank', save_terms_of_use=False, model_name='alphafold3'
  )
  summary = json.loads((tmp_path / 'nan_rank_summary_confidences.json').read_text())
  if expected is None:
    assert summary['ranking_score'] is None or np.isnan(summary['ranking_score'])
  else:
    assert summary['ranking_score'] == pytest.approx(expected)


# ---------------------------------------------------------------------------
# W3J-06: --af2_num_models > 1 ignored for AF3-family models, enforced for AF2
# ---------------------------------------------------------------------------

def test_w3j06_af2_num_models_ignored_for_non_af2_runner():
  fi = _simple_protein_input(name='af3_test')
  af3_runner = mock.MagicMock(spec=['model_name'])
  af3_runner.model_name = 'alphafold3'
  with flagsaver.flagsaver(af2_num_models=5):
    res = run_alphafold.run_prepared_structure(fi, [], af3_runner)
  assert res == []

  af2_runner = mock.MagicMock(spec=['model_name'])
  af2_runner.model_name = 'af2_monomer'
  with flagsaver.flagsaver(af2_num_models=5):
    with pytest.raises(RuntimeError, match='num_param_sets'):
      run_alphafold.run_prepared_structure(fi, [], af2_runner)


# ---------------------------------------------------------------------------
# W3J-07: AF2 use_templates=True when --run_data_pipeline=true & templates=None
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('templates_field,expected_use_templates', [(None, True), ([], False)])
def test_w3j07_af2_use_templates_with_data_pipeline(tmp_path, templates_field, expected_use_templates):
  in_json = tmp_path / 'in.json'
  in_json.write_text(
      json.dumps({
          'dialect': 'alphafold3',
          'version': 4,
          'name': 'af2_tmpl',
          'modelSeeds': [1],
          'sequences': [{
              'protein': {
                  'id': 'A',
                  'sequence': 'ACDEF',
                  'unpairedMsa': '',
                  'pairedMsa': '',
                  'templates': templates_field,
              }
          }],
      })
  )
  captured = {}

  def fake_make_runner(*args, **kwargs):
    captured.update(kwargs)
    runner = mock.MagicMock()
    runner.model_dir = tmp_path
    runner.model_params = {}
    return runner

  with (
      flagsaver.flagsaver(
          json_path=str(in_json),
          output_dir=tmp_path / 'out',
          model='af2_monomer',
          run_data_pipeline=True,
          run_inference=True,
          jax_backend=run_alphafold.JaxBackend.CPU,
          flash_attention_implementation='xla',
      ),
      mock.patch.object(run_alphafold, 'replace_db_dir', side_effect=lambda x, _: str(x)),
      mock.patch.object(run_alphafold, 'make_model_runner', side_effect=fake_make_runner),
      mock.patch.object(run_alphafold, 'process_fold_input'),
  ):
    run_alphafold.main([])

  assert captured['use_templates'] is expected_use_templates
  assert captured['num_recycles'] is None


# ---------------------------------------------------------------------------
# W3J-08 & W3J-09: OFold _reference heavy-atom check & MSA bugs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('code', ['CB5', 'A1AT4'])
def test_w3j08_ofold_reference_ignores_missing_hydrogen_coords(code):
  ccd = decoded_ccd.get_ccd()
  comp, _, _ = ofold_features.build_component(ccd, code, (), 'ligand')
  assert comp.ref is not None
  assert comp.ref.shape == (len(comp.names), 3)
  assert np.all(np.isfinite(comp.ref))


def test_w3j08_embed_component_error_does_not_recommend_smiles():
  with pytest.raises(NotImplementedError) as exc:
    ofold_features.embed_component('FAKE', {}, np.array([True]), 0)
  assert 'SMILES' not in str(exc.value)


def test_w3j09_ofold_msa_paired_only_homodimer_and_monomer():
  ccd = decoded_ccd.get_ccd()
  p_a3m = '>q\nACDEFGHIKL\n>h1\nACDEFGHIKM\n>h2\nACDEFGHIKN\n'
  for chains in (
      [folding_input.ProteinChain(id='A', sequence='ACDEFGHIKL', ptms=[], unpaired_msa='', paired_msa=p_a3m, templates=[])],
      [
          folding_input.ProteinChain(id='A', sequence='ACDEFGHIKL', ptms=[], unpaired_msa='', paired_msa=p_a3m, templates=[]),
          folding_input.ProteinChain(id='B', sequence='ACDEFGHIKL', ptms=[], unpaired_msa='', paired_msa=p_a3m, templates=[]),
      ],
  ):
    fi = folding_input.Input(name='paired_only', chains=chains, rng_seeds=[1])
    feats = ofold_features.featurise(
        fi, ccd, augment=False, seed=0, max_msa_depth=3, return_keys=False
    )
    assert feats['msa_tokens'].shape == (3, 10 * len(chains))


@pytest.mark.parametrize('is_homodimer', [False, True])
def test_w3j09_ofold_msa_both_msas_uses_unpaired_for_monomer_and_homodimer(is_homodimer):
  ccd = decoded_ccd.get_ccd()
  u_a3m = '>q\nACDEFGHIKL\n>u1\nACDEFGHIKA\n>u2\nACDEFGHIKC\n'
  p_a3m = '>q\nACDEFGHIKL\n>p1\nACDEFGHIKW\n>p2\nACDEFGHIKY\n'
  chains = [
      folding_input.ProteinChain(
          id='A', sequence='ACDEFGHIKL', ptms=[], unpaired_msa=u_a3m, paired_msa=p_a3m, templates=[]
      ),
  ]
  if is_homodimer:
    chains.append(
        folding_input.ProteinChain(
            id='B', sequence='ACDEFGHIKL', ptms=[], unpaired_msa=u_a3m, paired_msa=p_a3m, templates=[]
        )
    )
  fi_both = folding_input.Input(name='both_msa', chains=chains, rng_seeds=[1])
  fi_unpaired_only = folding_input.Input(
      name='unpaired_only',
      chains=[
          folding_input.ProteinChain(
              id=c.id, sequence=c.sequence, ptms=[], unpaired_msa=u_a3m, paired_msa='', templates=[]
          )
          for c in chains
      ],
      rng_seeds=[1],
  )
  f_both = ofold_features.featurise(fi_both, ccd, augment=False, seed=0, return_keys=False)
  f_unpaired = ofold_features.featurise(
      fi_unpaired_only, ccd, augment=False, seed=0, return_keys=False
  )
  np.testing.assert_array_equal(f_both['msa_tokens'], f_unpaired['msa_tokens'])
  np.testing.assert_allclose(f_both['token_features'], f_unpaired['token_features'])


def test_w3j09_ofold_project_a3m_symbols_and_max_msa_depth():
  for seq in ('ACDE|GHIKL', 'ACDE[GHIKL', 'ACDE~GHIKL', 'ACDEéGHIKL'):
    emitted, dels = ofold_features._project_a3m(seq, is_query=False)
    assert len(emitted) == 10
    assert (dels == 0).all()

  ccd = decoded_ccd.get_ccd()
  fi = _simple_protein_input(name='depth_zero')
  for bad_depth in (0, -1):
    with pytest.raises(ValueError, match='max_msa_depth'):
      ofold_features.featurise(fi, ccd, augment=False, seed=0, max_msa_depth=bad_depth)


# ---------------------------------------------------------------------------
# W3J-10: userCCD rejects atom_id > 4 chars
# ---------------------------------------------------------------------------

def test_w3j10_user_ccd_rejects_atom_id_over_4_chars():
  bad_ccd = (
      'data_MYL\n_chem_comp.id MYL\n_chem_comp.name MYL\n_chem_comp.type non-polymer\n'
      "_chem_comp.formula 'C1'\n_chem_comp.mon_nstd_parent_comp_id ?\n"
      '_chem_comp.pdbx_synonyms ?\n_chem_comp.formula_weight 12.01\n'
      'loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n'
      '_chem_comp_atom.charge\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n'
      '_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n'
      'MYL C1001 C 0 0.0 0.0 0.0\n'
  )
  with pytest.raises(ValueError, match='longer than 4 characters'):
    folding_input.Input(
        name='bad_atom',
        chains=[folding_input.Ligand(id='A', ccd_ids=['MYL'])],
        rng_seeds=[1],
        user_ccd=bad_ccd,
    )


# ---------------------------------------------------------------------------
# W3J-11: output_cif matches user_ccd blocks by _chem_comp.id (data_comp_MYL)
# ---------------------------------------------------------------------------

def test_w3j11_output_cif_matches_user_ccd_by_chem_comp_id():
  ccd_text = (
      'data_comp_MYL\n_chem_comp.id MYL\n_chem_comp.name MYL\n_chem_comp.type non-polymer\n'
      "_chem_comp.formula 'C2'\n_chem_comp.mon_nstd_parent_comp_id ?\n"
      '_chem_comp.pdbx_synonyms ?\n_chem_comp.formula_weight 24.02\n'
      'loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n'
      '_chem_comp_atom.charge\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n'
      '_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n'
      'MYL C1 C 0 0.0 0.0 0.0\nMYL C2 C 0 1.5 0.0 0.0\n'
      'loop_\n_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n'
      '_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n'
      'MYL C1 C2 SING N\n'
  )
  fi = folding_input.Input(
      name='uccd_name',
      chains=[folding_input.Ligand(id='A', ccd_ids=['MYL'])],
      rng_seeds=[1],
      user_ccd=ccd_text,
  )
  fake_cif = {
      '_atom_site.id': ['1', '2'],
      '_atom_site.label_asym_id': ['A', 'A'],
      '_atom_site.label_seq_id': ['.', '.'],
      '_atom_site.auth_seq_id': ['1', '1'],
      '_atom_site.label_comp_id': ['MYL', 'MYL'],
      '_atom_site.label_atom_id': ['C1', 'C2'],
  }
  out = output_cif.finalize_prediction_cif_dict(fake_cif, fi)
  assert out['_chem_comp.id'] == ['MYL']
  assert out['_chem_comp_atom.comp_id'] == ['MYL', 'MYL']
  assert out['_chem_comp_bond.comp_id'] == ['MYL']


# ---------------------------------------------------------------------------
# W3J-12: Converters (ofold bf16, esmc_300m/600m, bare filename, bioemu2 default)
# ---------------------------------------------------------------------------

def test_w3j12_converters_bf16_esmc_bare_path_and_bioemu2_default(tmp_path, monkeypatch):
  # 1. ofold accepts bfloat16 tensors.
  bf16_arr = np.ones((4, 4), dtype=ml_dtypes.bfloat16)
  mapped = ofold_conv.map_ofold({'embedder.weight': bf16_arr})
  assert mapped['embedder/weight'].dtype == np.float32

  # 2. Every SOURCES entry is registered in CONVERTERS, and esmc_300m/600m bind tower.
  missing = sorted(set(conv_sources.SOURCES) - set(CONVERTERS))
  assert missing == []
  assert CONVERTERS['esmc_300m'].keywords == {'tower': 'esmc_300m'}
  assert CONVERTERS['esmc_600m'].keywords == {'tower': 'esmc_600m'}

  # 3. write_records_blob and write_params_blob support bare filenames without FileNotFoundError.
  monkeypatch.chdir(tmp_path)
  out_path = conv_common.write_records_blob('bare.bin.zst', [('s', 'x', np.zeros(4, np.float32))])
  assert (tmp_path / out_path).exists()
  params_path = conv_common.write_params_blob('', 'bare_params.bin.zst', {'s': {'x': np.zeros(4, np.float32)}})
  assert (tmp_path / params_path).exists()

  # 4. bioemu2 defaults write_shapes=False.
  sig = inspect.signature(bioemu2_conv.convert_bioemu2_weights)
  assert sig.parameters['write_shapes'].default is False

  # 5. ofold.load_state_dict deduplicates equivalent relative shard paths ('a.st' vs './a.st').
  ckpt_dir = tmp_path / 'ckpt'
  ckpt_dir.mkdir()
  (ckpt_dir / 'model.safetensors.index.json').write_text(
      json.dumps({'weight_map': {'k1': 'a.safetensors', 'k2': './a.safetensors'}})
  )
  loaded_paths = []

  def fake_load_file(path):
    loaded_paths.append(path)
    return {'k1': np.zeros(2, np.float32), 'k2': np.ones(2, np.float32)}

  fake_st_np = mock.MagicMock(load_file=fake_load_file)
  fake_st = mock.MagicMock(numpy=fake_st_np)
  with mock.patch.dict('sys.modules', {'safetensors': fake_st, 'safetensors.numpy': fake_st_np}):
    sd = ofold_conv.load_state_dict(ckpt_dir)
  assert len(loaded_paths) == 1
  assert set(sd) == {'k1', 'k2'}


# ---------------------------------------------------------------------------
# W3J-13: params.decode_record raises RecordError on malformed headers/UTF-8
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'payload',
    [
        struct.pack('<5i', -1, 1, 7, 1, 4),
        struct.pack('<5i', 1, -1, 7, 1, 4),
        struct.pack('<5i', 1, 1, -1, 1, 4),
        struct.pack('<5i', 1, 1, 7, -1, 4),
        struct.pack('<5i', 1, 1, 7, 1, -4),
        struct.pack('<5i', 1, 1, 7, 1, 4) + b'\xffbfloat32' + struct.pack('<i', 1) + b'\x00' * 4,
        struct.pack('<5i', 1, 1, 7, 1, 4) + b'abfloat32' + struct.pack('<i', -2) + b'\x00' * 4,
    ],
)
def test_w3j13_params_decode_record_raises_record_error(payload):
  with pytest.raises(af3_params.RecordError):
    af3_params._read_record(io.BytesIO(payload))


# ---------------------------------------------------------------------------
# W3J-14: crosslinks rejects self-crosslink & merges userCCDPath cleanly
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('remove_overlapping', [True, False])
def test_w3j14_crosslinks_rejects_self_crosslink(remove_overlapping):
  ccd = chemical_components.Ccd()
  raw = {
      'dialect': 'alphafold3',
      'version': 4,
      'name': 'self_xl',
      'modelSeeds': [1],
      'sequences': [{'protein': {'id': 'A', 'sequence': 'AKDEK', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}}],
      'crosslinks': [{'name': 'DSSO', 'residue_pairs': [[['A', 2], ['A', 2]]]}],
  }
  with pytest.raises(ValueError, match='cannot be crosslinked to itself'):
    crosslinks.expand_json(raw, ccd, remove_overlapping)


def test_w3j14_crosslinks_expand_json_merges_user_ccd_path(tmp_path):
  ccd = chemical_components.Ccd()
  uccd = (
      'data_MYL\n_chem_comp.id MYL\n_chem_comp.name MYL\n_chem_comp.type non-polymer\n'
      "_chem_comp.formula 'C1'\n_chem_comp.mon_nstd_parent_comp_id ?\n"
      '_chem_comp.pdbx_synonyms ?\n_chem_comp.formula_weight 12.01\n'
      'loop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n'
      '_chem_comp_atom.charge\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n'
      '_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n'
      'MYL C1 C 0 0.0 0.0 0.0'
  )
  uccd_path = tmp_path / 'my.cif'
  uccd_path.write_text(uccd)
  raw = {
      'dialect': 'alphafold3',
      'version': 4,
      'name': 'xl_path',
      'modelSeeds': [1],
      'sequences': [{'protein': {'id': 'A', 'sequence': 'AKDEK', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}}],
      'crosslinks': [{'name': 'DSSO', 'residue_pairs': [[['A', 2], ['A', 5]]]}],
      'userCCDPath': str(uccd_path),
  }
  out, _ = crosslinks.expand_json(raw, ccd, True)
  assert 'userCCDPath' not in out
  fi = folding_input.Input.from_json(json.dumps(out))
  assert set(cif_dict.parse_multi_data_cif(fi.user_ccd)) == {'MYL', 'XL-DSSO'}


# ---------------------------------------------------------------------------
# W3J-15: Input & CLI edge validations
# ---------------------------------------------------------------------------

def test_w3j15_input_edge_validations():
  with pytest.raises(ValueError, match='at least one chain'):
    folding_input.Input(name='empty', chains=[], rng_seeds=[1])

  chain = folding_input.ProteinChain(id='A', sequence='ACDE', ptms=[], unpaired_msa='', paired_msa='', templates=[])
  for bad_res in (0, -5):
    with pytest.raises(ValueError, match='positive 1-based integer'):
      folding_input.Input(
          name='bad_c',
          chains=[chain],
          rng_seeds=[1],
          constraints=[folding_input.ContactConstraint(token1=('A', bad_res), token2=('A', 2), max_distance=8.0)],
      )

  with pytest.raises(ValueError, match='residue_numbering'):
    folding_input.Input(
        name='m_only', chains=[chain], rng_seeds=[1], model_residue_numbering={'A': [1, 2, 3, 4]}
    )

  with pytest.raises(ValueError, match="chain 'B' missing"):
    folding_input.Input(
        name='m_mismatch',
        chains=[chain],
        rng_seeds=[1],
        residue_numbering={'A': [1, 2, 3, 4]},
        model_residue_numbering={'B': [1, 2, 3, 4]},
    )

  raw_bool_bond = {
      'dialect': 'alphafold3',
      'version': 4,
      'name': 'bool_bond',
      'modelSeeds': [1],
      'sequences': [{'protein': {'id': 'A', 'sequence': 'ACDE', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}}],
      'bondedAtomPairs': [[['A', True, 'CA'], ['A', 2, 'CA']]],
  }
  with pytest.raises(ValueError, match='must have 3 components'):
    folding_input.Input.from_json(json.dumps(raw_bool_bond))


def test_w3j15_cli_sample_crosslink_combinations_and_gpu_device_bounds(tmp_path):
  in_json = tmp_path / 'simple.json'
  in_json.write_text(
      json.dumps({
          'dialect': 'alphafold3',
          'version': 4,
          'name': 'simple',
          'modelSeeds': [1],
          'sequences': [{'protein': {'id': 'A', 'sequence': 'AKDEK', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}}],
          'crosslinks': [{'name': 'DSSO', 'residue_pairs': [[['A', 2], ['A', 5]]]}],
      })
  )
  with (
      flagsaver.flagsaver(
          json_path=str(in_json),
          output_dir=tmp_path / 'out1',
          run_data_pipeline=False,
          run_inference=True,
          jax_backend=run_alphafold.JaxBackend.CPU,
          flash_attention_implementation='xla',
          gpu_device=99,
      ),
      pytest.raises(ValueError, match='--gpu_device=99 is out of range'),
  ):
    run_alphafold.main([])

  assert run_alphafold._SAMPLE_CROSSLINK_COMBINATIONS._flagvalues is not None
  fake_flag = mock.MagicMock()
  fake_flag.value = 0
  with (
      flagsaver.flagsaver(
          json_path=str(in_json),
          output_dir=tmp_path / 'out2',
          run_data_pipeline=False,
          run_inference=True,
          jax_backend=run_alphafold.JaxBackend.CPU,
          flash_attention_implementation='xla',
      ),
      mock.patch.object(run_alphafold, '_SAMPLE_CROSSLINK_COMBINATIONS', fake_flag),
      mock.patch.object(run_alphafold, 'make_model_runner', return_value=mock.MagicMock()),
      pytest.raises(ValueError, match='--sample_crosslink_combinations'),
  ):
    run_alphafold.main([])
