"""Zero-weight Round-4 red-team regression matrix across JAX models and converters."""
from __future__ import annotations

import json
import os
import struct
from types import SimpleNamespace

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import zstandard

import run_alphafold
from alphafold3.af2 import features as af2_features
from alphafold3.af2 import inference as af2_inference
from alphafold3.af2 import runner as af2_runner
from alphafold3.af2.model import msa as af2_msa
from alphafold3.common import folding_input as fi
from alphafold3.constants import decoded_ccd
from alphafold3.data import featurisation
from alphafold3.model import model_config, model_registry
from alphafold3.model.network import opendde_confidence
from alphafold3.model.params import read_records
from alphafold3.model.pipeline import chiral_features, model_features, template_policy
from converters import rfd4p


def _write_safetensors(path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
  header, chunks, offset = {}, [], 0
  for key, (dtype, arr) in tensors.items():
    raw = (
        np.asarray(arr, dtype="<f4").tobytes() if dtype == "F32" else
        np.asarray(arr, dtype="<f2").tobytes() if dtype == "F16" else
        (np.asarray(arr, dtype="<f4").view("<u4") >> 16).astype("<u2").tobytes() if dtype == "BF16" else
        np.asarray(arr, dtype="<i8").tobytes()
    )
    header[key] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [offset, offset + len(raw)]}
    chunks.append(raw)
    offset += len(raw)
  hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
  with open(path, "wb") as f:
    f.write(struct.pack("<Q", len(hbytes)) + hbytes + b"".join(chunks))


def _mini_rfd4p_config() -> dict:
  ae = {"nlayers": 2, "token_dim": 16, "nheads": 4, "dim_cond": 8, "pair_repr_dim": 8, "use_qkln": True}
  return {
      "model_type": "rfd4_proteina",
      "config": {
          "nn": {
              "nlayers": 4, "token_dim": 16, "nheads": 4, "dim_cond": 8, "pair_repr_dim": 12,
              "update_pair_repr": True, "update_pair_repr_every_n": 2, "use_tri_mult": True,
              "tri_mult_c": 8, "tri_mult_bias": False, "pair_write": "hadamard", "use_qkln": True,
              "norm_type": "rmsnorm_torch_fused", "parallel_mha_transition": False,
              "recycle": {"enabled": True}, "sequence_readout": {"enabled": True, "num_classes": 147},
          },
          "product_flowmatcher": {"bb_ca": {"dim": 3}, "local_latents": {"dim": 6}},
          "autoencoder_config": {"nn_ae": {"latent_z_dim": 6, "n_residue_types": 147, "encoder": ae, "decoder": ae}},
      },
  }


def _mini_rfd4p_tensors(dtype: str) -> dict[str, tuple[str, np.ndarray]]:
  rng = np.random.default_rng(0)
  shapes = {
      "global_scale": (1,),
      "nn.init_repr_factory.linear_out.weight": (16, 10), "nn.cond_factory.linear_out.weight": (8, 6),
      "nn.pair_repr_builder.linear_out.weight": (12, 4), "nn.transformer_layers.0.mhba.mha.to_q.weight": (16, 16),
      "nn.transformer_layers.0.mhba.mha.to_g.weight": (16, 16), "nn.transformer_layers.0.mhba.mha.to_bias.weight": (4, 12),
      "nn.transformer_layers.0.mhba.adaln.to_beta.weight": (16, 8), "nn.pair_update_layers.0.tri_mult_out.norm_in.weight": (12,),
      "nn.pair_update_layers.0.tri_mult_out.linear_a_p.weight": (8, 12), "nn.pair_update_layers.2.tri_mult_in.norm_in.weight": (12,),
      "nn.ca_linear.1.weight": (3, 16), "nn.local_latents_linear.1.weight": (6, 16), "nn.sequence_readout.1.weight": (147, 16),
      "autoencoder.encoder.init_repr_factory.linear_out.weight": (16, 10),
      "autoencoder.encoder.transformer_layers.0.mhba.mha.to_q.weight": (16, 16),
      "autoencoder.encoder.latent_decoder_mean_n_log_scale.1.weight": (12, 16),
      "autoencoder.decoder.init_repr_factory.linear_out.weight": (16, 10),
      "autoencoder.decoder.transformer_layers.1.mhba.mha.to_q.weight": (16, 16),
      "autoencoder.decoder.logit_linear.1.weight": (147, 16), "autoencoder.decoder.struct_linear.1.weight": (111, 16),
      "autoencoder.decoder.atom_presence_linear.1.weight": (37, 16),
  }
  return {k: (dtype, rng.normal(0.0, 0.25, size=s).astype(np.float32)) for k, s in shapes.items()}


def _prot(cid: str, seq: str, *, ptms=(), paired="", unpaired="") -> fi.ProteinChain:
  return fi.ProteinChain(id=cid, sequence=seq, ptms=list(ptms), paired_msa=paired, unpaired_msa=unpaired, templates=[])


def _featurise(fold_input: fi.Input, model_name: str) -> dict:
  spec = model_registry.get(model_name)
  ccd = decoded_ccd.get_ccd(user_ccd=fold_input.user_ccd)
  prep = model_features.prepare_input(fold_input, spec, ccd=ccd)
  run = lambda: featurisation.featurise_input(
      fold_input=prep, buckets=(64,), ccd=ccd, verbose=False, **model_registry.featurise_kwargs(spec)
  )
  return model_features.apply(run()[0], spec, fold_input=prep, refeaturise=run)


@pytest.mark.parametrize("seq_len", [16, 256, 300])
def test_opendde_confidence_pair_mask_fp16_no_overflow(seq_len):
  gc = model_config.GlobalConfig(bfloat16="all", half_dtype="float16", flash_attention_implementation="xla")

  def _fn(s_in, s_tr, z_tr, coords, tok_idx, atom_idx, mask):
    return opendde_confidence.OpenDDEConfidenceHead(
        c_s=32, c_z=32, c_s_inputs=32, global_config=gc,
        n_blocks=0, max_atoms_per_token=1, b_pae=4, b_pde=4, b_plddt=4, b_resolved=2,
    )(s_in, s_tr, z_tr, coords, tok_idx, atom_idx, mask)

  t = hk.transform(_fn)
  args = (
      jnp.zeros((seq_len, 32), jnp.float32), jnp.zeros((seq_len, 32), jnp.float32),
      jnp.zeros((seq_len, seq_len, 32), jnp.float32), jnp.zeros((seq_len, 3), jnp.float32),
      jnp.arange(seq_len, dtype=jnp.int32), jnp.zeros((seq_len,), dtype=jnp.int32),
      jnp.ones((seq_len,), jnp.float32),
  )
  rng = jax.random.PRNGKey(0)
  out = t.apply(t.init(rng, *args), rng, *args)
  assert np.isfinite(float(out["average_pde"])) and float(out["average_pde"]) == pytest.approx(16.0, rel=1e-3)


@pytest.mark.parametrize(("slots", "has_tmpl", "want"), [
    ("all", False, np.full((4, 2), 21, np.int32)),
    ("all", True, np.array([[0, 21], [0, 0], [0, 0], [0, 0]], np.int32)),
    ("first", True, np.array([[0, 21], [0, 0], [0, 0], [0, 0]], np.int32)),
    ("atoms", True, np.array([[0, 21], [21, 21], [21, 21], [21, 21]], np.int32)),
])
def test_empty_template_gap_matrix(slots, has_tmpl, want):
  mask = np.zeros((4, 2, 24), np.float32)
  if has_tmpl:
    mask[0, 0, :4] = 1.0
  batch = {"template_aatype": np.zeros((4, 2), np.int32), "template_atom_mask": mask, "asym_id": np.array([1, 2])}
  model_features._empty_template_gap(batch, slots=slots)
  np.testing.assert_array_equal(batch["template_aatype"], want)


@pytest.mark.parametrize("variant", ["boltz2", "intellifold2"])
def test_boltz_msa_skips_all_gap_paired_placeholders(variant):
  inp = fi.Input(
      name="gap_pair", rng_seeds=(1,),
      chains=(
          _prot("A", "ACDE", paired=">q\nACDE\n>p1\nACDF\n>p2\nACDG\n"),
          _prot("B", "FGHI", paired=">q\nFGHI\n>p1\n----\n>p2\nFGHK\n", unpaired=">q\nFGHI\n>u1\nFGHL\n"),
      ),
  )
  batch = _featurise(inp, variant)
  live = int(np.asarray(batch["msa_mask"]).any(-1).sum())
  msa_b, paired_b = np.asarray(batch["msa"])[:live, 4:8], np.asarray(batch["msa_paired"])[:live, 4]
  assert all(paired_b[r] == 0.0 for r in range(live) if (msa_b[r] == 21).all())


def test_rf3_msa_does_not_leak_protein_msa_into_bonded_ligand():
  inp = fi.Input(
      name="rf3_bond_zn", rng_seeds=(1,),
      chains=(_prot("A", "C", unpaired=">q\nC\n>h1\nD\n>h2\nE\n"), fi.Ligand(id="B", ccd_ids=("NAG", "ZN"))),
      bonded_atom_pairs=((("A", 1, "SG"), ("B", 1, "C1")),),
  )
  batch = _featurise(inp, "rf3")
  zn_tok = np.flatnonzero(np.asarray(batch["is_ligand"]).astype(bool) & np.asarray(batch["seq_mask"]).astype(bool))[-1]
  assert float(batch["profile"][zn_tok, 20]) == pytest.approx(1.0) and float(batch["profile"][zn_tok, 3]) == pytest.approx(0.0)


@pytest.mark.parametrize("full_table", [True, False])
def test_of3_paired_query_row_preserves_live_rows(full_table):
  inp = fi.Input(
      name="of3_full", rng_seeds=(1,),
      chains=(_prot("A", "ACDE", paired=">q\nACDE\n>p1\nACDF\n"), _prot("B", "FGHI", paired=">q\nFGHI\n>p1\nFGHK\n")),
  )
  n_rows = 3 if full_table else 4
  msa = np.full((n_rows, 8), 21, np.int32)
  msa[:3] = [[0, 4, 3, 6, 13, 7, 8, 9], [0, 4, 3, 13, 13, 7, 8, 11], [0, 4, 3, 2, 13, 7, 8, 12]]
  mask = np.zeros((n_rows, 8), np.int32)
  mask[:3] = 1
  batch = {"asym_id": np.array([1] * 4 + [2] * 4), "msa": msa, "msa_mask": mask,
           "deletion_matrix": np.zeros_like(msa), "num_alignments": np.asarray(3, np.int32)}
  model_features._of3_paired_query_row(batch, inp)
  assert int(batch["num_alignments"]) == 4 and batch["msa"].shape[0] == 4
  np.testing.assert_array_equal(batch["msa"][3], [0, 4, 3, 2, 13, 7, 8, 12])


@pytest.mark.parametrize("bad_res", [0, -1, 5, 999])
def test_chai1_constraints_rejects_out_of_bounds_residue(bad_res):
  p = _prot("A", "ACDE")
  layout = SimpleNamespace(chain_id=np.array([["A"]] * 4, dtype=object), res_id=np.array([[1], [2], [3], [4]], dtype=np.int32), atom_name=np.array([["CA"]] * 4, dtype=object))
  fake = SimpleNamespace(protein_chains=(p,), chains=(p,), residue_numbering=None,
                         constraints=(fi.ContactConstraint(token1=("A", 1), token2=("A", bad_res), max_distance=6.0),))
  with pytest.raises(ValueError, match="out of range"):
    model_features._chai1_constraints({"ref_mask": np.ones((4, 1), np.int32), "token_atoms_layout": layout}, fake)


def test_chiral_features_unsanitised_and_query_letter_nucleic_profile():
  cif = {
      "_chem_comp_atom.atom_id": ["C1", "F1", "CL1", "BR1"], "_chem_comp_atom.type_symbol": ["C", "F", "CL", "BR"],
      "_chem_comp_atom.charge": ["1", "0", "0", "0"], "_chem_comp_atom.pdbx_leaving_atom_flag": ["N", "N", "N", "N"],
      "_chem_comp_atom.pdbx_model_Cartn_x_ideal": ["0.0", "1.4", "-0.7", "-0.7"],
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal": ["0.0", "0.0", "1.2", "-1.2"],
      "_chem_comp_atom.pdbx_model_Cartn_z_ideal": ["0.0", "0.4", "0.4", "0.4"],
      "_chem_comp_bond.atom_id_1": ["C1", "C1", "C1"], "_chem_comp_bond.atom_id_2": ["F1", "CL1", "BR1"],
      "_chem_comp_bond.value_order": ["SING", "SING", "SING"],
  }
  mol, _ = chiral_features._unsanitised_mol(cif, heavy_only=True)
  assert mol.GetAtomWithIdx(0).GetNumExplicitHs() == 0

  q_fi = fi.Input(name="ql", rng_seeds=(1,), chains=(_prot("A", "ACDE", ptms=[("SEP", 2)]), fi.RnaChain(id="B", sequence="ACGU", modifications=[("PSU", 2)])))
  layout = SimpleNamespace(
      res_name=np.array([[r] for r in ("ALA", "SEP", "ASP", "GLU", "A", "PSU", "G", "U")], dtype=object),
      chain_id=np.array([["A"]] * 4 + [["B"]] * 4, dtype=object),
      res_id=np.array([[1], [2], [3], [4], [1], [2], [3], [4]], dtype=np.int32),
  )
  q_batch = {
      "is_protein": np.array([1, 1, 1, 1, 0, 0, 0, 0]), "is_rna": np.array([0, 0, 0, 0, 1, 1, 1, 1]),
      "ref_mask": np.ones((8, 1), np.int32), "token_atoms_layout": layout, "msa_mask": np.ones((3, 8), np.int32),
      "msa": np.array([[0, 20, 3, 6, 22, 30, 23, 25], [0, 20, 3, 6, 21, 21, 21, 21], [21, 21, 21, 21, 22, 30, 23, 25]], np.int32),
      "profile": np.zeros((8, 31), np.float32),
  }
  q_batch["profile"][1, 20] = q_batch["profile"][5, 30] = 1.0
  chiral_features.apply_query_letter_on_atomized(q_batch, q_fi)
  assert q_batch["msa"][:, 1].tolist() == [4, 4, 21] and float(q_batch["profile"][1, 4]) == pytest.approx(1.0)
  assert q_batch["msa"][:, 5].tolist() == [24, 21, 24] and float(q_batch["profile"][5, 24]) == pytest.approx(1.0)


@pytest.mark.parametrize(("q", "t"), [("acde", "ACDE"), ("AC-?1U", "ACX?2O"), ("", "ACDE")])
def test_boltz_offset_map_sanitises_non_blastp_chars(q, t):
  res = template_policy.boltz_offset_map(q, t)
  assert isinstance(res, dict) and (not q or res.get(0) == 0)


def test_folding_input_model_residue_numbering_and_json_refusal():
  p = _prot("A", "ACDE")
  inp = fi.Input(name="mnum", chains=(p,), model_residue_numbering={"A": (10, 11, 12, 13)}, rng_seeds=(1,))
  assert inp._model_residue_ids == {("A", 1): 10, ("A", 2): 11, ("A", 3): 12, ("A", 4): 13}
  with pytest.raises(ValueError, match="length"):
    fi.Input(name="bad_len", chains=(p,), model_residue_numbering={"A": (10, 11)}, rng_seeds=(1,))
  for bad_key in ("residueNumbering", "modelResidueNumbering"):
    raw = json.dumps({"dialect": "alphafold3", "version": 2, "name": "j", "modelSeeds": [1],
                      "sequences": [{"protein": {"id": "A", "sequence": "AC"}}], bad_key: {"A": [1, 2]}})
    with pytest.raises(ValueError, match=bad_key):
      fi.Input.from_json(raw)


@pytest.mark.parametrize(("env_val", "expected"), [("0", False), ("false", False), ("OFF", False), ("", False), ("1", True), ("true", True)])
def test_af2_mlm_x_and_negative_recycles(monkeypatch, env_val, expected):
  seen = []
  monkeypatch.setenv("AF2_MLM", env_val)
  monkeypatch.setattr(af2_msa, "make_msa_feats", lambda inp, key, **kw: (seen.append(kw["use_mlm"]), inp)[1])
  r = af2_runner.AF2Runner(model_type="alphafold2_ptm", use_bfloat16=False, model_params=[{}])
  inp = af2_features.blank_features(3)
  inp["opt"] = {"alpha": 1.0, "temp": 1.0, "soft": 0.0, "hard": 0.0}
  full, _ = r.features({"seq": jax.nn.one_hot(jnp.array([0, 20, 4]), 20)[None]}, inp)
  assert seen == [expected] and np.asarray(full["aatype"]).tolist() == [0, 20, 4]
  with pytest.raises(ValueError, match="num_recycle"):
    af2_runner.AF2Runner(model_type="alphafold2_ptm", num_recycle=-1, use_bfloat16=False, model_params=[{}])
  with pytest.raises(ValueError, match="num_recycles"):
    af2_inference.AF2ModelRunner(model_registry.get("af2_ptm"), device=None, model_dir="/unused", num_recycles=-1)


@pytest.mark.parametrize(("ret_emb", "ret_dgram"), [(False, False), (True, False), (False, True), (True, True)])
def test_af2_extract_embeddings_and_distogram_flags(ret_emb, ret_dgram):
  mr = af2_inference.AF2ModelRunner(
      model_registry.get("af2_ptm"), device=None, model_dir="/unused",
      return_embeddings=ret_emb, return_distogram=ret_dgram,
  )
  out = {"representations": {"single": np.zeros((4, 8), np.float32), "pair": np.zeros((4, 4, 8), np.float32)},
         "distogram": {"logits": np.zeros((4, 4, 64), np.float32)}}
  assert (mr.extract_embeddings(out, 3) is not None) is ret_emb and (mr.extract_distogram(out, 3) is not None) is ret_dgram


@pytest.mark.parametrize("model_name", [
    "alphafold3", "boltz2", "chai1", "protenix", "rf3", "intellifold2",
    "openbind0", "opendde_v2", "helixfold3", "esmfold2", "bioemu2",
])
def test_zero_weight_featurise_matrix_and_defaults(model_name):
  assert run_alphafold._NUM_RECYCLES.default == 10
  chains = [_prot("A", "ACDE")]
  constraints = ()
  if model_name == "boltz2":
    chains.append(_prot("B", "FGHI"))
    constraints = (fi.ContactConstraint(token1=("A", 1), token2=("B", 2), max_distance=8.0),)
  batch = _featurise(fi.Input(name=f"m_{model_name}", chains=tuple(chains), constraints=constraints, rng_seeds=(1,)), model_name)
  assert int(np.asarray(batch["seq_mask"]).sum()) == (8 if model_name == "boltz2" else 4)
  assert np.all(np.isfinite(np.asarray(batch["profile"])))
  if model_name == "boltz2":
    assert float(batch["contact_threshold"][0, 5]) == pytest.approx(8.0)


@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16"])
def test_rfd4p_converter_dtypes_manifest_and_validation(tmp_path, dtype):
  ckpt, out = tmp_path / "ckpt", tmp_path / "dir.bin.zst" / "out"
  ckpt.mkdir()
  cfg = _mini_rfd4p_config()
  (ckpt / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
  _write_safetensors(ckpt / "model.safetensors", _mini_rfd4p_tensors(dtype))

  blob = rfd4p.convert(ckpt, out)
  assert rfd4p._variant_blob_path(blob, ".fp16") == os.path.join(str(out), "rfd4p.fp16.bin.zst")
  manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
  assert manifest["trunk"]["pair_update_layers"] == [True, False, True, False] and manifest["trunk"]["modes"]["norm"] == "rmsnorm"
  assert manifest["meta"]["dec_nlayers"] == 2 and manifest["meta"]["dec_token_dim"] == 16
  for suffix in ("", ".fp16", ".int8"):
    with open(rfd4p._variant_blob_path(blob, suffix), "rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as s:
      recs = {(sc, nm): a for sc, nm, a in read_records(s)}
    assert ("", "global_scale") in recs
    assert json.loads(recs[("__meta__", "__manifest__")].tobytes().decode("utf-8")) == manifest

  bad_st = tmp_path / "bad.safetensors"
  _write_safetensors(bad_st, {"nn.ca_linear.weight": ("I64", np.zeros((3, 16), np.int64))})
  with pytest.raises(ValueError, match="unsupported dtype"):
    rfd4p.params_tree(bad_st)
  with pytest.raises(ValueError, match="shape mismatch"):
    rfd4p.validate_shapes({"nn.ca_linear.1": {"weight": np.zeros((9, 16), np.float32)}}, cfg)
  with pytest.raises(ValueError, match="layer index out of range"):
    rfd4p.validate_shapes({"nn.transformer_layers.9.mhba.mha.to_q": {"weight": np.zeros((16, 16), np.float32)}}, cfg)
