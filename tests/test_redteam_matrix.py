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
from alphafold3.model import model as af3_model
from alphafold3.model import model_config, model_registry
from alphafold3.model.network import confidence_head, opendde_confidence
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
      "nn.transformer_layers.1.mhba.mha.to_bias.weight": (4, 12), "nn.transformer_layers.2.mhba.mha.to_bias.weight": (4, 12),
      "nn.transformer_layers.3.mhba.mha.to_bias.weight": (4, 12),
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
  # 2-chain fixture: p1 is all-gap on chain B, so only query, keyed query, and
  # p2 (ACDG/FGHK -> terminal tokens 7/11) form paired rows; p1 (ACDF -> 13)
  # stays unpaired and never pairs against an all-gap placeholder on chain B.
  inp = fi.Input(
      name="gap_pair", rng_seeds=(1,),
      chains=(
          _prot("A", "ACDE", paired=">q\nACDE\n>p1\nACDF\n>p2\nACDG\n"),
          _prot("B", "FGHI", paired=">q\nFGHI\n>p1\n----\n>p2\nFGHK\n", unpaired=">q\nFGHI\n>u1\nFGHL\n"),
      ),
  )
  batch = _featurise(inp, variant)
  live = int(np.asarray(batch["msa_mask"]).any(-1).sum())
  assert live == 5
  msa_a = np.asarray(batch["msa"])[:live, 0:4]
  msa_b = np.asarray(batch["msa"])[:live, 4:8]
  paired_a = np.asarray(batch["msa_paired"])[:live, 0]
  paired_b = np.asarray(batch["msa_paired"])[:live, 4]
  assert paired_a.tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]
  assert paired_b.tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]
  # Paired rows carry query (E=6, I=9), keyed query (E=6, I=9), and p2 (G=7, K=11).
  assert msa_a[:3, 3].tolist() == [6, 6, 7]
  assert msa_b[:3, 3].tolist() == [9, 9, 11]
  # Unpaired rows retain ACDF (F=13) on A and FGHL (L=10) on B.
  assert 13 in msa_a[3:, 3].tolist()
  assert 10 in msa_b[3:, 3].tolist()
  assert not any((msa_b[r] == 21).all() for r in range(3))

  # 3-chain fixture: p1 & p3 pair across A and C while B has all-gap rows,
  # forcing at least one real all-gap row in B's paired block with paired_b == 0.
  inp3 = fi.Input(
      name="gap_pair_3c", rng_seeds=(1,),
      chains=(
          _prot("A", "ACDE", paired=">q\nACDE\n>p1\nACDF\n>p2\nACDG\n>p3\nACDH\n"),
          _prot("B", "FGHI", paired=">q\nFGHI\n>p1\n----\n>p2\nFGHK\n>p3\n----\n"),
          _prot("C", "MNPQ", paired=">q\nMNPQ\n>p1\nMNPR\n>p2\nMNPS\n>p3\nMNPT\n"),
      ),
  )
  batch3 = _featurise(inp3, variant)
  live3 = int(np.asarray(batch3["msa_mask"]).any(-1).sum())
  msa3_b = np.asarray(batch3["msa"])[:live3, 4:8]
  paired3_a = np.asarray(batch3["msa_paired"])[:live3, 0]
  paired3_b = np.asarray(batch3["msa_paired"])[:live3, 4]
  paired3_c = np.asarray(batch3["msa_paired"])[:live3, 8]
  all_gap_b_rows = [r for r in range(live3) if (msa3_b[r] == 21).all()]
  assert len(all_gap_b_rows) >= 1
  for r in all_gap_b_rows:
    assert paired3_b[r] == 0.0
  # A & C pair on query, keyed query, p1, p2, p3 (5 rows); B only pairs on query, keyed query, p2 (3 rows).
  assert int(paired3_a.sum()) == 5 and int(paired3_c.sum()) == 5
  assert int(paired3_b.sum()) == 3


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


def test_chiral_query_letter_unknown_nucleic_and_profile_mass_conservation():
  # Unknown nucleic letter 'N' on atomized modified DNA (5CM) and RNA (PSU)
  # must map to unknown nucleic class 30, never protein UNK (20); protein 'X'
  # stays on class 20.
  inp = fi.Input(
      name="unk_nuc", rng_seeds=(1,),
      chains=(
          fi.DnaChain(id="A", sequence="ANC", modifications=[("5CM", 2)]),
          fi.RnaChain(id="B", sequence="ANU", modifications=[("PSU", 2)]),
          _prot("C", "AXC", ptms=[("SEP", 2)]),
      ),
  )
  layout = SimpleNamespace(
      res_name=np.array([[r] for r in ("DA", "5CM", "DC", "A", "PSU", "U", "ALA", "SEP", "CYS")], dtype=object),
      chain_id=np.array([["A"]] * 3 + [["B"]] * 3 + [["C"]] * 3, dtype=object),
      res_id=np.array([[1], [2], [3], [1], [2], [3], [1], [2], [3]], dtype=np.int32),
  )
  # Start DNA pos 2 at DC (28) and RNA pos 2 at U (25) and protein pos 2 at SER (15)
  # so old != cls and apply_query_letter_on_atomized must rewrite each.
  batch = {
      "is_protein": np.array([0, 0, 0, 0, 0, 0, 1, 1, 1]),
      "is_rna": np.array([0, 0, 0, 1, 1, 1, 0, 0, 0]),
      "is_dna": np.array([1, 1, 1, 0, 0, 0, 0, 0, 0]),
      "ref_mask": np.ones((9, 1), np.int32),
      "token_atoms_layout": layout,
      "msa_mask": np.ones((2, 9), np.int32),
      "msa": np.array([
          [26, 28, 28, 22, 25, 25, 0, 15, 4],
          [26, 28, 28, 22, 25, 25, 0, 15, 4],
      ], np.int32),
      "profile": np.zeros((9, 31), np.float32),
  }
  batch["profile"][1, 28] = batch["profile"][4, 25] = batch["profile"][7, 15] = 1.0
  chiral_features.apply_query_letter_on_atomized(batch, inp)
  assert batch["msa"][:, 1].tolist() == [30, 30]
  assert float(batch["profile"][1, 30]) == pytest.approx(1.0) and float(batch["profile"][1, 20]) == 0.0
  assert batch["msa"][:, 4].tolist() == [30, 30]
  assert float(batch["profile"][4, 30]) == pytest.approx(1.0) and float(batch["profile"][4, 20]) == 0.0
  assert batch["msa"][:, 7].tolist() == [20, 20]
  assert float(batch["profile"][7, 20]) == pytest.approx(1.0)

  # Profile mass conservation: normalized profile with 0.5 old / 0.5 other and
  # merged MSA rows [old, old, other] (hit.sum()/n = 2/3 > 0.5) must cap delta
  # so row sums remain exact 1.0 (never 1.166667 > 1.0).
  p_fi = fi.Input(name="mass", rng_seeds=(1,), chains=(_prot("A", "ACDE", ptms=[("SEP", 2)]),))
  p_layout = SimpleNamespace(
      res_name=np.array([["ALA"], ["SEP"], ["ASP"], ["GLU"]], dtype=object),
      chain_id=np.array([["A"]] * 4, dtype=object),
      res_id=np.array([[1], [2], [3], [4]], dtype=np.int32),
  )
  p_batch = {
      "is_protein": np.ones(4, np.int32), "is_rna": np.zeros(4, np.int32),
      "ref_mask": np.ones((4, 1), np.int32), "token_atoms_layout": p_layout,
      "msa_mask": np.ones((3, 4), np.int32),
      "msa": np.array([[0, 20, 3, 6], [0, 20, 3, 6], [0, 3, 3, 6]], np.int32),
      "profile": np.zeros((4, 31), np.float32),
  }
  p_batch["profile"][1, 20] = 0.5
  p_batch["profile"][1, 3] = 0.5
  chiral_features.apply_query_letter_on_atomized(p_batch, p_fi)
  row = p_batch["profile"][1]
  assert np.all(row >= 0.0) and np.all(row <= 1.0)
  assert float(row.sum()) == pytest.approx(1.0)
  assert float(row[20]) == pytest.approx(0.0)
  assert float(row[4]) == pytest.approx(0.5)
  assert float(row[3]) == pytest.approx(0.5)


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
def test_af2_mlm_env_and_negative_recycles(monkeypatch, env_val, expected):
  seen = []
  real_make_msa_feats = af2_msa.make_msa_feats

  def _spy(inp, key, **kw):
    seen.append(kw["use_mlm"])
    return real_make_msa_feats(inp, key, **kw)

  monkeypatch.setenv("AF2_MLM", env_val)
  monkeypatch.setattr(af2_msa, "make_msa_feats", _spy)
  r = af2_runner.AF2Runner(model_type="alphafold2_ptm", use_bfloat16=False, model_params=[{}])
  inp = af2_features.blank_features(3)
  inp["opt"] = {"alpha": 1.0, "temp": 1.0, "soft": 0.0, "hard": 0.0}
  full, _ = r.features({"seq": jax.nn.one_hot(jnp.array([0, 20, 4]), 20)[None]}, inp)
  assert seen == [expected] and np.asarray(full["aatype"]).tolist() == [0, 20, 4]
  with pytest.raises(ValueError, match="num_recycle"):
    af2_runner.AF2Runner(model_type="alphafold2_ptm", num_recycle=-1, use_bfloat16=False, model_params=[{}])
  with pytest.raises(ValueError, match="num_recycles"):
    af2_inference.AF2ModelRunner(model_registry.get("af2_ptm"), device=None, model_dir="/unused", num_recycles=-1)


@pytest.mark.parametrize("model_type", ["alphafold2_ptm", "alphafold2_multimer_v3"])
@pytest.mark.parametrize("use_cluster_profile", [False, True])
def test_af2_real_msa_profile_unknown_x_not_alanine(monkeypatch, model_type, use_cluster_profile):
  # Runs REAL make_msa_feats (no monkeypatch) on AXC ([0, 20, 4]) across both
  # pssm_hard=False (ptm) and pssm_hard=True (multimer) so X stays in channel
  # 20 and never collapses into Alanine (channel 0).
  monkeypatch.setenv("AF2_MLM", "0")
  r = af2_runner.AF2Runner(
      model_type=model_type, use_bfloat16=False,
      use_cluster_profile=use_cluster_profile, model_params=[{}],
  )
  inp = af2_features.blank_features(3)
  inp["opt"] = {"alpha": 1.0, "temp": 1.0, "soft": 0.0, "hard": 0.0}
  inp["msa_extra"] = np.array([[0, 20, 4]], np.int32)
  inp["deletion_matrix_extra"] = np.zeros((1, 3), np.float32)
  full, _ = r.features({"seq": jax.nn.one_hot(jnp.array([0, 20, 4]), 20)[None]}, inp)
  msa_feat = np.asarray(full["msa_feat"])
  msa_row0 = msa_feat[0, :, :23]
  profile = msa_feat[0, :, 25:48]
  target_feat = np.asarray(full["target_feat"])
  assert np.asarray(full["aatype"]).tolist() == [0, 20, 4]
  assert float(msa_row0[1, 20]) > 0.99 and float(msa_row0[1, 0]) == 0.0
  assert float(profile[1, 20]) > 0.99 and float(profile[1, 0]) == 0.0
  assert float(target_feat[1, :20].sum()) == 0.0


@pytest.mark.parametrize(("ret_emb", "ret_dgram"), [(False, False), (True, False), (False, True), (True, True)])
def test_af2_extract_embeddings_and_distogram_flags(ret_emb, ret_dgram):
  mr = af2_inference.AF2ModelRunner(
      model_registry.get("af2_ptm"), device=None, model_dir="/unused",
      return_embeddings=ret_emb, return_distogram=ret_dgram,
  )
  out = {"representations": {"single": np.zeros((4, 8), np.float32), "pair": np.zeros((4, 4, 8), np.float32)},
         "distogram": {"logits": np.zeros((4, 4, 64), np.float32)}}
  # Direct calls always extract from result regardless of runner flags.
  direct_emb = mr.extract_embeddings(out, 3)
  direct_dgram = mr.extract_distogram(out, 3)
  assert direct_emb is not None and direct_emb["single_embeddings"].shape == (3, 8)
  assert direct_dgram is not None and direct_dgram.shape == (3, 3, 64)
  # Runner caller boundary (run_prepared_structure) gates optional extraction.
  fake_part = [SimpleNamespace(metadata={"token_chain_ids": ["A", "A", "A"]})]
  mr.__dict__["model_params"] = [{}]
  mr.run_inference = lambda ex, key, model_index=0: out
  mr.extract_inference_results = lambda batch, result, target_name: fake_part
  inp = fi.Input(name="af2_flags", chains=(_prot("A", "ACD"),), rng_seeds=(1,))
  (res,) = run_alphafold.run_prepared_structure(inp, [{}], mr)
  assert (res.embeddings is not None) is ret_emb
  assert (res.distogram is not None) is ret_dgram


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


def test_rfd4p_safetensors_strict_validation(tmp_path):
  def _write_raw(name: str, header_str: str, payload: bytes):
    hb = header_str.encode("utf-8")
    p = tmp_path / name
    p.write_bytes(struct.pack("<Q", len(hb)) + hb + payload)
    return p

  # Duplicate JSON keys must fail instead of silently overwriting.
  dup = _write_raw(
      "dup.safetensors",
      '{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}',
      b"\x00" * 4,
  )
  with pytest.raises(ValueError, match="duplicate JSON key"):
    rfd4p.params_tree(dup)

  # Overlapping data_offsets must fail.
  overlap = _write_raw(
      "overlap.safetensors",
      json.dumps({
          "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
          "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
      }),
      b"\x00" * 12,
  )
  with pytest.raises(ValueError, match="overlapping data_offsets"):
    rfd4p.params_tree(overlap)

  # Gap in data_offsets must fail.
  gap = _write_raw(
      "gap.safetensors",
      json.dumps({
          "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
          "b": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]},
      }),
      b"\x00" * 12,
  )
  with pytest.raises(ValueError, match="non-contiguous data_offsets"):
    rfd4p.params_tree(gap)

  # Trailing unreferenced bytes must fail.
  trailing = _write_raw(
      "trailing.safetensors",
      json.dumps({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}),
      b"\x00" * 8,
  )
  with pytest.raises(ValueError, match="payload size"):
    rfd4p.params_tree(trailing)

  # Boolean, negative, and int64-overflowing shapes must fail.
  for label, bad_shape, pat in (
      ("bool", [True], "malformed shape"),
      ("neg", [-1], "malformed shape"),
      ("overflow", [1 << 32, 1 << 32], "byte length"),
  ):
    bad = _write_raw(
        f"{label}.safetensors",
        json.dumps({"a": {"dtype": "F32", "shape": bad_shape, "data_offsets": [0, 4]}}),
        b"\x00" * 4,
    )
    with pytest.raises(ValueError, match=pat):
      rfd4p.params_tree(bad)


def test_rfd4p_native_weight_validation_and_tri_mult_gate_manifest(tmp_path):
  cfg = _mini_rfd4p_config()
  rng = np.random.default_rng(1)
  native_shapes = {
      "global_scale": (1,),
      "nn.init_repr_factory.linear_out.weight": (16, 10),
      "nn.cond_factory.linear_out.weight": (8, 6),
      "nn.pair_repr_builder.init_repr_factory.linear_out.weight": (12, 4),
      "nn.transformer_layers.0.mhba.mha.to_qkv.weight": (48, 16),
      "nn.transformer_layers.0.mhba.mha.to_out_node.weight": (16, 16),
      "nn.transformer_layers.0.mhba.mha.to_g.weight": (16, 16),
      "nn.transformer_layers.0.mhba.mha.to_bias.weight": (4, 12),
      "nn.transformer_layers.1.mhba.mha.to_bias.weight": (4, 12),
      "nn.transformer_layers.2.mhba.mha.to_bias.weight": (4, 12),
      "nn.transformer_layers.3.mhba.mha.to_bias.weight": (4, 12),
      "nn.pair_update_layers.0.tri_mult_out.layer_norm_in.weight": (12,),
      "nn.pair_update_layers.0.tri_mult_out.linear_a_p.weight": (8, 12),
      "nn.pair_update_layers.0.tri_mult_out.linear_a_g.weight": (8, 12),
      "nn.pair_update_layers.0.tri_mult_out.linear_b_p.weight": (8, 12),
      "nn.pair_update_layers.0.tri_mult_out.linear_b_g.weight": (8, 12),
      "nn.pair_update_layers.0.tri_mult_out.layer_norm_out.weight": (8,),
      "nn.pair_update_layers.0.tri_mult_out.linear_z.weight": (12, 8),
      "nn.pair_update_layers.0.tri_mult_out.linear_g.weight": (12, 12),
      "nn.pair_update_layers.2.tri_mult_in.layer_norm_in.weight": (12,),
      "nn.ca_linear.1.weight": (3, 16),
      "nn.local_latents_linear.1.weight": (6, 16),
      "nn.sequence_readout.1.weight": (147, 16),
      "autoencoder.encoder.init_repr_factory.linear_out.weight": (16, 10),
      "autoencoder.encoder.transformer_layers.0.mhba.mha.to_qkv.weight": (48, 16),
      "autoencoder.encoder.latent_proj.weight": (12, 16),
      "autoencoder.decoder.init_repr_factory.linear_out.weight": (16, 10),
      "autoencoder.decoder.transformer_layers.0.mhba.mha.to_qkv.weight": (48, 16),
      "autoencoder.decoder.transformer_layers.0.mhba.mha.to_out_node.weight": (16, 16),
      "autoencoder.decoder.coord_head.weight": (111, 16),
  }
  ckpt, out = tmp_path / "native_ckpt", tmp_path / "native_out"
  ckpt.mkdir()
  (ckpt / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
  _write_safetensors(
      ckpt / "model.safetensors",
      {k: ("F32", rng.standard_normal(s).astype(np.float32)) for k, s in native_shapes.items()},
  )
  rfd4p.convert(ckpt, out)
  manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
  assert manifest["trunk"]["modes"]["tri_mult_gate"] == "sigmoid"
  assert manifest["meta"]["tri_mult_gate"] == "sigmoid"
  assert manifest["autoencoder"]["decoder"]["modes"]["tri_mult_gate"] == "none"
  assert manifest["meta"]["dec_tri_mult_gate"] == "none"

  # Corrupted native RFD4-Proteina tensors must be rejected.
  bad_cases = [
      {"nn.transformer_layers.0.mhba.mha.to_qkv": {"weight": np.zeros((1, 1), np.float32)}},
      {"nn.transformer_layers.0.mhba.mha.to_out_node": {"weight": np.zeros((8, 16), np.float32)}},
      {"nn.pair_repr_builder.init_repr_factory.linear_out": {"weight": np.zeros((5, 4), np.float32)}},
      {"nn.pair_update_layers.0.tri_mult_out.layer_norm_in": {"weight": np.zeros((7,), np.float32)}},
      {"nn.pair_update_layers.0.tri_mult_out.linear_z": {"weight": np.zeros((12, 3), np.float32)}},
      {"nn.pair_update_layers.0.tri_mult_out.linear_g": {"weight": np.zeros((4, 12), np.float32)}},
  ]
  for bad_tree in bad_cases:
    with pytest.raises(ValueError, match="shape mismatch"):
      rfd4p.validate_shapes(bad_tree, cfg)


def test_rf3_bonded_glycan_confidence_uses_output_asym_id(monkeypatch):
  def _p(cid: str, seq: str) -> dict:
    return {"protein": dict(id=cid, sequence=seq, unpairedMsa="", pairedMsa="", templates=[])}

  job = dict(
      name="bonded_glycan", dialect="alphafold3", version=3, modelSeeds=[1],
      sequences=[
          _p("A", "GSNTAM"), _p("D", "MKVLA"),
          {"ligand": dict(id="B", ccdCodes=["NAG"])},
          {"ligand": dict(id="C", ccdCodes=["NAG"])},
      ],
      bondedAtomPairs=[[["A", 3, "ND2"], ["B", 1, "C1"]], [["B", 1, "O4"], ["C", 1, "C1"]]],
  )
  spec = model_registry.get("rosettafold3")
  fold_in = model_features.prepare_input(fi.Input.from_json(json.dumps(job)), spec)

  def _raw():
    return featurisation.featurise_input(
        fold_input=fold_in, buckets=None, ccd=decoded_ccd.get_ccd(user_ccd=fold_in.user_ccd),
        **model_registry.featurise_kwargs(spec),
    )

  (batch,) = _raw()
  batch = model_features.apply(batch, spec, fold_input=fold_in, has_msa=False, seed=1, refeaturise=_raw)
  # Network features retain RF3 merged pn_unit asym_id (3 units), while
  # output_asym_id preserves the 4 original job chains for TM d0/interface.
  assert sorted(np.unique(batch["asym_id"]).tolist()) == [1, 2, 3]
  assert sorted(np.unique(batch["output_asym_id"]).tolist()) == [1, 2, 3, 4]

  # Verify ConfidenceHead.__call__ wires output_asym_id (not merged asym_id) into
  # _get_tmscore_adjusted_pae while keeping asym_id for network features.
  batch_obj = af3_model.feat_batch.Batch.from_data_dict(batch)
  assert batch_obj.token_features.output_asym_id is not None
  seen_tm_asym = []
  orig_get_tm = confidence_head.ConfidenceHead._get_tmscore_adjusted_pae

  def _spy_tm(self, **kw):
    seen_tm_asym.append(np.asarray(kw["asym_id"]))
    return orig_get_tm(self, **kw)

  monkeypatch.setattr(confidence_head.ConfidenceHead, "_get_tmscore_adjusted_pae", _spy_tm)
  head_cfg = confidence_head.ConfidenceHead.Config()
  head_cfg.pairformer.num_layer = 0
  gcfg = model_config.GlobalConfig(
      model="rosettafold3", bfloat16="none",
      flash_attention_implementation="xla", glu_kernel="xla",
  )
  n_tok = batch_obj.token_features.mask.shape[0]

  @hk.transform
  def _run_head():
    return confidence_head.ConfidenceHead(head_cfg, gcfg)(
        dense_atom_positions=jnp.zeros((n_tok, 24, 3), jnp.float32),
        embeddings={
            "single": jnp.zeros((n_tok, 16)),
            "pair": jnp.zeros((n_tok, n_tok, 8)),
            "target_feat": jnp.zeros((n_tok, 16)),
        },
        seq_mask=jnp.asarray(batch_obj.token_features.mask),
        token_atoms_to_pseudo_beta=batch_obj.pseudo_beta_info.token_atoms_to_pseudo_beta,
        asym_id=jnp.asarray(batch_obj.token_features.asym_id),
        output_asym_id=jnp.asarray(batch_obj.token_features.output_asym_id),
        token_features=batch_obj.token_features,
    )

  head_params = _run_head.init(jax.random.PRNGKey(0))
  _run_head.apply(head_params, jax.random.PRNGKey(0))
  assert seen_tm_asym and np.array_equal(seen_tm_asym[-1], batch["output_asym_id"])
  assert not np.array_equal(seen_tm_asym[-1], batch["asym_id"])

  # Verify exact one-hot 2.25 A PAE oracle through Model.get_inference_result.
  seq_mask = jnp.asarray(batch["seq_mask"])
  pad = seq_mask.shape[0]
  pair_mask = seq_mask.astype(bool)[:, None] & seq_mask.astype(bool)[None, :]
  bin_centers = jnp.arange(64, dtype=jnp.float32) * 0.5 + 0.25
  pae_probs = jnp.zeros((pad, pad, 64), jnp.float32).at[:, :, 4].set(1.0)  # 2.25 A
  tm_g, tm_i = confidence_head.tmscore_adjusted_pae(
      asym_id=jnp.asarray(batch_obj.token_features.output_asym_id),
      seq_mask=seq_mask, pair_mask=pair_mask, bin_centers=bin_centers, pae_probs=pae_probs,
  )
  atoms = np.asarray(batch["pred_dense_atom_mask"]).shape
  result = {
      "diffusion_samples": {"atom_positions": np.zeros((1, *atoms, 3), np.float32)},
      "predicted_lddt": np.full((1, *atoms), 80.0, np.float32),
      "full_pae": np.full((1, pad, pad), 2.25, np.float32),
      "full_pde": np.full((1, pad, pad), 2.25, np.float32),
      "tmscore_adjusted_pae_global": np.asarray(tm_g)[None],
      "tmscore_adjusted_pae_interface": np.asarray(tm_i)[None],
      "distogram": {"contact_probs": np.ones((pad, pad), np.float32)},
      "__identifier__": b"rosettafold3",
  }
  (res,) = af3_model.Model.get_inference_result(batch=batch, result=result, model_name="rosettafold3")
  idx = {c: i for i, c in enumerate(res.predicted_structure.chains)}
  cpi = res.metadata["chain_pair_iptm"]
  assert float(cpi[idx["A"], idx["A"]]) == pytest.approx(0.0056, abs=5e-4)
  assert float(cpi[idx["B"], idx["B"]]) == pytest.approx(0.0056, abs=5e-4)
  assert float(cpi[idx["B"], idx["C"]]) == pytest.approx(0.1973, abs=5e-4)

  # Ordinary AF3 does not rewrite asym_id and leaves output_asym_id unset.
  af3_batch = _featurise(fi.Input.from_json(json.dumps(job)), "alphafold3")
  assert "output_asym_id" not in af3_batch

  # Unbonded RF3 preserves identical job-chain partition between asym_id and output_asym_id.
  unbonded = dict(job, name="unbonded_glycan", bondedAtomPairs=[])
  rf3_unbonded = _featurise(fi.Input.from_json(json.dumps(unbonded)), "rosettafold3")
  unb_mask = np.asarray(rf3_unbonded["seq_mask"]).astype(bool)
  assert len(np.unique(rf3_unbonded["asym_id"][unb_mask])) == 4
  assert len(np.unique(rf3_unbonded["output_asym_id"][unb_mask])) == 4
