"""RFD4-Proteina's checkpoint as an af3-any-model blob, its state dict verbatim.

    PYTHONPATH=src python -m converters.rfd4p --checkpoint <dir with model.safetensors and config.json> --out <dir>

RFD4-Proteina (Institute for Protein Design, University of Washington; released by NVIDIA as `nvidia/RFD4-Proteina`,
BSD 3-Clause) is not an AlphaFold 3 graph and this library does not run it: the blob is for the native ports, which
read each tensor by its PyTorch name. Every key `a.b.c.weight` becomes one record, scope `a.b.c` and name `weight`
(dotless top-level keys use the empty root scope `""`). Safetensors in `F32`, `F16`, or `BF16` are converted to
float32, validated against `config.json`, and emitted with normalized architecture manifest metadata both inside
`__meta__/__manifest__` and beside `config.json` as `manifest.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import struct
from typing import Any

import numpy as np

from converters.common import write_params_blob
from converters.quantise import requantise_blob

__all__ = [
    "build_manifest",
    "convert",
    "main",
    "params_tree",
    "validate_shapes",
]

_SAFETENSORS_ITEMSIZE = {"F32": 4, "F16": 2, "BF16": 2}
_LAYER_RE = re.compile(r"^(.*)\.transformer_layers\.(\d+)(?:\.|$)")
_PAIR_UPDATE_RE = re.compile(r"^(.*)\.pair_update_layers\.(\d+)(?:\.|$)")


def _variant_blob_path(path: str, suffix: str) -> str:
  """Insert `suffix` before a trailing `.bin.zst` on the filename only."""
  parent, fname = os.path.split(path)
  if fname.endswith(".bin.zst"):
    stem = fname[: -len(".bin.zst")]
    out_name = f"{stem}{suffix}.bin.zst"
  else:
    out_name = f"{fname}{suffix}"
  return os.path.join(parent, out_name)


def _decode_tensor(raw: memoryview, dtype: str, shape: list[int], path: str, key: str) -> np.ndarray:
  itemsize = _SAFETENSORS_ITEMSIZE.get(dtype)
  if itemsize is None:
    raise ValueError(f"{path}: {key} has unsupported dtype {dtype!r} (expected F32, F16, or BF16)")
  expected_bytes = math.prod(shape) * itemsize
  if len(raw) != expected_bytes:
    raise ValueError(f"{path}: {key} byte length {len(raw)} != expected {expected_bytes} for {dtype} {shape}")
  if dtype == "F32":
    return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
  if dtype == "F16":
    return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
  # BF16: shift 16-bit IEEE 754 upper half into float32 bits without extra deps.
  u16 = np.frombuffer(raw, dtype="<u2")
  return (u16.astype(np.uint32) << 16).view("<f4").reshape(shape)


def _no_duplicate_json_keys(path: str):
  def hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
      if k in out:
        raise ValueError(f"{path}: duplicate JSON key {k!r} in safetensors header")
      out[k] = v
    return out
  return hook


def params_tree(safetensors_path: str | os.PathLike[str]) -> dict[str, dict[str, np.ndarray]]:
  """Read a safetensors state dict (`F32`, `F16`, `BF16`) into `{scope: {name: float32 array}}`."""
  path = os.fspath(safetensors_path)
  with open(path, "rb") as f:
    raw_len = f.read(8)
    if len(raw_len) < 8:
      raise ValueError(f"{path}: truncated safetensors header length")
    header_len = struct.unpack("<Q", raw_len)[0]
    header_bytes = f.read(header_len)
    if len(header_bytes) < header_len:
      raise ValueError(f"{path}: truncated safetensors header")
    try:
      header = json.loads(
          header_bytes.decode("utf-8"),
          object_pairs_hook=_no_duplicate_json_keys(path),
      )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
      raise ValueError(f"{path}: invalid safetensors JSON header") from exc
    if not isinstance(header, dict):
      raise ValueError(f"{path}: safetensors header must be a JSON object")
    data = memoryview(f.read())

  entries: list[tuple[int, int, str, str, str, str, list[int]]] = []
  for key, meta in header.items():
    if key == "__metadata__":
      if meta is not None and not isinstance(meta, dict):
        raise ValueError(f"{path}: malformed __metadata__ entry")
      continue
    if not key:
      raise ValueError(f"{path}: empty tensor key")
    if "." in key:
      scope, _, name = key.rpartition(".")
      if not scope or not name:
        raise ValueError(f"{path}: malformed tensor key {key!r}")
    else:
      scope, name = "", key
    if not isinstance(meta, dict) or "dtype" not in meta or "shape" not in meta or "data_offsets" not in meta:
      raise ValueError(f"{path}: malformed metadata for {key!r}")
    dtype = meta["dtype"]
    if not isinstance(dtype, str) or dtype not in _SAFETENSORS_ITEMSIZE:
      raise ValueError(f"{path}: {key} has unsupported dtype {dtype!r} (expected F32, F16, or BF16)")
    raw_shape = meta["shape"]
    if not isinstance(raw_shape, list) or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in raw_shape):
      raise ValueError(f"{path}: malformed shape {raw_shape!r} for {key!r}")
    offsets = meta["data_offsets"]
    if (
        not isinstance(offsets, list)
        or len(offsets) != 2
        or any(isinstance(o, bool) or not isinstance(o, int) for o in offsets)
    ):
      raise ValueError(f"{path}: malformed data_offsets {offsets!r} for {key!r}")
    start, end = offsets
    if not (0 <= start <= end <= len(data)):
      raise ValueError(f"{path}: out-of-bounds data_offsets {[start, end]} for {key!r}")
    expected_bytes = math.prod(raw_shape) * _SAFETENSORS_ITEMSIZE[dtype]
    if end - start != expected_bytes:
      raise ValueError(
          f"{path}: {key} byte length {end - start} != expected {expected_bytes} for {dtype} {raw_shape}"
      )
    entries.append((start, end, key, scope, name, dtype, raw_shape))

  entries.sort(key=lambda item: (item[0], item[1]))
  cursor = 0
  for start, end, key, *_ in entries:
    if start < cursor:
      raise ValueError(f"{path}: overlapping data_offsets for {key!r} ({start} < {cursor})")
    if start > cursor:
      raise ValueError(f"{path}: non-contiguous data_offsets before {key!r} (expected {cursor}, got {start})")
    cursor = end
  if cursor != len(data):
    raise ValueError(f"{path}: payload size {len(data)} != covered tensor bytes {cursor}")

  tree: dict[str, dict[str, np.ndarray]] = {}
  for start, end, key, scope, name, dtype, shape in entries:
    arr = _decode_tensor(data[start:end], dtype, shape, path, key)
    if name in tree.setdefault(scope, {}):
      raise ValueError(f"{path}: duplicate key {key!r}")
    tree[scope][name] = arr
  return tree


def _flat_shapes(tree: dict[str, dict[str, np.ndarray]]) -> dict[str, tuple[int, ...]]:
  out: dict[str, tuple[int, ...]] = {}
  for scope, names in tree.items():
    for name, arr in names.items():
      full = f"{scope}.{name}" if scope else name
      out[full] = tuple(int(d) for d in arr.shape)
  return out


def _unwrap_config(config: dict[str, Any]) -> dict[str, Any]:
  return config["config"] if isinstance(config.get("config"), dict) else config


def _normalise_norm_mode(raw: Any, *, default: str) -> str:
  if not raw:
    return default
  text = str(raw).lower()
  if "rms" in text:
    return "rmsnorm"
  if "layer" in text or text == "ln":
    return "layernorm"
  return text


def _pair_update_flags(block_cfg: dict[str, Any], prefix: str, flat: dict[str, tuple[int, ...]] | None) -> list[bool]:
  nlayers = int(block_cfg.get("nlayers", 0))
  if flat is not None:
    present = set()
    for key in flat:
      m = _PAIR_UPDATE_RE.match(key)
      if m and m.group(1) == prefix:
        present.add(int(m.group(2)))
    if present:
      return [i in present for i in range(nlayers)]
  if not block_cfg.get("update_pair_repr", False):
    return [False] * nlayers
  step = max(int(block_cfg.get("update_pair_repr_every_n", 1) or 1), 1)
  return [i < nlayers - 1 and (i % step == 0) for i in range(nlayers)]


def _check_shape(flat: dict[str, tuple[int, ...]], key: str, expected: tuple[int | None, ...]) -> None:
  actual = flat.get(key)
  if actual is None:
    return
  if len(actual) != len(expected) or any(e is not None and a != e for a, e in zip(actual, expected)):
    exp_str = "(" + ", ".join("*" if e is None else str(e) for e in expected) + ")"
    raise ValueError(f"rfd4p shape mismatch for {key}: got {actual}, expected {exp_str}")


def _validate_transformer_block(
    flat: dict[str, tuple[int, ...]],
    prefix: str,
    cfg: dict[str, Any],
) -> None:
  nlayers = int(cfg["nlayers"])
  d = int(cfg["token_dim"])
  c = int(cfg["dim_cond"])
  h = int(cfg["nheads"])
  p = int(cfg.get("pair_repr_dim", 0))
  if d <= 0 or h <= 0 or d % h != 0:
    raise ValueError(f"rfd4p invalid config for {prefix}: token_dim={d} must be divisible by nheads={h}")

  _check_shape(flat, f"{prefix}.init_repr_factory.linear_out.weight", (d, None))
  _check_shape(flat, f"{prefix}.cond_factory.linear_out.weight", (c, None))
  if p > 0:
    _check_shape(flat, f"{prefix}.pair_repr_builder.init_repr_factory.linear_out.weight", (p, None))
    _check_shape(flat, f"{prefix}.pair_repr_builder.cond_factory.linear_out.weight", (c, None))
    _check_shape(flat, f"{prefix}.pair_repr_builder.linear_out.weight", (p, None))

  for key in flat:
    m = _LAYER_RE.match(key)
    if m and m.group(1) == prefix and int(m.group(2)) >= nlayers:
      raise ValueError(f"rfd4p layer index out of range in {key}: nlayers={nlayers}")
    mp = _PAIR_UPDATE_RE.match(key)
    if mp and mp.group(1) == prefix and int(mp.group(2)) >= nlayers:
      raise ValueError(f"rfd4p pair_update_layers index out of range in {key}: nlayers={nlayers}")

  t_dim = int(cfg.get("tri_mult_c", 0))
  for i in range(nlayers):
    lp = f"{prefix}.transformer_layers.{i}"
    # Native RFD4-Proteina fused QKV / output / gate / norms.
    _check_shape(flat, f"{lp}.mhba.mha.to_qkv.weight", (3 * d, d))
    _check_shape(flat, f"{lp}.mhba.mha.to_qkv.bias", (3 * d,))
    _check_shape(flat, f"{lp}.mhba.mha.to_out_node.weight", (d, d))
    _check_shape(flat, f"{lp}.mhba.mha.to_out_node.bias", (d,))
    _check_shape(flat, f"{lp}.mhba.mha.to_g.weight", (d, d))
    _check_shape(flat, f"{lp}.mhba.mha.to_g.bias", (d,))
    for norm_name in ("node_norm", "q_layer_norm", "k_layer_norm"):
      _check_shape(flat, f"{lp}.mhba.mha.{norm_name}.weight", (d,))
    # Legacy unfused aliases if present in synthetic checkpoints.
    for proj in ("to_q", "to_k", "to_v", "to_out"):
      _check_shape(flat, f"{lp}.mhba.mha.{proj}.weight", (d, d))
    if p > 0:
      _check_shape(flat, f"{lp}.mhba.mha.pair_norm.weight", (p,))
      _check_shape(flat, f"{lp}.mhba.mha.to_bias.weight", (h, p))
    for sub in ("mhba", "transition"):
      _check_shape(flat, f"{lp}.{sub}.adaln.norm_cond.weight", (c,))
      _check_shape(flat, f"{lp}.{sub}.adaln.to_gamma.0.weight", (d, c))
      _check_shape(flat, f"{lp}.{sub}.adaln.to_beta.weight", (d, c))
      _check_shape(flat, f"{lp}.{sub}.scale_output.to_adaln_zero_gamma.0.weight", (d, c))
    for tpre in (f"{lp}.transition.transition", f"{lp}.transition"):
      _check_shape(flat, f"{tpre}.swish_linear.0.weight", (None, d))
      _check_shape(flat, f"{tpre}.linear_out.weight", (d, None))
    up = f"{prefix}.pair_update_layers.{i}"
    if p > 0:
      _check_shape(flat, f"{up}.layer_norm_in.weight", (d,))
      _check_shape(flat, f"{up}.linear_x.weight", (2 * p, d))
      _check_shape(flat, f"{up}.transition_out.layer_norm.weight", (p,))
      _check_shape(flat, f"{up}.transition_out.linear_1.weight", (None, p))
      _check_shape(flat, f"{up}.transition_out.linear_2.weight", (p, None))
      for tri in ("tri_mult_out", "tri_mult_in"):
        _check_shape(flat, f"{up}.{tri}.layer_norm_in.weight", (p,))
        _check_shape(flat, f"{up}.{tri}.norm_in.weight", (p,))
        if t_dim > 0:
          _check_shape(flat, f"{up}.{tri}.linear_a_p.weight", (t_dim, p))
          _check_shape(flat, f"{up}.{tri}.linear_a_g.weight", (t_dim, p))
          _check_shape(flat, f"{up}.{tri}.linear_b_p.weight", (t_dim, p))
          _check_shape(flat, f"{up}.{tri}.linear_b_g.weight", (t_dim, p))
          _check_shape(flat, f"{up}.{tri}.layer_norm_out.weight", (t_dim,))
          _check_shape(flat, f"{up}.{tri}.linear_z.weight", (p, t_dim))
          _check_shape(flat, f"{up}.{tri}.linear_g.weight", (p, p))


def validate_shapes(tree: dict[str, dict[str, np.ndarray]], config: dict[str, Any]) -> None:
  """Validate present tensor shapes in `tree` against RFD4-Proteina `config.json`."""
  flat = _flat_shapes(tree)
  cfg = _unwrap_config(config)
  nn_cfg = cfg.get("nn")
  if isinstance(nn_cfg, dict):
    _validate_transformer_block(flat, "nn", nn_cfg)
    d = int(nn_cfg["token_dim"])
    pf = cfg.get("product_flowmatcher") or {}
    ca_dim = int((pf.get("bb_ca") or {}).get("dim", 3))
    lat_dim = int((pf.get("local_latents") or {}).get("dim", 32))
    seq_cfg = nn_cfg.get("sequence_readout") or {}
    seq_classes = int(seq_cfg.get("num_classes", 147))
    for key in ("nn.ca_linear.1.weight", "nn.ca_linear.weight"):
      _check_shape(flat, key, (ca_dim, d))
    for key in ("nn.local_latents_linear.1.weight", "nn.local_latents_linear.weight"):
      _check_shape(flat, key, (lat_dim, d))
    if seq_cfg.get("enabled", True):
      for key in ("nn.sequence_readout.1.weight", "nn.sequence_readout.weight"):
        _check_shape(flat, key, (seq_classes, d))

  ae_root = (cfg.get("autoencoder_config") or {}).get("nn_ae") or {}
  default_latent = int(ae_root.get("latent_z_dim", 32))
  default_types = int(ae_root.get("n_residue_types", 147))
  enc_cfg = ae_root.get("encoder")
  if isinstance(enc_cfg, dict):
    _validate_transformer_block(flat, "autoencoder.encoder", enc_cfg)
    enc_d = int(enc_cfg["token_dim"])
    lat = int(enc_cfg.get("latent_z_dim", default_latent))
    _check_shape(flat, "autoencoder.encoder.latent_decoder_mean_n_log_scale.1.weight", (2 * lat, enc_d))
  dec_cfg = ae_root.get("decoder")
  if isinstance(dec_cfg, dict):
    _validate_transformer_block(flat, "autoencoder.decoder", dec_cfg)
    dec_d = int(dec_cfg["token_dim"])
    ntypes = int(dec_cfg.get("n_residue_types", default_types))
    _check_shape(flat, "autoencoder.decoder.logit_linear.1.weight", (ntypes, dec_d))
    _check_shape(flat, "autoencoder.decoder.struct_linear.1.weight", (111, dec_d))
    _check_shape(flat, "autoencoder.decoder.atom_presence_linear.1.weight", (37, dec_d))


def _recycle_conditioning_dim(recycle_cfg: dict[str, Any] | None) -> int:
  if not isinstance(recycle_cfg, dict) or not recycle_cfg.get("enabled", False):
    return 0
  if recycle_cfg.get("conditioning_dim") is not None:
    return int(recycle_cfg["conditioning_dim"])
  grad = str(recycle_cfg.get("grad", "last"))
  if grad == "last2":
    return 2
  if grad == "all":
    return int(recycle_cfg.get("training_max_recycles", 1))
  return 1


def _block_manifest(
    block_cfg: dict[str, Any],
    prefix: str,
    flat: dict[str, tuple[int, ...]] | None,
    *,
    default_norm: str = "layernorm",
) -> dict[str, Any]:
  d = int(block_cfg["token_dim"])
  h = int(block_cfg["nheads"])
  has_gate = (
      any(k.startswith(f"{prefix}.transformer_layers.") and k.endswith(".mhba.mha.to_g.weight") for k in flat)
      if flat is not None else True
  )
  use_tri_mult = bool(block_cfg.get("use_tri_mult", False))
  raw_tri_gate = block_cfg.get("tri_mult_gate")
  if raw_tri_gate is not None:
    tri_mult_gate = str(raw_tri_gate)
  elif use_tri_mult:
    tri_mult_gate = "sigmoid"
  else:
    tri_mult_gate = "none"
  raw_pair_write = block_cfg.get("pair_write")
  pair_write = (
      str(raw_pair_write)
      if raw_pair_write is not None
      else ("sum" if block_cfg.get("update_pair_repr", False) else "none")
  )
  raw_tri_bias = block_cfg.get("tri_mult_bias")
  if raw_tri_bias is not None:
    tri_mult_bias = bool(raw_tri_bias)
  elif flat is not None and any(
      k.startswith(f"{prefix}.pair_update_layers.") and k.endswith(".linear_a_p.weight") for k in flat
  ):
    tri_mult_bias = any(
        k.startswith(f"{prefix}.pair_update_layers.") and k.endswith(".linear_a_p.bias") for k in flat
    )
  else:
    tri_mult_bias = use_tri_mult
  raw_attn_pair_bias = block_cfg.get("use_attn_pair_bias")
  if raw_attn_pair_bias is not None:
    attn_pair_bias = bool(raw_attn_pair_bias)
  elif flat is not None and any(k.startswith(f"{prefix}.transformer_layers.") for k in flat):
    attn_pair_bias = any(
        k.startswith(f"{prefix}.transformer_layers.") and k.endswith(".mhba.mha.to_bias.weight") for k in flat
    )
  else:
    attn_pair_bias = True
  return {
      "dims": {
          "token": d,
          "pair": int(block_cfg.get("pair_repr_dim", 0)),
          "cond": int(block_cfg["dim_cond"]),
          "heads": h,
          "head_dim": d // h,
          "tri_mult": int(block_cfg.get("tri_mult_c", 0)),
      },
      "nlayers": int(block_cfg["nlayers"]),
      "pair_update_layers": _pair_update_flags(block_cfg, prefix, flat),
      "modes": {
          "norm": _normalise_norm_mode(block_cfg.get("norm_type"), default=default_norm),
          "gate": "sigmoid" if has_gate else "none",
          "tri_mult_gate": tri_mult_gate,
          "pair_write": pair_write,
          "qk_norm": bool(block_cfg.get("use_qkln", False)),
          "attn_pair_bias": attn_pair_bias,
          "parallel_mha_transition": bool(block_cfg.get("parallel_mha_transition", False)),
          "use_tri_mult": use_tri_mult,
          "tri_mult_bias": tri_mult_bias,
          "recycle": bool((block_cfg.get("recycle") or {}).get("enabled", False)),
      },
  }


def build_manifest(
    config: dict[str, Any],
    tree: dict[str, dict[str, np.ndarray]] | None = None,
) -> dict[str, Any]:
  """Build normalized generic architecture manifest metadata from `config.json` and weights."""
  flat = _flat_shapes(tree) if tree is not None else None
  cfg = _unwrap_config(config)
  nn_cfg = cfg.get("nn") or {}
  ae_root = (cfg.get("autoencoder_config") or {}).get("nn_ae") or {}
  enc_cfg = ae_root.get("encoder") or {}
  dec_cfg = ae_root.get("decoder") or {}
  pf = cfg.get("product_flowmatcher") or {}

  manifest: dict[str, Any] = {
      "schema_version": 1,
      "model_type": str(config.get("model_type", "rfd4_proteina")),
  }
  meta: dict[str, Any] = {}

  if nn_cfg:
    trunk = _block_manifest(nn_cfg, "nn", flat, default_norm="layernorm")
    trunk["dims"]["ca"] = int((pf.get("bb_ca") or {}).get("dim", 3))
    trunk["dims"]["latent"] = int((pf.get("local_latents") or {}).get("dim", 32))
    raw_out_param = nn_cfg.get("output_parameterization")
    out_param = dict(raw_out_param) if isinstance(raw_out_param, dict) else {}
    out_param.setdefault("bb_ca", "v")
    out_param.setdefault("local_latents", "v")
    trunk["modes"]["output_parameterization"] = out_param
    trunk["modes"]["recycle_conditioning_dim"] = _recycle_conditioning_dim(nn_cfg.get("recycle"))
    seq_cfg = nn_cfg.get("sequence_readout") or {}
    has_insertion = (
        any(k.startswith("nn.insertion_") for k in flat) if flat is not None else False
    )
    trunk["optional_heads"] = {
        "sequence_readout": {
            "enabled": bool(seq_cfg.get("enabled", False)),
            "num_classes": int(seq_cfg.get("num_classes", 147)),
        },
        "insertion": has_insertion,
    }
    manifest["trunk"] = trunk
    meta.update({
        "nlayers": trunk["nlayers"],
        "token_dim": trunk["dims"]["token"],
        "pair_dim": trunk["dims"]["pair"],
        "cond_dim": trunk["dims"]["cond"],
        "nheads": trunk["dims"]["heads"],
        "tri_mult_c": trunk["dims"]["tri_mult"],
        "norm_mode": trunk["modes"]["norm"],
        "gate_mode": trunk["modes"]["gate"],
        "tri_mult_gate": trunk["modes"]["tri_mult_gate"],
        "tri_mult_bias": trunk["modes"]["tri_mult_bias"],
        "pair_write": trunk["modes"]["pair_write"],
        "bb_ca_param": out_param["bb_ca"],
        "local_latents_param": out_param["local_latents"],
        "recycle_cond_dim": trunk["modes"]["recycle_conditioning_dim"],
    })

  ae_manifest: dict[str, Any] = {}
  if enc_cfg:
    enc = _block_manifest(enc_cfg, "autoencoder.encoder", flat, default_norm="layernorm")
    enc["dims"]["latent"] = int(enc_cfg.get("latent_z_dim", ae_root.get("latent_z_dim", 32)))
    enc["optional_heads"] = {}
    ae_manifest["encoder"] = enc
    meta.update({
        "enc_nlayers": enc["nlayers"],
        "enc_token_dim": enc["dims"]["token"],
        "enc_pair_dim": enc["dims"]["pair"],
        "enc_cond_dim": enc["dims"]["cond"],
        "enc_nheads": enc["dims"]["heads"],
        "enc_latent_dim": enc["dims"]["latent"],
        "enc_norm_mode": enc["modes"]["norm"],
    })
  if dec_cfg:
    dec = _block_manifest(dec_cfg, "autoencoder.decoder", flat, default_norm="layernorm")
    dec["dims"]["n_residue_types"] = int(dec_cfg.get("n_residue_types", ae_root.get("n_residue_types", 147)))
    raw_abs_coors = dec_cfg.get("abs_coors")
    dec["modes"]["abs_coors"] = True if raw_abs_coors is None else bool(raw_abs_coors)
    has_atom_presence = (
        any(k.startswith("autoencoder.decoder.atom_presence_linear") for k in flat)
        if flat is not None else True
    )
    dec["optional_heads"] = {"atom_presence": has_atom_presence}
    ae_manifest["decoder"] = dec
    # Unified `meta/dec_*` fields so every consumer reads one canonical naming scheme.
    meta.update({
        "dec_nlayers": dec["nlayers"],
        "dec_token_dim": dec["dims"]["token"],
        "dec_pair_dim": dec["dims"]["pair"],
        "dec_cond_dim": dec["dims"]["cond"],
        "dec_nheads": dec["dims"]["heads"],
        "dec_n_residue_types": dec["dims"]["n_residue_types"],
        "dec_norm_mode": dec["modes"]["norm"],
        "dec_gate_mode": dec["modes"]["gate"],
        "dec_tri_mult_gate": dec["modes"]["tri_mult_gate"],
        "dec_pair_write": dec["modes"]["pair_write"],
        "abs_coors": dec["modes"]["abs_coors"],
    })
  if ae_manifest:
    manifest["autoencoder"] = ae_manifest
  manifest["meta"] = meta
  return manifest


def convert(checkpoint_dir: str | os.PathLike[str], out_dir: str | os.PathLike[str]) -> str:
  ckpt = os.fspath(checkpoint_dir)
  out = os.fspath(out_dir)
  config_src = os.path.join(ckpt, "config.json")
  with open(config_src, "r", encoding="utf-8") as f:
    config = json.load(f)
  tree = params_tree(os.path.join(ckpt, "model.safetensors"))
  validate_shapes(tree, config)
  manifest = build_manifest(config, tree)
  manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
  # (convention=None: the __convention__ record numbers AF3-family conventions, which say nothing about this model)
  path = write_params_blob(
      out,
      "rfd4p.bin.zst",
      tree,
      convention=None,
      extra_meta={"__manifest__": np.frombuffer(manifest_bytes, dtype=np.uint8)},
  )
  for scheme in ("fp16", "int8"):
    requantise_blob(path, os.path.join(out, f"rfd4p.{scheme}.bin.zst"), scheme)
  shutil.copyfile(config_src, os.path.join(out, "config.json"))
  with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2, sort_keys=True)
    f.write("\n")
  return path


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--checkpoint", required=True,
                      help="a snapshot of nvidia/RFD4-Proteina (model.safetensors and config.json)")
  parser.add_argument("--out", required=True)
  args = parser.parse_args()
  path = convert(args.checkpoint, args.out)
  sizes = [os.path.getsize(_variant_blob_path(path, s)) / 2 ** 20 for s in ("", ".fp16", ".int8")]
  print(f"rfd4p: float32 {sizes[0]:.0f} MiB, fp16 {sizes[1]:.0f}, int8 {sizes[2]:.0f}", flush=True)


if __name__ == "__main__":
  main()
