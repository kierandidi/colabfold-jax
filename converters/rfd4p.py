"""RFD4-Proteina's checkpoint as an af3-any-model blob, its state dict verbatim.

    PYTHONPATH=src python -m converters.rfd4p --checkpoint <dir with model.safetensors and config.json> --out <dir>

RFD4-Proteina (Institute for Protein Design, University of Washington; released by NVIDIA as `nvidia/RFD4-Proteina`,
BSD 3-Clause) is not an AlphaFold 3 graph and this library does not run it: the blob is for the native ports, which
read each tensor by its PyTorch name. So nothing is converted - every key `a.b.c.weight` becomes one record, scope
`a.b.c` and name `weight` - and the checkpoint's own `config.json` is copied beside it unchanged (the ports and their
featuriser size themselves from it). Written as `rfd4p.bin.zst` (float32), `rfd4p.fp16.bin.zst` and
`rfd4p.int8.bin.zst` (converters/quantise.py's schemes, as every other model's), plus `config.json`.
"""
import argparse
import os
import shutil

import numpy as np

from converters.common import write_params_blob
from converters.quantise import requantise_blob


def params_tree(safetensors_path):
  """A safetensors state dict -> {scope: {name: array}}, every key split at its last '.'."""
  from safetensors import safe_open
  tree = {}
  with safe_open(safetensors_path, "np") as f:
    for key in f.keys():
      scope, sep, name = key.rpartition(".")
      if not sep or not scope or not name:
        raise ValueError(f"{safetensors_path}: {key} is not <module>.<parameter>")
      a = f.get_tensor(key)
      if a.dtype != np.float32:
        raise ValueError(f"{safetensors_path}: {key} is {a.dtype}, not float32")
      if name in tree.setdefault(scope, {}):
        raise ValueError(f"{safetensors_path}: {key} twice")
      tree[scope][name] = a
  return tree


def convert(checkpoint_dir, out_dir):
  tree = params_tree(os.path.join(checkpoint_dir, "model.safetensors"))
  # (convention=None: the __convention__ record numbers AF3-family conventions, which say nothing about this model)
  path = write_params_blob(out_dir, "rfd4p.bin.zst", tree, convention=None)
  for scheme in ("fp16", "int8"):
    requantise_blob(path, os.path.join(out_dir, f"rfd4p.{scheme}.bin.zst"), scheme)
  shutil.copyfile(os.path.join(checkpoint_dir, "config.json"), os.path.join(out_dir, "config.json"))
  return path


def main():
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--checkpoint", required=True,
                      help="a snapshot of nvidia/RFD4-Proteina (model.safetensors and config.json)")
  parser.add_argument("--out", required=True)
  args = parser.parse_args()
  path = convert(args.checkpoint, args.out)
  sizes = [os.path.getsize(path.replace(".bin.zst", s + ".bin.zst")) / 2 ** 20 for s in ("", ".fp16", ".int8")]
  print(f"rfd4p: float32 {sizes[0]:.0f} MiB, fp16 {sizes[1]:.0f}, int8 {sizes[2]:.0f}", flush=True)


if __name__ == "__main__":
  main()
