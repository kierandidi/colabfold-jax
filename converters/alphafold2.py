"""AlphaFold 2's ten checkpoints as af3-any-model blobs, DeepMind's arrays verbatim.

    PYTHONPATH=src python -m converters.alphafold2 --params <dir of params_model_*.npz> --out <dir>

DeepMind publishes AlphaFold 2's parameters as haiku `.npz` files (alphafold_params_2022-12-06.tar, CC BY 4.0), each
key `<module path>//<parameter>`. They are already the haiku tree a blob holds, so nothing is converted: every key
becomes one record, scope the module path and name the parameter, in DeepMind's own layout (a monomer stays on the
monomer graph; alphafold3/af2/convert.py converts one at load, and the native ports do the same through their weight
walk). Written for the five monomer models with the pTM head (`model_N_ptm`) and the five multimer v3 models
(`model_N_multimer_v3`) as `<name>.bin.zst` (float32), `<name>.fp16.bin.zst` and `<name>.int8.bin.zst`
(converters/quantise.py's schemes, as every other model's).
"""
import argparse
import os

import numpy as np

from converters.common import write_params_blob
from converters.quantise import requantise_blob

MODELS = [f"model_{n}_ptm" for n in range(1, 6)] + [f"model_{n}_multimer_v3" for n in range(1, 6)]


def params_tree(npz_path):
  """DeepMind's .npz -> {scope: {name: array}}, every key split at its '//'."""
  tree = {}
  with np.load(npz_path) as z:
    for key in z.files:
      scope, sep, name = key.partition("//")
      if not sep or not scope or not name:
        raise ValueError(f"{npz_path}: {key} is not <scope>//<name>")
      if name in tree.setdefault(scope, {}):
        raise ValueError(f"{npz_path}: {key} twice")
      tree[scope][name] = np.asarray(z[key])
  return tree


def convert(params_dir, out_dir, model):
  tree = params_tree(os.path.join(params_dir, f"params_{model}.npz"))
  for scope in tree:
    for name, a in tree[scope].items():
      if a.dtype != np.float32:
        raise ValueError(f"{model}: {scope}//{name} is {a.dtype}, not float32")
  # (convention=None: the __convention__ record numbers AF3-family conventions, which say nothing about AF2)
  path = write_params_blob(out_dir, f"{model}.bin.zst", tree, convention=None)
  for scheme in ("fp16", "int8"):
    requantise_blob(path, os.path.join(out_dir, f"{model}.{scheme}.bin.zst"), scheme)
  return path


def main():
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--params", required=True, help="a directory of DeepMind's params_model_*.npz")
  parser.add_argument("--out", required=True)
  parser.add_argument("--models", default=",".join(MODELS))
  args = parser.parse_args()
  for model in args.models.split(","):
    path = convert(args.params, args.out, model)
    sizes = [os.path.getsize(path.replace(".bin.zst", s + ".bin.zst")) / 2 ** 20 for s in ("", ".fp16", ".int8")]
    print(f"{model}: float32 {sizes[0]:.0f} MiB, fp16 {sizes[1]:.0f}, int8 {sizes[2]:.0f}", flush=True)


if __name__ == "__main__":
  main()
