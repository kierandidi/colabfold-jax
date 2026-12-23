# ESMFold2 300M and 600M saved references

Use the [matrix setup](README.md) and set `FOLD_MATRIX_MODEL` to
`esmfold2_lm300m` or `esmfold2_lm600m`. The matrix checks only read saved
reference data. Reference generation is an independent command that requires
a second interpreter.

## Replay a saved prediction

Point `FOLD_MATRIX_OUTPUT` at a directory containing
`<case>/<case>_model.cif`. A missing file fails the selected test. No
FastPLMs installation, weights or GPU are needed for replay.

```bash
export FOLD_MATRIX_MODEL=esmfold2_lm300m
export FOLD_MATRIX_OUTPUT=/path/to/saved/predictions
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q \
    -o junit_family=legacy --junitxml="$FOLD_MATRIX_OUTPUT/replay.xml" \
    'dev/atomworks_matrix/check_folds.py::test_prediction[linear_protein]'
```

For the optional input comparison, select the directory containing all 15
exported requests, saved feature arrays and refusal messages.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q \
    dev/atomworks_matrix/check_esmfold2_native.py
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q \
    dev/atomworks_matrix/check_jax.py -k "$FOLD_MATRIX_MODEL"
```

The first command checks native atom identity and order, token membership,
elements, charge, chain labels, entity and symmetry IDs, token bonds and
standard-residue reference positions. The port's profile and deletion mean
must be zero, as in FastPLMs' experimental forward. The second command covers
all 35 inputs and both crop controls. Templates are unsupported. A stock
FastPLMs request cannot encode the full-chain context of a crop.

Two native CCD lookups must fail for the local components in 1ivo and
modified_1a1e. In 4ndz the native builder removes eight additional atoms as
leaving groups. The input comparison explicitly checks that the port retains
them and compares only the remaining atoms. Exclude these three cases from
full-structure comparisons.

## Optional reference generation

Run from the checkout root. Use the source tree of
[FastPLMs at f8cf2ae](https://github.com/Synthyra/FastPLMs/tree/f8cf2ae64f46c7ed1fd06f5178ce0f0ffe8868f2)
and a separate interpreter with the upstream dependencies. The CPU environment
used Torch 2.14.0+cpu, Transformers 5.27.1, Biotite 2.0.0 and RDKit 2026.9.3.
Set `FASTPLMS_ROOT` to the source checkout and `FASTPLMS_PYTHON` to that
interpreter. No Hub code is executed.

Place the model configuration and weights in the standard Hub snapshot tree
under `$AF3_DEV_HOME/.cache/huggingface/hub`. The language tower uses the
pinned Synthyra mirror in the FastPLMs manifest. Its cache may be separate
and is selected via `HF_HOME`. Features need the folding checkpoint and
the CCD. Only sampling needs the tower.

| Component | Hub repository | Revision |
| --- | --- | --- |
| 300M | Synthyra/ESMFold2-300 | `b76d9e3063571de5d43825f26f07bd4da2e906f8` |
| 300M tower | Synthyra/ESMplusplus_small | `46c5f7d562e47d4c14165b424c71ab7db008e6fb` |
| 600M | Synthyra/ESMFold2-600 | `38fa0be7397a485afd4a752202447693098f3d50` |
| 600M tower | Synthyra/ESMplusplus_large | `f813401638b3fddab09748aec1ad2bf537aa4208` |
| CCD | biohub/ESMFold2 | `8fc3ff471022fdce52c77030685eb775de0c00a3` |

Set `ESMCFOLD_CCD_PATH` to the regular file `ccd.pkl` from that snapshot.
FastPLMs verifies its size and SHA-256 before reading it.

```bash
export FOLD_MATRIX_OUTPUT="$(mktemp -d)"
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu
module=dev.atomworks_matrix.esmfold2_fastplms
args=("$FOLD_MATRIX_OUTPUT" --model "$FOLD_MATRIX_MODEL")
.venv/bin/python -m "$module" export "${args[@]}"
PYTHONPATH="$FASTPLMS_ROOT/src" "$FASTPLMS_PYTHON" -m "$module" features "${args[@]}"
PYTHONPATH="$FASTPLMS_ROOT/src" ESM_TOWER_FP32=1 "$FASTPLMS_PYTHON" -m "$module" \
    fold "${args[@]}" --schedule jax --cases linear_protein crambin
PYTHONPATH="$FASTPLMS_ROOT/src" "$FASTPLMS_PYTHON" -m "$module" \
    fold "${args[@]}" --schedule stock --schedule cuda --cases linear_protein
```

Each schedule uses seed 1, sample 0 of one, sigma cap 256 and the original
sampler. FastPLMs counts an initial trunk pass before `num_loops` recycles.
Schedule points are counted before clipping the noise levels.

| Schedule | Recycles | Total passes | Schedule points | Replay directory |
| --- | ---: | ---: | ---: | --- |
| `jax` | 19 | 20 | 15 | `$FOLD_MATRIX_OUTPUT` |
| `cuda` | 3 | 4 | 200 | `$FOLD_MATRIX_OUTPUT/cuda` |
| `stock` | 3 | 4 | 50 | `$FOLD_MATRIX_OUTPUT/stock` |

The stock schedule uses the public `ESMFold2ExperimentalModel.fold` defaults.
The other two follow the ports' trunk and diffusion budgets. All three run
the original FastPLMs model. The default JAX matrix prediction ranks five
samples. A single reference draw does not reproduce that selection. The
ports and the reference also use different random generators, and FastPLMs
uses dense atom attention on CPU. The native tower runs BF16 by default.
`ESM_TOWER_FP32=1` requests FP32 execution with the upstream BF16 weight
rounding preserved.

Each prediction directory contains a `reference.json` with the actual
schedule, seed, sample index, checkpoint and tower revisions, precision
and input and output hashes. The minimal CIF restores author residue numbers
and chain labels from the exported job. No target coordinates are imported.

## Match language-model dropout

The CUDA schedule above specifies only a compute budget. These FastPLMs
checkpoints use zero language-model dropout. Standalone builds with
[CUDA #67](https://github.com/sokrypton/colabfold-cuda/pull/67) use 0.3 by
default for the experimental variants. Use `--fastplms-reference` in the
[LocalFold generator](https://github.com/sokrypton/localfold/pull/24) for
a zero-dropout control on these builds. Earlier CUDA versions already use
zero and reject the override. Include the effective dropout in both
manifests and keep controls separate from default predictions.
