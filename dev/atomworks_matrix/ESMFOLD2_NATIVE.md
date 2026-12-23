# Biohub ESMFold2 reference runs

For the 2.1 releases, use the [bundled checkpoints](#esmfold21-and-esmfold21-fast)
and their separate generator below.

Follow the [matrix setup](README.md) first. Use the stack environment to read
the annotated CIFs and run pytest. Use a separate interpreter with
[Biohub esm 3.4.1](https://github.com/Biohub/esm/tree/v3.4.1) for native
features and sampling. Set `ESM_PYTHON` to that interpreter. Run all commands
from the checkout root. Nothing here starts a download or a fold during pytest.

## Reference data

Use the same release as [the vendor runner](../oracles/esmfold2_upstream_runner.py).
It predates the bundled ESM-C checkpoints. Set `AF3_DEV_HOME` to the directory
containing the native environment's `.cache` directory. Prepare the following
public snapshots under `$AF3_DEV_HOME/.cache/huggingface/hub` using the usual
Hub layout. Only the Biohub CCD file is needed for the CPU feature comparison.

| Repository | Revision | Contents |
| --- | --- | --- |
| biohub/ESMFold2 | `8fc3ff471022fdce52c77030685eb775de0c00a3` | ccd.pkl, config and weights |
| biohub/ESMFold2-Fast | `c6c7958d63f5f2f1f0fed0bb9462316f8ccceea6` | config and weights for Fast |
| biohub/ESMC-6B | `17c95870d5a8f28aca5b01978d2a3a56af567dda` | config, index and all six weight shards |

The native loader resolves ESMC-6B via the cache's `refs/main`. Check that it
points to the listed revision in the isolated cache. Use a trusted CCD from
the official snapshot because the upstream library reads it with pickle.

## Compare CPU inputs

```bash
export FOLD_MATRIX_OUTPUT="$(mktemp -d)"
export FOLD_MATRIX_MODEL=esmfold2
export HF_HOME="$AF3_DEV_HOME/.cache/huggingface" HF_HUB_OFFLINE=1
base=8fc3ff471022fdce52c77030685eb775de0c00a3
export ESMCFOLD_CCD_PATH="$HF_HOME/hub/models--biohub--ESMFold2/snapshots/$base/ccd.pkl"
args=("$FOLD_MATRIX_OUTPUT" --model "$FOLD_MATRIX_MODEL")
.venv/bin/python -m dev.atomworks_matrix.esmfold2_native export "${args[@]}"
"$ESM_PYTHON" -m dev.atomworks_matrix.esmfold2_native features "${args[@]}"
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q dev/atomworks_matrix/check_esmfold2_native.py
```

For Fast, use `FOLD_MATRIX_MODEL=esmfold2_fast` and a fresh output directory.
The export preserves disulfides, glycan links and links to modified residues.
It omits ordinary adjacent backbone links already implicit in the sequence.
The reference builder computes tokens, atom layouts and model inputs from
sequences and declared covalent bonds. It sees no target coordinates.

The comparison checks atom identity and order, elements, charges, token
membership, chain and symmetry features, the exact token bond matrix and
standard-residue reference coordinates. Ligands and modified residues use
different reference conformers. The two native refusals for fixture-local CCD
identifiers in 1ivo and modified_1a1e are asserted explicitly. In 4ndz the
stack must preserve eight source atoms that Biohub removes. The feature
comparison covers the remaining atoms. Do not score 4ndz as a complete
native prediction.

Biohub numbers the input sequence consecutively. The annotated inputs for
3wbm, 4ndz, 5w40 and 6mtg retain gaps at physical chain breaks. Tests check
the exact model positions after these breaks as well as continuous numbering
when adjacent residues have a backbone bond, including gapped_crambin.
Neither coordinate templates nor template search hits are supported.

## Generate a reference once

Use a separate export directory for each schedule. The generator rejects a
case if its CIF or metadata already exists.

```bash
CUDA_VISIBLE_DEVICES='' ESM_TOWER_FP32=1 "$ESM_PYTHON" \
  -m dev.atomworks_matrix.esmfold2_native fold "${args[@]}" \
  --schedule jax --cases linear_protein crambin 7psx
```

Each schedule uses seed 1, one sample and the native ESM-C tower, pair
initialization and sampler. Biohub 3.4.1 runs an initial trunk pass plus
`num_loops` recycles. The sampler clips the specified schedule at sigma 256.
The table counts schedule points before clipping.

| Schedule | Recycles | Total passes | Schedule points | LM dropout | MSA column masking |
| --- | ---: | ---: | ---: | ---: | ---: |
| `jax` | 19 | 20 | 14 | 0.3 | 0 |
| `cuda` | 3 | 4 | 200 | 0.3 | 0.1 |
| `stock` | 20 | 21 | 200 | 0.3 | 0.1 |
| `parity` (prior harness default) | 20 | 21 | 200 | 0 | 0 |

`stock` uses Biohub's public `fold()` defaults. The other schedules select
the ports' inference budgets or the original unmasked reference control.
The JAX schedule uses the usual per-pass LM dropout with
`AF3_ESM_COLUMN_MASK` unset.
Fast has no MSA encoder. The usual JAX matrix candidate ranks five samples,
so its selection differs from this one-draw reference. The command above uses
an FP32 tower on CPU. Unset `ESM_TOWER_FP32` for the usual BF16 tower.

Each `<case>/<case>_model.cif` contains the predicted atom sites with original
author residue numbers restored. Its sibling `reference.json` records the
schedule, seed, precision, device, checkpoint and tower revisions, plus the
SHA-256 digests of the exported input and saved prediction.

## Replay the saved quality checks

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q \
  -o junit_family=legacy --junitxml="$FOLD_MATRIX_OUTPUT/native.xml" \
  'dev/atomworks_matrix/check_folds.py::test_prediction[linear_protein]' \
  'dev/atomworks_matrix/check_folds.py::test_prediction[crambin]' \
  'dev/atomworks_matrix/check_folds.py::test_prediction[7psx]'
```

Run the same replay against the stack output directory to compare the
recorded quality metrics. The samplers use different random draws and the
same quality thresholds apply to both. Missing CIFs fail without inference.

## ESMFold2.1 and ESMFold2.1-Fast

Use [Biohub esm 3.5.1](https://github.com/Biohub/esm/tree/0e49787c701f63416d39b0007a2ee4269e740620)
for these releases. Set `ESM_351_PYTHON` to its interpreter. Both checkpoints
bundle ESM-C 6B. Each local Hub snapshot needs its config, index and six
safetensors shards. The original Biohub CCD above is shared across releases.

| Repository | Revision | MSA encoder |
| --- | --- | --- |
| biohub/ESMFold2.1 | `3d5aa4942daeadab5a45d5485193e59848a62100` | Yes |
| biohub/ESMFold2.1-Fast | `73e24c78cc3e437bb9b151a80abd375f24030c60` | No |

Use the same fixture directory, `HF_HOME` and `ESMCFOLD_CCD_PATH` as above.
Set `FOLD_MATRIX_MODEL=esmfold2_1_fast` for the Fast variant and start with
a fresh output directory for each model.

```bash
export FOLD_MATRIX_OUTPUT="$(mktemp -d)"
export FOLD_MATRIX_MODEL=esmfold2_1
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu HF_HUB_OFFLINE=1
args=("$FOLD_MATRIX_OUTPUT" --model "$FOLD_MATRIX_MODEL")
module=dev.atomworks_matrix.esmfold2_1_native
.venv/bin/python -m "$module" export "${args[@]}"
"$ESM_351_PYTHON" -m "$module" features "${args[@]}"
.venv/bin/python -m pytest -q dev/atomworks_matrix/check_esmfold2_native.py
```

The following explicit CPU command generates the prediction once. It uses
the original Biohub input builder, bundled FP32 tower and unmodified sampler.
Only the generator loads weights.

```bash
"$ESM_351_PYTHON" -m "$module" fold "${args[@]}" --schedule jax --cases linear_protein
.venv/bin/python -m pytest -q \
  'dev/atomworks_matrix/check_folds.py::test_prediction[linear_protein]'
```

For 2.1 the `jax` schedule uses 68 points before clipping and 20 trunk
passes. Other settings match the table above. Each run saves one sample.
The JAX matrix selects the highest-ranked of five, so matching the schedule
alone does not make it a matched prediction comparison. The `stock` and
`cuda` schedules use the budgets above and store results in separate
subdirectories under `FOLD_MATRIX_OUTPUT`. To replay one of those schedules,
point `FOLD_MATRIX_OUTPUT` at its subdirectory before running pytest.

The original builder rejects the two local CCD identifiers and omits the
same eight atoms in 4ndz. These three cases have no complete reference
prediction. The crop controls exercise the port's sequence and numbering
logic. Biohub has no equivalent input field for the omitted sequence.
