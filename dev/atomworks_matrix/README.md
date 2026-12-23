# AtomWorks folding matrix

These opt-in tests exercise actual annotated CIF conversion and feature construction
for every entry in the JAX model registries. The CPU run works without model weights.
The prediction tests read saved CIFs. Only the separate generator needs a GPU. Ordinary pytest
discovery never downloads a structure or starts a model.

## Prepare once

Run from the repository root with HMMER on PATH, the C++ build dependencies
from the project installation guide, and Python 3.12. Use a **new directory**
outside the checkout for the fixtures. The scripts write a split CCD mirror,
about 49,000 files, under that directory.

```bash
set -euo pipefail
uv sync --frozen --python 3.12 --group dev --group runtime --extra annotated-cif
export ATOMWORKS_CASES="$(mktemp -d)"
export LIBCIFPP_DATA_DIR="$ATOMWORKS_CASES/dictionary"
export CCD_MIRROR_PATH="$ATOMWORKS_CASES/ccd"
export PDB_MIRROR_PATH="$ATOMWORKS_CASES/pdb"
mkdir -p "$LIBCIFPP_DATA_DIR"
curl -fsSL https://pdbsnapshots.s3.us-west-2.amazonaws.com/20260101/pub/pdb/data/monomers/components.cif.gz \
  | gzip -dc > "$LIBCIFPP_DATA_DIR/components.cif"
.venv/bin/python dev/atomworks_matrix/fetch.py "$ATOMWORKS_CASES" \
  --components "$LIBCIFPP_DATA_DIR/components.cif"
.venv/bin/build_data
.venv/bin/python dev/atomworks_matrix/build.py "$ATOMWORKS_CASES"
```

Only the download step needs the public snapshot and example files. The fetcher
checks all 24 digests, including an existing cache and the uncompressed dictionary.
Keep these environment variables set before Python imports AtomWorks. A live
component dictionary can change formal charges, bond orders and which inputs
are representable. Using the same release for the two CCD readers matters.

## Run the CPU tests

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q \
  dev/atomworks_matrix/check_jax.py \
  dev/atomworks_matrix/check_templates.py \
  dev/atomworks_matrix/check_invariance.py \
  dev/atomworks_matrix/check_quality.py \
  dev/atomworks_matrix/check_af3_glycans.py \
  dev/atomworks_matrix/check_openfold3_hit.py \
  dev/atomworks_matrix/check_boltz2.py \
  dev/atomworks_matrix/check_chai1.py \
  dev/atomworks_matrix/check_helixfold3.py \
  dev/atomworks_matrix/check_protenix.py \
  dev/atomworks_matrix/check_intellifold2.py \
  dev/atomworks_matrix/check_opendde_inputs.py \
  dev/atomworks_matrix/check_opendde.py \
  dev/atomworks_matrix/check_protenix_dna.py \
  dev/atomworks_matrix/check_cif_paths.py \
  dev/atomworks_matrix/check_replay.py \
  dev/atomworks_matrix/check_saved.py \
  dev/atomworks_matrix/check_compare.py
```

At introduction there are 35 cases × 22 models. Of the 770 combinations, 564
must construct features and 206 must report the specified unsupported input.
A new model enters the matrix automatically. Unexpected acceptance, a different
error and missing fixtures all fail. ESMFold2 uses a zero pair array to exercise
the input layout without a learned language model.

| Tests | What to look for |
| --- | --- |
| `check_jax.py` | Atom and link counts, metal coordination, retinal double bonds, split phosphates, gapped numbering, MSA rows, per-chain template maps and selected coordinates, active template tensors |
| `check_templates.py` | Search cutoff, reversed sparse indices, simultaneous coordinate and search templates, translated atom sites with unchanged saved backbone targets |
| `check_invariance.py` | Reverse template and bond rows on modified 1A1E, hydrated retinal, cropped 2W3O, MSE and 4KPY. Compare numeric tensors, masks and active bond endpoints and orders. Check RF3 assignment at a shared metal site |
| `check_quality.py` | Rigid motion, atom permutation, missing terminal oxygen versus real zero coordinates, damaged outputs, custom heme versus builtin heme |

Use `-k 'cropped_2w3o or internal_backbone'` for a focused run. The largest
assembly, 4NDZ, has 12,947 sites. Run sequentially on a memory-constrained host.

The builder also writes two dimer controls in `crops/`. Each has 11 retained
residues from a 20-residue chain A and all 20 residues of chain B. Only
`context.cif` provides the full chain and retained indices in `proteinContext`.
The additional 22 `test_crop_context` runs check both controls for each model.
Rebuild older fixture directories to include the two controls.

For native ESMFold2 comparisons use [Biohub](ESMFOLD2_NATIVE.md) for base and Fast
or [FastPLMs](ESMFOLD2_FASTPLMS.md) for the 300M and 600M variants.

## BioEmu2 input and physicality checks

Run the local crop and ion controls with
`JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q dev/atomworks_matrix/check_bioemu2.py`.
For live comparisons, set `BIOEMU2_PYTHON` to a separate Python environment with
[Microsoft BioEmu2 at 7846769](https://github.com/microsoft/bioemu2/tree/7846769e9a7bbc5f6794d68103ed2ab8763c74fd)
installed. The live tests run on CPU with the local CCD mirror and need no weights.

The standard matrix checks the nine unsupported template and RNA alignment
inputs. Of the 26 remaining cases, stock rejects three non-catalog fragments.
For the other 23 and both dimer crops, the live tests compare 30 model inputs.
They restore public ligand codes, retain explicit extra covalent links and
use the same multi-atom reference coordinates. A single ion always centers
at zero. Coordination annotations do not become covalent restraints.

Stock numbers the retained residues consecutively. For six structures with
internal gaps and both crops, the tests separately verify the dense stock
indices and the port's gap-preserving model positions. The two dimer crops
have 27 peptide links. The physicality tests also compare all three active
presets against stock on 6LYZ and both crambin numbering variants, including
the declared disulfides in the expected topology.

## Chai-1 native template distance classes

Run `JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q dev/atomworks_matrix/check_chai1.py`
to check three complete distance-class matrices against
[chai-lab v0.6.1](https://github.com/chaidiscovery/chai-lab/tree/8d5ac0f93e9b6ea4c3a6545c253a6381c0f3694b).
For live CPU comparisons set `CHAI1_PYTHON` to an isolated interpreter with
that release installed and `CHAI_DOWNLOADS_DIR` to the folder containing
`conformers_v1.apkl`. No model weights are needed.

The test supplies the saved alignment directly to Chai's `TemplateHit`.
It converts SEQRES indices to resolved indices and verifies every mapped
position, including the 5OCM insertion. Running a new alignment with Kalign
can move gaps. The tests cover a complete template, backbone-only coordinates,
an internal gap, flanks and the separate cross-chain mask class.

## Boltz-2 native template parity

Run `JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q dev/atomworks_matrix/check_boltz2.py`
to compare all 109 input channels of Boltz-2's template projection against
frozen digests from [upstream Boltz](https://github.com/jwohlwend/boltz/tree/b1ebfc46ecf57f5414e0d1a6f9027bbb122c53bc).
The cases cover full crambin coordinates, a translated backbone without
sidechains and a gapped 5OCM template hit on 9FM7. The input alignment stays
intact. Boltz-2 internally extends the local hit offset across the overlap.

To compare the arrays directly, set `BOLTZ2_PYTHON` to an isolated interpreter
with the linked upstream revision installed, and set `AF3_DEV_HOME` to the
parent of its `.boltz/mols` directory. The upstream runner reads the local
molecule dictionary and intercepts the input to `TemplateV2Module.a_proj`.
Neither path requires model weights, a GPU or network access.

## HelixFold3 offline feature checks

Run `JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q dev/atomworks_matrix/check_helixfold3.py`.
These tests use the frozen inputs and the conventions in
[PaddleHelix 8e3991a](https://github.com/PaddlePaddle/PaddleHelix/tree/8e3991ab1209134b148b05d44e784a43eaa4484d/apps/protein_folding/helixfold3).
They run without Paddle, model weights or vendor predictions.

* The 1Y26 RNA alignment has 85 rows. After removing insertion columns,
  83 rows are distinct. The first copy supplies the insertion counts.
  The test checks all rows, deletion means and profiles.
* The saved 5OCM search hit maps 284 positions. The test reconstructs
  the distance bins and directions from the deposited coordinates and
  checks both mask channels and both residue-type blocks. The backbone
  target has 46 valid frames and only four pseudo-beta sites.
* The cropped 2W3O test checks the five gaps, both coordinate targets,
  the modified residues and the same-chain mask over all 83 tokens.
  Direct coordinate targets and crop gaps are annotated-input extensions.

These checks establish feature behavior only. Prediction parity requires
saved original CIFs for the same inputs.

## IntelliFold2 template hits and alignments

Run `JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q dev/atomworks_matrix/check_intellifold2.py`
to compare with [IntelliFold v2.0.4](https://github.com/IntelliGen-AI/IntelliFold/tree/4e420db7482b4f50dbb86800ff710ee4ec7c7b7b).
The 5OCM hit preserves the lowercase insertion in the original alignment.
Its 284 matches determine residue classes, masks, distance bins and backbone
directions. The 2W3O check covers chain A's 997 alignment rows and deletions.
The stock YAML reader cannot encode its metal coordination as a distinct bond type.

To recompute the 5OCM template features with the stock CPU loader, set
`IF2_PYTHON` to its Python executable, `IF2_SOURCE` to the checkout and
`IF2_CACHE` to the directory containing `ccd_v2.pkl`. This path uses the
saved hit and local mmCIF without a search or checkpoint download.

## OpenDDE template hits, alignments and structural tokens

Run `JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q dev/atomworks_matrix/check_opendde.py`
to compare with [OpenDDE 1.1.0](https://github.com/aurekaresearch/OpenDDE/tree/aa53450b5583fdd6f350ed3e1f601deda766c23b)
and [OpenDDE 2.0.0](https://github.com/aurekaresearch/OpenDDE/tree/19bd569566c62e19879f1fd7cf77b55490336b69).
The saved 5OCM hit on 9FM7 has 284 aligned residues. Both releases realign
the full sequences with Kalign and use 287. The tests verify this map, residue
classes, distance bins, backbone directions, masks, protein and RNA alignment
rows, and copy-specific dimer links.

For live CPU checks set `OPENDDE_PYTHON` and `OPENDDE_SOURCE` for 1.1.0 or
`OPENDDE_V2_PYTHON` and `OPENDDE_V2_SOURCE` for 2.0.0. Use the release's
Python environment and checkout, Kalign 4.0.1 on PATH, and a local CCD cache
under `$OPENDDE_ROOT_DIR/common`. No weights or network access are needed.
The 1Y26 comparison covers MSA rows only. Stock JSON cannot declare its metal
contacts. The 2W3O MSA test uses a frozen digest because the fixture needs a
custom CCD alias. The crop test compares the structural token expansion of
the retained sequences and separately verifies the port's gapped indices
and coordinate targets, which the stock JSON cannot express.

The companion `check_opendde_inputs.py` compares all 1,927 query positions
in 4NDZ, including 81 A3P tokens, and the 7PSX DNA unknown class.
Fresh conversions preserve two rows per projection and two columns in
the structural role table. Older bundles use the RNA unknown and zero
role columns in these positions. The loader warns about that fallback.
Reconvert the original weights for a complete comparison.

## OpenFold 3 and OpenBind template hits

Run `JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q dev/atomworks_matrix/check_openfold3_hit.py`
to check how both models realign 5OCM to 9FM7. The input alignment retains
284 mapped residues. The [upstream CIF reader](https://github.com/aqlaboratory/openfold-3/tree/a4b0803223f1c5048f8cbb0b6e9464da9d7724f0)
uses Kalign on both full sequences and maps 287. The test compares every
mapped position, residue class and distance bin with values captured from
the upstream CPU input pipeline. It also checks that the exported template
supplies its canonical sequence without changing the atom table. Explicit
coordinate targets keep their authored maps.

## Check a real language tower on a crop

Use a local tower directory containing the named `.bin.zst` checkpoint.
The test crops one chain of the linear dimer, compares every retained hidden
state with the full-chain result and verifies that the other chain's rows are
unchanged. Run each tower in a separate process to release its weights.
Supported names are `esm2`, `esmc`, `esmc_300m` and `esmc_600m`.

```bash
JAX_PLATFORMS=cpu FOLD_MATRIX_TOWER=esmc_300m FOLD_MATRIX_WEIGHTS=/path/to/esmc_300m \
  .venv/bin/python -m pytest -q dev/atomworks_matrix/check_crop_embeddings.py
```

## Compare AF3 features with DeepMind v3.0.4

The glycan checks run with the ordinary matrix environment. For the upstream
comparison, set `AF3_UPSTREAM_PY` to a separate Python interpreter with the
original v3.0.4 package installed. Run that installation's `build_data` with
the same dictionary and match RDKit versions in the two environments.
The CPU comparison requires no parameters.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q \
  dev/atomworks_matrix/check_af3_glycans.py \
  dev/atomworks_matrix/check_af3_upstream.py
```

The upstream JSON comparison retains every endpoint and omits the unsupported
bond order field. It cannot check retinal double bond semantics. Thirteen
coordination cases and two incomplete user CCDs must give specific upstream
errors. The remaining twenty cases compare all 59 numeric features. For MSE,
the original reuses the first chain's template for the second matching
sequence. The test checks the port's distinct coordinates against the CIF.
Additional annotated checks cover crop gaps, directed links and glycan O1.

## Compare OpenFold3 topology and coordinate templates

For a CPU comparison against [OpenFold3 v0.5.0](https://github.com/aqlaboratory/openfold-3/tree/c4771653c5d0a3ebb0b3af71b05efd64bc44ee86),
point the test at a local checkout and a separate interpreter with its dependencies.
No weights are needed. For `openfold3`, use the [0.4.5 checkout](https://github.com/aqlaboratory/openfold-3/tree/a4b0803223f1c5048f8cbb0b6e9464da9d7724f0)
and set `FOLD_MATRIX_MODEL=openfold3`.

```bash
export FOLD_MATRIX_MODEL=openbind0
export OF3_TEST_PYTHON=/path/to/openfold-env/bin/python
export OF3_TEST_SOURCE=/path/to/openfold-3
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q dev/atomworks_matrix/check_of3_topology.py
```

The stock prediction CLI cannot represent arbitrary links and chain breaks.
This test instead calls the release's tokenization and bond functions on the
annotated atom graph. It keeps disulfides and removes interchain coordination
using OpenFold3's bond filter. It matches observed atoms by chain, authored
residue number and name, records additional atoms built inside JAX tokens,
and compares the complete token partition, residue types and adjacency matrix.
For the seven coordinate targets, it also compares template residue types,
backbone frames and pseudo-beta positions including their masks. This checks
feature construction independently of sampling or prediction quality.

## Compare saved CIFs without inference

The [reference directory](references/README.md) contains four original Boltz-2
outputs. The default offline test verifies their digests, metrics and failure
lists. To compare an existing candidate, set `FOLD_CANDIDATE` to the saved
candidate manifest described below. Set `FOLD_REFERENCE` to use another
model's reference manifest. Both manifests must describe the same cases,
model, seed and sampling settings. Both manifests must include
`prediction_sha256` on every case for this test. Each reference case also
supplies `metrics` and `failures`, as in the checked-in example.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q dev/atomworks_matrix/check_saved.py
```

The test records per-case metrics and errors in JUnit when requested. It
never recreates the reference. Inspect the sample counts and input mapping
before treating an agreement or a divergence as evidence about the port.

## Generate once and replay saved CIFs

The regression test requires only local fixtures and candidate CIFs. Point
`FOLD_MATRIX_OUTPUT` at a saved output directory. Missing predictions fail
the check. The test never starts a model or fetches weights.

```bash
export FOLD_MATRIX_MODEL=alphafold3
export FOLD_MATRIX_OUTPUT=/path/to/saved/candidates
.venv/bin/python -m pytest -q dev/atomworks_matrix/check_folds.py \
  --junitxml="$FOLD_MATRIX_OUTPUT/quality.xml" -o junit_family=legacy
```

For offline comparisons, the stored input and output may independently
use `.cif`, `.mmcif` or `.bcif`, either uncompressed or with `.gz`, `.gzip`,
`.xz` or `.zst`. This applies to the saved-file tools only. Each model's own
input reader may accept fewer formats. The standalone generators still use
the canonical `.cif` fixtures.

Keep one encoding per stem. A saved output such as
`crambin/crambin_model.mmcif.gz` has metadata at
`crambin/crambin_model.mmcif.gz.json`. Digests identify the exact stored
bytes, including compression. Keep alignments beside the source. The
case-specific scoring rules, including the crop and custom component checks,
are independent of the filename extension. Selecting an individual saved
test only requires its own files and any dependencies.

To generate new candidates separately, supply the
model's local weight directory, any required language model weights, and a fresh
output directory. Obtain all weights separately under their respective terms.

```bash
export FOLD_MATRIX_MODEL=alphafold3
export FOLD_MATRIX_WEIGHTS=/path/to/weights
export FOLD_MATRIX_OUTPUT="$(mktemp -d)"
.venv/bin/python -m dev.atomworks_matrix.generate_folds
```

The runner stays resident for one model. It uses seed 1, the model defaults and
the top ranked prediction. The runner disables automatic folding-weight downloads.
Each case gets its own directory and an existing case directory fails the run.
Replay reads `<case>/<case>_model.cif` and the adjacent
`<case>_model.cif.json` written by the generator. It verifies the engine,
model, case, seed and SHA-256 digests of the input, output and any alignment.
For older CIFs without this metadata, `FOLD_MATRIX_ALLOW_UNVERIFIED=1`
permits a geometry-only check with a warning. An existing metadata file
must pass verification even with this switch. These checks detect file
mix-ups. They rely on the generator for the run identity and do not verify
weights or confidence sidecars.

Use the fixture's chain IDs, authored residue numbers
and atom names. An external wrapper that restores pre-export assembly IDs must
first map back to these identifiers.

To test both crops with the same seed, set `FOLD_MATRIX_CROPS=1` before
running the prediction or replay command. Use `context` and `bare` as the
case names for those outputs. The quality checks apply independently to both
arms. The separate tower test checks the exact embedding rows.

Checks cover every input atom except optional terminal protein OXT. They use
the source bond graph for clashes below 1.5 Å, long bonds, disulfides outside
1.8–2.25 Å and peptide C–N bonds at or above 2 Å. They also test backbone
handedness, named CCD centers, IHP ring stereochemistry, retinal geometry, the cropped backbone, heme
alias equivalence, glycan placement and heme Fe–N distances. RMSD uses a rigid
fit with common side-chain and phosphate label swaps. The checks use the public
AF3 and OF3 targets without model-specific exceptions. These are strict quality
tests. A supported model can produce a valid CIF and still fail them.

The IntelliFold2 input check on `7psx` requires 119 tokens and 1,263
reference atoms. The original v2.0.4 loader keeps OP3 on the internal 5HC.
The declared-bond tests distinguish ordinary polymer connectivity from
explicit links across crop gaps using model residue positions.

## Compare saved predictions against the original GitHub model

Run each implementation independently. Keep the release, seed, conditioning,
sampling settings and ranking rule fixed. Check residue numbering and compare
the actual inputs first, including templates and MSA rows. If a vendor removes
a ligand, compresses a crop gap or cannot represent an input, record the
difference separately. A valid CIF alone cannot establish input equivalence.

To index predictions already on disk, create a metadata file with the fields
in the example below, omitting the entire `cases` object. Put each normalized
prediction in `<directory>/<case>/<case>_model.cif`. Run the following once
per directory, listing every case you expect to compare.

```bash
.venv/bin/python -m dev.atomworks_matrix.record "$ATOMWORKS_CASES" \
  /path/to/saved/predictions metadata.json linear_protein crambin
```

This writes a new `manifest.json` with input and prediction digests, metrics,
and observed failures. It also records the alignment digest for template hits
and explicit MSAs. Missing files stop the command. It refuses to overwrite an
existing manifest. No model, network access or weights are needed. The same
procedure works with an existing original HelixFold3 prediction. If a
generator metadata file is present, its engine, model, seed, case and
digests must match before the recorder can index the file.

To compare the separate crop controls, supply `context bare` to the
recorder. It looks for both inputs in `$ATOMWORKS_CASES/crops/` and the
corresponding outputs in `<directory>/context/` and `<directory>/bare/`.
Use the same annotated source files for both runs. The 35 standard cases
and the two crop controls can coexist in a single manifest.

An adapter prediction must be identified by its actual engine.

Alternatively, write a JSON manifest for each arm. Use `upstream` for the original model and
`jax` or `cuda` for the port. Paths are relative to the manifest. Use the
SHA-256 of each annotated source CIF, the exact code revision and a checkpoint
identifier for each run. Keep the settings object identical across both arms.
For `template_hit`, `1y26_msa` and `2w3o_msa`, also set `sidecar_sha256`
on the case to the SHA-256 of the corresponding alignment file as stored
on disk. The recorder does this automatically. Duplicate JSON keys and
predictions that point back to the fixture are rejected. This includes
copies and identical coordinates after matching atom names. Reconstructed
atoms within a residue are allowed. Extra residues or chains fail.
For example, substitute the actual revisions and file digest in this manifest.

```json
{
  "engine": "upstream", "model": "boltz2", "seed": 1,
  "revision": "<git commit>", "weights": "<checkpoint digest>",
  "settings": {"recycles": 3, "steps": 200, "samples": 1, "msa": "single"},
  "cases": {
    "linear_protein": {
      "sha256": "<source digest>",
      "prediction_sha256": "<output digest>",
      "prediction": "linear_protein/linear_protein_model.cif"
    }
  }
}
```

```bash
.venv/bin/python -m dev.atomworks_matrix.compare "$ATOMWORKS_CASES" upstream.json port.json
```

The CLI and pytest require an output digest for every prediction. When a
prediction has an adjacent JSON receipt, it must agree with the manifest
and the files. Replay also verifies any recorded metrics and failure lists
against the recomputed values, including when selecting just one candidate.

Each saved candidate gets its own pytest result. For example, use
`-k 'test_candidate and 7psx'` with `check_saved.py` to investigate one case.
Both manifests must still list the same cases. The failure message shows each
failed metric as a pair of values in stock, candidate order. This includes
changes in severity when both predictions fail a bound.

The command rejects mismatched case sets, source hashes, model names, settings
and seeds. Include `1arx` if scoring `1arx_custom_hem`. Use distinct prediction
files in the fixture's atom namespace. A malformed prediction or missing atom
prevents scoring. The results separate newly failed bounds, shared failures
and upstream-only failures. Any failed port bound gives a nonzero exit, even
when stock fails the same bound. Deltas are port minus upstream. The separate
`prediction_ca_rmsd` fits the two predictions directly with one transform
across all chains on the observed protein Cα sites. It is null with fewer
than three sites. It measures disagreement, independent of either prediction's
distance to the crystal.

`prediction_atom_rmsd` uses a separate rigid fit on all common fixture atoms
by name. `prediction_common_atoms` counts those sites and
`prediction_mask_changes` counts sites present in only one prediction.
The complete output inventories are checked separately. The counts
`prediction_stock_only_atoms` and `prediction_port_only_atoms` cover finite
sites present in one file only. `prediction_shared_extra_atoms` counts sites
added by both writers outside the fixture. These are excluded from the
fixture RMSD. When component labels are supplied, all atoms of one residue
must agree and a local component alias cannot denote two different components.

For 7PSX and both 1Y26 cases, `prediction_nucleic_rmsd` compares the nucleic
acid target directly with the same phosphate equivalences as the crystal
score. A protein-only fit can hide a difference at this target.

For a deterministic comparison with a known tolerance, pass
`--max-atom-rmsd` in Å to the command above or set `FOLD_MAX_ATOM_RMSD`
for `check_saved.py`. This adds a separate failure for different masks or atom inventories, an
undefined named-atom RMSD or a value above the limit. By default the
direct distances are diagnostic. The original quality bounds apply in
either mode.

Inspect the continuous values too. Cα RMSD uses the resolved reference positions counted
by `ca_sites`. All predicted Cα positions remain required, including the five
unresolved tail residues in the 9FM7 search-hit example. A single common seed
can expose a regression but cannot establish statistical equivalence. The
runner trusts the supplied provenance and settings. It cannot reconstruct
those details from a CIF.

## Provenance

The hard assemblies are 6LYZ, 5OCM, 6WTF, 3WBM, 4KPY, 6MTG, 7RXS, 1IVO,
5W40, 3WRH and 4NDZ. Further fixtures cover protein–DNA, RNA, explicit MSAs,
PTMs, water, custom CCD aliases, disulfides, MSE assembly copies, single
sequences and an aligned 5OCM hit on 9FM7. Source structures and CCD entries
come from the January 2026 PDB snapshot used by this repository's CI.

The retinal C=C check uses [the public RFD4 double-bond criterion](https://github.com/RosettaCommons/RFD4-Proteina/blob/f9c7483ecdb9057bd0d54b0ee6acc38c1903cc36/src/rfproteina/utils/chirals.py). It requires an absolute cosine of at least 0.5 between the projected substituents. The extra C=N check compares relative side.

The example selection, crystal targets, 1A1E fixture and two alignments draw on
[RosettaCommons/RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina/tree/f9c7483ecdb9057bd0d54b0ee6acc38c1903cc36/tests).
See [RFD4-LICENSE](RFD4-LICENSE) for the BSD notice. The fixture builder uses
the public AtomWorks package. It needs no RFD4 installation.

## Compare Protenix and Mol-1 template hits

Run `JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q dev/atomworks_matrix/check_protenix.py`
for both Protenix models and Mol-1. [Protenix v2.0.0](https://github.com/bytedance/Protenix/tree/2475421477ab414b571149ad4a875c390ff8a35d)
and [Mol-1](https://github.com/molence/Mol-1/tree/bfc01fac16bc1ef5ef395ef4d6eb4c1f201548d4)
realign the 5OCM hit to the entire query with Kalign. With Kalign 4.0.1
both map 287 residues. The test checks the complete map, residue classes,
pair masks and distance bins, plus representative unit vectors.
Direct coordinate targets keep their explicit maps.

For a live comparison of all vector components, set `PROTENIX_PYTHON`
to an isolated Python interpreter with the upstream dependencies,
`PROTENIX_SOURCE` to the checkout, and `PROTENIX_ROOT_DIR` to the parent
of its prepared `common` CCD directory. For Mol-1, set `MOL1_PYTHON`,
`MOL1_SOURCE` and `MOL_ROOT_DIR` respectively. Put the matching Kalign 4.0.1
executable on PATH. Earlier Kalign versions can place the gaps differently.
The comparison uses the stock inference data loader on CPU without weights.

The same tests check the stock MSA rows with `use_msa` enabled. A protein
monomer and homodimer keep both query rows. Two distinct protein sequences
trigger overlap removal, as seen in both 2W3O cases. Supplying the 1Y26
RNA alignment enables `use_rna_msa` and yields 84 rows after deduplication.
The live check for 1Y26 passes only covalent links to the stock loader.
Neither JSON format has a field for metal coordination. The 2W3O checks
use saved MSA digests because the inputs include custom CCD aliases.
On cropped 2W3O both stock loaders read 83 tokens and one query row.
They also join the five gaps in chain A and lack fields for direct
coordinate targets. The crop test checks the gapped residue indices
and both targets against the annotated input.

Run `JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q dev/atomworks_matrix/check_protenix_dna.py`
to check 7PSX against both Protenix releases and Mol-1. The 21 atom tokens for
5HC on chain C use the DNA unknown in the restype, profile and both
alignment rows. The optional live mode compares all three arrays.

Fresh Protenix and Mol-1 conversions store two extra DNA projection rows beside each
of the six input matrices. This preserves the native readers' matrix shapes.
The JAX loader joins those rows before inference. Older checkpoints that
were converted without them emit a warning and use the RNA unknown for
these six projections. Reconvert from the original checkpoint to obtain
the trained DNA rows. The MSA and diffusion weights already contain them.
