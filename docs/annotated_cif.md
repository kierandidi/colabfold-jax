# Annotated CIF inputs

Install the `annotated-cif` extra to convert AtomWorks annotated CIFs into the
shared folding input. This extra includes the CPU runtime dependencies needed
by the shared registry and template readers. The adapter resolves all 22 canonical models (and their
aliases) through `model_registry.get()`. Model capabilities are exposed as
`supports_templates`, `msa_chain_types` and `language_model` on the spec.

To install this checkout with inference dependencies in a separate Python 3.12
environment, use `uv pip install '.[annotated-cif]'`. For NVIDIA CUDA 12,
also install `jax[cuda12]==0.10.2`. These extras must be present in the package
version you install; older published wheels do not include them. Run `build_data`
once to prepare the CCD data. Model weights and language-model weights are
separate downloads; AlphaFold 3 weights require access from DeepMind.

```python
from alphafold3.common.annotated_cif import annotated_cif_to_input
from alphafold3.inference import make_model_runner, predict_structure
import jax

fold_input = annotated_cif_to_input("input.cif.zst", model="protenix2", rng_seeds=(1,))
runner = make_model_runner("protenix2", device=jax.devices()[0])
results = predict_structure(fold_input, runner)
```

Pass the result to `alphafold3.inference.predict_structure` with the matching
model runner. Supply one materialized assembly with unique model-facing chain
IDs. The adapter preserves residue-number gaps, explicit bonds, component
chemistry and unresolved residues. `prepared_path="prepared.cif"` optionally
records model-facing component aliases for mapping predictions back to the input.
Authored residue IDs remain in outputs. Model positions join consecutive residues
across explicit single backbone bonds despite label gaps; unlinked gaps remain.

| Input category | Meaning | Support |
| --- | --- | --- |
| `condition_coordinate_1_atom` | Sparse coordinate targets, indexed by atom row | Soft protein templates; unavailable in ESMFold2 variants and BioEmu2 |
| `msa_paths_by_chain_id` | Chain A3M paths relative to the CIF | Protein/RNA by default; protein only for AF2, BioEmu2, Chai, Boltz2, IntelliFold2 and RoseTTAFold3; unavailable in ESM variants whose registry `msa` count is zero |
| `template_hits_by_chain_id` | Per-chain search-hit A3M paths relative to the CIF | All template-capable models, with structures in `PDB_MIRROR_PATH` |

Coordinate templates retain their explicit residue mapping. They do not fix
coordinates or inter-chain placement. OpenDDE v2 masks template coordinates at
residues it treats as unknown, including MSE. A chain cannot combine coordinate
targets and search-hit templates. Internal coordinate groups must be materialized
as coordinate targets before conversion; this adapter does not change their frame.
Oxygen-only coordinate targets are rejected. CA-only targets on non-glycine
residues are rejected except for RoseTTAFold3 and Boltz2; most template encoders
need pseudo-beta coordinates or complete N/CA/C backbone frames.

ESMFold2 variants reject nonsingle inter-residue bonds. OpenBind rejects requested
polymer atoms that its native leaving-atom policy would discard. Unsupported
inputs raise an error; model accuracy still needs task-specific validation.
Boltz2, Chai1 and BioEmu2 reject multiple atom links between the same pair of
standard protein residues, such as a disulfide added across an existing peptide
bond: their declared-bond feature cannot distinguish the extra link.

AF2 accepts unmodified proteins only. Ordinary adjacent single peptide bonds are
implicit in its sequence representation; explicit disulfides, cycles, other
crosslinks, modified residues and non-protein chains are rejected. The runner
keeps template support enabled by default, including for later daemon requests.

`make_model_runner` selects the AF2 or AF3 engine and defaults to the registry's
recycle and sampling settings. Explicit budgets override those defaults.
`predict_structure` automatically runs Chai's ESM2 tower or the ESMFold2 variant's
matching ESM-C tower. An explicit `use_esm=False` opts out of that tower.
BioEmu2 has `has_confidence=False`: it predicts structures with unavailable
confidence fields represented by NaN, and attaches a separate `physicality`
report to each result's metadata. The shared output writer saves that report.
