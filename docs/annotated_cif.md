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
from alphafold3.inference import make_model_runner, predict_structure, write_outputs
import jax

fold_input = annotated_cif_to_input("input.cif.zst", model="protenix2", rng_seeds=(1,))
runner = make_model_runner("protenix2", device=jax.devices()[0])
results = predict_structure(fold_input, runner)
write_outputs(results, "prediction", fold_input.name, model_name=runner.model_name,
              save_full_outputs=False)
```

Pass the result to `alphafold3.inference.predict_structure` with the matching
model runner. Supply one materialized assembly with unique model-facing chain
IDs. The adapter preserves residue-number gaps, explicit bonds, component
chemistry and unresolved residues. `prepared_path="prepared.cif"` optionally
records model-facing component aliases for mapping predictions back to the input.
Its `folding_residue_aliases` table preserves their source identities on reload.
Prepared aliases belong to that model; select another model using the original input.
Authored residue IDs remain in outputs. Model positions join consecutive residues
across explicit single backbone bonds despite label gaps; unlinked gaps remain.

| Input category | Meaning | Support |
| --- | --- | --- |
| `condition_coordinate_1_atom` | Sparse coordinate targets, indexed by atom row | Soft protein templates; unavailable in ESMFold2 variants and BioEmu2 |
| `condition_CoordinateGroup_1_atom` / `condition_InternalCoordinate_1_atom` | Internal group membership and optional saved targets | Normalized to one independent template frame per protein chain |
| `msa_paths_by_chain_id` | Chain A3M paths relative to the CIF | Protein/RNA by default, including RoseTTAFold3; protein only for AF2, BioEmu2, Chai, Boltz2 and IntelliFold2; unavailable in ESM variants whose registry `msa` count is zero |
| `template_hits_by_chain_id` | Per-chain search-hit A3M paths relative to the CIF | All template-capable models, with structures in `PDB_MIRROR_PATH` |
| `folding_input` (`mode=controls`) | JSON conditioning controls alongside structural chemistry | Paired/unpaired MSAs, direct template CIFs and mappings, searches, pocket/contact restraints and named crosslinkers |
| `folding_input` (`mode=json`) | Complete JSON request without atom sites | Sequence/SMILES-only inputs and all ordinary JSON fields, using the same parser |

Coordinate templates retain their explicit residue mapping. They do not fix
coordinates or inter-chain placement. OpenDDE v2 masks template coordinates at
residues it treats as unknown, including MSE. A chain can combine coordinate
targets and external templates. Coordinate targets come first and retain their
exact mapping; each external template still passes through the model's normal
filtering and realignment. Internal coordinate groups use complete saved
targets when supplied, otherwise their observed atom coordinates. Partial saved
targets, group membership inconsistent with absolute targets, and multiple
independent frames within one chain are rejected. Normalization changes the
prepared template annotations, never the original file or its coordinates.
Oxygen-only coordinate targets are rejected. CA-only targets on non-glycine
residues are rejected except for RoseTTAFold3 and Boltz2; most template encoders
need pseudo-beta coordinates or complete N/CA/C backbone frames.
Atoms outside the protein template slots are omitted with an explicit warning;
a selected chain with no encodable atoms is rejected. MSE's SE maps to the MET
template slot. Supplied external hits must survive the model's template policy:
for example, Chai rejects a hit whose full template chain contains a modified
residue, even outside the mapped query segment. If every supplied hit for a
chain is filtered out, conversion refuses instead of running query-only.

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
recycle and sampling settings. Explicit budgets override those defaults. The
ordinary CLI retains its upstream defaults: 10 recycles for the AF3-family
runner and 3 for AF2. `alphafold3.inference` is a compatibility import for the
RFD4 API; the implementation remains in the root `run_alphafold.py`.
`predict_structure` automatically runs Chai's ESM2 tower or the ESMFold2 variant's
matching ESM-C tower. An explicit `use_esm=False` opts out of that tower.
BioEmu2 has `has_confidence=False`: it predicts structures with unavailable
confidence fields represented by NaN, and attaches a separate `physicality`
report to each result's metadata. The shared output writer saves that report.

## Structure-file boundaries

`read_annotated_structure(path)` reads the first model's materialized asymmetric
unit from CIF (including gzip/zstd) or PDB. It returns an `AnnotatedStructure`
containing `atom_array`, the original `cif_block` when present, and resolved
`references`. It does **not** expand biological assemblies. Materialize the
desired assembly and assign unique uppercase model-facing chain IDs before
conversion. Raw duplicate/conflicting chemistry declarations, invalid stereo
declarations, ambiguous atom identities and unsupported authored canonical
chemistry are rejected before conversion can replace them. The original block
retains coordinate-group and other annotations for caller-side publication.

Authored CCD R/S and E/Z declarations must agree with the supplied component
graph and reference coordinates. When conversion keeps the same named
heavy-atom graph, its generated CCD must preserve that reference stereochemistry
in the production CCD reader. Unrepresentable references, including chiral
heavy-only components whose stereocenters disappear, are rejected. This check
does not invent hydrogens or infer component identity from unconditioned
`atom_site` coordinates. Reaction and capping changes fall outside the
unchanged-graph comparison.

Declaration validation starts at the CIF passed to this boundary. An upstream
parse/write round-trip can discard `pdbx_stereo_config`; preserve the original
`chem_comp_atom` and `chem_comp_bond` declarations when staging inputs. Once those
labels are lost, this reader cannot recover an earlier declaration conflict.
A later refusal of an unrepresentable reference does not establish that the
upstream declarations were preserved.

`write_annotated_cif(atoms, path, *, user_ccd=None, msa_paths_by_chain_id=None,
template_hits_by_chain_id=None, folding_controls=None, extra_categories=None)` writes actual
inter-residue bonds, complete custom CCD references and readable absolute file
references. Reference-only atoms stay in CCD categories and are not added to
`atom_site`. This is also the writer used for `prepared_path`.

## JSON controls in structural CIFs

The single-row category has `version=1`, `mode=controls`, and a `json` field.
Its payload has optional `name`, `modelSeeds`, `chains`, `constraints` and
`crosslinks` keys. The `chains` object is keyed by chain ID. Protein controls
use the existing JSON fields `unpairedMsa`/`unpairedMsaPath`,
`pairedMsa`/`pairedMsaPath`, `templates`, and `description`; RNA supports
unpaired MSA and description. DNA and ligands support description. Sequence,
modifications, CCD definitions and bonds come from the structural CIF and
cannot be overridden in controls.

```python
from alphafold3.common.annotated_cif import write_annotated_cif

write_annotated_cif(atoms, "input.cif", folding_controls={
    "modelSeeds": [7],
    "chains": {"A": {
        "unpairedMsaPath": "unpaired.a3m",
        "pairedMsaPath": "paired.a3m",
        "templates": [{
            "mmcifPath": "external_template.cif",
            "queryIndices": [0, 1, 2, 3, 4],
            "templateIndices": [10, 11, 12, 13, 14],
        }],
    }},
})
```

Paths inside controls are relative to the CIF, including files compressed with
gzip, xz or zstd. Templates can instead contain inline `mmcif`. They need the
same single protein chain and release-date metadata as JSON templates; no PDB
mirror or hit A3M is needed. Mappings use zero-based indices. Empty MSA strings
and empty template lists disable searches. Omitted controls retain the
structural adapter's no-search defaults; an explicit JSON `null` requests the
ordinary data pipeline search. To search MSAs, set both protein MSA fields to
`null`. To add searched templates alongside coordinate targets, set
`templates` to `null`. Searches require configured databases and tools; pending
searches are rejected by prediction instead of silently becoming query-only.

Use `--cif_path=input.cif` with the usual data-pipeline CLI options, or pass the
converted input to `process_fold_input(..., data_pipeline_config=...)` before
prediction. JAX's `predict_structure` and LocalFold's runner expand named
crosslinks before featurization. The expansion preserves authored residue
numbering, coordinate-template provenance and bond metadata.

`constraints` and `crosslinks` use their ordinary JSON schemas. Their residue
endpoints are **one-based sequence positions**, including for crops with
nonconsecutive authored labels. Contact/pocket constraints remain subject to
model capabilities: Boltz2/Chai support both, BioEmu2 supports contacts, and
sampler steering (`force`) remains unsupported. A second unpaired MSA or
external-template definition in a legacy category and controls is rejected.
Explicit function arguments override serialized names/seeds.

`prepared_path` records all resolved conditioning inline, alongside the
normalized coordinate annotations and chemistry. It retains search requests
that have not yet run. Its controls no longer depend on the source MSA or
external template files.

## Protein crops

For each cropped protein chain, supply the original CCD residue names and the
zero-based source index of every retained residue in structural order. For
example, a chain containing only ALA and GLY can carry these controls.

```json
{"chains": {"A": {"proteinContext": {
  "residues": ["LYS", "ALA", "SEP", "GLY", "SER"], "indices": [1, 3]
}}}}
```

All ESMFold2 variants run ESM-C on the original chain. Chai-1 does the same
with ESM2. Each tower uses its own modified-residue alphabet. The model then
gathers the retained rows before projection. Atom sites, templates and MSAs
still describe the cropped query. Other model families keep their existing
feature paths. Without `proteinContext` the tower embeds the visible chain,
since gaps in author numbering cannot specify missing residues.

The indices must increase strictly, remain in bounds and match the retained
CCD identities exactly. The prepared CIF preserves this mapping.
`proteinContext` is also a ColabFold extension on the JSON `protein` object.

## Sequence-only requests

Use `write_fold_input_cif(fold_input, path)` for an ordinary JSON `Input` without
observed atom sites. It writes `folding_input` with `version=1`, `mode=json` and
the complete JSON document. The reader delegates to `Input.from_json`, retaining
paired/unpaired MSAs, arbitrary direct templates, constraints, crosslinks,
SMILES, custom CCDs and the distinction between missing and empty fields.
Relative paths in a hand-authored JSON-mode CIF resolve against that CIF.
The writer embeds resolved file contents.

JSON mode must be the file's only category: combining it with structural
annotations is rejected. This is an explicit JSON transport, and keeps JSON's
chemistry and permissive unsupported-conditioning policy. Structural CIF mode
keeps its atom-derived chemistry and strict conditioning checks. Thus input
feature availability is shared, but modified-residue tokenization and bond
policies are not claimed to be interchangeable between the two modes or engines.

The output writer receives each result's folding input and preserves declared
bond order/type metadata on matching **emitted** edges, plus the input's user CCD
definitions. Native engines can apply the same pure text boundary:

```python
from alphafold3.common.output_cif import finalize_prediction_cif

published_cif = finalize_prediction_cif(native_cif_text, fold_input)
```

This never adds atom sites or missing bonds. Known conflicting output metadata
raises an error. Atom correspondence, missing-output validation and publication
of caller-specific annotations remain the caller's responsibility.

`write_outputs(..., save_full_outputs=False)` writes only the best structure,
its summary confidences and any physicality report. An empty set of inference
samples raises an error. Full sample outputs remain
the default. Summary JSON includes unique `chain_ids`, `chain_plddt`,
`chain_pae`, `chain_pair_pae`, `overall_plddt` and `overall_pae`. pLDDT aggregates
use the 0–1 scale; PAE uses Angstroms. Missing confidence is `null`, including
BioEmu2. `alphafold3.model.confidence_types.aggregate_confidences(full_json,
has_confidence=...)` provides the same aggregation for native engine outputs.

## Runtime compatibility and model policies

- **RDKit**: The `annotated-cif` extra inherits the runtime's RDKit `2026.3.3` requirement. Stereo validation rejects custom references that the installed production CCD reader cannot represent (valid square-planar metals are never assigned tetrahedral R/S).
- **Recycle defaults**: The `run_alphafold.py` CLI keeps upstream defaults (10 for AF3-family, 3 for AF2; `--num_recycles` overrides). `make_model_runner(..., num_recycles=None)` uses each model's registry default (e.g. Boltz2/OpenFold3: 3, Chai1: 2, ESMFold2 6B: 20, ESMFold2 lm600m/lm300m: 3, Mol1: 19).
- **Ordinary JSON vs annotated CIF**: Ordinary JSON preserves upstream tokenization/bond policies (MSE is not unconditionally atomized, AF3 excludes polymer–polymer bonds, unsupported MSAs warn). Annotated CIFs reject unsupported MSAs; both reject unsupported templates (including BioEmu2) and invalid template index mappings. `fix_standalone_glycans` (disabled by default) applies to both when enabled.
- **RF3 / OpenFold3 / OpenBind chemistry**: RF3's annotated topology retains declared coordination for atomization, PN-unit grouping, and token adjacency (matching its supplied-AtomArray path), while leaving-atom checks still use covalent bonds only. OpenFold3/OpenBind and Protenix exclude coordination before bond-dependent atomization/free-residue rules. OpenFold3/OpenBind atomize canonical nucleotides with nonbackbone covalent links (refusing unsupported nonbackbone nucleic links between unatomized residues). Wholly unknown RNA/DNA chains (`N`/`DN` only) are refused.
- **Typed bonds and metadata**: `Input.from_mmcif` preserves authored residue numbering and rejects duplicates; `to_json()` converts bond endpoints to 1-based sequence positions and emits ColabFold extensions `bondedAtomTypes` and `bondedAtomOrders`. Output identities and link/reference publication are validated before inference and again on output. Synthetic coordinate targets use a fixed `1970-01-01` sentinel solely to satisfy the shared template reader.
