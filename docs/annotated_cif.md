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

## Runtime compatibility and recycle defaults

The runtime extra follows upstream's RDKit **2026.3.3**; the annotated-CIF
extra inherits that same runtime requirement. Changing RDKit can change reference
conformers and stereochemistry perception. Stereo validation rejects references
that the installed production reader cannot represent. Historical validation
with RDKit 2025.9.4 does not qualify the updated runtime.

The `run_alphafold.py` CLI keeps its existing recycle defaults: 10 for models
using the AF3 runner and 3 for AF2. Passing `--num_recycles` overrides these.
The Python factory `make_model_runner(..., num_recycles=None)` uses the model's
registry default instead: for example, Boltz2 and OpenFold3 use 3, Chai1 uses 2,
and ESMFold2 variants and Mol1 use 19. Passing an explicit count to the factory
overrides that default. Recycle counts can change both runtime and predictions,
so record the effective count in comparisons.

Ordinary JSON keeps the upstream tokenization and bond policies: MSE is not
unconditionally atomized, AF3 excludes all polymer–polymer bonds from its bond
features, and glycans use the model's existing leaving-atom policy. Unsupported
JSON MSAs produce a warning and retain upstream context behavior. Unsupported
templates are refused for both JSON and annotated inputs. Annotated inputs reject unsupported MSAs, so a
preserved annotation cannot be mistaken for a consumed model feature.

Template mappings are validated on ordinary JSON as well as annotated inputs.
`queryIndices` and `templateIndices` must have equal lengths and contain unique,
nonnegative integers on each side; the template CIF must be nonempty. Query
indices are also checked against the query sequence length. Invalid mappings
are rejected rather than truncated or collapsed when converted to a dictionary.

The optional `fix_standalone_glycans` flag also allows multiple bonds per atom
when collecting polymer–ligand and ligand–ligand bonds for leaving-atom removal.
This applies to ordinary JSON too when the flag is enabled; it remains disabled
by default.

The upstream template skip for protein chains with four or fewer tokens remains
in place. The prediction entrypoint rejects annotated requests whose supplied
templates produce no encoded coordinates, rather than implying they were used.

Custom metal coordination references that cannot survive CCD serialization and
the installed RDKit production reader are refused. The earlier RDKit 2025.9.4
qualification included a refused custom HEM control with dative bonds; that
outcome is version-specific. A valid square-planar metal is never assigned a
tetrahedral R/S declaration merely from an incidental RDKit `_CIPCode` property.

RF3's annotated topology follows its **supplied-AtomArray** path, which retains
declared coordination for atomization, PN-unit grouping and token adjacency.
This is different from RF3's native file reader: `InferenceInput.from_cif_path`
uses AtomWorks' default `add_bond_types_from_struct_conn=("covale",)`, so that
reader does not import `metalc` or `disulf` records. In Foundry
[`1acc43ad5dc5`](https://github.com/RosettaCommons/foundry/blob/1acc43ad5dc5/models/rf3/src/rf3/utils/inference.py#L228),
`InferenceInput.from_atom_array` prepares the supplied bond graph and
`to_pipeline_input` passes it onward. The pipeline's
[`AnnotateCovalentModifications`](https://github.com/RosettaCommons/foundry/blob/1acc43ad5dc5/models/rf3/src/rf3/data/pipelines.py#L308)
uses AtomWorks 3.1.1's `flag_and_reassign_covalent_modifications`, which visits
all retained polymer–nonpolymer bonds without filtering their type. RF3's
[`AddRF3TokenBondFeatures`](https://github.com/RosettaCommons/foundry/blob/1acc43ad5dc5/models/rf3/src/rf3/data/bond_features.py)
also reads retained adjacency without a type filter, excluding pairs of
non-atomized residue tokens. This does not assert parity with the file reader
or make coordination a covalent reaction: leaving-atom removal and its checks
still use only covalent bonds. OF3/OpenBind and the Protenix family exclude
coordination before their bond-dependent atomization and free-residue rules.

OpenFold3/OpenBind atomize canonical nucleotides carrying nonbackbone covalent
links, including pyrimidine photodimers, as native
[`find_modified_residue_atom_ids`](https://github.com/aqlaboratory/openfold-3/blob/c4771653c5d0a3ebb0b3af71b05efd64bc44ee86/openfold3/core/data/primitives/structure/tokenization.py#L90)
does in releases 0.4.5 and 0.5.0. Ordinary adjacent O3′–P links remain implicit
in the polymer sequence. The native phosphodiester atom set also contains O5′,
so an unusual O5′–P link does not itself trigger atomization. Because native
[`filter_fully_atomized_bonds`](https://github.com/aqlaboratory/openfold-3/blob/c4771653c5d0a3ebb0b3af71b05efd64bc44ee86/openfold3/core/data/primitives/structure/cleanup.py#L998)
requires both endpoints to be atomized, annotated nucleic links that are neither
ordinary backbone adjacency nor bonds between two atomized residues are refused
with their named endpoints. They are not silently omitted or used to force a
different tokenization from the native model.

An annotated RNA or DNA chain whose component sequence is entirely `N` or
entirely `DN` is refused with its chain ID. Native structure cleanup removes
such wholly unknown chains; allowing one through would silently omit its atoms
or fail later with an empty structure. Mixed known/unknown sequences and chains
with identified modified nucleotide components retain their existing behavior.

`Input.from_mmcif` preserves authored residue numbers rather than forcing 1..N;
duplicate residue identities are rejected. `to_json()` converts bond endpoints
back to sequence positions. Its `bondedAtomTypes` and `bondedAtomOrders` fields
are ColabFold extensions, supported by the corresponding native readers; stock
AlphaFold 3 rejects these keys. Do not remove them from typed chemistry merely
to make stock AF3 accept it.

BioEmu2 templates now fail explicitly on ordinary JSON too because the model
has no template encoder. Output identities and link/reference publication are
validated before inference; output validation remains as a check on the actual
result. Unreadable autotune caches and authored stereo columns that cannot be
retained produce warnings. Generated CCD blocks have no invented release date;
synthetic coordinate targets use a fixed 1970-01-01 sentinel solely because the
shared template reader requires a date, never as a deposition-date claim.
