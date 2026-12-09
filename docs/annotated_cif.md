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
| `msa_paths_by_chain_id` | Chain A3M paths relative to the CIF | Protein/RNA by default; protein only for AF2, BioEmu2, Chai, Boltz2, IntelliFold2 and RoseTTAFold3; unavailable in ESM variants whose registry `msa` count is zero |
| `template_hits_by_chain_id` | Per-chain search-hit A3M paths relative to the CIF | All template-capable models, with structures in `PDB_MIRROR_PATH` |

Coordinate templates retain their explicit residue mapping. They do not fix
coordinates or inter-chain placement. OpenDDE v2 masks template coordinates at
residues it treats as unknown, including MSE. A chain cannot combine coordinate
targets and search-hit templates. Internal coordinate groups use complete saved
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
recycle and sampling settings. Explicit budgets override those defaults.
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
template_hits_by_chain_id=None, extra_categories=None)` writes actual
inter-residue bonds, complete custom CCD references and readable absolute file
references. Reference-only atoms stay in CCD categories and are not added to
`atom_site`. This is also the writer used for `prepared_path`.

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

The runtime and annotated-CIF extra both retain upstream's RDKit **2025.9.4**.
Changing RDKit can change reference conformers and stereochemistry perception;
2026.3.3 is not required by this API. Stereo validation rejects references that
the installed production reader cannot represent instead of upgrading ordinary
JSON inference implicitly.

When `num_recycles` is omitted, the runner uses `spec.default_num_recycles`:
Boltz2 and OpenFold3 use 3, Chai1 uses 2, and ESMFold2 variants and Mol1 use 19.
An explicit value overrides the model default. Recycle counts can change both
runtime and predictions, so record the effective count in comparisons.

Ordinary JSON keeps the upstream tokenization and bond policies: MSE is not
unconditionally atomized, AF3 excludes all polymer–polymer bonds from its bond
features, and glycans use the model's existing leaving-atom policy. Unsupported
JSON RNA MSAs (and other unsupported MSA/template conditioning) are warned about
and dropped. Annotated inputs still reject unsupported conditioning, so a
preserved annotation cannot be mistaken for a consumed model feature.

The upstream template skip for protein chains with four or fewer tokens remains
in place. The prediction entrypoint rejects annotated requests whose supplied
templates produce no encoded coordinates, rather than implying they were used.

Custom metal coordination references that cannot survive CCD serialization and
RDKit 2025.9.4's production reader are refused (including the custom HEM control
with dative bonds). A valid square-planar metal is never assigned a tetrahedral
R/S declaration merely from an incidental RDKit `_CIPCode` property.
