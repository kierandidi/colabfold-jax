# Annotated CIF inputs

Install the `annotated-cif` extra to convert AtomWorks annotated CIFs into the
shared folding input. The same adapter supports `alphafold3`, `openbind0`,
`protenix2`, `opendde_v2`, `esmfold2` and `esmfold2_fast`.

```python
from alphafold3.common.annotated_cif import annotated_cif_to_input

fold_input = annotated_cif_to_input("input.cif.zst", model="protenix2", rng_seeds=(1,))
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
| `condition_coordinate_1_atom` | Sparse coordinate targets, indexed by atom row | Soft protein templates; unavailable in ESMFold2 variants |
| `msa_paths_by_chain_id` | Protein/RNA-chain A3M paths relative to the CIF | All listed models except ESMFold2-Fast |
| `template_hits_by_chain_id` | Per-chain search-hit A3M paths relative to the CIF | Protenix/OpenDDE, with structures in `PDB_MIRROR_PATH` |

Coordinate templates retain their explicit residue mapping. They do not fix
coordinates or inter-chain placement. OpenDDE v2 masks template coordinates at
residues it treats as unknown, including MSE. A chain cannot combine coordinate
targets and search-hit templates. Internal coordinate groups must be materialized
as coordinate targets before conversion; this adapter does not change their frame.

ESMFold2 variants reject nonsingle inter-residue bonds. OpenBind rejects requested
polymer atoms that its native leaving-atom policy would discard. Unsupported
inputs raise an error; model accuracy still needs task-specific validation.
