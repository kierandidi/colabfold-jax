"""Translate annotated CIFs into shared folding inputs using AtomWorks.

Model-specific template and atom policies are selected by predictor name.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import logging
import os
from collections.abc import Mapping, Sequence
from datetime import date
from functools import cache
from pathlib import Path

import biotite.structure as struc
import numpy as np
from alphafold3.common import folding_input, input_controls
from alphafold3.common.structure_io import AnnotatedStructure as AnnotatedStructure
from alphafold3.common.structure_io import (
    atom_array_to_rdkit_with_dative,
    cip_labels,
    component_stereochemistry,
    read_annotated_structure,
)
from alphafold3.constants import (
    atom_types,
    chemical_components,
    decoded_ccd,
    mmcif_names,
    residue_names,
)
from alphafold3.cpp import cif_dict
from alphafold3.data import parsers, structure_stores
from alphafold3.data import templates as template_search
from alphafold3.data.tools import rdkit_utils
from alphafold3.model import model_registry
from atomworks.constants import METAL_ELEMENTS, STANDARD_AA, STANDARD_DNA, STANDARD_RNA
from atomworks.enums import ChainType
from atomworks.io import CIFWriteConfig, atom_array_to_file
from atomworks.io._pipeline import _retype_metal_bonds_to_coordination
from atomworks.io.transforms.atom_array import add_pn_unit_id_annotation
from atomworks.io.transforms.atomize import compute_standard_atomize_mask
from atomworks.io.utils.altloc import has_multiple_altlocs_per_residue
from atomworks.io.utils.annotator import ensure_annotations
from atomworks.io.utils.atom_array import chain_identifier
from atomworks.io.utils.atom_array_plus import as_atom_array
from atomworks.io.utils.bonds import hash_atom_array
from atomworks.io.utils.ccd import (
    atom_array_from_bundled_ccd_code,
    atom_array_from_ccd_code,
    build_ccd_entries_from_cif_block,
    custom_ccd_residues,
    get_available_ccd_codes,
)
from atomworks.io.utils.compression import open_compressed
from atomworks.io.utils.io_utils import read_any
from biotite.structure import AtomArray, get_all_residue_positions
from biotite.structure.io.pdbx import CIFBlock, CIFCategory, CIFFile
from biotite.structure.io.pdbx.convert import (
    PDBX_BOND_TYPE_TO_ORDER,
    PDBX_BOND_TYPE_TO_TYPE_ID,
)
from biotite.structure.residues import apply_residue_wise, residue_iter
from rdkit import Chem

_ATOMIZED_CODE_FORMAT = "L:{index}"


def _normalize_ins_code(code: object) -> str:
    """Normalize empty mmCIF insertion-code sentinels to an empty string."""
    text = str(code)
    return "" if text in ("", ".", "?") else text


def explicit_bond_categories(array: AtomArray) -> dict[str, dict[str, np.ndarray]]:
    """Serialize actual inter-residue bonds without inferring or omitting canonical links."""
    if array.bonds is None:
        return {}
    left, right, order = array.bonds.as_array().T
    positions = get_all_residue_positions(array)
    inter = positions[left] != positions[right]
    left, right, order = left[inter], right[inter], order[inter]
    if not len(left):
        return {}
    alt_ids = (
        np.asarray(array.label_alt_id, dtype=str)
        if "label_alt_id" in array.get_annotation_categories()
        and has_multiple_altlocs_per_residue(array)
        else np.full(len(array), ".")
    )
    columns = {
        "id": np.arange(1, len(left) + 1),
        "conn_type_id": np.array([PDBX_BOND_TYPE_TO_TYPE_ID[o] for o in order]),
        "pdbx_value_order": np.array(
            [PDBX_BOND_TYPE_TO_ORDER[o] or "?" for o in order]
        ),
    }
    for partner, indices in enumerate((left, right), 1):
        for field, annotation in (
            ("label_asym_id", "chain_id"),
            ("label_comp_id", "res_name"),
            ("label_seq_id", "res_id"),
            ("auth_seq_id", "res_id"),
            ("label_atom_id", "atom_name"),
        ):
            columns[f"ptnr{partner}_{field}"] = array.get_annotation(annotation)[
                indices
            ]
        columns[f"pdbx_ptnr{partner}_PDB_ins_code"] = np.where(
            array.ins_code[indices] == "", ".", array.ins_code[indices]
        )
        columns[f"pdbx_ptnr{partner}_label_alt_id"] = alt_ids[indices]
        if "transformation_id" in array.get_annotation_categories():
            columns[f"ptnr{partner}_transformation_id"] = array.transformation_id[
                indices
            ].astype(str)
    return {"struct_conn": columns}


def _rename_residues_for_af3(atom_array: AtomArray) -> AtomArray:
    """Preserve waters, UNL and protein-linked modifiers via observed-atom custom CCDs."""
    renamed = atom_array.copy()
    ensure_annotations(renamed, "is_polymer", "is_standard_aa")
    residue_starts = struc.get_residue_starts(renamed, add_exclusive_stop=True)
    atom_to_residue = np.repeat(
        np.arange(len(residue_starts) - 1), np.diff(residue_starts)
    )

    # AF3 drops water chains in both from_mmcif and cleaning, and all-UNL chains in cleaning.
    # Custom non-CCD residue names bypass those filters.
    water_mask = struc.filter_solvent(renamed)
    filtered_mask = water_mask | (renamed.res_name == "UNL")
    modifier_residues = set(atom_to_residue[filtered_mask].tolist())
    if "chain_type" in renamed.get_annotation_categories():
        renamed.chain_type[water_mask] = ChainType.NON_POLYMER
    bonds = renamed.bonds.as_array()[:, :2] if renamed.bonds is not None else []
    for atom_i, atom_j in bonds:
        atom_i, atom_j = int(atom_i), int(atom_j)
        if atom_to_residue[atom_i] == atom_to_residue[atom_j]:
            continue
        for polymer_atom, modifier_atom in ((atom_i, atom_j), (atom_j, atom_i)):
            if (
                renamed.is_polymer[polymer_atom]
                and renamed.is_standard_aa[polymer_atom]
                and not renamed.is_polymer[modifier_atom]
            ):
                modifier_residues.add(int(atom_to_residue[modifier_atom]))
                break

    if not modifier_residues:
        return atom_array
    if renamed.bonds is None:
        renamed.bonds = struc.BondList(len(renamed))

    res_names = np.asarray(renamed.res_name).astype(object)
    existing_codes = set(np.unique(renamed.res_name).astype(str).tolist())
    code_by_graph: dict[str, str] = {}
    graph_annotations = ("element", "atom_name", "res_name")
    if "charge" in renamed.get_annotation_categories():
        graph_annotations += ("charge",)
    next_index = 0
    for residue_index in sorted(modifier_residues):
        start, stop = (
            int(residue_starts[residue_index]),
            int(residue_starts[residue_index + 1]),
        )
        graph_hash = hash_atom_array(
            renamed[start:stop],
            annotations=graph_annotations,
            bond_order=True,
            cast_aromatic_bonds_to_same_type=True,
            use_md5=True,
        )
        if graph_hash not in code_by_graph:
            code, next_index = _next_atomized_code(existing_codes, next_index)
            code_by_graph[graph_hash] = code
        res_names[start:stop] = code_by_graph[graph_hash]

    renamed.set_annotation("res_name", res_names.astype(str))
    _strip_standard_polymer_flags(renamed)
    return renamed


def _next_atomized_code(existing_codes: set[str], next_index: int) -> tuple[str, int]:
    while True:
        code = _ATOMIZED_CODE_FORMAT.format(index=next_index)
        next_index += 1
        if code not in existing_codes:
            existing_codes.add(code)
            return code, next_index


def _strip_standard_polymer_flags(atoms: AtomArray) -> None:
    for name in ("is_standard_aa", "is_standard_dna", "is_standard_rna"):
        if name in atoms.get_annotation_categories():
            atoms.del_annotation(name)


def _is_adjacent_backbone(
    atoms: AtomArray, positions: np.ndarray, i: int, j: int, order: int, pair: tuple[str, str]
) -> bool:
    if order != struc.BondType.SINGLE:
        return False
    left, right = (i, j) if positions[i] <= positions[j] else (j, i)
    return (
        atoms.chain_id[left] == atoms.chain_id[right]
        and positions[right] == positions[left] + 1
        and (atoms.atom_name[left], atoms.atom_name[right]) == pair
    )


@cache
def _bundled_heavy_ccd(code: str) -> AtomArray:
    """Cached heavy-atom reference for a bundled standard CCD code."""
    template = atom_array_from_bundled_ccd_code(code)
    return template[~np.isin(template.element, ("H", "D", "T"))]


def _amide_leaving_atom(
    atoms: AtomArray, carbon: int, nitrogen: int, positions: np.ndarray | None = None
) -> str | None:
    """Identify a parent amide nitrogen replaced in the supplied covalent product."""
    # Backbone carbonyl 'C' has oxygen leaving atom OXT, never a leaving nitrogen.
    if (atoms.atom_name[carbon] == "C"
            or atoms.res_name[carbon] not in STANDARD_AA
            or (atoms.element[carbon], atoms.element[nitrogen]) != ("C", "N")):
        return None
    neighbors, orders = atoms.bonds.get_bonds(carbon)
    if orders.sum() != 4 or not ((atoms.element[neighbors] == "O") & (orders == 2)).any():
        return None
    template = _bundled_heavy_ccd(str(atoms.res_name[carbon]))
    center = np.flatnonzero(template.atom_name == atoms.atom_name[carbon])
    if len(center) != 1:
        return None
    neighbors, orders = template.bonds.get_bonds(int(center[0]))
    if positions is None:
        positions = get_all_residue_positions(atoms)
    present = set(atoms.atom_name[positions == positions[carbon]])
    missing = [str(template.atom_name[i]) for i, order in zip(neighbors, orders, strict=True)
               if order == 1 and template.element[i] == "N" and len(template.bonds.get_bonds(int(i))[0]) == 1
               and template.atom_name[i] not in present]
    if len(missing) > 1:
        raise ValueError("Ambiguous replaced amide nitrogen")
    return missing[0] if missing else None


def _atomize_linked_residues(atom_array: AtomArray, *, ligand_bonds: bool) -> AtomArray:
    """Assign custom CCD codes to linked products requiring atom-level representation.

    Every model needs reacted amides; OpenFold3/OpenBind also need explicit nonbackbone links.
    """
    if atom_array.bonds is None:
        return atom_array
    ensure_annotations(atom_array, "is_protein", "is_nucleic_acid")
    is_polymer = atom_array.is_protein | atom_array.is_nucleic_acid
    standard_nucleic = {"A", "C", "G", "U", "DA", "DC", "DG", "DT"}

    targets: set[int] = set()
    positions = get_all_residue_positions(atom_array)
    for i, j, bond_type in atom_array.bonds.as_array():
        if positions[i] == positions[j] or bond_type == struc.BondType.COORDINATION:
            continue
        if bond_type == 1 and (
            _amide_leaving_atom(atom_array, int(i), int(j), positions)
            or _amide_leaving_atom(atom_array, int(j), int(i), positions)
        ):
            targets.update(int(positions[k]) for k in (i, j) if atom_array.res_name[k] in STANDARD_AA)
        if ligand_bonds and bond_type == 1 and not _is_adjacent_backbone(
            atom_array, positions, int(i), int(j), int(bond_type), ("C", "N")
        ):
            targets.update(int(positions[k]) for k in (i, j) if atom_array.res_name[k] in STANDARD_AA)
        if (ligand_bonds and bond_type != struc.BondType.COORDINATION
                and not any(atom_array.element[k].upper() in METAL_ELEMENTS for k in (i, j))):
            # OF3 0.4.5/0.5.0 find_modified_residue_atom_ids also atomizes
            # canonical nucleotides joined by nonbackbone links (photodimers,
            # for example). Its native phosphodiester atom set includes O5'.
            names = {str(atom_array.atom_name[k]) for k in (i, j)}
            if not names <= {"N", "C"} and not names <= {"P", "O3'", "O5'"}:
                targets.update(int(positions[k]) for k in (i, j)
                               if atom_array.is_nucleic_acid[k] and atom_array.res_name[k] in standard_nucleic)
        if not ligand_bonds or is_polymer[i] == is_polymer[j]:
            continue
        polymer_idx = i if is_polymer[i] else j
        # Non-standard residues are already atomized by AF3, so leave their identity alone.
        if str(atom_array.res_name[polymer_idx]) not in STANDARD_AA:
            continue
        targets.add(int(positions[polymer_idx]))

    if not targets:
        return atom_array
    renamed = atom_array.copy()
    # Skip codes already present, including any minted by _rename_residues_for_af3,
    # so two structurally different residues never share one custom CCD code.
    existing_codes = set(np.unique(renamed.res_name).astype(str).tolist())
    next_index = 1
    for pos in sorted(targets):
        code, next_index = _next_atomized_code(existing_codes, next_index)
        renamed.res_name[positions == pos] = code
    _strip_standard_polymer_flags(renamed)
    return renamed


def _validate_openbind_nucleic_links(atoms: AtomArray) -> None:
    """Reject noncanonical links that native OF3 leaves outside atom tokens."""
    if atoms.bonds is None:
        return
    ensure_annotations(atoms, "is_nucleic_acid")
    standard = {"A", "C", "G", "U", "DA", "DC", "DG", "DT", "N", "DN"}
    positions = get_all_residue_positions(atoms)
    for i, j, order in atoms.bonds.as_array():
        if (positions[i] == positions[j] or order == struc.BondType.COORDINATION
                or not (atoms.is_nucleic_acid[i] and atoms.is_nucleic_acid[j])):
            continue
        if (
            _is_adjacent_backbone(atoms, positions, int(i), int(j), int(order), ("O3'", "P"))
            or all(atoms.res_name[k] not in standard for k in (i, j))
        ):
            continue
        # create_token_bonds filters to bonds with BOTH endpoints atomized.
        # Renaming an additional residue here would change native tokenization.
        labels = [f"{atoms.chain_id[k]}:{atoms.res_id[k]}:{atoms.atom_name[k]}" for k in (i, j)]
        raise ValueError(
            "OpenFold3/OpenBind cannot encode noncanonical nucleic link "
            f"{'--'.join(labels)}: native tokenization leaves an endpoint on a residue token"
        )


def _validate_rf3_standard_links(atoms: AtomArray) -> None:
    """Refuse explicit links that native RF3 masks between two residue tokens."""
    if atoms.bonds is None:
        return
    # This helper applies native covalent-modification and CCD atomization on a
    # copy. A standard residue linked to a ligand (including coordination) may
    # already be atomized; its other links must remain supported.
    native_atoms = atoms.copy()
    ensure_annotations(native_atoms, "is_polymer")
    add_pn_unit_id_annotation(native_atoms, overwrite=False, exclude_bond_types={struc.BondType.COORDINATION})
    atomized = compute_standard_atomize_mask(native_atoms)
    positions = get_all_residue_positions(atoms)
    standard_nucleic = STANDARD_RNA + STANDARD_DNA
    for i, j, order in atoms.bonds.as_array():
        if positions[i] == positions[j] or atomized[i] or atomized[j]:
            continue
        left, right = sorted((i, j), key=positions.__getitem__)
        peptide = folding_input.is_implicit_peptide_bond(
            (str(atoms.chain_id[left]), int(positions[left]), str(atoms.atom_name[left])),
            (str(atoms.chain_id[right]), int(positions[right]), str(atoms.atom_name[right])),
            single=order == struc.BondType.SINGLE,
            standard=atoms.res_name[left] in STANDARD_AA and atoms.res_name[right] in STANDARD_AA,
        )
        nucleic = (order == struc.BondType.SINGLE
                   and atoms.res_name[left] in standard_nucleic and atoms.res_name[right] in standard_nucleic
                   and atoms.chain_id[left] == atoms.chain_id[right]
                   and positions[right] == positions[left] + 1
                   and (atoms.atom_name[left], atoms.atom_name[right]) == ("O3'", "P"))
        if peptide or nucleic:
            continue
        labels = [f"{atoms.chain_id[k]}:{atoms.res_id[k]}:{atoms.atom_name[k]}" for k in (i, j)]
        kind = "coordination" if order == struc.BondType.COORDINATION else "noncanonical"
        raise ValueError(
            f"RoseTTAFold3 cannot encode {kind} link {'--'.join(labels)}: "
            "native token bonds omit links between two standard residue tokens"
        )


def _template_atom_mask(atoms: AtomArray, selected: np.ndarray, *, atomized_centers: bool = False) -> np.ndarray:
    """Keep only selected atom names that protein template encoders can consume."""
    encoded = np.isin(atoms.atom_name, list(set(atom_types.ATOM37_ORDER) - {'OXT'}))
    encoded |= (atoms.res_name == 'MSE') & (atoms.atom_name == 'SE')
    if atomized_centers:
        ensure_annotations(atoms, 'is_protein')
        encoded |= atoms.is_protein & ~np.isin(atoms.res_name, STANDARD_AA)
    if missing := set(atoms.chain_id[selected]) - set(atoms.chain_id[selected & encoded]):
        raise ValueError(f'No encodable template atoms in chains {sorted(missing)}')
    omitted = set(map(str, atoms.atom_name[selected & ~encoded])) - {'OXT'}
    if omitted:
        logging.getLogger(__name__).warning(
            'Template encoders omit %s; these atoms remain in the input chemistry', sorted(omitted))
    return selected & encoded


def _coordinate_templates(
    atom_array: AtomArray, template_mask: np.ndarray
) -> dict[str, folding_input.Template]:
    """Build per-chain protein templates using only selected coordinate targets."""
    if not np.any(template_mask):
        return {}

    ensure_annotations(atom_array, "is_protein")
    non_protein_templated = template_mask & ~atom_array.is_protein
    if np.any(non_protein_templated):
        bad_res = np.unique(atom_array.res_name[non_protein_templated])
        raise ValueError(
            f"Template query  selects non-protein residues: {bad_res}. "
            "AF3 structural templating is only supported for protein chains; "
            "exclude them in the query (e.g. '& ~is_nucleic_acid')."
        )

    templates = {}
    for chain_id in np.unique(atom_array.chain_id):
        chain_mask = atom_array.chain_id == chain_id
        chain_atoms = atom_array[chain_mask]
        chain_template_mask = template_mask[chain_mask]
        if not np.any(chain_template_mask):
            continue

        residue_is_templated_any = apply_residue_wise(
            chain_atoms, chain_template_mask, np.any
        )

        query_indices = np.where(residue_is_templated_any)[0].tolist()
        template_atoms = chain_atoms.copy()
        # Template indices address sequence positions, including rows without selected atoms.
        template_atoms.res_id = get_all_residue_positions(template_atoms) + 1
        template_atoms.coord[chain_template_mask] = template_atoms.get_annotation(
            "condition_coordinate_1_atom"
        )[chain_template_mask]
        # Keep the complete sequence for OpenBind's whole-chain realignment;
        # a repeated sparse fragment can otherwise align to a different residue.
        # Only selected atoms are written below, so unselected coordinates never
        # become template evidence. Templates do not consume covalent bonds.
        template_atoms.bonds = None
        template_atoms.set_annotation("occupancy", np.ones(len(template_atoms)))
        template_atoms.set_annotation("b_factor", np.zeros(len(template_atoms)))
        if "entity_id" in template_atoms.get_annotation_categories():
            template_atoms.del_annotation("entity_id")
        # Synthetic coordinate targets have no deposition date. The shared
        # template reader requires one; this fixed sentinel is not a release date.
        config = CIFWriteConfig(
            id=f"template_chain_{chain_id}",
            date="?", time="?",  # Generated inputs have no writer-clock provenance.
            include_entity_categories=True,
            save_standard_annotations=False,
            extra_categories={
                "pdbx_audit_revision_history": {
                    "revision_date": "1970-01-01"
                }
            },
        )
        cif = CIFFile.deserialize(atom_array_to_file(template_atoms, config=config))
        sites = cif.block["atom_site"]
        selected_rows = chain_template_mask[sites["atom_array_index"].as_array(int)]
        cif.block["atom_site"] = CIFCategory(
            {key: column.as_array()[selected_rows] for key, column in sites.items()}
        )
        templates[chain_id] = folding_input.Template(
            mmcif=cif.serialize(), query_to_template_map={i: i for i in query_indices},
            coordinate_target=True,
        )
    return templates


def _validate_coordinate_geometry(atoms: AtomArray, selected: np.ndarray, model: str) -> None:
    """Reject sparse selections whose coordinate values never enter template geometry."""
    for chain in np.unique(atoms.chain_id[selected]):
        mask = selected & (atoms.chain_id == chain)
        names = set(atoms.atom_name[mask])
        oxygen_only = names <= {'O', 'OXT'}
        unsupported_ca = (
            names <= {'CA', 'O', 'OXT'}
            and model not in ('rosettafold3', 'boltz2')
            and not np.any(mask & (atoms.res_name == 'GLY') & (atoms.atom_name == 'CA'))
        )
        if oxygen_only or unsupported_ca:
            raise ValueError(
                f'{model} cannot consume coordinate geometry for chain {chain} '
                f'from selected atoms {sorted(names)}; supply a complete backbone '
                'or supported pseudo-beta coordinates'
            )


def _validate_reference_stereochemistry(residue: AtomArray, template: AtomArray) -> None:
    """Reject a reference that contradicts any fully observed tetrahedral center."""
    observed = {str(name): i for i, name in enumerate(residue.atom_name)}
    for center in np.flatnonzero(np.isin(template.stereo, ("R", "S"))):
        if str(template.atom_name[center]) not in observed:
            continue
        neighbors, _ = template.bonds.get_bonds(int(center))
        retained = [int(i) for i in neighbors if template.element[i] not in ("H", "D")
                    and str(template.atom_name[i]) in observed]
        for group in itertools.combinations(retained, 3):
            indices = [int(center), *group]
            reference = template.coord[indices]
            actual = residue.coord[[observed[str(template.atom_name[i])] for i in indices]]
            if not np.isfinite(actual).all() or not np.isfinite(reference).all():
                continue
            expected_volume = float(np.linalg.det(reference[1:] - reference[0]))
            actual_volume = float(np.linalg.det(actual[1:] - actual[0]))
            if abs(expected_volume) < .05 or abs(actual_volume) < .05 or expected_volume * actual_volume < 0:
                raise ValueError("Observed local stereochemistry conflicts with the reference geometry")


def _complete_reference_geometry(residue: AtomArray, template: AtomArray) -> AtomArray:
    """Fill missing local tetrahedral geometry from a compatible authored CCD."""
    observed = {str(name): i for i, name in enumerate(residue.atom_name)}
    names = {str(name): i for i, name in enumerate(template.atom_name)}
    finite = np.isfinite(residue.coord).all(axis=1)
    if finite.all() or not np.isfinite(template.coord).all():
        return residue
    needed = False
    for center in np.flatnonzero(np.isin(template.stereo, ("R", "S"))):
        if str(template.atom_name[center]) not in observed:
            continue
        neighbors, _ = template.bonds.get_bonds(int(center))
        retained = [int(i) for i in neighbors if template.element[i] not in ("H", "D")
                    and str(template.atom_name[i]) in observed]
        local = [int(center), *retained]
        needed |= not finite[[observed[str(template.atom_name[i])] for i in local]].all()
    if not needed:
        return residue
    # Missing alkene geometry remains unsupported; a tetrahedral fit cannot specify E/Z.
    for left, right, order in template.bonds.as_array():
        if order != 2:
            continue
        if all(any(i != other and template.element[i] not in ("H", "D")
                   for i in template.bonds.get_bonds(int(center))[0])
               for center, other in ((left, right), (right, left))):
            return residue
    reference = template.coord[[names[str(name)] for name in residue.atom_name]]
    if finite.any():
        if finite.sum() < 3 or np.linalg.matrix_rank(residue.coord[finite] - residue.coord[finite].mean(0)) < 2:
            return residue
        reference = struc.superimpose(residue.coord[finite], reference[finite]).apply(reference)
    completed = residue.copy()
    completed.coord[~finite] = reference[~finite]
    _validate_reference_stereochemistry(completed, template)
    return completed


def _reference_graph(atoms: AtomArray) -> str:
    """Named heavy-atom chemistry, independent of coordinates and atom order."""
    atoms = atoms[~np.isin(atoms.element, ("H", "D", "T"))]
    if atoms.bonds is None:
        atoms.bonds = struc.BondList(len(atoms))
    return hash_atom_array(
        atoms, annotations=("element", "atom_name", "charge"),
        bond_order=True, cast_aromatic_bonds_to_same_type=True,
    )


def _alias_reference_ccd(
    residue: AtomArray,
    template: AtomArray,
    external_bonds: Mapping[tuple[str, int, str], int],
    *,
    authored_reference: bool = False,
    authored_charges: Mapping[tuple[str, int, str, str], int | None] | None = None,
) -> CIFBlock:
    """Retain CCD stereochemical context and cap cut reference-fragment bonds."""
    if "stereo" not in template.get_annotation_categories():
        # Optional CCD labels may be absent; use validated reference geometry.
        stereo = component_stereochemistry(template) or {}
        template = template.copy()
        template.set_annotation("stereo", np.array([stereo.get(("atom", str(name)), "N") for name in template.atom_name]))
    names = {str(name): i for i, name in enumerate(template.atom_name)}
    unchanged = authored_reference and _reference_graph(residue) == _reference_graph(
        template[np.isin(template.atom_name, residue.atom_name)])
    if np.isfinite(template.coord).all() and (str(template.res_name[0]) in STANDARD_AA or unchanged):
        # Retained named chemistry uses its validated reference. Reaction caps
        # are still rebuilt below; unconditioned atom sites cannot invert it.
        residue = residue.copy()
        residue.coord = template.coord[[names[str(name)] for name in residue.atom_name]].copy()
    elif authored_reference:
        residue = _complete_reference_geometry(residue, template)
    context: dict[int, int] = {}
    for name in residue.atom_name:
        index = names[str(name)]
        key = (str(residue.chain_id[0]), int(residue.res_id[0]), str(name))
        if not external_bonds.get(key) or template.stereo[index] not in ("R", "S"):
            continue
        neighbors, _ = template.bonds.get_bonds(index)
        todo = list(neighbors)
        while todo:
            neighbor = int(todo.pop())
            if (neighbor in context or template.atom_name[neighbor] in residue.atom_name
                    or template.element[neighbor] in ("H", "D")
                    or not template.is_leaving_atom[neighbor]):
                continue
            context[neighbor] = index
            todo.extend(template.bonds.get_bonds(neighbor)[0])
    if context:
        # Replacing a sugar's leaving O1 with H erases anomeric C1 stereo.
        # Native declared-bond handling removes these atoms from prediction layouts.
        extra = template[sorted(context)].copy()
        observed = {str(name): i for i, name in enumerate(residue.atom_name)}
        for center in set(context.values()):
            neighbors, _ = template.bonds.get_bonds(center)
            anchors = [center, *[int(i) for i in neighbors if str(template.atom_name[i]) in observed]]
            fixed = residue.coord[[observed[str(template.atom_name[i])] for i in anchors]]
            if len(anchors) < 3 or not np.isfinite(fixed).all():
                raise ValueError("Missing local geometry for a stereogenic reference attachment")
            transform = struc.superimpose(fixed, template.coord[anchors])
            selected = np.array([context[i] == center for i in sorted(context)])
            extra.coord[selected] = transform.apply(extra.coord[selected])
        extra.chain_id[:] = residue.chain_id[0]
        extra.res_id[:] = residue.res_id[0]
        extra.res_name[:] = residue.res_name[0]
        residue = struc.concatenate([as_atom_array(residue, suppress_loss_warnings=True), extra])
        indices = {str(name): i for i, name in enumerate(residue.atom_name)}
        for left, right, order in template.bonds.as_array():
            left_name, right_name = str(template.atom_name[left]), str(template.atom_name[right])
            if ((int(left) in context or int(right) in context)
                    and left_name in indices and right_name in indices):
                residue.bonds.add_bond(indices[left_name], indices[right_name], int(order))
    mol = atom_array_to_rdkit_with_dative(residue, hydrogen_policy="keep", set_coord=True)
    for atom in mol.GetAtoms():
        name = atom.GetProp("atom_name")
        matches = np.flatnonzero(template.atom_name == name)
        if len(matches) != 1:
            raise ValueError(f"Ambiguous reference atom {template.res_name[0]}:{name}")
        neighbors, orders = template.bonds.get_bonds(int(matches[0]))
        caps = ~np.isin(template.atom_name[neighbors], residue.atom_name)
        if np.any(~np.isin(orders[caps], (1, 2, 3))):
            raise ValueError(f"Cannot cap cut aromatic reference bonds at {name}")
        hydrogens = int(orders[caps].sum())
        key = (str(residue.chain_id[0]), int(residue.res_id[0]), name)
        source_key = (str(chain_identifier(residue)[0]), int(residue.res_id[0]), str(residue.ins_code[0]), name)
        if (authored_charges is not None and source_key in authored_charges
                and authored_charges[source_key] is None and not external_bonds.get(key)):
            # An unspecified atom-site charge is not an authored neutral atom.
            # Only unreacted atoms inherit the already validated named reference.
            atom.SetFormalCharge(int(template.charge[int(matches[0])]))
        if (atom.GetSymbol() == "N" and atom.GetFormalCharge() == 0 and external_bonds.get(key)
                and all(bond.GetBondType() == Chem.BondType.SINGLE for bond in atom.GetBonds())):
            # A reacted neutral amine cannot inherit the protonated parent's valence.
            hydrogens = min(hydrogens, max(0, 3 - atom.GetDegree()))
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(hydrogens)
    Chem.SanitizeMol(mol)
    capped = False
    for atom in mol.GetAtoms():
        key = (str(residue.chain_id[0]), int(residue.res_id[0]), atom.GetProp("atom_name"))
        count = min(atom.GetNumRadicalElectrons(), external_bonds.get(key, 0))
        if count:
            # Authored reaction products may already omit displaced CCD atoms/Hs.
            # Restore only the valence exposed by cutting a declared covalent bond.
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() + count)
            atom.SetNumRadicalElectrons(atom.GetNumRadicalElectrons() - count)
            capped = True
    if capped:
        Chem.SanitizeMol(mol)
    coords = mol.GetConformer().GetPositions()
    for stereo in Chem.FindPotentialStereo(mol):
        if stereo.type == Chem.StereoType.Atom_Tetrahedral:
            centers = [stereo.centeredOn]
        elif stereo.type == Chem.StereoType.Bond_Double:
            bond = mol.GetBondWithIdx(stereo.centeredOn)
            centers = [bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()]
        else:
            continue
        local = set(centers)
        for index in centers:
            local.update(a.GetIdx() for a in mol.GetAtomWithIdx(index).GetNeighbors() if a.GetAtomicNum() > 1)
        if not np.isfinite(coords[sorted(local)]).all():
            names = ":".join(mol.GetAtomWithIdx(i).GetProp("atom_name") for i in centers)
            raise ValueError(
                "Unresolved local coordinates cannot specify reference stereochemistry "
                f"for {template.res_name[0]}:{names}"
            )
    Chem.AssignStereochemistryFrom3D(mol)
    # H coordinates retain tetrahedral orientation when the CCD is read again.
    mol = Chem.AddHs(mol, addCoords=True)
    ccd = rdkit_utils.mol_to_ccd_cif(mol, str(residue.res_name[0]))
    reference = CIFFile.deserialize(ccd.to_string()).block
    # RDKit may choose the other Kekulé form; retain authored aromatic orders
    # only on the same named edges that are still aromatic in the reference.
    authored = {
        tuple(sorted(residue.atom_name[[i, j]])): PDBX_BOND_TYPE_TO_ORDER[order].upper()
        for i, j, order in residue.bonds.as_array()
        if order in (struc.BondType.AROMATIC_SINGLE, struc.BondType.AROMATIC_DOUBLE)
    }
    if authored:
        bonds = reference["chem_comp_bond"]
        left_names = bonds["atom_id_1"].as_array(str)
        right_names = bonds["atom_id_2"].as_array(str)
        aromatics = bonds["pdbx_aromatic_flag"].as_array(str)
        orders = list(bonds["value_order"].as_array(str))
        matched = [
            (index, authored[edge])
            for index, aromatic in enumerate(aromatics)
            if aromatic == "Y" and (edge := tuple(sorted((left_names[index], right_names[index])))) in authored
        ]
        # Retain authored Kekulé orders whenever the rewritten CCD still parses
        # cleanly through the production RDKit reader; roll back otherwise.
        if matched:
            candidate_orders = list(orders)
            for index, value in matched:
                candidate_orders[index] = value
            previous_orders = bonds["value_order"]
            bonds["value_order"] = candidate_orders
            try:
                rdkit_utils.mol_from_ccd_cif(
                    cif_dict.from_string(CIFFile({str(residue.res_name[0]): reference}).serialize()),
                )
            except Exception:
                bonds["value_order"] = previous_orders
    if context:
        flags = dict(zip(template.atom_name, template.is_leaving_atom, strict=True))
        reference["chem_comp_atom"]["pdbx_leaving_atom_flag"] = [
            "Y" if flags.get(name, False) else "N"
            for name in reference["chem_comp_atom"]["atom_id"].as_array(str)
        ]
    return reference


def _preserve_authored_stereo(block: CIFBlock, source: CIFBlock, component: str) -> None:
    """Retain literal stereo only for a complete, unchanged named reference."""
    categories = ("chem_comp_atom", "chem_comp_bond")
    if not any(category in source and "pdbx_stereo_config" in source[category]
               for category in categories):
        return

    def rows(table, category):
        if table is None:
            return {}
        atom = category == "chem_comp_atom"
        identities = ("atom_id",) if atom else ("atom_id_1", "atom_id_2")
        fields = (("type_symbol", "charge", "pdbx_aromatic_flag", "pdbx_leaving_atom_flag",
                   "pdbx_model_Cartn_x_ideal", "pdbx_model_Cartn_y_ideal", "pdbx_model_Cartn_z_ideal")
                  if atom else ("value_order", "pdbx_aromatic_flag"))
        if any(field not in table for field in ("comp_id", *identities, *fields)):
            return None
        columns = {key: column.as_array(str) for key, column in table.items()}
        result = {}
        for index, code in enumerate(columns["comp_id"]):
            if code != component:
                continue
            key = tuple(sorted(columns[field][index] for field in identities))
            if key in result:
                raise ValueError(f"Duplicate {category} identity for {component}:{key}")
            values = [columns[field][index] for field in fields]
            if any(value in ("", "?", ".") for value in (*key, *values)):
                return None
            if atom:
                try:
                    values[1] = int(values[1])
                    values[4:] = [float(value) for value in values[4:]]
                except ValueError:
                    return None
                if not np.isfinite(values[4:]).all():
                    return None
            result[key] = (tuple(values), index)
        return result

    def dropped():
        logging.warning(
            "Cannot retain authored stereo columns for %s: the complete named "
            "reference is missing, changed, or incompatible with generated labels", component)

    pending = []
    atom_count = 0
    for category in categories:
        original, generated = source.get(category), block.get(category)
        before, after = rows(original, category), rows(generated, category)
        if before is None or after is None or before.keys() != after.keys():
            return dropped()
        if category == "chem_comp_atom" and not before:
            return dropped()
        if category == "chem_comp_atom":
            atom_count = len(before)
        elif atom_count > 1 and not before:
            return dropped()
        if any(before[key][0] != after[key][0] for key in before):
            return dropped()
        if original is not None and "pdbx_stereo_config" in original:
            values = original["pdbx_stereo_config"].as_array(str)
            # Generated blocks contain just this component; do not fill other rows.
            if generated is None or len(after) != generated.row_count:
                return dropped()
            labels = [values[before[key][1]] for key in after]
            if "pdbx_stereo_config" in generated and list(
                    generated["pdbx_stereo_config"].as_array(str)) != labels:
                return dropped()
            pending.append((generated, labels))
    for table, labels in pending:
        table["pdbx_stereo_config"] = labels


def _build_user_ccd_string(
    atom_array: AtomArray, alias_parents: Mapping[str, str] | None = None,
    source_chem_comp: CIFCategory | None = None,
    *, authored_charges: Mapping[tuple[str, int, str, str], int | None] | None = None,
    source_ccd: CIFBlock | None = None,
) -> str | None:
    """Build explicit CCD entries for nonstandard residues and model aliases.

    Each component code must denote the same chemistry throughout the input.
    """
    ensure_annotations(
        atom_array, "is_standard_aa", "is_standard_dna", "is_standard_rna"
    )
    nonstandard_mask = ~(
        atom_array.is_standard_aa
        | atom_array.is_standard_dna
        | atom_array.is_standard_rna
    )
    if not np.any(nonstandard_mask):
        return None

    user_ccd_arrays: dict[str, AtomArray] = {}
    for res_array in residue_iter(atom_array[nonstandard_mask]):
        res_name = res_array.res_name[0]
        user_ccd_arrays.setdefault(res_name, res_array)

    registry = getattr(atom_array, "_custom_ccd_registry", {})
    references = dict(alias_parents or {})
    for name in user_ccd_arrays.keys() & registry.keys():
        if not np.isfinite(registry[name].coord).all():
            # Unaliased reaction products also need local stereo when their
            # supplied CCD has no usable reference geometry.
            references.setdefault(name, name)
    external_bonds: dict[tuple[str, int, str], int] = {}
    reacted_aliases: set[str] = set()
    stereo_excluded = set(references)
    if (references or source_ccd is not None) and atom_array.bonds is not None:
        positions = get_all_residue_positions(atom_array)
        for left, right, order in atom_array.bonds.as_array():
            if positions[left] == positions[right]:
                continue
            # External bonds change a component's chemical context, including
            # coordination. Never attach an isolated reference's declarations.
            stereo_excluded.update(map(str, atom_array.res_name[[left, right]]))
            if order != struc.BondType.COORDINATION:
                reacted_aliases.update(map(str, atom_array.res_name[[left, right]]))
            if order not in (1, 2, 3):
                continue
            for index in (left, right):
                key = (str(atom_array.chain_id[index]), int(atom_array.res_id[index]), str(atom_array.atom_name[index]))
                external_bonds[key] = external_bonds.get(key, 0) + int(order)

    config = CIFWriteConfig(
        include_entity_categories=True,
        id="user_ccd_entry",
        date="?", time="?",  # Generated inputs have no writer-clock provenance.
    )
    user_ccd_cif_blocks = {
        name: CIFFile.deserialize(atom_array_to_file(arr, config=config)).block
        for name, arr in user_ccd_arrays.items()
    }
    # AtomWorks serializes the reference graph but omits one_letter_code.
    # Protenix/OpenDDE read that field, so replacing a known CCD with this
    # generated block otherwise turns e.g. SEP/TPO into UNK. Keep an authored
    # value (including explicit unknowns); only recover a bundled value for an
    # unchanged named reference graph, never for a custom shadow or alias.
    authored_letters = {}
    if source_chem_comp is not None and "one_letter_code" in source_chem_comp:
        authored_letters = dict(zip(source_chem_comp["id"].as_array(str),
                                    source_chem_comp["one_letter_code"].as_array(str), strict=True))
    bundled_ccd = decoded_ccd.get_ccd()
    for name, block in user_ccd_cif_blocks.items():
        if name in authored_letters:
            block["chem_comp"]["one_letter_code"] = [authored_letters[name]]
            continue
        entry = bundled_ccd.get(name)
        if entry is None or "_chem_comp.one_letter_code" not in entry:
            continue
        if name in registry:
            supplied = registry[name]
            bundled = atom_array_from_bundled_ccd_code(name)
            if _reference_graph(supplied) != _reference_graph(bundled):
                continue
        block["chem_comp"]["one_letter_code"] = list(entry["_chem_comp.one_letter_code"])
    with custom_ccd_residues(registry):
        available = get_available_ccd_codes()
        for alias, parent in references.items():
            if alias not in user_ccd_arrays or parent not in available:
                continue
            template = atom_array_from_ccd_code(parent)
            residue = user_ccd_arrays[alias]
            authored = registry.get(parent)
            if (authored is not None
                    and (alias not in reacted_aliases or not np.isin(authored.element, ("H", "D", "T")).any())
                    and np.isfinite(authored.coord).all()
                    and (_reference_graph(residue) == _reference_graph(authored)
                         or _reference_graph(residue) == _reference_graph(_retype_metal_bonds_to_coordination(authored.copy())))):
                # An unchanged alias retains the authored reference, independent
                # of unconditioned atom-site geometry. Check every alias instance
                # for reaction bonds: only H-free references need no new caps.
                # Parsing retypes metal bonds; retain the authored reference's
                # valence/aromaticity rather than rebuilding it from dative edges.
                reference = CIFFile.deserialize(atom_array_to_file(
                    residue, config=dataclasses.replace(config, ccd_entries={alias: authored}),
                )).block
            else:
                # A heavy-only authored component does not authorize inferred Hs.
                if not np.isin(template.element, ("H", "D")).any():
                    continue
                reference = _alias_reference_ccd(
                    residue, template, external_bonds, authored_reference=parent in registry,
                    authored_charges=authored_charges,
                )
            original_atoms = user_ccd_cif_blocks[alias]["chem_comp_atom"]
            reference_atoms = reference["chem_comp_atom"]
            names = reference_atoms["atom_id"].as_array(str)
            for field, column in original_atoms.items():
                if field not in reference_atoms:
                    values = dict(zip(
                        original_atoms["atom_id"].as_array(str),
                        column.as_array(str), strict=True,
                    ))
                    reference_atoms[field] = [values.get(name, "?") for name in names]
            for category in ("chem_comp_atom", "chem_comp_bond"):
                if category in reference:
                    user_ccd_cif_blocks[alias][category] = reference[category]

    for name, block in user_ccd_cif_blocks.items():
        parent = references.get(name, name)
        source = registry.get(parent)
        if source is not None and source.bonds is not None and len(source.bonds.as_array()):
            generated = build_ccd_entries_from_cif_block(block, on_mismatch="ignore")[name]
            # CIP labels are comparable only when the named heavy-atom graph
            # is unchanged; reaction/capping changes need their own policy.
            if _reference_graph(source) == _reference_graph(generated):
                expected = component_stereochemistry(source)
                if expected:
                    encoded = rdkit_utils.mol_from_ccd_cif(
                        cif_dict.from_string(CIFFile({name: block}).serialize()))
                    by_name = {atom.GetProp("atom_name"): atom for atom in encoded.GetAtoms()}
                    atom_labels, bond_labels = cip_labels(encoded)
                    for key, value in expected.items():
                        if key[0] == "atom":
                            actual = atom_labels.get(by_name[key[1]].GetIdx())
                        else:
                            bond = encoded.GetBondBetweenAtoms(by_name[key[1]].GetIdx(), by_name[key[2]].GetIdx())
                            actual = bond_labels.get(bond.GetIdx())
                        if actual != value:
                            raise ValueError(
                                f"Cannot preserve authored CCD stereochemistry for {parent}:{key[1:]} "
                                "in the generated reference; supply a complete representable CCD definition"
                            )
        if source_ccd is not None and name not in stereo_excluded:
            _preserve_authored_stereo(block, source_ccd, name)
        if "chem_comp_bond" not in block:
            continue
        bonds = block["chem_comp_bond"]
        names = np.sort(np.column_stack([bonds[f"atom_id_{i}"].as_array(str) for i in (1, 2)]), axis=1)
        order = np.lexsort((names[:, 1], names[:, 0]))
        block["chem_comp_bond"] = CIFCategory({key: column.as_array()[order] for key, column in bonds.items()})

    return CIFFile(user_ccd_cif_blocks).serialize()


def _validate_openbind_polymer_atoms(atoms: AtomArray, ccd: chemical_components.Ccd) -> None:
    """Reject requested atoms removed by the OpenFold3/OpenBind polymer policy."""
    ensure_annotations(atoms, "is_protein", "is_nucleic_acid")
    standard = {*residue_names.PROTEIN_TYPES_WITH_UNKNOWN, *residue_names.NUCLEIC_TYPES_WITH_2_UNKS}
    for residue in residue_iter(atoms[atoms.is_protein | atoms.is_nucleic_acid]):
        code = str(residue.res_name[0])
        leaving = {"OXT"} if residue.is_protein[0] else {"OP3", "O3P"}
        if code not in standard:
            entry = ccd.get(code) or {}
            leaving = {name for name, flag, element in zip(
                entry.get("_chem_comp_atom.atom_id", ()),
                entry.get("_chem_comp_atom.pdbx_leaving_atom_flag", ()),
                entry.get("_chem_comp_atom.type_symbol", ()), strict=True,
            ) if flag == "Y" and element != "H"} or leaving
        # The output contract already permits the native terminal peptide OXT omission.
        missing = leaving & set(residue.atom_name)
        if residue.is_protein[0] and "OXT" in missing:
            terminal = atoms[np.flatnonzero(atoms.chain_id == residue.chain_id[0])[-1]]
            if (residue.res_id[0] == terminal.res_id
                    and residue.ins_code[0] == terminal.ins_code):
                missing.discard("OXT")
        if missing:
            raise ValueError(
                f"OpenFold3/OpenBind cannot retain requested polymer atoms {sorted(missing)} "
                f"in {code} at chain {residue.chain_id[0]} residue {residue.res_id[0]}"
            )


def _model_residue_numbering(atoms: AtomArray, fold_input: folding_input.Input) -> dict[str, tuple[int, ...]] | None:
    """Collapse authored gaps only across explicit single backbone bonds."""
    bonds = set()
    if atoms.bonds is not None:
        for left, right, order in atoms.bonds.as_array():
            if order == struc.BondType.SINGLE:
                bonds.add(frozenset(
                    (
                        str(atoms.chain_id[i]),
                        int(atoms.res_id[i]),
                        _normalize_ins_code(atoms.ins_code[i]),
                        str(atoms.atom_name[i]),
                    )
                    for i in (left, right)
                ))
    result = {}
    for chain in fold_input.chains:
        numbers = (fold_input.residue_numbering or {}).get(chain.id)
        if not numbers:
            continue
        chain_atoms = atoms[atoms.chain_id == chain.id]
        starts = struc.get_residue_starts(chain_atoms)
        residue_keys = [
            (int(chain_atoms.res_id[start]), _normalize_ins_code(chain_atoms.ins_code[start]))
            for start in starts
        ]
        if len(residue_keys) != len(numbers) or any(
            res_id != int(num) for (res_id, _), num in zip(residue_keys, numbers, strict=True)
        ):
            residue_keys = [(int(num), "") for num in numbers]
        tail, head = ('C', 'N') if isinstance(chain, folding_input.ProteinChain) else ("O3'", 'P')
        positions = [1]
        for (left, left_ins), (right, right_ins) in zip(residue_keys, residue_keys[1:]):
            linked = frozenset((
                (chain.id, left, left_ins, tail),
                (chain.id, right, right_ins, head),
            )) in bonds
            positions.append(positions[-1] + (1 if linked else max(1, right - left)))
        result[chain.id] = tuple(positions)
    return result or None


def _af2_implicit_peptide_bonds(atoms: AtomArray, fold_input: folding_input.Input) -> folding_input.Input:
    """Omit only the ordinary peptide links already implicit in AF2's sequence.

    Author labels need not be consecutive. Adjacency is sequence order, and the
    source must actually contain a SINGLE C--N bond. Cycles, disulfides, missing
    links and other bond orders must never be mistaken for ordinary peptides.
    """
    implicit = set()
    positions = get_all_residue_positions(atoms)
    if atoms.bonds is not None:
        for i, j, order in atoms.bonds.as_array():
            left, right = i, j
            if folding_input.is_implicit_peptide_bond(
                (str(atoms.chain_id[left]), int(positions[left]), str(atoms.atom_name[left])),
                (str(atoms.chain_id[right]), int(positions[right]), str(atoms.atom_name[right])),
                single=order == struc.BondType.SINGLE,
                standard=atoms.res_name[left] in STANDARD_AA and atoms.res_name[right] in STANDARD_AA,
            ):
                implicit.add(frozenset((str(atoms.chain_id[k]), int(atoms.res_id[k]), str(atoms.atom_name[k]))
                                      for k in (left, right)))
    bonds = fold_input.bonded_atom_pairs or ()
    keep = [i for i, pair in enumerate(bonds) if frozenset(pair) not in implicit]
    return dataclasses.replace(
        fold_input, bonded_atom_pairs=tuple(bonds[i] for i in keep),
        bonded_atom_types=(tuple(fold_input.bonded_atom_types[i] for i in keep)
                           if fold_input.bonded_atom_types is not None else None),
        bonded_atom_orders=(tuple(fold_input.bonded_atom_orders[i] for i in keep)
                            if fold_input.bonded_atom_orders is not None else None),
    )


def _validate_residue_pair_bonds(atoms: AtomArray, model: str) -> None:
    """Refuse distinct atom links that collapse onto an already declared token bond."""
    if model not in ('boltz2', 'chai1', 'bioemu2') or atoms.bonds is None:
        return
    ensure_annotations(atoms, 'is_protein')
    one_token = atoms.is_protein & np.isin(atoms.res_name, list(STANDARD_AA))
    positions = get_all_residue_positions(atoms)
    seen = set()
    for left, right, _ in atoms.bonds.as_array():
        if positions[left] == positions[right] or not (one_token[left] and one_token[right]):
            continue
        pair = tuple(sorted((int(positions[left]), int(positions[right]))))
        if pair in seen:
            labels = sorted(f'{atoms.chain_id[i]}:{atoms.res_id[i]}' for i in (left, right))
            raise ValueError(
                f'{model} cannot represent multiple atom links between residue pair '
                f'{labels[0]} and {labels[1]}: they collapse onto one token bond'
            )
        seen.add(pair)


def write_annotated_cif(
    atoms: AtomArray,
    path: str | Path,
    *,
    user_ccd: str | None = None,
    msa_paths_by_chain_id: Mapping[str, str | Path] | None = None,
    template_hits_by_chain_id: Mapping[str, str | Path] | None = None,
    folding_controls: Mapping | None = None,
    extra_categories: Mapping | None = None,
) -> None:
    """Publish atom sites, actual links, reference CCDs and resolved file paths.

    Reference-only CCD atoms are retained without becoming observed atom sites.
    Relative reference paths are resolved from the caller's working directory.
    Coordinate-group normalization is performed by ``annotated_cif_to_input``.
    """
    path = Path(path)
    extra = dict(extra_categories or {})
    if folding_controls is not None:
        if input_controls.CATEGORY in extra:
            raise ValueError('folding_input specified both in controls and extra_categories')
        extra[input_controls.CATEGORY] = input_controls.category(folding_controls)
    if 'struct_conn' in extra:
        raise ValueError('struct_conn is derived from the actual atom-array bonds')
    extra.update(explicit_bond_categories(atoms))
    for category, refs in (
        ('msa_paths_by_chain_id', msa_paths_by_chain_id),
        ('template_hits_by_chain_id', template_hits_by_chain_id),
    ):
        if refs is None:
            continue
        if missing := refs.keys() - set(atoms.chain_id):
            raise ValueError(f'{category} refers to absent chains: {sorted(missing)}')
        paths = {chain: str(Path(ref).resolve()) for chain, ref in refs.items()}
        for ref in paths.values():
            if not Path(ref).is_file():
                raise ValueError(f'{category} needs a readable file: {ref}')
        extra[category] = paths
    if user_ccd is None:
        user_ccd = _build_user_ccd_string(atoms)
    options = dict(id='prepared_input', include_entity_categories=True)
    if not user_ccd:
        atom_array_to_file(atoms, path, config=CIFWriteConfig(**options, extra_categories=extra))
        return
    cif = CIFFile.deserialize(atom_array_to_file(
        atoms, config=CIFWriteConfig(**options, extra_categories=extra)))
    original = cif.block
    references = CIFFile.deserialize(user_ccd)
    for category, id_field in (('chem_comp', 'id'), ('chem_comp_atom', 'comp_id'),
                               ('chem_comp_bond', 'comp_id')):
        parts = [block[category] for block in references.values() if category in block]
        if not parts:
            continue
        replaced = set(np.concatenate([part[id_field].as_array(str) for part in parts]))
        if category in original:
            prior = original[category]
            keep = ~np.isin(prior[id_field].as_array(str), list(replaced))
            if keep.any():
                parts.insert(0, CIFCategory({key: value.as_array(str)[keep] for key, value in prior.items()}))
        fields = list(dict.fromkeys(key for part in parts for key in part))
        original[category] = CIFCategory({
            key: np.concatenate([part[key].as_array(str) if key in part
                                 else np.full(part.row_count, '?') for part in parts])
            for key in fields
        })
    # AtomWorks derives these reserved categories from atom sites, so merge the
    # model's reference-only atoms after that export rather than as extra fields.
    with open_compressed(path, 'wt') as handle:
        cif.write(handle)


def write_fold_input_cif(fold_input: folding_input.Input, path: str | Path) -> None:
    """Write a full JSON request in a CIF container without fabricated atom sites.

    This mode retains JSON chemistry and search semantics. Use
    ``write_annotated_cif`` for an atom-bearing structural input instead.
    """
    if fold_input.bonds_are_topology or fold_input.residue_numbering:
        raise ValueError('Use write_annotated_cif to retain structural provenance and authored numbering')
    cif = CIFFile({'folding_request': CIFBlock({input_controls.CATEGORY: CIFCategory(
        input_controls.category(json.loads(fold_input.to_json()), mode='json'))})})
    with open_compressed(Path(path), 'wt') as handle:
        cif.write(handle)


def _template_targets(atoms: AtomArray, block: CIFBlock) -> np.ndarray:
    """Normalize canonical absolute/internal coordinate categories for templates."""
    def values(name, width, default, dtype):
        result = np.full((len(atoms), width) if width > 1 else len(atoms), default, dtype=dtype)
        category = block.get(name)
        if category is None:
            return result
        indices = category['idx0'].as_array(int, masked_value=-1)
        if (block['atom_site'].row_count != len(atoms) or (indices < 0).any()
                or (indices >= len(atoms)).any() or len(np.unique(indices)) != len(indices)):
            raise ValueError('Ambiguous atom indices in coordinate annotation')
        result[indices] = (np.column_stack([
            category[f'val{i}'].as_array(dtype, masked_value=np.nan) for i in range(width)])
                           if width > 1 else category['val'].as_array(dtype, masked_value=-2))
        return result

    targets = values('condition_coordinate_1_atom', 3, np.nan, float)
    absolute = np.isfinite(targets).all(axis=1)
    if not np.all(absolute | np.isnan(targets).all(axis=1)):
        raise ValueError('Partially defined coordinate annotation')
    groups = values('condition_CoordinateGroup_1_atom', 1, -1, int)
    if 'condition_CoordinateGroup_1_atom' not in block:
        groups[absolute] = 0
    if (groups < -1).any() or not np.array_equal(groups == 0, absolute):
        raise ValueError('Coordinate group 0 must match absolute coordinate targets')
    saved = values('condition_InternalCoordinate_1_atom', 3, np.nan, float)
    if not np.isnan(saved[groups <= 0]).all():
        raise ValueError('Internal coordinate targets exist outside internal groups')
    for group in np.unique(groups[groups > 0]):
        members = groups == group
        xyz = saved[members]
        if np.isnan(xyz).all():
            xyz = atoms.coord[members]
        if not np.isfinite(xyz).all():
            raise ValueError(f'Coordinate group {group} has incomplete targets')
        targets[members] = xyz
    selected = np.isfinite(targets).all(axis=1)
    for chain in np.unique(atoms.chain_id[selected]):
        if len(np.unique(groups[selected & (atoms.chain_id == chain)])) > 1:
            raise ValueError(f'Chain {chain} has multiple independent coordinate frames')
    return targets


def _drop_waters(atoms: AtomArray) -> AtomArray:
    """A structure given as input folds without its waters, as AF3's from_mmcif (include_water=False)."""
    water = np.isin(atoms.res_name, residue_names.WATER_TYPES)
    if not water.any():
        return atoms
    count = struc.get_residue_count(atoms[water])
    logging.warning("dropped %d water%s, as AlphaFold 3 does", count, "" if count == 1 else "s")
    registry = getattr(atoms, "_custom_ccd_registry", None)
    atoms = atoms[~water]
    if registry is not None:
        atoms._custom_ccd_registry = registry
    return atoms


def annotated_cif_to_input(
    path: str | Path,
    *,
    name: str | None = None,
    rng_seeds: Sequence[int] | None = None,
    model: str = "alphafold3",
    prepared_path: str | Path | None = None,
    max_template_date: date = date(2021, 9, 30),
    pdb_mirror_path: str | Path | None = None,
) -> folding_input.Input:
    """Read one materialized assembly and its per-chain MSA paths.

    Coordinate annotations are soft protein templates, not hard constraints.
    ``prepared_path`` optionally records the model's residue aliases for mapping
    its predictions back to the original atoms. It does not change coordinates.
    ``max_template_date`` limits supplied search hits by their PDB release date.
    """
    spec = model_registry.get(model)
    model = spec.name
    of3_polymer_policy = spec.atomize_nonbackbone_bonds
    path = Path(path)
    raw = read_any(path)
    raw_block = getattr(raw, 'block', None)
    mode, controls = input_controls.read(raw_block) if raw_block is not None else (None, None)
    if mode == 'json':
        if set(raw_block) != {input_controls.CATEGORY}:
            raise ValueError('JSON-mode CIF must contain only folding_input; atom sites and structural annotations are ambiguous')
        result = folding_input.Input.from_json(json.dumps(controls), json_path=path)
        result = dataclasses.replace(result, name=name if name is not None else result.name,
                                     rng_seeds=rng_seeds if rng_seeds is not None else result.rng_seeds)
        if prepared_path is not None:
            Path(prepared_path).parent.mkdir(parents=True, exist_ok=True)
            write_fold_input_cif(result, prepared_path)
        return result
    if raw_block is not None and 'atom_site' not in raw_block:
        raise ValueError('A sequence-only CIF requires folding_input mode=json')
    parsed = read_annotated_structure(path, raw=raw)
    atoms = parsed.atom_array
    authored_charges = None if parsed.authored_charges is None else {
        (str(chain), int(res_id), str(ins_code), str(atom)): charge
        for chain, res_id, ins_code, atom, charge in zip(
            chain_identifier(atoms), atoms.res_id, atoms.ins_code, atoms.atom_name,
            parsed.authored_charges, strict=True,
        )
    }
    block = parsed.cif_block
    if block is None:
        raise ValueError('annotated_cif_to_input requires CIF; use write_annotated_cif for a parsed PDB')
    if "template_hits_by_chain_id" in block and not spec.supports_templates:
        raise ValueError(f"{model} does not accept template search hits through this adapter")
    saved_aliases = {}
    if "folding_residue_aliases" in block:
        aliases = block["folding_residue_aliases"]
        if set(aliases) != {"model", "comp_id", "parent_comp_id"}:
            raise ValueError("folding_residue_aliases requires model, comp_id and parent_comp_id")
        if set(aliases["model"].as_array(str)) != {model}:
            raise ValueError("Prepared residue aliases belong to another model; use the original input")
        saved_aliases = dict(zip(aliases["comp_id"].as_array(str),
                                 aliases["parent_comp_id"].as_array(str), strict=True))
        if (len(saved_aliases) != aliases.row_count
                or saved_aliases.keys() - set(atoms.res_name)
                or set(saved_aliases.values()) & (set(saved_aliases) | {"", ".", "?"})):
            raise ValueError("Ambiguous or absent folding residue alias")
    targets = _template_targets(atoms, block)
    for annotation in ('condition_CoordinateGroup_1_atom', 'condition_InternalCoordinate_1_atom'):
        if annotation in atoms.get_annotation_categories():
            atoms.del_annotation(annotation)
    atoms.set_annotation("condition_coordinate_1_atom", targets)
    atoms = _drop_waters(atoms)
    targets = atoms.condition_coordinate_1_atom
    selected = np.isfinite(targets).all(axis=1)
    if selected.any() and not spec.supports_templates:
        raise ValueError(f"{model} has no encoder for a coordinate template")
    selected = _template_atom_mask(
        atoms, selected, atomized_centers=spec.featurise.get('template_atomized_centers', False))
    targets[~selected] = np.nan
    atoms.set_annotation('condition_coordinate_1_atom', targets)
    if spec.bond_policy == 'single':
        if atoms.bonds is not None:
            left, right, order = atoms.bonds.as_array().T
            positions = get_all_residue_positions(atoms)
            if np.any((positions[left] != positions[right]) & ~np.isin(order, (struc.BondType.ANY, struc.BondType.SINGLE))):
                raise ValueError(f"{model} supports only single inter-residue bonds")
    if not spec.msa_chain_types and "msa_paths_by_chain_id" in block:
        raise ValueError(f"{model} has no encoder for supplied MSAs")
    msas = {}
    if "msa_paths_by_chain_id" in parsed.references:
        for chain, ref_path in parsed.references["msa_paths_by_chain_id"].items():
            if chain not in atoms.chain_id:
                raise ValueError(f"MSA refers to absent chain {chain}")
            msas[chain] = folding_input._read_file(path=ref_path, json_path=path)
    # Template chemistry belongs to the supplied structure. Model-only aliases
    # (e.g. a glycan-linked ASN) must not turn a standard template residue into UNK.
    resolved = np.isfinite(atoms.coord).all(axis=1)
    if not resolved.any():
        raise ValueError("The fully unresolved input has no atom sites for the CIF parser")
    # Query indices include unresolved residues; only selected atoms enter templates.
    template_atoms = atoms
    if saved_aliases:
        template_atoms = atoms.copy()
        template_atoms.res_name = np.array([saved_aliases.get(str(code), str(code)) for code in atoms.res_name])
    templates = _coordinate_templates(template_atoms, selected)
    _validate_coordinate_geometry(template_atoms, selected, model)
    if model == 'rosettafold3':
        _validate_rf3_standard_links(atoms)
    original_names = atoms.res_name
    atoms = _rename_residues_for_af3(atoms)
    atoms = _atomize_linked_residues(atoms, ligand_bonds=of3_polymer_policy)
    if of3_polymer_policy:
        _validate_openbind_nucleic_links(atoms)
    _validate_residue_pair_bonds(atoms, model)
    parents = {
        code: original
        for code, original in zip(atoms.res_name, original_names, strict=True)
        if code != original
    }
    user_ccd = _build_user_ccd_string(
        atoms, parents, block.get("chem_comp"), authored_charges=authored_charges,
        source_ccd=block)
    ccd_with_user = decoded_ccd.get_ccd(user_ccd=user_ccd)
    if of3_polymer_policy:
        _validate_openbind_polymer_atoms(atoms, ccd_with_user)
    atoms.set_annotation("occupancy", np.ones(len(atoms)))
    atoms.set_annotation("b_factor", np.zeros(len(atoms)))
    if "entity_id" in atoms.get_annotation_categories():
        atoms.del_annotation("entity_id")
    cif = CIFFile.deserialize(atom_array_to_file(
        atoms.copy(),
        config=CIFWriteConfig(
            id=name or path.stem, include_entity_categories=True,
            extra_categories=explicit_bond_categories(atoms),
        ),
    ))
    # Retain full polymer sequence metadata while omitting unobserved atom sites.
    sites = cif.block["atom_site"]
    chain_entities = dict(zip(
        sites["label_asym_id"].as_array(str), sites["label_entity_id"].as_array(str), strict=True,
    ))
    cif.block["struct_asym"] = CIFCategory({
        "id": list(chain_entities), "entity_id": list(chain_entities.values()),
    })
    polymer_entities = cif.block["entity_poly"]["entity_id"].as_array(str) if "entity_poly" in cif.block else []
    nonpoly = ~np.isin(sites["label_entity_id"].as_array(str), polymer_entities)
    if nonpoly.any():
        # Match native parsing's temporary scheme for single/multi-residue ligands,
        # using the full input to retain unobserved residues and author insertions.
        fields = ("label_asym_id", "label_comp_id", "auth_seq_id", "pdbx_PDB_ins_code", "auth_asym_id")
        records = list(dict.fromkeys(zip(*(sites[k].as_array(str)[nonpoly] for k in fields), strict=True)))
        cif.block["pdbx_nonpoly_scheme"] = CIFCategory(dict(zip(
            ("asym_id", "mon_id", "pdb_seq_num", "pdb_ins_code", "pdb_strand_id"),
            zip(*records, strict=True), strict=True,
        )))
    keep = resolved[sites["atom_array_index"].as_array(int)]
    cif.block["atom_site"] = CIFCategory({key: column.as_array()[keep] for key, column in sites.items()})
    requested_bonds = None
    coordination_bonds = ()
    bond_orders = {}
    if "struct_conn" in cif.block:
        # Retain chemical connection types and unresolved endpoints separately
        # from the native structure parser's observed-only bond representation.
        links = cif.block["struct_conn"]
        endpoints = [list(zip(
            map(str, links[f"ptnr{i}_label_asym_id"].as_array(str)),
            map(int, links[f"ptnr{i}_auth_seq_id"].as_array(int)),
            map(_normalize_ins_code, links[f"pdbx_ptnr{i}_PDB_ins_code"].as_array(str)),
            map(str, links[f"ptnr{i}_label_atom_id"].as_array(str)), strict=True,
        )) for i in (1, 2)]
        declared_bonds = tuple(zip(*endpoints, strict=True))
        bond_orders = {tuple(sorted(pair)): str(order).lower() for pair, order in zip(
            declared_bonds, links['pdbx_value_order'].as_array(str), strict=True,
        )}
        coordination_bonds = tuple(pair for pair, kind in zip(
            declared_bonds, links["conn_type_id"].as_array(str), strict=True,
        ) if kind == mmcif_names.METAL_COORDINATION)
        if not resolved.all():
            requested_bonds = declared_bonds
            del cif.block["struct_conn"]
    fold_input = folding_input.Input.from_mmcif(
        cif.serialize(), ccd=ccd_with_user,
        strict_polymer_types=True, fix_mse_residues=False,
    )
    unknown_nucleic = [chain.id for chain in (*fold_input.rna_chains, *fold_input.dna_chains)
                       if set(chain.to_ccd_sequence()) in ({"N"}, {"DN"})]
    if unknown_nucleic:
        raise ValueError(
            f"Entirely unknown nucleic sequence in chains {sorted(unknown_nucleic)}: "
            "native structure cleanup would remove these chains; supply identified nucleotide components"
        )
    fold_input = dataclasses.replace(
        fold_input, name=name or path.stem, user_ccd=user_ccd,
        rng_seeds=tuple(int(seed) for seed in rng_seeds) if rng_seeds is not None else fold_input.rng_seeds,
    )
    msa_chains = {chain.id for chain in (*fold_input.protein_chains, *fold_input.rna_chains)}
    if unsupported := set(msas) - msa_chains:
        raise ValueError(f"MSAs are supported only for protein and RNA chains: {sorted(unsupported)}")
    if 'rna' not in spec.msa_chain_types and set(msas) & {chain.id for chain in fold_input.rna_chains}:
        raise ValueError(f"{model} has no encoder for supplied RNA MSAs")
    for chain in fold_input.protein_chains:
        chain._templates = (templates[chain.id],) if chain.id in templates else ()
        chain._paired_msa = ""
        chain._unpaired_msa = msas.get(chain.id, "")
    for chain in fold_input.rna_chains:
        chain._unpaired_msa = msas.get(chain.id, "")
    # Saved model aliases retain their source identity across preparation.
    parents = {str(code): saved_aliases.get(parents.get(code, code), parents.get(code, code))
               for code in dict.fromkeys(atoms.res_name) if code in parents or code in saved_aliases}
    # Atomization changes token chemistry, not the query's amino-acid sequence.
    # Restore standard parent letters before template self-hit filtering.
    for chain in fold_input.protein_chains:
        sequence = list(chain._sequence)
        for code, position in chain.ptms:
            if parents.get(code) in STANDARD_AA:
                sequence[position - 1] = residue_names.PROTEIN_COMMON_THREE_TO_ONE[
                    parents[code]
                ]
        chain._sequence = "".join(sequence)
    for chain_id, ref_path in parsed.references.get("template_hits_by_chain_id", {}).items():
        chain = next((c for c in fold_input.protein_chains if c.id == chain_id), None)
        if chain is None:
            raise ValueError(f"Template hits refer to absent protein chain {chain_id}")
        a3m = folding_input._read_file(path=ref_path, json_path=path)
        mirror_value = pdb_mirror_path or os.environ.get("PDB_MIRROR_PATH")
        if not mirror_value:
            raise ValueError("Pass pdb_mirror_path or set PDB_MIRROR_PATH to resolve template_hits_by_chain_id")
        mirror = Path(mirror_value)
        structures = {}
        for _, description in parsers.lazy_parse_fasta_string(a3m):
            code = description.split("_", 1)[0].lower()
            if code in structures:
                continue
            candidates = [d / f"{code}{suffix}" for d in (mirror / code[1:3], mirror)
                          for suffix in (".cif.zst", ".cif.gz", ".cif")]
            source = next((p for p in candidates if p.is_file()), None)
            if source is None:
                raise FileNotFoundError(f"Template {code} not found in {mirror}")
            with open_compressed(source, "rt") as handle:
                structures[code] = handle.read()
        hits = template_search.Templates.from_hmmsearch_a3m(
            query_sequence=chain._sequence, a3m=a3m, max_template_date=max_template_date,
            structure_store=structure_stores.StructureStore(structures),
        ).filter(max_subsequence_ratio=0.95, min_align_ratio=0.1, min_hit_length=10,
                 deduplicate_sequences=True, max_hits=4)
        hits_templates = tuple(folding_input.Template(
            mmcif=structure.to_mmcif(), query_to_template_map=hit.query_to_hit_mapping
        ) for hit, structure in hits.get_hits_with_structures())
        if not hits_templates:
            raise ValueError(f"No usable templates for chain {chain_id}")
        chain._templates = (*chain.templates, *hits_templates)
    missing_chains = set(atoms.chain_id) - {chain.id for chain in fold_input.chains}
    if missing_chains:
        raise ValueError(f"CIF conversion cannot represent chains with unsupported types: {sorted(map(str, missing_chains))}")
    if requested_bonds is not None or coordination_bonds or bond_orders:
        # Native ligand residues use 1..N even when source author IDs or insertion codes differ.
        ligand_numbering = {
            chain.id: {
                key: i + 1
                for i, key in enumerate(dict.fromkeys(
                    (int(res_id), _normalize_ins_code(ins_code))
                    for res_id, ins_code in zip(
                        atoms.res_id[atoms.chain_id == chain.id],
                        atoms.ins_code[atoms.chain_id == chain.id],
                        strict=True,
                    )
                ))
            } for chain in fold_input.ligands
        }

        def native_pair(
            pair: tuple[tuple[str, int, str, str], tuple[str, int, str, str]],
        ) -> tuple[folding_input.BondAtomId, ...]:
            """Translate source ligand numbering and insertion codes into native sequence positions."""
            return tuple(
                (chain, ligand_numbering.get(chain, {}).get((res_id, ins_code), res_id), atom)
                for chain, res_id, ins_code, atom in pair
            )

        if requested_bonds is not None:
            fold_input = dataclasses.replace(fold_input, bonded_atom_pairs=tuple(map(native_pair, requested_bonds)))
        if coordination_bonds:
            coordination = {tuple(sorted(native_pair(pair))) for pair in coordination_bonds}
            types = tuple("metalc" if tuple(sorted(pair)) in coordination else "covale"
                          for pair in fold_input.bonded_atom_pairs)
            if types.count("metalc") != len(coordination):
                raise ValueError("Native input cannot retain every declared coordination bond")
            fold_input = dataclasses.replace(fold_input, bonded_atom_types=types)
        if bond_orders:
            orders = {tuple(sorted(native_pair(pair))): value for pair, value in bond_orders.items()}
            fold_input = dataclasses.replace(fold_input, bonded_atom_orders=tuple(
                orders.get(tuple(sorted(pair)), '?') for pair in fold_input.bonded_atom_pairs or ()))
    if spec.engine == 'af2':
        from alphafold3.af2.features import protein_chains
        fold_input = _af2_implicit_peptide_bonds(atoms, fold_input)
        protein_chains(fold_input)
    fold_input = dataclasses.replace(fold_input, bonds_are_topology=True,
                                    residue_type_aliases=tuple(parents.items()),
                                    coordinate_template_chains=tuple(templates),
                                    model_residue_numbering=_model_residue_numbering(atoms, fold_input))
    fold_input = input_controls.apply(fold_input, controls, path=path,
        legacy_msa=block.get('msa_paths_by_chain_id', {}),
        legacy_templates=block.get('template_hits_by_chain_id', {}))
    # Explicit call arguments override the serialized job name/seeds.
    fold_input = dataclasses.replace(fold_input,
        name=name if name is not None else fold_input.name,
        rng_seeds=rng_seeds if rng_seeds is not None else fold_input.rng_seeds)
    from alphafold3.model.pipeline import model_features
    model_features.check_constraints_supported(fold_input, spec)
    external_chains = {c.id for c in fold_input.protein_chains
                       if any(not t.coordinate_target for t in c.templates or ())}
    if external_chains:
        from alphafold3.model.pipeline import template_policy
        filtered = template_policy.apply(fold_input, spec.featurise.get('templates'))
        surviving = {c.id for c in filtered.protein_chains
                     if any(not t.coordinate_target for t in c.templates or ())}
        if missing := external_chains - surviving:
            raise ValueError(f'{model} template policy removes all supplied hits for chains {sorted(missing)}')
    if prepared_path is not None:
        prepared_path = Path(prepared_path)
        prepared_path.parent.mkdir(parents=True, exist_ok=True)
        alias_category = {"folding_residue_aliases": {"model": [model] * len(parents), "comp_id": list(parents),
                          "parent_comp_id": list(parents.values())}} if parents else {}
        write_annotated_cif(atoms, prepared_path, user_ccd=user_ccd,
                            folding_controls=input_controls.resolved(fold_input),
                            extra_categories=alias_category)
    return fold_input
