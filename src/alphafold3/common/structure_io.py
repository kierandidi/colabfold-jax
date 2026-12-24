"""Lossless structure-file boundaries for annotated folding inputs.

This module does not select assemblies, repair chemistry, or normalize conditions.
The parsed value keeps the raw categories needed to validate or republish a file.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from functools import cache
import io
import logging
from pathlib import Path

from alphafold3.common import ccd_coordination
import numpy as np
from atomworks.constants import (
  CCD_MIRROR_PATH,
  METAL_ELEMENTS,
  STANDARD_POLYMER_RESIDUES,
)
from atomworks.io import parse
from atomworks.io._pipeline import _retype_metal_bonds_to_coordination
from atomworks.io.config import ParseConfig
from atomworks.io.tools.rdkit import atom_array_to_rdkit
from atomworks.io.utils.atom_array import chain_identifier
from atomworks.io.utils.ccd import (
  atom_array_from_bundled_ccd_code,
  build_ccd_entries_from_cif_block,
  get_available_ccd_codes_in_biotite,
  get_ccd_component_from_biotite,
  get_standard_ccd_codes,
)
from atomworks.io.utils.io_utils import read_any
from biotite.structure import AtomArray, BondList, BondType, get_all_residue_positions
from biotite.structure.io.pdbx import BinaryCIFBlock, CIFBlock
from rdkit import Chem
from rdkit.Chem import rdCIPLabeler

_BOND_TYPES = ('covale', 'disulf', 'metalc')
_CHAIN_REFERENCES = ('msa_paths_by_chain_id', 'template_hits_by_chain_id')


@dataclass(frozen=True, slots=True)
class AnnotatedStructure:
  """A materialized structure, its original categories and resolved references."""

  atom_array: AtomArray
  cif_block: CIFBlock | BinaryCIFBlock | None
  references: dict[str, dict[str, Path]]
  # Aligned with atom_array: an entry of None is unspecified, unlike charge 0.
  # A missing tuple carries no source authority for manually constructed values.
  authored_charges: tuple[int | None, ...] | None = None


def _validate_chemistry_declarations(block: CIFBlock | BinaryCIFBlock) -> None:
  """Reject ambiguous authored chemistry before parsing discards duplicate rows."""
  if (atoms := block.get("chem_comp_atom")) is not None:
    identities = list(zip(atoms["comp_id"].as_array(str), atoms["atom_id"].as_array(str), strict=True))
    if len(set(identities)) != len(identities):
      raise ValueError("Duplicate chem_comp_atom identities are ambiguous")
  for category in ("chem_comp_bond", "struct_conn"):
    if (table := block.get(category)) is None:
      continue
    columns = {name: column.as_array(str) for name, column in table.items()}
    if category == "chem_comp_bond":
      keys = [
        (code, *sorted((left, right)))
        for code, left, right in zip(
          *(columns[name] for name in ("comp_id", "atom_id_1", "atom_id_2")), strict=True
        )
      ]
      fields = ("value_order", "pdbx_aromatic_flag", "pdbx_stereo_config")
    else:
      # Keep every partner qualifier, including symmetry, altloc, insertion
      # and transformation IDs; distinct physical partners are not duplicates.
      qualifiers = sorted(
        {
          name.replace(f"ptnr{partner}_", "ptnr_")
          for partner in (1, 2)
          for name in columns
          if name.startswith((f"ptnr{partner}_", f"pdbx_ptnr{partner}_"))
        }
      )
      partners = []
      for partner in (1, 2):
        values = [
          columns.get(name.replace("ptnr_", f"ptnr{partner}_"), np.full(table.row_count, "?"))
          for name in qualifiers
        ]
        partners.append(
          [
            tuple("?" if value in {"", ".", "?"} else value for value in row)
            for row in zip(*values, strict=True)
          ]
        )
      keys = [tuple(sorted(pair)) for pair in zip(*partners, strict=True)]
      fields = ("conn_type_id", "pdbx_value_order")
    fields = [name for name in fields if name in columns]
    declarations = {}
    for index, key in enumerate(keys):
      if category == "struct_conn":
        kind = columns["conn_type_id"][index].lower()
        if kind not in _BOND_TYPES:
          continue
      values = (columns[name][index] for name in fields)
      chemistry = tuple("?" if value in {"", ".", "?"} else value.upper() for value in values)
      if category == "struct_conn" and kind == "disulf":
        chemistry = ("COVALE", *chemistry[1:])
      if key in declarations and declarations[key] != chemistry:
        raise ValueError(f"Conflicting {category} declarations for {key}")
      declarations[key] = chemistry


def _validate_stereochemistry(block):
  for category, allowed in (('chem_comp_atom', {'R', 'S'}), ('chem_comp_bond', {'E', 'Z'})):
    table = block.get(category)
    if table is None or 'pdbx_stereo_config' not in table:
      continue
    for value in table['pdbx_stereo_config'].as_array(str):
      if value not in allowed | {'N', '?', '.', ''}:
        raise ValueError(f'Invalid {category} stereochemistry {value!r}')


def _validate_coordinate_categories(block):
  """Check indexed targets before generic annotation deserialization scatters."""
  sites = block['atom_site']
  for name in ('condition_coordinate_1_atom', 'condition_CoordinateGroup_1_atom',
               'condition_InternalCoordinate_1_atom'):
    category = block.get(name)
    if category is None:
      continue
    # Biotite fills masked numeric fields with zero by default. Atom 0,
    # group 0 and coordinate 0 are all meaningful in these categories.
    indices = category['idx0'].as_array(int, masked_value=-1)
    if ((indices < 0).any() or (indices >= sites.row_count).any()
        or len(np.unique(indices)) != len(indices)):
      raise ValueError('Ambiguous atom indices in coordinate annotation')
    if name == 'condition_CoordinateGroup_1_atom':
      if (category['val'].as_array(int, masked_value=-2) < -1).any():
        raise ValueError('Missing or invalid coordinate group')
    elif name == 'condition_coordinate_1_atom':
      values = np.column_stack([
          category[f'val{i}'].as_array(float, masked_value=np.nan) for i in range(3)])
      finite = np.isfinite(values).all(axis=1)
      if not np.all(finite | np.isnan(values).all(axis=1)):
        raise ValueError('Partially defined coordinate annotation')


def read_annotated_structure(path: str | Path, *, raw=None) -> AnnotatedStructure:
  """Read a single materialized CIF model or the first model of a PDB file.

  Multi-model CIF inputs require selecting and saving one model before reading.
  Biological assembly expansion remains the caller's responsibility. References
  are resolved relative to the input before parsing can consume their categories.
  """
  path = Path(path)
  raw = read_any(path) if raw is None else raw
  block = getattr(raw, 'block', None)
  references = {}
  if block is not None:
    models = block['atom_site'].get('pdbx_PDB_model_num')
    if models is not None and len(set(models.as_array(int))) > 1:
      raise ValueError('Multiple structure models require selecting and saving one model before folding')
    _validate_chemistry_declarations(block)
    ccd_coordination.validate_annotated_block(block)
    _validate_stereochemistry(block)
    _validate_coordinate_categories(block)
    sites = block['atom_site']
    chains = set(sites['label_asym_id'].as_array(str))
    for name in _CHAIN_REFERENCES:
      if name not in block:
        continue
      refs = {chain: (path.parent / column.as_item()).resolve()
              for chain, column in block[name].items()}
      if missing := refs.keys() - chains:
        raise ValueError(f'{name} refers to absent chains: {sorted(missing)}')
      for ref in refs.values():
        if not ref.is_file():
          raise ValueError(f'{name} needs a readable file: {ref}')
      references[name] = refs
    extra_fields = {'pdbx_formal_charge': {'dtype': str}, 'label_seq_id': {'dtype': str}}
  else:
    raw_atoms = raw.get_structure(model=1, altloc='all', extra_fields=['atom_id', 'charge'])
    if len(set(raw_atoms.atom_id)) != len(raw_atoms):
      raise ValueError('PDB atom serials must be unique within the selected model')
    records = []
    for line in raw.lines:
      if line.startswith('ENDMDL'):
        break
      if line.startswith(('ATOM  ', 'HETATM')):
        records.append(line)
    pdb_charges = {atom_id: int(charge) if record[78:80].strip() else None
                   for atom_id, charge, record in zip(raw_atoms.atom_id, raw_atoms.charge, records, strict=True)}
    extra_fields = ('atom_id',)
  parse_source, file_type = path, None
  if block is not None and models is None:
    # A CIF without model numbers describes one materialized model.
    normalized = deepcopy(raw)
    normalized.block['atom_site']['pdbx_PDB_model_num'] = np.ones(sites.row_count, dtype=np.int32)
    file_type = 'bcif' if isinstance(block, BinaryCIFBlock) else 'cif'
    parse_source = io.BytesIO() if file_type == 'bcif' else io.StringIO()
    normalized.write(parse_source)
    parse_source.seek(0)
  parsed = parse(parse_source, config=ParseConfig.from_preset(
      'minimal', keep_cif_block=True, return_atom_array_plus=True,
      cif_ccd_on_mismatch='ignore', add_bond_types_from_struct_conn=_BOND_TYPES,
      extra_fields=extra_fields, load_standard_annotations=block is not None,
      build_assembly=None, file_type=file_type))
  atoms = parsed['asym_unit'][0]
  identities = list(zip(chain_identifier(atoms), atoms.res_id, atoms.ins_code, atoms.atom_name, strict=True))
  if len(set(identities)) != len(atoms):
    raise ValueError('Parsed input contains ambiguous atom identities within a chain instance and residue')
  if 'label_seq_id' in atoms.get_annotation_categories():
    labels = atoms.label_seq_id
    labeled = ~atoms.is_polymer & ~np.isin(labels, ('', '.', '?'))
    if np.any(atoms.res_id[labeled] != labels[labeled].astype(int)):
      raise ValueError('Parsing replaced nonpolymer label residue IDs with author IDs; explicit bonds may be lost')
    atoms.del_annotation('label_seq_id')
  if block is None:
    charges = [pdb_charges[atom_id] for atom_id in atoms.atom_id]
  elif 'pdbx_formal_charge' in atoms.get_annotation_categories():
    charges = [None if value in ('', '.', '?') else int(value) for value in atoms.pdbx_formal_charge]
    atoms.del_annotation('pdbx_formal_charge')
  else:
    charges = [None] * len(atoms)
  _validate_structure_chemistry(atoms, block, charges)
  return AnnotatedStructure(atoms, block, references, tuple(charges))


@cache
def _catalogue_references(code: str, *, include_hydrogens: bool = False) -> tuple[AtomArray, ...]:
  """Cache CCD references sorted by atom name, normally excluding hydrogens."""
  # Deposited CIFs may use a different CCD release from the one shipped with Biotite.
  references = [get_ccd_component_from_biotite(code)] if code in get_available_ccd_codes_in_biotite() else []
  if CCD_MIRROR_PATH and code in get_standard_ccd_codes():
    references.append(atom_array_from_bundled_ccd_code(code))
  references = [_retype_metal_bonds_to_coordination(ref.copy() if include_hydrogens else ref[ref.element != "H"])
                for ref in references]
  for reference in references:
    if len(reference) == 1 and reference.bonds is None:
      reference.bonds = BondList(1)
  return tuple(ref[np.argsort(ref.atom_name)] for ref in references)


def _partial_stereo_centers(
  mol: Chem.Mol, coords: np.ndarray, potential: Sequence[Chem.StereoInfo],
) -> set[int]:
  """Validate explicit tetrahedral frames without completing remote geometry."""
  error = "Cannot validate authored component stereochemistry from incomplete or degenerate tetrahedral reference frames"
  if np.isinf(coords).any() or any(info.type != Chem.StereoType.Atom_Tetrahedral for info in potential):
    raise ValueError(error)
  centers = set()
  for info in potential:
    center = int(info.centeredOn)
    neighbors = [atom.GetIdx() for atom in mol.GetAtomWithIdx(center).GetNeighbors()]
    frame = np.asarray(coords[[center, *neighbors]], dtype=np.float64)
    if (len(neighbors) not in (3, 4) or not np.isfinite(frame).all()
        or np.any(np.linalg.norm(frame[1:] - frame[0], axis=1) == 0)):
      raise ValueError(error)
    vectors = frame[1:] - frame[0]
    # RDKit tests the first three center-relative vectors, then 0,1,3 if needed.
    # These are scalar triple products (A^3), not tetrahedron volumes divided by 6.
    volume = np.linalg.det(vectors[:3])
    if abs(volume) <= 0.1 and len(neighbors) == 4:
      volume = -np.linalg.det(vectors[[0, 1, 3]])
    if (abs(volume) <= 0.1 or (len(neighbors) == 4
        and abs(np.linalg.det(frame[1:4] - frame[4])) <= 0.1)):
      raise ValueError(error)
    centers.add(center)
  return centers


def atom_array_to_rdkit_with_dative(
    array: AtomArray, *, set_coord: bool = False, hydrogen_policy: str | None = None
) -> Chem.RWMol:
  """Convert an AtomArray to an unsanitized RDKit RWMol with donor -> metal dative bonds."""
  kwargs = {'set_coord': set_coord, 'sanitize': False, 'attempt_fixing_corrupted_molecules': False}
  if hydrogen_policy is not None:
    kwargs['hydrogen_policy'] = hydrogen_policy
  mol = Chem.RWMol(atom_array_to_rdkit(array, **kwargs))
  # AtomWorks coordination edges are undirected; RDKit requires donor -> metal.
  if array.bonds is not None:
    for left, right, order in array.bonds.as_array():
      if (
          order == BondType.COORDINATION
          and array.element[left].upper() in METAL_ELEMENTS
          and array.element[right].upper() not in METAL_ELEMENTS
      ):
        mol.RemoveBond(int(left), int(right))
        mol.AddBond(int(right), int(left), Chem.BondType.DATIVE)
  return mol


def cip_labels(mol: Chem.Mol) -> tuple[dict[int, str], dict[int, str]]:
  """CIP labels of a molecule whose stereo is assigned, by atom and by bond index.

  RDKit's legacy ranking (what AssignStereochemistryFrom3D leaves in _CIPCode)
  is an approximation: SAM's sulfonium SD, three neighbours and a lone pair,
  comes out R from the wwPDB ideal coordinates where the dictionary and the
  full CIP rules say S. The new labeler ranks the lone pair lowest, as the CIP
  rules do. Pseudoasymmetric r/s are reported as R/S, the dictionary's
  vocabulary and what the legacy ranking gave.
  """
  for atom in mol.GetAtoms():
    atom.ClearProp("_CIPCode")
  for bond in mol.GetBonds():
    bond.ClearProp("_CIPCode")
  rdCIPLabeler.AssignCIPLabels(mol)
  atoms = {
    atom.GetIdx(): atom.GetProp("_CIPCode").upper()
    for atom in mol.GetAtoms()
    if atom.HasProp("_CIPCode") and atom.GetChiralTag() in (
      Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW
    )
  }
  bonds = {
    bond.GetIdx(): bond.GetProp("_CIPCode").upper()
    for bond in mol.GetBonds()
    if bond.GetStereo() != Chem.BondStereo.STEREONONE and bond.HasProp("_CIPCode")
  }
  return atoms, bonds


def component_stereochemistry(array: AtomArray) -> dict[tuple[str, ...], str] | None:
  """Read named-atom reference stereochemistry, or None when no coordinates were supplied."""
  if array.bonds is None or not len(array.bonds.as_array()):
    return {}
  array = array[np.argsort(array.atom_name)]
  array.bonds = BondList(len(array), np.asarray(sorted(array.bonds.as_set()), dtype=np.uint32).reshape(-1, 3))
  mol = atom_array_to_rdkit_with_dative(array, set_coord=False)
  Chem.SanitizeMol(mol)
  potential = Chem.FindPotentialStereo(mol)
  if not potential:
    return {}
  if np.isnan(array.coord).all():
    return None
  centers = None if np.isfinite(array.coord).all() else _partial_stereo_centers(mol, array.coord, potential)
  conformer = Chem.Conformer(len(array))
  conformer.Set3D(True)
  conformer.SetPositions(np.asarray(array.coord, dtype=np.float64))
  mol.AddConformer(conformer)
  Chem.AssignStereochemistryFrom3D(mol)
  # (cip_labels keeps tetrahedral centers only: RDKit can attach incidental
  # R/S properties to square-planar metal centers.)
  atom_labels, bond_labels = cip_labels(mol)
  result = {("atom", str(array.atom_name[index])): label for index, label in atom_labels.items()}
  for index, label in bond_labels.items():
    bond = mol.GetBondWithIdx(index)
    names = (str(array.atom_name[bond.GetBeginAtomIdx()]), str(array.atom_name[bond.GetEndAtomIdx()]))
    result[("bond", *sorted(names))] = label
  if centers is not None:
    expected = {("atom", str(array.atom_name[index])) for index in centers}
    assigned = {atom.GetIdx() for atom in mol.GetAtoms() if atom.HasProp("_CIPCode")}
    if assigned != centers or set(result) != expected or any(value not in ("R", "S", "r", "s") for value in result.values()):
      raise ValueError("Cannot validate authored component stereochemistry: partial reference has unverified stereo assignments")
  return result


def _enforceable_stereo(
  component: AtomArray, code: str, declared: dict[tuple[str, ...], str] | None
) -> dict[tuple[str, ...], str] | None:
  """Drop declared R/S at a P, S or As carrying two or more terminal oxygens.

  Such a centre (a phosphate or phosphodiester P, a sulfate S) is not a
  stereocentre: its terminal oxygens, =O and OH/O-, are one by resonance and
  proton exchange, so its label depends on how the structure was drawn (G1G
  PB, GTA P2). A sulfoxide S (one terminal O) and a sulfonium are still checked.
  """
  if not declared or component.bonds is None:
    return declared
  heavy = ~np.isin(np.char.upper(component.element.astype(str)), ('H', 'D', 'T'))
  index = {str(name): i for i, name in enumerate(component.atom_name)}
  kept = {}
  for key, value in declared.items():
    center = index.get(key[1]) if key[0] == 'atom' else None
    if center is not None and str(component.element[center]).upper() in ('P', 'S', 'AS'):
      terminal = 0
      for neighbor in component.bonds.get_bonds(center)[0]:
        if str(component.element[neighbor]).upper() != 'O':
          continue
        if sum(1 for other in component.bonds.get_bonds(neighbor)[0] if heavy[other]) == 1:
          terminal += 1
      if terminal >= 2:
        logging.warning('Not enforcing declared %s at %s:%s: two terminal oxygens make it no stereocentre',
                        value, code, key[1])
        continue
    kept[key] = value
  return kept


def _matches_catalogue(
  array: AtomArray,
  code: str,
  declared_stereo: dict[tuple[str, ...], str] | None,
  *,
  require_complete: bool = False,
) -> bool:
  """Match CCD chemistry; complete matches retain explicit hydrogen inventories."""
  if not len(array) or array.bonds is None or "charge" not in array.get_annotation_categories():
    return False
  ordered = array[np.argsort(array.atom_name)]
  include_hydrogens = require_complete and bool(np.isin(array.element, ('H', 'D', 'T')).any())
  for reference in _catalogue_references(code, include_hydrogens=include_hydrogens):
    if require_complete and len(reference) != len(array):
      continue
    reference = reference[np.isin(reference.atom_name, array.atom_name)]
    if len(reference) != len(array):
      continue
    if (
      np.array_equal(ordered.atom_name, reference.atom_name)
      and np.array_equal(ordered.charge, reference.charge)
      and np.array_equal(np.char.upper(ordered.element), np.char.upper(reference.element))
      and ordered.bonds.as_set() == reference.bonds.as_set()
    ):
      if (
        (authored_stereo := component_stereochemistry(ordered)) is not None
        and authored_stereo != component_stereochemistry(reference)
      ):
        continue
      if declared_stereo:
        reference_stereo = component_stereochemistry(reference) or {}
        if any(reference_stereo.get(key) != value for key, value in declared_stereo.items()):
          continue
      return True
  return False


def _is_amide_product_nitrogen(array: AtomArray, nitrogen: int) -> bool:
  """Recognize a source carbonyl link replacing a missing terminal CCD amide nitrogen."""
  if array.bonds is None or array.element[nitrogen] != "N":
    return False
  neighbours, orders = array.bonds.get_bonds(nitrogen)
  if len(neighbours) > 3 or not np.all(orders == BondType.SINGLE):
    return False
  groups = get_all_residue_positions(array)
  for carbon in neighbours:
    if array.element[carbon] != "C" or groups[carbon] == groups[nitrogen]:
      continue
    linked, orders = array.bonds.get_bonds(int(carbon))
    if orders.sum() != 4 or not ((array.element[linked] == "O") & (orders == BondType.DOUBLE)).any():
      continue
    if not np.all(groups[linked[linked != nitrogen]] == groups[carbon]):
      continue
    observed = {
      (str(array.atom_name[i]), int(order)) for i, order in zip(linked, orders, strict=True) if i != nitrogen
    }
    present = set(array.atom_name[groups == groups[carbon]])
    for reference in _catalogue_references(str(array.res_name[carbon])):
      centre = np.flatnonzero(reference.atom_name == array.atom_name[carbon])
      if len(centre) != 1:
        continue
      linked, orders = reference.bonds.get_bonds(int(centre[0]))
      for leaving, order in zip(linked, orders, strict=True):
        if (
          order != BondType.SINGLE
          or reference.element[leaving] != "N"
          or reference.atom_name[leaving] in present
          or len(reference.bonds.get_bonds(int(leaving))[0]) != 1
        ):
          continue
        remaining = {
          (str(reference.atom_name[i]), int(o)) for i, o in zip(linked, orders, strict=True) if i != leaving
        }
        if observed == remaining:
          return True
  return False


def _hydrogens_match_reference(array: AtomArray, reference: AtomArray, indices: Sequence[int]) -> bool:
  """Validate non-leaving H with complete named heavy-parent neighborhoods."""
  if not indices:
    return True
  if array.bonds is None or reference.bonds is None:
    return False
  if ('is_leaving_atom' not in reference.get_annotation_categories()
      or reference.is_leaving_atom.dtype != np.bool_):
    return False
  positions = get_all_residue_positions(array)
  names = {str(name): i for i, name in enumerate(reference.atom_name)}
  bond_order = {
    BondType.SINGLE: 1, BondType.DOUBLE: 2, BondType.TRIPLE: 3, BondType.QUADRUPLE: 4,
    BondType.AROMATIC_SINGLE: 1, BondType.AROMATIC_DOUBLE: 2, BondType.AROMATIC_TRIPLE: 3,
    BondType.AROMATIC: 1.5, BondType.COORDINATION: 0,
  }
  def valence(atoms, index):
    return sum(bond_order.get(order, np.nan) for order in atoms.bonds.get_bonds(index)[1])
  for index in indices:
    ref_index = names[str(array.atom_name[index])]
    # Missing reaction endpoints cannot establish a new terminus. Conditional
    # leaving H requires an authored CCD definition, not a catalogue fallback.
    if reference.is_leaving_atom[ref_index]:
      return False
    parent, order = array.bonds.get_bonds(index)
    ref_parent, ref_order = reference.bonds.get_bonds(ref_index)
    if (len(parent) != 1 or len(ref_parent) != 1
        or order[0] != BondType.SINGLE or ref_order[0] != BondType.SINGLE):
      return False
    parent, ref_parent = int(parent[0]), int(ref_parent[0])
    required = {(str(reference.atom_name[j]), int(order))
                for j, order in zip(*reference.bonds.get_bonds(ref_parent), strict=True)
                if reference.element[j] not in ('H', 'D', 'T')}
    observed = {(str(array.atom_name[j]), int(order))
                for j, order in zip(*array.bonds.get_bonds(parent), strict=True)
                if positions[j] == positions[index] and array.element[j] not in ('H', 'D', 'T')}
    if (positions[parent] != positions[index]
        or array.atom_name[parent] != reference.atom_name[ref_parent]
        or not required.issubset(observed)
        or not valence(array, parent) <= valence(reference, ref_parent)):
      return False
  return True


def _validate_structure_chemistry(array, block, charges):
  """Refuse authored chemistry the model's canonical CCD would replace."""
  ccd_entries = build_ccd_entries_from_cif_block(block, on_mismatch='ignore') if block is not None else {}
  ccd_stereochemistry = {}
  declared = set()
  if block is not None:
    for category, kind, names in (
      ('chem_comp_atom', 'atom', ('atom_id',)),
      ('chem_comp_bond', 'bond', ('atom_id_1', 'atom_id_2')),
    ):
      table = block.get(category)
      if table is None:
        continue
      declared.update(table['comp_id'].as_array(str))
      if 'pdbx_stereo_config' in table:
        for code, *atoms, stereo in zip(
          *(table[name].as_array(str) for name in ('comp_id', *names, 'pdbx_stereo_config')), strict=True
        ):
          if stereo not in ('N', '?', '.', ''):
            ccd_stereochemistry.setdefault(str(code), {})[(kind, *sorted(atoms))] = str(stereo)
  incomplete_ccd_codes = declared - ccd_entries.keys()
  atom_site_chemistry = {}
  for i, (code, atom, element, charge) in enumerate(zip(array.res_name, array.atom_name, array.element, charges, strict=True)):
    atom_site_chemistry.setdefault(str(code), set()).add((i, str(atom), str(element), charge))
  codes = set(array.res_name)
  if incomplete := incomplete_ccd_codes.intersection(codes):
    raise ValueError(
      f"Cannot validate incomplete authored chemistry for {sorted(incomplete)}; "
      "supply complete chem_comp_atom and chem_comp_bond definitions"
    )
  for code, component in ccd_entries.items():
    if code not in codes:
      continue
    declared_stereo = _enforceable_stereo(component, code, ccd_stereochemistry.get(code))
    if declared_stereo:
      reference_stereo = component_stereochemistry(component)
      if reference_stereo is None:
        # Absent charges use the existing catalogue fallback; explicit unknowns
        # cannot establish the exact chemistry needed to validate named stereo.
        table = block['chem_comp_atom']
        charge = table.get('charge')
        unknown_charge = charge is not None and np.isin(
          charge.as_array(str)[table['comp_id'].as_array(str) == code], ('', '?', '.')
        ).any()
        supplied = _retype_metal_bonds_to_coordination(component.copy())
        if unknown_charge or not _matches_catalogue(supplied, code, declared_stereo, require_complete=True):
          raise ValueError(
            f'Cannot validate {code} declared stereochemistry without authored reference geometry '
            'or exact catalogue chemistry'
          )
      elif any(reference_stereo.get(key) != value for key, value in declared_stereo.items()):
        raise ValueError(f'{code} declared stereochemistry conflicts with its authored CCD reference geometry')
    # AF3's user CCD includes nonstandard residues, but excludes canonical polymers.
    if code not in STANDARD_POLYMER_RESIDUES:
      continue
    component = _retype_metal_bonds_to_coordination(component[component.element != "H"])
    if not _matches_catalogue(
      component,
      code,
      declared_stereo=declared_stereo,
    ):
      raise ValueError(
        f"{code} has authored chemistry that differs from the supported CCD definition"
      )

  for code, fields in atom_site_chemistry.items():
    references = (ccd_entries[code],) if code in ccd_entries else _catalogue_references(code, include_hydrogens=True)
    if not references:
      # An unknown custom component is constructed from its observed atoms.
      continue
    hydrogen_context_unverified = False
    for reference in references:
      atoms = {str(name): i for i, name in enumerate(reference.atom_name)}
      if all(
        name in atoms
        and element.upper() == str(reference.element[atoms[name]]).upper()
        and (
          charge is None
          or (
            charge in (0, 1)
            if reference.charge[atoms[name]] == 1
            and _is_amide_product_nitrogen(array, index)
            else charge == reference.charge[atoms[name]]
          )
        )
        for index, name, element, charge in fields
      ):
        # The field predicate fixes charge authority; H admission also requires
        # a supported local attachment in the actual inter-residue graph.
        if code not in ccd_entries and not _hydrogens_match_reference(
          array, reference, [index for index, _, element, _ in fields if element.upper() in ('H', 'D', 'T')]
        ):
          hydrogen_context_unverified = True
          continue
        break
    else:
      if hydrogen_context_unverified:
        raise ValueError(
          f'Cannot validate catalogue hydrogen context for {code}; '
          'supply a complete supported CCD definition for terminal, altered or incomplete chemistry'
        )
      raise ValueError(
        f"atom_site chemistry for {code} conflicts with its component definition; "
        "supply a complete supported CCD definition for altered chemistry"
      )
