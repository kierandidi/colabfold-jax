"""Validate explicit wwPDB CCD metal-bond declarations without inferring chemistry."""

import collections
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from alphafold3.constants import periodic_table

# Supported metals, matching the annotated boundary's AtomWorks 3.1 element
# set. IUPAC groups: https://iupac.org/what-we-do/periodic-table-of-elements/
# Keep generic CCD decoding independent of the optional AtomWorks package.
_METAL_ELEMENTS = frozenset((
    'LI NA K RB CS FR BE MG CA SR BA RA '
    'SC TI V CR MN FE CO NI CU ZN Y ZR NB MO TC RU RH PD AG CD '
    'HF TA W RE OS IR PT AU HG AL GA IN SN TL PB BI '
    'LA CE PR ND PM SM EU GD TB DY HO ER TM YB LU '
    'AC TH PA U NP PU AM CM BK CF ES FM MD NO LR'
).split())


def declared_bonds(ccd: Mapping[str, Sequence[str]]) -> dict[int, tuple[str, str]]:
  """Return explicitly supported bond rows as (donor, metal) atom names.

  The wwPDB coordination flag also includes metal-pi interactions. Those are
  not represented by this two-center dative path and require explicit refusal.
  https://mmcif.wwpdb.org/dictionaries/mmcif_pdbx_v50.dic/Items/_chem_comp_bond.pdbx_metal_coordination_flag.html
  """
  prefix = '_chem_comp_bond.'
  begins = ccd.get(prefix + 'atom_id_1', [])
  flags = ccd.get(prefix + 'pdbx_metal_coordination_flag', ['?'] * len(begins))
  pi_flags = ccd.get(prefix + 'pdbx_metal_pi_flag', ['?'] * len(begins))
  for values in (flags, pi_flags):
    if len(values) != len(begins) or any(v.upper() not in ('Y', 'N', '?', '.', '') for v in values):
      raise ValueError('Invalid CCD metal-bond flags')
  if any(v.upper() == 'Y' for v in pi_flags):
    raise ValueError('CCD metal-pi coordination is unsupported')
  if not any(v.upper() == 'Y' for v in flags):
    return {}

  required = ('_chem_comp_atom.atom_id', '_chem_comp_atom.type_symbol',
              '_chem_comp_atom.charge', prefix + 'atom_id_2',
              prefix + 'value_order', prefix + 'pdbx_aromatic_flag')
  if missing := [key for key in required if key not in ccd]:
    raise ValueError(f'Explicit CCD coordination lacks required fields: {missing}')
  names = ccd['_chem_comp_atom.atom_id']
  elements = ccd['_chem_comp_atom.type_symbol']
  charges = ccd['_chem_comp_atom.charge']
  if len(set(names)) != len(names):
    raise ValueError('Ambiguous CCD metal-bond atom names')
  atoms = dict(zip(names, zip(elements, charges, strict=True), strict=True))
  try:
    # RDKit has no unknown-charge state. Do not let force_parse invent zero for
    # any atom in a component whose explicit coordination is being interpreted.
    for charge in charges:
      int(charge)
  except (ValueError, TypeError) as exc:
    raise ValueError('CCD coordination component has an unknown formal charge') from exc
  ends = ccd[prefix + 'atom_id_2']
  orders = ccd[prefix + 'value_order']
  aromatic = ccd[prefix + 'pdbx_aromatic_flag']
  result = {}
  seen = set()
  for i, (left, right, flag, pi, order, arom) in enumerate(zip(
      begins, ends, flags, pi_flags, orders, aromatic, strict=True)):
    if flag.upper() != 'Y':
      continue
    if pi.upper() != 'N' or order.upper() != 'SING' or arom.upper() != 'N':
      raise ValueError('CCD coordination requires explicit non-pi, nonaromatic single-bond metadata')
    if left == right or left not in atoms or right not in atoms:
      raise ValueError('Ambiguous CCD coordination endpoints')
    pair = tuple(sorted((left, right)))
    if pair in seen:
      raise ValueError('Duplicate CCD coordination endpoints')
    seen.add(pair)
    left_element, _ = atoms[left]
    right_element, _ = atoms[right]
    left_metal = left_element.upper() in _METAL_ELEMENTS
    right_metal = right_element.upper() in _METAL_ELEMENTS
    if (left_metal == right_metal
        or not all(periodic_table.ATOMIC_NUMBER.get(e.title(), 0)
                   for e in (left_element, right_element))):
      raise ValueError('CCD coordination requires exactly one identified metal endpoint')
    result[i] = (right, left) if left_metal else (left, right)
  return result


def validate_annotated_block(block) -> None:
  """Refuse declarations that AtomWorks currently discards during conversion.

  Generic RDKit support does not give the annotated path a typed reference
  registry or lossless alias serialization. Keep that limitation explicit.
  """
  bonds = block.get('chem_comp_bond')
  if bonds is None:
    return
  if not any(key in bonds for key in ('pdbx_metal_coordination_flag', 'pdbx_metal_pi_flag')):
    return
  sites = block['atom_site']
  active = set(sites['label_comp_id'].as_array(str))
  chains = set(sites['label_asym_id'].as_array(str))
  entities = set(sites['label_entity_id'].as_array(str)) if 'label_entity_id' in sites else set()
  if (asym := block.get('struct_asym')) is not None:
    entities.update(entity for chain, entity in zip(
        asym['id'].as_array(str), asym['entity_id'].as_array(str), strict=True)
        if chain in chains)
  # Include unresolved residues required by an active chain, not unrelated
  # components or sequences merely present in the supplied dictionary tables.
  for category, owner, owners, name in (
      ('entity_poly_seq', 'entity_id', entities, 'mon_id'),
      ('pdbx_poly_seq_scheme', 'asym_id', chains, 'mon_id'),
      ('pdbx_entity_branch_list', 'entity_id', entities, 'comp_id'),
      ('pdbx_nonpoly_scheme', 'asym_id', chains, 'mon_id'),
      ('pdbx_branch_scheme', 'asym_id', chains, 'mon_id'),
  ):
    if (table := block.get(category)) is not None and owner in table and name in table:
      active.update(code for entity, code in zip(
          table[owner].as_array(str), table[name].as_array(str), strict=True)
          if entity in owners)
  for code in active.intersection(bonds['comp_id'].as_array(str)):
    entry = {}
    for category in ('chem_comp_atom', 'chem_comp_bond'):
      if category not in block:
        continue
      table = block[category]
      selected = table['comp_id'].as_array(str) == code
      entry.update({f'_{category}.{key}': column.as_array(str)[selected].tolist()
                    for key, column in table.items()})
    if declared_bonds(entry):
      raise ValueError(f'{code}: annotated CCD metal-coordination flag transport is unsupported')


_COORDINATION_FLAG_FIELDS = (
    '_chem_comp_bond.pdbx_metal_coordination_flag',
    '_chem_comp_bond.pdbx_metal_pi_flag',
)


def _entry_has_coordination_flag(entry: Any) -> bool:
  """Return True if a CCD entry declares metal coordination or metal-pi flags."""
  get = getattr(entry, 'get', None)
  if not callable(get):
    return False
  for field in _COORDINATION_FLAG_FIELDS:
    values = get(field)
    if values is None:
      continue
    if isinstance(values, (str, bytes, bytearray)):
      values = (values,)
    for flag in values:
      if isinstance(flag, (bytes, bytearray)):
        if bytes(flag).strip().upper() == b'Y':
          return True
      elif isinstance(flag, str) and flag.strip().upper() == 'Y':
        return True
  return False


def _lookup_without_mutation(mapping: Any, code: str) -> tuple[bool, Any]:
  """Look up `code` in `mapping` without mutating defaultdicts."""
  if isinstance(mapping, Mapping):
    if code not in mapping:
      return False, None
    return True, mapping[code]
  entry = mapping.get(code)
  return (entry is not None), entry


def _iter_ccd_layers(ccd: Any) -> Iterator[Any]:
  """Yield underlying mapping layers of a CCD wrapper without recursion."""
  from alphafold3.constants import chemical_components
  from alphafold3.constants import decoded_ccd

  stack = [ccd]
  seen: set[int] = set()
  while stack:
    current = stack.pop()
    if current is None:
      continue
    obj_id = id(current)
    if obj_id in seen:
      continue
    seen.add(obj_id)

    if isinstance(current, decoded_ccd._DecodedCcd):
      stack.append(current._ccd)
    elif isinstance(current, chemical_components.Ccd):
      stack.append(current._dict)
    elif isinstance(current, collections.ChainMap):
      # Push in reverse order so maps[0] (highest precedence) is yielded first.
      for layer in reversed(current.maps):
        stack.append(layer)
    elif isinstance(current, collections.UserDict):
      stack.append(current.data)
    else:
      yield current


def _active_codes_and_aliases(fold_input) -> tuple[set[str], set[str]]:
  """Collect active residue codes and transitively aliased parent CCD codes."""
  from alphafold3.common import folding_input

  direct_codes: set[str] = set()
  for chain in fold_input.chains:
    direct_codes.update(
        (chain.ccd_ids or ())
        if isinstance(chain, folding_input.Ligand)
        else chain.to_ccd_sequence()
    )

  aliases = getattr(fold_input, 'residue_type_aliases', ()) or ()
  if not aliases or not direct_codes:
    return direct_codes, set()

  adj: dict[str, list[str]] = {}
  for src, dst in aliases:
    if src and dst:
      adj.setdefault(src, []).append(dst)

  alias_targets: set[str] = set()
  stack = list(direct_codes)
  visited = set(direct_codes)
  while stack:
    code = stack.pop()
    for target in adj.get(code, ()):
      alias_targets.add(target)
      if target not in visited:
        visited.add(target)
        stack.append(target)
  return direct_codes, alias_targets


def validate_model_input(fold_input, ccd) -> None:
  """Refuse annotated CCD declarations that model graphs cannot preserve.

  Use the complete query sequences, including unresolved residues and any
  residue-type alias targets reachable from active chains. Generic RDKit
  support does not imply support in the model's bond-order features.
  """
  if not fold_input.bonds_are_topology:
    return

  direct_codes, alias_targets = _active_codes_and_aliases(fold_input)
  all_codes = direct_codes | alias_targets
  if not all_codes:
    return

  if ccd is None:
    raise TypeError('ccd must not be None')

  layers = list(_iter_ccd_layers(ccd))
  for code in sorted(all_codes):
    if code in alias_targets:
      # For aliased parent codes, inspect every layer so a clean user_ccd
      # override does not mask a flagged bundled parent entry.
      for layer in layers:
        found, entry = _lookup_without_mutation(layer, code)
        if found and _entry_has_coordination_flag(entry):
          raise ValueError(
              f'{code}: model featurisation cannot preserve explicit CCD'
              ' metal-coordination flags'
          )
    else:
      # For direct (non-aliased) codes, respect top-layer precedence (e.g. a
      # clean user_ccd override of a bundled CCD entry).
      for layer in layers:
        found, entry = _lookup_without_mutation(layer, code)
        if found:
          if _entry_has_coordination_flag(entry):
            raise ValueError(
                f'{code}: model featurisation cannot preserve explicit CCD'
                ' metal-coordination flags'
            )
          break
