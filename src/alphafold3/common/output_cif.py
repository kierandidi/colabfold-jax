"""Publish authored chemistry on actual predictor output, for any engine."""

from __future__ import annotations

from typing import TYPE_CHECKING

from alphafold3.constants import chemical_components
from alphafold3.cpp import cif_dict

if TYPE_CHECKING:
  from alphafold3.common import folding_input


def finalize_prediction_cif_dict(
    cif_mapping: cif_dict.CifDict | dict[str, list[str]],
    fold_input: folding_input.Input,
) -> cif_dict.CifDict:
  """Fill unspecified metadata on emitted edges and include their reference CCDs.

  Operates directly on a CifDict mapping so JAX post-processing avoids an extra
  multi-MB CIF serialize/parse round-trip per sample.
  """
  cif = dict(cif_mapping)

  def norm_seq(raw: str) -> str:
    if raw in ('', '.', '?'):
      return raw
    try:
      return str(int(raw))
    except ValueError:
      return raw

  def endpoints(prefix: str, ins_col: str, *, use_label_fallback: bool = False):
    chains = cif[prefix + 'label_asym_id']
    residues = cif[prefix + 'label_seq_id']
    authors = cif.get(prefix + 'auth_seq_id')
    ins_codes = cif.get(ins_col, ('?',) * len(chains))
    atoms = cif[prefix + 'label_atom_id']
    result = []
    for i, (chain, residue, ins, atom) in enumerate(zip(chains, residues, ins_codes, atoms, strict=True)):
      author = authors[i] if authors is not None else '?'
      raw_seq = residue if (use_label_fallback or author in ('', '.', '?')) else author
      ins_norm = '' if ins in ('', '.', '?') else ins
      result.append((chain, norm_seq(raw_seq), ins_norm, atom))
    return result

  ids = cif['_atom_site.id']
  if len(set(ids)) != len(ids):
    raise ValueError('Duplicate predicted atom IDs')
  sites = endpoints('_atom_site.', '_atom_site.pdbx_PDB_ins_code')
  if len(set(sites)) != len(sites):
    raise ValueError('Ambiguous predicted atom identities while resolving link metadata')
  if '_struct_conn.id' in cif:
    emitted_atoms = set(sites)
    # Also allow _struct_conn rows that omit ptnr*_auth_seq_id to resolve via label_seq_id.
    label_to_site = dict(zip(
        endpoints('_atom_site.', '_atom_site.pdbx_PDB_ins_code', use_label_fallback=True),
        sites,
        strict=True,
    ))
    # Map non-polymer emitted sites (whose label_seq_id is '.') to their 1-based
    # ligand residue index, matching folding_input.bonded_atom_pairs when the
    # output CIF preserves authored ligand residue numbers (e.g. auth_seq_id=301).
    nonpoly_to_native = {}
    nonpoly_order: dict[str, dict[tuple[str, str], int]] = {}
    for (chain, seq, ins, atom), raw_label in zip(sites, cif['_atom_site.label_seq_id'], strict=True):
      if raw_label in ('', '.', '?'):
        chain_res = nonpoly_order.setdefault(chain, {})
        res_idx = chain_res.setdefault((seq, ins), len(chain_res) + 1)
        nonpoly_to_native[(chain, seq, ins, atom)] = (chain, str(res_idx), '', atom)
    pairs = fold_input.bonded_atom_pairs or ()
    types = fold_input.bonded_atom_types or ('covale',) * len(pairs)
    orders = fold_input.bonded_atom_orders or ('?',) * len(pairs)
    declared = {}
    for pair, kind, order in zip(pairs, types, orders, strict=True):
      key = tuple(sorted((str(c), norm_seq(str(r)), '', str(a)) for c, r, a in pair))
      if key in declared and declared[key] != (kind, order):
        raise ValueError(f'Conflicting input bond metadata for {key}')
      declared[key] = (kind, order)
    output_types = list(cif['_struct_conn.conn_type_id'])
    output_orders = list(cif.get('_struct_conn.pdbx_value_order', ['?'] * len(output_types)))
    ptnr1 = endpoints('_struct_conn.ptnr1_', '_struct_conn.pdbx_ptnr1_PDB_ins_code')
    ptnr2 = endpoints('_struct_conn.ptnr2_', '_struct_conn.pdbx_ptnr2_PDB_ins_code')
    for index, (left, right) in enumerate(zip(ptnr1, ptnr2, strict=True)):
      if left not in emitted_atoms:
        left = label_to_site.get(left, left)
      if right not in emitted_atoms:
        right = label_to_site.get(right, right)
      pair = (left, right)
      if not set(pair) <= emitted_atoms:
        raise ValueError(f'Emitted bond refers to absent atoms: {pair}')
      metadata = declared.get(tuple(sorted(pair)))
      if metadata is None and (left in nonpoly_to_native or right in nonpoly_to_native):
        native_pair = (nonpoly_to_native.get(left, left), nonpoly_to_native.get(right, right))
        metadata = declared.get(tuple(sorted(native_pair)))
      if metadata is None:
        continue
      kind, order = metadata
      current_kind, current_order = output_types[index].lower(), output_orders[index].lower()
      unknown_order = current_order in ('', '.', '?')
      if kind == 'metalc' and current_kind == 'covale' and unknown_order:
        output_types[index] = kind
      elif current_kind not in (kind, 'disulf' if kind == 'covale' else kind):
        raise ValueError(f'Predicted bond type conflicts with input: {pair}')
      if order not in ('', '.', '?'):
        if not unknown_order and current_order != order:
          raise ValueError(f'Predicted bond order conflicts with input: {pair}')
        output_orders[index] = order
    cif['_struct_conn.conn_type_id'] = output_types
    cif['_struct_conn.pdbx_value_order'] = output_orders
    prior = list(cif.get('_struct_conn_type.id', ()))
    kinds = list(dict.fromkeys([*prior, *output_types]))
    for column in ('criteria', 'reference'):
      values = dict(zip(prior, cif.get(f'_struct_conn_type.{column}', ['?'] * len(prior)), strict=True))
      cif[f'_struct_conn_type.{column}'] = [values.get(kind, '?') for kind in kinds]
    cif['_struct_conn_type.id'] = kinds

  if fold_input.user_ccd:
    present = set(cif.get('_atom_site.label_comp_id', ()))
    references = [
        dict(block)
        for name, block in chemical_components.parse_user_ccd(fold_input.user_ccd).items()
        if (any(cid in present for cid in (block.get('_chem_comp.id') or ())) or name in present)
    ]
    for category, id_field in (('_chem_comp.', 'id'), ('_chem_comp_atom.', 'comp_id'),
                               ('_chem_comp_bond.', 'comp_id')):
      parts = [{key: list(value) for key, value in block.items() if key.startswith(category)}
               for block in references if category + id_field in block]
      if not parts:
        continue
      replaced = {code for part in parts for code in part[category + id_field]}
      if category + id_field in cif:
        keep = [i for i, code in enumerate(cif[category + id_field]) if code not in replaced]
        if keep:
          parts.insert(0, {key: [value[i] for i in keep] for key, value in cif.items() if key.startswith(category)})
      keys = list(dict.fromkeys(key for part in parts for key in part))
      for key in tuple(cif):
        if key.startswith(category):
          del cif[key]
      for key in keys:
        cif[key] = [value for part in parts for value in part.get(key, ['?'] * len(part[category + id_field]))]
  return cif_dict.CifDict(cif)


def finalize_prediction_cif(cif_text: str, fold_input: folding_input.Input) -> str:
  """Fill unspecified metadata on emitted edges and include their reference CCDs.

  Atom sites, coordinates, and the emitted edge set are never added or removed.
  A supplied bond order that disagrees with known output metadata is an error.
  This operates on CIF text so native CUDA and JAX use exactly the same boundary.
  """
  return finalize_prediction_cif_dict(cif_dict.from_string(cif_text), fold_input).to_string()
