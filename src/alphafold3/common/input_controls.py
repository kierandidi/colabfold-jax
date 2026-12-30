"""Versioned CIF transport for the existing folding JSON controls.

Structural CIFs carry conditioning only; atom sites remain authoritative for
chemistry. A sequence-only CIF carries a complete JSON request instead. Neither
mode invents a second schema for MSAs, templates, constraints or crosslinkers.
"""

import dataclasses
import json

from alphafold3.common import crosslinks, folding_input as fi
from alphafold3.constants import mmcif_names
from alphafold3.data import msa

CATEGORY = 'folding_input'


def _unique_object(pairs):
  out = {}
  for key, value in pairs:
    if key in out:
      raise ValueError(f'Duplicate folding input JSON key: {key}')
    out[key] = value
  return out


def read(block):
  """Return (mode, payload), rejecting ambiguous or unknown transport versions."""
  if CATEGORY not in block:
    return None, None
  category = block[CATEGORY]
  if set(category) != {'version', 'mode', 'json'} or category.row_count != 1:
    raise ValueError('folding_input requires one row with version, mode and json')
  if category['version'].as_item() != '1':
    raise ValueError('Unsupported folding_input version; expected 1')
  mode = category['mode'].as_item()
  if mode not in ('controls', 'json'):
    raise ValueError('folding_input mode must be controls or json')
  payload = json.loads(category['json'].as_item(), object_pairs_hook=_unique_object)
  if not isinstance(payload, dict):
    raise ValueError('folding_input JSON must be an object')
  if mode == 'controls':
    fi._validate_keys(payload, {'chains', 'constraints', 'crosslinks', 'name', 'modelSeeds'})
  return mode, payload


def category(payload, *, mode='controls'):
  return {'version': '1', 'mode': mode, 'json': json.dumps(payload)}


def apply(fold_input, controls, *, path, legacy_msa=(), legacy_templates=()):
  """Parse conditioning with the ordinary JSON chain/constraint readers.

  Unspecified controls preserve the structural adapter's no-search defaults.
  Explicit null has JSON's search meaning. All residue endpoints use one-based
  sequence positions; template maps use zero-based indices, exactly as JSON.
  """
  if controls is None:
    controls = {}
  if not isinstance(controls, dict):
    raise ValueError('folding_input controls must be an object')
  fi._validate_keys(controls, {'chains', 'constraints', 'crosslinks', 'name', 'modelSeeds'})
  by_chain = controls.get('chains', {})
  if not isinstance(by_chain, dict):
    raise ValueError('folding_input chains must be an object keyed by chain ID')
  if missing := by_chain.keys() - {c.id for c in fold_input.chains}:
    raise ValueError(f'folding_input refers to absent chains: {sorted(missing)}')
  chains = []
  contexts = dict(fold_input.protein_context)
  template_search = set(fold_input.template_search_chains)
  for chain in fold_input.chains:
    fields = by_chain.get(chain.id, {})
    if not isinstance(fields, dict):
      raise ValueError(f'Chain {chain.id}: folding_input controls must be an object')
    allowed = {'description'}
    if isinstance(chain, (fi.ProteinChain, fi.RnaChain)):
      allowed |= {'unpairedMsa', 'unpairedMsaPath'}
    if isinstance(chain, fi.ProteinChain):
      allowed |= {'pairedMsa', 'pairedMsaPath', 'templates', 'proteinContext'}
    fi._validate_keys(fields, allowed)
    if chain.id in legacy_msa and {'unpairedMsa', 'unpairedMsaPath'} & fields.keys():
      raise ValueError(f'Chain {chain.id}: unpaired MSA specified in two categories')
    if chain.id in legacy_templates and 'templates' in fields:
      raise ValueError(f'Chain {chain.id}: external templates specified in two categories')
    for inline, ref in [('unpairedMsa', 'unpairedMsaPath'), ('pairedMsa', 'pairedMsaPath')]:
      if inline in fields and ref in fields:
        raise ValueError(f'Chain {chain.id}: use only one of {inline}/{ref}')
    entry = chain.to_dict()
    kind, body = next(iter(entry.items()))
    body.update(fields)
    if 'proteinContext' in fields:
      contexts[chain.id] = fi.parse_protein_context(chain, body.pop('proteinContext'))
    for inline, ref in [('unpairedMsa', 'unpairedMsaPath'), ('pairedMsa', 'pairedMsaPath')]:
      if ref in fields:
        body.pop(inline, None)
    if isinstance(chain, (fi.ProteinChain, fi.RnaChain)):
      # Preserve the query's parent letters for atomized modifications.
      body['sequence'] = chain._sequence
      parsed = type(chain).from_dict(entry, json_path=path)
      if isinstance(chain, fi.ProteinChain):
        targets = tuple(t for t in chain.templates or () if t.coordinate_target)
        if 'templates' in fields:
          if parsed.templates is None:
            if targets:
              template_search.add(chain.id)
              parsed._templates = targets
            else:
              template_search.discard(chain.id)
          else:
            template_search.discard(chain.id)
            if targets:
              parsed._templates = (*targets, *parsed.templates)
        else:
          parsed._templates = chain.templates
    else:
      parsed = type(chain).from_dict(entry)
    chains.append(parsed)
  seeds = controls.get('modelSeeds', fold_input.rng_seeds)
  if (not isinstance(seeds, (list, tuple)) or not seeds
      or any(type(seed) is not int or not 0 <= seed <= 2**32 - 1 for seed in seeds)
      or len(set(seeds)) != len(seeds)):
    raise ValueError('folding_input modelSeeds must be unique 32-bit unsigned integers')
  name = controls.get('name', fold_input.name)
  if not isinstance(name, str):
    raise ValueError('folding_input name must be a string')
  if 'constraints' in controls:
    raw_constraints = controls['constraints']
    if raw_constraints is not None and not isinstance(raw_constraints, (list, tuple)):
      raise ValueError('folding_input constraints must be a list')
    parsed_constraints = tuple(
        fi._parse_constraint(c, i) for i, c in enumerate(raw_constraints or ())
    )
  else:
    parsed_constraints = fold_input.constraints
  if 'crosslinks' in controls:
    raw_crosslinks = controls['crosslinks']
    if raw_crosslinks is not None and not isinstance(raw_crosslinks, (list, tuple)):
      raise ValueError('folding_input crosslinks must be a list')
    parsed_crosslinks = tuple(crosslinks.flat(raw_crosslinks or ()))
  else:
    parsed_crosslinks = fold_input.crosslinks
  result = dataclasses.replace(
      fold_input, chains=chains, name=name,
      rng_seeds=tuple(seeds),
      constraints=parsed_constraints,
      crosslinks=parsed_crosslinks,
      template_search_chains=tuple(sorted(template_search)),
      protein_context=contexts,
  )
  validate_msas(result)
  return result


def validate_msas(fold_input):
  """Check every supplied row, including paired rows, before either backend."""
  import string
  strip = str.maketrans('', '', string.ascii_lowercase)
  for chain in (*fold_input.protein_chains, *fold_input.rna_chains):
    poly_type = (mmcif_names.PROTEIN_CHAIN if isinstance(chain, fi.ProteinChain)
                 else mmcif_names.RNA_CHAIN)
    for field in ('unpaired_msa', 'paired_msa'):
      value = getattr(chain, field, None)
      if not value:
        continue
      alignment = msa.Msa.from_a3m(chain._sequence, poly_type, value, deduplicate=False)
      for index, row in enumerate(alignment.sequences, 1):
        length = len(row.translate(strip))
        if length != len(chain._sequence):
          raise ValueError(f'MSA row {index} of chain {chain.id} has aligned length '
                           f'{length}; expected {len(chain._sequence)}')


def resolved(fold_input):
  """Self-contained controls for a prepared structural CIF (no external paths)."""
  chains = {}
  for chain in fold_input.chains:
    _, body = next(iter(chain.to_dict().items()))
    fields = {k: v for k, v in body.items() if k in ('description', 'unpairedMsa', 'pairedMsa', 'templates')}
    if isinstance(chain, fi.ProteinChain) and chain.templates is not None:
      fields['templates'] = [t for t, original in zip(body['templates'], chain.templates, strict=True)
                             if not original.coordinate_target]
      if chain.id in fold_input.template_search_chains:
        fields['templates'] = None
    if chain.id in fold_input.protein_context:
      residues, indices = fold_input.protein_context[chain.id]
      fields['proteinContext'] = dict(residues=list(residues), indices=list(indices))
    chains[chain.id] = fields
  return dict(chains=chains, name=fold_input.name, modelSeeds=list(fold_input.rng_seeds),
              constraints=[c.to_dict() for c in fold_input.constraints],
              crosslinks=crosslinks.regroup(fold_input.crosslinks))
