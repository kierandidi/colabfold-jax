"""Shared helpers for filtering typed AF3 bondedAtomPairs in vendor oracle runners."""

_VALID_BOND_TYPES = frozenset({'covale', 'metalc'})


def validated_bond_types(j):
  """Return validated bondedAtomTypes aligned with bondedAtomPairs, or None."""
  pairs = list(j.get('bondedAtomPairs') or ())
  types = j.get('bondedAtomTypes')
  if types is None:
    return None
  if (
      not isinstance(types, (list, tuple))
      or len(types) != len(pairs)
      or any(not isinstance(t, str) or t not in _VALID_BOND_TYPES for t in types)
  ):
    raise ValueError(
        f'invalid bondedAtomTypes {types!r} for {len(pairs)} bondedAtomPairs'
    )
  return list(types)


def covalent_bond_pairs(j):
  """Return bondedAtomPairs excluding coordination links (bondedAtomTypes=='metalc')."""
  pairs = list(j.get('bondedAtomPairs') or ())
  types = validated_bond_types(j)
  if types is None:
    return pairs
  return [p for p, t in zip(pairs, types) if t != 'metalc']
