"""Folding inputs preserve chain identity and order when serialized."""

import json

import pytest

from alphafold3.common import folding_input


@pytest.mark.parametrize('sequences', [('AA', 'SS', 'AA'), ('AA', 'AA', 'SS'), ('AA', 'SS', 'SS', 'AA')])
def test_json_roundtrip_preserves_chain_order(sequences):
  chains = tuple(folding_input.ProteinChain(
      id=chr(65 + i), sequence=sequence, ptms=(), unpaired_msa='', paired_msa='', templates=(),
  ) for i, sequence in enumerate(sequences))
  original = folding_input.Input(
      name='chain_order', chains=chains, rng_seeds=(1,),
      bonded_atom_pairs=((('A', 1, 'N'), (chains[-1].id, 2, 'C')),),
  )
  serialized = original.to_json()
  restored = folding_input.Input.from_json(serialized)
  assert restored == original
  assert [chain.id for chain in restored.chains] == [chain.id for chain in chains]
  groups = json.loads(serialized)['sequences']
  assert len(groups) == 1 + sum(left != right for left, right in zip(sequences, sequences[1:]))
