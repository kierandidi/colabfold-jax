"""Authored bond metadata survives JSON and crosslink expansion."""

import pytest
from alphafold3.common import folding_input


@pytest.mark.parametrize('order', ['sing', 'doub', 'trip', '?'])
def test_json_roundtrip_preserves_bond_metadata(order):
  original = folding_input.Input(
      name='bond_metadata', rng_seeds=(1,),
      chains=[folding_input.ProteinChain(id='A', sequence='AA', ptms=(), unpaired_msa='', paired_msa='', templates=())],
      bonded_atom_pairs=((('A', 1, 'C'), ('A', 2, 'N')),),
      bonded_atom_types=('covale',), bonded_atom_orders=(order,))
  assert folding_input.Input.from_json(original.to_json()) == original
