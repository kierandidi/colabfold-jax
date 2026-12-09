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


@pytest.mark.parametrize('metadata', [None, [], ['doub']])
def test_crosslink_expansion_preserves_optional_bond_metadata(metadata):
  from alphafold3.common import crosslinks
  from alphafold3.constants import decoded_ccd

  pairs = [[['A', 1, 'C'], ['A', 2, 'N']]] if metadata else []
  raw = dict(sequences=[{'protein': {'id': 'A', 'sequence': 'KK'}}],
             crosslinks=[{'name': 'DSS', 'residue_pairs': [[['A', 1], ['A', 2]]]}],
             bondedAtomPairs=pairs, bondedAtomOrders=metadata,
             bondedAtomTypes=None if metadata is None else ['covale'] * len(pairs))
  expanded, dropped = crosslinks.expand_json(raw, decoded_ccd.get_ccd())
  assert not dropped
  assert len(expanded['bondedAtomPairs']) == len(pairs) + 2
  assert expanded['bondedAtomOrders'] == (None if metadata is None else [*metadata, 'sing', 'sing'])
  assert expanded['bondedAtomTypes'] == (None if metadata is None else ['covale'] * (len(pairs) + 2))
