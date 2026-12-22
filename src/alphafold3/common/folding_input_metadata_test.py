"""Authored bond metadata survives JSON and crosslink expansion."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from alphafold3.common import folding_input


@pytest.mark.parametrize('order', ['sing', 'doub', 'trip', '?'])
@pytest.mark.parametrize('topology', [False, True])
def test_json_roundtrip_preserves_bond_metadata(order, topology):
  original = folding_input.Input(
      name='bond_metadata', rng_seeds=(1,),
      chains=[folding_input.ProteinChain(id='A', sequence='AA', ptms=(), unpaired_msa='', paired_msa='', templates=())],
      bonded_atom_pairs=((('A', 1, 'C'), ('A', 2, 'N')),),
      bonded_atom_types=('covale',), bonded_atom_orders=(order,), bonds_are_topology=topology)
  # Public JSON means explicit restraints, even when a caller deliberately
  # supplies an ordinary SINGLE peptide. Internal provenance is not serialized.
  assert folding_input.Input.from_json(original.to_json()) == dataclasses.replace(original, bonds_are_topology=False)


@pytest.mark.parametrize('topology', [False, True])
@pytest.mark.parametrize('metadata', ['default', 'typed', 'reversed'])
def test_to_structure_preserves_bond_types(metadata, topology):
  from alphafold3.constants import chemical_components, mmcif_names
  from alphafold3.model.pipeline import inter_chain_bonds

  covalent = (('A', 2, 'SG'), ('A', 1, 'SG'))
  coordination = (('A', 1, 'SG'), ('Z', 1, 'ZN'))
  pairs, types = (covalent, coordination), ('covale', 'metalc')
  if metadata == 'reversed':
    pairs, types = pairs[::-1], types[::-1]
  inp = folding_input.Input(name='cys_zinc', rng_seeds=(1,),
      chains=(folding_input.ProteinChain(id='A', sequence='CC', ptms=()),
              folding_input.Ligand(id='Z', ccd_ids=('ZN',))),
      bonded_atom_pairs=pairs,
      bonded_atom_types=None if metadata == 'default' else types,
      bonds_are_topology=topology)
  struct = inp.to_structure(chemical_components.Ccd())
  assert tuple(struct.bonds.type) == (('covale', 'covale') if metadata == 'default' else types)
  from_idx, dest_idx = struct.bonds.get_atom_indices(struct.atom_key)
  for field, index in [('chain_id', 0), ('res_id', 1), ('atom_name', 2)]:
    np.testing.assert_array_equal(getattr(struct, field)[from_idx], [a[index] for a, _ in pairs])
    np.testing.assert_array_equal(getattr(struct, field)[dest_idx], [b[index] for _, b in pairs])

  layout = inter_chain_bonds.get_bond_layout(
      bond_threshold=np.inf, struct=struct,
      allowed_chain_types1=(mmcif_names.PROTEIN_CHAIN,),
      allowed_chain_types2=(mmcif_names.PROTEIN_CHAIN, mmcif_names.NON_POLYMER_CHAIN),
      include_bond_types=('covale',), allow_multiple_bonds_per_atom=True,
      include_intra_chain_polymer=True)
  expected = pairs if metadata == 'default' else (covalent,)
  for field, index in [('chain_id', 0), ('res_id', 1), ('atom_name', 2)]:
    np.testing.assert_array_equal(getattr(layout, field), [[a[index], b[index]] for a, b in expected])


@pytest.mark.parametrize('topology', [False, True])
@pytest.mark.parametrize('model', ['chai1', 'boltz2'])
@pytest.mark.parametrize('case', ['peptide', 'reversed', 'gap', 'double', 'unknown', 'missing_order',
                                'cycle', 'disulfide', 'modified', 'ligand', 'interchain', 'coordination'])
def test_model_projects_topology_without_changing_graph(case, model, topology):
  from alphafold3.model.pipeline import model_features

  ids = (3, 9) if case == 'gap' else (1, 2)
  pair = (('A', ids[0], 'C'), ('A', ids[1], 'N'))
  ptms = [('MSE', 1)] if case == 'modified' else []
  chains = [folding_input.ProteinChain(id='A', sequence='CC', ptms=ptms)]
  if case == 'reversed':
    pair = pair[::-1]
  elif case == 'cycle':
    pair = (('A', 2, 'C'), ('A', 1, 'N'))
  elif case == 'disulfide':
    pair = (('A', 1, 'SG'), ('A', 2, 'SG'))
  elif case == 'ligand':
    chains = [folding_input.Ligand(id='L', ccd_ids=['ALA', 'GLY'])]
    pair = (('L', 1, 'C'), ('L', 2, 'N'))
  elif case == 'interchain':
    chains.append(folding_input.ProteinChain(id='B', sequence='CC', ptms=[]))
    pair = (('A', 1, 'C'), ('B', 2, 'N'))
  order = {'double': 'doub', 'unknown': '?'}.get(case, 'sing')
  inp = folding_input.Input(name='projection', rng_seeds=(1,), chains=chains,
      bonded_atom_pairs=(pair,), bonded_atom_orders=None if case == 'missing_order' else (order,),
      bonded_atom_types=('metalc' if case == 'coordination' else 'covale',),
      residue_numbering={'A': ids} if case == 'gap' else None,
      bonds_are_topology=topology)
  original = inp.to_json()
  layout = SimpleNamespace(**{field: np.array([[atom[index]] for atom in pair])
                             for field, index in [('chain_id', 0), ('res_id', 1), ('atom_name', 2)]})
  batch = dict(ref_mask=np.ones((2, 1), bool), token_atoms_layout=layout)
  if model == 'chai1':
    model_features._declared_bond_feature(batch, inp)
    actual = batch['declared_bonds']
  else:
    layout.res_name = np.array([['MSE' if case == 'modified' else 'CYS'], ['CYS']])
    # The shared featurizer already supplies ligand-ligand bonds.
    initial = [(0, 1), (1, 0)] if case == 'ligand' else []
    batch['tokens_to_ligand_ligand_bonds:gather_idxs'] = np.array(initial, dtype=int).reshape(-1, 2)
    batch['tokens_to_ligand_ligand_bonds:gather_mask'] = np.ones((len(initial), 2), bool)
    batch['ligand_ligand_bond_order'] = np.full(len(initial), 5, dtype=int)
    model_features._declared_polymer_bonds(batch, inp, rule='all')
    actual = np.zeros((2, 2), np.float32)
    for edge in batch['tokens_to_ligand_ligand_bonds:gather_idxs']:
      actual[tuple(edge)] = 1
  expected = np.zeros((2, 2), np.float32)
  if case != 'coordination' and not (topology and case in ('peptide', 'reversed', 'gap')):
    expected[0, 1] = 1  # Retained restraints keep their original direction.
    if model == 'boltz2':
      expected[1, 0] = 1
  np.testing.assert_array_equal(actual, expected)
  assert inp.to_json() == original
  assert inp.bonded_atom_pairs == (pair,)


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


def test_template_coordinate_target_survives_json_roundtrip():
  target = folding_input.Template(
      mmcif='data_t\n_atom_site.id 1\n',
      query_to_template_map={0: 0, 1: 1},
      coordinate_target=True,
  )
  ordinary = folding_input.Template(
      mmcif='data_t\n_atom_site.id 1\n',
      query_to_template_map={0: 0},
  )
  assert 'coordinateTarget' not in ordinary.to_dict()
  assert target.to_dict().get('coordinateTarget') is True
  original = folding_input.Input(
      name='coord_target_roundtrip',
      rng_seeds=(1,),
      chains=[
          folding_input.ProteinChain(
              id='A', sequence='AA', ptms=(), unpaired_msa='', paired_msa='',
              templates=(target, ordinary),
          )
      ],
  )
  reloaded = folding_input.Input.from_json(original.to_json())
  assert reloaded == original
  assert [t.coordinate_target for t in reloaded.protein_chains[0].templates] == [True, False]
  with pytest.raises(ValueError, match='coordinateTarget'):
    folding_input.Template.from_dict({
        'mmcif': 'data_t\n_atom_site.id 1\n',
        'queryIndices': [0],
        'templateIndices': [0],
        'coordinateTarget': 'yes',
    })
