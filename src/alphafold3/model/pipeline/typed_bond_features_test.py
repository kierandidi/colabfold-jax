"""Typed declared chemistry reaches model-consumed bond features without coercion."""
import dataclasses

import numpy as np
import pytest
from alphafold3.common import folding_input as fi
from alphafold3.constants import decoded_ccd
from alphafold3.data.featurisation import featurise_input
from alphafold3.model import feat_batch, model_config, model_registry
from alphafold3.model.components import utils
from alphafold3.model.network import evoformer
from alphafold3.model.pipeline import model_features


def _features(inp, model):
  spec = model_registry.get(model)
  prepared = model_features.prepare_input(inp, spec)
  ccd = decoded_ccd.get_ccd(user_ccd=prepared.user_ccd)
  def raw():
    return featurise_input(prepared, ccd, buckets=(64,), **model_registry.featurise_kwargs(spec))
  np.random.seed(7)
  batch = model_features.apply(raw()[0], spec, fold_input=prepared,
      refeaturise=raw, has_msa=False, seed=7)
  layout = batch['token_atoms_layout'].item()
  tokens = {(str(layout.chain_id[t, s]), int(layout.res_id[t, s]), str(layout.atom_name[t, s])): int(t)
            for t, s in zip(*np.nonzero(batch['ref_mask']))}
  typed = feat_batch.Batch.from_data_dict(utils.remove_invalidly_typed_feats(batch))
  if model == 'chai1':
    matrix = batch['declared_bonds']
  elif model == 'bioemu2':
    mapping = np.asarray(batch['bioemu2/af3_token'])
    tokens = {key: int(mapping[t]) for key, t in tokens.items()}
    matrix = np.asarray(batch['bioemu2/token_bonds'])[..., 0]
  else:
    family = spec.family
    matrix = np.asarray(evoformer.token_bond_matrix(typed,
        symmetrize=family in (*model_config.OPENFOLD3_LINEAGE,
                             *model_config.SYMMETRIC_TOKEN_BONDS,
                             *model_config.SYMMETRIC_UNLINKED_TOKEN_BONDS),
        link_atomised_residues=family in model_config.SYMMETRIC_TOKEN_BONDS))
  return batch, typed, tokens, matrix


@pytest.mark.parametrize('model', ['protenix1', 'protenix2', 'mol1', 'opendde',
    'opendde_v2', 'boltz2', 'chai1', 'bioemu2'])
@pytest.mark.parametrize('modified', [False, True])
@pytest.mark.parametrize('metadata', ['default', 'covale', 'metalc'])
@pytest.mark.parametrize('topology,reverse', [(False, False), (True, True)])
def test_coordination_is_not_a_covalent_feature(model, modified, metadata, topology, reverse):
  control = (('A', 4, 'SG'), ('L', 1, 'C2'))
  target = (('A', 2, 'O1P') if modified else ('A', 1, 'SG'), ('Z', 1, 'ZN'))
  pairs, types = (control, target), ('covale', metadata)
  orders = ('sing', '?')
  if reverse:
    pairs = tuple(pair[::-1] for pair in pairs[::-1])
    types, orders = types[::-1], orders[::-1]
  inp = fi.Input(name='typed_bonds', rng_seeds=(7,), chains=(
      fi.ProteinChain(id='A', sequence='CSAC', ptms=(('SEP', 2),) if modified else (),
                      unpaired_msa='', paired_msa='', templates=()),
      fi.Ligand(id='Z', ccd_ids=('ZN',)),
      fi.Ligand(id='L', ccd_ids=('EDO',))), bonded_atom_pairs=pairs,
      bonded_atom_types=None if metadata == 'default' else types,
      bonded_atom_orders=orders, bonds_are_topology=topology)
  original = inp.to_json()
  batch, _, tokens, matrix = _features(inp, model)
  a, b = (tokens[atom] for atom in target)
  assert bool(matrix[a, b] or matrix[b, a]) == (metadata != 'metalc')
  a, b = (tokens[atom] for atom in control)
  assert matrix[a, b] or matrix[b, a]
  if topology:
    output = batch['empty_output_struc'].item()
    links = {frozenset((a['chain_id'], int(a['res_id']), a['atom_name']) for a in (left, right)): info['type']
             for left, right, info in output.iter_bonds()}
    assert links[frozenset(target)] == ('covale' if metadata == 'default' else metadata)
  assert inp.to_json() == original


@pytest.mark.parametrize('model', ['alphafold3', 'helixfold3', 'intellifold2'])
@pytest.mark.parametrize('polymer', [False, True])
def test_annotated_output_preserves_coordination(model, polymer):
  chain = (fi.ProteinChain(id='L', sequence='CA', ptms=(),
                          unpaired_msa='', paired_msa='', templates=()) if polymer
           else fi.Ligand(id='L', ccd_ids=('EDO',)))
  pair = (('L', 1, 'SG' if polymer else 'O1'), ('Z', 1, 'ZN'))
  inp = fi.Input(name='output_coordination', rng_seeds=(7,),
      chains=(chain, fi.Ligand(id='Z', ccd_ids=('ZN',))),
      bonded_atom_pairs=(pair,), bonded_atom_types=('metalc',), bonds_are_topology=True)
  batch, _, tokens, matrix = _features(inp, model)
  left, right = (tokens[e] for e in pair)
  assert not matrix[left, right] and not matrix[right, left]
  output = batch['empty_output_struc'].item()
  links = list(output.iter_bonds())
  assert len(links) == 1 and links[0].bond_info['type'] == 'metalc'
  assert tuple((a['chain_id'], int(a['res_id']), a['atom_name']) for a in links[0][:2]) == pair


@pytest.mark.parametrize('model', ['openfold3', 'openbind0', 'rosettafold3'])
@pytest.mark.parametrize('kind', ['covale', 'metalc'])
@pytest.mark.parametrize('reverse', [False, True])
def test_bond_dependent_atomization_uses_the_vendor_projection(model, kind, reverse):
  # A nonmetal endpoint ensures OF3's metal-element filter cannot hide a
  # missing bond-type filter. RF3's supplied-AtomArray path keeps adjacency.
  pair = (('A', 1, 'SG'), ('L', 1, 'C2'))
  if reverse:
    pair = pair[::-1]
  inp = fi.Input(name='atomization_projection', rng_seeds=(7,), chains=(
      fi.ProteinChain(id='A', sequence='CA', ptms=(),
                      unpaired_msa='', paired_msa='', templates=()),
      fi.Ligand(id='L', ccd_ids=('EDO',))), bonded_atom_pairs=(pair,),
      bonded_atom_types=(kind,), bonds_are_topology=True)
  batch, _, tokens, matrix = _features(inp, model)
  residue_tokens = {t for (c, r, _), t in tokens.items() if c == 'A' and r == 1}
  retained = kind == 'covale' or model == 'rosettafold3'
  assert (len(residue_tokens) > 1) == retained
  left, right = (tokens[e] for e in pair)
  assert bool(matrix[left, right] or matrix[right, left]) == retained
  if model == 'rosettafold3':
    assert batch['asym_id'][tokens['A', 1, 'SG']] == batch['asym_id'][tokens['L', 1, 'C2']]
    assert batch['asym_id'][tokens['A', 2, 'CA']] != batch['asym_id'][tokens['L', 1, 'C2']]


@pytest.mark.parametrize('model', ['protenix2', 'mol1', 'opendde', 'opendde_v2'])
@pytest.mark.parametrize('kind', ['covale', 'metalc'])
def test_free_residue_policy_ignores_coordination(model, kind):
  inp = fi.Input(name='free_residue_projection', rng_seeds=(7,), chains=(
      fi.Ligand(id='L', ccd_ids=('GLU',)), fi.Ligand(id='Z', ccd_ids=('ZN',))),
      bonded_atom_pairs=((('L', 1, 'OE1'), ('Z', 1, 'ZN')),),
      bonded_atom_types=(kind,), bonds_are_topology=True)
  batch, _, tokens, matrix = _features(inp, model)
  residue_tokens = {t for (c, _, _), t in tokens.items() if c == 'L'}
  # OpenDDE atomises free amino-acid ligands (no free_residue_one_token); models with
  # free_residue_one_token (Protenix-2/Mol-1, and HelixFold3 once enabled) keep
  # unbonded/metal-coordinated free residues on one token.
  if model in ('opendde', 'opendde_v2'):
    assert not model_registry.get(model).featurise.get('free_residue_one_token')
  one_tok = kind == 'metalc' and bool(
      model_registry.get(model).featurise.get('free_residue_one_token'))
  assert (len(residue_tokens) == 1) == one_tok
  left, right = tokens['L', 1, 'OE1'], tokens['Z', 1, 'ZN']
  assert bool(matrix[left, right] or matrix[right, left]) == (kind == 'covale')


@pytest.mark.parametrize('kind', ['covale', 'metalc'])
def test_leaving_atom_warning_uses_only_covalent_bonds(kind, monkeypatch):
  from absl import logging
  inp = fi.Input(name='leaving_warning_projection', rng_seeds=(7,), chains=(
      fi.Ligand(id='L', ccd_ids=('NAG',)), fi.Ligand(id='Z', ccd_ids=('ZN',))),
      bonded_atom_pairs=((('L', 1, 'C1'), ('Z', 1, 'ZN')),), bonded_atom_types=(kind,))
  # Explicitly retain O1 so both bond types exercise the warning's covalent
  # projection, independently of featuriser global state and glycan filtering.
  ccd = decoded_ccd.get_ccd()
  batch = featurise_input(inp, ccd, buckets=(64,), drop_ligand_leaving_atoms=False)[0]
  layout = batch['token_atoms_layout'].item()
  assert np.any((layout.atom_name == 'O1') & (layout.chain_id == 'L') & batch['ref_mask'])
  warnings = []
  monkeypatch.setattr(logging, 'warning', lambda *args, **kwargs: warnings.append(args))
  model_features._check_ccd_leaving(batch, inp)
  assert bool(warnings) == (kind == 'covale')


@pytest.mark.parametrize('kind', ['covale', 'metalc'])
@pytest.mark.parametrize('polymer', [False, True])
def test_rf3_retained_coordination_reaches_token_adjacency(kind, polymer):
  chain = (fi.ProteinChain(id='L', sequence='CA', ptms=(),
                          unpaired_msa='', paired_msa='', templates=()) if polymer
           else fi.Ligand(id='L', ccd_ids=('EDO',)))
  target = (('L', 1, 'SG' if polymer else 'O1'), ('Z', 1, 'ZN'))
  inp = fi.Input(name='rf3_supplied_adjacency', rng_seeds=(7,),
      chains=(chain, fi.Ligand(id='Z', ccd_ids=('ZN',))),
      bonded_atom_pairs=(target,), bonded_atom_types=(kind,), bonds_are_topology=True)
  _, _, tokens, matrix = _features(inp, 'rosettafold3')
  left, right = (tokens[e] for e in target)
  assert matrix[left, right] and matrix[right, left]


@pytest.mark.parametrize('metadata', [None, ('covale',)])
@pytest.mark.parametrize('polymer', [False, True])
@pytest.mark.parametrize('reverse', [False, True])
def test_rf3_json_covalent_gathers_are_not_replayed(metadata, polymer, reverse, monkeypatch):
  chain = (fi.ProteinChain(id='A', sequence='CA', ptms=(),
                          unpaired_msa='', paired_msa='', templates=()) if polymer
           else fi.Ligand(id='A', ccd_ids=('EDO',)))
  pair = (('A', 1, 'SG' if polymer else 'O1'), ('L', 1, 'C2'))
  if reverse:
    pair = pair[::-1]
  inp = fi.Input(name='rf3_json_covalent', rng_seeds=(7,),
      chains=(chain, fi.Ligand(id='L', ccd_ids=('EDO',))),
      bonded_atom_pairs=(pair,), bonded_atom_types=metadata)
  original = model_features._declared_polymer_bonds
  checked = []
  def check_existing_gathers(batch, fold_input, rule):
    before = {k: np.array(v, copy=True) for k, v in batch.items()
              if k.startswith('tokens_to_') or k.endswith('_bond_order')}
    result = original(batch, fold_input, rule)
    for key, value in before.items():
      np.testing.assert_array_equal(result[key], value, err_msg=key)
    checked.append(True)
    return result
  monkeypatch.setattr(model_features, '_declared_polymer_bonds', check_existing_gathers)
  _, _, tokens, matrix = _features(inp, 'rosettafold3')
  left, right = (tokens[e] for e in pair)
  assert matrix[left, right] and matrix[right, left]
  assert checked


@pytest.mark.parametrize('kind', ['polymer_ligand', 'modified_ligand', 'polymer_polymer'])
@pytest.mark.parametrize('order,expected', [(None, 6), ('?', 6), ('sing', 6), ('doub', 6), ('trip', 6)])
@pytest.mark.parametrize('topology,reverse', [(False, False), (True, True)])
def test_boltz_uses_native_generic_external_bond_order(kind, order, expected, topology, reverse):
  modified = kind == 'modified_ligand'
  pair = ((('A', 2, 'O1P'), ('L', 1, 'C2')) if modified else
          ((('A', 1, 'SG'), ('A', 4, 'SG')) if kind == 'polymer_polymer' else
           (('A', 1, 'SG'), ('L', 1, 'C2'))))
  if reverse:
    pair = pair[::-1]
  inp = fi.Input(name='ordered_bond', rng_seeds=(7,), chains=(
      fi.ProteinChain(id='A', sequence='CSAC', ptms=(('SEP', 2),) if modified else (),
                      unpaired_msa='', paired_msa='', templates=()),
      fi.Ligand(id='L', ccd_ids=('EDO',))), bonded_atom_pairs=(pair,),
      bonded_atom_orders=None if order is None else (order,), bonds_are_topology=topology)
  batch, typed, tokens, _ = _features(inp, 'boltz2')
  matrix = np.asarray(evoformer.token_bond_type_matrix(typed, symmetrize=True))
  a, b = (tokens[atom] for atom in pair)
  assert matrix[a, b] == matrix[b, a] == expected
  assert 'polymer_ligand_bond_order' not in batch
  assert inp.bonded_atom_orders == (None if order is None else (order,))


@pytest.mark.parametrize('kind', ['covale', 'metalc'])
@pytest.mark.parametrize('topology', [False, True])
def test_chai_only_covalent_links_mask_ligand_leaving_atoms(kind, topology):
  inp = fi.Input(name='leaving_group', rng_seeds=(7,), chains=(
      fi.Ligand(id='L', ccd_ids=('NAG',)), fi.Ligand(id='Z', ccd_ids=('ZN',))),
      bonded_atom_pairs=((('L', 1, 'C1'), ('Z', 1, 'ZN')),),
      bonded_atom_types=(kind,), bonds_are_topology=topology)
  batch, _, _, _ = _features(inp, 'chai1')
  layout = batch['token_atoms_layout'].item()
  leaving = (layout.chain_id == 'L') & (layout.atom_name == 'O1')
  assert leaving.sum() == 1
  assert batch['ref_mask'][leaving].all()
  assert bool(batch['pred_dense_atom_mask'][leaving].all()) == (kind == 'metalc')


@pytest.mark.parametrize('model', ['alphafold3', 'intellifold2', 'helixfold3', 'openfold3'])
@pytest.mark.parametrize('topology', [False, True])
@pytest.mark.parametrize('ids', [(1, 2, 3), (2, 19, 20)])
def test_mse_tokens_and_backbone_follow_authored_numbering(model, topology, ids):
  pairs = ((('A', ids[0], 'C'), ('A', ids[1], 'N')),
           (('A', ids[1], 'C'), ('A', ids[2], 'N')))
  inp = fi.Input(name='mse_numbering', rng_seeds=(7,), chains=(
      fi.ProteinChain(id='A', sequence='GMA', ptms=(('MSE', 2),),
                      unpaired_msa='', paired_msa='', templates=()),),
      bonded_atom_pairs=pairs, bonded_atom_orders=('sing', 'sing'),
      bonds_are_topology=topology,
      residue_numbering={'A': ids}, model_residue_numbering={'A': (1, 2, 3)})
  original = inp.to_json()
  _, _, tokens, matrix = _features(inp, model)
  gly_tokens = {t for (c, r, _), t in tokens.items() if c == 'A' and r == ids[0]}
  mse_tokens = {t for (c, r, _), t in tokens.items() if c == 'A' and r == ids[1]}
  assert len(gly_tokens) == 1
  # helixfold3 & openfold3 atomise MSE unconditionally; intellifold2 maps MSE -> MET (1 token);
  # alphafold3 keeps MSE on 1 token unless authored topology bonds atomise it.
  expected_atomised = (model in ('helixfold3', 'openfold3')
                       or (topology and model == 'alphafold3'))
  assert (len(mse_tokens) > 1) == expected_atomised
  if topology:
    for left, right in pairs:
      a, b = tokens[left], tokens[right]
      assert bool(matrix[a, b] or matrix[b, a]) == (model in ('alphafold3', 'helixfold3'))
  assert inp.to_json() == original


@pytest.mark.parametrize('model', ['esmfold2', 'esmfold2_fast', 'boltz2', 'chai1'])
@pytest.mark.parametrize('dna', [False, True])
@pytest.mark.parametrize('ids', [(1, 2, 3), (4, 8, 12)])
@pytest.mark.parametrize('topology', [False, True])
@pytest.mark.parametrize('modified', [False, True])
def test_nucleic_backbone_projection(model, dna, ids, topology, modified):
  mods = (('5HC' if dna else 'PSU', 2),) if modified else ()
  chain = (fi.DnaChain(id='A', sequence='TCT', modifications=mods) if dna else
           fi.RnaChain(id='A', sequence='UUU', modifications=mods, unpaired_msa=''))
  pairs = ((('A', ids[1], 'P'), ('A', ids[0], "O3'")),
           (('A', ids[1], "O3'"), ('A', ids[2], 'P')),
           (('A', ids[0], 'C5'), ('A', ids[2], 'C5')))
  inp = fi.Input(name='nucleic_topology', rng_seeds=(7,), chains=(chain,),
      bonded_atom_pairs=pairs, bonded_atom_orders=('sing',) * 3,
      bonds_are_topology=topology, residue_numbering={'A': ids},
      model_residue_numbering={'A': (1, 2, 3)})
  original = inp.to_json()
  _, _, tokens, matrix = _features(inp, model)
  for index, (left, right) in enumerate(pairs):
    a, b = tokens[left], tokens[right]
    assert bool(matrix[a, b]) == (index == 2 or not topology or modified)
    assert matrix[b, a] == (0 if model == 'chai1' else matrix[a, b])
  # Native sequence input plus the real crosslink has the same model features.
  if topology and not modified:
    control = dataclasses.replace(inp, bonded_atom_pairs=pairs[2:],
        bonded_atom_orders=('sing',), bonds_are_topology=False)
    np.testing.assert_array_equal(matrix, _features(control, model)[3])
  assert inp.to_json() == original


@pytest.mark.parametrize('model', ['alphafold3', 'intellifold2', 'helixfold3', 'boltz2', 'chai1'])
@pytest.mark.parametrize('kind', ['protein', 'rna', 'dna'])
def test_annotated_backbone_keeps_plain_sequence_atom_features(model, kind, monkeypatch):
  from absl import logging
  warnings = []
  monkeypatch.setattr(logging, 'warning', lambda message, *args: warnings.append(message))
  chain = (fi.ProteinChain(id='A', sequence='GIVT', ptms=(), unpaired_msa='', paired_msa='', templates=())
           if kind == 'protein' else fi.RnaChain(id='A', sequence='ACGU', modifications=(), unpaired_msa='')
           if kind == 'rna' else fi.DnaChain(id='A', sequence='ACGT', modifications=()))
  names = ('C', 'N') if kind == 'protein' else ("O3'", 'P')
  plain = fi.Input(name='backbone', chains=(chain,), rng_seeds=(7,))
  annotated = dataclasses.replace(plain, bonds_are_topology=True,
      bonded_atom_pairs=tuple((('A', i, names[0]), ('A', i+1, names[1])) for i in range(1,4)),
      bonded_atom_orders=('sing',)*3)
  before, *_ = _features(plain, model)
  after, *_ = _features(annotated, model)
  for key, value in before.items():
    if hasattr(value, 'dtype') and value.dtype.kind != 'O':
      np.testing.assert_array_equal(after[key], value, err_msg=key)
  assert not any('declared-bond leaving atoms still present' in warning for warning in warnings)


@pytest.mark.parametrize('kind', ['covale', 'metalc'])
@pytest.mark.parametrize('reverse', [False, True])
def test_rf3_backbone_declarations_do_not_reassign_ligand_units(kind, reverse):
  link = (('A', 2, 'SG'), ('L', 1, 'C2'))
  inp = fi.Input(name='rf3_backbone_units', rng_seeds=(7,), chains=(
      fi.ProteinChain(id='A', sequence='ACA', ptms=(),
                      unpaired_msa='', paired_msa='', templates=()),
      fi.Ligand(id='L', ccd_ids=('EDO',))), bonded_atom_pairs=(link,),
      bonded_atom_types=(kind,), bonded_atom_orders=('sing',), bonds_are_topology=True)
  baseline, _, _, bonds = _features(inp, 'rosettafold3')
  pairs = ((('A', 1, 'C'), ('A', 2, 'N')), (('A', 2, 'C'), ('A', 3, 'N')), link)
  types = ('covale', 'covale', kind)
  if reverse:
    pairs, types = tuple(pair[::-1] for pair in pairs[::-1]), types[::-1]
  annotated = dataclasses.replace(inp, bonded_atom_pairs=pairs,
      bonded_atom_types=types, bonded_atom_orders=('sing',) * len(pairs))
  actual, _, _, actual_bonds = _features(annotated, 'rosettafold3')
  for key in ('asym_id', 'sym_id', 'entity_id'):
    np.testing.assert_array_equal(actual[key], baseline[key], err_msg=key)
  np.testing.assert_array_equal(actual_bonds, bonds)
