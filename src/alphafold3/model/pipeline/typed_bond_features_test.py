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
    'opendde_v2', 'boltz2', 'chai1', 'bioemu2', 'intellifold2'])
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


@pytest.mark.parametrize('model', ['protenix1', 'protenix2', 'mol1', 'opendde', 'opendde_v2', 'helixfold3'])
@pytest.mark.parametrize('kind', ['covale', 'metalc'])
def test_free_residue_policy_ignores_coordination(model, kind):
  inp = fi.Input(name='free_residue_projection', rng_seeds=(7,), chains=(
      fi.Ligand(id='L', ccd_ids=('GLU',)), fi.Ligand(id='Z', ccd_ids=('ZN',))),
      bonded_atom_pairs=((('L', 1, 'OE1'), ('Z', 1, 'ZN')),),
      bonded_atom_types=(kind,), bonds_are_topology=True)
  batch, _, tokens, matrix = _features(inp, model)
  residue_tokens = {t for (c, _, _), t in tokens.items() if c == 'L'}
  assert (len(residue_tokens) == 1) == (kind == 'metalc')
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
  # helixfold3 and openfold3 atomise MSE (their tokenisers know the 20 standard residues), intellifold2 folds it as
  # MET (its parser, and AF3's own mmCIF reader it parses with, turn MSE into MET), AF3 one MSE token
  # (mse_featurisation_test.py has each against its stock featuriser)
  assert (len(mse_tokens) > 1) == (model in ('helixfold3', 'openfold3') or
                                   (topology and model != 'intellifold2'))
  if topology:
    for left, right in pairs:
      a, b = tokens[left], tokens[right]
      # a peptide link to an atomised residue is a token bond; intellifold2's MET is a plain residue again
      assert bool(matrix[a, b] or matrix[b, a]) == (model not in ('openfold3', 'intellifold2'))
  assert inp.to_json() == original


@pytest.mark.parametrize('model', ['esmfold2', 'esmfold2_fast', 'boltz2', 'chai1', 'intellifold2'])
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

def test_helixfold3_free_standard_residue_features():
  """Stock PaddleHelix keeps any STANDARD_LIST ligand on one token with is_ligand=1."""
  from alphafold3.constants import helixfold3_conformers
  from alphafold3.model import confidences
  inp = fi.Input(name='hf3_free_std', rng_seeds=(7,), chains=(
      fi.ProteinChain(
          id='A', sequence='ACDEF', ptms=(),
          unpaired_msa='>q\nACDEF\n>h1\nACDEW\n>h2\nGCDEF\n',
          paired_msa='', templates=()),
      fi.Ligand(id='L', ccd_ids=('EDO',)),
      fi.Ligand(id='W', ccd_ids=('TRP',)),
      fi.Ligand(id='R', ccd_ids=('A',)),
      fi.Ligand(id='D', ccd_ids=('DA',)),
  ))
  spec = model_registry.get('helixfold3')
  prepared = model_features.prepare_input(inp, spec)
  ccd = decoded_ccd.get_ccd(user_ccd=prepared.user_ccd)
  def raw():
    return featurise_input(prepared, ccd, buckets=(64,), **model_registry.featurise_kwargs(spec))
  np.random.seed(7)
  batch = model_features.apply(
      raw()[0], spec, fold_input=prepared, refeaturise=raw,
      has_msa=model_features.input_has_msa(prepared), seed=7)
  layout = batch['token_atoms_layout'].item()
  n_tok = int(batch['seq_mask'].sum())
  # 5 protein + 4 EDO atoms + 1 TRP + 1 A + 1 DA = 12 tokens.
  assert n_tok == 12
  # Ligand chain order is preserved after protein.
  assert list(layout.chain_id[:n_tok, 0]) == ['A'] * 5 + ['L'] * 4 + ['W', 'R', 'D']
  conformers = helixfold3_conformers.as_conformers()
  live = np.flatnonzero(batch['msa_mask'].any(-1))
  assert len(live) == 3
  for tok, code, expected_aatype, expected_atoms, keep_atom in (
      (9, 'TRP', 17, 15, 'OXT'),
      (10, 'A', 22, 23, 'OP3'),
      (11, 'DA', 26, 22, 'OP3'),
  ):
    assert int(batch['aatype'][tok]) == expected_aatype
    assert int(batch['is_ligand'][tok]) == 1
    assert int(batch['is_protein'][tok]) == 0
    assert int(batch['is_rna'][tok]) == 0
    assert int(batch['is_dna'][tok]) == 0
    mask = batch['ref_mask'][tok].astype(bool)
    assert int(mask.sum()) == expected_atoms
    names = list(layout.atom_name[tok, mask])
    assert keep_atom in names
    assert np.any(batch['ref_atom_name_chars'][tok, mask])
    ref_names, ref_coords = conformers[code]
    ref_map = dict(zip(ref_names, ref_coords, strict=True))
    expected_pos = np.stack([ref_map[n] for n in names], axis=0)
    np.testing.assert_allclose(batch['ref_pos'][tok, mask], expected_pos, atol=1e-6)
    assert int(batch['msa'][live[0], tok]) == expected_aatype
    np.testing.assert_array_equal(batch['msa'][live[1:], tok], 21)
    assert float(batch['deletion_mean'][tok]) == 0.0
    np.testing.assert_array_equal(batch['deletion_matrix'][live, tok], 0)
    assert float(batch['profile'][tok, 21]) == 1.0
    assert float(batch['profile'][tok].sum()) == 1.0
    np.testing.assert_array_equal(batch['template_aatype'][:, tok], 21)
  # Normal non-standard ligand EDO remains atomized with blank ref_atom_name_chars.
  assert not np.any(batch['ref_atom_name_chars'][5:9])
  # Output writer keeps non-polymer chain_type and OXT/OP3 on free standard ligands.
  written = confidences.helixfold3_written_atoms(batch['empty_output_struc'].item())
  for cid, atom in (('W', 'OXT'), ('R', 'OP3'), ('D', 'OP3')):
    assert np.all(written.chain_type[written.chain_id == cid] == 'non-polymer')
    assert np.any((written.chain_id == cid) & (written.atom_name == atom))


@pytest.mark.parametrize('topology', [False, True])
def test_helixfold3_keeps_all_ccd_heavy_atoms_on_modified_and_glycans(topology):
  """HelixFold3 keeps OXT/OP3 on modified polymer links and O1 on linked glycans."""
  prot = fi.ProteinChain(
      id='A', sequence='GSTDN', ptms=(('SEP', 2), ('TPO', 3)),
      unpaired_msa='', paired_msa='', templates=())
  rna = fi.RnaChain(
      id='R', sequence='AUU', modifications=(('PSU', 2),), unpaired_msa='')
  gly = fi.Ligand(id='G', ccd_ids=('NAG',))
  pairs = (
      (('A', 1, 'C'), ('A', 2, 'N')),
      (('A', 2, 'C'), ('A', 3, 'N')),
      (('A', 3, 'C'), ('A', 4, 'N')),
      (('A', 4, 'C'), ('A', 5, 'N')),
      (('R', 1, "O3'"), ('R', 2, 'P')),
      (('R', 2, "O3'"), ('R', 3, 'P')),
      (('A', 5, 'ND2'), ('G', 1, 'C1')),
  ) if topology else ((('A', 5, 'ND2'), ('G', 1, 'C1')),)
  inp = fi.Input(
      name='hf3_keep_all', rng_seeds=(7,), chains=(prot, rna, gly),
      bonded_atom_pairs=pairs, bonded_atom_orders=('sing',) * len(pairs),
      bonds_are_topology=topology)
  batch, _, tokens, _ = _features(inp, 'helixfold3')
  for res in range(1, 6):
    assert ('A', res, 'OXT') in tokens, f'Missing OXT on protein residue A:{res}'
  for res in range(1, 4):
    assert ('R', res, 'OP3') in tokens, f'Missing OP3 on RNA residue R:{res}'
  assert ('G', 1, 'O1') in tokens, 'Missing O1 on linked glycan G:NAG1'
  assert int(batch['seq_mask'].sum()) == 64


@pytest.mark.parametrize('topology', [False, True])
def test_intellifold2_declared_polymer_bonds(topology):
  disulfide = (('A', 2, 'SG'), ('A', 7, 'SG'))
  inp = fi.Input(name='if2_disulfide', rng_seeds=(7,), chains=(
      fi.ProteinChain(id='A', sequence='ACDEFGC', ptms=(),
                      unpaired_msa='', paired_msa='', templates=()),),
      bonded_atom_pairs=(disulfide,), bonded_atom_orders=('sing',),
      bonds_are_topology=topology)
  _, _, tokens, matrix = _features(inp, 'intellifold2')
  a, b = tokens[disulfide[0]], tokens[disulfide[1]]
  assert matrix[a, b] and matrix[b, a]
  if topology:
    backbone = (('A', 1, 'C'), ('A', 2, 'N'))
    canonical = fi.Input(name='if2_canonical', rng_seeds=(7,), chains=(
        fi.ProteinChain(id='A', sequence='CC', ptms=(),
                        unpaired_msa='', paired_msa='', templates=()),),
        bonded_atom_pairs=(backbone,), bonded_atom_orders=('sing',),
        bonds_are_topology=True,
        residue_numbering={'A': (1, 2)}, model_residue_numbering={'A': (1, 2)})
    _, _, tok_c, mat_c = _features(canonical, 'intellifold2')
    ca, cb = tok_c[backbone[0]], tok_c[backbone[1]]
    assert not mat_c[ca, cb] and not mat_c[cb, ca]
    gapped = dataclasses.replace(canonical, model_residue_numbering={'A': (1, 5)})
    _, _, tok_g, mat_g = _features(gapped, 'intellifold2')
    ga, gb = tok_g[backbone[0]], tok_g[backbone[1]]
    assert mat_g[ga, gb] and mat_g[gb, ga]


@pytest.mark.parametrize('topology', [False, True])
def test_intellifold2_annotated_modified_nucleotide_keeps_op3(topology):
  pairs = ((('A', 1, "O3'"), ('A', 2, 'P')), (('A', 2, "O3'"), ('A', 3, 'P')))
  inp = fi.Input(name='if2_5hc_op3', rng_seeds=(7,), chains=(
      fi.DnaChain(id='A', sequence='TCT', modifications=(('5HC', 2),)),),
      bonded_atom_pairs=pairs, bonded_atom_orders=('sing', 'sing'),
      bonds_are_topology=topology)
  _, _, tokens_if2, _ = _features(inp, 'intellifold2')
  assert ('A', 2, 'OP3') in tokens_if2
  if topology:
    _, _, tokens_af3, _ = _features(inp, 'alphafold3')
    assert ('A', 2, 'OP3') not in tokens_af3


@pytest.mark.parametrize('reverse', [False, True])
def test_rf3_ligand_copies_follow_unit_order(reverse):
  # AtomWorks numbers A, L, M in that order after both residues have moved.
  pairs = ((('A', 2, 'SG'), ('M', 1, 'C2')), (('A', 4, 'SG'), ('L', 1, 'C2')))
  if reverse:
    pairs = tuple(pair[::-1] for pair in pairs[::-1])
  inp = fi.Input(name='rf3_copies', rng_seeds=(7,), chains=(
      fi.ProteinChain(id='A', sequence='ACACA', ptms=(),
                      unpaired_msa='', paired_msa='', templates=()),
      fi.Ligand(id='L', ccd_ids=('EDO',)), fi.Ligand(id='M', ccd_ids=('EDO',))),
      bonded_atom_pairs=pairs, bonded_atom_types=('covale',) * 2,
      bonded_atom_orders=('sing',) * 2, bonds_are_topology=True)
  batch, _, _, _ = _features(inp, 'rosettafold3')
  layout = batch['token_atoms_layout'].item()
  for residue, copy in enumerate((1, 3, 1, 2, 1), start=1):
    mask = (layout.chain_id[:, 0] == 'A') & (layout.res_id[:, 0] == residue)
    assert mask.any()
    assert np.all(batch['sym_id'][mask] == copy)


@pytest.mark.parametrize('model', ['intellifold2', 'boltz2'])
@pytest.mark.parametrize('reverse', [False, True])
def test_explicit_backbone_link_across_crop_gap(model, reverse):
  # Only the second pair spans a gap. The authored numbers alone are
  # insufficient to tell which link is implicit in the cropped sequence.
  chain = fi.ProteinChain(id='A', sequence='GMA', ptms=(), unpaired_msa='',
                          paired_msa='', templates=())
  pairs = ((('A', 2, 'C'), ('A', 19, 'N')), (('A', 19, 'C'), ('A', 20, 'N')))
  if reverse:
    pairs = tuple(pair[::-1] for pair in pairs)
  inp = fi.Input(name='retained_link', rng_seeds=(7,), chains=(chain,),
      residue_numbering={'A': (2, 19, 20)}, model_residue_numbering={'A': (1, 2, 9)},
      bonded_atom_pairs=pairs, bonded_atom_orders=('sing', 'sing'), bonds_are_topology=True)
  assert model_features._restraint_bond_pairs(inp) == pairs[1:]
  _, _, tokens, matrix = _features(inp, model)
  for index, pair in enumerate(pairs):
    a, b = (tokens[atom] for atom in pair)
    assert bool(matrix[a, b]) == bool(matrix[b, a]) == (index == 1)
