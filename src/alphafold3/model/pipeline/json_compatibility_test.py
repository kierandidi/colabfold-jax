"""JSON regression controls independent of annotated-CIF topology semantics."""
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from alphafold3.common import folding_input as fi
from alphafold3.constants import decoded_ccd
from alphafold3.data.featurisation import featurise_input
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features


def _input(sequences, bonds=()):
  return fi.Input.from_json(json.dumps(dict(name='json_control', dialect='alphafold3', version=4,
      modelSeeds=[1], sequences=sequences, bondedAtomPairs=bonds)))


def _protein(sequence, modifications=()):
  return {'protein': dict(id='A', sequence=sequence, modifications=list(modifications),
                          unpairedMsa='', pairedMsa='', templates=[])}


def _batch(inp, model):
  spec = model_registry.get(model)
  inp = model_features.prepare_input(inp, spec)
  return featurise_input(inp, decoded_ccd.get_ccd(user_ccd=inp.user_ccd), buckets=(64, 256, 512),
                         **model_registry.featurise_kwargs(spec))[0]


@pytest.mark.parametrize('model', ['boltz2', 'intellifold2'])
def test_json_rnase_keeps_glycan_oxygen(model):
  path = Path(__file__).resolve().parents[4] / 'examples/rnaseb_glycosylated.json'
  data = json.loads(path.read_text())
  data['sequences'][0]['protein'].update(unpairedMsa='', pairedMsa='', templates=[])
  batch = _batch(fi.Input.from_json(json.dumps(data)), model)
  assert int(batch['seq_mask'].sum()) == 190
  layout = batch['token_atoms_layout'].item()
  assert np.count_nonzero((layout.chain_id == 'B') & (layout.atom_name == 'O1')) == 5


@pytest.mark.parametrize('model', ['alphafold3', 'protenix2'])
def test_json_mse_is_one_token(model):
  inp = _input([_protein('AMAA', [{'ptmType': 'MSE', 'ptmPosition': 2}])])
  assert int(_batch(inp, model)['seq_mask'].sum()) == 4


@pytest.mark.parametrize('modified', [False, True])
@pytest.mark.parametrize('topology', [False, True])
def test_af3_polymer_bond_features_require_explicit_topology(modified, topology):
  mods = [{'ptmType': 'SEP', 'ptmPosition': pos} for pos in (1, 2)] if modified else []
  inp = _input([_protein('SSAA', mods)], [[['A', 1, 'P' if modified else 'OG'],
                                         ['A', 2, 'P' if modified else 'OG']]])
  batch = _batch(dataclasses.replace(inp, bonds_are_topology=topology), 'alphafold3')
  layout = batch['token_atoms_layout'].item()
  residue_ids = layout.res_id[:, 0]
  inter_residue_edges = []
  for prefix in ('tokens_to_polymer_ligand_bonds', 'tokens_to_ligand_ligand_bonds'):
    mask = batch[f'{prefix}:gather_mask'].all(axis=1)
    for left, right in batch[f'{prefix}:gather_idxs'][mask]:
      if residue_ids[left] != residue_ids[right]:
        inter_residue_edges.append((residue_ids[left], residue_ids[right]))
        if modified:
          assert layout.atom_name[left, 0] == layout.atom_name[right, 0] == 'P'
  # Ordinary JSON excludes polymer links; annotated topology retains precisely
  # the authored directed crosslink, including its atomized SEP endpoints.
  assert inter_residue_edges == ([(1, 2)] if topology else [])


@pytest.mark.parametrize('model', ['alphafold3', 'boltz2', 'intellifold2'])
def test_json_polymer_ligand_link_keeps_ligand_leaving_atoms(model):
  inp = _input([_protein('CAAA'), {'ligand': {'id': 'L', 'ccdCodes': ['EDO']}}],
               [[['A', 1, 'SG'], ['L', 1, 'C2']]])
  batch = _batch(inp, model)
  layout = batch['token_atoms_layout'].item()
  assert ((layout.chain_id == 'L') & (layout.atom_name == 'O2')).any()


@pytest.mark.parametrize('model', ['intellifold2', 'chai1'])
def test_unsupported_rna_msa_warns_for_json_refuses_for_annotated(model):
  inp = _input([_protein('AAAA'), {'rna': {'id': 'R', 'sequence': 'ACGU',
                                         'unpairedMsa': '>query\nACGU\n>hit\nACGA\n'}}])
  spec = model_registry.get(model)
  model_features.check_constraints_supported(inp, spec)
  with pytest.warns(UserWarning, match='ignores supplied RNA MSAs'):
    prepared = model_features.prepare_input(inp, spec)
  assert prepared.rna_chains[0].unpaired_msa == inp.rna_chains[0].unpaired_msa
  assert inp.rna_chains[0].unpaired_msa
  with pytest.raises(ValueError, match='has no encoder for supplied RNA MSAs'):
    model_features.prepare_input(dataclasses.replace(inp, bonds_are_topology=True), spec)


@pytest.mark.parametrize('model', [
    'alphafold3', 'protenix1', 'protenix2', 'mol1', 'opendde', 'opendde_v2',
    'intellifold2', 'chai1', 'esmfold2', 'helixfold3', 'bioemu2'])
@pytest.mark.parametrize('topology', [False, True])
def test_modified_polymer_ligand_bond_token_policy(model, topology):
  inp = _input([_protein('GSAKLVEE', [{'ptmType': 'SEP', 'ptmPosition': 2}]),
                {'ligand': {'id': 'L', 'ccdCodes': ['EDO']}}],
               [[['A', 2, 'P'], ['L', 1, 'C2']]])
  batch = _batch(dataclasses.replace(inp, bonds_are_topology=topology), model)
  mask = batch['tokens_to_polymer_ligand_bonds:gather_mask'].all(axis=1)
  edges = batch['tokens_to_polymer_ligand_bonds:gather_idxs'][mask]
  layout = batch['token_atoms_layout'].item()
  assert len(edges) == 1
  assert tuple(layout.atom_name[edges[0], 0]) == ('P' if topology else 'CA', 'C2')


@pytest.mark.parametrize('model', ['chai1', 'rosettafold3'])
def test_json_rna_msa_preserves_model_context(model):
  inp = _input([_protein('GSAKLVEE'), {'rna': {'id': 'R', 'sequence': 'ACGUAC',
      'unpairedMsa': '>query\nACGUAC\n>hit\nACGAAC\n'}}])
  spec = model_registry.get(model)
  prepared = model_features.prepare_input(inp, spec)
  batch = _batch(prepared, model)
  batch = model_features.apply(batch, spec, fold_input=prepared,
                               has_msa=model_features.input_has_msa(prepared), seed=1)
  layout = batch['token_atoms_layout'].item()
  rna = layout.chain_id[:, 0] == 'R'
  assert np.all(batch['msa_mask'][0, rna])
  np.testing.assert_allclose(batch['profile'][rna].sum(axis=1), 1)
  if model == 'chai1':
    assert 'msa_source' in batch
  else:
    assert spec.msa_chain_types == ('protein', 'rna')
    assert np.all(batch['msa_mask'][1, rna])
    assert np.count_nonzero(batch['profile'][rna][3]) == 2
    model_features.prepare_input(dataclasses.replace(inp, bonds_are_topology=True), spec)


@pytest.mark.parametrize('model', ['bioemu2', 'esmfold2'])
@pytest.mark.parametrize('topology', [False, True])
def test_unsupported_templates_are_refused(model, topology):
  protein = _protein('GSAKLVEE')
  protein['protein']['templates'] = [{'mmcif': 'data_unused', 'queryIndices': [0], 'templateIndices': [0]}]
  inp = dataclasses.replace(_input([protein]), bonds_are_topology=topology)
  message = 'has no encoder for supplied structural templates' if topology else 'has no template stack'
  with pytest.raises(ValueError, match=message):
    model_features.prepare_input(inp, model_registry.get(model))


@pytest.mark.parametrize('topology, expected_o1_chains', [
    (True, {'B'}),   # Annotated structure: standalone NAG keeps O1; linked L:0 alias drops O1.
    (False, {'C'}),  # Sequence JSON: preserves upstream AF3 policy.
])
def test_af3_annotated_glycan_links_and_aliases(topology, expected_o1_chains):
  ccd = decoded_ccd.get_ccd()
  nag = ccd['NAG']
  alias_lines = [
      'data_L:0',
      '_chem_comp.id L:0',
      "_chem_comp.name 'NAG alias'",
      "_chem_comp.type 'D-SACCHARIDE'",
      '_chem_comp.mon_nstd_parent_comp_id ?',
      '_chem_comp.one_letter_code ?',
      '_chem_comp.formula ?',
      '_chem_comp.formula_weight 221.21',
      '_chem_comp.pdbx_synonyms ?',
      'loop_',
      '_chem_comp_atom.comp_id',
      '_chem_comp_atom.atom_id',
      '_chem_comp_atom.type_symbol',
      '_chem_comp_atom.charge',
      '_chem_comp_atom.pdbx_leaving_atom_flag',
      '_chem_comp_atom.pdbx_model_Cartn_x_ideal',
      '_chem_comp_atom.pdbx_model_Cartn_y_ideal',
      '_chem_comp_atom.pdbx_model_Cartn_z_ideal',
  ]
  for aid, sym, chg, lv, x, y, z in zip(
      nag['_chem_comp_atom.atom_id'],
      nag['_chem_comp_atom.type_symbol'],
      nag['_chem_comp_atom.charge'],
      nag['_chem_comp_atom.pdbx_leaving_atom_flag'],
      nag['_chem_comp_atom.pdbx_model_Cartn_x_ideal'],
      nag['_chem_comp_atom.pdbx_model_Cartn_y_ideal'],
      nag['_chem_comp_atom.pdbx_model_Cartn_z_ideal'],
      strict=True,
  ):
    alias_lines.append(f'L:0 {aid} {sym} {chg} {lv} {x} {y} {z}')
  alias_lines.extend([
      'loop_',
      '_chem_comp_bond.comp_id',
      '_chem_comp_bond.atom_id_1',
      '_chem_comp_bond.atom_id_2',
      '_chem_comp_bond.value_order',
      '_chem_comp_bond.pdbx_aromatic_flag',
  ])
  for a1, a2, order, arom in zip(
      nag['_chem_comp_bond.atom_id_1'],
      nag['_chem_comp_bond.atom_id_2'],
      nag['_chem_comp_bond.value_order'],
      nag['_chem_comp_bond.pdbx_aromatic_flag'],
      strict=True,
  ):
    alias_lines.append(f'L:0 {a1} {a2} {order} {arom}')
  user_ccd = '\n'.join(alias_lines) + '\n'

  inp = dataclasses.replace(
      _input(
          [
              _protein('NAAAN'),
              {'ligand': {'id': 'B', 'ccdCodes': ['NAG']}},   # standalone
              {'ligand': {'id': 'C', 'ccdCodes': ['L:0']}},   # C1-linked alias
          ],
          [[['A', 1, 'ND2'], ['C', 1, 'C1']]],
      ),
      user_ccd=user_ccd,
      bonds_are_topology=topology,
      residue_type_aliases=(('L:0', 'NAG'),),
  )
  batch = _batch(inp, 'alphafold3')
  layout = batch['token_atoms_layout'].item()
  active = batch['pred_dense_atom_mask'] & (layout.atom_name == 'O1')
  assert set(layout.chain_id[active].tolist()) == expected_o1_chains
