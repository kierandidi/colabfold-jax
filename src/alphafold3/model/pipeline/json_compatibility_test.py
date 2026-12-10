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


@pytest.mark.parametrize('model', ['intellifold2', 'chai1', 'rosettafold3'])
def test_unsupported_rna_msa_warns_for_json_refuses_for_annotated(model):
  inp = _input([_protein('AAAA'), {'rna': {'id': 'R', 'sequence': 'ACGU',
                                         'unpairedMsa': '>query\nACGU\n>hit\nACGA\n'}}])
  spec = model_registry.get(model)
  model_features.check_constraints_supported(inp, spec)
  with pytest.warns(UserWarning, match='ignores supplied RNA MSAs'):
    prepared = model_features.prepare_input(inp, spec)
  assert prepared.rna_chains[0].unpaired_msa == ''
  assert inp.rna_chains[0].unpaired_msa
  with pytest.raises(ValueError, match='has no encoder for supplied RNA MSAs'):
    model_features.prepare_input(dataclasses.replace(inp, bonds_are_topology=True), spec)
