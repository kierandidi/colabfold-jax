"""Regression tests for OpenFold3/OpenBind0: metal bond leak, free standard-residue ligand bonds, <=4-token templates,
and the paired query row on a full MSA table."""
from __future__ import annotations

import json

import numpy as np
import pytest

from alphafold3.common import folding_input
from alphafold3.constants import decoded_ccd
from alphafold3.data import featurisation
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features


_SHORT_CIF = (
    'data_t\n'
    '_entity.id 1\n_entity.type polymer\n'
    '_entity_poly.entity_id 1\n_entity_poly.type polypeptide(L)\n_entity_poly.pdbx_strand_id A\n'
    'loop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n'
    '1 1 ALA\n1 2 SEP\n1 3 ASP\n1 4 GLY\n'
    'loop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n'
    '_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n'
    '_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n'
    '_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n'
    '_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n'
    '_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n'
    'HETATM 1 N N . SEP A 1 2 ? 0.0 0.0 0.0 1.0 10.0 2 SEP A 1\n'
    'HETATM 2 C CA . SEP A 1 2 ? 1.5 0.0 0.0 1.0 10.0 2 SEP A 1\n'
    'HETATM 3 C C . SEP A 1 2 ? 2.0 1.4 0.0 1.0 10.0 2 SEP A 1\n'
    'HETATM 4 C CB . SEP A 1 2 ? 1.5 -0.5 1.2 1.0 10.0 2 SEP A 1\n'
)


def _featurise_for(job: dict, model: str = 'openbind0'):
  fi = folding_input.Input.from_json(json.dumps(job))
  spec = model_registry.get(model)
  fi = model_features.prepare_input(fi, spec)

  def raw():
    return featurisation.featurise_input(
        fold_input=fi, buckets=None, ccd=decoded_ccd.get_ccd(), **model_registry.featurise_kwargs(spec)
    )

  (batch,) = raw()
  return model_features.apply(batch, spec, fold_input=fi, has_msa=False, seed=1, refeaturise=raw)


def test_openbind0_metal_bond_on_atomized_ptm_does_not_leak_ca_bond():
  job = {
      'name': 'of3_metal_ptm',
      'dialect': 'alphafold3',
      'version': 4,
      'modelSeeds': [1],
      'sequences': [
          {
              'protein': {
                  'id': 'A',
                  'sequence': 'ASDFG',
                  'modifications': [{'ptmType': 'SEP', 'ptmPosition': 2}],
                  'unpairedMsa': '',
                  'pairedMsa': '',
                  'templates': [],
              }
          },
          {'ligand': {'id': 'B', 'ccdCodes': ['ZN']}},
      ],
      'bondedAtomPairs': [[['A', 2, 'O1P'], ['B', 1, 'ZN']]],
  }
  out = _featurise_for(job, 'openbind0')
  asym = np.asarray(out['asym_id'])
  zn_toks = set(np.flatnonzero(asym == 2).tolist())
  assert zn_toks
  for key in ('tokens_to_polymer_ligand_bonds', 'tokens_to_ligand_ligand_bonds'):
    idxs = np.asarray(out[f'{key}:gather_idxs']).reshape(-1, 2)
    mask = np.asarray(out[f'{key}:gather_mask']).astype(bool).reshape(-1, 2).all(-1)
    live = idxs[mask]
    assert not any(int(x) in zn_toks or int(y) in zn_toks for x, y in live), (
        f'Metal bond leaked into {key}: {live.tolist()}'
    )


@pytest.mark.parametrize('model', ['openfold3', 'openbind0'])
def test_openfold3_free_standard_residue_ligand_keeps_ccd_intra_bonds(model):
  job = {
      'name': 'of3_free_std_lig',
      'dialect': 'alphafold3',
      'version': 4,
      'modelSeeds': [1],
      'sequences': [
          {'protein': {'id': 'A', 'sequence': 'ACDEF', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}},
          {'ligand': {'id': 'B', 'ccdCodes': ['ALA']}},
      ],
  }
  out = _featurise_for(job, model)
  asym = np.asarray(out['asym_id'])
  lig_toks = set(np.flatnonzero(asym == 2).tolist())
  assert len(lig_toks) >= 5
  idxs = np.asarray(out['tokens_to_ligand_ligand_bonds:gather_idxs']).reshape(-1, 2)
  mask = np.asarray(out['tokens_to_ligand_ligand_bonds:gather_mask']).astype(bool).reshape(-1, 2).all(-1)
  intra = [(int(x), int(y)) for x, y in idxs[mask] if int(x) in lig_toks and int(y) in lig_toks]
  assert len(intra) >= 8


def test_of3_paired_query_row_keeps_table_depth_when_full():
  # OpenFold3 caps its whole MSA at max_rows, truncating the main block (create_main): a full table keeps its
  # depth and loses its last row, as stock does.
  fi = folding_input.Input(
      name='of3_full_msa',
      rng_seeds=[1],
      chains=[
          folding_input.ProteinChain(
              id='A', sequence='ACDE', ptms=[],
              unpaired_msa='>q\nACDE\n>h1\nGCDE\n',
              paired_msa='>q\nACDE\n>h1\nGCDE\n',
              templates=[],
          ),
      ],
  )
  batch = {
      'asym_id': np.array([1, 1, 1, 1], dtype=np.int32),
      'msa': np.array([[0, 4, 3, 6], [7, 4, 3, 6], [1, 4, 3, 6]], dtype=np.int32),
      'msa_mask': np.ones((3, 4), dtype=bool),
      'deletion_matrix': np.zeros((3, 4), dtype=np.int32),
      'num_alignments': np.asarray(3, dtype=np.int32),
  }
  model_features._of3_paired_query_row(batch, fi)
  assert batch['msa'].shape[0] == 3
  np.testing.assert_array_equal(batch['msa'][0], batch['msa'][1])
  np.testing.assert_array_equal(batch['msa'][-1], [7, 4, 3, 6])


def test_openfold3_short_chain_template_does_not_inject_zombie_modified_residue():
  from alphafold3.model.pipeline import template_policy

  cif = _SHORT_CIF
  fi = folding_input.Input(
      name='of3_short_tpl',
      rng_seeds=[1],
      chains=[
          folding_input.ProteinChain(
              id='A', sequence='ASDG', ptms=[], unpaired_msa='', paired_msa='',
              templates=[folding_input.Template(mmcif=cif, query_to_template_map={0: 0, 1: 1, 2: 2, 3: 3})],
          ),
      ],
  )
  batch = {
      'asym_id': np.array([1, 1, 1, 1], dtype=np.int32),
      'residue_index': np.array([1, 2, 3, 4], dtype=np.int32),
      'template_aatype': np.full((1, 4), 21, dtype=np.int32),
      'template_atom_positions': np.zeros((1, 4, 24, 3), dtype=np.float32),
      'template_atom_mask': np.zeros((1, 4, 24), dtype=np.float32),
  }
  out = template_policy.unknown_restype_templates(batch, fi)
  # Chain has <=4 tokens -> AF3 skipped templates -> must stay all GAP (21), no zombie UNK (20).
  np.testing.assert_array_equal(out['template_aatype'][0], [21, 21, 21, 21])
  assert out['template_atom_mask'].sum() == 0.0


def test_openfold3_four_residues_with_atomised_ptm_still_get_templates_patched():
  # The cutoff is TOKENS (AF3 features.py, OF3 min_n_tokens_per_chain 5): four residues with an atomised SEP are
  # thirteen tokens, so the chain keeps its template and the SEP residue is still patched.
  from alphafold3.model.pipeline import template_policy

  asym = np.array([1] * 13, dtype=np.int32)
  resi = np.array([1] + [2] * 10 + [3, 4], dtype=np.int32)
  fi = folding_input.Input(
      name='of3_ptm_tpl', rng_seeds=[1],
      chains=[folding_input.ProteinChain(id='A', sequence='ASDG', ptms=[('SEP', 2)], unpaired_msa='', paired_msa='',
                                         templates=[folding_input.Template(mmcif=_SHORT_CIF,
                                                                           query_to_template_map={0: 0, 1: 1, 2: 2, 3: 3})])])
  batch = {
      'asym_id': asym, 'residue_index': resi,
      'template_aatype': np.full((1, 13), 21, dtype=np.int32),
      'template_atom_positions': np.zeros((1, 13, 24, 3), dtype=np.float32),
      'template_atom_mask': np.zeros((1, 13, 24), dtype=np.float32),
  }
  out = template_policy.unknown_restype_templates(batch, fi)
  assert (np.asarray(out['template_aatype'][0]) == 20).any()
