"""Offline unit tests for dev/oracles/fold_check.py and vendor_native_parity.py."""

import pathlib
import sys

import numpy as np
import pytest

_ORACLES = str(pathlib.Path(__file__).resolve().parent)
if _ORACLES not in sys.path:
  sys.path.insert(0, _ORACLES)

from alphafold3.common import folding_input
import fold_check
import vendor_native_parity

_USER_CCD = """data_ZFC1
_chem_comp.id ZFC1
_chem_comp.name "FoldCheck Test Ligand"
_chem_comp.type NON-POLYMER
_chem_comp.formula "C2 H6"
_chem_comp.pdbx_formal_charge 0
_chem_comp.formula_weight 30.07
_chem_comp.pdbx_synonyms ?
_chem_comp.mon_nstd_parent_comp_id ?
_chem_comp.pdbx_modified_date 2020-01-01
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_aromatic_flag
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_stereo_config
_chem_comp_atom.model_Cartn_x
_chem_comp_atom.model_Cartn_y
_chem_comp_atom.model_Cartn_z
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
ZFC1 C1 C 0 N N N 0.000 0.000 0.000 0.000 0.000 0.000
ZFC1 C2 C 0 N N N 1.540 0.000 0.000 1.540 0.000 0.000
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
_chem_comp_bond.pdbx_stereo_config
ZFC1 C1 C2 SING N N
"""


def test_fold_setup_forwards_user_ccd_and_bond_metadata():
  chains = [
      folding_input.ProteinChain(
          id='A', sequence='ACDE', ptms=[], unpaired_msa='', paired_msa='',
          templates=[]),
      folding_input.Ligand(id='B', ccd_ids=('ZFC1',)),
  ]
  batch, _, _ = fold_check._fold_setup(
      'alphafold3',
      None,
      chains=chains,
      bonded_atom_pairs=[(('A', 2, 'SG'), ('B', 1, 'C1'))],
      bonded_atom_types=('covale',),
      bonded_atom_orders=('sing',),
      user_ccd=_USER_CCD,
  )
  assert int(np.asarray(batch['is_ligand']).sum()) == 2
  assert int(np.asarray(batch['tokens_to_polymer_ligand_bonds:gather_mask']).sum()) > 0


def test_vendor_native_parity_featurise_ours_forwards_user_ccd_and_bond_metadata():
  job = {
      'name': 'fc_user_ccd_bond',
      'modelSeeds': [1],
      'dialect': 'alphafold3',
      'version': 2,
      'userCCD': _USER_CCD,
      'sequences': [
          {'protein': {'id': 'A', 'sequence': 'ACDE', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}},
          {'ligand': {'id': 'B', 'ccdCodes': ['ZFC1']}},
      ],
      'bondedAtomPairs': [[['A', 2, 'SG'], ['B', 1, 'C1']]],
      'bondedAtomTypes': ['covale'],
      'bondedAtomOrders': ['doub'],
  }
  batch, _, _, _ = vendor_native_parity.featurise_ours('alphafold3', job, recycles=0, bf16='none')
  assert int(np.asarray(batch['is_ligand']).sum()) == 2


def test_vendor_native_parity_featurise_ours_preserves_bonded_atom_types():
  # openfold3 drops metalc token bonds while keeping covale token bonds on a
  # nonmetal endpoint, so bondedAtomTypes must survive featurise_ours -> _fold_setup.
  base_job = {
      'name': 'fc_metalc',
      'modelSeeds': [1],
      'dialect': 'alphafold3',
      'version': 2,
      'sequences': [
          {'protein': {'id': 'A', 'sequence': 'CA', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}},
          {'ligand': {'id': 'B', 'ccdCodes': ['EDO']}},
      ],
      'bondedAtomPairs': [[['A', 1, 'SG'], ['B', 1, 'C2']]],
  }
  job_cov = {**base_job, 'bondedAtomTypes': ['covale']}
  job_met = {**base_job, 'bondedAtomTypes': ['metalc']}
  b_cov, _, _, _ = vendor_native_parity.featurise_ours('openfold3', job_cov, recycles=0, bf16='none')
  b_met, _, _, _ = vendor_native_parity.featurise_ours('openfold3', job_met, recycles=0, bf16='none')
  assert (
      int(np.asarray(b_cov['tokens_to_polymer_ligand_bonds:gather_mask']).sum())
      > int(np.asarray(b_met['tokens_to_polymer_ligand_bonds:gather_mask']).sum())
  )
