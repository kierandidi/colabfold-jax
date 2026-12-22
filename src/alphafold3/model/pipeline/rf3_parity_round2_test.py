"""Regression tests for RoseTTAFold3 Round-2 featurisation parity fixes."""

import numpy as np
import pytest

from alphafold3.common import folding_input as fi
from alphafold3.constants import decoded_ccd
from alphafold3.data import featurisation
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features


def _featurise_rf3(inp: fi.Input, *, has_msa: bool = False) -> dict[str, np.ndarray]:
  spec = model_registry.get('rosettafold3')
  prepared = model_features.prepare_input(inp, spec)
  ccd = decoded_ccd.get_ccd(user_ccd=prepared.user_ccd)
  (batch,) = featurisation.featurise_input(
      prepared, ccd, buckets=None, **model_registry.featurise_kwargs(spec)
  )
  return model_features.apply(batch, spec, fold_input=prepared, has_msa=has_msa, seed=7)


def _atom_charge(batch: dict[str, np.ndarray], chain_id: str, res_id: int, atom_name: str) -> float:
  layout = batch['token_atoms_layout']
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  mask = (
      np.asarray(batch['ref_mask'], dtype=bool)
      & (layout.chain_id == chain_id)
      & (layout.res_id == res_id)
      & (layout.atom_name == atom_name)
  )
  vals = np.asarray(batch['ref_charge'])[mask]
  assert vals.size == 1, f'expected 1 atom for {chain_id}:{res_id}:{atom_name}, got {vals.size}'
  return float(vals[0])


# Custom chiral modified AA (tetrahedral CA) + heavy-atom-only custom ligand (no H rows).
_CUSTOM_PTM_CIF = """data_ZAA
_chem_comp.id ZAA
_chem_comp.name 'Custom chiral modified AA'
_chem_comp.type 'L-peptide linking'
_chem_comp.mon_nstd_parent_comp_id ALA
_chem_comp.one_letter_code A
_chem_comp.formula 'C3 H6 F N O2'
_chem_comp.formula_weight 107.08
_chem_comp.pdbx_synonyms ?
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
ZAA N   N 0 N  1.200  0.200  0.000
ZAA CA  C 0 N  0.000  0.000  0.000
ZAA C   C 0 N -0.600  1.300  0.200
ZAA O   O 0 N -0.100  2.300 -0.200
ZAA OXT O 0 Y -1.800  1.400  0.700
ZAA CB  C 0 N -0.500 -0.900  1.100
ZAA CG  F 0 N -1.700 -1.300  0.800
ZAA HA  H 0 N -0.200 -0.400 -0.980
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
ZAA N  CA  SING N
ZAA CA C   SING N
ZAA C  O   DOUB N
ZAA C  OXT SING N
ZAA CA CB  SING N
ZAA CB CG  SING N
ZAA CA HA  SING N
"""

_HEAVY_ONLY_LIG_CIF = """data_XG1
_chem_comp.id XG1
_chem_comp.name 'Heavy-atom-only custom ligand'
_chem_comp.type 'NON-POLYMER'
_chem_comp.mon_nstd_parent_comp_id ?
_chem_comp.one_letter_code ?
_chem_comp.formula 'C3 O2'
_chem_comp.formula_weight 68.03
_chem_comp.pdbx_synonyms ?
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
XG1 C1 C 0 N 0.000 0.000 0.000
XG1 C2 C 0 N 1.500 0.000 0.000
XG1 C3 C 0 N 2.250 1.300 0.000
XG1 O1 O 0 Y -0.700 1.200 0.000
XG1 O2 O 0 N 1.500 -1.400 0.000
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
XG1 C1 C2 SING N
XG1 C2 C3 SING N
XG1 C1 O1 SING N
XG1 C2 O2 SING N
"""


def test_rf3_msa_keeps_100pct_homolog_and_scales_deletion_mean() -> None:
  # Row 1 matches the query sequence after stripping lowercase insertion 'a'.
  # _dedupe_query_row must not run after _rf3_msa (which would slice msa without
  # msa_paired, drop the insertion-bearing homolog, and rebuild profile over padding),
  # and deletion_mean must apply AtomWorks' (2 / pi) * arctan(mean / 3).
  inp = fi.Input(
      name='rf3_msa_dedupe_and_arctan',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(
              id='A',
              sequence='ACDEF',
              ptms=(),
              paired_msa='>q\nACDEF\n>p1\nACaDEF\n',
              unpaired_msa='>q\nACDEF\n>u1\nACDEW\n',
              templates=(),
          ),
          fi.ProteinChain(
              id='B',
              sequence='GHIKL',
              ptms=(),
              paired_msa='>q\nGHIKL\n>p1\nGHIKL\n',
              unpaired_msa='>q\nGHIKL\n>u1\nGHIKM\n>u2\nGHIKN\n',
              templates=(),
          ),
      ),
  )
  batch = _featurise_rf3(inp, has_msa=True)
  assert batch['msa'].shape == batch['msa_paired'].shape
  assert batch['msa_mask'].shape == batch['msa_paired'].shape
  expected_del_mean = (2.0 / np.pi) * np.arctan((1.0 / 3.0) / 3.0)
  assert np.isclose(batch['deletion_mean'][2], expected_del_mean, atol=1e-5)
  # Row 1 on chain A must stay paired and retain its insertion count of 1.
  assert batch['deletion_matrix'][1, 2] == 1
  assert batch['msa_paired'][1, :5].all()
  assert batch['msa_paired'][1, 5:].all()


def test_rf3_msa_pairs_asymmetric_ptm_homomer_and_separates_protein_rna() -> None:
  p_a3m = '>q\nASDEF\n>p1\nASDEW\n>p2\nASDEY\n'
  inp_ptm = fi.Input(
      name='rf3_ptm_asym_homomer',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(id='A', sequence='ASDEF', ptms=(('SEP', 2),), paired_msa=p_a3m, unpaired_msa='', templates=()),
          fi.ProteinChain(id='B', sequence='ASDEF', ptms=(), paired_msa=p_a3m, unpaired_msa='', templates=()),
          fi.ProteinChain(id='C', sequence='ASDEF', ptms=(), paired_msa=p_a3m, unpaired_msa='', templates=()),
      ),
  )
  b_ptm = _featurise_rf3(inp_ptm, has_msa=True)
  assert float(b_ptm['msa_paired'][1:3].sum()) > 0.0

  same_a3m = '>q\nAAAC\n>h1\nAAAG\n'
  inp_pr = fi.Input(
      name='rf3_prot_rna_same_seq',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(id='A', sequence='AAAC', ptms=(), paired_msa='', unpaired_msa=same_a3m, templates=()),
          fi.RnaChain(id='B', sequence='AAAC', modifications=(), unpaired_msa=same_a3m),
      ),
  )
  b_pr = _featurise_rf3(inp_pr, has_msa=True)
  lay = b_pr['token_atoms_layout'].item()
  ch = lay.chain_id[:, 0].astype(str)
  prot_tok = np.flatnonzero(ch == 'A')
  rna_tok = np.flatnonzero(ch == 'B')
  # Position 3 is 'G': protein GLY (7) vs RNA G (23).
  assert int(b_pr['msa'][1, prot_tok[3]]) == 7
  assert int(b_pr['msa'][1, rna_tok[3]]) == 23


def test_rf3_declared_bond_charge_link_chemistry() -> None:
  # 1. N-glycosylated Asn ND2 displaces an explicit H -> charge stays 0.0; heavy-atom-only
  #    custom ligand XG1:C1 loses leaving O1 -> charge stays 0.0 (no spurious -1.0).
  inp_gly = fi.Input(
      name='rf3_charge_gly',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(id='A', sequence='ANA', ptms=(), unpaired_msa='', paired_msa='', templates=()),
          fi.Ligand(id='B', ccd_ids=('XG1',)),
      ),
      bonded_atom_pairs=((('A', 2, 'ND2'), ('B', 1, 'C1')),),
      user_ccd=_HEAVY_ONLY_LIG_CIF,
  )
  b_gly = _featurise_rf3(inp_gly)
  assert _atom_charge(b_gly, 'A', 2, 'ND2') == 0.0
  assert _atom_charge(b_gly, 'B', 1, 'C1') == 0.0

  # 2. Cacodylate CAC:AS bonded to CYS:SG loses double-bonded leaving O1 for one single bond,
  #    restoring bond order on terminal O2 (-1 -> 0) as in AtomWorks / PDB 9sql.
  inp_cac = fi.Input(
      name='rf3_charge_cac',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(id='A', sequence='ACA', ptms=(), unpaired_msa='', paired_msa='', templates=()),
          fi.Ligand(id='B', ccd_ids=('CAC',)),
      ),
      bonded_atom_pairs=((('A', 2, 'SG'), ('B', 1, 'AS')),),
  )
  b_cac = _featurise_rf3(inp_cac)
  assert _atom_charge(b_cac, 'A', 2, 'SG') == 0.0
  assert _atom_charge(b_cac, 'B', 1, 'AS') == 0.0
  assert _atom_charge(b_cac, 'B', 1, 'O2') == 0.0

  # 3. metalc bonds are excluded, DOUB covalent order is respected, and reversed duplicate
  #    pairs / same-residue links do not double-count or mutate charges.
  inp_mc = fi.Input(
      name='rf3_charge_metal_and_dup',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(id='A', sequence='AACAAKAAHAA', ptms=(), unpaired_msa='', paired_msa='', templates=()),
          fi.Ligand(id='B', ccd_ids=('ZN',)),
          fi.Ligand(id='C', ccd_ids=('ATP',)),
      ),
      bonded_atom_pairs=(
          (('A', 3, 'SG'), ('B', 1, 'ZN')),
          (('A', 9, 'NE2'), ('B', 1, 'ZN')),
          (('A', 6, 'NZ'), ('C', 1, 'PG')),
          (('C', 1, 'PG'), ('A', 6, 'NZ')),
      ),
      bonded_atom_types=('metalc', 'metalc', 'covale', 'covale'),
      bonded_atom_orders=('sing', 'sing', 'doub', 'doub'),
  )
  b_mc = _featurise_rf3(inp_mc)
  assert _atom_charge(b_mc, 'A', 9, 'NE2') == 0.0
  assert _atom_charge(b_mc, 'A', 6, 'NZ') == 1.0


@pytest.mark.parametrize('reverse_bridge', [False, True])
def test_rf3_pn_units_ligand_merge_entity_and_sym_id(reverse_bridge: bool) -> None:
  # 1. Covalently bonded ligand-ligand chains merge into shared pn_units and composite entities.
  inp_ll = fi.Input(
      name='rf3_lig_lig_merge',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(id='H', sequence='ACDE', ptms=(), unpaired_msa='', paired_msa='', templates=()),
          fi.ProteinChain(id='L', sequence='GHIK', ptms=(), unpaired_msa='', paired_msa='', templates=()),
          fi.Ligand(id='E', ccd_ids=('NAG',)),
          fi.Ligand(id='F', ccd_ids=('NAG',)),
          fi.Ligand(id='G', ccd_ids=('BMA',)),
          fi.Ligand(id='I', ccd_ids=('BMA',)),
      ),
      bonded_atom_pairs=(
          (('E', 1, 'O4'), ('G', 1, 'C1')),
          (('F', 1, 'O4'), ('I', 1, 'C1')),
      ),
  )
  b_ll = _featurise_rf3(inp_ll)
  lay_ll = b_ll['token_atoms_layout'].item()
  ch_ll = lay_ll.chain_id[:, 0].astype(str)
  real_ll = b_ll['seq_mask'].astype(bool)
  assert sorted(set(b_ll['entity_id'][real_ll].tolist())) == [1, 2, 3]
  assert set(b_ll['asym_id'][ch_ll == 'E']) == set(b_ll['asym_id'][ch_ll == 'G'])
  assert set(b_ll['asym_id'][ch_ll == 'F']) == set(b_ll['asym_id'][ch_ll == 'I'])
  assert set(b_ll['entity_id'][ch_ll == 'E']) == set(b_ll['entity_id'][ch_ll == 'F'])
  lig_ent = int(b_ll['entity_id'][ch_ll == 'E'][0])
  assert sorted(set(b_ll['sym_id'][b_ll['entity_id'] == lig_ent].tolist())) == [1, 2]

  # 2. Asymmetric covalent ligand on copy A keeps homomer A/B in ONE entity, and a dual-ligand
  #    bridge picks the same ligand unit regardless of bond record order.
  bridge_bonds = (
      (('A', 2, 'SG'), ('C', 1, 'C1')),
      (('A', 2, 'SG'), ('D', 1, 'C1')),
  )
  if reverse_bridge:
    bridge_bonds = bridge_bonds[::-1]
  inp_hom = fi.Input(
      name='rf3_asym_cov_homomer',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(id='A', sequence='ACDEFGHIKL', ptms=(), unpaired_msa='', paired_msa='', templates=()),
          fi.ProteinChain(id='B', sequence='ACDEFGHIKL', ptms=(), unpaired_msa='', paired_msa='', templates=()),
          fi.Ligand(id='C', ccd_ids=('EDO',)),
          fi.Ligand(id='D', ccd_ids=('EDO',)),
      ),
      bonded_atom_pairs=bridge_bonds,
  )
  b_hom = _featurise_rf3(inp_hom)
  lay_hom = b_hom['token_atoms_layout'].item()
  ch_hom = lay_hom.chain_id[:, 0].astype(str)
  ri_hom = lay_hom.res_id[:, 0].astype(int)
  assert set(b_hom['entity_id'][ch_hom == 'A']) == set(b_hom['entity_id'][ch_hom == 'B'])
  # Dual-ligand bridge deterministically moves A:2 into D (last ligand in chain order).
  assert set(b_hom['asym_id'][(ch_hom == 'A') & (ri_hom == 2)]) == set(b_hom['asym_id'][ch_hom == 'D'])

  # 3. Ligand-first chain ordering sorts final pn_unit_iid lexicographically for sym_id.
  inp_lf = fi.Input(
      name='rf3_lig_first_sym',
      rng_seeds=(1,),
      chains=(
          fi.Ligand(id='A', ccd_ids=('EDO',)),
          fi.Ligand(id='B', ccd_ids=('EDO',)),
          fi.ProteinChain(id='C', sequence='ACDEF', ptms=(), unpaired_msa='', paired_msa='', templates=()),
          fi.ProteinChain(id='D', sequence='ACDEF', ptms=(), unpaired_msa='', paired_msa='', templates=()),
      ),
      bonded_atom_pairs=(
          (('C', 2, 'SG'), ('A', 1, 'C1')),
          (('D', 2, 'SG'), ('B', 1, 'C1')),
      ),
  )
  b_lf = _featurise_rf3(inp_lf)
  lay_lf = b_lf['token_atoms_layout'].item()
  ch_lf = lay_lf.chain_id[:, 0].astype(str)
  ri_lf = lay_lf.res_id[:, 0].astype(int)
  assert set(b_lf['sym_id'][(ch_lf == 'C') & (ri_lf == 2)]) == {1}
  assert set(b_lf['sym_id'][(ch_lf == 'D') & (ri_lf == 2)]) == {2}
  assert set(b_lf['sym_id'][(ch_lf == 'C') & (ri_lf != 2)]) == {3}
  assert set(b_lf['sym_id'][(ch_lf == 'D') & (ri_lf != 2)]) == {4}


def test_rf3_custom_polymer_ptm_emits_chiral_centres() -> None:
  inp = fi.Input(
      name='rf3_custom_ptm_chiral',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(
              id='A',
              sequence='AAA',
              ptms=(('ZAA', 2),),
              unpaired_msa='',
              paired_msa='',
              templates=(),
          ),
      ),
      user_ccd=_CUSTOM_PTM_CIF,
  )
  batch = _featurise_rf3(inp)
  lay = batch['token_atoms_layout'].item()
  chiral_res = [str(lay.res_name.reshape(-1)[c[0]]) for c in batch['chiral_centers']]
  assert chiral_res.count('ZAA') == 3


def test_rf3_free_standard_residue_ligand_restype_and_element_names() -> None:
  from alphafold3.constants import residue_names

  vocab = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP)
  inp = fi.Input(
      name='rf3_free_std_ligands',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(id='A', sequence='ACDE', ptms=(), unpaired_msa='', paired_msa='', templates=()),
          fi.Ligand(id='B', ccd_ids=('GLU',)),
          fi.Ligand(id='C', ccd_ids=('A',)),
          fi.Ligand(id='D', ccd_ids=('DA',)),
      ),
  )
  batch = _featurise_rf3(inp)
  lay = batch['token_atoms_layout'].item()
  ch = lay.chain_id[:, 0].astype(str)
  aatype = batch['aatype']
  chars = batch['ref_atom_name_chars']

  # Standard-residue ligands receive their polymer restype (GLU / RNA A / DNA DA), not UNK.
  assert set(aatype[ch == 'B'].tolist()) == {vocab.index('GLU')}
  assert set(aatype[ch == 'C'].tolist()) == {vocab.index('A')}
  assert set(aatype[ch == 'D'].tolist()) == {vocab.index('DA')}

  # Atomised ligand tokens use element-only ref_atom_name_chars (no index suffixes like C1/CA/CB).
  for cid in ('B', 'C', 'D'):
    for tok in np.flatnonzero(ch == cid):
      decoded = ''.join(chr(int(v) + 32) for v in chars[tok, 0] if int(v) > 0).strip()
      assert decoded.isalpha(), f'expected element symbol for chain {cid} tok {tok}, got {decoded!r}'
