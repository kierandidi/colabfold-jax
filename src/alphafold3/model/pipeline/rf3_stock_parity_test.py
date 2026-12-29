"""RoseTTAFold3 featurisation against stock RF3 (rc-foundry 1.0.0 + atomworks 3.0.4, what its pin installs).

The cases are Kieran Didi's (colabfold-jax #56). Every expected value is what stock RF3's own featurisation gives for
the same input, measured on CPU; where #56 expected something else, the test says so beside the assertion. Every
case reads the same under atomworks 3.1.0.
"""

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

  # 3. A metalc bond takes no part in the link chemistry (atomworks drops BondType.COORDINATION there), and one pair
  #    given twice is one bond. Stock (AACAAKAAHAA + ZN + ATP, NZ-PG single both ways; rf3's JSON cannot carry the
  #    two ZN bonds, so they were left out there): SG 0, NE2 0, NZ +1, PG 0, O1G -1, O2G 0, O3G 0. Main: NE2 +1,
  #    NZ +3, O1G 0.
  def metal_and_dup(order):
    return fi.Input(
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
        bonded_atom_orders=('sing', 'sing', order, order),
    )
  b_mc = _featurise_rf3(metal_and_dup('sing'))
  for (chain, res, atom), charge in {('A', 3, 'SG'): 0, ('A', 9, 'NE2'): 0, ('A', 6, 'NZ'): 1, ('C', 1, 'PG'): 0,
                                     ('C', 1, 'O1G'): -1, ('C', 1, 'O2G'): 0, ('C', 1, 'O3G'): 0}.items():
    assert _atom_charge(b_mc, chain, res, atom) == charge, (chain, res, atom)
  # #56 declared NZ=PG DOUBLE and expected NZ +1. Stock refuses that input: "Unresolved link valence at
  # C/1/ATP/PG (element=P, charge=0, bond-order sum=7)" -- PG loses one O (order 1) and gains a double bond.
  with pytest.raises(ValueError, match='unresolved link valence at ATP/PG'):
    _featurise_rf3(metal_and_dup('doub'))

  # 4. A ligand carbon with no leaving group (EDO C1 on Cys SG) gives up a hydrogen: stock 0, main +1.
  b_edo = _featurise_rf3(fi.Input(
      name='rf3_charge_edo', rng_seeds=(1,),
      chains=(fi.ProteinChain(id='A', sequence='ACDEF', ptms=(), unpaired_msa='', paired_msa='', templates=()),
              fi.Ligand(id='B', ccd_ids=('EDO',))),
      bonded_atom_pairs=((('A', 2, 'SG'), ('B', 1, 'C1')),)))
  assert _atom_charge(b_edo, 'B', 1, 'C1') == 0.0
  assert _atom_charge(b_edo, 'A', 2, 'SG') == 0.0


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
  # A residue bridging two ligands ends in the unit of its LAST declared bond, as stock does: pn_unit_iid of A:2 is
  # D_1 with the bonds (C, D) and C_1 with them reversed. (#56 expected D both ways.)
  last = 'C' if reverse_bridge else 'D'
  assert set(b_hom['asym_id'][(ch_hom == 'A') & (ri_hom == 2)]) == set(b_hom['asym_id'][ch_hom == last])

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
  assert chiral_res.count('ZAA') == 3                # stock: CA's three rows (main 0)


def test_rf3_heavy_only_user_ccd_ligand_emits_chiral_centres() -> None:
  # XG1 has no hydrogen rows; atomworks adds implicit ones and marks C2 (C1, C3, O2, H). Stock: three rows on C2.
  batch = _featurise_rf3(fi.Input(
      name='rf3_heavy_only_chiral', rng_seeds=(1,),
      chains=(fi.ProteinChain(id='A', sequence='ACDEF', ptms=(), unpaired_msa='', paired_msa='', templates=()),
              fi.Ligand(id='B', ccd_ids=('XG1',))),
      user_ccd=_HEAVY_ONLY_LIG_CIF))
  lay = batch['token_atoms_layout'].item()
  names = lay.atom_name.reshape(-1)
  rows = [str(names[c[0]]) for c in batch['chiral_centers'] if str(lay.res_name.reshape(-1)[c[0]]) == 'XG1']
  assert rows == ['C2'] * 3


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


def test_rf3_free_standard_residue_ligand_keeps_its_ccd_bonds() -> None:
  # stock RF3 bonds an atomised free GLU / A / DA / TRP as any ligand: token_bonds 9 / 25 / 24 / 16, NAG 15 beside them
  # (AF3's featuriser adds the intra-ligand graph for non-standard names only, which gave these four none).
  inp = fi.Input(
      name='rf3_free_std_bonds',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(id='A', sequence='ACDEF', ptms=(), unpaired_msa='', paired_msa='', templates=()),
          fi.Ligand(id='B', ccd_ids=('GLU',)),
          fi.Ligand(id='C', ccd_ids=('A',)),
          fi.Ligand(id='D', ccd_ids=('DA',)),
          fi.Ligand(id='E', ccd_ids=('TRP',)),
          fi.Ligand(id='F', ccd_ids=('NAG',)),
      ),
  )
  batch = _featurise_rf3(inp)
  ch = batch['token_atoms_layout'].item().chain_id[:, 0].astype(str)
  idx = np.asarray(batch['tokens_to_ligand_ligand_bonds:gather_idxs'])
  ok = np.asarray(batch['tokens_to_ligand_ligand_bonds:gather_mask']).all(-1)
  pairs = {frozenset((int(a), int(b))) for (a, b), m in zip(idx, ok) if m and a != b}
  per_chain = {}
  for p in pairs:
    a, b = sorted(p)
    assert ch[a] == ch[b]
    per_chain[ch[a]] = per_chain.get(ch[a], 0) + 1
  assert per_chain == {'B': 9, 'C': 25, 'D': 24, 'E': 16, 'F': 15}


def test_rf3_msa_entity_ignores_ptm_order() -> None:
  # atomworks' entity is the chains' residue NAMES, so two copies carrying the same modifications are one entity
  # whatever order the job lists them in: SEP@13,TPO@3 on A and TPO@3,SEP@13 on B are the same homodimer as when both
  # list them alike (main split it into two entities, which paired the copies: msa_paired row 1 sums 60 against 0)
  seq = 'MKTAYIAKQRQISFVKSHFSRQ'
  a3m = '>q\n%s\n>p1\n%s\n' % (seq, seq[:-1] + 'W')

  def homodimer(b_ptms):
    return _featurise_rf3(fi.Input(name='rf3_ptm_order', rng_seeds=(1,), chains=(
        fi.ProteinChain(id='A', sequence=seq, ptms=(('SEP', 13), ('TPO', 3)), paired_msa=a3m, unpaired_msa='',
                        templates=()),
        fi.ProteinChain(id='B', sequence=seq, ptms=b_ptms, paired_msa=a3m, unpaired_msa='', templates=()))),
        has_msa=True)

  same, swapped = homodimer((('SEP', 13), ('TPO', 3))), homodimer((('TPO', 3), ('SEP', 13)))
  for key in ('msa', 'msa_mask', 'msa_paired', 'deletion_matrix', 'profile'):
    np.testing.assert_array_equal(np.asarray(same[key]), np.asarray(swapped[key]), err_msg=key)


def _plp_schiff_base(orders):
  j = dict(name='rf3_plp', dialect='alphafold3', version=4, modelSeeds=[1], sequences=[
      {'protein': dict(id='A', sequence='GAKAG', unpairedMsa='', pairedMsa='', templates=[])},
      {'ligand': dict(id='B', ccdCodes=['PLP'])}], bondedAtomPairs=[[['A', 3, 'NZ'], ['B', 1, 'C4A']]])
  if orders is not None:
    j['bondedAtomOrders'] = orders
  import json
  return _featurise_rf3(fi.Input.from_json(json.dumps(j)))


def test_rf3_declared_bond_orders_as_atomworks_reads_them() -> None:
  # A Lys-PLP Schiff base declared SINGLE is refused, as stock refuses it ("Unsupported bond-order rearrangement at
  # PLP/C4A", rc-foundry 1.0.0 + atomworks 3.0.4; its JSON bonds are single, so a JSON job cannot fold this link
  # there at all): it needs `doub`, or `?` / `.`, which atomworks infers from PLP's C4A=O4A leaving bond (2).
  # Stock with the bond double: NZ +1, the PLP neutral -- every ref_charge equal.
  for orders in (None, ['sing']):
    with pytest.raises(ValueError, match='PLP/C4A'):
      _plp_schiff_base(orders)
  for orders in (['doub'], ['?'], ['.']):
    assert _atom_charge(_plp_schiff_base(orders), 'A', 3, 'NZ') == 1.0
  # sing..quad are kept and ? / . inferred; atomworks refuses any other order ("Unsupported struct_conn bond order")
  for order in ('arom', 'delo', 'pi', 'poly'):
    with pytest.raises(ValueError, match='not one atomworks takes'):
      _plp_schiff_base([order])


def test_rf3_infer_link_order_matches_atomworks() -> None:
  # link_chemistry.infer_link_order in atomworks 3.0.4, on the same pairs: 2 where a partner's leaving bond is double
  from alphafold3.constants import chemical_components
  from alphafold3.model.pipeline import rf3_link_chemistry as lc
  ccd = chemical_components.Ccd()
  stock = {(('LYS', 'NZ'), ('PLP', 'C4A')): 2, (('LYS', 'NZ'), ('RET', 'C15')): 2, (('LYS', 'NZ'), ('ATP', 'PG')): 1,
           (('ASN', 'ND2'), ('NAG', 'C1')): 1, (('CYS', 'SG'), ('CAC', 'AS')): 1, (('CYS', 'SG'), ('HEM', 'CAB')): 1,
           (('A', "O3'"), ('DA', 'P')): 1, (('SER', 'OG'), ('DFP', 'P')): 1}
  for (a, b), want in stock.items():
    got = lc.infer_link_order((lc.residue_from_ccd(a[0], ccd.get(a[0]), finite=True), a[1]),
                              (lc.residue_from_ccd(b[0], ccd.get(b[0]), finite=True), b[1]))
    assert got == want, (a, b, got)


_FLAT_WITH_H_LIG_CIF = """data_XF1
_chem_comp.id XF1
_chem_comp.name 'Flat 2D custom ligand with explicit hydrogens'
_chem_comp.type 'NON-POLYMER'
_chem_comp.mon_nstd_parent_comp_id ?
_chem_comp.one_letter_code ?
_chem_comp.formula 'C3 H6 O2'
_chem_comp.formula_weight 74.08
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
XF1 C1 C 0 N 0.000 0.000 0.000
XF1 C2 C 0 N 1.500 0.000 0.000
XF1 C3 C 0 N 2.250 1.300 0.000
XF1 O2 O 0 N 2.250 -1.300 0.000
XF1 O3 O 0 N 3.550 1.300 0.000
XF1 H11 H 0 N -0.500 0.900 0.000
XF1 H12 H 0 N -0.500 -0.900 0.000
XF1 H13 H 0 N -0.900 0.000 0.000
XF1 H2  H 0 N 1.500 0.900 0.000
XF1 HO2 H 0 N 3.200 -1.300 0.000
XF1 H3  H 0 N 1.750 2.200 0.000
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
XF1 C1 C2 SING N
XF1 C2 C3 SING N
XF1 C2 O2 SING N
XF1 C3 O3 DOUB N
XF1 C1 H11 SING N
XF1 C1 H12 SING N
XF1 C1 H13 SING N
XF1 C2 H2  SING N
XF1 O2 HO2 SING N
XF1 C3 H3  SING N
"""


def test_rf3_flat_conformer_with_hydrogens_emits_chiral_centres() -> None:
  # Flat (2D, all z equal) or missing conformer with explicit H and no stereo column: AssignStereochemistryFrom3D gives
  # zero volumes (or fails to parse coords), while atomworks embeds a 3D conformer and marks every possible tetrahedral
  # centre (colabfold-cpp #68).
  from alphafold3.constants import chemical_components
  from alphafold3.model.pipeline import chiral_features

  ccd = chemical_components.Ccd(user_ccd=_FLAT_WITH_H_LIG_CIF)
  entry = ccd.get('XF1')
  assert [c[0] for c in chiral_features._cif_centres(entry)] == ['C2']
  no_coords = {k: v for k, v in entry.items() if 'Cartn_' not in k}
  assert [c[0] for c in chiral_features._cif_centres(no_coords)] == ['C2']


def test_rf3_ring_cis_trans_and_metal_stereocentres_match_stock() -> None:
  # Ring cis/trans atoms (myo-inositol INS, cis-1,4-dimethylcyclohexane SMILES) keep their tetrahedral tags without
  # CIP codes, so atomworks includes them while FindMolChiralCenters alone dropped them. Metals (HEM FE, CLA MG,
  # B12 CO) are never tetrahedral stereocentres (colabfold-cpp #68 / colabfold-js #15).
  from alphafold3.model.pipeline import chiral_features

  ins = [c[0] for c in chiral_features._component_centres('INS')]
  assert ins == ['C1', 'C2', 'C3', 'C4', 'C5', 'C6']

  batch = _featurise_rf3(fi.Input(
      name='rf3_ring_cis_trans', rng_seeds=(1,),
      chains=(fi.ProteinChain(id='A', sequence='ACDEF', ptms=(), unpaired_msa='', paired_msa='', templates=()),
              fi.Ligand(id='B', ccd_ids=('INS',)),
              fi.Ligand(id='C', smiles='C[C@H]1CC[C@H](C)CC1'),
              fi.Ligand(id='D', ccd_ids=('HEM',)))))
  lay = batch['token_atoms_layout'].item()
  names = lay.atom_name.reshape(-1)
  res_names = lay.res_name.reshape(-1)
  ins_rows = [str(names[c[0]]) for c in batch['chiral_centers'] if str(res_names[c[0]]) == 'INS']
  assert sorted(set(ins_rows)) == ['C1', 'C2', 'C3', 'C4', 'C5', 'C6']
  assert len(ins_rows) == 18
  smi_rows = [str(names[c[0]]) for c in batch['chiral_centers'] if str(res_names[c[0]]) == 'LIG_C']
  assert len(smi_rows) == 6
  hem_rows = [str(names[c[0]]) for c in batch['chiral_centers'] if str(res_names[c[0]]) == 'HEM']
  assert hem_rows == []
  assert 'MG' not in {c[0] for c in chiral_features._component_centres('CLA')}
  assert 'CO' not in {c[0] for c in chiral_features._component_centres('B12')}


def _rf3_ligand_rows(code: str) -> list[tuple[tuple[str, ...], int]]:
  batch = _featurise_rf3(fi.Input(
      name=f'rf3_chiral_{code}', rng_seeds=(1,),
      chains=(fi.ProteinChain(id='A', sequence='GG', ptms=(), unpaired_msa='', paired_msa='', templates=()),
              fi.Ligand(id='B', ccd_ids=(code,)))))
  lay = batch['token_atoms_layout'].item()
  names = lay.atom_name.reshape(-1)
  return [(tuple(str(names[i]) for i in c), 1 if a > 0 else -1)
          for c, a in zip(batch['chiral_centers'], batch['chiral_angles']) if a != 0]


def test_rf3_chlorophyll_rows_match_native_though_rdkit_refuses_it() -> None:
  # RDKit will not sanitise chlorophyll (its magnesium's valence), and the stereocentres were dropped whole: no chiral
  # term at all. colabfold-cpp's perception never refuses a component, and atomworks rescues the sanitisation; both
  # keep the five carbon centres (never the magnesium). Rows as af3-featurise --family=rosettafold3 writes them
  # (colabfold-cpp c7b26f8): centres in the component's own atom order, not alphabetical.
  assert _rf3_ligand_rows('CLA') == [
      (('C2A', 'C1A', 'C3A', 'CAA'), 1), (('C2A', 'C1A', 'CAA', 'C3A'), -1), (('C2A', 'C3A', 'CAA', 'C1A'), 1),
      (('C3A', 'C2A', 'C4A', 'CMA'), -1), (('C3A', 'C2A', 'CMA', 'C4A'), 1), (('C3A', 'C4A', 'CMA', 'C2A'), -1),
      (('CBD', 'CHA', 'CAD', 'CGD'), 1), (('CBD', 'CHA', 'CGD', 'CAD'), -1), (('CBD', 'CAD', 'CGD', 'CHA'), 1),
      (('C8', 'C7', 'C9', 'C10'), 1), (('C8', 'C7', 'C10', 'C9'), -1), (('C8', 'C9', 'C10', 'C7'), 1),
      (('C13', 'C12', 'C14', 'C15'), 1), (('C13', 'C12', 'C15', 'C14'), -1), (('C13', 'C14', 'C15', 'C12'), 1),
  ]


def test_rf3_cobalamin_centres_match_native_though_rdkit_refuses_it() -> None:
  from alphafold3.model.pipeline import chiral_features

  want = ['C1', 'C2', 'C3', 'C7', 'C8', 'C13', 'C17', 'C18', 'C19', 'C2P', 'C3R', 'C2R', 'C1R', 'C4R']
  for code in ('B12', 'CNC'):
    assert [c[0] for c in chiral_features._component_centres(code)] == want


def test_rf3_unsanitisable_components_keep_native_centres() -> None:
  # P6Q: a boron cluster RDKit will not sanitise, and no metal in it. FDC: a hydroxyl oxygen bonded to iron (valence
  # 3), no ideal coordinates (the model ones stand in), and five C-H carbons whose model geometry is near planar --
  # colabfold-cpp reads a hand only where the signed volume of the first three written neighbours exceeds 0.1, so
  # they are not centres there, while O3 and O4 (bonded to both irons) are. FUT: a three-coordinate arsenic. FUT
  # entered the CCD on 2026-04-20, after the snapshot CI reads, so its entry (modified 2026-09-16) is carried here.
  import gzip
  from pathlib import Path
  from alphafold3.constants.decoded_ccd import get_ccd
  from alphafold3.model.pipeline import chiral_features

  assert [c[0] for c in chiral_features._component_centres('P6Q')] == ['B11', 'B5', 'B9', 'B8', 'B3']
  assert [c[0] for c in chiral_features._component_centres('FDC')] == ['O3', 'O4', 'C3', 'C9']
  path = Path(__file__).parents[2] / 'common/test_data/stereo/FUT-2026-09-16.cif.gz'
  with gzip.open(path, 'rt') as handle:
    fut = get_ccd(user_ccd=handle.read()).get('FUT')
  assert [c[0] for c in chiral_features._cif_centres(fut)] == ['C6', 'C7', "C3'", 'AS1']


def test_rf3_four_neighbour_centre_rows_sorted_as_native() -> None:
  # A centre with four heavy neighbours has twelve rows, and atomworks / colabfold-cpp sort a component's keys whole
  # (by atom index): the side-by-side enumeration put (C1, C3, C4, C2) third where native puts it seventh.
  assert _rf3_ligand_rows('WQL') == [
      (('C1', 'C2', 'C3', 'C4'), -1), (('C1', 'C2', 'C3', 'C5'), 1), (('C1', 'C2', 'C4', 'C3'), 1),
      (('C1', 'C2', 'C4', 'C5'), -1), (('C1', 'C2', 'C5', 'C3'), -1), (('C1', 'C2', 'C5', 'C4'), 1),
      (('C1', 'C3', 'C4', 'C2'), -1), (('C1', 'C3', 'C4', 'C5'), 1), (('C1', 'C3', 'C5', 'C2'), 1),
      (('C1', 'C3', 'C5', 'C4'), -1), (('C1', 'C4', 'C5', 'C2'), -1), (('C1', 'C4', 'C5', 'C3'), 1),
  ]


def _rf3_template_has_cond(batch: dict[str, np.ndarray], monkeypatch) -> np.ndarray:
  import haiku as hk
  import jax
  import jax.numpy as jnp
  from alphafold3.model import feat_batch, model_config
  from alphafold3.model.components import utils
  from alphafold3.model.network import evoformer, template_modules

  inputs = utils.remove_invalidly_typed_feats(batch)
  n = len(inputs['seq_mask'])

  def capture(self, *, templates, multichain_mask_2d, **kwargs):
    return self._features(
        templates.aatype[0], templates.atom_positions[0],
        templates.atom_mask[0], multichain_mask_2d,
    )

  monkeypatch.setattr(template_modules.RoseTTAFold3TemplateEmbedding, '__call__', capture)

  def embed():
    typed = feat_batch.Batch.from_data_dict(jax.tree.map(jnp.asarray, inputs))
    module = evoformer.Evoformer(
        evoformer.Evoformer.Config(),
        model_config.GlobalConfig(model='rosettafold3'),
    )
    return module._embed_template_pair(
        typed, jnp.zeros((n, n, 66)), jnp.ones((n, n)), jax.random.PRNGKey(1)
    )[0]

  result = np.asarray(hk.transform(embed).apply({}, None))
  return result[..., 64].astype(bool)


def test_rf3_template_pairs_preserve_source_chain_for_moved_residues(monkeypatch) -> None:
  # When a polymer residue moves into a ligand pn_unit (covalent bond), its
  # asym_id joins the ligand unit for relative positions while RF3 template
  # distances must remain masked by original source chain (AtomWorks chain_id).
  from alphafold3.constants import chemical_components

  inp = fi.Input(
      name='rf3_template_moved_res',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(id='A', sequence='ACDEF', ptms=(), unpaired_msa='', paired_msa='', templates=()),
          fi.Ligand(id='B', ccd_ids=('EDO',)),
      ),
      bonded_atom_pairs=((('A', 2, 'SG'), ('B', 1, 'C1')),),
  )
  batch = _featurise_rf3(inp)
  assert 'template_asym_id' not in batch
  lay = batch['token_atoms_layout'].item()
  ch = lay.chain_id[:, 0].astype(str)
  ri = lay.res_id[:, 0].astype(int)
  moved = (ch == 'A') & (ri == 2)
  # Confirm A:2 moved into B's pn_unit while output_asym_id preserved source chains.
  assert set(batch['asym_id'][moved]) == set(batch['asym_id'][ch == 'B'])
  assert set(batch['output_asym_id'][moved]) == set(batch['output_asym_id'][(ch == 'A') & (ri != 2)])

  # Build fresh AF3 batch with template atoms on chain A so _ligand_bonded_units sees them.
  spec = model_registry.get('rosettafold3')
  ccd = chemical_components.Ccd()
  raw = featurisation.featurise_input(
      inp, ccd=ccd, buckets=None, **model_registry.featurise_kwargs(spec)
  )[0]
  raw_lay = raw['token_atoms_layout'].item()
  raw_ch = raw_lay.chain_id[:, 0].astype(str)
  t_mask = np.zeros_like(raw['template_atom_mask'])
  t_pos = np.zeros_like(raw['template_atom_positions'])
  prot_idx = np.flatnonzero(raw_ch == 'A')
  # Mark CA (dense slot 1) present at distinct 3.8 A steps along x for all chain A tokens.
  t_mask[0, prot_idx, 1] = 1
  for k, tok in enumerate(prot_idx):
    t_pos[0, tok, 1] = [3.8 * k, 0.0, 0.0]
  raw['template_atom_mask'] = t_mask
  raw['template_atom_positions'] = t_pos
  raw['template_aatype'] = np.broadcast_to(raw['aatype'][None], raw['template_aatype'].shape).copy()
  batch_t = model_features.apply(raw, spec, fold_input=inp)

  has_cond = _rf3_template_has_cond(batch_t, monkeypatch)
  chains = batch_t['token_atoms_layout'].item().chain_id[:, 0].astype(str)
  covered = np.diag(has_cond)
  assert covered[prot_idx].all()
  np.testing.assert_array_equal(
      has_cond, np.equal.outer(chains, chains) & np.outer(covered, covered)
  )


def test_rf3_template_pairs_preserve_source_chain_for_non_atom37_coordinate_target(
    monkeypatch,
) -> None:
  # A coordinate_target=True template covering only non-ATOM37 atoms (SEP:P)
  # leaves template_atom_mask all False until atomized_template_centers runs
  # after _ligand_bonded_units; template_asym_id must still be emitted so
  # same-chain pairs across split pn_units stay conditioned.
  import datetime
  from alphafold3 import structure
  from alphafold3.constants import mmcif_names

  tpl_struc = structure.from_atom_arrays(
      name='sep_p_only',
      release_date=datetime.date(2020, 1, 1),
      chain_id=np.array(['A', 'A'], dtype=object),
      chain_type=np.array([mmcif_names.PROTEIN_CHAIN, mmcif_names.PROTEIN_CHAIN], dtype=object),
      res_id=np.array([1, 2], np.int32),
      res_name=np.array(['SEP', 'SEP'], dtype=object),
      atom_name=np.array(['P', 'P'], dtype=object),
      atom_element=np.array(['P', 'P'], dtype=object),
      atom_x=np.array([0.0, 7.5], np.float32),
      atom_y=np.zeros(2, np.float32),
      atom_z=np.zeros(2, np.float32),
  )
  tpl = fi.Template(
      mmcif=tpl_struc.to_mmcif(),
      query_to_template_map={1: 0, 3: 1},
      coordinate_target=True,
  )
  inp = fi.Input(
      name='rf3_non_atom37_coord_target',
      rng_seeds=(1,),
      chains=(
          fi.ProteinChain(
              id='A',
              sequence='ASASA',
              ptms=(('SEP', 2), ('SEP', 4)),
              unpaired_msa='',
              paired_msa='',
              templates=(tpl,),
          ),
          fi.Ligand(id='B', ccd_ids=('EDO',)),
      ),
      bonded_atom_pairs=((('A', 2, 'O1P'), ('B', 1, 'C1')),),
  )
  spec = model_registry.get('rosettafold3')
  prepared = model_features.prepare_input(inp, spec)
  ccd = decoded_ccd.get_ccd(user_ccd=prepared.user_ccd)
  (raw,) = featurisation.featurise_input(
      prepared, ccd, buckets=None, **model_registry.featurise_kwargs(spec)
  )
  assert not np.any(raw['template_atom_mask'])
  batch = model_features.apply(raw, spec, fold_input=prepared, has_msa=False, seed=7)
  assert 'template_asym_id' in batch

  lay = batch['token_atoms_layout'].item()
  ch = lay.chain_id[:, 0].astype(str)
  ri = lay.res_id[:, 0].astype(int)
  an = lay.atom_name[:, 0].astype(str)
  (p2,) = np.flatnonzero((ch == 'A') & (ri == 2) & (an == 'P'))
  (p4,) = np.flatnonzero((ch == 'A') & (ri == 4) & (an == 'P'))
  assert batch['asym_id'][p2] != batch['asym_id'][p4]
  assert batch['template_asym_id'][p2] == batch['template_asym_id'][p4]

  has_cond = _rf3_template_has_cond(batch, monkeypatch)
  covered = np.diag(has_cond)
  assert set(np.flatnonzero(covered)) == {int(p2), int(p4)}
  assert has_cond[p2, p4] and has_cond[p4, p2]
  np.testing.assert_array_equal(
      has_cond, np.equal.outer(ch, ch) & np.outer(covered, covered)
  )
