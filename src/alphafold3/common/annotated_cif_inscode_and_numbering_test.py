"""Tests for insertion-code bond resolution, residue numbering monotonicity, and template self-hit filtering."""

import datetime

import biotite.structure as struc
import numpy as np
import pytest

pytest.importorskip('atomworks')
from atomworks.enums import ChainType
from atomworks.io import CIFWriteConfig, atom_array_to_file
from biotite.structure import concatenate
from biotite.structure.info import residue
from biotite.structure.io.pdbx import CIFCategory, CIFFile

from alphafold3.common import annotated_cif, folding_input
from alphafold3.common.annotated_cif import (
    AnnotatedStructure,
    annotated_cif_to_input,
    explicit_bond_categories,
)
from alphafold3.constants import decoded_ccd


def _heavy(code: str, chain: str, res_id: int, *, ins_code: str = '', offset: tuple[float, float, float] = (0.0, 0.0, 0.0), drop_atoms: tuple[str, ...] = ('OXT',), chain_type: ChainType | None = None) -> struc.AtomArray:
  atoms = residue(code)
  mask = atoms.element != 'H'
  if drop_atoms:
    mask &= ~np.isin(atoms.atom_name, drop_atoms)
  atoms = atoms[mask]
  atoms.chain_id[:] = chain
  atoms.res_id[:] = res_id
  atoms.ins_code[:] = ins_code
  atoms.coord += np.asarray(offset, dtype=float)
  if chain_type is not None:
    atoms.set_annotation('chain_type', np.full(len(atoms), int(chain_type)))
  return atoms


def _build_inscode_glycan_complex(*, include_zinc: bool = False, second_order: struc.BondType = struc.BondType.SINGLE) -> struc.AtomArray:
  asn = _heavy('ASN', 'A', 1, chain_type=ChainType.POLYPEPTIDE_L)
  nag1 = _heavy('NAG', 'B', 1, ins_code='', offset=(10.0, 0.0, 0.0), drop_atoms=('O1',), chain_type=ChainType.NON_POLYMER)
  nag2 = _heavy('NAG', 'B', 1, ins_code='A', offset=(20.0, 0.0, 0.0), drop_atoms=('O1',), chain_type=ChainType.NON_POLYMER)
  parts = [asn, nag1, nag2]
  if include_zinc:
    zn = _heavy('ZN', 'C', 1, offset=(25.0, 0.0, 0.0), drop_atoms=(), chain_type=ChainType.NON_POLYMER)
    parts.append(zn)
  atoms = concatenate(parts)
  idx = lambda chain, ins, name: int(np.flatnonzero((atoms.chain_id == chain) & (atoms.ins_code == ins) & (atoms.atom_name == name))[0])
  atoms.bonds.add_bond(idx('A', '', 'ND2'), idx('B', '', 'C1'), struc.BondType.SINGLE)
  atoms.bonds.add_bond(idx('B', '', 'O4'), idx('B', 'A', 'C1'), second_order)
  if include_zinc:
    atoms.bonds.add_bond(idx('C', '', 'ZN'), idx('B', 'A', 'O6'), struc.BondType.COORDINATION)
  return atoms


def test_explicit_bond_categories_full_columns_and_inscode_from_mmcif():
  atoms = _build_inscode_glycan_complex()
  atoms.set_annotation('occupancy', np.ones(len(atoms)))
  atoms.set_annotation('b_factor', np.zeros(len(atoms)))
  categories = explicit_bond_categories(atoms)
  conn = categories['struct_conn']
  for partner in (1, 2):
    assert f'ptnr{partner}_auth_seq_id' in conn
    assert f'pdbx_ptnr{partner}_label_alt_id' in conn
    assert f'pdbx_ptnr{partner}_PDB_ins_code' in conn

  # Single-conformer label_alt_id must serialize as "." to match atom_array_to_file.
  single_alt = atoms.copy()
  single_alt.set_annotation('label_alt_id', np.full(len(single_alt), 'A'))
  single_conn = explicit_bond_categories(single_alt)['struct_conn']
  assert set(single_conn['pdbx_ptnr1_label_alt_id'].tolist()) == {'.'}
  assert set(single_conn['pdbx_ptnr2_label_alt_id'].tolist()) == {'.'}

  cif = CIFFile.deserialize(atom_array_to_file(
      atoms,
      config=CIFWriteConfig(id='glycan', include_entity_categories=True, extra_categories=categories),
  ))
  sites = cif.block['atom_site']
  chain_entities = dict(zip(sites['label_asym_id'].as_array(str), sites['label_entity_id'].as_array(str), strict=True))
  cif.block['struct_asym'] = CIFCategory({'id': list(chain_entities), 'entity_id': list(chain_entities.values())})
  polymer_entities = cif.block['entity_poly']['entity_id'].as_array(str)
  nonpoly = ~np.isin(sites['label_entity_id'].as_array(str), polymer_entities)
  fields = ('label_asym_id', 'label_comp_id', 'auth_seq_id', 'pdbx_PDB_ins_code', 'auth_asym_id')
  records = list(dict.fromkeys(zip(*(sites[k].as_array(str)[nonpoly] for k in fields), strict=True)))
  cif.block['pdbx_nonpoly_scheme'] = CIFCategory(dict(zip(
      ('asym_id', 'mon_id', 'pdb_seq_num', 'pdb_ins_code', 'pdb_strand_id'),
      zip(*records, strict=True), strict=True,
  )))

  inp = folding_input.Input.from_mmcif(
      cif.serialize(), ccd=decoded_ccd.get_ccd(), strict_polymer_types=True, fix_mse_residues=False,
  )
  assert set(map(frozenset, inp.bonded_atom_pairs)) == {
      frozenset((('A', 1, 'ND2'), ('B', 1, 'C1'))),
      frozenset((('B', 1, 'O4'), ('B', 2, 'C1'))),
  }


@pytest.mark.parametrize('empty_alt', ['', ' ', '.'])
def test_explicit_bond_categories_multi_altloc_verbatim(empty_alt):
  from alphafold3.cpp import cif_dict, mmcif_struct_conn

  arr = struc.AtomArray(3)
  arr.chain_id = np.array(['A', 'A', 'A'])
  arr.res_id = np.array([1, 1, 2])
  arr.res_name = np.array(['ALA', 'ALA', 'ALA'])
  arr.atom_name = np.array(['C', 'C', 'N'])
  arr.element = np.array(['C', 'C', 'N'])
  arr.hetero = np.array([False, False, False])
  arr.coord = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [1.3, 0.0, 0.0]])
  arr.set_annotation('altloc_id', np.array(['A', 'B', empty_alt], dtype=str))
  arr.set_annotation('label_alt_id', np.array(['A', 'B', empty_alt], dtype=str))
  arr.set_annotation('b_factor', np.zeros(3))
  arr.bonds = struc.BondList(3)
  arr.bonds.add_bond(0, 2, struc.BondType.SINGLE)
  arr.bonds.add_bond(1, 2, struc.BondType.SINGLE)

  categories = explicit_bond_categories(arr)
  cif_text = atom_array_to_file(
      arr, config=CIFWriteConfig(id='multi_alt', include_entity_categories=True, extra_categories=categories),
  )
  cd = cif_dict.from_string(cif_text)
  assert tuple(mmcif_struct_conn.get_bond_atom_indices(cd, '1')) == ([0, 1], [2, 2])

  # Object-dtype label_alt_id must also convert cleanly without raising UFuncTypeError.
  obj_arr = arr.copy()
  obj_arr.set_annotation('label_alt_id', np.array(['A', 'B', empty_alt], dtype=object))
  obj_conn = explicit_bond_categories(obj_arr)['struct_conn']
  assert obj_conn['pdbx_ptnr1_label_alt_id'].tolist() == ['A', 'B']
  assert obj_conn['pdbx_ptnr2_label_alt_id'].tolist() == [empty_alt, empty_alt]


@pytest.mark.parametrize('unresolved', [False, True])
def test_annotated_cif_to_input_multires_ligand_inscode_bonds(tmp_path, monkeypatch, unresolved):
  atoms = _build_inscode_glycan_complex(include_zinc=True, second_order=struc.BondType.DOUBLE)
  if unresolved:
    atoms.coord[(atoms.chain_id == 'B') & (atoms.ins_code == 'A') & (atoms.atom_name == 'C1')] = np.nan
  path = tmp_path / 'glycan_inscode.cif'
  annotated_cif.write_annotated_cif(atoms, path)
  block = CIFFile.read(path).block
  monkeypatch.setattr(
      annotated_cif,
      'read_annotated_structure',
      lambda *_args, **_kwargs: AnnotatedStructure(atoms.copy(), block, {}, tuple([None] * len(atoms))),
  )
  inp = annotated_cif_to_input(path, model='alphafold3', rng_seeds=(1,))

  expected_asn_nag = frozenset((('A', 1, 'ND2'), ('B', 1, 'C1')))
  expected_nag_nag = frozenset((('B', 1, 'O4'), ('B', 2, 'C1')))
  expected_zn_nag = frozenset((('C', 1, 'ZN'), ('B', 2, 'O6')))
  actual_pairs = [frozenset(pair) for pair in inp.bonded_atom_pairs]
  assert set(actual_pairs) == {expected_asn_nag, expected_nag_nag, expected_zn_nag}

  by_pair_type = dict(zip(actual_pairs, inp.bonded_atom_types, strict=True))
  assert by_pair_type == {
      expected_asn_nag: 'covale',
      expected_nag_nag: 'covale',
      expected_zn_nag: 'metalc',
  }
  by_pair_order = dict(zip(actual_pairs, inp.bonded_atom_orders, strict=True))
  assert by_pair_order[expected_asn_nag] == 'sing'
  assert by_pair_order[expected_nag_nag] == 'doub'


def test_annotated_cif_to_input_mixed_empty_inscode_sentinels(tmp_path, monkeypatch):
  # Intact BMA + MAN ligand chain where read atoms mix "" and "." empty ins_code sentinels.
  bma = _heavy('BMA', 'B', 1, ins_code='', offset=(0.0, 0.0, 0.0), drop_atoms=(), chain_type=ChainType.NON_POLYMER)
  man = _heavy('MAN', 'B', 1, ins_code='A', offset=(10.0, 0.0, 0.0), drop_atoms=(), chain_type=ChainType.NON_POLYMER)
  zn = _heavy('ZN', 'C', 1, ins_code='', offset=(20.0, 0.0, 0.0), drop_atoms=(), chain_type=ChainType.NON_POLYMER)
  atoms = concatenate([bma, man, zn])
  o4 = int(np.flatnonzero((atoms.chain_id == 'B') & (atoms.ins_code == '') & (atoms.atom_name == 'O4'))[0])
  c1 = int(np.flatnonzero((atoms.chain_id == 'B') & (atoms.ins_code == 'A') & (atoms.atom_name == 'C1'))[0])
  o6 = int(np.flatnonzero((atoms.chain_id == 'B') & (atoms.ins_code == 'A') & (atoms.atom_name == 'O6'))[0])
  z = int(np.flatnonzero(atoms.chain_id == 'C')[0])
  atoms.bonds.add_bond(o4, c1, struc.BondType.SINGLE)
  atoms.bonds.add_bond(z, o6, struc.BondType.COORDINATION)

  path = tmp_path / 'glycan_mixed_sentinel.cif'
  annotated_cif.write_annotated_cif(atoms, path)
  block = CIFFile.read(path).block
  mixed_atoms = atoms.copy()
  first_b_idx = int(np.flatnonzero((mixed_atoms.chain_id == 'B') & (mixed_atoms.ins_code == ''))[0])
  mixed_atoms.ins_code[first_b_idx] = '.'
  monkeypatch.setattr(
      annotated_cif,
      'read_annotated_structure',
      lambda *_args, **_kwargs: AnnotatedStructure(mixed_atoms.copy(), block, {}, tuple([None] * len(mixed_atoms))),
  )
  inp = annotated_cif_to_input(path, model='alphafold3', rng_seeds=(1,))
  pairs = set(map(frozenset, inp.bonded_atom_pairs))
  assert frozenset((('B', 1, 'O4'), ('B', 2, 'C1'))) in pairs
  assert frozenset((('C', 1, 'ZN'), ('B', 2, 'O6'))) in pairs
  assert all(res in (1, 2) for pair in inp.bonded_atom_pairs for chain, res, _ in pair if chain == 'B')


@pytest.mark.parametrize('kind', ['protein', 'rna'])
@pytest.mark.parametrize('numbers,expected', [
    ((10, 11, 9, 12), (1, 2, 3, 6)),
    ((10, 10, 15), (1, 2, 7)),
])
def test_model_residue_numbering_monotonic_non_increasing(kind, numbers, expected):
  n = len(numbers)
  atoms = struc.AtomArray(2 * n)
  atoms.chain_id[:] = 'A'
  atoms.res_id = np.repeat(numbers, 2)
  atoms.atom_name = np.tile(['N', 'C'] if kind == 'protein' else ['P', "O3'"], n)
  atoms.bonds = struc.BondList(2 * n)
  chain = (
      folding_input.ProteinChain(id='A', sequence='A' * n, ptms=())
      if kind == 'protein'
      else folding_input.RnaChain(id='A', sequence='A' * n, modifications=())
  )
  inp = folding_input.Input(name='nonmono', rng_seeds=(1,), chains=[chain], residue_numbering={'A': numbers})
  assert annotated_cif._model_residue_numbering(atoms, inp) == {'A': expected}


@pytest.mark.parametrize('kind', ['protein', 'rna'])
def test_model_residue_numbering_respects_ins_code_in_backbone_bonds(kind):
  # Residues: (10, ''), (10, 'A'), (15, '') -> tail/head indices: (1, 0), (3, 2), (5, 4).
  def make_atoms(edges):
    atoms = struc.AtomArray(6)
    atoms.chain_id[:] = 'A'
    atoms.res_id = np.repeat([10, 10, 15], 2)
    atoms.ins_code = np.repeat(['', 'A', ''], 2)
    atoms.atom_name = np.tile(['N', 'C'] if kind == 'protein' else ['P', "O3'"], 3)
    atoms.bonds = struc.BondList(6, np.array(edges, dtype=int))
    return atoms

  chain = (
      folding_input.ProteinChain(id='A', sequence='AAA', ptms=())
      if kind == 'protein'
      else folding_input.RnaChain(id='A', sequence='AAA', modifications=())
  )
  inp = folding_input.Input(name='inscode', rng_seeds=(1,), chains=[chain], residue_numbering={'A': (10, 10, 15)})

  # Bond from (10, '') tail -> (15, '') head skips (10, 'A') and must NOT collapse (10, 'A') -> (15, '').
  skipped = make_atoms([[1, 4, struc.BondType.SINGLE]])
  assert annotated_cif._model_residue_numbering(skipped, inp) == {'A': (1, 2, 7)}

  # True adjacent backbone links (10, '') -> (10, 'A') -> (15, '') collapse the gap.
  adjacent = make_atoms([[1, 2, struc.BondType.SINGLE], [3, 4, struc.BondType.SINGLE]])
  assert annotated_cif._model_residue_numbering(adjacent, inp) == {'A': (1, 2, 3)}


def _write_protein_template(path, cif_id: str, codes: list[str], *, revision_date: str = '2020-01-02'):
  parts = [_heavy(code, 'A', i, offset=(i * 5.0, 0.0, 0.0), chain_type=ChainType.POLYPEPTIDE_L)
           for i, code in enumerate(codes, 1)]
  atoms = concatenate(parts)
  atoms.set_annotation('occupancy', np.ones(len(atoms)))
  atoms.set_annotation('b_factor', np.zeros(len(atoms)))
  atom_array_to_file(
      atoms, path,
      config=CIFWriteConfig(
          id=cif_id,
          include_entity_categories=True,
          extra_categories={'pdbx_audit_revision_history': {'revision_date': [revision_date]}},
      ),
  )


@pytest.mark.parametrize('model,case', [
    ('alphafold3', 'amide_isopeptide'),
    ('openfold3', 'glycan_asn'),
    ('openfold3', 'disulfide_cys'),
])
def test_template_hits_filter_self_hit_with_atomized_standard_residue(tmp_path, monkeypatch, model, case):
  if case == 'amide_isopeptide':
    codes = ['ALA'] * 3 + ['GLN'] + ['ALA'] * 2 + ['LYS'] + ['ALA'] * 5
    seq = 'AAAQA' + 'AKAAAAA'
  elif case == 'glycan_asn':
    codes = ['ALA'] * 5 + ['ASN'] + ['ALA'] * 6
    seq = 'AAAAANAAAAAA'
  else:
    codes = ['ALA'] * 3 + ['CYS'] + ['ALA'] * 2 + ['CYS'] + ['ALA'] * 5
    seq = 'AAACAA' + 'CAAAAA'

  parts = [
      _heavy(
          code,
          'A',
          i,
          offset=(i * 5.0, 0.0, 0.0),
          drop_atoms=('OXT', 'NE2') if (case == 'amide_isopeptide' and i == 4) else ('OXT',),
          chain_type=ChainType.POLYPEPTIDE_L,
      )
      for i, code in enumerate(codes, 1)
  ]
  if case == 'glycan_asn':
    parts.append(_heavy('NAG', 'B', 1, offset=(30.0, 10.0, 0.0), drop_atoms=('O1',), chain_type=ChainType.NON_POLYMER))
  atoms = concatenate(parts)
  for i in range(1, len(codes)):
    l = int(np.flatnonzero((atoms.chain_id == 'A') & (atoms.res_id == i) & (atoms.atom_name == 'C'))[0])
    r = int(np.flatnonzero((atoms.chain_id == 'A') & (atoms.res_id == i + 1) & (atoms.atom_name == 'N'))[0])
    atoms.bonds.add_bond(l, r, struc.BondType.SINGLE)
  if case == 'amide_isopeptide':
    l = int(np.flatnonzero((atoms.chain_id == 'A') & (atoms.res_id == 4) & (atoms.atom_name == 'CD'))[0])
    r = int(np.flatnonzero((atoms.chain_id == 'A') & (atoms.res_id == 7) & (atoms.atom_name == 'NZ'))[0])
    atoms.bonds.add_bond(l, r, struc.BondType.SINGLE)
  elif case == 'glycan_asn':
    l = int(np.flatnonzero((atoms.chain_id == 'A') & (atoms.res_id == 6) & (atoms.atom_name == 'ND2'))[0])
    r = int(np.flatnonzero((atoms.chain_id == 'B') & (atoms.res_id == 1) & (atoms.atom_name == 'C1'))[0])
    atoms.bonds.add_bond(l, r, struc.BondType.SINGLE)
  else:
    l = int(np.flatnonzero((atoms.chain_id == 'A') & (atoms.res_id == 4) & (atoms.atom_name == 'SG'))[0])
    r = int(np.flatnonzero((atoms.chain_id == 'A') & (atoms.res_id == 7) & (atoms.atom_name == 'SG'))[0])
    atoms.bonds.add_bond(l, r, struc.BondType.SINGLE)

  homolog_codes = ['ALA'] * 6 + ['GLY'] * 6
  homolog_seq = 'AAAAAAGGGGGG'
  _write_protein_template(tmp_path / '1slf.cif', '1slf', codes)
  _write_protein_template(tmp_path / '2alt.cif', '2alt', homolog_codes)
  monkeypatch.setenv('PDB_MIRROR_PATH', str(tmp_path))

  # Self-hit only: must be filtered out by max_subsequence_ratio=0.95.
  hits_self = tmp_path / 'hits_self.a3m'
  hits_self.write_text(f'>1slf_A/1-12 [subseq from] mol:protein length:12\n{seq}\n')
  query_self = tmp_path / 'query_self.cif'
  annotated_cif.write_annotated_cif(atoms, query_self, template_hits_by_chain_id={'A': hits_self})
  with pytest.raises(ValueError, match='No usable templates'):
    annotated_cif_to_input(query_self, model=model, max_template_date=datetime.date(2021, 9, 30))

  # Self-hit + distinct homolog: only the distinct homolog survives.
  hits_both = tmp_path / 'hits_both.a3m'
  hits_both.write_text(
      f'>1slf_A/1-12 [subseq from] mol:protein length:12\n{seq}\n'
      f'>2alt_A/1-12 [subseq from] mol:protein length:12\n{homolog_seq}\n'
  )
  query_both = tmp_path / 'query_both.cif'
  annotated_cif.write_annotated_cif(atoms, query_both, template_hits_by_chain_id={'A': hits_both})
  inp = annotated_cif_to_input(
      query_both, model=model, max_template_date=datetime.date(2021, 9, 30),
  )
  chain, = inp.protein_chains
  assert chain._sequence == seq
  assert len(chain.templates) == 1
  assert 'GLY' in chain.templates[0].mmcif


def test_template_hits_atomized_standard_restored_while_nonstandard_ptm_stays_x(tmp_path, monkeypatch):
  # On openfold3, glycan-linked standard ASN is atomized and restores 'N' for self-hit filtering,
  # while a genuine non-standard PTM (01W, mapped to 'X') stays 'X' in query_sequence.
  std_codes = ['ALA'] * 5 + ['ASN'] + ['ALA'] * 6
  ptm_codes = ['ALA'] * 5 + ['01W'] + ['ALA'] * 6

  def build_linked_query(codes, link_atom):
    parts = [_heavy(code, 'A', i, offset=(i * 5.0, 0.0, 0.0), chain_type=ChainType.POLYPEPTIDE_L)
             for i, code in enumerate(codes, 1)]
    parts.append(_heavy('NAG', 'B', 1, offset=(30.0, 10.0, 0.0), drop_atoms=('O1',), chain_type=ChainType.NON_POLYMER))
    arr = concatenate(parts)
    for i in range(1, len(codes)):
      l = int(np.flatnonzero((arr.chain_id == 'A') & (arr.res_id == i) & (arr.atom_name == 'C'))[0])
      r = int(np.flatnonzero((arr.chain_id == 'A') & (arr.res_id == i + 1) & (arr.atom_name == 'N'))[0])
      arr.bonds.add_bond(l, r, struc.BondType.SINGLE)
    if link_atom is not None:
      l = int(np.flatnonzero((arr.chain_id == 'A') & (arr.res_id == 6) & (arr.atom_name == link_atom))[0])
      r = int(np.flatnonzero((arr.chain_id == 'B') & (arr.res_id == 1) & (arr.atom_name == 'C1'))[0])
      arr.bonds.add_bond(l, r, struc.BondType.SINGLE)
    return arr

  _write_protein_template(tmp_path / '1asn.cif', '1asn', std_codes)
  _write_protein_template(tmp_path / '1ser.cif', '1ser', ['ALA'] * 5 + ['SER'] + ['ALA'] * 6)
  monkeypatch.setenv('PDB_MIRROR_PATH', str(tmp_path))

  # 1. Atomized standard ASN restores 'N' and filters the 100%-identity self-hit.
  asn_hits = tmp_path / 'asn.a3m'
  asn_hits.write_text('>1asn_A/1-12 [subseq from] mol:protein length:12\nAAAAANAAAAAA\n')
  asn_cif = tmp_path / 'asn.cif'
  annotated_cif.write_annotated_cif(build_linked_query(std_codes, 'ND2'), asn_cif, template_hits_by_chain_id={'A': asn_hits})
  with pytest.raises(ValueError, match='No usable templates'):
    annotated_cif_to_input(asn_cif, model='openfold3', max_template_date=datetime.date(2021, 9, 30))

  # 2. Genuine non-standard PTM (01W) stays 'X' and does NOT match a SER template as exact subsequence.
  ptm_hits = tmp_path / 'ptm.a3m'
  ptm_hits.write_text('>1ser_A/1-12 [subseq from] mol:protein length:12\nAAAAASAAAAAA\n')
  ptm_cif = tmp_path / 'ptm.cif'
  annotated_cif.write_annotated_cif(build_linked_query(ptm_codes, None), ptm_cif, template_hits_by_chain_id={'A': ptm_hits})
  inp = annotated_cif_to_input(ptm_cif, model='openfold3', max_template_date=datetime.date(2021, 9, 30))
  chain, = inp.protein_chains
  assert chain._sequence == 'AAAAAXAAAAAA'
  assert len(chain.templates) == 1
