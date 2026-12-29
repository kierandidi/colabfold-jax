"""Publication enriches emitted edges without adding topology or atom sites."""

from types import SimpleNamespace

import pytest
from alphafold3.common.output_cif import finalize_prediction_cif
from alphafold3.cpp import cif_dict


def _output(*, emitted=True, order='?', kind='covale'):
  cif = {
      'data_': ['prediction'],
      '_atom_site.id': ['1', '2'],
      '_atom_site.label_asym_id': ['A', 'B'],
      '_atom_site.label_seq_id': ['3', '.'],
      '_atom_site.auth_seq_id': ['3', '1'],
      '_atom_site.label_comp_id': ['ALA', 'MG'],
      '_atom_site.label_atom_id': ['N', 'MG'],
      '_atom_site.Cartn_x': ['1.25', '2.5'],
  }
  if emitted:
    cif.update({'_struct_conn.id': ['link1'], '_struct_conn.conn_type_id': [kind],
                '_struct_conn.pdbx_value_order': [order]})
    for partner, chain, res, atom in [(1, 'A', '3', 'N'), (2, 'B', '1', 'MG')]:
      cif[f'_struct_conn.ptnr{partner}_label_asym_id'] = [chain]
      cif[f'_struct_conn.ptnr{partner}_label_seq_id'] = [res]
      cif[f'_struct_conn.ptnr{partner}_label_atom_id'] = [atom]
  return cif


@pytest.mark.parametrize('kind,order', [('covale', 'sing'), ('covale', 'doub'), ('metalc', '?')])
@pytest.mark.parametrize('emitted', [False, True])
def test_only_emitted_edges_are_finalized(kind, order, emitted):
  source = _output(emitted=emitted)
  inp = SimpleNamespace(bonded_atom_pairs=((('B', 1, 'MG'), ('A', 3, 'N')),),
                        bonded_atom_types=(kind,), bonded_atom_orders=(order,), user_ccd=None)
  result = dict(cif_dict.from_string(finalize_prediction_cif(cif_dict.CifDict(source).to_string(), inp)))
  for key in source:
    if key.startswith('_atom_site.'):
      assert result[key] == source[key]
  if emitted:
    assert result['_struct_conn.id'] == ['link1']
    assert result['_struct_conn.conn_type_id'] == [kind]
    assert result['_struct_conn.pdbx_value_order'] == [order]
  else:
    assert not any(key.startswith('_struct_conn.') for key in result)


def test_known_conflicting_order_refuses():
  inp = SimpleNamespace(bonded_atom_pairs=((('A', 3, 'N'), ('B', 1, 'MG')),),
                        bonded_atom_types=('covale',), bonded_atom_orders=('doub',), user_ccd=None)
  with pytest.raises(ValueError, match='bond order conflicts'):
    finalize_prediction_cif(cif_dict.CifDict(_output(order='sing')).to_string(), inp)


def test_reference_atoms_do_not_become_observed_atoms():
  ccd = '''data_MG
_chem_comp.id MG
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
MG MG MG
MG REF O
'''
  inp = SimpleNamespace(bonded_atom_pairs=(), bonded_atom_types=None, bonded_atom_orders=None, user_ccd=ccd)
  source = _output(emitted=False)
  result = dict(cif_dict.from_string(finalize_prediction_cif(cif_dict.CifDict(source).to_string(), inp)))
  assert result['_chem_comp_atom.atom_id'] == ['MG', 'REF']
  assert result['_atom_site.label_atom_id'] == source['_atom_site.label_atom_id']


def test_native_dense_labels_resolve_authored_bond_metadata():
  source = _output()
  source['_atom_site.label_seq_id'] = ['1', '.']
  source['_struct_conn.ptnr1_label_seq_id'] = ['1']
  source['_struct_conn.ptnr1_auth_seq_id'] = ['3']
  source['_struct_conn.ptnr2_label_seq_id'] = ['.']
  source['_struct_conn.ptnr2_auth_seq_id'] = ['1']
  inp = SimpleNamespace(bonded_atom_pairs=((('A', 3, 'N'), ('B', 1, 'MG')),),
                        bonded_atom_types=('covale',), bonded_atom_orders=('doub',), user_ccd=None)
  result = dict(cif_dict.from_string(finalize_prediction_cif(cif_dict.CifDict(source).to_string(), inp)))
  assert result['_struct_conn.pdbx_value_order'] == ['doub']
  for key in source:
    if key.startswith('_atom_site.'):
      assert result[key] == source[key]


def test_finalize_prediction_cif_dict_handles_ins_code_and_dot_seq():
  from alphafold3.common.output_cif import finalize_prediction_cif_dict

  source = _output(emitted=True, order='?', kind='covale')
  # Duplicate numeric auth_seq_id on chain A distinguished by ins_code, plus nonpolymer '.' seq_id.
  source['_atom_site.id'] = ['1', '2', '3']
  source['_atom_site.label_asym_id'] = ['A', 'A', 'B']
  source['_atom_site.label_seq_id'] = ['3', '4', '.']
  source['_atom_site.auth_seq_id'] = ['3', '3', '.']
  source['_atom_site.pdbx_PDB_ins_code'] = ['?', 'A', '?']
  source['_atom_site.label_comp_id'] = ['ALA', 'ALA', 'MG']
  source['_atom_site.label_atom_id'] = ['N', 'N', 'MG']
  source['_atom_site.Cartn_x'] = ['1.25', '2.0', '2.5']
  source['_struct_conn.ptnr1_label_asym_id'] = ['A']
  source['_struct_conn.ptnr1_label_seq_id'] = ['4']
  source['_struct_conn.ptnr1_auth_seq_id'] = ['3']
  source['_struct_conn.pdbx_ptnr1_PDB_ins_code'] = ['A']
  source['_struct_conn.ptnr1_label_atom_id'] = ['N']
  source['_struct_conn.ptnr2_label_asym_id'] = ['B']
  source['_struct_conn.ptnr2_label_seq_id'] = ['.']
  source['_struct_conn.ptnr2_auth_seq_id'] = ['.']
  source['_struct_conn.pdbx_ptnr2_PDB_ins_code'] = ['?']
  source['_struct_conn.ptnr2_label_atom_id'] = ['MG']
  inp = SimpleNamespace(bonded_atom_pairs=(), bonded_atom_types=None, bonded_atom_orders=None, user_ccd=None)
  out = finalize_prediction_cif_dict(cif_dict.CifDict(source), inp)
  assert out['_atom_site.id'] == ['1', '2', '3']
  assert out['_struct_conn.id'] == ['link1']


@pytest.mark.parametrize('kind,order', [('covale', 'doub'), ('metalc', '?')])
def test_nonpolymer_preserved_auth_seq_id_resolves_declared_metadata(kind, order):
  source = _output(emitted=True, order='?', kind='covale')
  source['_atom_site.auth_seq_id'] = ['3', '301']
  source['_struct_conn.ptnr1_label_seq_id'] = ['3']
  source['_struct_conn.ptnr1_auth_seq_id'] = ['3']
  source['_struct_conn.ptnr2_label_seq_id'] = ['.']
  source['_struct_conn.ptnr2_auth_seq_id'] = ['301']
  inp = SimpleNamespace(bonded_atom_pairs=((('A', 3, 'N'), ('B', 1, 'MG')),),
                        bonded_atom_types=(kind,), bonded_atom_orders=(order,), user_ccd=None)
  result = dict(cif_dict.from_string(finalize_prediction_cif(cif_dict.CifDict(source).to_string(), inp)))
  assert result['_struct_conn.conn_type_id'] == [kind]
  assert result['_struct_conn.pdbx_value_order'] == [order]
  assert result['_atom_site.auth_seq_id'] == ['3', '301']


def _source_with_ligand(comp_id: str):
  source = _output(emitted=False)
  source['_atom_site.label_comp_id'] = ['ALA', comp_id]
  source['_atom_site.label_atom_id'] = ['N', 'C1']
  source['_chem_comp.id'] = ['ALA', comp_id]
  source['_chem_comp.type'] = ['L-PEPTIDE LINKING', 'NON-POLYMER']
  return source


def test_user_ccd_matches_chem_comp_id_when_block_name_differs():
  ccd = '''data_custom
_chem_comp.id Z01
_chem_comp.type NON-POLYMER
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
Z01 C1 C
Z01 O1 O
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
Z01 C1 O1 DOUB
'''
  inp = SimpleNamespace(bonded_atom_pairs=(), bonded_atom_types=None, bonded_atom_orders=None, user_ccd=ccd)
  result = dict(cif_dict.from_string(
      finalize_prediction_cif(cif_dict.CifDict(_source_with_ligand('Z01')).to_string(), inp)))
  assert result['_chem_comp.id'] == ['ALA', 'Z01']
  assert result['_chem_comp_atom.comp_id'] == ['Z01', 'Z01']
  assert result['_chem_comp_atom.atom_id'] == ['C1', 'O1']
  assert result['_chem_comp_bond.comp_id'] == ['Z01']
  assert result['_chem_comp_bond.atom_id_1'] == ['C1']
  assert result['_chem_comp_bond.atom_id_2'] == ['O1']


def test_user_ccd_matches_atom_comp_id_without_chem_comp_category():
  ccd = '''data_custom
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
Z01 C1 C
Z01 O1 O
'''
  inp = SimpleNamespace(bonded_atom_pairs=(), bonded_atom_types=None, bonded_atom_orders=None, user_ccd=ccd)
  result = dict(cif_dict.from_string(
      finalize_prediction_cif(cif_dict.CifDict(_source_with_ligand('Z01')).to_string(), inp)))
  assert result['_chem_comp_atom.comp_id'] == ['Z01', 'Z01']
  assert result['_chem_comp_atom.atom_id'] == ['C1', 'O1']


@pytest.mark.parametrize('header,include_chem_comp', [('data_custom', True), ('data_Z01', False)])
def test_user_ccd_synthesizes_missing_comp_id_in_single_component_block(header, include_chem_comp):
  chem_comp = '_chem_comp.id Z01\n_chem_comp.type NON-POLYMER\n' if include_chem_comp else ''
  ccd = f'''{header}
{chem_comp}loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
C1 C
O1 O
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
C1 O1 DOUB
'''
  inp = SimpleNamespace(bonded_atom_pairs=(), bonded_atom_types=None, bonded_atom_orders=None, user_ccd=ccd)
  result = dict(cif_dict.from_string(
      finalize_prediction_cif(cif_dict.CifDict(_source_with_ligand('Z01')).to_string(), inp)))
  assert result['_chem_comp_atom.comp_id'] == ['Z01', 'Z01']
  assert result['_chem_comp_atom.atom_id'] == ['C1', 'O1']
  assert result['_chem_comp_bond.comp_id'] == ['Z01']
  assert result['_chem_comp_bond.atom_id_1'] == ['C1']
  assert result['_chem_comp_bond.atom_id_2'] == ['O1']


def test_user_ccd_multi_component_block_filters_to_present_components():
  ccd = '''data_bundle
loop_
_chem_comp.id
_chem_comp.type
Z01 NON-POLYMER
Z02 NON-POLYMER
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
Z01 C1 C
Z01 O1 O
Z02 N1 N
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
Z01 C1 O1 DOUB
Z02 N1 N2 SING
'''
  inp = SimpleNamespace(bonded_atom_pairs=(), bonded_atom_types=None, bonded_atom_orders=None, user_ccd=ccd)
  result = dict(cif_dict.from_string(
      finalize_prediction_cif(cif_dict.CifDict(_source_with_ligand('Z01')).to_string(), inp)))
  assert result['_chem_comp.id'] == ['ALA', 'Z01']
  assert result['_chem_comp_atom.comp_id'] == ['Z01', 'Z01']
  assert result['_chem_comp_atom.atom_id'] == ['C1', 'O1']
  assert result['_chem_comp_bond.comp_id'] == ['Z01']
  assert result['_chem_comp_bond.atom_id_1'] == ['C1']


def test_user_ccd_does_not_match_stale_header_when_chem_comp_id_differs():
  ccd = '''data_MG
_chem_comp.id OTHER
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
OTHER C1 C
'''
  inp = SimpleNamespace(bonded_atom_pairs=(), bonded_atom_types=None, bonded_atom_orders=None, user_ccd=ccd)
  result = dict(cif_dict.from_string(
      finalize_prediction_cif(cif_dict.CifDict(_output(emitted=False)).to_string(), inp)))
  assert '_chem_comp.id' not in result
  assert '_chem_comp_atom.atom_id' not in result


def test_user_ccd_deduplicates_duplicate_comp_id_across_blocks_last_wins(monkeypatch):
  ccd = '''data_first
_chem_comp.id Z01
_chem_comp.type NON-POLYMER
_chem_comp.name FIRST_NAME
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
Z01 C1 C 0
Z01 O1 O 0
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
Z01 C1 O1 SING
data_second
_chem_comp.id Z01
_chem_comp.type NON-POLYMER
_chem_comp.name SECOND_NAME
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
Z01 C1 C
Z01 N1 N
Z01 S1 S
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
Z01 C1 N1 DOUB
Z01 N1 S1 SING
'''
  real_parse = cif_dict.parse_multi_data_cif
  # Force reversed dict order to verify source-order determinism regardless of hash map iteration.
  monkeypatch.setattr(
      cif_dict,
      'parse_multi_data_cif',
      lambda text: dict(reversed(list(real_parse(text).items()))),
  )
  inp = SimpleNamespace(bonded_atom_pairs=(), bonded_atom_types=None, bonded_atom_orders=None, user_ccd=ccd)
  result = dict(cif_dict.from_string(
      finalize_prediction_cif(cif_dict.CifDict(_source_with_ligand('Z01')).to_string(), inp)))
  assert result['_chem_comp.id'] == ['ALA', 'Z01']
  assert result['_chem_comp.name'] == ['?', 'SECOND_NAME']
  assert result['_chem_comp_atom.comp_id'] == ['Z01', 'Z01', 'Z01']
  assert result['_chem_comp_atom.atom_id'] == ['C1', 'N1', 'S1']
  assert '_chem_comp_atom.charge' not in result
  assert result['_chem_comp_bond.comp_id'] == ['Z01', 'Z01']
  assert result['_chem_comp_bond.atom_id_1'] == ['C1', 'N1']
  assert result['_chem_comp_bond.value_order'] == ['DOUB', 'SING']


def test_user_ccd_multiple_distinct_blocks_follow_source_order(monkeypatch):
  source = _output(emitted=False)
  source['_atom_site.id'] = ['1', '2', '3']
  source['_atom_site.label_asym_id'] = ['A', 'B', 'C']
  source['_atom_site.label_seq_id'] = ['3', '.', '.']
  source['_atom_site.auth_seq_id'] = ['3', '1', '1']
  source['_atom_site.label_comp_id'] = ['ALA', 'Z01', 'Z02']
  source['_atom_site.label_atom_id'] = ['N', 'C1', 'C2']
  source['_atom_site.Cartn_x'] = ['1.25', '2.5', '3.5']
  source['_chem_comp.id'] = ['ALA', 'Z01', 'Z02']
  source['_chem_comp.type'] = ['L-PEPTIDE LINKING', 'NON-POLYMER', 'NON-POLYMER']
  ccd = '''data_second
_chem_comp.id Z02
_chem_comp.type NON-POLYMER
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
Z02 C2 C
data_first
_chem_comp.id Z01
_chem_comp.type NON-POLYMER
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
Z01 C1 C
'''
  real_parse = cif_dict.parse_multi_data_cif
  monkeypatch.setattr(
      cif_dict,
      'parse_multi_data_cif',
      lambda text: dict(sorted(real_parse(text).items())),
  )
  inp = SimpleNamespace(bonded_atom_pairs=(), bonded_atom_types=None, bonded_atom_orders=None, user_ccd=ccd)
  result = dict(cif_dict.from_string(
      finalize_prediction_cif(cif_dict.CifDict(source).to_string(), inp)))
  assert result['_chem_comp.id'] == ['ALA', 'Z02', 'Z01']
  assert result['_chem_comp_atom.comp_id'] == ['Z02', 'Z01']
  assert result['_chem_comp_atom.atom_id'] == ['C2', 'C1']


def test_user_ccd_replaces_existing_atom_and_bond_rows_with_question_mark_padding():
  source = _source_with_ligand('Z01')
  source['_chem_comp_atom.comp_id'] = ['ALA', 'Z01']
  source['_chem_comp_atom.atom_id'] = ['N', 'OLD']
  source['_chem_comp_atom.charge'] = ['0', '-1']
  source['_chem_comp_bond.comp_id'] = ['ALA', 'Z01']
  source['_chem_comp_bond.atom_id_1'] = ['N', 'OLD1']
  source['_chem_comp_bond.atom_id_2'] = ['CA', 'OLD2']
  source['_chem_comp_bond.pdbx_aromatic_flag'] = ['N', 'Y']
  ccd = '''data_custom
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
Z01 C1 C
Z01 O1 O
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
Z01 C1 O1 DOUB
'''
  inp = SimpleNamespace(bonded_atom_pairs=(), bonded_atom_types=None, bonded_atom_orders=None, user_ccd=ccd)
  result = dict(cif_dict.from_string(
      finalize_prediction_cif(cif_dict.CifDict(source).to_string(), inp)))
  assert result['_chem_comp_atom.comp_id'] == ['ALA', 'Z01', 'Z01']
  assert result['_chem_comp_atom.atom_id'] == ['N', 'C1', 'O1']
  assert result['_chem_comp_atom.charge'] == ['0', '?', '?']
  assert result['_chem_comp_atom.type_symbol'] == ['?', 'C', 'O']
  assert result['_chem_comp_bond.comp_id'] == ['ALA', 'Z01']
  assert result['_chem_comp_bond.atom_id_1'] == ['N', 'C1']
  assert result['_chem_comp_bond.atom_id_2'] == ['CA', 'O1']
  assert result['_chem_comp_bond.pdbx_aromatic_flag'] == ['N', '?']
  assert result['_chem_comp_bond.value_order'] == ['?', 'DOUB']


def test_user_ccd_multi_component_block_without_atom_comp_id_is_skipped():
  ccd = '''data_bundle
loop_
_chem_comp.id
_chem_comp.type
Z01 NON-POLYMER
Z02 NON-POLYMER
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
C1 C
O1 O
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
C1 O1 DOUB
'''
  inp = SimpleNamespace(bonded_atom_pairs=(), bonded_atom_types=None, bonded_atom_orders=None, user_ccd=ccd)
  result = dict(cif_dict.from_string(
      finalize_prediction_cif(cif_dict.CifDict(_source_with_ligand('Z01')).to_string(), inp)))
  assert result['_chem_comp.id'] == ['ALA', 'Z01']
  assert '_chem_comp_atom.atom_id' not in result
  assert '_chem_comp_bond.atom_id_1' not in result


@pytest.mark.parametrize(
    'ccd',
    [
        '''data_Z01
_chem_comp_atom.comp_id Z01
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
C1 C
O1 O
''',
        '''data_Z01
_chem_comp_atom.charge 0
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
C1 C
O1 O
''',
    ],
)
def test_user_ccd_ragged_category_columns_raise_value_error(ccd):
  inp = SimpleNamespace(bonded_atom_pairs=(), bonded_atom_types=None, bonded_atom_orders=None, user_ccd=ccd)
  with pytest.raises(ValueError, match=r"Ragged _chem_comp_atom columns in user_ccd block 'Z01'"):
    finalize_prediction_cif(cif_dict.CifDict(_source_with_ligand('Z01')).to_string(), inp)


def test_user_ccd_ignores_cif_placeholder_comp_ids():
  source = _output(emitted=False)
  source['_atom_site.label_comp_id'] = ['ALA', '?']
  ccd = '''data_custom
_chem_comp.id ?
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
? C1 C
'''
  inp = SimpleNamespace(bonded_atom_pairs=(), bonded_atom_types=None, bonded_atom_orders=None, user_ccd=ccd)
  result = dict(cif_dict.from_string(
      finalize_prediction_cif(cif_dict.CifDict(source).to_string(), inp)))
  assert '_chem_comp.id' not in result
  assert '_chem_comp_atom.atom_id' not in result
