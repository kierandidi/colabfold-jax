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
