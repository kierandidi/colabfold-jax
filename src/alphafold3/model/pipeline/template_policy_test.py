"""Unit tests for template_policy: the axes, and the mmCIF rewrite each needs."""

from absl.testing import absltest
from alphafold3.model import model_registry
from alphafold3.model.pipeline import template_policy

# Two residues of a template chain: SER 1 with two altlocs (A at 0.4, B at 0.6), then SEP 2.
_ATOM_SITE = """loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.auth_comp_id
ATOM 1 N N A SER A 1 1 ? 0.0 0.0 0.0 0.4 SER
ATOM 2 N N B SER A 1 1 ? 0.1 0.0 0.0 0.6 SER
HETATM 3 N N . SEP A 1 2 ? 1.0 0.0 0.0 1.0 SEP
HETATM 4 C CA . SEP A 1 2 ? 2.0 0.0 0.0 1.0 SEP
HETATM 5 P P . SEP A 1 2 ? 3.0 0.0 0.0 1.0 SEP
#
"""


class TemplatePolicyTest(absltest.TestCase):

  def test_default_is_af3(self):
    self.assertTrue(template_policy.is_default({}))
    self.assertTrue(template_policy.is_default(None))
    self.assertFalse(template_policy.is_default({'altloc': 'first'}))

  def test_rejects_unknown_axis_or_value(self):
    with self.assertRaises(ValueError):
      template_policy.resolve({'altloc': 'last'})
    with self.assertRaises(ValueError):
      template_policy.resolve({'colour': 'blue'})

  def test_registry_policies_resolve(self):
    for model, policy in model_registry.TEMPLATE_POLICIES.items():
      with self.subTest(model=model):
        template_policy.resolve(policy)

  def test_global_align_identity_and_subrange(self):
    self.assertEqual(template_policy.global_align('ACDE', 'ACDE'), {0: 0, 1: 1, 2: 2, 3: 3})
    # a query that is the middle of the template chain aligns to it, not to its start
    self.assertEqual(template_policy.global_align('CDE', 'ACDEF'), {0: 1, 1: 2, 2: 3})

  def test_of3_policy(self):
    p = template_policy.resolve(model_registry.TEMPLATE_POLICIES['openfold3'])
    self.assertEqual((p['modified'], p['realign'], p['hit_letter'], p['rank']),
                     ('unk_restype', 'whole_chain', 'parent', True))
    self.assertEqual(model_registry.TEMPLATE_POLICIES['openbind0'], model_registry.TEMPLATE_POLICIES['openfold3'])
    # no other model reads templates OpenFold3's way
    for model, policy in model_registry.TEMPLATE_POLICIES.items():
      if model not in ('openfold3', 'openbind0'):
        self.assertFalse(template_policy.resolve(policy)['rank'])
        self.assertNotEqual(template_policy.resolve(policy)['modified'], 'unk_restype')

  def test_rank_orders_by_identity_times_coverage(self):
    from unittest import mock
    from alphafold3.common import folding_input as fi
    query = 'ACDEFGHIKLMNPQRSTVWY'
    full = {i: i for i in range(20)}
    half = {i: i for i in range(10)}
    tiny = {0: 0}                                                     # score 1/400 < 0.1: dropped
    tpls = [fi.Template(mmcif=str(k), query_to_template_map=m) for k, m in enumerate((half, tiny, full))]
    inp = fi.Input(name='t', chains=[fi.ProteinChain(id='A', sequence=query, ptms=[], unpaired_msa='',
                                                     paired_msa='', templates=tpls)], rng_seeds=[1])
    with mock.patch.object(template_policy, 'template_seqres', return_value=(query, '')):
      out = template_policy.apply(inp, dict(rank=True))
    self.assertEqual([t.mmcif for t in out.chains[0].templates], ['2', '0'])

  def test_first_altloc(self):
    out = template_policy.rewrite_mmcif(_ATOM_SITE, first_altloc=True)
    rows = [l for l in out.splitlines() if l.startswith(('ATOM', 'HETATM'))]
    self.assertEqual([r.split()[1] for r in rows], ['1', '3', '4', '5'])   # altloc B dropped
    self.assertEqual(rows[0].split()[4], '.')

  def test_modified_unk_n(self):
    out = template_policy.rewrite_mmcif(_ATOM_SITE, modified_unk_n=True)
    rows = [l.split() for l in out.splitlines() if l.startswith(('ATOM', 'HETATM'))]
    sep = [r for r in rows if r[8] == '2']
    self.assertEqual(len(sep), 1)                                # only its N
    self.assertEqual((sep[0][0], sep[0][3], sep[0][5], sep[0][14]), ('ATOM', 'N', 'UNK', 'UNK'))
    self.assertEqual(len([r for r in rows if r[8] == '1']), 2)   # altlocs untouched

  def test_no_rewrite_is_identity_on_rows(self):
    out = template_policy.rewrite_mmcif(_ATOM_SITE)
    rows = [l.split() for l in out.splitlines() if l.startswith(('ATOM', 'HETATM'))]
    self.assertEqual(len(rows), 5)

  def test_rf3_atomized_centers_keep_raw_atoms_and_partial_masks(self):
    import datetime
    import types
    import numpy as np
    from alphafold3 import structure
    from alphafold3.common import folding_input as fi
    from alphafold3.constants import mmcif_names
    template = structure.from_atom_arrays(
        name='centers', release_date=datetime.date(2020, 1, 1),
        chain_id=np.array(['A'] * 6, dtype=object),
        chain_type=np.array([mmcif_names.PROTEIN_CHAIN] * 6, dtype=object),
        res_id=np.array([1, 2, 2, 2, 3, 3], np.int32),
        res_name=np.array(['ALA', 'MSE', 'MSE', 'MSE', 'SEP', 'SEP'], dtype=object),
        atom_name=np.array(['CA', 'N', 'C', 'SE', 'N', 'P'], dtype=object),
        atom_element=np.array(['C', 'N', 'C', 'SE', 'N', 'P'], dtype=object),
        atom_x=np.array([12, 1, 3, 7, 4, 9], np.float32),
        atom_y=np.zeros(6, np.float32), atom_z=np.zeros(6, np.float32),
    )
    fold_input = fi.Input(name='centers', rng_seeds=[1], chains=[fi.ProteinChain(
        id='A', sequence='AMS', ptms=[('MSE', 2), ('SEP', 3)], unpaired_msa='', paired_msa='',
        templates=[fi.Template(mmcif=template.to_mmcif(), query_to_template_map={0: 0, 1: 1, 2: 2})])])
    names = np.full((8, 24), '', dtype=object)
    names[0, :3] = ['N', 'CA', 'C']
    names[1:, 0] = ['N', 'C', 'SE', 'CE', 'N', 'P', 'O1P']
    ref_mask = names != ''
    batch = dict(
        token_atoms_layout=types.SimpleNamespace(
            chain_id=np.full((8, 24), 'A', dtype=object),
            res_id=np.broadcast_to(np.array([1, 2, 2, 2, 2, 3, 3, 3])[:, None], (8, 24)),
            atom_name=names),
        ref_mask=ref_mask, is_protein=np.ones(8, bool),
        template_aatype=np.array([[0, 12, 12, 12, 12, 15, 15, 15]], np.int32),
        template_atom_positions=np.full((1, 8, 24, 3), 42, np.float32),
        template_atom_mask=np.ones((1, 8, 24), bool))
    standard = batch['template_atom_positions'][:, 0].copy()
    aatype = batch['template_aatype'].copy()
    template_policy.atomized_template_centers(batch, fold_input)
    np.testing.assert_array_equal(batch['template_atom_positions'][:, 0], standard)
    np.testing.assert_array_equal(batch['template_aatype'], aatype)
    self.assertTrue(batch['template_atom_mask'][:, 0].all())
    for token, x in [(1, 1), (2, 3), (3, 7), (5, 4), (6, 9)]:
      np.testing.assert_array_equal(batch['template_atom_positions'][0, token, 1], [x, 0, 0])
      self.assertEqual(batch['template_atom_mask'][0, token].sum(), 1)
    self.assertFalse(batch['template_atom_mask'][0, [4, 7]].any())
    expected_pos = batch['template_atom_positions'].copy()
    expected_mask = batch['template_atom_mask'].copy()
    batch['token_atoms_layout'].res_id = batch['token_atoms_layout'].res_id * 10
    numbered = types.SimpleNamespace(chains=fold_input.chains, residue_numbering={'A': [10, 20, 30]})
    template_policy.atomized_template_centers(batch, numbered)
    np.testing.assert_array_equal(batch['template_atom_positions'], expected_pos)
    np.testing.assert_array_equal(batch['template_atom_mask'], expected_mask)

  def test_empty_protein_template_and_short_chain_skip(self):
    import types
    import numpy as np
    from alphafold3.common import folding_input as fi

    ligand_only_cif = (
        'data_LIG\n'
        '_entry.id LIG\n'
        '_pdbx_audit_revision_history.revision_date 2020-01-01\n'
        'loop_\n'
        '_entity.id\n'
        '_entity.type\n'
        '1 non-polymer\n'
        'loop_\n'
        '_struct_asym.id\n'
        '_struct_asym.entity_id\n'
        'L 1\n'
        'loop_\n'
        '_atom_site.group_PDB\n'
        '_atom_site.id\n'
        '_atom_site.type_symbol\n'
        '_atom_site.label_atom_id\n'
        '_atom_site.label_alt_id\n'
        '_atom_site.label_comp_id\n'
        '_atom_site.label_asym_id\n'
        '_atom_site.label_entity_id\n'
        '_atom_site.label_seq_id\n'
        '_atom_site.pdbx_PDB_ins_code\n'
        '_atom_site.Cartn_x\n'
        '_atom_site.Cartn_y\n'
        '_atom_site.Cartn_z\n'
        '_atom_site.occupancy\n'
        '_atom_site.B_iso_or_equiv\n'
        '_atom_site.auth_seq_id\n'
        '_atom_site.auth_comp_id\n'
        '_atom_site.auth_asym_id\n'
        '_atom_site.auth_atom_id\n'
        '_atom_site.pdbx_PDB_model_num\n'
        'HETATM 1 C C1 . EDO L 1 . ? 0.0 0.0 0.0 1.0 20.0 1 EDO L C1 1\n'
    )
    seq, date = template_policy.template_seqres(ligand_only_cif)
    self.assertEqual((seq, date), ('', '2020-01-01'))

    # <= 4-token chain and coordinate_target=True template must not crash or modify batch.
    short_inp = fi.Input(name='short', rng_seeds=[1], chains=[fi.ProteinChain(
        id='A', sequence='ACDE', ptms=(), unpaired_msa='', paired_msa='',
        templates=[fi.Template(mmcif=ligand_only_cif, query_to_template_map={0: 0},
                               coordinate_target=True)])])
    names = np.full((4, 24), '', dtype=object)
    names[:, 0] = 'CA'
    batch = dict(
        token_atoms_layout=types.SimpleNamespace(
            chain_id=np.full((4, 24), 'A', dtype=object),
            res_id=np.broadcast_to(np.arange(1, 5)[:, None], (4, 24)),
            atom_name=names),
        ref_mask=names != '', is_protein=np.ones(4, bool),
        asym_id=np.ones(4, np.int32), residue_index=np.arange(4, dtype=np.int32),
        template_aatype=np.full((1, 4), 21, np.int32),
        template_atom_positions=np.zeros((1, 4, 24, 3), np.float32),
        template_atom_mask=np.zeros((1, 4, 24), bool))
    template_policy.unknown_restype_templates(batch, short_inp)
    template_policy.atomized_template_centers(batch, short_inp)
    self.assertFalse(batch['template_atom_mask'].any())

  def test_rewrite_mmcif_structured_edge_cases(self):
    # ATOM-tagged modified residue, wrapped row, colliding chain/monomer ID 'I', duplicate UNK in _chem_comp.
    cif = (
        'data_EDGE\n'
        'loop_\n'
        '_entity_poly.entity_id\n'
        '_entity_poly.type\n'
        '_entity_poly.pdbx_seq_one_letter_code\n'
        '1 polypeptide(L) A(SEP)(I)\n'
        'loop_\n'
        '_entity_poly_seq.entity_id\n'
        '_entity_poly_seq.num\n'
        '_entity_poly_seq.mon_id\n'
        '1 1 ALA\n'
        '1 2 SEP\n'
        '1 3 I\n'
        'loop_\n'
        '_chem_comp.id\n'
        '_chem_comp.type\n'
        'ALA "L-peptide linking"\n'
        'SEP "L-peptide linking"\n'
        'I "L-peptide linking"\n'
        'UNK "L-peptide linking"\n'
        'loop_\n'
        '_atom_site.group_PDB\n'
        '_atom_site.id\n'
        '_atom_site.type_symbol\n'
        '_atom_site.label_atom_id\n'
        '_atom_site.label_alt_id\n'
        '_atom_site.label_comp_id\n'
        '_atom_site.label_asym_id\n'
        '_atom_site.label_entity_id\n'
        '_atom_site.label_seq_id\n'
        '_atom_site.Cartn_x\n'
        '_atom_site.Cartn_y\n'
        '_atom_site.Cartn_z\n'
        '_atom_site.occupancy\n'
        '_atom_site.B_iso_or_equiv\n'
        '_atom_site.auth_comp_id\n'
        '_atom_site.auth_asym_id\n'
        '_atom_site.pdbx_PDB_model_num\n'
        'ATOM 1 N N . ALA I 1 1 0.0 0.0 0.0 1.0 10.0 ALA I 1\n'
        'ATOM 2 N N . SEP I 1 2 1.0 0.0 0.0 1.0 10.0 SEP I 1\n'
        'ATOM 3 C CA . SEP I 1 2 2.0 0.0 0.0 1.0 10.0 SEP I 1\n'
        'ATOM 4 N N . I I 1 3\n'
        '  3.0 0.0 0.0 1.0 10.0 I I 1\n'
        'ATOM 5 C CA . I I 1 3 4.0 0.0 0.0 1.0 10.0 I I 1\n'
    )
    out = template_policy.rewrite_mmcif(cif, modified_unk_n=True)
    from alphafold3.cpp import cif_dict
    d = cif_dict.from_string(out)
    # Only ALA:N, SEP(->UNK):N, and wrapped I(->UNK):N survive; chain ID 'I' is preserved!
    self.assertEqual(list(d['_atom_site.label_comp_id']), ['ALA', 'UNK', 'UNK'])
    self.assertEqual(list(d['_atom_site.label_asym_id']), ['I', 'I', 'I'])
    self.assertEqual(list(d['_atom_site.auth_asym_id']), ['I', 'I', 'I'])
    # _chem_comp.id has no duplicate UNK entries.
    cc_ids = list(d['_chem_comp.id'])
    self.assertEqual(cc_ids.count('UNK'), 1)
    self.assertEqual(list(d['_entity_poly_seq.mon_id']), ['ALA', 'UNK', 'UNK'])


if __name__ == '__main__':
  absltest.main()
