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

  def test_boltz2_overlap_and_ties(self):
    # Stock get_local_alignments maps the middle five residues. Both
    # unmatched endpoints still supply template features at offset zero.
    offset = template_policy.boltz_offset_map
    self.assertEqual(offset('AACDEFW', 'VACDEFL'), {i: i for i in range(7)})
    self.assertEqual(offset('ACDEF', 'CDE'), {1: 0, 2: 1, 3: 2})
    self.assertEqual(offset('CDE', 'ACDEF'), {0: 1, 1: 2, 2: 3})
    self.assertEqual(offset('AC', 'ACAC'), {0: 2, 1: 3})
    self.assertEmpty(offset('A', 'W'))

  def test_boltz2_preserves_explicit_coordinate_targets(self):
    from alphafold3.common import folding_input as fi
    sparse = {0: 0, 3: 1}
    target = fi.Template(mmcif=_ATOM_SITE, query_to_template_map=sparse, coordinate_target=True)
    chain = fi.ProteinChain(id='A', sequence='ACDE', ptms=[], unpaired_msa='',
                            paired_msa='', templates=[target])
    job = fi.Input(name='template', chains=[chain], rng_seeds=[1])
    output = template_policy.apply(job, model_registry.TEMPLATE_POLICIES['boltz2'])
    [kept] = output.chains[0].templates
    self.assertIs(kept, target)
    self.assertEqual(kept.query_to_template_map, sparse)

  def test_of3_policy(self):
    p = template_policy.resolve(model_registry.TEMPLATE_POLICIES['openfold3'])
    self.assertEqual((p['modified'], p['realign'], p['hit_letter'], p['rank']),
                     ('unk_restype', 'kalign', 'parent', True))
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

  def test_kalign_map_cli_fallback_when_package_missing(self):
    import builtins
    import os
    import stat
    import tempfile
    from unittest import mock

    real_import = builtins.__import__

    def no_kalign_pkg(name, *args, **kwargs):
      if name == 'kalign':
        raise ModuleNotFoundError("No module named 'kalign'")
      return real_import(name, *args, **kwargs)

    with tempfile.TemporaryDirectory() as tmpdir:
      script = os.path.join(tmpdir, 'kalign')
      with open(script, 'w') as f:
        f.write(
            '#!/bin/sh\n'
            'out=""\n'
            'while [ $# -gt 0 ]; do\n'
            '  if [ "$1" = "-o" ]; then out="$2"; shift 2; else shift; fi\n'
            'done\n'
            'printf ">query\\nMQIFVK\\nTLTGKT\\n>template\\n--IFVK\\nTLTG--\\n" > "$out"\n'
        )
      os.chmod(script, stat.S_IRWXU)
      with mock.patch.object(builtins, '__import__', side_effect=no_kalign_pkg), \
           mock.patch('shutil.which', return_value=script):
        mapping = template_policy.kalign_map('MQIFVKTLTGKT', 'IFVKTLTG')
    self.assertEqual(mapping, {2: 0, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7})

  def test_kalign_map_errors_without_package_or_cli(self):
    import builtins
    from unittest import mock

    real_import = builtins.__import__

    def no_kalign_pkg(name, *args, **kwargs):
      if name == 'kalign':
        raise ModuleNotFoundError("No module named 'kalign'")
      return real_import(name, *args, **kwargs)

    with mock.patch.object(builtins, '__import__', side_effect=no_kalign_pkg), \
         mock.patch('shutil.which', return_value=None):
      with self.assertRaisesRegex(RuntimeError, 'kalign'):
        template_policy.kalign_map('MQIFVKTLTGKT', 'MQIFVKTLTGKT')

  def test_kalign_policy_and_prefilter(self):
    import datetime
    from unittest import mock
    import numpy as np
    from alphafold3 import structure
    from alphafold3.common import folding_input as fi
    from alphafold3.constants import mmcif_names, residue_names

    policy = dict(modified='unk_n', realign='kalign', prefilter=True, hit_letter='X')
    self.assertEqual(
        template_policy.resolve(policy),
        dict(altloc='occupancy', modified='unk_n', realign='kalign',
             prefilter=True, hit_letter='X', rank=False),
    )

    query = 'MQIFVKTLTGKS'
    one_to_three = residue_names.PROTEIN_COMMON_ONE_TO_THREE

    def make_cif(res_names, release_date):
      n = len(res_names)
      s = structure.from_atom_arrays(
          name='tpl',
          release_date=release_date,
          chain_id=np.array(['A'] * n, dtype=object),
          chain_type=np.array([mmcif_names.PROTEIN_CHAIN] * n, dtype=object),
          res_id=np.arange(1, n + 1, dtype=np.int32),
          res_name=np.array(res_names, dtype=object),
          atom_name=np.array(['N'] * n, dtype=object),
          atom_element=np.array(['N'] * n, dtype=object),
          atom_x=np.arange(n, dtype=np.float32),
          atom_y=np.zeros(n, dtype=np.float32),
          atom_z=np.zeros(n, dtype=np.float32),
      )
      return s.to_mmcif()

    std_names = [one_to_three[c] for c in query]
    mod_names = std_names[:-1] + ['SEP']
    cif_self = make_cif(std_names, datetime.date(2016, 6, 1))
    cif_mod = make_cif(mod_names, datetime.date(2016, 6, 1))
    cif_late = make_cif(mod_names, datetime.date(2022, 1, 1))
    full_map = {i: i for i in range(len(query))}

    def fake_kalign(q, t):
      return {i: i for i in range(min(len(q), len(t)))}

    inp = fi.Input(
        name='protenix_tpl',
        rng_seeds=[1],
        chains=[fi.ProteinChain(
            id='A', sequence=query, ptms=[], unpaired_msa='', paired_msa='',
            templates=[
                fi.Template(mmcif=cif_self, query_to_template_map=full_map),
                fi.Template(mmcif=cif_late, query_to_template_map=full_map),
                fi.Template(mmcif=cif_mod, query_to_template_map=full_map),
                fi.Template(mmcif=cif_mod, query_to_template_map=full_map),
            ])],
    )
    with mock.patch.object(template_policy, 'kalign_map', side_effect=fake_kalign):
      out = template_policy.apply(inp, policy)
    self.assertEqual(len(out.chains[0].templates), 1)
    kept_cif = out.chains[0].templates[0].mmcif
    self.assertNotIn(' SEP ', kept_cif)
    self.assertIn(' UNK ', kept_cif)


if __name__ == '__main__':
  absltest.main()
