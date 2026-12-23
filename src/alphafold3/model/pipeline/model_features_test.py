# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0. To view a copy of
# this license, visit https://creativecommons.org/licenses/by-nc-sa/4.0/

"""Tests for the per-model featurisation conventions.

Every convention here is SILENT when it is wrong: the batch stays the right
shape, the model runs, and the fold is merely worse. So each is pinned against
what the source model actually does rather than against a previous run.
"""

import numpy as np

from absl.testing import absltest
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features


def _atom_window_batch(num_subsets=6, q_size=32, k_size=128, n_real=None):
  """A minimal batch carrying only the atom-attention gathers."""
  n_padded = num_subsets * q_size
  n_real = n_padded if n_real is None else n_real
  flat = np.arange(n_padded)
  mask = flat < n_real
  return {
      'token_atoms_to_queries:gather_idxs': flat.reshape(num_subsets, q_size),
      'token_atoms_to_queries:gather_mask': mask.reshape(num_subsets, q_size),
      'queries_to_keys:gather_idxs': np.zeros((num_subsets, k_size), np.int32),
      'queries_to_keys:gather_mask': np.zeros((num_subsets, k_size), bool),
      'tokens_to_queries:gather_idxs': (flat // 4).reshape(num_subsets, q_size),
      'tokens_to_queries:gather_mask': mask.reshape(num_subsets, q_size),
      'tokens_to_keys:gather_idxs': np.zeros((num_subsets, k_size), np.int32),
      'tokens_to_keys:gather_mask': np.zeros((num_subsets, k_size), bool),
  }


class KeyWindowTest(absltest.TestCase):

  def test_padding_masks_the_edge_blocks_instead_of_sliding_them(self):
    """opendde/protenix pad the key window; AF3 slides it back in bounds.

    Both give each block of 32 queries a 128-key window running from
    block_start - 48 to block_start + 79. AF3 shifts a window that runs off
    either end bodily back inside the atom count, so every block keeps 128 valid
    keys. opendde zero-pads instead and masks those slots, so its edge blocks
    genuinely see fewer neighbours -- and the ones they do see sit at DIFFERENT
    key slots, so the per-slot pair bias is misaligned too.
    """
    batch = model_features._padded_key_window(_atom_window_batch())

    keep = np.asarray(batch['queries_to_keys:gather_mask'])
    # The first block's leading 48 keys are before atom 0, the last block's
    # trailing 48 are past the end. Interior blocks are untouched.
    self.assertEqual(keep[0, :48].sum(), 0)
    self.assertTrue(keep[0, 48:].all())
    self.assertEqual(keep[-1, -48:].sum(), 0)
    for block in range(2, 4):
      self.assertTrue(keep[block].all(), f'interior block {block} lost keys')

  def test_padding_never_points_a_key_outside_the_atoms(self):
    batch = model_features._padded_key_window(_atom_window_batch())
    idxs = np.asarray(batch['queries_to_keys:gather_idxs'])
    self.assertTrue((idxs >= 0).all())
    self.assertTrue((idxs < 6 * 32).all())

  def test_padding_masks_atoms_that_are_only_padding(self):
    # A window slot may be in bounds and still be padding: the batch is padded
    # up to whole blocks, and those atoms are not real.
    batch = model_features._padded_key_window(_atom_window_batch(n_real=100))
    idxs = np.asarray(batch['queries_to_keys:gather_idxs'])
    keep = np.asarray(batch['queries_to_keys:gather_mask'])
    self.assertFalse(keep[idxs >= 100].any())

  def test_the_circular_window_wraps_rather_than_clipping(self):
    """chai-1 takes the window modulo the padded atom count.

    So the first block's leading 48 keys land at the END of the atom list, not
    at atom 0 -- which is where they land if you clip, and where AF3's slide
    would put real neighbours.
    """
    batch = model_features._circular_key_window(_atom_window_batch())
    idxs = np.asarray(batch['queries_to_keys:gather_idxs'])
    n_padded = 6 * 32
    np.testing.assert_array_equal(idxs[0, :48],
                                  np.arange(n_padded - 48, n_padded))
    self.assertTrue((idxs >= 0).all() and (idxs < n_padded).all())

  def test_the_two_conventions_disagree_only_at_the_edges(self):
    padded = model_features._padded_key_window(_atom_window_batch())
    circular = model_features._circular_key_window(_atom_window_batch())
    p = np.asarray(padded['queries_to_keys:gather_idxs'])
    c = np.asarray(circular['queries_to_keys:gather_idxs'])
    # The window reaches 48 atoms back and 79 forward, so with 32 queries per
    # block the first TWO and last TWO blocks run off the end; everything
    # between them is in bounds and the conventions cannot differ there.
    np.testing.assert_array_equal(p[2:-2], c[2:-2])
    self.assertFalse(np.array_equal(p[0], c[0]))
    self.assertFalse(np.array_equal(p[1], c[1]))


class ApplyTest(absltest.TestCase):

  def test_a_model_with_no_conventions_is_untouched(self):
    # openfold3 used to be in this list and is not any more: it declares
    # `centre_conformers` (model_config.CENTRE_REF_CONFORMERS). That knob had to
    # become a real featurise entry precisely BECAUSE openfold3 had none --
    # every caller guards the whole step on `if spec.featurise:`, so an empty
    # entry meant the convention never ran for the model it mattered most for.
    # ...and intellifold2 is not in it any more either, for the same reason: it
    # declares `qblock_keys` (its atom key window DUPLICATES the edge windows,
    # aligned to the padded query-block count). This list is a standing
    # invitation to rot -- every model that gains a convention has to leave it --
    # so it holds only the reference now.
    for name in ('alphafold3',):
      with self.subTest(model=name):
        before = _atom_window_batch()
        after = model_features.apply(_atom_window_batch(),
                                     model_registry.get(name))
        for key, value in before.items():
          np.testing.assert_array_equal(np.asarray(after[key]), value)

  def test_opendde_without_a_refeaturise_callable_is_an_error(self):
    # Rather than silently skipping the structural-token batch its diffusion
    # runs on, which would fold the residue tokens and look almost right.
    with self.assertRaises(ValueError):
      model_features.apply(_atom_window_batch(), model_registry.get('opendde'))


class _Chain:

  def __init__(self, chain_id, ptms=()):
    self.id = chain_id
    self.ptms = list(ptms)


class _FoldInput:

  def __init__(self, chains):
    self.chains = chains


def _token_batch(asym_id, residue_index, aatype=None):
  asym_id = np.asarray(asym_id)
  aatype = np.asarray(aatype if aatype is not None else np.zeros_like(asym_id))
  # The fields every featurised batch carries and the modified-residue
  # conventions read (749f425): chain-type flags, and a query-only MSA whose
  # profile is the query's one-hot.
  return {
      'asym_id': asym_id,
      'residue_index': np.asarray(residue_index),
      'aatype': aatype,
      'is_rna': np.zeros_like(asym_id),
      'is_dna': np.zeros_like(asym_id),
      'msa': aatype[None].copy(),
      'msa_mask': np.ones((1,) + aatype.shape, np.float32),
      'profile': np.eye(31, dtype=np.float32)[aatype],
  }


class CyclicPeriodTest(absltest.TestCase):
  """Cyclic is not a per-model convention: it wraps the SHARED encoding."""

  def test_every_chain_wraps_at_its_own_residue_count(self):
    batch = _token_batch([1, 1, 1, 2, 2, 0], [1, 2, 3, 1, 2, 0])
    out = model_features.cyclic_period(batch)['cyclic_period']
    np.testing.assert_array_equal(out, [3, 3, 3, 2, 2, 0])

  def test_the_period_is_residues_not_tokens(self):
    """A ligand contributes many tokens at ONE residue index.

    Wrapping on the token count would misplace every polymer offset in the same
    chain, and nothing would error.
    """
    batch = _token_batch([1, 1, 1, 1], [1, 2, 3, 3])
    out = model_features.cyclic_period(batch)['cyclic_period']
    np.testing.assert_array_equal(out, [3, 3, 3, 3])

  def test_naming_chains_leaves_the_others_linear(self):
    batch = _token_batch([1, 1, 2, 2], [1, 2, 1, 2])
    fold_input = _FoldInput([_Chain('A'), _Chain('B')])
    out = model_features.cyclic_period(batch, ['B'],
                                       fold_input=fold_input)['cyclic_period']
    np.testing.assert_array_equal(out, [0, 0, 2, 2])

  def test_an_unknown_chain_id_is_an_error(self):
    batch = _token_batch([1, 1], [1, 2])
    with self.assertRaises(ValueError):
      model_features.cyclic_period(batch, ['Z'],
                                   fold_input=_FoldInput([_Chain('A')]))


class ModifiedResidueTest(absltest.TestCase):
  """Boltz-2 reads a modified residue as one token, UNK, and a flag -- all three.

  Measured on phospho-ubiquitin: the restype alone leaves the phosphate 6.42 A
  out, the flag alone 6.53 A, the two together 3.10 A.
  """

  def test_the_flag_and_the_restype_land_on_the_modified_residue(self):
    batch = _token_batch([1, 1, 1, 2], [1, 2, 3, 1], aatype=[5, 6, 7, 8])
    fold_input = _FoldInput([_Chain('A', [('PTR', 2)]), _Chain('B')])
    out = model_features._mark_modified_residues(batch, fold_input,
                                                 unknown_restype=True)
    np.testing.assert_array_equal(out['is_modified'], [0, 1, 0, 0])
    self.assertEqual(int(out['aatype'][1]), 20)   # UNK, not the parent restype
    np.testing.assert_array_equal(out['aatype'][[0, 2, 3]], [5, 7, 8])

  def test_every_token_of_an_atomised_residue_is_marked(self):
    """Under AF3's convention one residue is several tokens sharing one index.

    So the tokens have to be found by (chain, residue), not by position.
    """
    batch = _token_batch([1, 1, 1, 1], [1, 2, 2, 3], aatype=[5, 6, 6, 7])
    out = model_features._mark_modified_residues(
        batch, _FoldInput([_Chain('A', [('PTR', 2)])]))
    np.testing.assert_array_equal(out['is_modified'], [0, 1, 1, 0])

  def test_the_restype_change_is_opt_in(self):
    # Every family except boltz2 keeps AF3's convention, the PARENT restype.
    batch = _token_batch([1, 1], [1, 2], aatype=[5, 6])
    out = model_features._mark_modified_residues(
        batch, _FoldInput([_Chain('A', [('PTR', 2)])]))
    np.testing.assert_array_equal(out['aatype'], [5, 6])
    np.testing.assert_array_equal(out['is_modified'], [0, 1])


  def test_intellifold_modified_letters_use_the_authored_ccd(self):
    for code in ('SEP', 'RFDCUSTOM'):
      for letter, restype in ((None, 15 if code == 'SEP' else 20),
                             ('A', 0), ('c', 4), ('?', 20), ('.', 20),
                             ('X', 20), ('AR', 20), ("''", 20)):
        with self.subTest(code=code, letter=letter):
          fold = _FoldInput([_Chain('A', [(code, 2)]), _Chain('B')])
          fold.user_ccd = (f'data_{code}\n_chem_comp.one_letter_code {letter}\n'
                           if letter is not None else None)
          batch = _token_batch([1, 1, 1, 2], [1, 2, 2, 1], [5, 6, 6, 8])
          model_features._modified_restype_protein_letter(batch, fold)
          expected = np.array([5, restype, restype, 8])
          np.testing.assert_array_equal(batch['aatype'], expected)
          np.testing.assert_array_equal(batch['msa'], expected[None])
          np.testing.assert_array_equal(batch['profile'], np.eye(31)[expected])

  def test_boltz_modified_bonds_use_the_authored_ccd(self):
    for code in ('SEP', 'RFDCUSTOM'):
      for order, aromatic, kind in ((None, 'N', 2 if code == 'SEP' else 0),
                                    ('DOUB', 'N', 3), ('TRIP', 'N', 4),
                                    ('SING', 'Y', 5)):
        with self.subTest(code=code, order=order, aromatic=aromatic):
          fold = _FoldInput([_Chain('A', [(code, 2)]), _Chain('B')])
          fold.user_ccd = (f'data_{code}\n_chem_comp_bond.atom_id_1 N\n'
                           f'_chem_comp_bond.atom_id_2 CA\n'
                           f'_chem_comp_bond.value_order {order}\n'
                           f'_chem_comp_bond.pdbx_aromatic_flag {aromatic}\n'
                           if order is not None else None)
          batch = _token_batch([1, 1, 2], [1, 2, 1])
          batch['ref_mask'] = np.ones((3, 2), bool)
          batch['ref_atom_name_chars'] = np.tile(
              [[ord(c) - 32 for c in name.ljust(4)] for name in ('N', 'CA')],
              (3, 1, 1))
          key = 'token_atoms_to_pseudo_beta:gather_idxs'
          batch[key] = np.array([1, 3, 5])
          model_features._modified_self_bonds(batch, fold)
          np.testing.assert_array_equal(batch['self_bond_type'], [0, kind, 0])
          np.testing.assert_array_equal(batch[key], [1, 2 if kind else 3, 5])


class EmptyTemplateGapTest(absltest.TestCase):

  def test_protenix_empty_slot_is_per_chain_before_template_padding(self):
    # Vendor TemplateFeatureAssemblyLine.assemble builds one GAP slot for a
    # chain without templates, then zero-pads each chain to four slots.
    aatype = np.zeros((4, 5), np.int32)
    aatype[0, :2] = [3, 7]
    mask = np.zeros((4, 5, 24), np.float32)
    mask[0, :2, :4] = 1
    batch = {'template_aatype': aatype.copy(), 'template_atom_mask': mask.copy(),
             'asym_id': np.array([1, 1, 2, 3, 0])}
    model_features._empty_template_gap(batch, slots='first')
    want = aatype.copy()
    want[0, 2:4] = 21  # AF3 GAP, mapped to vendor GAP=31 in the embedder.
    np.testing.assert_array_equal(batch['template_aatype'], want)
    np.testing.assert_array_equal(batch['template_atom_mask'], mask)

  def test_all_slot_dummy_remains_a_batch_level_fallback(self):
    aatype = np.zeros((4, 2), np.int32)
    mask = np.zeros((4, 2, 24), np.float32)
    mask[0, 0, :4] = 1
    batch = {'template_aatype': aatype.copy(), 'template_atom_mask': mask,
             'asym_id': np.array([1, 2])}
    model_features._empty_template_gap(batch, slots='all')
    np.testing.assert_array_equal(batch['template_aatype'], aatype)

  def test_atoms_mode_gaps_every_slot_and_token_without_atoms(self):
    # openfold3 starts every (slot, token) as GAP: a real template keeps what it covers, the rest reads 21
    aatype = np.zeros((4, 5), np.int32)
    aatype[0, :3] = [3, 7, 21]
    mask = np.zeros((4, 5, 24), np.float32)
    mask[0, :2, :4] = 1
    batch = {'template_aatype': aatype, 'template_atom_mask': mask}
    model_features._empty_template_gap(batch, slots='atoms')
    want = np.full((4, 5), 21)
    want[0, :2] = [3, 7]
    np.testing.assert_array_equal(batch['template_aatype'], want)

  def test_atoms_mode_matches_all_without_templates(self):
    batches = [{'template_aatype': np.zeros((4, 3), np.int32), 'template_atom_mask': np.zeros((4, 3, 24))}
               for _ in range(2)]
    model_features._empty_template_gap(batches[0], slots='all')
    model_features._empty_template_gap(batches[1], slots='atoms')
    np.testing.assert_array_equal(batches[0]['template_aatype'], batches[1]['template_aatype'])


class ChaiRowOrderTest(absltest.TestCase):

  def test_np126_argsort_matches_numpy_126(self):
    # numpy 1.26.4 (chai-lab's venv, a CPU without AVX-512): argsort of 72
    # bfd_uniclust priorities and the query's, the order chai read a 73-row
    # aligned.pqt in (vendor_native_parity chai1 paired_msa)
    order = model_features._np126_argsort([2] * 72 + [-1])
    self.assertEqual(order[:12], [72, 51, 50, 49, 48, 47, 46, 52, 45, 43, 42, 41])
    self.assertEqual(sorted(order), list(range(73)))

  def test_np126_argsort_sorts(self):
    rng = np.random.default_rng(0)
    for n in (1, 2, 15, 16, 17, 100, 1000):
      v = rng.integers(-1, 4, size=n)
      order = model_features._np126_argsort(v.tolist())
      np.testing.assert_array_equal(v[order], np.sort(v))


def _constraint_input(constraints):
  import json
  from alphafold3.common import folding_input
  return folding_input.Input.from_json(json.dumps({
      'dialect': 'alphafold3', 'version': 4, 'name': 't', 'modelSeeds': [1], 'constraints': constraints,
      'sequences': [{'protein': {'id': 'A', 'sequence': 'MKVLA'}},
                    {'ligand': {'id': 'L', 'ccdCodes': ['ATP']}}]}))


def _constraint_batch():
  """Tokens A1..A5 (A3 two tokens, as a modified residue might be), then three ligand atom tokens, then padding."""
  import types
  rows = [('A', 1, ['N', 'CA']), ('A', 2, ['CA']), ('A', 3, ['CA']), ('A', 3, ['SG']), ('A', 4, ['CA']),
          ('A', 5, ['CA']), ('L', 1, ['PG']), ('L', 1, ['O1G']), ('L', 1, ['PB']), ('', 0, [])]
  num, width = len(rows), 2
  chain, res, name = (np.full((num, width), '', object), np.zeros((num, width), int),
                      np.full((num, width), '', object))
  mask = np.zeros((num, width), bool)
  for t, (c, r, names) in enumerate(rows):
    for a, n in enumerate(names):
      chain[t, a], res[t, a], name[t, a], mask[t, a] = c, r, n, True
  return {'ref_mask': mask, 'token_atoms_layout': types.SimpleNamespace(chain_id=chain, res_id=res, atom_name=name)}


class ConstraintTest(absltest.TestCase):

  def test_boltz2_pocket_then_contact(self):
    # featurizerv2.py inference branch: UNSELECTED everywhere; pocket marks every token of a pocket residue against
    # the whole binder both ways; a contact marks only the FIRST token of each end and overwrites the pocket
    fi = _constraint_input([
        {'pocket': {'binder': 'L', 'contacts': [['A', 3]], 'maxDistance': 6.0}},
        {'contact': {'token1': ['A', 3], 'token2': ['L', 1, 'PB'], 'maxDistance': 9.0}}])
    b = model_features._boltz2_constraints(_constraint_batch(), fi)
    cls, thr = b['contact_conditioning'], b['contact_threshold']
    np.testing.assert_array_equal(cls[2, 6:9], [2, 2, 4])     # A3's first token: PG, O1G pocket; PB the contact
    np.testing.assert_array_equal(cls[3, 6:9], [2, 2, 2])     # A3's second token: pocket only
    np.testing.assert_array_equal(cls[6:9, 3], [3, 3, 3])     # binder -> pocket
    self.assertEqual(cls[8, 2], 4)
    self.assertEqual(thr[2, 8], 9.0)
    self.assertEqual(thr[3, 6], 6.0)
    self.assertEqual(cls[0, 1], 1)                            # untouched pairs UNSELECTED
    self.assertTrue((cls[9] == -1).all() and (cls[:, 9] == -1).all())

  def test_boltz2_names(self):
    with self.assertRaisesRegex(ValueError, 'named by its atom'):
      model_features._boltz2_constraints(_constraint_batch(), _constraint_input(
          [{'contact': {'token1': ['A', 1], 'token2': ['L', 1], 'maxDistance': 8.0}}]))
    with self.assertRaisesRegex(ValueError, 'names no token'):
      model_features._boltz2_constraints(_constraint_batch(), _constraint_input(
          [{'contact': {'token1': ['A', 1], 'token2': ['L', 1, 'C8'], 'maxDistance': 8.0}}]))

  def test_chai1_directed_contact_and_pocket(self):
    # token_dist_restraint.py: [token1, token2] only; token_pair_pocket_restraint.py: [pocket residue, every binder
    # token]; -1 everywhere else
    fi = _constraint_input([
        {'contact': {'token1': ['A', 1], 'token2': ['A', 5], 'maxDistance': 8.0}},
        {'pocket': {'binder': 'L', 'contacts': [['A', 2]], 'maxDistance': 6.0}}])
    b = model_features._chai1_constraints(_constraint_batch(), fi)
    contact, pocket = b['token_distance_restraint'], b['token_pair_pocket_restraint']
    self.assertEqual(contact[0, 5], 8.0)
    self.assertEqual(contact[5, 0], -1.0)
    self.assertEqual((contact != -1).sum(), 1)
    np.testing.assert_array_equal(pocket[1, 6:9], [6.0] * 3)
    self.assertEqual((pocket != -1).sum(), 3)

  def test_chai1_refuses_what_chai_lab_would_drop(self):
    for spec, msg in ((['A', 3], 'exactly one token'), (['L', 1, 'PG'], 'not atoms'), (['A', 1, 'CA'], 'not atoms')):
      with self.assertRaisesRegex(ValueError, msg):
        model_features._chai1_constraints(_constraint_batch(), _constraint_input(
            [{'contact': {'token1': ['A', 2], 'token2': spec, 'maxDistance': 8.0}}]))
    with self.assertRaisesRegex(ValueError, 'protein residues only'):
      model_features._chai1_constraints(_constraint_batch(), _constraint_input(
          [{'contact': {'token1': ['A', 2], 'token2': ['L', 1], 'maxDistance': 8.0}}]))

  def test_untrained_models_refuse(self):
    pocket = _constraint_input([{'pocket': {'binder': 'L', 'contacts': [['A', 3]], 'maxDistance': 6.0}}])
    contact = _constraint_input([{'contact': {'token1': ['A', 1], 'token2': ['A', 5], 'maxDistance': 8.0}}])
    for name in ('alphafold3', 'protenix2', 'openfold3', 'mol1'):
      with self.assertRaisesRegex(ValueError, 'not trained'):
        model_features.check_constraints_supported(contact, model_registry.get(name))
    model_features.check_constraints_supported(pocket, model_registry.get('boltz2'))
    model_features.check_constraints_supported(contact, model_registry.get('bioemu2'))
    with self.assertRaisesRegex(ValueError, 'contact conditioning only'):
      model_features.check_constraints_supported(pocket, model_registry.get('bioemu2'))

  def test_json_round_trip(self):
    from alphafold3.common import folding_input
    fi = _constraint_input([{'pocket': {'binder': 'L', 'contacts': [['A', 3]], 'maxDistance': 6.0}},
                            {'contact': {'token1': ['A', 1], 'token2': ['L', 1, 'PG'], 'maxDistance': 8}}])
    self.assertEqual(folding_input.Input.from_json(fi.to_json()).constraints, fi.constraints)
    with self.assertRaisesRegex(ValueError, 'beyond chain'):
      _constraint_input([{'contact': {'token1': ['A', 6], 'token2': ['A', 1], 'maxDistance': 8.0}}])


class ContinuousPolymerBondTest(absltest.TestCase):

  def test_adjacent_sidechain_links_are_refused_before_filtering(self):
    for atoms in [('SG', 'SG'), ('CG', 'N')]:
      for reverse in (False, True):
        with self.subTest(atoms=atoms, reverse=reverse):
          batch, fold_input = self._fixture()
          pair = (('C', 30, atoms[0]), ('C', 40, atoms[1]))
          fold_input.bonded_atom_pairs = (pair[::-1] if reverse else pair,)
          before = batch['tokens_to_ligand_ligand_bonds:gather_mask'].copy()
          with self.assertRaisesRegex(ValueError, 'cannot represent.*adjacent polymer'):
            model_features._filter_continuous_polymer_bonds(batch, fold_input)
          np.testing.assert_array_equal(
              batch['tokens_to_ligand_ligand_bonds:gather_mask'], before)

  def test_declared_linear_backbone_links_remain_supported(self):
    for names, atoms in [(('GLY', 'SEP'), ('C', 'N')),
                         (('DA', 'DC'), ("O3'", 'P'))]:
      for reverse in (False, True):
        with self.subTest(names=names, reverse=reverse):
          batch, fold_input = self._fixture()
          batch['token_atoms_layout'].res_name[0, 0] = names[0]
          batch['token_atoms_layout'].res_name[1:3, 0] = names[1]
          pair = (('C', 30, atoms[0]), ('C', 40, atoms[1]))
          fold_input.bonded_atom_pairs = (pair[::-1] if reverse else pair,)
          model_features._filter_continuous_polymer_bonds(batch, fold_input)
          self.assertFalse(batch['tokens_to_ligand_ligand_bonds:gather_mask'][0].any())

  def test_ligand_ccd_and_discontinuous_links_are_not_refused(self):
    for ligand in (False, True):
      batch, fold_input = self._fixture()
      if ligand:
        batch['token_atoms_layout'].res_name[0, 0] = 'ATP'
        pair = (('C', 30, 'P'), ('C', 40, 'OG'))
      else:
        pair = (('C', 30, 'SG'), ('C', 90, 'SG'))
      fold_input.bonded_atom_pairs = (pair,)
      model_features._filter_continuous_polymer_bonds(batch, fold_input)
      if ligand:
        self.assertTrue(batch['tokens_to_ligand_ligand_bonds:gather_mask'][0].all())

  def _fixture(self):
    from types import SimpleNamespace
    # GLY--SEP--TPO--ASP, with two tokens of SEP, another chain, a ligand,
    # and a distant residue. Author IDs deliberately differ from model IDs.
    names = ['GLY', 'SEP', 'SEP', 'TPO', 'ASP', 'SEP', 'ATP', 'CYS', '']
    chains = ['C', 'C', 'C', 'C', 'C', 'D', 'C', 'C', '']
    residues = [30, 40, 40, 50, 60, 40, 70, 90, 0]
    pairs = np.array([(0, 1), (1, 2), (2, 3), (3, 4), (1, 5),
                      (4, 6), (1, 7), (0, 8)], np.int32)
    mask = np.ones(pairs.shape, bool)
    mask[-1] = False
    layout = SimpleNamespace(
        chain_id=np.array(chains)[:, None],
        res_id=np.array(residues)[:, None],
        res_name=np.array(names)[:, None])
    batch = {'token_atoms_layout': layout,
             'ref_mask': np.array([True] * 8 + [False])[:, None]}
    for prefix in ('tokens_to_polymer_ligand_bonds', 'tokens_to_ligand_ligand_bonds'):
      batch[f'{prefix}:gather_idxs'] = pairs.copy()
      batch[f'{prefix}:gather_mask'] = mask.copy()
    batch['ligand_ligand_bond_order'] = np.arange(len(pairs))
    fold_input = SimpleNamespace(user_ccd=None, bonded_atom_pairs=(),
                                 model_residue_id=lambda c, r: r // 10)
    return batch, fold_input

  def test_vendor_rule_filters_existing_gathers_without_authored_pairs(self):
    batch, fold_input = self._fixture()
    before = {k: v.copy() for k, v in batch.items() if isinstance(v, np.ndarray)}
    model_features._declared_polymer_bonds(batch, fold_input, rule='discontinuous')
    for prefix in ('tokens_to_polymer_ligand_bonds', 'tokens_to_ligand_ligand_bonds'):
      # Keep SEP's internal bond, the interchain link, ligand link, and
      # nonconsecutive polymer crosslink. Exclude the three backbone links.
      np.testing.assert_array_equal(
          batch[f'{prefix}:gather_mask'].all(axis=1),
          [False, True, False, False, True, True, True, False])
      np.testing.assert_array_equal(batch[f'{prefix}:gather_idxs'],
                                    before[f'{prefix}:gather_idxs'])
    np.testing.assert_array_equal(batch['ligand_ligand_bond_order'],
                                  before['ligand_ligand_bond_order'])

  def test_other_model_rules_keep_existing_gathers(self):
    for rule in ('all', 'ligand'):
      batch, fold_input = self._fixture()
      expected = batch['tokens_to_ligand_ligand_bonds:gather_mask'].copy()
      model_features._declared_polymer_bonds(batch, fold_input, rule=rule)
      np.testing.assert_array_equal(
          batch['tokens_to_ligand_ligand_bonds:gather_mask'], expected)

  def test_existing_input_api_uses_sequence_positions(self):
    batch, fold_input = self._fixture()
    batch['token_atoms_layout'].res_id //= 10
    del fold_input.model_residue_id
    model_features._declared_polymer_bonds(batch, fold_input, rule='discontinuous')
    np.testing.assert_array_equal(
        batch['tokens_to_ligand_ligand_bonds:gather_mask'].all(axis=1),
        [False, True, False, False, True, True, True, False])

  def test_numbering_gaps_are_not_continuous(self):
    batch, fold_input = self._fixture()
    fold_input.model_residue_id = lambda c, r: r
    expected = batch['tokens_to_ligand_ligand_bonds:gather_mask'].copy()
    model_features._declared_polymer_bonds(batch, fold_input, rule='discontinuous')
    np.testing.assert_array_equal(
        batch['tokens_to_ligand_ligand_bonds:gather_mask'], expected)


class MetalTokenBondTest(absltest.TestCase):
  """A declared bond to a metal is no token bond in OpenFold3 (openbind0), and is one in AlphaFold 3, Boltz and Protenix.

  OpenFold3 0.5.0 never reads a query's covalent_bonds at inference, and its token bonds join atomised tokens alone
  (cleanup.py filter_fully_atomized_bonds); a residue bonded to a metal stays one token. Kept, the bond collapsed a
  calcium-bonded Asp onto itself in the fold (colabfold-cpp e5c5b92).
  """

  @staticmethod
  def _token_bonds(model):
    import json
    from alphafold3.common import folding_input as fi
    from alphafold3.constants import decoded_ccd
    from alphafold3.data import featurisation
    inp = fi.Input.from_json(json.dumps({
        'name': 'asp_calcium', 'dialect': 'alphafold3', 'version': 4, 'modelSeeds': [7],
        'sequences': [{'protein': {'id': 'A', 'sequence': 'GWDTE', 'unpairedMsa': '', 'pairedMsa': '',
                                   'templates': []}},
                      {'ligand': {'id': 'B', 'ccdCodes': ['CA']}}],
        'bondedAtomPairs': [[['A', 3, 'OD1'], ['B', 1, 'CA']]]}))
    spec = model_registry.get(model)
    prepared = model_features.prepare_input(inp, spec)
    ccd = decoded_ccd.get_ccd(user_ccd=prepared.user_ccd)
    (batch,) = featurisation.featurise_input(prepared, ccd, buckets=None, **model_registry.featurise_kwargs(spec))
    batch = model_features.apply(batch, spec, fold_input=prepared, has_msa=False, seed=7)
    bonds = set()
    for key in ('tokens_to_polymer_ligand_bonds', 'tokens_to_ligand_ligand_bonds'):
      live = np.asarray(batch[f'{key}:gather_mask']).all(axis=1)
      bonds |= {tuple(int(t) for t in pair) for pair in np.asarray(batch[f'{key}:gather_idxs'])[live]}
    return np.asarray(batch['aatype']).shape[0], bonds

  def test_openbind0_carries_no_token_bond_to_a_metal(self):
    tokens, bonds = self._token_bonds('openbind0')
    self.assertEqual(tokens, 6)                    # the Asp stays one token
    self.assertEmpty({b for b in bonds if 5 in b})

  def test_other_families_keep_the_bond(self):
    for model in ('alphafold3', 'boltz2', 'protenix2'):
      tokens, bonds = self._token_bonds(model)
      self.assertEqual(tokens, 6, model)
      self.assertIn((2, 5), bonds, model)


class DnaUnknownRestypeTest(absltest.TestCase):

  def test_ccd_restype_unknown_dna_uses_nucleic_unknown_not_protein_unk(self):
    # A DNA-linking component with no one-letter code is the nucleic unknown
    # (30), which hf3_dn_columns then carries as the DNA unknown (DN).
    from types import SimpleNamespace
    from alphafold3.constants import residue_names

    user_ccd = (
        'data_5HC\n'
        '_chem_comp.id 5HC\n'
        '_chem_comp.type "DNA LINKING"\n'
        '_chem_comp.one_letter_code ?\n'
    )
    layout = SimpleNamespace(
        res_name=np.array([['DA'], ['5HC'], ['5HC']], dtype=object),
    )
    vocab = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP)
    batch = {
        'token_atoms_layout': layout,
        'ref_mask': np.array([[True], [True], [True]]),
        'aatype': np.array([vocab.index('DA'), vocab.index('N'), vocab.index('N')], dtype=np.int32),
    }
    fold_input = SimpleNamespace(user_ccd=user_ccd)

    out = model_features._ccd_restype(batch, fold_input, dna_unknown=True)
    np.testing.assert_array_equal(
        out['aatype'],
        [vocab.index('DA'), vocab.index(residue_names.UNK_RNA), vocab.index(residue_names.UNK_RNA)],
    )


class Mol1ParityRegressionTest(absltest.TestCase):

  def test_prepare_input_deduplicates_rna_unpaired_msa_for_mol1(self):
    import json
    from alphafold3.common import folding_input
    from alphafold3.data import parsers

    a3m = (
        '>query\nACGU\n'
        '>hit1\nACaGU\n'
        '>hit2\nAC-U\n'
        '>hit3\nACg-U\n'
    )
    fi = folding_input.Input.from_json(json.dumps({
        'dialect': 'alphafold3', 'version': 4, 'name': 'rna_dedup', 'modelSeeds': [1],
        'sequences': [{'rna': {'id': 'A', 'sequence': 'ACGU', 'unpairedMsa': a3m}}],
    }))
    prepared = model_features.prepare_input(fi, model_registry.get('mol1'))
    seqs, _ = parsers.parse_fasta(prepared.chains[0].unpaired_msa)
    self.assertEqual(seqs, ['ACGU', 'AC-U'])

  def test_mol1_keeps_two_row_self_msa_for_single_sequence_monomer(self):
    # Stock Mol-1's FeatureAssemblyLine emits paired + unpaired query rows (depth 2)
    # whenever unique_prot_seqs <= 1 (monomers, homomers, nucleic-only) and depth 1
    # for protein heteromers -- matching AF3's WholePdbPipeline without _dedupe_self_msa.
    spec = model_registry.get('mol1')
    self.assertFalse(spec.featurise.get('dedupe_self_msa'))

    batch = {
        **_atom_window_batch(),
        'seq_mask': np.array([True, True, True]),
        'asym_id': np.array([1, 1, 1], dtype=np.int32),
        'is_protein': np.array([1, 1, 1], dtype=np.int32),
        'is_rna': np.array([0, 0, 0], dtype=np.int32),
        'is_dna': np.array([0, 0, 0], dtype=np.int32),
        'is_ligand': np.array([0, 0, 0], dtype=np.int32),
        'aatype': np.array([0, 1, 2], dtype=np.int32),
        'msa': np.array([[0, 1, 2], [0, 1, 2], [21, 21, 21]], dtype=np.int32),
        'msa_mask': np.array([[True, True, True], [True, True, True], [False, False, False]]),
        'deletion_matrix': np.zeros((3, 3), dtype=np.float32),
        'profile': np.eye(32, dtype=np.float32)[[0, 1, 2]],
        'num_alignments': np.array(2, dtype=np.int32),
    }
    out = model_features.apply(batch, spec)
    live = int(np.asarray(out['msa_mask']).any(-1).sum())
    self.assertEqual(live, 2)
    self.assertEqual(int(out['num_alignments']), 2)


if __name__ == '__main__':
  absltest.main()
