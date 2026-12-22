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

  def test_all_slot_mode_gaps_uncovered_chains_on_slot_zero(self):
    aatype = np.zeros((4, 2), np.int32)
    mask = np.zeros((4, 2, 24), np.float32)
    mask[0, 0, :4] = 1
    batch = {'template_aatype': aatype.copy(), 'template_atom_mask': mask,
             'asym_id': np.array([1, 2])}
    model_features._empty_template_gap(batch, slots='all')
    want = aatype.copy()
    want[0, 1] = 21
    np.testing.assert_array_equal(batch['template_aatype'], want)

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


class CrossModelParityRound2Test(absltest.TestCase):

  def _featurise_apply(self, fold_input, model_name):
    from alphafold3.constants import decoded_ccd
    from alphafold3.data import featurisation
    spec = model_registry.get(model_name)
    prep = model_features.prepare_input(fold_input, spec)
    ccd = decoded_ccd.get_ccd(user_ccd=prep.user_ccd)
    def raw():
      return featurisation.featurise_input(
          fold_input=prep, buckets=None, ccd=ccd,
          **model_registry.featurise_kwargs(spec))
    batch = raw()[0]
    return model_features.apply(
        batch, spec, fold_input=prep, refeaturise=raw,
        has_msa=model_features.input_has_msa(prep), seed=1)

  def test_chai1_create_msa_feat_over_16_chains_and_excludes_ligands(self):
    import jax.numpy as jnp
    from alphafold3.model import features as feat
    from alphafold3.model.network import featurization
    # 17 polymer chains (2 tokens each) + 1 ligand chain (asym 18, 2 tokens).
    # Chains 1..15 have paired hits on rows 1..2; chain 16 has hit on row 1 and
    # all-GAP on row 2; chain 17 is single-sequence (no homolog rows).
    n_rows = 3
    asym = np.repeat(np.arange(1, 19, dtype=np.int32), 2)
    is_ligand = (asym == 18)
    rows = np.full((n_rows, asym.size), 31, np.int32)
    mask = np.zeros((n_rows, asym.size), np.float32)
    rows[0] = 0
    rows[0, is_ligand] = 20
    mask[0] = 1.0
    for cid in range(1, 16):
      sel = asym == cid
      rows[1:, sel] = 3
      mask[1:, sel] = 1.0
    rows[1, asym == 16] = 3
    mask[1, asym == 16] = 1.0
    rows[2, asym == 16] = 21  # GAP on paired row 2
    mask[2, asym == 16] = 1.0
    # Ligand has mask=1 on all rows (default non-AF3_CHAI_LIG_MASK layout)
    mask[1:, is_ligand] = 1.0
    msa = feat.MSA(
        rows=jnp.asarray(rows),
        mask=jnp.asarray(mask),
        deletion_matrix=jnp.zeros_like(rows, dtype=jnp.float32),
        profile=jnp.zeros((asym.size, 31), dtype=jnp.float32),
        deletion_mean=jnp.zeros((asym.size,), dtype=jnp.float32),
        num_alignments=jnp.asarray(n_rows),
        num_paired=jnp.asarray(n_rows),
    )
    out = np.asarray(featurization.create_msa_feat(
        msa, chai1=True, is_ligand=jnp.asarray(is_ligand), asym_id=jnp.asarray(asym)))
    is_paired = out[:, :, 0]
    self.assertEqual(float(is_paired[:, asym == 17].sum()), 0.0)
    self.assertEqual(float(is_paired[2, asym == 16].sum()), 0.0)
    self.assertEqual(float(is_paired[1, asym == 16].sum()), 2.0)
    self.assertEqual(float(is_paired[:, is_ligand].sum()), 0.0)
    self.assertEqual(float(is_paired[0, asym == 15].sum()), 2.0)

  def test_chai1_homomer_preserves_paired_msa_and_pads_with_31(self):
    from alphafold3.common import folding_input as fi
    seq = 'ACDEFGH'
    paired = '>q\nACDEFGH\n>p1\nACDEYGH\n>p2\nGCDEFGR\n'
    unpaired_a = '>q\nACDEFGH\n>u1\nACDEWGH\n>u2\nMCDEFGH\n'
    unpaired_b = '>q\nACDEFGH\n'
    inp = fi.Input(
        name='chai_homomer', rng_seeds=(1,),
        chains=[
            fi.ProteinChain(id='A', sequence=seq, ptms=(),
                            paired_msa=paired, unpaired_msa=unpaired_a, templates=()),
            fi.ProteinChain(id='B', sequence=seq, ptms=(),
                            paired_msa=paired, unpaired_msa=unpaired_b, templates=()),
        ],
    )
    batch = self._featurise_apply(inp, 'chai1')
    n_paired = int(batch['num_paired_alignments'])
    n_rows = int(batch['num_alignments'])
    self.assertEqual(n_paired, 3)
    self.assertEqual(n_rows, 5)
    asym = np.asarray(batch['asym_id'])
    b_cols = asym == 2
    np.testing.assert_array_equal(batch['msa'][n_paired:n_rows, b_cols], 31)
    self.assertFalse(np.asarray(batch['msa_mask'][n_paired:n_rows, b_cols]).any())

  def test_chai1_protein_nucleic_has_no_duplicate_query_row(self):
    from alphafold3.common import folding_input as fi
    inp = fi.Input(
        name='chai_prot_nuc', rng_seeds=(1,),
        chains=[
            fi.ProteinChain(id='A', sequence='ACDEFGH', ptms=(),
                            paired_msa='',
                            unpaired_msa='>q\nACDEFGH\n>h1\nACDEYGH\n>h2\nGCDEFGR\n',
                            templates=()),
            fi.DnaChain(id='B', sequence='ACGT', modifications=()),
            fi.RnaChain(id='C', sequence='ACGU', modifications=(), unpaired_msa=''),
        ],
    )
    batch = self._featurise_apply(inp, 'chai1')
    live = np.flatnonzero(np.asarray(batch['msa_mask']).any(-1))
    self.assertEqual(len(live), 3)
    asym = np.asarray(batch['asym_id'])
    nuc = (asym == 2) | (asym == 3)
    np.testing.assert_array_equal(batch['msa'][1:3, nuc], 31)
    self.assertFalse(np.asarray(batch['msa_mask'][1:3, nuc]).any())

  def test_input_has_msa_requires_non_query_protein_homolog(self):
    from alphafold3.common import folding_input as fi
    rna_only = fi.Input(name='t', rng_seeds=(1,), chains=[
        fi.ProteinChain(id='A', sequence='ACDEF', ptms=(), unpaired_msa='', paired_msa='', templates=()),
        fi.RnaChain(id='R', sequence='ACGUA', modifications=(),
                    unpaired_msa='>q\nACGUA\n>h\nACGAA\n'),
    ])
    dup_query = fi.Input(name='t', rng_seeds=(1,), chains=[
        fi.ProteinChain(id='A', sequence='ACDEF', ptms=(),
                        unpaired_msa='>q\nACDEF\n>q2\nACaDEF\n>gap\n-----\n',
                        paired_msa='', templates=()),
    ])
    real_hit = fi.Input(name='t', rng_seeds=(1,), chains=[
        fi.ProteinChain(id='A', sequence='ACDEF', ptms=(),
                        unpaired_msa='>q\nACDEF\n>h\nACDEY\n',
                        paired_msa='', templates=()),
    ])
    self.assertFalse(model_features.input_has_msa(rna_only))
    self.assertFalse(model_features.input_has_msa(dup_query))
    self.assertTrue(model_features.input_has_msa(real_hit))

  def test_intellifold2_modified_restype_preserves_nucleic_profiles(self):
    from alphafold3.common import folding_input as fi
    inp = fi.Input(
        name='if2_mod_nuc', rng_seeds=(1,),
        chains=[
            fi.ProteinChain(id='A', sequence='MACDEF', ptms=(('MSE', 1),),
                            paired_msa='',
                            unpaired_msa='>q\nMACDEF\n>h1\nLACDEF\n>h2\nIACDEF\n',
                            templates=()),
            fi.DnaChain(id='B', sequence='ACGT', modifications=(('5CM', 2),)),
            fi.RnaChain(id='C', sequence='ACGU', modifications=(('PSU', 4),), unpaired_msa=''),
        ],
    )
    batch = self._featurise_apply(inp, 'intellifold2')
    asym = np.asarray(batch['asym_id'])
    prof = np.asarray(batch['profile'])
    # Unmodified DNA/RNA tokens must remain 100% query one-hot (0% GAP=21),
    # not diluted by the 3-row protein MSA.
    dna_unmod = np.flatnonzero((asym == 2) & (np.asarray(batch['residue_index']) == 1))
    rna_unmod = np.flatnonzero((asym == 3) & (np.asarray(batch['residue_index']) == 1))
    self.assertEqual(float(prof[dna_unmod, 21].max()), 0.0)
    self.assertEqual(float(prof[rna_unmod, 21].max()), 0.0)
    self.assertAlmostEqual(float(prof[dna_unmod].max()), 1.0)
    self.assertAlmostEqual(float(prof[rna_unmod].max()), 1.0)
    # Modified 5CM ('C' -> CYS=4) and PSU ('U' -> UNK=20) keep depth-1 one-hot.
    dna_mod = np.flatnonzero((asym == 2) & (np.asarray(batch['residue_index']) == 2))
    rna_mod = np.flatnonzero((asym == 3) & (np.asarray(batch['residue_index']) == 4))
    np.testing.assert_allclose(prof[dna_mod, 4], 1.0)
    np.testing.assert_allclose(prof[rna_mod, 20], 1.0)
    # Modified protein MSE (MET=12) retains its 3-row protein MSA profile.
    prot_mod = np.flatnonzero((asym == 1) & (np.asarray(batch['residue_index']) == 1))
    np.testing.assert_allclose(prof[prot_mod, 12], 1.0 / 3.0, atol=1e-5)

  def test_of3_entity_keys_and_ligand_numbering(self):
    from alphafold3.common import folding_input as fi
    from alphafold3.constants import chemical_components
    inp = fi.Input(
        name='of3_dna_rna', rng_seeds=(1,),
        chains=[
            fi.DnaChain(id='B', sequence='ACGACG', modifications=()),
            fi.RnaChain(id='C', sequence='ACGACG', modifications=(), unpaired_msa=''),
            fi.Ligand(id='L', ccd_ids=('ZN', 'NAG'), smiles=None),
        ],
        residue_numbering={'L': (10, 20)},
    )
    # OpenFold3 ('letters') keys entities on sequence string alone (query.py:547);
    # Boltz2/IntelliFold2 ('kind') separate DNA and RNA spelt alike.
    self.assertEqual(model_features._entity_keys(inp, 'letters')['B'],
                     model_features._entity_keys(inp, 'letters')['C'])
    self.assertNotEqual(model_features._entity_keys(inp, 'kind')['B'],
                        model_features._entity_keys(inp, 'kind')['C'])
    ccd = chemical_components.Ccd()
    self.assertEqual(model_features._ligand_atom_element(inp, ccd, ('L', 10, 'ZN')), 'ZN')
    self.assertEqual(model_features._ligand_atom_element(inp, ccd, ('L', 20, 'C1')), 'C')
    self.assertIsNone(model_features._ligand_atom_element(inp, ccd, ('L', 1, 'ZN')))

  def test_cyclic_period_all_skips_ligands(self):
    batch = {
        'asym_id': np.array([1, 1, 1, 2, 2, 0]),
        'residue_index': np.array([1, 2, 3, 1, 1, 0]),
        'is_protein': np.array([1, 1, 1, 0, 0, 0]),
        'is_rna': np.zeros(6, np.int32),
        'is_dna': np.zeros(6, np.int32),
        'is_ligand': np.array([0, 0, 0, 1, 1, 0]),
    }
    model_features.cyclic_period(batch, chains=True)
    np.testing.assert_array_equal(batch['cyclic_period'], [3, 3, 3, 0, 0, 0])

  def test_pair_raw_hits_by_species_matches_depth_gate(self):
    from alphafold3.common import folding_input as fi
    msa_a = '>q\nACDEF\n>tr|A1|SYN_HUMAN\nACDEY\n>tr|A2|SYN_CAEEL\nGCDEF\n>tr|A3|SYN_MOUSE\nACDEA\n'
    msa_b = '>q\nMKVLA\n>tr|B1|SYN_CAEEL\nMKVLG\n>tr|B2|SYN_HUMAN\nMKVLS\n'
    inp_unequal = fi.Input(
        name='unequal_depth_raw', rng_seeds=(1,),
        chains=[
            fi.ProteinChain(id='A', sequence='ACDEF', ptms=(),
                            paired_msa=msa_a, unpaired_msa='', templates=()),
            fi.ProteinChain(id='B', sequence='MKVLA', ptms=(),
                            paired_msa=msa_b, unpaired_msa='', templates=()),
        ],
    )
    out = model_features._pair_raw_hits_by_species(inp_unequal)
    a_lines = out.chains[0].paired_msa.splitlines()
    b_lines = out.chains[1].paired_msa.splitlines()
    self.assertEqual(len(a_lines), len(b_lines))
    for ha, hb in zip(a_lines[2::2], b_lines[2::2]):
      self.assertEqual(ha.split('_')[-1], hb.split('_')[-1])
    # Equal-depth blocks below the 50,000 AF3 pipeline cap stay row-aligned (matches C++/JS rowAlignBySpecies).
    msa_a_eq = '>q\nACDEF\n>tr|A1|SYN_HUMAN\nACDEY\n>tr|A2|SYN_CAEEL\nGCDEF\n'
    inp_equal = fi.Input(
        name='equal_depth_aligned', rng_seeds=(1,),
        chains=[
            fi.ProteinChain(id='A', sequence='ACDEF', ptms=(),
                            paired_msa=msa_a_eq, unpaired_msa='', templates=()),
            fi.ProteinChain(id='B', sequence='MKVLA', ptms=(),
                            paired_msa=msa_b, unpaired_msa='', templates=()),
        ],
    )
    out_eq = model_features._pair_raw_hits_by_species(inp_equal)
    self.assertEqual(out_eq.chains[0].paired_msa, msa_a_eq)
    self.assertEqual(out_eq.chains[1].paired_msa, msa_b)

  def test_fold_check_setup_forwards_user_ccd_and_bond_types(self):
    import importlib.util
    import pathlib
    from alphafold3.common import folding_input as fi
    repo_root = pathlib.Path(__file__).resolve().parents[4]
    spec = importlib.util.spec_from_file_location(
        'fold_check', repo_root / 'dev' / 'oracles' / 'fold_check.py')
    fold_check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fold_check)
    user_ccd = (
        'data_ZMY99\n'
        '_chem_comp.id ZMY99\n'
        '_chem_comp.name ZMY99\n'
        '_chem_comp.type non-polymer\n'
        '_chem_comp.formula "C O"\n'
        '_chem_comp.mon_nstd_parent_comp_id ?\n'
        '_chem_comp.pdbx_synonyms ?\n'
        '_chem_comp.formula_weight 28.01\n'
        'loop_\n'
        '_chem_comp_atom.comp_id\n'
        '_chem_comp_atom.atom_id\n'
        '_chem_comp_atom.type_symbol\n'
        '_chem_comp_atom.charge\n'
        '_chem_comp_atom.pdbx_leaving_atom_flag\n'
        '_chem_comp_atom.pdbx_aromatic_flag\n'
        '_chem_comp_atom.pdbx_stereo_config\n'
        '_chem_comp_atom.pdbx_model_Cartn_x_ideal\n'
        '_chem_comp_atom.pdbx_model_Cartn_y_ideal\n'
        '_chem_comp_atom.pdbx_model_Cartn_z_ideal\n'
        'ZMY99 C1 C 0 N N N 0.0 0.0 0.0\n'
        'ZMY99 O1 O 0 N N N 1.2 0.0 0.0\n'
        'loop_\n'
        '_chem_comp_bond.comp_id\n'
        '_chem_comp_bond.atom_id_1\n'
        '_chem_comp_bond.atom_id_2\n'
        '_chem_comp_bond.value_order\n'
        '_chem_comp_bond.pdbx_aromatic_flag\n'
        'ZMY99 C1 O1 DOUB N\n'
    )
    chains = [
        fi.ProteinChain(id='A', sequence='ACDH', ptms=(),
                        unpaired_msa='', paired_msa='', templates=()),
        fi.Ligand(id='L', ccd_ids=('ZMY99',), smiles=None),
        fi.Ligand(id='Z', ccd_ids=('ZN',), smiles=None),
    ]
    bonds = ((('A', 2, 'SG'), ('L', 1, 'C1')), (('A', 4, 'NE2'), ('Z', 1, 'ZN')))
    batch, _, _ = fold_check._fold_setup(
        'protenix2', None, chains=chains, bonded_atom_pairs=bonds,
        bonded_atom_types=('covale', 'metalc'), bonded_atom_orders=('sing', 'sing'),
        user_ccd=user_ccd, seed=1)
    mask = batch['tokens_to_polymer_ligand_bonds:gather_mask'].all(axis=1)
    self.assertEqual(int(mask.sum()), 1)

  def test_mse_conventions_across_models(self):
    from alphafold3.common import folding_input as fi
    from alphafold3.constants import decoded_ccd
    from alphafold3.data import featurisation
    from alphafold3.model import model_registry

    ccd = decoded_ccd.get_ccd()
    inp = fi.Input(
        name='mse_test', rng_seeds=(1,),
        chains=[fi.ProteinChain(
            id='A', sequence='ACDMFGHI', ptms=(('MSE', 4),),
            unpaired_msa='', paired_msa='', templates=(),
        )],
    )
    # 1. AF3: 1-token MSE keeping SE (atomic number 34).
    af3_spec = model_registry.get('alphafold3')
    af3_in = model_features.prepare_input(inp, af3_spec)
    af3_batch = featurisation.featurise_input(
        af3_in, ccd, buckets=None, **model_registry.featurise_kwargs(af3_spec))[0]
    self.assertEqual(int(af3_batch['seq_mask'].sum()), 8)
    self.assertIn(34, set(af3_batch['ref_element'][af3_batch['ref_mask']].tolist()))

    # 2. mse_to_met models: 1-token MET (SD, atomic number 16) in batch, restored to MSE/SE on output_struc.
    for model_name in ('boltz2', 'intellifold2', 'protenix2', 'mol1', 'opendde', 'opendde_v2'):
      with self.subTest(mse_to_met=model_name):
        batch = self._featurise_apply(inp, model_name)
        self.assertEqual(int(batch['seq_mask'].sum()), 8)
        elems = set(batch['ref_element'][batch['ref_mask']].tolist())
        self.assertNotIn(34, elems)
        self.assertIn(16, elems)
        out_struc = batch['empty_output_struc'].item()
        res4 = out_struc.filter(chain_id='A', res_id=4)
        self.assertTrue(np.all(res4.res_name == 'MSE'))
        self.assertIn('SE', set(res4.atom_name.tolist()))
        self.assertNotIn('SD', set(res4.atom_name.tolist()))

    # 3. atomize_mse models: 7 standard tokens + MSE heavy atoms (8, or 9 incl. OXT on helixfold3), keeping SE.
    for model_name in ('openfold3', 'openbind0', 'rosettafold3', 'chai1', 'bioemu2', 'esmfold2', 'helixfold3'):
      with self.subTest(atomize_mse=model_name):
        spec = model_registry.get(model_name)
        prep = model_features.prepare_input(inp, spec)
        batch = featurisation.featurise_input(
            prep, ccd, buckets=None, **model_registry.featurise_kwargs(spec))[0]
        self.assertEqual(int(batch['seq_mask'].sum()), 16 if model_name == 'helixfold3' else 15)
        self.assertIn(34, set(batch['ref_element'][batch['ref_mask']].tolist()))

  def test_protenix2_mol1_keep_self_msa_and_opendde_single_seq_dna_unknown(self):
    from alphafold3.common import folding_input as fi

    # #3a: protenix1 still dedupes the self MSA row (1 live row); protenix2 & mol1 keep it (2 live rows).
    mono = fi.Input(
        name='self_msa', rng_seeds=(1,),
        chains=[fi.ProteinChain(
            id='A', sequence='ACDEFGHI', ptms=(),
            unpaired_msa='>q\nACDEFGHI\n', paired_msa='', templates=(),
        )],
    )
    for model_name, expected in (('protenix1', 1), ('protenix2', 2), ('mol1', 2)):
      with self.subTest(self_msa=model_name):
        batch = self._featurise_apply(mono, model_name)
        self.assertEqual(int(batch['msa_mask'].any(axis=-1).sum()), expected)

    # #4b + #7: OpenDDE single-seq uses aatype (20 for UNK-typed modified residue AIB even when
    # sequence letter is K=11) and DNA unknown -> MSA slot 31.
    hybrid = fi.Input(
        name='opendde_dna_unk', rng_seeds=(1,),
        chains=[
            fi.ProteinChain(id='A', sequence='AKDEFGHI', ptms=(('AIB', 2),),
                            unpaired_msa='', paired_msa='', templates=()),
            fi.DnaChain(id='B', sequence='ACNG', modifications=()),
        ],
    )
    for model_name in ('opendde', 'opendde_v2', 'protenix2', 'mol1'):
      with self.subTest(dna_unk=model_name):
        batch = self._featurise_apply(hybrid, model_name)
        layout = batch['token_atoms_layout'].item()
        dna_unk_tok = int(np.flatnonzero((layout.chain_id[:, 0] == 'B') & (layout.res_id[:, 0] == 3))[0])
        self.assertEqual(int(batch['msa'][0, dna_unk_tok]), 31)
        self.assertAlmostEqual(float(batch['profile'][dna_unk_tok, 30]), 1.0, places=5)
        if model_name.startswith('opendde'):
          # OpenDDE single-seq uses final aatype (0=ALA for AIB), not query letter K=11.
          mod_toks = np.flatnonzero((layout.chain_id[:, 0] == 'A') & (layout.res_id[:, 0] == 2))
          self.assertTrue(np.all(batch['msa'][0, mod_toks] == 0))
          self.assertTrue(np.allclose(batch['profile'][mod_toks, 0], 1.0))

  def test_boltz2_largest_modified_residue_excludes_leaving_atoms(self):
    from alphafold3.common import folding_input as fi
    from alphafold3.constants import decoded_ccd
    from alphafold3.data import featurisation
    from alphafold3.model import model_registry

    ccd = decoded_ccd.get_ccd()
    # OMG has 25 heavy atoms total (24 non-leaving + OP3 leaving); Boltz-2 drops leaving atoms
    # on modified residues, so dense atom width must stay 24, not widen to 32.
    inp = fi.Input(
        name='boltz2_omg', rng_seeds=(1,),
        chains=[fi.RnaChain(id='R', sequence='AGCAUU', modifications=(('OMG', 2),),
                            unpaired_msa='')],
    )
    spec = model_registry.get('boltz2')
    prep = model_features.prepare_input(inp, spec)
    batch = featurisation.featurise_input(
        prep, ccd, buckets=None, **model_registry.featurise_kwargs(spec))[0]
    self.assertEqual(batch['ref_pos'].shape[1], 24)

  def test_opendde_structural_batch_invariants(self):
    from alphafold3.common import folding_input as fi
    from alphafold3.constants import decoded_ccd
    from alphafold3.data import featurisation
    from alphafold3.model import model_registry

    ccd = decoded_ccd.get_ccd()
    inp = fi.Input(
        name='struct_invariants', rng_seeds=(1,),
        chains=[
            fi.ProteinChain(id='A', sequence='ACDE', ptms=(),
                            unpaired_msa='', paired_msa='', templates=()),
            fi.Ligand(id='L', ccd_ids=('EDO',), smiles=None),
        ],
        residue_numbering={'A': (1, 2, 10, 11)},
    )
    spec = model_registry.get('opendde')
    prep = model_features.prepare_input(inp, spec)
    def raw():
      return featurisation.featurise_input(
          prep, ccd, buckets=(64,), **model_registry.featurise_kwargs(spec))
    batch = raw()[0]
    batch = model_features.apply(
        batch, spec, fold_input=prep, refeaturise=raw, has_msa=False, seed=1,
        cyclic=['A'])

    # #1: No live struct query gathers a padded struct/ref_mask==False slot.
    s_ref = np.asarray(batch['struct/ref_mask']).astype(bool).reshape(-1)
    sq_idx = np.asarray(batch['struct/token_atoms_to_queries:gather_idxs'])
    sq_mask = np.asarray(batch['struct/token_atoms_to_queries:gather_mask']).astype(bool)
    self.assertTrue(np.all(s_ref[sq_idx[sq_mask]]))

    # #2: struct/ref_pos matches batch['ref_pos'] scattered through residue_atom_gather.
    gather = np.asarray(batch['structbook/residue_atom_gather'])
    valid = gather >= 0
    s_pos = np.asarray(batch['struct/ref_pos']).reshape(-1, 3)
    np.testing.assert_allclose(s_pos[gather[valid]], np.asarray(batch['ref_pos'])[valid], atol=0.0)

    # #3: struct/cyclic_period propagated onto cyclic protein tokens and 0 on ligand.
    self.assertIn('struct/cyclic_period', batch)
    s_cp = np.asarray(batch['struct/cyclic_period'])
    s_prot = np.asarray(batch['struct/is_protein']).astype(bool)
    s_seq = np.asarray(batch['struct/seq_mask']).astype(bool)
    self.assertTrue(np.all(s_cp[s_seq & s_prot] == 4))
    self.assertTrue(np.all(s_cp[s_seq & ~s_prot] == 0))

    # #4: Gap between res_id 2 and 10 must NOT link via prev_parent / next_parent.
    s_res = np.asarray(batch['struct/residue_index'])
    s_asym = np.asarray(batch['struct/asym_id'])
    prev_p = np.asarray(batch['structbook/prev_parent_residue_idx'])
    next_p = np.asarray(batch['structbook/next_parent_residue_idx'])
    parent = np.asarray(batch['structbook/parent_residue_idx'])
    res_idx_parent = np.asarray(batch['residue_index'])
    asym_parent = np.asarray(batch['asym_id'])
    for tok in np.flatnonzero(s_seq & s_prot):
      if prev_p[tok] >= 0:
        self.assertEqual(int(asym_parent[parent[tok]]), int(asym_parent[prev_p[tok]]))
        self.assertEqual(int(res_idx_parent[parent[tok]]) - int(res_idx_parent[prev_p[tok]]), 1)
      if next_p[tok] >= 0:
        self.assertEqual(int(asym_parent[parent[tok]]), int(asym_parent[next_p[tok]]))
        self.assertEqual(int(res_idx_parent[next_p[tok]]) - int(res_idx_parent[parent[tok]]), 1)

  def test_cyclic_period_edge_cases_and_2mer_head_to_tail_bond(self):
    # #9: single-residue polymer and FREE_RESIDUE_CHAINS stay non-cyclic.
    batch = {
        'seq_mask': np.array([1, 1, 1, 1], dtype=np.float32),
        'asym_id': np.array([1, 2, 2, 3], dtype=np.int32),
        'is_protein': np.array([1, 1, 1, 1], dtype=np.float32),
        'is_rna': np.zeros(4, dtype=np.float32),
        'is_dna': np.zeros(4, dtype=np.float32),
        'residue_index': np.array([0, 0, 1, 0], dtype=np.int32),
        'token_atoms_layout': np.array(
            type('L', (), {'chain_id': np.array([['A'], ['B'], ['B'], ['F']], dtype=object)})(),
            dtype=object),
    }
    prev_free = model_features.FREE_RESIDUE_CHAINS
    try:
      model_features.FREE_RESIDUE_CHAINS = frozenset({'F'})
      model_features.cyclic_period(batch, chains=True)
    finally:
      model_features.FREE_RESIDUE_CHAINS = prev_free
    np.testing.assert_array_equal(batch['cyclic_period'], [0, 2, 2, 0])

    # #10: 2-residue cyclic head-to-tail bond (res 2 C -> res 1 N) succeeds on protenix2
    # (does not raise in _filter_continuous_polymer_bonds) and stays unmasked when present.
    from alphafold3.common import folding_input as fi
    from alphafold3.constants import decoded_ccd
    from alphafold3.data import featurisation
    from alphafold3.model import model_registry
    inp2 = fi.Input(
        name='cyc2', rng_seeds=(1,),
        chains=[fi.ProteinChain(id='A', sequence='AC', ptms=(),
                                unpaired_msa='', paired_msa='', templates=())],
        bonded_atom_pairs=((('A', 2, 'C'), ('A', 1, 'N')),),
    )
    spec = model_registry.get('protenix2')
    prep2 = model_features.prepare_input(inp2, spec)
    fb2 = featurisation.featurise_input(
        prep2, decoded_ccd.get_ccd(), buckets=(64,), **model_registry.featurise_kwargs(spec))[0]
    fb2 = model_features.apply(
        fb2, spec, fold_input=prep2, has_msa=False, seed=1, cyclic=True)
    np.testing.assert_array_equal(fb2['cyclic_period'][:2], [2, 2])
    # A non-backbone adjacent polymer bond (e.g. adjacent sidechain staple) must still raise.
    bad_inp = fi.Input(
        name='bad_adj', rng_seeds=(1,),
        chains=[fi.ProteinChain(id='A', sequence='CC', ptms=(),
                                unpaired_msa='', paired_msa='', templates=())],
        bonded_atom_pairs=((('A', 1, 'SG'), ('A', 2, 'SG')),),
    )
    bad_prep = model_features.prepare_input(bad_inp, spec)
    bad_fb = featurisation.featurise_input(
        bad_prep, decoded_ccd.get_ccd(), buckets=(64,), **model_registry.featurise_kwargs(spec))[0]
    with self.assertRaisesRegex(ValueError, 'non-backbone bond'):
      model_features.apply(bad_fb, spec, fold_input=bad_prep, has_msa=False, seed=1)

  def test_oracle_helpers_align_chem_comp_and_metalc(self):
    import importlib.util
    import pathlib
    repo_root = pathlib.Path(__file__).resolve().parents[4]

    def _load(name):
      spec = importlib.util.spec_from_file_location(name, repo_root / 'dev' / 'oracles' / f'{name}.py')
      mod = importlib.util.module_from_spec(spec)
      spec.loader.exec_module(mod)
      return mod

    vnp = _load('vendor_native_parity')
    # Item 2: align() must not raise KeyError when feat.ref_element is absent.
    raw = {
        'ref_atom_name_chars': np.array([[[ord('S') - 32, ord('D') - 32, 0, 0]]], dtype=np.int32),
        'ref_mask': np.array([[True]]),
        'seq_mask': np.array([True]),
        'ref_element': np.array([[16]], dtype=np.int32),
    }
    lay = {
        'atom_name': np.array(['SE']),
        'atom_token': np.array([0]),
        'atom_pad': np.array([True]),
        'token_pad': np.array([True]),
    }
    _, rows = vnp.align(raw, lay)
    self.assertTrue(any(r[2] == 'BAD' and '0:SE' in r[1] for r in rows))

    # Item 5 & 6: _covalent_bond_pairs filters metalc; _ensure_chem_comp injects _chem_comp.
    px = _load('protenix_upstream_runner')
    case = {
        'bondedAtomPairs': [[['A', 2, 'SG'], ['B', 1, 'ZN']], [['A', 6, 'NZ'], ['C', 1, 'PG']]],
        'bondedAtomTypes': ['metalc', 'covale'],
    }
    self.assertEqual(px._covalent_bond_pairs(case), [[['A', 6, 'NZ'], ['C', 1, 'PG']]])
    minimal_cif = 'data_9SYA\nloop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n1 1 ALA\n1 2 GLY\n'
    patched = px._ensure_chem_comp(minimal_cif)
    self.assertIn('_chem_comp.id', patched)
    self.assertIn("ALA 'L-peptide linking'", patched)
    self.assertEqual(px._ensure_chem_comp(patched), patched)

    # Item 5 (Chai-1): non-sugar CCDs (ZN, ATP) are not misclassified as glycans.
    chai = _load('chai1_upstream_runner')
    self.assertFalse(chai._is_chai_glycan(['ZN'], 'B', []))
    self.assertFalse(chai._is_chai_glycan(['ATP'], 'C', []))
    self.assertTrue(chai._is_chai_glycan(['NAG', 'BMA'], 'G', [[['G', 1, 'O4'], ['G', 2, 'C1']]]))

  def test_bioemu2_smiles_non_one_residue_numbering(self):
    from alphafold3.common import folding_input as fi
    from alphafold3.constants import decoded_ccd
    from alphafold3.data import featurisation
    from alphafold3.model import model_registry

    ccd = decoded_ccd.get_ccd()
    spec = model_registry.get('bioemu2')
    base_chains = [
        fi.ProteinChain(id='A', sequence='ACDE', ptms=(),
                        unpaired_msa='', paired_msa='', templates=()),
        # SMILES with oxygen + carbon where BioEmu2 atom naming differs from AF3 C1/C2/O1.
        fi.Ligand(id='L', ccd_ids=None, smiles='CCO'),
    ]
    def _run(numbering):
      inp = fi.Input(name='be2_smiles', rng_seeds=(1,), chains=base_chains,
                     residue_numbering=numbering)
      prep = model_features.prepare_input(inp, spec)
      batch = featurisation.featurise_input(
          prep, ccd, buckets=None, **model_registry.featurise_kwargs(spec))[0]
      return model_features.apply(batch, spec, fold_input=prep, has_msa=False, seed=1)

    b_default = _run(None)
    b_shifted = _run({'L': (101,)})
    np.testing.assert_array_equal(b_shifted['bioemu2/af3_index'], b_default['bioemu2/af3_index'])
    np.testing.assert_array_equal(b_shifted['bioemu2/af3_token'], b_default['bioemu2/af3_token'])
    # Dropped AF3 atoms (C-terminal OXT) must be masked out of ref_mask too, matching compacted layouts.
    self.assertEqual(int(np.sum(b_default['ref_mask'])), int(np.sum(b_default['bioemu2/atom_pad_mask'])))

  def test_boltz_chain_seqs_skips_all_gap_rows(self):
    from alphafold3.common import folding_input as fi
    chain = fi.ProteinChain(
        id='A',
        sequence='ACDE',
        ptms=(),
        paired_msa='>q\nACDE\n>h1\n----\n>h2\nACDF\n',
        unpaired_msa='>q\nACDE\n>u1\n----\n>u2\nACDG\n',
        templates=(),
    )
    rows = model_features._boltz_chain_seqs(chain, max_seqs=100)
    self.assertEqual([seq for _, seq in rows], ['ACDE', 'ACDF', 'ACDG'])

  def test_esmfold2_drops_all_leaving_atoms_on_bonded_ligand_chain(self):
    from alphafold3.common import folding_input as fi
    from alphafold3.constants import decoded_ccd
    from alphafold3.data import featurisation
    from alphafold3.model import model_registry

    ccd = decoded_ccd.get_ccd()
    spec = model_registry.get('esmfold2')
    # CAC has two heavy CCD leaving atoms (O1, O2). When bonded on one atom, stock
    # ESMFold2 drops every heavy leaving atom on that ligand chain (leaving 3 heavy atoms: AS, C1, C2).
    inp_bonded = fi.Input(
        name='esm_cac_bonded',
        rng_seeds=(1,),
        chains=[
            fi.ProteinChain(id='A', sequence='ACDE', ptms=(), unpaired_msa='', paired_msa='', templates=()),
            fi.Ligand(id='B', ccd_ids=('CAC',)),
        ],
        bonded_atom_pairs=((('A', 2, 'SG'), ('B', 1, 'AS')),),
    )
    prep_b = model_features.prepare_input(inp_bonded, spec)
    fb_b = featurisation.featurise_input(
        prep_b, ccd, buckets=None, **model_registry.featurise_kwargs(spec))[0]
    lay_b = fb_b['token_atoms_layout'].item()
    cac_atoms_b = [str(n) for cid, n in zip(lay_b.chain_id.reshape(-1), lay_b.atom_name.reshape(-1))
                   if str(cid) == 'B' and str(n)]
    self.assertEqual(sorted(cac_atoms_b), ['AS', 'C1', 'C2'])

    # Unbonded CAC keeps both O1 and O2.
    inp_free = fi.Input(
        name='esm_cac_free',
        rng_seeds=(1,),
        chains=inp_bonded.chains,
    )
    prep_f = model_features.prepare_input(inp_free, spec)
    fb_f = featurisation.featurise_input(
        prep_f, ccd, buckets=None, **model_registry.featurise_kwargs(spec))[0]
    lay_f = fb_f['token_atoms_layout'].item()
    cac_atoms_f = [str(n) for cid, n in zip(lay_f.chain_id.reshape(-1), lay_f.atom_name.reshape(-1))
                   if str(cid) == 'B' and str(n)]
    self.assertEqual(sorted(cac_atoms_f), ['AS', 'C1', 'C2', 'O1', 'O2'])

  def test_oracle_msa_dedup_and_of3_chem_comp(self):
    import importlib.util
    import pathlib
    import tempfile
    repo_root = pathlib.Path(__file__).resolve().parents[4]

    def _load(name):
      spec = importlib.util.spec_from_file_location(name, repo_root / 'dev' / 'oracles' / f'{name}.py')
      mod = importlib.util.module_from_spec(spec)
      spec.loader.exec_module(mod)
      return mod

    of3 = _load('openfold3_upstream_runner')
    minimal_cif = 'data_9SYA\nloop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n1 1 ALA\n1 2 GLY\n'
    patched = of3._ensure_chem_comp(minimal_cif)
    self.assertIn('_chem_comp.id', patched)
    self.assertIn("ALA 'L-peptide linking'", patched)

    # Identical-sequence protein chains with identical MSA content share one MSA file path.
    case = {
        'sequences': [
            {'protein': {'id': 'A', 'sequence': 'ACDE', 'unpairedMsa': '>q\nACDE\n>h1\nACDF\n'}},
            {'protein': {'id': 'B', 'sequence': 'ACDE', 'unpairedMsa': '>q\nACDE\n>h1\nACDF\n',
                         'modifications': [{'ptmType': 'SEP', 'ptmPosition': 2}]}},
        ],
    }
    import yaml
    for runner_name in ('boltz2_upstream_runner', 'intellifold2_upstream_runner'):
      runner = _load(runner_name)
      with tempfile.TemporaryDirectory() as td:
        doc = yaml.safe_load(runner._yaml_from_af3(case, td))
        msas = [s['protein']['msa'] for s in doc['sequences']]
        self.assertEqual(msas[0], msas[1])

  def test_intellifold2_declared_polymer_bonds(self):
    from alphafold3.common import folding_input as fi
    from alphafold3.constants import decoded_ccd
    from alphafold3.data import featurisation
    from alphafold3.model import model_registry

    spec = model_registry.get('intellifold2')
    inp = fi.Input(
        name='if2_cyc', rng_seeds=(1,),
        chains=[fi.ProteinChain(id='A', sequence='ACDEFGHK', ptms=(),
                                unpaired_msa='', paired_msa='', templates=())],
        bonded_atom_pairs=((('A', 1, 'N'), ('A', 8, 'C')),),
    )
    prep = model_features.prepare_input(inp, spec)
    fb = featurisation.featurise_input(
        prep, decoded_ccd.get_ccd(), buckets=None, **model_registry.featurise_kwargs(spec))[0]
    fb = model_features.apply(fb, spec, fold_input=prep, has_msa=False, seed=1)
    idxs = np.asarray(fb['tokens_to_ligand_ligand_bonds:gather_idxs'])
    mask = np.asarray(fb['tokens_to_ligand_ligand_bonds:gather_mask']).all(axis=1)
    pairs = {tuple(sorted(int(x) for x in p)) for p, m in zip(idxs, mask) if m}
    self.assertIn((0, 7), pairs)


if __name__ == '__main__':
  absltest.main()
