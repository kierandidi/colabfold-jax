"""Regression tests for cyclic peptide and nucleic ring-closure steering in BioEmu2."""

import json

from absl.testing import absltest
import numpy as np

from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.model.pipeline import bioemu2_features as bf
from alphafold3.model.pipeline import bioemu2_steering as bs


_RAW_SYNTHETIC_STEREO = {
    'bonds': {
        'ALA': {'C_CA': (1.525, 0.021), 'CA_N': (1.458, 0.019), 'C_O': (1.231, 0.020), 'CA_CB': (1.521, 0.033)},
        'GLY': {'C_CA': (1.516, 0.018), 'CA_N': (1.451, 0.016), 'C_O': (1.231, 0.020)},
        'PRO': {'C_CA': (1.525, 0.021), 'CA_N': (1.466, 0.015), 'C_O': (1.231, 0.020), 'CD_N': (1.473, 0.014)},
        'A': {"C3'_O3'": (1.422, 0.018), "O5'_P": (1.593, 0.015), 'OP1_P': (1.485, 0.012), 'OP2_P': (1.485, 0.012)},
        'DA': {"C3'_O3'": (1.422, 0.018), "O5'_P": (1.593, 0.015), 'OP1_P': (1.485, 0.012), 'OP2_P': (1.485, 0.012)},
    },
    'angles': {
        'ALA': {'C_CA_N': (111.2, 2.8), 'CA_C_O': (120.8, 1.7)},
        'GLY': {'C_CA_N': (112.5, 2.9), 'CA_C_O': (120.8, 1.7)},
        'PRO': {'C_CA_N': (111.8, 2.5), 'CA_C_O': (120.8, 1.7), 'CA_N_CD': (112.0, 2.0)},
        'A': {"C3'_O3'_P": (120.0, 2.5)},
        'DA': {"C3'_O3'_P": (120.0, 2.5)},
    },
    'link_bonds': {
        'PEPTIDE': {'C_N': (1.329, 0.014)},
        'GLY': {'C_N': (1.326, 0.012)},
        'PRO_TRANS': {'C_N': (1.341, 0.016)},
        'PRO_CIS': {'C_N': (1.338, 0.018)},
        'NA': {"O3'_P": (1.607, 0.012)},
    },
    'link_angles': {
        'PEPTIDE': {
            'CA_C_N': (116.2, 2.0), 'C_N_CA': (121.7, 1.8), 'N_C_O': (123.0, 1.6),
        },
        'GLY': {
            'CA_C_N': (116.4, 2.1), 'C_N_CA': (120.6, 1.7), 'N_C_O': (123.2, 1.5),
        },
        'PRO_TRANS': {
            'CA_C_N': (116.9, 1.5), 'C_N_CA': (119.3, 1.5), 'C_N_CD': (126.9, 1.5), 'N_C_O': (122.0, 1.4),
        },
        'PRO_CIS': {
            'CA_C_N': (117.5, 2.2), 'C_N_CA': (124.0, 2.0), 'C_N_CD': (121.0, 2.0), 'N_C_O': (121.5, 1.8),
        },
        'NA': {
            "C3'_O3'_P": (120.2, 2.3), "O3'_P_O5'": (104.0, 1.9),
            "O3'_P_OP1": (108.3, 1.6), "O3'_P_OP2": (108.3, 1.6),
        },
    },
}

_SYNTHETIC_STEREO = {
    section: {
        res: {bs._canonical(tuple(k.split('_'))): v for k, v in entries.items()}
        for res, entries in table.items()
    }
    for section, table in _RAW_SYNTHETIC_STEREO.items()
}


def _job(sequences, bonds=None):
  payload = {
      'name': 'cyclic_steering',
      'modelSeeds': [1],
      'dialect': 'alphafold3',
      'version': 2,
      'sequences': sequences,
  }
  if bonds:
    payload['bondedAtomPairs'] = bonds
  return folding_input.Input.from_json(json.dumps(payload))


def _atom_idx(atom_keys, chain, res, atom):
  return atom_keys.index((chain, res, atom))


class BioEmu2SteeringCyclicTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.ccd = chemical_components.Ccd()

  def _find_bond_bounds(self, tables_out, a, b):
    idx = tables_out['bond_index']
    u, v = min(a, b), max(a, b)
    hits = [k for k in range(idx.shape[1]) if int(idx[0, k]) == u and int(idx[1, k]) == v]
    self.assertLen(hits, 1)
    k = hits[0]
    return (float(tables_out['bond_lower'][k]), float(tables_out['bond_upper'][k]))

  def _find_angle_bounds(self, tables_out, oi, c, ok):
    idx = tables_out['angle_index']
    lo, hi = min(oi, ok), max(oi, ok)
    hits = [
        k for k in range(idx.shape[1])
        if int(idx[0, k]) == lo and int(idx[1, k]) == hi and int(idx[2, k]) == c
    ]
    self.assertLen(hits, 1)
    k = hits[0]
    return (float(tables_out['angle_lower'][k]), float(tables_out['angle_upper'][k]))

  def test_cyclic_peptide_variants_use_link_references(self):
    cases = [
        ('ALA', 'AAAA', (1.329, 1.329, 0.014), (116.2, 116.2, 2.0), (121.7, 121.7, 1.8), (123.0, 123.0, 1.6)),
        ('GLY', 'GAAA', (1.326, 1.326, 0.012), (116.4, 116.4, 2.1), (120.6, 120.6, 1.7), (123.2, 123.2, 1.5)),
        ('PRO', 'PAAA', (1.341, 1.341, 0.016), (116.9, 116.9, 1.5), (119.3, 119.3, 1.5), (122.0, 122.0, 1.4)),
    ]
    for label, seq, want_cn, want_cacn, want_cnca, want_ocn in cases:
      with self.subTest(first_residue=label):
        inp = _job([{'protein': {'id': 'A', 'sequence': seq}}])
        _, keys, topo = bf.featurise(inp, self.ccd, return_topology=True, cyclic_chains={'A'})
        g = bs.Graph(topo, self.ccd)
        first_n = _atom_idx(keys, 'A', 1, 'N')
        first_ca = _atom_idx(keys, 'A', 1, 'CA')
        last_ca = _atom_idx(keys, 'A', len(seq), 'CA')
        last_c = _atom_idx(keys, 'A', len(seq), 'C')
        last_o = _atom_idx(keys, 'A', len(seq), 'O')
        self.assertEqual(g.peptide_following_residue(last_c, first_n), label)
        pooled = {}
        self.assertEqual(bs.bond_reference(g, last_c, first_n, _SYNTHETIC_STEREO, pooled), want_cn)
        self.assertEqual(bs.angle_reference(g, last_ca, last_c, first_n, _SYNTHETIC_STEREO, pooled), want_cacn)
        self.assertEqual(bs.angle_reference(g, last_c, first_n, first_ca, _SYNTHETIC_STEREO, pooled), want_cnca)
        self.assertEqual(bs.angle_reference(g, last_o, last_c, first_n, _SYNTHETIC_STEREO, pooled), want_ocn)
        if label == 'PRO':
          first_cd = _atom_idx(keys, 'A', 1, 'CD')
          self.assertEqual(
              bs.angle_reference(g, last_c, first_n, first_cd, _SYNTHETIC_STEREO, pooled),
              (126.9, 126.9, 1.5),
          )
        # End-to-end steering tables check (including nonbonded exclusions across ring closure).
        orig_stereo = bs._STEREO
        bs._STEREO = _SYNTHETIC_STEREO
        try:
          st = bs.tables(topo, self.ccd, ligand_tables={})
        finally:
          bs._STEREO = orig_stereo
        want_bond_bounds = bs.geometry_bounds(want_cn, 10.0)
        want_angle_bounds = bs.geometry_bounds(want_cacn, 10.0, angle=True)
        np.testing.assert_allclose(self._find_bond_bounds(st, last_c, first_n), want_bond_bounds, atol=1e-5)
        np.testing.assert_allclose(self._find_angle_bounds(st, last_ca, last_c, first_n), want_angle_bounds, atol=1e-5)
        excl = g.nonbonded_exclusions(3)
        self.assertIn((min(last_c, first_n), max(last_c, first_n)), excl)
        self.assertIn((min(last_ca, first_n), max(last_ca, first_n)), excl)
        self.assertIn((min(last_ca, first_ca), max(last_ca, first_ca)), excl)

  def test_cyclic_unk_and_d_amino_acid_termini(self):
    # Ordinary X at head residue uses pooled peptide link references.
    inp_x = _job([{'protein': {'id': 'A', 'sequence': 'XAAA'}}])
    _, keys_x, topo_x = bf.featurise(inp_x, self.ccd, return_topology=True, cyclic_chains={'A'})
    gx = bs.Graph(topo_x, self.ccd)
    first_n = _atom_idx(keys_x, 'A', 1, 'N')
    last_c = _atom_idx(keys_x, 'A', 4, 'C')
    last_ca = _atom_idx(keys_x, 'A', 4, 'CA')
    pooled = {}
    self.assertEqual(bs.bond_reference(gx, last_c, first_n, _SYNTHETIC_STEREO, pooled), (1.326, 1.341, 0.018))
    self.assertEqual(bs.angle_reference(gx, last_ca, last_c, first_n, _SYNTHETIC_STEREO, pooled), (116.2, 117.5, 2.2))

    # D-Pro at head residue maps to PRO_TRANS via D_AMINO_ACID_TO_L.
    inp_d = _job([{'protein': {
        'id': 'A', 'sequence': 'PAAA',
        'modifications': [{'ptmType': 'DPR', 'ptmPosition': 1}],
    }}])
    _, keys_d, topo_d = bf.featurise(inp_d, self.ccd, return_topology=True, cyclic_chains={'A'})
    gd = bs.Graph(topo_d, self.ccd)
    self.assertEqual(
        bs.bond_reference(
            gd, _atom_idx(keys_d, 'A', 4, 'C'), _atom_idx(keys_d, 'A', 1, 'N'), _SYNTHETIC_STEREO, {}
        ),
        (1.341, 1.341, 0.016),
    )

  def test_cyclic_rna_and_dna_ring_closure_use_na_link(self):
    for kind, seq in (('rna', 'AAAA'), ('dna', 'AAAA')):
      with self.subTest(kind=kind):
        inp = _job([{kind: {'id': 'R', 'sequence': seq}}])
        _, keys, topo = bf.featurise(inp, self.ccd, return_topology=True, cyclic_chains={'R'})
        g = bs.Graph(topo, self.ccd)
        first_p = _atom_idx(keys, 'R', 1, 'P')
        first_o5 = _atom_idx(keys, 'R', 1, "O5'")
        first_op1 = _atom_idx(keys, 'R', 1, 'OP1')
        last_c3 = _atom_idx(keys, 'R', len(seq), "C3'")
        last_o3 = _atom_idx(keys, 'R', len(seq), "O3'")
        self.assertTrue(g.is_na_link_bond(last_o3, first_p))
        self.assertTrue(g.is_na_link_bond(first_p, last_o3))
        pooled = {}
        self.assertEqual(bs.bond_reference(g, last_o3, first_p, _SYNTHETIC_STEREO, pooled), (1.607, 1.607, 0.012))
        self.assertEqual(bs.angle_reference(g, last_c3, last_o3, first_p, _SYNTHETIC_STEREO, pooled), (120.2, 120.2, 2.3))
        self.assertEqual(bs.angle_reference(g, last_o3, first_p, first_o5, _SYNTHETIC_STEREO, pooled), (104.0, 104.0, 1.9))
        self.assertEqual(bs.angle_reference(g, last_o3, first_p, first_op1, _SYNTHETIC_STEREO, pooled), (108.3, 108.3, 1.6))
        orig_stereo = bs._STEREO
        bs._STEREO = _SYNTHETIC_STEREO
        try:
          st = bs.tables(topo, self.ccd, ligand_tables={})
        finally:
          bs._STEREO = orig_stereo
        np.testing.assert_allclose(
            self._find_bond_bounds(st, last_o3, first_p),
            bs.geometry_bounds((1.607, 1.607, 0.012), 10.0),
            atol=1e-5,
        )
        np.testing.assert_allclose(
            self._find_angle_bounds(st, last_c3, last_o3, first_p),
            bs.geometry_bounds((120.2, 120.2, 2.3), 10.0, angle=True),
            atol=1e-5,
        )

  def test_short_rings_multichain_tail_special_and_negative_controls(self):
    # L == 2 and L == 3 cyclic and linear rings (protein + RNA).
    for seq in ('AA', 'AAA'):
      inp_p = _job([{'protein': {'id': 'A', 'sequence': seq}}])
      _, kp, tp = bf.featurise(inp_p, self.ccd, return_topology=True, cyclic_chains={'A'})
      gp = bs.Graph(tp, self.ccd)
      self.assertEqual(
          gp.peptide_following_residue(_atom_idx(kp, 'A', len(seq), 'C'), _atom_idx(kp, 'A', 1, 'N')),
          'ALA',
      )
      inp_r = _job([{'rna': {'id': 'R', 'sequence': seq}}])
      _, kr, tr = bf.featurise(inp_r, self.ccd, return_topology=True, cyclic_chains={'R'})
      gr = bs.Graph(tr, self.ccd)
      self.assertTrue(gr.is_na_link_bond(_atom_idx(kr, 'R', len(seq), "O3'"), _atom_idx(kr, 'R', 1, 'P')))
      # Linear L == 2 / L == 3 RNA: unbonded reverse-adjacent pair must NOT pass is_na_link_bond.
      _, kr_lin, tr_lin = bf.featurise(inp_r, self.ccd, return_topology=True)
      gr_lin = bs.Graph(tr_lin, self.ccd)
      self.assertFalse(gr_lin.is_na_link_bond(_atom_idx(kr_lin, 'R', 2, "O3'"), _atom_idx(kr_lin, 'R', 1, 'P')))

    # Wrong-direction adjacent declared bonds on L == 4 linear protein and RNA must be rejected.
    inp_p_adj_rev = _job(
        [{'protein': {'id': 'A', 'sequence': 'AAAA'}}],
        bonds=[[['A', 2, 'C'], ['A', 1, 'N']]],
    )
    _, kpar, tpar = bf.featurise(inp_p_adj_rev, self.ccd, return_topology=True)
    gpar = bs.Graph(tpar, self.ccd)
    self.assertIsNone(gpar.peptide_following_residue(_atom_idx(kpar, 'A', 2, 'C'), _atom_idx(kpar, 'A', 1, 'N')))

    inp_r_adj_rev = _job(
        [{'rna': {'id': 'R', 'sequence': 'AAAA'}}],
        bonds=[[['R', 2, "O3'"], ['R', 1, 'P']]],
    )
    _, krar, trar = bf.featurise(inp_r_adj_rev, self.ccd, return_topology=True)
    grar = bs.Graph(trar, self.ccd)
    self.assertFalse(grar.is_na_link_bond(_atom_idx(krar, 'R', 2, "O3'"), _atom_idx(krar, 'R', 1, 'P')))

    # Multi-chain: chain A linear, chain B cyclic.
    inp_mc = _job([
        {'protein': {'id': 'A', 'sequence': 'AAAA'}},
        {'protein': {'id': 'B', 'sequence': 'GAAA'}},
    ])
    _, kmc, tmc = bf.featurise(inp_mc, self.ccd, return_topology=True, cyclic_chains={'B'})
    gmc = bs.Graph(tmc, self.ccd)
    self.assertIsNone(gmc.peptide_following_residue(_atom_idx(kmc, 'A', 4, 'C'), _atom_idx(kmc, 'A', 1, 'N')))
    self.assertEqual(gmc.peptide_following_residue(_atom_idx(kmc, 'B', 4, 'C'), _atom_idx(kmc, 'B', 1, 'N')), 'GLY')

    # Ordinary X at the tail (C-terminal) residue of a cyclic peptide uses pooled peptide references.
    inp_tx = _job([{'protein': {'id': 'A', 'sequence': 'AAAX'}}])
    _, ktx, ttx = bf.featurise(inp_tx, self.ccd, return_topology=True, cyclic_chains={'A'})
    gtx = bs.Graph(ttx, self.ccd)
    tail_c, head_n = _atom_idx(ktx, 'A', 4, 'C'), _atom_idx(ktx, 'A', 1, 'N')
    self.assertEqual(gtx.peptide_following_residue(tail_c, head_n), 'ALA')
    self.assertEqual(bs.bond_reference(gtx, tail_c, head_n, _SYNTHETIC_STEREO, {}), (1.326, 1.341, 0.018))

    # Cropped RNA with model_residue_idx gap: unbonded adjacent residue_idx across gap must NOT pass is_na_link_bond.
    inp_gap = _job([{'rna': {'id': 'R', 'sequence': 'AAA'}}])
    _, kg, tg = bf.featurise(inp_gap, self.ccd, return_topology=True)
    tg = dict(tg)
    # Shift residue 3's model_residue_idx from 2 to 5 so res 2..3 is an unbonded crop gap.
    res_arr = np.asarray(tg['residue_idx'])
    tg['model_residue_idx'] = np.where(res_arr == 2, 5, res_arr)
    gg = bs.Graph(tg, self.ccd)
    self.assertFalse(gg.is_na_link_bond(_atom_idx(kg, 'R', 2, "O3'"), _atom_idx(kg, 'R', 3, 'P')))

    # Negative atom_asym sentinel (-1) is ignored by _chain_res_span and cyclic recognition.
    inp_neg = _job([{'protein': {'id': 'A', 'sequence': 'AAAA'}}])
    _, kneg, tneg = bf.featurise(inp_neg, self.ccd, return_topology=True, cyclic_chains={'A'})
    tneg = dict(tneg)
    tneg['atom_asym'] = np.full_like(tneg['atom_asym'], -1)
    gneg = bs.Graph(tneg, self.ccd)
    self.assertIsNone(gneg.peptide_following_residue(_atom_idx(kneg, 'A', 4, 'C'), _atom_idx(kneg, 'A', 1, 'N')))

  def test_negative_controls_keep_fallback(self):
    # Internal non-adjacent C-N bond (res 2 C -- res 5 N) on L=6 is NOT a peptide link.
    inp_int = _job(
        [{'protein': {'id': 'A', 'sequence': 'AAAAAA'}}],
        bonds=[[['A', 2, 'C'], ['A', 5, 'N']]],
    )
    _, keys_int, topo_int = bf.featurise(inp_int, self.ccd, return_topology=True)
    g_int = bs.Graph(topo_int, self.ccd)
    self.assertIsNone(
        g_int.peptide_following_residue(_atom_idx(keys_int, 'A', 2, 'C'), _atom_idx(keys_int, 'A', 5, 'N'))
    )

    # Wrong-direction protein bond (res 1 C -- res 6 N) on L=6 is NOT a peptide link.
    inp_rev = _job(
        [{'protein': {'id': 'A', 'sequence': 'AAAAAA'}}],
        bonds=[[['A', 1, 'C'], ['A', 6, 'N']]],
    )
    _, keys_rev, topo_rev = bf.featurise(inp_rev, self.ccd, return_topology=True)
    g_rev = bs.Graph(topo_rev, self.ccd)
    c1, n6 = _atom_idx(keys_rev, 'A', 1, 'C'), _atom_idx(keys_rev, 'A', 6, 'N')
    self.assertIsNone(g_rev.peptide_following_residue(c1, n6))
    self.assertEqual(bs.bond_reference(g_rev, c1, n6, _SYNTHETIC_STEREO, {}), bs.BOND_FALLBACK)

    # Wrong-direction RNA bond (res 1 O3' -- res 6 P) on L=6 is NOT an NA link.
    inp_rna_rev = _job(
        [{'rna': {'id': 'R', 'sequence': 'AAAAAA'}}],
        bonds=[[['R', 1, "O3'"], ['R', 6, 'P']]],
    )
    _, keys_rr, topo_rr = bf.featurise(inp_rna_rev, self.ccd, return_topology=True)
    g_rr = bs.Graph(topo_rr, self.ccd)
    self.assertFalse(
        g_rr.is_na_link_bond(_atom_idx(keys_rr, 'R', 1, "O3'"), _atom_idx(keys_rr, 'R', 6, 'P'))
    )

    # Inter-chain C-N bond (chain A last C -- chain B first N) is NOT a peptide link.
    inp_inter = _job(
        [{'protein': {'id': 'A', 'sequence': 'AAAA'}}, {'protein': {'id': 'B', 'sequence': 'AAAA'}}],
        bonds=[[['A', 4, 'C'], ['B', 1, 'N']]],
    )
    _, keys_ic, topo_ic = bf.featurise(inp_inter, self.ccd, return_topology=True)
    g_ic = bs.Graph(topo_ic, self.ccd)
    self.assertIsNone(
        g_ic.peptide_following_residue(_atom_idx(keys_ic, 'A', 4, 'C'), _atom_idx(keys_ic, 'B', 1, 'N'))
    )

    # L == 1 single residue never self-matches as cyclic.
    inp_one = _job([{'protein': {'id': 'A', 'sequence': 'A'}}])
    _, keys_one, topo_one = bf.featurise(inp_one, self.ccd, return_topology=True)
    g_one = bs.Graph(topo_one, self.ccd)
    self.assertFalse(g_one.peptide_edges)


if __name__ == '__main__':
  absltest.main()
