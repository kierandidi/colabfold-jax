"""Regression tests for BioEmu2 steering cyclic peptide edges and physicality annotations."""

import dataclasses
import json
import types

import numpy as np

from absl.testing import absltest
from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.model.pipeline import bioemu2_features as bf
from alphafold3.model.pipeline import bioemu2_physicality as ph
from alphafold3.model.pipeline import bioemu2_steering as st


def _input(sequences, bonds=None):
  payload = {
      'name': 't',
      'modelSeeds': [1],
      'dialect': 'alphafold3',
      'version': 2,
      'sequences': sequences,
  }
  if bonds:
    payload['bondedAtomPairs'] = bonds
  return folding_input.Input.from_json(json.dumps(payload))


def _extended_backbone(n, shift=0.0):
  """Ideal extended glycine backbone of `n` residues, {atom: xyz} each."""
  def place(a, b, c, length, angle, torsion):
    t, x = np.radians(angle), np.radians(torsion)
    bc = (c - b) / np.linalg.norm(c - b)
    nv = np.cross(b - a, bc)
    nv /= np.linalg.norm(nv)
    m = np.cross(nv, bc)
    d = (-length * np.cos(t), length * np.sin(t) * np.cos(x), length * np.sin(t) * np.sin(x))
    return c + d[0] * bc + d[1] * m + d[2] * nv

  t = np.radians(111.2)
  n_pos, ca_pos = np.array([0.0, shift, 0.0]), np.array([1.458, shift, 0.0])
  c_pos = np.array([1.458 - 1.525 * np.cos(t), shift + 1.525 * np.sin(t), 0.0])
  out = []
  for _ in range(n):
    out.append({'N': n_pos, 'CA': ca_pos, 'C': c_pos, 'O': place(n_pos, ca_pos, c_pos, 1.231, 120.5, 0)})
    nxt = place(n_pos, ca_pos, c_pos, 1.329, 116.2, 180)
    nxt_ca = place(ca_pos, c_pos, nxt, 1.458, 121.7, 180)
    c_pos, n_pos, ca_pos = place(c_pos, nxt, nxt_ca, 1.525, 111.2, 180), nxt, nxt_ca
  return out


def _structure_from_keys(keys, coords):
  return types.SimpleNamespace(
      chain_id=np.array([k[0] for k in keys], dtype=object),
      res_id=np.array([k[1] for k in keys], dtype=np.int32),
      atom_name=np.array([k[2] for k in keys], dtype=object),
      atom_x=coords[:, 0].astype(np.float32),
      atom_y=coords[:, 1].astype(np.float32),
      atom_z=coords[:, 2].astype(np.float32),
  )


class BioEmu2SteeringPhysicalityTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.ccd = chemical_components.Ccd()

  def test_cyclic_peptide_head_to_tail_bond_is_peptide_edge(self):
    # Cyclic 4-mer (PRO-ALA-LYS-ASP) with head-to-tail C4-N1 ring closure plus a
    # side-chain isopeptide bond (LYS3 NZ - ASP4 CG), and a second chain B linked
    # inter-chain via (B1 C - A2 N).
    fi = _input(
        [
            {'protein': {'id': 'A', 'sequence': 'PAKD', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}},
            {'protein': {'id': 'B', 'sequence': 'GG', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}},
        ],
        bonds=[
            [['A', 4, 'C'], ['A', 1, 'N']],
            [['A', 3, 'NZ'], ['A', 4, 'CG']],
            [['B', 2, 'C'], ['A', 2, 'N']],
        ],
    )
    _, keys, topo = bf.featurise(fi, self.ccd, return_topology=True)
    g = st.Graph(topo, self.ccd)

    c4, n1 = keys.index(('A', 4, 'C')), keys.index(('A', 1, 'N'))
    ca4, ca1 = keys.index(('A', 4, 'CA')), keys.index(('A', 1, 'CA'))
    nz3, cg4 = keys.index(('A', 3, 'NZ')), keys.index(('A', 4, 'CG'))
    cb2, na2 = keys.index(('B', 2, 'C')), keys.index(('A', 2, 'N'))

    ring_edge = (min(c4, n1), max(c4, n1))
    self.assertIn(ring_edge, g.bonds)
    self.assertIn(ring_edge, g.peptide_edges)
    self.assertEqual(g.peptide_following_residue(c4, n1), 'PRO')
    self.assertEqual(g.peptide_angle_following_residue(ca4, c4, n1), 'PRO')
    self.assertEqual(g.peptide_angle_following_residue(c4, n1, ca1), 'PRO')

    # Side-chain isopeptide and inter-chain C-N bonds must NOT be peptide edges.
    self.assertNotIn((min(nz3, cg4), max(nz3, cg4)), g.peptide_edges)
    self.assertNotIn((min(cb2, na2), max(cb2, na2)), g.peptide_edges)

    mock_tables = {
        'bonds': {},
        'angles': {},
        'link_bonds': {'PRO_TRANS': {('C', 'N'): (1.341, 0.016)}},
        'link_angles': {'PRO_TRANS': {('CA', 'C', 'N'): (116.9, 1.5), ('C', 'N', 'CA'): (122.6, 1.7)}},
    }
    self.assertEqual(st.bond_reference(g, c4, n1, mock_tables, {}), (1.341, 1.341, 0.016))
    self.assertEqual(st.angle_reference(g, ca4, c4, n1, mock_tables, {}), (116.9, 116.9, 1.5))
    self.assertEqual(st.angle_reference(g, c4, n1, ca1, mock_tables, {}), (122.6, 122.6, 1.7))

  def test_annotate_uses_covalent_bond_pairs_and_guards_missing_keys(self):
    base = _input([
        {'protein': {'id': 'A', 'sequence': 'GGGG', 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}},
    ])
    _, keys, _ = bf.featurise(base, self.ccd, return_topology=True)
    backbone = _extended_backbone(4)
    coords = np.array([backbone[r - 1][n] for _, r, n in keys], dtype=np.float32)
    struc = _structure_from_keys(keys, coords)

    # 1) metalc bond between two protein atoms must not be treated as an expected
    # covalent bond in physicality topology checking.
    fi_metalc_protein = dataclasses.replace(
        base,
        bonded_atom_pairs=((('A', 1, 'O'), ('A', 4, 'O')),),
        bonded_atom_types=('metalc',),
    )
    res_protein = types.SimpleNamespace(predicted_structure=struc, metadata={})
    ph.annotate([res_protein], fi_metalc_protein, mode='no_violations')
    self.assertEqual(res_protein.metadata['physicality']['status'], 'passed')
    self.assertEqual(res_protein.metadata['physicality']['stats']['bonds_mismatch'], 0)

    # 2) metalc bond referencing an atom absent from BioEmu2's atom keys (e.g. OXT)
    # must not raise KeyError.
    fi_metalc_missing = dataclasses.replace(
        base,
        bonded_atom_pairs=((('A', 1, 'O'), ('A', 4, 'OXT')),),
        bonded_atom_types=('metalc',),
    )
    res_missing = types.SimpleNamespace(predicted_structure=struc, metadata={})
    ph.annotate([res_missing], fi_metalc_missing, mode='no_violations')
    self.assertEqual(res_missing.metadata['physicality']['status'], 'passed')
    self.assertEqual(res_missing.metadata['physicality']['stats']['bonds_mismatch'], 0)


if __name__ == '__main__':
  absltest.main()
