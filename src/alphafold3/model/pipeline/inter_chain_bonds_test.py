"""Regression tests for inter_chain_bonds._remove_multi_bonds."""

import numpy as np

from absl.testing import absltest
from alphafold3.model.atom_layout import atom_layout
from alphafold3.model.pipeline import inter_chain_bonds


def _layout(pairs):
  return atom_layout.AtomLayout(
      atom_name=np.array([[a[2], b[2]] for a, b in pairs], dtype=object),
      res_id=np.array([[a[1], b[1]] for a, b in pairs], dtype=int),
      chain_id=np.array([[a[0], b[0]] for a, b in pairs], dtype=object),
  )


def _as_pairs(layout):
  return [
      ((str(c[0]), int(r[0]), str(a[0])), (str(c[1]), int(r[1]), str(a[1])))
      for c, r, a in zip(layout.chain_id, layout.res_id, layout.atom_name, strict=True)
  ]


class InterChainBondsTest(absltest.TestCase):

  def test_remove_multi_bonds_does_not_poison_unused_atoms_from_rejected_bond(self):
    a, b, c, d = ('A', 1, 'C1'), ('B', 1, 'O4'), ('C', 1, 'C1'), ('D', 1, 'O4')
    # (B, C) is rejected because B is already bonded to A; C must stay available for (C, D).
    self.assertEqual(
        _as_pairs(inter_chain_bonds._remove_multi_bonds(_layout([(a, b), (b, c), (c, d)]))),
        [(a, b), (c, d)],
    )
    # Same when the unused atom is the first endpoint of the rejected bond.
    self.assertEqual(
        _as_pairs(inter_chain_bonds._remove_multi_bonds(_layout([(a, b), (c, b), (c, d)]))),
        [(a, b), (c, d)],
    )
    # Subsequent bonds touching already-used atoms remain rejected.
    self.assertEqual(
        _as_pairs(inter_chain_bonds._remove_multi_bonds(_layout([(a, b), (a, c), (b, d)]))),
        [(a, b)],
    )


if __name__ == '__main__':
  absltest.main()
