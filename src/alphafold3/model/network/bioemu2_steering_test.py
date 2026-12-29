"""BioEmu2 steering: the inputs BioEmu2 refuses are refused here too."""

import json
import os
import tempfile

from absl.testing import absltest
from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.model.network import bioemu2_steering as steering
from alphafold3.model.pipeline import bioemu2_features
from alphafold3.model.pipeline import bioemu2_steering as steering_tables
import jax
import jax.numpy as jnp
import numpy as np


def _yaml(text):
  fd, path = tempfile.mkstemp(suffix='.yaml')
  with os.fdopen(fd, 'w') as fh:
    fh.write(text)
  return path


class BioEmu2SteeringTest(absltest.TestCase):

  def test_empty_potentials_refused(self):
    for text in ('potentials: []\n', 'other: 1\n'):
      with self.assertRaises(ValueError):
        steering.load_potentials(_yaml(text))

  def test_schedule_needs_two_steps(self):
    with self.assertRaises(ValueError):
      steering.schedule(1)
    self.assertLen(steering.schedule(2), 3)

  def test_guidance_interval_schedule(self):
    specs = (('PolymerLocalClashPotential', {'guidance_interval': lambda t: 2 if t > 0.5 else 3}, {}),)
    np.testing.assert_array_equal(steering.guidance_interval(0.9, specs), [2])
    np.testing.assert_array_equal(steering.guidance_interval(0.1, specs), [3])

  def test_propagation_needs_a_step(self):
    with self.assertRaises(ValueError):
      bioemu2_features.add_propagation({}, np.zeros((1, 3), np.float32), 1.0, steps=0)

  def test_fkc_reports_the_first_non_finite_step(self):
    fi = folding_input.Input.from_json(json.dumps({
        'name': 't', 'modelSeeds': [1], 'dialect': 'alphafold3', 'version': 2,
        'sequences': [{'protein': {'id': ['A', 'B'], 'sequence': 'GAG', 'unpairedMsa': '>q\nGAG\n',
                                   'pairedMsa': '', 'templates': []}}]}))
    ccd = chemical_components.Ccd()
    _, _, topo = bioemu2_features.featurise(fi, ccd, return_topology=True)
    t = steering.host_tables(steering_tables.tables(topo, ccd))
    t = {k: v for k, v in t.items() if k != 'graph_bonds'}
    mask = jnp.asarray(np.arange(topo['n_pad']) < len(topo['names']))
    for cut, want in ((None, -1), (5.0, 8)):
      def den(x, s, comp, cut=cut):
        del comp
        return x * 0.5 if cut is None else jnp.where((s < cut)[:, None, None], jnp.nan, x * 0.5)
      _, bad = steering.fkc_sample(den, t, mask, 2, jax.random.PRNGKey(0), num_steps=10,
                                   scan=jax.lax.scan, grad=jax.value_and_grad)
      self.assertEqual(int(bad), want)

  def test_dihedral_gradient_finite_on_degenerate_atoms(self):
    idx = jnp.array([[0], [1], [2], [3]], dtype=jnp.int32)
    degenerate_cases = [
        # Collinear (i, j, k)
        np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0]]], np.float32),
        # Collinear (j, k, l)
        np.array([[[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]], np.float32),
        # All 4 collinear
        np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]], np.float32),
        # Coincident j == k
        np.array([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 1.0, 0.0]]], np.float32),
        # Coincident i == j
        np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]], np.float32),
        # Coincident k == l
        np.array([[[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], np.float32),
    ]
    for coords in degenerate_cases:
      val, grad = jax.value_and_grad(
          lambda c: steering._dihedral(c, idx).sum()
      )(jnp.asarray(coords))
      self.assertTrue(np.isfinite(np.asarray(val)).all())
      self.assertTrue(np.isfinite(np.asarray(grad)).all())

  def test_dihedral_parity_on_non_degenerate_geometries(self):
    def ref_dihedral(c, idx):
      r_ij = c[:, idx[0]] - c[:, idx[1]]
      r_kj = c[:, idx[2]] - c[:, idx[1]]
      r_kl = c[:, idx[2]] - c[:, idx[3]]
      n_ijk = jnp.cross(r_ij, r_kj)
      n_jkl = jnp.cross(r_kj, r_kl)
      sin = (r_kj * jnp.cross(n_ijk, n_jkl)).sum(-1) / steering._norm(r_kj)
      cos = (n_ijk * n_jkl).sum(-1)
      return jnp.arctan2(sin, cos)

    idx = jnp.array([[0], [1], [2], [3]], dtype=jnp.int32)
    coords = jnp.array([
        [[0.0, 1.0, 0.2], [0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [1.4, 0.6, 0.9]],
        [[0.1, -1.2, 0.4], [0.0, 0.0, 0.0], [1.5, 0.2, -0.1], [2.1, 0.8, -1.0]],
        [[-0.5, 0.8, -0.3], [0.2, -0.1, 0.4], [1.3, 0.5, 0.2], [1.0, -0.9, 0.6]],
    ], dtype=jnp.float32)
    got_val, got_grad = jax.value_and_grad(
        lambda c: steering._dihedral(c, idx).sum()
    )(coords)
    ref_val, ref_grad = jax.value_and_grad(
        lambda c: ref_dihedral(c, idx).sum()
    )(coords)
    np.testing.assert_array_equal(np.asarray(got_val), np.asarray(ref_val))
    np.testing.assert_array_equal(np.asarray(got_grad), np.asarray(ref_grad))

  def test_dihedral_propagates_non_finite_inputs(self):
    idx = jnp.array([[0], [1], [2], [3]], dtype=jnp.int32)
    base = np.array(
        [[[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0]]],
        np.float32,
    )
    for atom_idx in range(4):
      for bad_val in (np.nan, np.inf, -np.inf):
        coords = base.copy()
        coords[0, atom_idx, 0] = bad_val
        out = np.asarray(steering._dihedral(jnp.asarray(coords), idx))
        self.assertTrue(
            np.isnan(out).all(),
            f'Expected NaN for atom {atom_idx} with {bad_val}, got {out}',
        )


if __name__ == '__main__':
  absltest.main()
