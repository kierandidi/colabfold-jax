"""Regression tests for Horn quaternion rotation Jacobi sweep at theta == 0."""

import jax.numpy as jnp
import numpy as np
import pytest

from alphafold3.model.network import diffusion_head


def _axis_rotation(axis: str, angle: float) -> np.ndarray:
  c, s = np.cos(angle), np.sin(angle)
  if axis == 'x':
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)
  if axis == 'y':
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
  if axis == 'z':
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
  raise ValueError(axis)


@pytest.mark.parametrize('axis', ['x', 'y', 'z'])
@pytest.mark.parametrize('angle', [np.pi / 2, -np.pi / 2, np.pi])
def test_horn_rotation_exact_quarter_and_half_turns(axis, angle):
  """Exact 90-degree rotations yield theta == 0 in Horn's 4x4 matrix and must not skip the Jacobi step."""
  rng = np.random.default_rng(42)
  # Use isotropic point cloud so diagonal entries of Horn's N matrix are strictly equal at 90 degrees.
  mob = np.array(
      [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
      dtype=np.float32,
  )
  true_rot = _axis_rotation(axis, angle)
  ref = mob @ true_rot

  h = jnp.asarray(mob.T @ ref, dtype=jnp.float32)
  rot = np.asarray(diffusion_head._horn_rotation(h))

  assert np.all(np.isfinite(rot))
  np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-5)
  np.testing.assert_allclose(np.linalg.det(rot), 1.0, atol=1e-5)
  rmsd = np.sqrt(np.mean(np.sum((mob @ rot - ref) ** 2, axis=-1)))
  assert rmsd < 1e-5, f'axis={axis} angle={angle}: rmsd={rmsd}, rot={rot}'

  # Also test asymmetric point clouds under the same exact rotations.
  pts = rng.normal(size=(12, 3)).astype(np.float32)
  pts -= pts.mean(axis=0, keepdims=True)
  ref_pts = pts @ true_rot
  rot_pts = np.asarray(diffusion_head._horn_rotation(jnp.asarray(pts.T @ ref_pts)))
  rmsd_pts = np.sqrt(np.mean(np.sum((pts @ rot_pts - ref_pts) ** 2, axis=-1)))
  assert rmsd_pts < 1e-5


def test_kabsch_rocm_path_matches_svd_on_90_degree_rotation(monkeypatch):
  """_kabsch on ROCm (_horn_rotation) must align 90-degree rotated coordinates like SVD."""
  mob = jnp.array(
      [[[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]],
      dtype=jnp.float32,
  )
  rot90 = jnp.asarray(_axis_rotation('z', np.pi / 2))
  ref = mob @ rot90 + jnp.array([3.0, -2.0, 5.0], dtype=jnp.float32)
  w = jnp.ones((1, 6), dtype=jnp.float32)

  monkeypatch.setattr(diffusion_head, '_on_rocm', lambda: False)
  aligned_svd = np.asarray(diffusion_head._kabsch(mob, ref, w))

  monkeypatch.setattr(diffusion_head, '_on_rocm', lambda: True)
  aligned_horn = np.asarray(diffusion_head._kabsch(mob, ref, w))

  np.testing.assert_allclose(aligned_horn, np.asarray(ref), atol=1e-5)
  np.testing.assert_allclose(aligned_horn, aligned_svd, atol=1e-5)


def test_horn_rotation_handles_random_and_tiny_offdiag_inputs():
  """_horn_rotation must match SVD across random rotations and stay finite for tiny off-diagonals."""
  rng = np.random.default_rng(123)
  for _ in range(10):
    a = rng.normal(size=(3, 3))
    q, _ = np.linalg.qr(a)
    if np.linalg.det(q) < 0:
      q[:, 0] = -q[:, 0]
    pts = rng.normal(size=(16, 3)).astype(np.float32)
    pts -= pts.mean(axis=0, keepdims=True)
    ref = pts @ q.astype(np.float32)
    rot = np.asarray(diffusion_head._horn_rotation(jnp.asarray(pts.T @ ref)))
    rmsd = np.sqrt(np.mean(np.sum((pts @ rot - ref) ** 2, axis=-1)))
    assert rmsd < 1e-4

  # Tiny off-diagonal perturbation causing huge theta must stay finite and orthogonal.
  h_tiny = jnp.array(
      [[1.0, 1e-22, 0.0], [-1e-22, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float32
  )
  rot_tiny = np.asarray(diffusion_head._horn_rotation(h_tiny))
  assert np.all(np.isfinite(rot_tiny))
  np.testing.assert_allclose(rot_tiny.T @ rot_tiny, np.eye(3), atol=1e-5)
