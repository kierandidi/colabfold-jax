"""Check the memory bounds and the unpadded last slice of OpenDDE pair projections."""
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
from alphafold3.model.network import structural_tokens as st


def test_bound_at_4ndz():
  # 1,927 residue tokens and 3,456 structural tokens, 512 channels.
  assert st._projection_rows(3456, 512) == 64
  assert st._projection_rows(512, 512) is None
  assert st._projection_rows(512, 384) is None


def test_projection_matches_reference():
  rng = np.random.default_rng(52)
  parent = jnp.asarray([0, 0, 1, 2, 2, 3, 3, 3, 4, 5, 5], dtype=jnp.int32)
  role = jnp.asarray([1, 2, 0, 1, 2, 5, 6, 0, 1, 3, 4], dtype=jnp.int32)
  pair = jnp.array(rng.normal(size=(6, 6, 8)), dtype=jnp.float32)
  w = jnp.array(rng.normal(size=(49, 8, 8)), dtype=jnp.float32)
  idx = role[:, None] * st.N_ROLES + role[None, :]
  expected = pair[parent[:, None], parent[None, :]]
  expected = expected + jnp.einsum('ijc,ijcd->ijd', expected, w[idx])
  for size in (None, 1, 3, 5, 11):
    fn = hk.without_apply_rng(hk.transform(
        lambda z, p, r, weights: st._project_pairs(z, p, r, weights, size)))
    got = jax.jit(fn.apply)({}, pair, parent, role, w)
    np.testing.assert_allclose(got, expected, rtol=2e-6, atol=2e-6)
