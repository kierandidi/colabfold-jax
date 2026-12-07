"""colabfold-kernels' fused Pallas kernels under AlphaFold 2 (run_alphafold.py --fused_kernels).

THE KERNELS ARE MILOT MIRDITA'S (`colabfold-kernels`, MIT), and how AlphaFold 2 calls them here follows his
integration in ColabFold's AlphaFold (steineggerlab/alphafold, `alphafold/model/modules.py`), brought over module by
module to this repository's own AlphaFold 2 (the ColabDesign lineage in this directory).

KERNELS is None unless components/fused_kernels.py installed them; it is then the mapping `colabfold_kernels.fused_ops`
reads (`colabfold_kernels.dispatch()`), and the modules in modules.py take their fused paths. Inference only: the
fused paths apply no dropout.
"""

import haiku as hk
import jax.numpy as jnp

from . import common_modules

KERNELS = None
# {'module/name': the parameter in bfloat16}, made where the parameters enter the compiled prediction (inference.py)
# and read by utils.bfloat16_getter while that prediction is traced; None otherwise
HALF_PARAMS = None


def ops():
  from colabfold_kernels import fused_ops  # pylint: disable=g-import-not-at-top
  return fused_ops


def linear_params(scope, fan_in, fan_out, dtype, initializer='linear', bias_init=0.):
  """weights and bias as common_modules.Linear(name=scope) creates them."""
  with hk.experimental.name_scope(scope):
    return (hk.get_parameter('weights', (fan_in, fan_out), dtype,
                             common_modules.get_initializer_scale(initializer, (fan_in,))),
            hk.get_parameter('bias', (fan_out,), dtype, hk.initializers.Constant(bias_init)))


def layer_norm_params(scope, channels):
  """scale and offset as common_modules.LayerNorm(name=scope) creates them."""
  with hk.experimental.name_scope(scope):
    return (hk.get_parameter('scale', (channels,), jnp.float32, hk.initializers.Constant(1.)),
            hk.get_parameter('offset', (channels,), jnp.float32, hk.initializers.Constant(0.)))


def outside(fn, *arrays):
  """fn(*arrays) where the arrays were made, when that is outside what is being traced (a layer stack's body): what
  depends only on a mask is then made once, not in every block."""
  from colabfold_kernels import layered  # pylint: disable=g-import-not-at-top
  return layered.outside(fn, *arrays)


def key_mask(mask, column=False):
  """The packed attention's key mask for mask [X, Y] - bool, the attended axis last, with its key_lead - made once."""
  from colabfold_kernels.packed_attn import key_lead  # pylint: disable=g-import-not-at-top

  def make(mask):
    keys = (mask.T if column else mask) > 0
    return keys, key_lead(keys)
  return outside(make, mask)
