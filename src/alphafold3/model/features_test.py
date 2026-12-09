"""Regression tests for shared folding features."""

import datetime

import numpy as np
import pytest

from alphafold3 import structure
from alphafold3.common import folding_input
from alphafold3.constants import chemical_components, mmcif_names
from alphafold3.data.featurisation import featurise_input


@pytest.mark.parametrize('template_padding_restype', [0, 21])
@pytest.mark.parametrize('length', [4, 5])
@pytest.mark.parametrize('second', [None, (1, 0), (1, 20), (3, 0), (3, 20)])
def test_identical_sequences_keep_distinct_templates(second, length, template_padding_restype):
  """A chain's template coordinates, residue mapping and absence stay independent."""
  ccd = chemical_components.Ccd()
  source = structure.from_atom_arrays(
      release_date=datetime.date(2020, 1, 1),
      res_id=np.array([1], dtype=np.int32), chain_id=np.array(['T'], dtype=object),
      chain_type=np.array([mmcif_names.PROTEIN_CHAIN], dtype=object),
      res_name=np.array(['ALA'], dtype=object), atom_name=np.array(['CA'], dtype=object),
      atom_element=np.array(['C'], dtype=object),
  )

  def template(position, offset):
    coords = np.array([[offset, 1, 2]], dtype=np.float32)
    return folding_input.Template(
        mmcif=source.copy_and_update_coords(coords).to_mmcif(),
        query_to_template_map={position: 0},
    )

  inp = folding_input.Input(
      name='copies', rng_seeds=(1,),
      chains=tuple(folding_input.ProteinChain(
          id=chain, sequence='A' * length, ptms=(), unpaired_msa='', paired_msa='',
          templates=templates,
      ) for chain, templates in (
          ('A', (template(1, 0),)),
          ('B', () if second is None else (template(*second),)),
      )),
  )
  (batch,) = featurise_input(
      inp, ccd, buckets=(32,), ref_max_modified_date=datetime.date(2021, 9, 30),
      template_padding_restype=template_padding_restype,
  )
  if length <= 4:
    # AlphaFold 3's rule (and Protenix's): a chain this short takes no template.
    assert not batch['template_atom_mask'].any()
    np.testing.assert_array_equal(batch['template_aatype'], template_padding_restype)
    return
  positions = [1] if second is None else [1, length + second[0]]
  coords = [[0, 1, 2]] if second is None else [[0, 1, 2], [second[1], 1, 2]]
  np.testing.assert_array_equal(
      np.flatnonzero(batch['template_atom_mask'][0, :, 1]), positions)
  np.testing.assert_allclose(batch['template_atom_positions'][0, positions, 1], coords)

  aatype = batch['template_aatype']
  np.testing.assert_array_equal(aatype[1:], template_padding_restype)
  np.testing.assert_array_equal(aatype[0, 2 * length:], template_padding_restype)
  if second is None:
    np.testing.assert_array_equal(aatype[0, length:2 * length], template_padding_restype)
  # Padding differs by model; real alignment gaps and aligned identities do not.
  assert aatype[0, 0] == 21
  np.testing.assert_array_equal(aatype[0, positions], 0)
