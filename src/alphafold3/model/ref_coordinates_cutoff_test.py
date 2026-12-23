"""A component with no ideal coordinates (TAC) when no reference cutoff date is given.

Every entry point but run_alphafold.py leaves ref_max_modified_date as None, and the date comparison raised TypeError
for such a component in every family. With no cutoff the model coordinates are used, as colabfold-cpp's ccd.h takes
them; with a cutoff, DeepMind's rule is unchanged.
"""

import datetime

import numpy as np
import pytest

from alphafold3.common import folding_input as fi
from alphafold3.constants import decoded_ccd
from alphafold3.data import featurisation
from alphafold3.model import features
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features


def _model_coordinates(cif):
  return np.array([[float(x), float(y), float(z)] for x, y, z in zip(
      cif['_chem_comp_atom.model_Cartn_x'], cif['_chem_comp_atom.model_Cartn_y'],
      cif['_chem_comp_atom.model_Cartn_z'])], np.float32)


def test_no_cutoff_takes_model_coordinates() -> None:
  tac = decoded_ccd.get_ccd().get('TAC')
  assert '?' in tac['_chem_comp_atom.pdbx_model_Cartn_x_ideal']
  pos = features._get_reference_positions_from_ccd_cif(tac, None, 'TAC')
  np.testing.assert_array_equal(pos, _model_coordinates(tac))
  # A cutoff before the entry's modification keeps DeepMind's zeros.
  early = features._get_reference_positions_from_ccd_cif(tac, datetime.date(2000, 1, 1), 'TAC')
  assert np.all(early == 0)


@pytest.mark.parametrize('family', ['alphafold3', 'rosettafold3'])
def test_ligand_without_ideal_coordinates_featurises(family) -> None:
  inp = fi.Input(name='tac', rng_seeds=[1], chains=[
      fi.ProteinChain(id='A', sequence='GSHMKLV', ptms=[], unpaired_msa='>q\nGSHMKLV\n', paired_msa='',
                      templates=[]),
      fi.Ligand(id='B', ccd_ids=['TAC'])])
  spec = model_registry.get(family)
  prepared = model_features.prepare_input(inp, spec)
  ccd = decoded_ccd.get_ccd(user_ccd=prepared.user_ccd)
  (batch,) = featurisation.featurise_input(prepared, ccd, buckets=None, **model_registry.featurise_kwargs(spec))
  assert np.isfinite(np.asarray(batch['ref_pos'])).all()
