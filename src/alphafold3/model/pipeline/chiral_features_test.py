"""Regression tests for chiral_features.apply_unknown_restype_on_atomized."""

import copy
import json
import numpy as np
import pytest

from alphafold3.common import folding_input as fi
from alphafold3.constants import decoded_ccd
from alphafold3.constants import residue_names
from alphafold3.data import featurisation
from alphafold3.model import model_registry
from alphafold3.model.pipeline import chiral_features
from alphafold3.model.pipeline import model_features

_VOCAB = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP)
_UNK = _VOCAB.index(residue_names.UNK)
_GAP = _VOCAB.index(residue_names.GAP)


def _atomized_protein_batch() -> tuple[dict, np.ndarray]:
  """Build an AF3 batch with an atomised SEP residue and an MSA with gaps + padded rows."""
  inp = fi.Input.from_json(json.dumps({
      'dialect': 'alphafold3',
      'version': 2,
      'name': 'sep_msa_channels',
      'modelSeeds': [1],
      'sequences': [{
          'protein': {
              'id': 'A',
              'sequence': 'ASAKDE',
              'modifications': [{'ptmType': 'SEP', 'ptmPosition': 2}],
              'unpairedMsa': '>q\nASAKDE\n>h1\nATAKDE\n>h2\nA-AKDE\n',
              'pairedMsa': '',
              'templates': [],
          }
      }],
  }))
  ccd = decoded_ccd.get_ccd()
  (batch,) = featurisation.featurise_input(fold_input=inp, buckets=None, ccd=ccd, verbose=False)
  layout = batch['token_atoms_layout'].item()
  mask = np.asarray(batch['ref_mask'], dtype=bool)
  n_tok = mask.shape[0]
  atomized = np.array(
      [bool(mask[t].any() and str(layout.res_name[t, np.flatnonzero(mask[t])[0]]) == 'SEP')
       for t in range(n_tok)],
      dtype=bool,
  )
  assert atomized.sum() > 1

  # Ensure explicit active aligned row, active gap row, and padded row (msa_mask=False).
  msa = np.zeros((4, n_tok), dtype=np.int32)
  msa_mask = np.zeros((4, n_tok), dtype=bool)
  msa[:3] = np.asarray(batch['aatype'], dtype=np.int32)[None, :]
  msa[1, atomized] = _VOCAB.index('THR')
  msa[2, atomized] = _GAP
  msa_mask[:3] = True
  msa[3] = 0
  msa_mask[3] = False
  batch['msa'] = msa
  batch['msa_mask'] = msa_mask
  return batch, atomized


@pytest.mark.parametrize(
    'channels',
    [
        (),
        ('aatype',),
        ('profile',),
        ('msa',),
        ('aatype', 'profile'),
        ('aatype', 'msa'),
        ('profile', 'msa'),
        ('aatype', 'profile', 'msa'),
    ],
)
def test_apply_unknown_restype_gates_channels_independently(channels: tuple[str, ...]):
  """Each channel ('aatype', 'profile', 'msa') must be gated independently on `channels`."""
  base, atomized = _atomized_protein_batch()
  batch = copy.deepcopy(base)

  chiral_features.apply_unknown_restype_on_atomized(batch, channels=channels)

  if 'aatype' in channels:
    assert (batch['aatype'][atomized] == _UNK).all()
    np.testing.assert_array_equal(batch['aatype'][~atomized], base['aatype'][~atomized])
  else:
    np.testing.assert_array_equal(batch['aatype'], base['aatype'])

  if 'profile' in channels:
    expected_prof = np.zeros_like(base['profile'][atomized])
    expected_prof[:, _UNK] = 1.0
    np.testing.assert_array_equal(batch['profile'][atomized], expected_prof)
    np.testing.assert_array_equal(batch['profile'][~atomized], base['profile'][~atomized])
  else:
    np.testing.assert_array_equal(batch['profile'], base['profile'])

  if 'msa' in channels:
    assert batch['msa'].dtype == base['msa'].dtype
    # Active non-gap rows (0 and 1) on atomized columns become UNK.
    assert (batch['msa'][0, atomized] == _UNK).all()
    assert (batch['msa'][1, atomized] == _UNK).all()
    # Active gap row (2) stays GAP; padded row (3, msa_mask=False) stays 0.
    assert (batch['msa'][2, atomized] == _GAP).all()
    assert (batch['msa'][3, atomized] == 0).all()
    np.testing.assert_array_equal(batch['msa'][:, ~atomized], base['msa'][:, ~atomized])
  else:
    np.testing.assert_array_equal(batch['msa'], base['msa'])


def test_esmfold2_modified_nucleic_with_protein_msa_preserves_gap_rows():
  """ESMFold2 complex with protein MSA + modified DNA keeps GAP on protein MSA rows."""
  inp = fi.Input.from_json(json.dumps({
      'dialect': 'alphafold3',
      'version': 3,
      'name': 'esm_prot_msa_mod_dna',
      'modelSeeds': [1],
      'sequences': [
          {
              'protein': {
                  'id': 'A',
                  'sequence': 'MKTAYIAKQ',
                  'unpairedMsa': (
                      '>q\nMKTAYIAKQ\n'
                      '>h1\nMRTAYIAKQ\n'
                      '>h2\nMKTSYIAKQ\n'
                      '>h3\nMKTAYVAKQ\n'
                  ),
                  'pairedMsa': '',
                  'templates': [],
              }
          },
          {
              'dna': {
                  'id': 'B',
                  'sequence': 'ACGT',
                  'modifications': [{'modificationType': '5CM', 'basePosition': 2}],
              }
          },
      ],
  }))
  spec = model_registry.get('esmfold2')
  ccd = decoded_ccd.get_ccd()
  prepared = model_features.prepare_input(inp, spec, ccd=ccd)
  (batch,) = featurisation.featurise_input(
      fold_input=prepared,
      buckets=None,
      ccd=ccd,
      verbose=False,
      **model_registry.featurise_kwargs(spec),
  )
  batch = model_features.apply(
      batch,
      spec,
      fold_input=prepared,
      has_msa=model_features.input_has_msa(prepared),
      seed=1,
  )

  layout = batch['token_atoms_layout'].item()
  mask = np.asarray(batch['ref_mask'], dtype=bool)
  n_tok = mask.shape[0]
  mod_dna = np.array(
      [bool(mask[t].any() and str(layout.res_name[t, np.flatnonzero(mask[t])[0]]) == '5CM')
       for t in range(n_tok)],
      dtype=bool,
  )
  assert mod_dna.sum() > 1

  live = np.flatnonzero(np.asarray(batch['msa_mask'], dtype=bool).any(-1))
  assert len(live) == 4  # query + 3 protein homologs

  msa = np.asarray(batch['msa'])
  assert (batch['aatype'][mod_dna] == _UNK).all()
  assert (msa[live[0], mod_dna] == _UNK).all()
  assert (msa[live[1:]][:, mod_dna] == _GAP).all()

  # Complex profile over the 4 live rows is 1/4 UNK and 3/4 GAP on modified DNA tokens.
  prof = np.asarray(batch['profile'])[mod_dna]
  np.testing.assert_allclose(prof[:, _UNK], 0.25, atol=1e-5)
  np.testing.assert_allclose(prof[:, _GAP], 0.75, atol=1e-5)
