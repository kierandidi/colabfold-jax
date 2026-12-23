"""OpenFold 3 CIF-direct alignment of the 5OCM search hit on 9FM7."""

import gzip
import hashlib

import numpy as np
import pytest
from alphafold3.model import model_registry
from alphafold3.model.network import template_modules
from alphafold3.model.pipeline import model_features
from alphafold3.model.scoring import scoring
from biotite.structure.io.pdbx import CIFFile
from converters.openfold3 import _AF3_TO_OF3_AATYPE
from dev.atomworks_matrix.check_jax import load, make_batch
from dev.oracles import openfold3_upstream_runner as upstream


def test_openfold3_stock_cif_metadata(root, tmp_path):
  job = load(root, 'openfold3', 'template_hit')
  [source] = job.protein_chains[0].templates
  path = tmp_path / 'ta0.cif'
  assert upstream._write_template(source.mmcif, path) == 'A'
  block = CIFFile.read(path).block
  canonical = block['entity_poly']['pdbx_seq_one_letter_code_can'].as_item()
  with gzip.open(root / 'pdb/oc/5ocm.cif.gz', 'rt') as fh:
    deposited = CIFFile.read(fh).block['entity_poly']
  expected = deposited['pdbx_seq_one_letter_code_can'].as_item().replace('\n', '')
  assert canonical == expected
  original = CIFFile.deserialize(source.mmcif).block
  for key, column in original['atom_site'].items():
    np.testing.assert_array_equal(column.as_array(str), block['atom_site'][key].as_array(str))


@pytest.mark.parametrize('model', ['openfold3', 'openbind0'])
def test_openfold3_stock_hit(root, model):
  job = load(root, model, 'template_hit')
  [original] = job.protein_chains[0].templates
  assert len(original.query_to_template_map) == 284
  # aqlaboratory/openfold-3 a4b08032, CIF-direct TemplatePreprocessor.
  # The cache's 1-based idx_map starts at (1,4), skips template 80 and
  # query 176, and ends at (288,291). The original A3M has different gaps.
  expected = {i: i + (4 if 76 <= i < 175 else 3) for i in range(288) if i != 175}
  prepared = model_features.prepare_input(job, model_registry.get(model))
  [hit] = prepared.protein_chains[0].templates
  assert hit.query_to_template_map == expected
  assert len(original.query_to_template_map) == 284

  batch = make_batch(job, model)
  types = batch['template_aatype']
  # Stock InferenceDataModule, four template rows, one populated.
  restype = _AF3_TO_OF3_AATYPE[types].astype(np.uint8)
  assert hashlib.sha256(restype.tobytes()).hexdigest() == (
      '7f89d621ddc4ca6b800e79e69dcdad4018740fd02379fd1d39053a636a8e021f')
  pos, mask = scoring.pseudo_beta_fn(
      types, batch['template_atom_positions'], batch['template_atom_mask'], use_jax=False)
  np.testing.assert_array_equal(np.flatnonzero(mask[0]), sorted(expected))
  assert not mask[1:].any()
  dgram = template_modules.dgram_from_positions(pos[0], template_modules.DistogramFeaturesConfig())
  dgram *= (mask[0, :, None] * mask[0, None, :])[..., None]
  assert hashlib.sha256(np.asarray(dgram, np.uint8).tobytes()).hexdigest() == (
      'd9f0dc7436ca9cbffb48bb806b7ef8343e2348790f59bb367fe89cdfcfaf2445')
