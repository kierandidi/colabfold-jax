"""OpenFold 3 template CIF metadata export on the 5OCM search hit."""

import gzip

import numpy as np
from biotite.structure.io.pdbx import CIFFile
from dev.atomworks_matrix.check_jax import load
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
