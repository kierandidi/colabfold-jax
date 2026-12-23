"""Template inputs from IntelliGen-AI/IntelliFold v2.0.4 (4e420db7482b4f)."""

import hashlib
import json
import os
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from alphafold3.model.network import template_modules
from atomworks.io.utils.io_utils import read_any
from dev.atomworks_matrix.check_jax import load, make_batch
from dev.oracles import intellifold2_upstream_runner as upstream
from dev.oracles import template_parity


def _digest(values):
  encoded = np.asarray(values, np.uint8)
  np.testing.assert_array_equal(encoded, values)
  return hashlib.sha256(encoded.tobytes()).hexdigest()


def test_intellifold2_template_hit(root, tmp_path):
  """The stock parser consumes the saved A3M alignment including its insertion."""
  model = 'intellifold2'
  job = load(root, model, 'template_hit')
  [chain] = job.protein_chains
  [hit] = chain.templates
  block = read_any(root / 'pdb/oc/5ocm.cif.gz').block
  seqres = ''.join(block['entity_poly']['pdbx_seq_one_letter_code_can'].as_array(str)[0].split())
  original = ''.join((root / '5ocm.hits.a3m').read_text().splitlines()[1:])
  assert upstream._hit_sequence(chain.sequence, seqres, hit.query_to_template_map) == original

  batch = make_batch(job, model)
  types = batch['template_aatype']
  assert _digest(types) == '5e48483b09af0815310c3ac6f07672d0ae1219fbb21ef5461b09a00e63d21fc9'
  assert not batch['template_atom_mask'][1:].any()
  row = SimpleNamespace(**{key: batch['template_' + key][0]
                           for key in ('aatype', 'atom_positions', 'atom_mask')})
  config = SimpleNamespace(dgram_features=template_modules.DistogramFeaturesConfig())
  same_chain = batch['asym_id'][:, None] == batch['asym_id'][None, :]
  features = template_parity.our_features(model, config, row, same_chain)
  assert _digest(features['dgram']) == '0c2b53f95331b16a9d05fb02b3493e619a39df1f23b318eb72784de8b068f9a1'
  for key in ('pb_mask', 'bb_mask'):
    np.testing.assert_array_equal(np.flatnonzero(features[key]), [i for i in range(1, 286) if i != 182])
  np.testing.assert_allclose(
      features['uvec'][[105, 56, 51, 161], [106, 57, 50, 160]],
      [[.94049907, .33710957, .04263999], [.94430298, -.31190962, .10489863],
       [-.20362484, .95197511, .22864777], [-.21460935, .94564289, .24433966]],
      rtol=0, atol=5e-7)

  if os.environ.get('IF2_PYTHON'):
    payload = json.loads(job.to_json())
    # All 290 links are ordinary peptide bonds implicit in the YAML sequence.
    assert payload['bondedAtomPairs'] == [
        [['A', i, 'C'], ['A', i + 1, 'N']] for i in range(1, 291)]
    payload['bondedAtomPairs'] = []
    case = tmp_path / 'job.json'
    case.write_text(json.dumps(payload))
    out = tmp_path / 'stock'
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': os.environ['IF2_SOURCE']}
    subprocess.run([env['IF2_PYTHON'], upstream.__file__, 'featurise', model, case, out],
                   env=env, check=True)
    with np.load(out / 'layout.npz') as stock:
      n = len(chain.sequence)
      np.testing.assert_array_equal(stock['token_pad'].sum(), n)
      np.testing.assert_array_equal(types, stock['feat.template_aatype'][:, :n].argmax(-1))
      np.testing.assert_array_equal(features['dgram'], stock['feat.template_distogram'][0, :n, :n])
      for key, name in [('pb_mask', 'pseudo_beta_mask'), ('bb_mask', 'backbone_frame_mask')]:
        np.testing.assert_array_equal(features[key], stock['feat.template_' + name][0, :n])
      np.testing.assert_allclose(
          features['uvec'], stock['feat.template_unit_vector'][0, :n, :n], rtol=0, atol=5e-7)


def test_intellifold2_msa(root):
  """Check chain A against the stock parse_a3m output before ligand assembly."""
  model = 'intellifold2'
  batch = make_batch(load(root, model, '2w3o_msa'), model)
  live = batch['msa_mask'].any(-1)
  msa = batch['msa'][live, :100]
  deletions = batch['deletion_matrix'][live, :100]
  assert msa.shape == (997, 100)
  assert _digest(msa) == '01cb85b473b3217cec645719faee3ea4b3180d3cc0afbdc97e1d3d5c1f14245c'
  assert _digest(deletions) == '270e8d8c3c6d52c030e276e4e719c39248f2e2d254ae50c7594b0c8df889faa7'
  np.testing.assert_allclose(batch['profile'][:100], np.eye(31)[msa].mean(0), rtol=0, atol=3e-8)
  np.testing.assert_array_equal(batch['deletion_mean'][:100], deletions.mean(0).astype(np.float32))


def test_intellifold2_metal_oracle(root, tmp_path, capsys):
  """Never encode the two metal contacts in 1Y26 as covalent restraints."""
  job = load(root, 'intellifold2', '1y26')
  payload = json.loads(job.to_json())
  assert payload['bondedAtomTypes'].count('metalc') == 2
  with pytest.raises(SystemExit) as exc:
    upstream._yaml_from_af3(payload, tmp_path)
  assert exc.value.code == 3
  assert 'metal coordination' in capsys.readouterr().err


def test_intellifold2_modified_nucleotide_layout(root):
  """The v2.0.4 stock loader keeps one OP3 on 5HC in 7PSX."""
  batch = make_batch(load(root, 'intellifold2', '7psx'), 'intellifold2')
  layout = batch['token_atoms_layout'].item()
  mask = (layout.atom_name == 'OP3') & batch['ref_mask'].astype(bool)
  assert list(zip(layout.chain_id[mask], layout.res_name[mask], strict=True)) == [('C', '5HC')]
  assert int(batch['seq_mask'].sum()) == 119
  assert int(batch['ref_mask'].sum()) == 1263
