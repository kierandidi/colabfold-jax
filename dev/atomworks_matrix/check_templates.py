"""Metamorphic tests for search hits, sparse target masks and saved frames."""

from datetime import date

import numpy as np
import pytest
from alphafold3.af2.common import residue_constants as rc
from alphafold3.common.annotated_cif import annotated_cif_to_input
from atomworks.io.utils.io_utils import read_any
from biotite.structure.io.pdbx import CIFCategory, CIFFile
from dev.atomworks_matrix import cases
from dev.atomworks_matrix.check_jax import MODELS, load, make_batch, xyz

HIT_MODELS = [m for m in MODELS if not cases.refusal(m, 'template_hit')]
BOTH = [m for m in HIT_MODELS if not cases.refusal(m, 'cropped_2w3o')]


@pytest.mark.parametrize('model', HIT_MODELS)
def test_hit_cutoff(root, model):
  with pytest.raises(ValueError, match='No usable templates'):
    load(root, model, 'template_hit', max_template_date=date(1970, 1, 1))


@pytest.mark.parametrize('model', ['af2_ptm', 'af2_multimer'])
def test_af2_hit_atom37(root, model):
  """Compare the model input with chain A of the original 5OCM deposit."""
  batch = make_batch(load(root, model, 'template_hit'), model)
  block = read_any(root / 'pdb/oc/5ocm.cif.gz').block
  sequence = ''.join(block['entity_poly']['pdbx_seq_one_letter_code_can'].as_array(str)[0].split())
  # Recover the aligned columns from the saved hit, including the insertion.
  hit = ''.join((root / '5ocm.hits.a3m').read_text().splitlines()[1:])
  query, template = 0, 4
  mapping = {}
  aa = np.full(291, 21, dtype=np.int32)  # gap
  for letter in hit:
    if letter != '-':
      assert letter.upper() == sequence[template]
      if letter.isupper():
        mapping[template + 1] = query  # label_seq_id is one-based
        aa[query] = rc.restype_order[letter]
      template += 1
    if not letter.islower():
      query += 1
  assert (query, template, len(mapping)) == (291, 289, 284)

  mask = np.zeros((query, 37), bool)
  pos = np.zeros((query, 37, 3), np.float32)
  sites = block['atom_site']
  for chain, residue, name, coord in zip(
      sites['label_asym_id'].as_array(str), sites['label_seq_id'].as_array(int),
      sites['label_atom_id'].as_array(str), xyz(sites), strict=True):
    if chain != 'A' or residue not in mapping or name not in rc.atom_order:
      continue
    idx = mapping[residue], rc.atom_order[name]
    if not mask[idx]:  # In 5OCM the primary alternate is listed first.
      mask[idx] = True
      pos[idx] = coord
  # DeepMind assigns the nearer guanidinium nitrogen to NH1.
  cd, nh1, nh2 = (rc.atom_order[name] for name in ('CD', 'NH1', 'NH2'))
  for i in np.flatnonzero(mask[:, [cd, nh1, nh2]].all(axis=1)):
    distances = np.linalg.norm(pos[i, [nh1, nh2]] - pos[i, cd], axis=-1)
    if distances[0] > distances[1]:
      pos[i, [nh1, nh2]] = pos[i, [nh2, nh1]]
  assert mask.sum() == 2051
  np.testing.assert_array_equal(batch['template_mask'], [1, 0, 0, 0])
  np.testing.assert_array_equal(batch['template_aatype'][0], aa)
  np.testing.assert_array_equal(batch['template_all_atom_mask'][0], mask)
  np.testing.assert_array_equal(batch['template_all_atom_positions'][0], pos)
  beta = np.where(aa == rc.restype_order['G'], rc.atom_order['CA'], rc.atom_order['CB'])
  np.testing.assert_array_equal(batch['template_pseudo_beta'][0], pos[np.arange(query), beta])
  np.testing.assert_array_equal(batch['template_pseudo_beta_mask'][0], mask[np.arange(query), beta])


@pytest.mark.parametrize('model', BOTH)
def test_mixed_templates(root, tmp_path, model):
  data = CIFFile.read(root / 'template_hit.cif')
  hit = (root / '5ocm.hits.a3m').read_bytes()
  (tmp_path / '5ocm.hits.a3m').write_bytes(hit)
  sites = data.block['atom_site']
  # Two separated, resolved stretches. Reverse storage order to catch adapters
  # using the category's row number as the zero-based atom index.
  chosen = np.isin(sites['label_seq_id'].as_array(int), [*range(2, 16), *range(70, 91)])
  chosen &= np.isin(sites['label_atom_id'].as_array(str), ['N', 'CA', 'C', 'O'])
  idx = np.flatnonzero(chosen)[::-1]
  coords = xyz(sites)[idx] + [7., -13., 21.]
  assert np.isfinite(coords).all()
  data.block['condition_coordinate_1_atom'] = CIFCategory({
      'idx0': idx, **{f'val{i}': coords[:, i] for i in range(3)}})
  source = tmp_path / 'both.cif'
  data.write(source)
  job = annotated_cif_to_input(source, model=model, rng_seeds=(1,), pdb_mirror_path=root / 'pdb')
  target, external = job.protein_chains[0].templates
  assert target.coordinate_target and not external.coordinate_target
  expected = set(sites['label_seq_id'].as_array(int)[chosen] - 1)
  assert target.query_to_template_map == {i: i for i in expected}
  assert len(external.query_to_template_map) == 284
  np.testing.assert_allclose(xyz(CIFFile.deserialize(target.mmcif).block['atom_site']),
                             coords[::-1], rtol=0, atol=0.00051)
  batch = make_batch(job, model)
  positions = batch['template_atom_positions']
  assert np.count_nonzero(positions[0]) and np.count_nonzero(positions[1])


@pytest.mark.parametrize('model', [m for m in BOTH if not cases.refusal(m, 'internal_backbone')])
def test_saved_frame_is_independent_of_sites(root, tmp_path, model):
  original = load(root, model, 'internal_backbone')
  source = tmp_path / 'translated.cif'
  data = CIFFile.read(root / 'internal_backbone.cif')
  sites = data.block['atom_site']
  for key, shift in zip(('Cartn_x', 'Cartn_y', 'Cartn_z'), (55, 30, -91), strict=True):
    sites[key] = sites[key].as_array(float) + shift
  data.write(source)
  translated = annotated_cif_to_input(source, model=model, rng_seeds=(1,))
  left, right = (make_batch(inp, model) for inp in (original, translated))
  for key in ('template_aatype', 'template_atom_mask', 'template_atom_positions'):
    np.testing.assert_array_equal(left[key], right[key])


@pytest.mark.parametrize('name, expected_sizes', [
    ('2w3o', {0: 34, 114: 114}),
    ('cropped_2w3o', {27: 27, 56: 56}),
])
def test_rf3_template_pairs_follow_source_chains(root, name, expected_sizes, monkeypatch):
  """Check the actual 66-channel RF3 features before their learned projection."""
  import haiku as hk
  import jax
  import jax.numpy as jnp
  from alphafold3.model import feat_batch, model_config
  from alphafold3.model.components import utils
  from alphafold3.model.network import evoformer, template_modules

  batch = make_batch(load(root, 'rosettafold3', name), 'rosettafold3')
  inputs = utils.remove_invalidly_typed_feats(batch)
  n = len(inputs['seq_mask'])

  def capture(self, *, templates, multichain_mask_2d, **kwargs):
    return self._features(templates.aatype[0], templates.atom_positions[0],
                          templates.atom_mask[0], multichain_mask_2d)

  monkeypatch.setattr(template_modules.RoseTTAFold3TemplateEmbedding, '__call__', capture)

  def embed():
    typed = feat_batch.Batch.from_data_dict(jax.tree.map(jnp.asarray, inputs))
    module = evoformer.Evoformer(evoformer.Evoformer.Config(),
                                 model_config.GlobalConfig(model='rosettafold3'))
    return module._embed_template_pair(
        typed, jnp.zeros((n, n, 66)), jnp.ones((n, n)), jax.random.PRNGKey(1))[0]

  result = np.asarray(hk.transform(embed).apply({}, None))
  mask = result[..., 64].astype(bool)
  # Foundry aad357b, AtomWorks 2.2.1. A61 and A63 join separate calcium
  # units for relative positions but retain distances to the rest of A.
  sizes, counts = np.unique(mask.sum(axis=1), return_counts=True)
  assert dict(zip(sizes, counts, strict=True)) == expected_sizes
  chains = batch['token_atoms_layout'].item().chain_id[:, 0]
  covered = np.diag(mask)
  np.testing.assert_array_equal(mask, np.equal.outer(chains, chains) & np.outer(covered, covered))
  np.testing.assert_array_equal(result[..., :64].sum(axis=-1), mask)
