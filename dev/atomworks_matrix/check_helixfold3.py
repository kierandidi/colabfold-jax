"""Offline HelixFold3 port checks based on PaddleHelix 8e3991a and frozen CIFs."""

import gzip
import re
from types import SimpleNamespace

import numpy as np
import pytest
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features
from atomworks.io.utils.io_utils import read_any
from dev.atomworks_matrix import cases
from dev.atomworks_matrix.check_jax import load, make_batch, xyz
from dev.oracles import template_parity


MODEL = 'helixfold3'


def test_helixfold3_rna_msa(root):
  """parse_stockholm_RNA removes inserts before make_msa_features deduplicates."""
  job = load(root, MODEL, '1y26_msa')
  batch = make_batch(job, MODEL)
  with gzip.open(root / '1y26_A.a3m.gz', 'rt') as f:
    source = [''.join(record.splitlines()[1:]) for record in f.read().split('>')[1:]]
  # Independently reconstruct aligned rows and preceding insertion lengths.
  # Rows 56 and 61 differ only in inserts. Rows 74 and 77 are identical.
  first = {}
  for row in source:
    pairs = re.findall(r'([a-z]*)([AGCU-])', row)
    aligned = tuple('AGCU'.index(base) + 22 if base != '-' else 21 for _, base in pairs)
    first.setdefault(aligned, [len(insert) for insert, _ in pairs])
  assert len(source) == 85 and len(first) == 83
  rows = np.array(list(first))
  deletions = np.array(list(first.values()))
  assert rows.shape == (83, 71) and deletions[56, 0] == 2
  live = batch['msa_mask'].any(-1)
  msa = batch['msa'][live]
  assert msa.shape == (83, 86)
  np.testing.assert_array_equal(msa[:, :71], rows)
  np.testing.assert_array_equal(batch['deletion_matrix'][live, :71], deletions)
  np.testing.assert_array_equal(batch['deletion_mean'][:71], deletions.mean(0))
  np.testing.assert_array_equal(batch['profile'][:71], np.eye(31)[rows].mean(0).astype(np.float32))
  # All ligand tokens remain. They read UNK in the query and GAP in the profile.
  np.testing.assert_array_equal(msa[0, 71:], 20)
  np.testing.assert_array_equal(msa[1:, 71:], 21)
  np.testing.assert_array_equal(batch['profile'][71:, 21], 1)


def template_inputs(batch):
  single = SimpleNamespace(**{k: batch['template_' + k][0]
                              for k in ('aatype', 'atom_positions', 'atom_mask')})
  asym = batch['asym_id']
  return template_parity.our_features(MODEL, None, single, asym[:, None] == asym[None, :])


@pytest.mark.parametrize('name', sorted(cases.LINEAR))
def test_helixfold3_no_msa(root, name):
  job = load(root, MODEL, name)
  batch = make_batch(job, MODEL)
  live = batch['msa_mask'].any(-1)
  np.testing.assert_array_equal(batch['msa'][live], batch['aatype'][None])
  # The no-MSA path uses four GAP slots. The search path pads with ALA.
  assert batch['template_aatype'].shape == (4, len(batch['aatype']))
  np.testing.assert_array_equal(batch['template_aatype'], 21)
  assert not batch['template_atom_mask'].any()


def hit_geometry(root, mapping, aa):
  """Build distances and local directions from the deposit, before JAX conversion."""
  sites = read_any(root / 'pdb/oc/5ocm.cif.gz').block['atom_site']
  indices = {template + 1: query for query, template in mapping.items()}
  coords = {atom: np.zeros((len(aa), 3)) for atom in ('N', 'CA', 'C', 'CB')}
  seen = set()
  for chain, res, atom, point in zip(
      sites['label_asym_id'].as_array(str), sites['label_seq_id'].as_array(int),
      sites['label_atom_id'].as_array(str), xyz(sites), strict=True):
    if chain == 'A' and res in indices and atom in coords and (res, atom) not in seen:
      coords[atom][indices[res]] = point.astype(np.float32)
      seen.add((res, atom))
  for res, query in indices.items():
    assert all((res, atom) in seen for atom in ('N', 'CA', 'C'))
    assert aa[query] == 7 or (res, 'CB') in seen
  ca = coords['CA']
  beta = np.where((np.asarray(aa) == 7)[:, None], ca, coords['CB']).astype(np.float32)
  d2 = ((beta[:, None] - beta[None]) ** 2).sum(-1)
  lower = np.linspace(3.25, 50.75, 39, dtype=np.float32) ** 2
  bins = (d2[..., None] > lower) & (d2[..., None] < np.r_[lower[1:], 1e8])

  def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

  x = unit(coords['C'] - ca)
  z = unit(np.cross(x, coords['N'] - ca))
  axes = np.stack([x, np.cross(z, x), z], axis=1)
  offset = ca[None] - ca[:, None]
  vectors = np.einsum('ikd,ijd->ijk', axes, offset) / np.sqrt(1e-6 + (offset**2).sum(-1, keepdims=True))
  vectors[:, ~np.isin(np.arange(len(aa)), list(mapping))] = 0
  return bins, vectors


def test_helixfold3_hit(root):
  job = load(root, MODEL, 'template_hit')
  prepared = model_features.prepare_input(job, model_registry.get(MODEL))
  [hit] = prepared.protein_chains[0].templates
  expected = {i: i + (4 if 77 <= i < 182 else 3) for i in range(1, 286) if i != 182}
  assert hit.query_to_template_map == expected
  batch = make_batch(job, MODEL)
  types = batch['template_aatype']
  assert types.shape == (4, 291)
  np.testing.assert_array_equal(types[1:], 0)
  assert not batch['template_atom_mask'][1:].any()
  aligned = ''.join((root / '5ocm.hits.a3m').read_text().splitlines()[1:])
  alphabet = 'ARNDCQEGHILKMFPSTWYVX-'
  aa = [alphabet.index(letter) for letter in aligned if not letter.islower()]
  np.testing.assert_array_equal(types[0], aa)
  features = template_inputs(batch)
  present = np.isin(np.arange(291), list(expected))
  for key in ('template_backbone_frame_mask', 'template_pseudo_beta_mask'):
    np.testing.assert_array_equal(features[key], np.outer(present, present))
  # Within a chain, missing positions still bin their distance to the origin.
  distance = features['template_distogram']
  np.testing.assert_array_equal(distance[0].sum(-1), present)
  bins, vectors = hit_geometry(root, expected, aa)
  np.testing.assert_array_equal(distance, bins)
  np.testing.assert_allclose(features['template_unit_vector'], vectors, rtol=0, atol=2e-6)
  one_hot = np.eye(32)[aa]
  np.testing.assert_array_equal(features['restype_i'], np.broadcast_to(one_hot[None], (291, 291, 32)))
  np.testing.assert_array_equal(features['restype_j'], np.broadcast_to(one_hot[:, None], (291, 291, 32)))


def test_helixfold3_backbone(root):
  # Without sidechains, all 46 frames remain valid. Only the four glycines
  # have a pseudo-beta. This distinguishes the two mask channels.
  batch = make_batch(load(root, MODEL, 'internal_backbone'), MODEL)
  glycine = batch['template_aatype'][0] == 7
  assert glycine.sum() == 4
  features = template_inputs(batch)
  np.testing.assert_array_equal(features['template_backbone_frame_mask'], np.ones((46, 46)))
  np.testing.assert_array_equal(features['template_pseudo_beta_mask'], np.outer(glycine, glycine))


def test_helixfold3_crop(root):
  # The stock schema has no crop gaps or coordinate targets. Exercise both
  # directly on the port, including the two expanded modified residues.
  job = load(root, MODEL, 'cropped_2w3o')
  prepared = model_features.prepare_input(job, model_registry.get(MODEL))
  for before, after in zip(job.protein_chains, prepared.protein_chains, strict=True):
    [target] = after.templates
    assert target is before.templates[0] and target.coordinate_target
  batch = make_batch(job, MODEL)
  retained = np.r_[15:19, 36:40, 42:57, 67:84, 88:91, 95:108]
  expanded = np.repeat(np.arange(1, 9), [1, 1, 1, 11, 12, 1, 1, 1])
  np.testing.assert_array_equal(batch['model_residue_index'], np.r_[retained - 14, expanded])
  np.testing.assert_array_equal(batch['aatype'][59:82], 20)
  np.testing.assert_array_equal(batch['template_aatype'][0, 59:82], [15] * 11 + [16] * 12)
  features = template_inputs(batch)
  same = np.equal.outer(batch['asym_id'], batch['asym_id'])
  for key in ('template_backbone_frame_mask', 'template_pseudo_beta_mask'):
    np.testing.assert_array_equal(features[key], same)
  for key in ('template_unit_vector', 'template_distogram'):
    assert not features[key][~same].any()
    assert features[key][:56, :56].any() and features[key][56:, 56:].any()
