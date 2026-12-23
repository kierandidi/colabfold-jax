"""Opt-in tests for every registered model. See README.md for setup."""

from collections import Counter
from datetime import date

import numpy as np
import pytest
from alphafold3.af2 import features
from alphafold3.common.annotated_cif import annotated_cif_to_input
from alphafold3.constants import decoded_ccd
from alphafold3.data.featurisation import featurise_input
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features
from biotite.structure.io.pdbx import CIFFile
from dev.atomworks_matrix import cases

MODELS = sorted(model_registry.MODEL_SPECS.keys() | model_registry.AF2_SPECS.keys())


def load(root, model, name, **kwargs):
  return annotated_cif_to_input(
      root / f'{name}.cif', name=name, model=model, rng_seeds=(1,),
      pdb_mirror_path=root / 'pdb', **kwargs)


def xyz(sites):
  return np.stack([sites[f'Cartn_{axis}'].as_array(float) for axis in 'xyz'], axis=1)


def check_templates(job, model, name, sites):
  templates = [(c.id, t) for c in job.protein_chains for t in c.templates or ()]
  if name == 'template_hit':
    [(chain, hit)] = templates
    assert chain == 'A' and not hit.coordinate_target
    # Independent of the hit parser. Query gaps at positions 0, 182 and 286:291,
    # an insertion at template position 80, and a four-residue hit offset.
    expected = {i: i + (4 if 77 <= i < 182 else 3) for i in range(1, 286) if i != 182}
    assert hit.query_to_template_map == expected
    return

  targets = cases.TARGETS.get(name, {})
  assert Counter(chain for chain, _ in templates) == Counter(targets.keys())
  for chain, template in templates:
    count, atom_count = targets[chain]
    if name == 'cropped_2w3o' and chain == 'C' and model == 'rosettafold3':
      atom_count = 67  # RF3 also selects the phosphate groups.
    assert template.coordinate_target
    assert template.query_to_template_map == {i: i for i in range(count)}
    emitted = CIFFile.deserialize(template.mmcif).block['atom_site']
    assert emitted.row_count == atom_count
    selected = sites['label_asym_id'].as_array(str) == chain
    names = sites['label_atom_id'].as_array(str)
    if name == 'internal_backbone':
      selected &= np.isin(names, ['N', 'CA', 'C', 'O'])
    elif name == 'cropped_2w3o' and model != 'rosettafold3':
      selected &= ~np.isin(names, ['P', 'O1P', 'O2P', 'O3P'])
    selected &= names != 'OXT'
    np.testing.assert_array_equal(emitted['label_atom_id'].as_array(str), names[selected])
    offset = 10 if name == 'internal_backbone' else 0
    np.testing.assert_allclose(xyz(emitted), xyz(sites)[selected] + offset, atol=0.00051, rtol=0)


def check_topology(job, model, name, block):
  atoms, links = cases.CASES[name]
  assert block['atom_site'].row_count == atoms
  table = block['struct_conn']
  assert table.row_count == links
  if model in model_registry.AF2_SPECS:
    assert not job.bonded_atom_pairs
    return
  assert job.bonds_are_topology
  assert len(job.bonded_atom_pairs) == links
  assert Counter(job.bonded_atom_orders) == Counter(table['pdbx_value_order'].as_array(str))
  metal = np.count_nonzero(table['conn_type_id'].as_array(str) == 'metalc')
  assert bool(metal) == (name in cases.METALS)
  assert (job.bonded_atom_types or ()).count('metalc') == metal
  if name in cases.RETINAL:
    # Input keeps authored residue 207. JSON serializes its sequence position 4.
    pairs = [frozenset(pair) for pair, order in zip(
        job.bonded_atom_pairs, job.bonded_atom_orders, strict=True) if order == 'doub']
    assert pairs == [{('A', 207, 'NZ'), ('P', 1, 'C15')}]
    assert len(job.ligands) == 1  # Waters are dropped on load (#70).
  if name in {'split_2w3o_phosphates', 'modified_1a1e'}:
    assert sum(a[2] == 'P' or b[2] == 'P' for a, b in job.bonded_atom_pairs) == 2


def make_batch(job, model):
  if model in model_registry.AF2_SPECS:
    return features.featurise_input(job, num_templates=4)[0]
  spec = model_registry.get(model)
  job = model_features.prepare_input(job, spec)
  ccd = decoded_ccd.get_ccd(user_ccd=job.user_ccd)

  def build():
    return featurise_input(
        job, ccd, buckets=None, ref_max_modified_date=date(2021, 9, 30),
        **model_registry.featurise_kwargs(spec))

  # Exercise ESM feature layout without invoking a language model or loading weights.
  size = sum(len(c.sequence) for c in job.protein_chains)
  pair = np.zeros((size, size, 1), np.float32) if model.startswith('esmfold2') else None
  return model_features.apply(
      build()[0], spec, refeaturise=build, fold_input=job,
      has_msa=any(c.unpaired_msa for c in (*job.protein_chains, *job.rna_chains)),
      seed=1, lm_pair=pair, lm_pair_input_order=True)


def check_free_trp(batch, block):
  """6WTF chain F is an intact TRP ligand, with one token per heavy atom."""
  from alphafold3.model import feat_batch
  from alphafold3.model.components.utils import remove_invalidly_typed_feats
  from alphafold3.model.network import evoformer

  layout = batch['token_atoms_layout'].item()
  t, s = np.nonzero((layout.chain_id == 'F') & batch['ref_mask'])
  atoms = dict(zip(layout.atom_name[t, s], t, strict=True))
  assert len(atoms) == len(set(t)) == len(t) == 15
  bonds = block['chem_comp_bond']
  trp = bonds['comp_id'].as_array(str) == 'TRP'
  pairs = zip(bonds['atom_id_1'].as_array(str)[trp], bonds['atom_id_2'].as_array(str)[trp],
              strict=True)
  edges = {(atoms[a], atoms[b]) for a, b in pairs if a in atoms and b in atoms}
  assert len(edges) == 16
  typed = feat_batch.Batch.from_data_dict(remove_invalidly_typed_feats(batch))
  matrix = np.asarray(evoformer.token_bond_matrix(typed, symmetrize=True))
  rows, cols = np.nonzero(matrix[t])
  assert set(zip(t[rows], cols, strict=True)) == edges | {(b, a) for a, b in edges}


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('name', cases.CASES)
def test_model_input(root, model, name):
  reason = cases.refusal(model, name)
  if reason:
    with pytest.raises(ValueError, match=reason):
      load(root, model, name)
    return

  job = load(root, model, name)
  block = CIFFile.read(root / f'{name}.cif').block
  check_topology(job, model, name, block)
  check_templates(job, model, name, block['atom_site'])
  if name in ('numbered_linear_protein', 'gapped_crambin'):
    length = 20 if name == 'numbered_linear_protein' else 46
    assert list(job.residue_numbering['A']) == list(range(3, 3 * length + 1, 3))
    assert list(job.model_residue_numbering['A']) == list(range(1, length + 1))
  if name == 'cropped_2w3o':
    assert list(job.model_residue_numbering['A'][:5]) == [1, 2, 3, 4, 22]
  if name in cases.LINEAR:
    assert len(job.protein_chains) == (2 if name == 'linear_protein_dimer' else 1)
    assert all(c.sequence == 'NLYIQWLKDGGPSSGRPPPS' for c in job.protein_chains)
  msa = [c.id for c in (*job.protein_chains, *job.rna_chains)
         if c.unpaired_msa and c.unpaired_msa.count('>') > 1]
  assert msa == (['A'] if name.endswith('_msa') else [])

  if model == 'rosettafold3' and name in cases.RETINAL:
    with pytest.raises(ValueError, match='unresolved link valence'):
      make_batch(job, model)
    return

  batch = make_batch(job, model)
  assert np.any(batch['seq_mask'])
  if name == '6wtf' and model in ('openfold3', 'openbind0'):
    check_free_trp(batch, block)
  if msa:
    assert np.count_nonzero(batch['msa_mask']) > np.count_nonzero(batch['seq_mask'])
  prefix = 'template_all_atom' if model in model_registry.AF2_SPECS else 'template_atom'
  positions = np.asarray(batch[prefix + '_positions'])
  mask = np.asarray(batch[prefix + '_mask'], bool)
  assert positions.shape == (*mask.shape, 3)
  assert np.isfinite(positions[mask]).all()
  assert bool(np.any(positions[mask])) == (name in cases.TARGETS or name == 'template_hit')


@pytest.mark.parametrize('model', MODELS)
def test_crop_context(root, model):
  """Token positions count the gaps. Only the language model sees the missing residues."""
  full = load(root, model, 'linear_protein_dimer')
  expected = [2, 3, 4, 5, 10, 11, 12, 13, 17, 18, 19]
  indices = [i - 1 for i in expected]
  rows = indices + list(range(1, 21))
  for name in ('bare', 'context'):
    job = load(root / 'crops', model, name)
    assert list(job.residue_numbering['A']) == expected
    assert list(job.model_residue_numbering['A']) == indices
    if name == 'context':
      assert list(job.protein_context) == ['A']
      residues, kept = job.protein_context['A']
      assert list(residues) == list(full.protein_chains[0].to_ccd_sequence())
      assert list(kept) == indices
    else:
      assert not job.protein_context
    batch = make_batch(job, model)
    assert np.count_nonzero(batch['seq_mask']) == len(rows)
    key = 'residue_index' if model.startswith('af2_') else 'model_residue_index'
    np.testing.assert_array_equal(batch[key][:len(rows)], rows)
