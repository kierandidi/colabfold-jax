"""Regression controls for CCD stereochemistry after chemical perception."""

import gzip
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from alphafold3.cpp import cif_dict
from alphafold3.data.tools import rdkit_utils


def _synthetic(smiles, *, hydrogens=True, declared=True):
  mol = rdkit_utils.assign_atom_names_from_graph(Chem.AddHs(Chem.MolFromSmiles(smiles)))
  assert AllChem.EmbedMolecule(mol, randomSeed=17) == 0
  Chem.AssignStereochemistryFrom3D(mol)
  block = dict(rdkit_utils.mol_to_ccd_cif(mol, 'ZST', include_hydrogens=hydrogens))
  if declared:
    block['_chem_comp_atom.pdbx_stereo_config'] = [
        atom.GetProp('_CIPCode') if atom.HasProp('_CIPCode') else 'N'
        for atom in mol.GetAtoms() if hydrogens or atom.GetAtomicNum() != 1]
  else:
    block.pop('_chem_comp_bond.pdbx_stereo_config', None)
  return block


def _stereo(mol):
  result = {('atom', a.GetProp('atom_name')): a.GetProp('_CIPCode')
            for a in mol.GetAtoms() if a.HasProp('_CIPCode') and a.GetChiralTag() in (
                Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)}
  result.update({('bond', *sorted((b.GetBeginAtom().GetProp('atom_name'),
                                  b.GetEndAtom().GetProp('atom_name')))):
                 str(b.GetStereo()).removeprefix('STEREO')
                 for b in mol.GetBonds() if b.GetStereo() != Chem.BondStereo.STEREONONE})
  return result


def _heme():
  path = Path(__file__).with_name('test_data') / 'HEM-2024-09-27.cif.gz'
  with gzip.open(path, 'rt') as handle:
    return dict(cif_dict.parse_multi_data_cif(handle.read())['HEM'])


@pytest.mark.parametrize('smiles', ['C=C', 'N[C@H](C)C(=O)O', 'CCO'])
@pytest.mark.parametrize('seed', [7, 19])
def test_prefetched_conformer_matches_requested_chemistry(smiles, seed):
  requested = Chem.AddHs(Chem.MolFromSmiles(smiles))
  previous = Chem.AddHs(Chem.MolFromSmiles(
      'N[C@@H](C)C(=O)O' if smiles.startswith('N') else 'CC'))
  if smiles == 'CCO':
    previous = Chem.RenumberAtoms(requested, list(reversed(range(requested.GetNumAtoms()))))
  params = AllChem.ETKDGv3()
  params.randomSeed = seed
  reference = Chem.Mol(requested)
  assert AllChem.EmbedMolecule(reference, params) == 0
  rdkit_utils.clear_prefetched_conformers()
  try:
    rdkit_utils.prefetch_conformers([(previous, seed, None, 'X000')], max_workers=1)
    actual = rdkit_utils.get_random_conformer(requested, seed, None, 'X000')
    np.testing.assert_array_equal(actual.GetPositions(), reference.GetConformer().GetPositions())
  finally:
    rdkit_utils.clear_prefetched_conformers()


def test_prefetched_copy_reuses_conformer(monkeypatch):
  mol = Chem.AddHs(Chem.MolFromSmiles('CCO'))
  rdkit_utils.clear_prefetched_conformers()
  try:
    rdkit_utils.prefetch_conformers([(mol, 7, None, 'X000')], max_workers=1)
    def unexpected_embed(*args, **kwargs):
      raise AssertionError('Matching molecule should use its prefetched conformer')
    monkeypatch.setattr(rdkit_utils, '_embed', unexpected_embed)
    assert rdkit_utils.get_random_conformer(Chem.Mol(mol), 7, None, 'X000') is not None
  finally:
    rdkit_utils.clear_prefetched_conformers()


@pytest.mark.parametrize('smiles,label', [('F/C=C/F', 'E'), ('F/C=C\\F', 'Z')])
@pytest.mark.parametrize('hydrogens', [False, True])
@pytest.mark.parametrize('declared', [False, True])
def test_acyclic_double_bond_configuration(smiles, label, hydrogens, declared):
  block = _synthetic(smiles, hydrogens=hydrogens, declared=declared)
  stereo = _stereo(rdkit_utils.mol_from_ccd_cif(block))
  assert list(stereo.values()) == [label]


@pytest.mark.parametrize('smiles,label', [('N[C@@H](C)C(=O)O', 'S'), ('N[C@H](C)C(=O)O', 'R')])
@pytest.mark.parametrize('declared', [False, True])
@pytest.mark.parametrize('remove_hydrogens', [False, True])
def test_tetrahedral_configuration(smiles, label, declared, remove_hydrogens):
  block = _synthetic(smiles, declared=declared)
  mol = rdkit_utils.mol_from_ccd_cif(block, remove_hydrogens=remove_hydrogens)
  assert list(_stereo(mol).values()) == [label]
  assert any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()) != remove_hydrogens


@pytest.mark.parametrize('implicit_hydrogens', [False, True])
def test_heavy_only_reference_keeps_explicit_implicit_hydrogen_policy(implicit_hydrogens):
  block = _synthetic('N[C@@H](C)C(=O)O', hydrogens=False)
  mol = rdkit_utils.mol_from_ccd_cif(block, implicit_hydrogens=implicit_hydrogens)
  assert list(_stereo(mol).values()) == (['S'] if implicit_hydrogens else [])
  assert not any(a.GetAtomicNum() == 1 for a in mol.GetAtoms())


@pytest.mark.parametrize('sort_alphabetically', [False, True])
@pytest.mark.parametrize('remove_hydrogens', [False, True])
@pytest.mark.parametrize('shuffle', [False, True])
def test_heme_configuration_after_metal_bond_perception(sort_alphabetically, remove_hydrogens, shuffle):
  block = _heme()
  if shuffle:
    for prefix, count in (('_chem_comp_atom.', len(block['_chem_comp_atom.atom_id'])),
                          ('_chem_comp_bond.', len(block['_chem_comp_bond.atom_id_1']))):
      order = np.random.default_rng(23).permutation(count)
      for key, values in list(block.items()):
        if key.startswith(prefix):
          block[key] = [values[i] for i in order]
  mol = rdkit_utils.mol_from_ccd_cif(
      block, sort_alphabetically=sort_alphabetically, remove_hydrogens=remove_hydrogens)
  actual = _stereo(mol)
  assert {k: v for k, v in actual.items() if k[0] == 'bond'} == {
      ('bond', 'C1B', 'CHB'): 'Z', ('bond', 'C1C', 'CHC'): 'Z',
      ('bond', 'C4C', 'CHD'): 'Z', ('bond', 'C4D', 'CHA'): 'Z'}
  names = [a.GetProp('atom_name') for a in mol.GetAtoms()]
  if sort_alphabetically:
    assert names == sorted(names)
  reference = dict(zip(block['_chem_comp_atom.atom_id'], zip(*(
      list(map(float, block[f'_chem_comp_atom.pdbx_model_Cartn_{axis}_ideal']))
      for axis in 'xyz')), strict=True))
  np.testing.assert_array_equal(mol.GetConformer().GetPositions(), [reference[n] for n in names])


@pytest.mark.parametrize('remove_hydrogens', [False, True])
def test_heme_unknown_metal_charge_is_refused(remove_hydrogens):
  block = _heme()
  block['_chem_comp_atom.charge'][block['_chem_comp_atom.atom_id'].index('FE')] = '?'
  with pytest.raises(rdkit_utils.MolFromMmcifError):
    rdkit_utils.mol_from_ccd_cif(block, remove_hydrogens=remove_hydrogens)


@pytest.mark.parametrize('force_parse', [False, True])
@pytest.mark.parametrize('missing', [True, False])
def test_missing_or_invalid_conformer_keeps_force_parse_behavior(force_parse, missing):
  block = _synthetic('F/C=C/F')
  key = '_chem_comp_atom.pdbx_model_Cartn_x_ideal'
  if missing:
    del block[key]
  else:
    block[key] = ['?'] * len(block[key])
  if force_parse:
    mol = rdkit_utils.mol_from_ccd_cif(block, force_parse=True)
    assert mol.GetNumConformers() == 0
    assert not _stereo(mol)
  else:
    with pytest.raises(rdkit_utils.MolFromMmcifError):
      rdkit_utils.mol_from_ccd_cif(block)
