"""BioEmu2 input features and physicality on public matrix fixtures."""

import json
import os
from pathlib import Path
import subprocess

from alphafold3.constants import decoded_ccd
from alphafold3.model.pipeline import bioemu2_features as features
from alphafold3.model.pipeline import bioemu2_physicality as physicality
from alphafold3.model.pipeline import bioemu2_steering as steering
from biotite.structure.io.pdbx import CIFFile
from dev.atomworks_matrix import cases
from dev.atomworks_matrix.check_jax import load, xyz
import numpy as np
import pytest


def _inputs(root, name):
  job = load(root, 'bioemu2', name)
  ccd = decoded_ccd.get_ccd(user_ccd=job.user_ccd)
  _, keys, topo = features.featurise(job, ccd, return_topology=True)
  sites = CIFFile.read(root / f'{name}.cif').block['atom_site']
  ids = zip(sites['label_asym_id'].as_array(str), sites['auth_seq_id'].as_array(int),
            sites['label_atom_id'].as_array(str), strict=True)
  lookup = dict(zip(ids, xyz(sites), strict=True))
  coords = np.asarray([lookup[k] for k in keys], dtype=np.float32)[None]
  where = {key: i for i, key in enumerate(keys)}
  declared = [(where[a], where[b]) for a, b in job.covalent_bond_pairs]
  return job, ccd, topo, where, coords, declared


@pytest.mark.parametrize('name', ['bare', 'context', 'numbered_linear_protein', 'linear_protein_dimer'])
def test_peptide_continuity(root, name):
  cropped = name in ('bare', 'context')
  _, ccd, topo, where, coords, declared = _inputs(root / 'crops' if cropped else root, name)
  bonds = steering.Graph(topo, ccd).bonds
  peptides = {tuple(sorted((a, b))) for a, b in declared
              if {topo['names'][a], topo['names'][b]} == {'C', 'N'}}
  assert len(peptides) == (27 if cropped else 19 if name == 'numbered_linear_protein' else 38)
  assert peptides <= set(bonds)
  if cropped:
    for left, right in ((5, 10), (13, 17)):
      assert (where['A', left, 'C'], where['A', right, 'N']) not in bonds
  _, _, stats = physicality.check(topo, bonds, ccd, coords, declared=declared)
  assert stats['bad_bonds_backbone'].item() == 0
  assert stats['bonds_mismatch'].item() == 0

  # A real peptide deleted from the graph must still be diagnosed.
  _, _, damaged = physicality.check(topo, sorted(set(bonds) - {min(peptides)}), ccd, coords)
  assert damaged['bonds_mismatch'].item() == 1


@pytest.mark.parametrize('name', ['6lyz', 'crambin', 'gapped_crambin'])
def test_declared_disulfides_against_stock(root, name, tmp_path):
  python = os.environ.get('BIOEMU2_PYTHON')
  if not python:
    pytest.skip('Set BIOEMU2_PYTHON to the stock BioEmu2 interpreter')
  job, ccd, topo, _, coords, declared = _inputs(root, name)
  bonds = steering.Graph(topo, ccd).bonds
  data = json.loads(job.to_json())
  # The stock System already infers the standard peptide links.
  data['bondedAtomPairs'] = [pair for pair in data['bondedAtomPairs']
                             if pair[0][2] == pair[1][2] == 'SG']
  assert len(data['bondedAtomPairs']) == (4 if name == '6lyz' else 3)
  case, frames, reference = (tmp_path / f for f in ('case.json', 'frames.npy', 'reference.npz'))
  case.write_text(json.dumps(data))
  np.save(frames, coords)
  runner = Path(__file__).parents[1] / 'oracles' / 'bioemu2_physicality_runner.py'
  subprocess.run([python, runner, case, frames, reference], check=True,
                 env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
  with np.load(reference) as stock:
    for mode in physicality.THRESHOLDS:
      ok, reasons, stats = physicality.check(topo, bonds, ccd, coords, mode, declared)
      np.testing.assert_array_equal(ok, stock[f'{mode}.passed'])
      np.testing.assert_array_equal([r or '' for r in reasons], stock[f'{mode}.reasons'])
      for key, values in stats.items():
        np.testing.assert_array_equal(values, stock[f'stat.{key}'], err_msg=key)


@pytest.mark.parametrize('name', ['2w3o_msa', '2w3o_single_sequence'])
def test_equivalent_calcium_copies(root, name):
  """Three calcium ions share a single entity in the original BioEmu2 System."""
  job = load(root, 'bioemu2', name)
  ccd = decoded_ccd.get_ccd(user_ccd=job.user_ccd)
  f, keys = features.featurise(job, ccd)
  ions = [keys.index((chain, 1, 'CA')) for chain in ('E', 'F', 'I')]
  tokens = f['token_idx_at_atom'][ions]
  np.testing.assert_array_equal(f['element'][ions], [20, 20, 20])
  np.testing.assert_array_equal(f['charge'][ions], [2, 2, 2])
  assert len(set(f['entity_id'][tokens])) == 1
  np.testing.assert_array_equal(f['sym_id'][tokens], [0, 1, 2])


def _stock_job(job):
  """Build the stock System input independently of the port's bond projection."""
  data = json.loads(job.to_json())
  aliases = dict(job.residue_type_aliases)
  polymers = {}
  for entry in data['sequences']:
    (kind, chain), = entry.items()
    if kind == 'ligand':
      chain['ccdCodes'] = [aliases.get(code, code) for code in chain['ccdCodes']]
      continue
    ends = ('C', 'N') if kind == 'protein' else ("O3'", 'P')
    modified = {m.get('basePosition', m.get('ptmPosition')) for m in chain.get('modifications', [])}
    for cid in chain['id'] if isinstance(chain['id'], list) else [chain['id']]:
      polymers[cid] = (ends, modified)
  pairs = data['bondedAtomPairs'] or []
  kinds = data.pop('bondedAtomTypes', ['covale'] * len(pairs))
  orders = data.pop('bondedAtomOrders', ['?'] * len(pairs))
  extra = []
  for pair, kind, order in zip(pairs, kinds, orders, strict=True):
    if kind == 'metalc':  # Neither System nor the port adds a covalent metal restraint.
      continue
    assert kind == 'covale'
    a, b = sorted(pair)
    if a[0] == b[0] and a[0] in polymers and order == 'sing':
      ends, modified = polymers[a[0]]
      if (a[1] + 1 == b[1] and (a[2], b[2]) == ends
          and {a[1], b[1]}.isdisjoint(modified)):
        continue
    extra.append(pair)
  data['bondedAtomPairs'] = extra
  return data


def _stage_components(root, job, target):
  """Supply the fixture's multi-atom references and the snapshot's ion entries."""
  target.mkdir()
  aliases = dict(job.residue_type_aliases)
  # A standalone amino acid ligand can use a catalog code directly, with
  # no userCCD record. Keep stock's cache entirely local for those as well.
  required = {aliases.get(code, code) for chain in job.ligands for code in chain.ccd_ids or ()}
  if job.user_ccd:
    references = CIFFile.deserialize(job.user_ccd)
    for alias, block in references.items():
      code = aliases.get(alias, alias)
      required.add(code)
      if code.startswith('L:') or block['chem_comp_atom'].row_count == 1:
        continue
      if code != alias:
        if code in references:
          continue
        # System requires the public code. Keep the fixture's precise reference
        # coordinates, including 6WTF's Fe-S cluster, under that code.
        for category, column in (('chem_comp', 'id'), ('chem_comp_atom', 'comp_id'),
                                 ('chem_comp_bond', 'comp_id')):
          if category in block:
            block[category][column] = [code] * block[category].row_count
      CIFFile({code: block}).write(target / f'{code}.cif')
  for code in required:
    path = target / f'{code}.cif'
    if not path.exists() and not code.startswith('L:'):
      path.write_bytes((root / 'ccd' / code[0] / code / path.name).read_bytes())


_UNSUPPORTED_CCD = {'1arx_custom_hem_single_sequence', 'modified_1a1e', 'split_2w3o_phosphates'}
_GAPS = {'3wbm', '4kpy', '4ndz', '5w40', '6mtg', '6wtf', 'bare', 'context'}
_ACCEPTED = [name for name in cases.CASES if not cases.refusal('bioemu2', name)]


@pytest.mark.parametrize('name', [*_ACCEPTED, 'bare', 'context'])
def test_stock_features(root, name, tmp_path):
  """Compare every input tensor. Stock has no discontinuous crop numbering."""
  python = os.environ.get('BIOEMU2_PYTHON')
  if not python:
    pytest.skip('Set BIOEMU2_PYTHON to the stock BioEmu2 interpreter')
  job = load(root / 'crops' if name in ('bare', 'context') else root, 'bioemu2', name)
  data = _stock_job(job)
  case = tmp_path / 'job.json'
  case.write_text(json.dumps(data))
  _stage_components(root, job, tmp_path / 'ccd')
  runner = Path(__file__).parents[1] / 'oracles' / 'bioemu2_upstream_runner.py'
  env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'BIOEMU2_MODE': 'structure',
         'BIOEMU2_CCD_CACHE': str(tmp_path / 'ccd'), 'BIOEMU2_TEMPLATE_CACHE': str(tmp_path / 'cache')}
  env.pop('BIOEMU2_CONTACTS', None)
  result = subprocess.run([python, runner, 'featurise', 'bioemu2', case, tmp_path],
                          text=True, capture_output=True, env=env, check=False)
  if name in _UNSUPPORTED_CCD:
    assert result.returncode and 'CCD code L:0 not found in CCD database' in result.stderr, result.stderr
    return
  assert result.returncode == 0, result.stderr
  ours, keys = features.featurise(job, decoded_ccd.get_ccd(user_ccd=job.user_ccd))
  assert len(ours) == 30
  with np.load(tmp_path / 'feats.npz') as stock:
    for key, values in ours.items():
      reference = stock[key]
      if name in _GAPS and key == 'residue_index':
        # Verify both representations explicitly. Stock indices identify dense
        # residues. Only the model's within-chain offset includes omitted sites.
        np.testing.assert_array_equal(reference, stock['ref_space_uid'][stock['token_center_atom_index']])
        origins, positions = {}, []
        for i, atom in enumerate(stock['token_center_atom_index']):
          cid, rid, _ = keys[atom]
          position = job.model_residue_id(cid, rid)
          positions.append(position + origins.setdefault(cid, int(reference[i]) - position))
        assert np.any(reference != positions)
        np.testing.assert_array_equal(values, positions)
      else:
        np.testing.assert_allclose(values, reference, atol=1e-6, rtol=0, equal_nan=False, err_msg=key)
