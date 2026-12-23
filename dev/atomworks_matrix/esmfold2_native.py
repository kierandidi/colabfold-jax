"""Run Biohub's ESMFold2 on the annotated fixtures, outside the JAX environment.

Use `export` with the stack interpreter, then `features` or `fold` with esm
3.4.1. See ESMFOLD2_NATIVE.md. The two interpreters share JSON and NumPy
arrays. No stack features or hidden states are supplied to the native model.
"""

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path

import numpy as np
from dev.atomworks_matrix import cases

MODELS = ('esmfold2', 'esmfold2_fast')
NAMES = [n for n in cases.CASES if not cases.refusal('esmfold2', n)]
# Biohub does not read userCCD. Synthesizing a different ligand from SMILES
# would change both atom identities and the reference conformer.
CUSTOM = {'1ivo': 'L:0', 'modified_1a1e': 'L:1'}
# Biohub 3.4.1 runs num_loops + 1 passes. Schedule points are counted
# before the sampler clips at sigma 256. Keep the original 20/200 control
# distinct from the public fold() defaults and each port's schedule.
# Values are num_loops, num_sampling_steps, LM dropout, MSA column masking.
SCHEDULES = {
    'parity': (20, 200, 0., 0.),
    'jax': (20, 200, .3, 0.),
    'cuda': (3, 200, .3, .1),
    'stock': (20, 200, .3, .1),
}
TOWER_REVISION = '17c95870d5a8f28aca5b01978d2a3a56af567dda'


def native_job(job):
  """Convert an accepted matrix job to a native request without target coordinates."""
  data = json.loads(job.to_json())
  # The CIF records the entire topology. In esm, the explicit covalent list
  # supplements the sequence. Retain links touching atomised modifications.
  polymer = {}
  modified = set()
  for entry in data['sequences']:
    (kind, chain), = entry.items()
    if kind == 'ligand':
      continue
    ids = chain['id']
    for cid in ids if isinstance(ids, list) else [ids]:
      polymer[cid] = kind
      for mod in chain.get('modifications', ()):
        modified.add((cid, mod.get('ptmPosition', mod.get('basePosition'))))

  def implicit(pair, order):
    (c, i, a), (d, j, b) = sorted(pair, key=lambda atom: atom[1])
    if (order != 'sing' or c != d or c not in polymer or j != i + 1
        or (c, i) in modified or (c, j) in modified):
      return False
    return (a, b) == (('C', 'N') if polymer[c] == 'protein' else ("O3'", 'P'))

  data['bondedAtomPairs'] = [pair for pair, order in zip(
      data['bondedAtomPairs'], data.pop('bondedAtomOrders'), strict=True)
      if not implicit(pair, order)]
  data.pop('userCCD', None)
  return data


def export(root, name, folder, model):
  from dev.atomworks_matrix.check_jax import load

  job = load(root, model, name)
  record = dict(job=native_job(job), author_ids=job.residue_numbering or {}, model=model)
  (folder / 'input.json').write_text(json.dumps(record))


def save_features(path, f, chains, runner):
  def array(k):
    return f[k][0].numpy()

  token = array('token_attention_mask').astype(bool)
  atom = array('atom_attention_mask').astype(bool)
  token_ids = array('atom_to_token')[atom]
  chain_ids = {c.asym_id: c.chain_id for c in chains}
  fields = {key: array(key)[token] for key in ('asym_id', 'entity_id', 'sym_id', 'residue_index')}
  fields.update({key: array(key)[atom] for key in ('ref_element', 'ref_charge', 'ref_pos')})
  fields.update(
      token_bonds=array('token_bonds')[token][:, token, 0],
      chain_id=np.array([chain_ids[i] for i in array('asym_id')[token_ids]]),
      atom_name=np.array(runner._atom_names(f))[atom],
      atom_token=token_ids)
  np.savez_compressed(path, **fields)
  return fields


def write_prediction(path, fields, author_ids, xyz):
  from biotite.structure.io.pdbx import CIFBlock, CIFCategory, CIFFile
  from rdkit import Chem

  if xyz.shape != (len(fields['atom_token']), 3) or not np.isfinite(xyz).all():
    raise ValueError('Invalid native prediction coordinates')
  positions = fields['residue_index'][fields['atom_token']]
  ids = [author_ids[c][i] if c in author_ids else i + 1
         for c, i in zip(fields['chain_id'], positions, strict=True)]
  elements = Chem.GetPeriodicTable()
  # The replay scorer consumes this atom_site subset. Restore the original
  # residue identifiers without importing any of the source coordinates.
  sites = CIFCategory(dict(
      label_asym_id=fields['chain_id'], label_atom_id=fields['atom_name'],
      auth_seq_id=ids,
      type_symbol=[elements.GetElementSymbol(int(v)) for v in fields['ref_element']],
      Cartn_x=xyz[:, 0], Cartn_y=xyz[:, 1], Cartn_z=xyz[:, 2]))
  CIFFile({'native': CIFBlock({'atom_site': sites})}).write(path)


def prediction_paths(folder, name):
  cif = folder / f'{name}_model.cif'
  info = folder / 'reference.json'
  for path in cif, info:
    if path.exists():
      raise FileExistsError(f'Reference already exists: {path}')
  return cif, info


def read_export(folder, name, model):
  raw = (folder / 'input.json').read_bytes()
  record = json.loads(raw)
  if (record['model'] != model or record['job']['name'] != name
      or record['job']['modelSeeds'] != [1]):
    raise ValueError('Expected a matching model, case and seed 1 in the export')
  return record, hashlib.sha256(raw).hexdigest()


def native(folder, name, model, schedule):
  if schedule:
    cif, info = prediction_paths(folder, name)
  record, input_sha = read_export(folder, name, model)
  if metadata.version('esm') != '3.4.1':
    raise RuntimeError('Reference features require Biohub esm 3.4.1')
  import torch
  from dev.oracles import esmfold2_upstream_runner as runner
  from esm.models.esmfold2.processor import _seed_context

  try:
    f, chains = runner._features(record['job'], model=model, seed=1)
  except ValueError as exc:
    if schedule or name not in CUSTOM or str(exc) != f'CCD component {CUSTOM[name]} not found':
      raise
    (folder / 'refusal.txt').write_text(str(exc))
    print(name, exc, flush=True)
    return
  fields = save_features(folder / 'native.npz', f, chains, runner)
  print(name, len(fields['asym_id']), 'tokens,', len(fields['atom_token']), 'atoms', flush=True)
  if not schedule:
    return

  from huggingface_hub.constants import HF_HUB_CACHE, HF_HUB_OFFLINE
  tower_ref = Path(HF_HUB_CACHE) / 'models--biohub--ESMC-6B/refs/main'
  if not HF_HUB_OFFLINE or tower_ref.read_text().strip() != TOWER_REVISION:
    raise ValueError('Sampling requires the pinned offline ESMC-6B cache')
  loops, steps, dropout, mask_rate = SCHEDULES[schedule]
  options = dict(num_loops=loops, num_sampling_steps=steps, num_diffusion_samples=1,
                 msa_max_depth=1024, msa_column_mask_rate=mask_rate, max_inference_sigma=256.)
  print(name, schedule, options, flush=True)
  m = runner._model(model)
  # Checkpoint dropout is forced during eval. fold(lm_dropout=0) leaves it
  # unchanged, so set it on the config explicitly, including for zero.
  m.config.lm_encoder.lm_dropout = dropout
  features = {k: v.to(m.device) if torch.is_tensor(v) else v for k, v in f.items()}
  with torch.no_grad(), _seed_context(1):
    y = m(**features, **options)
  xyz = y['sample_atom_coords'][0].float().cpu().numpy()
  mask = f['atom_attention_mask'][0].numpy().astype(bool)
  with cif.open('x') as fp:
    write_prediction(fp, fields, record['author_ids'], xyz[mask])
  checkpoint = Path(runner._REPO[model])
  run = dict(
      model=model, case=name, seed=1, schedule=schedule, trunk_passes=loops + 1,
      lm_dropout=dropout, sample_index=0, **options,
      checkpoint=checkpoint.parents[1].name.removeprefix('models--').replace('--', '/'),
      revision=checkpoint.name, tower=m.config.esmc_id, tower_revision=TOWER_REVISION,
      tower_precision=runner._tower_precision(), esm=metadata.version('esm'),
      torch=torch.__version__, device=m.device.type,
      input_sha256=input_sha,
      prediction_sha256=hashlib.sha256(cif.read_bytes()).hexdigest())
  with info.open('x') as fp:
    fp.write(json.dumps(run, indent=2) + '\n')


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('action', choices=('export', 'features', 'fold'))
  parser.add_argument('output', type=Path)
  parser.add_argument('--model', choices=MODELS, default=MODELS[0])
  parser.add_argument('--cases', nargs='+', choices=NAMES)
  parser.add_argument('--schedule', choices=SCHEDULES)
  args = parser.parse_args()
  if args.schedule and args.action != 'fold':
    parser.error('Only fold accepts --schedule')
  if args.action == 'fold' and not args.cases:
    parser.error('Select the cases to fold explicitly with --cases')
  for name in args.cases or NAMES:
    folder = args.output / name
    if args.action == 'export':
      folder.mkdir(parents=True, exist_ok=False)
      export(Path(os.environ['ATOMWORKS_CASES']), name, folder, args.model)
    else:
      schedule = (args.schedule or 'parity') if args.action == 'fold' else None
      native(folder, name, args.model, schedule)


if __name__ == '__main__':
  main()
