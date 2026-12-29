"""Generate Biohub ESMFold2.1 or ESMFold2.1-Fast references for offline replay.

Use the stack interpreter for export and the original esm 3.5.1 checkout
for features and fold. See ESMFOLD2_NATIVE.md.
"""

import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

from dev.atomworks_matrix.esmfold2_native import (
    CUSTOM, NAMES, export, prediction_paths, read_export, save_features, write_prediction)

CHECKPOINTS = {
    'esmfold2_1': ('ESMFold2.1', '3d5aa4942daeadab5a45d5485193e59848a62100'),
    'esmfold2_1_fast': ('ESMFold2.1-Fast', '73e24c78cc3e437bb9b151a80abd375f24030c60'),
}

# Biohub performs num_loops + 1 trunk passes. Native sampling steps
# count noise levels before clipping, including the first high-sigma levels.
SCHEDULES = {
    'jax': (20, 200, .3, 0.),
    'cuda': (3, 200, .3, .1),
    'stock': (20, 200, .3, .1),
}


@lru_cache(maxsize=1)
def load_model(model):
  from esm.models.esmfold2 import EsmFold2Model
  from huggingface_hub.constants import HF_HUB_CACHE

  repo, revision = CHECKPOINTS[model]
  checkpoint = Path(HF_HUB_CACHE) / f'models--biohub--{repo}' / 'snapshots' / revision
  config = json.loads((checkpoint / 'config.json').read_text())
  if (not config.get('esmc_config') or config['structure_head']['inference_num_steps'] != 68
      or config['msa_encoder']['enabled'] != (model == 'esmfold2_1')):
    raise ValueError(f'Unexpected checkpoint configuration for {model}')
  print('Loading', checkpoint, flush=True)
  m = EsmFold2Model.from_pretrained(
      checkpoint, esmc_precision='fp32', device='cpu', local_files_only=True).eval()
  if m.esmc is None:
    raise RuntimeError('Expected the bundled ESM-C tower')
  print('Loaded', model, flush=True)
  return m


def native(folder, name, model, schedule):
  import esm
  import torch
  from dev.oracles import esmfold2_upstream_runner as runner
  from esm.models.esmfold2.processor import _lm_dropout_context, _seed_context

  if esm.__version__ != '3.5.1':
    raise RuntimeError('ESMFold2.1 references require Biohub esm 3.5.1')
  record, input_sha = read_export(folder, name, model)
  if schedule:
    if name == '4ndz':
      raise ValueError('Biohub removes eight source atoms from 4ndz')
    dest = folder if schedule == 'jax' else folder.parent / schedule / name
    dest.mkdir(parents=True, exist_ok=True)
    cif, metadata = prediction_paths(dest, name)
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
  m = load_model(model)
  loops, steps, dropout, mask_rate = SCHEDULES[schedule]
  options = dict(num_loops=loops, num_sampling_steps=steps, num_diffusion_samples=1,
                 msa_max_depth=1024, msa_column_mask_rate=mask_rate, max_inference_sigma=256.)
  print(name, schedule, options, flush=True)
  with torch.no_grad(), _seed_context(1), _lm_dropout_context(m, dropout):
    y = m(**f, **options)
  xyz = y['sample_atom_coords'][0].float().cpu().numpy()
  mask = f['atom_attention_mask'][0].numpy().astype(bool)
  with cif.open('x') as fp:
    write_prediction(fp, fields, record['author_ids'], xyz[mask])
  repo, revision = CHECKPOINTS[model]
  run = dict(
      model=model, case=name, seed=1, schedule=schedule, trunk_passes=loops + 1,
      lm_dropout=dropout, sample_index=0, **options,
      checkpoint=f'biohub/{repo}', revision=revision, tower='bundled',
      tower_precision='fp32', esm=esm.__version__, torch=torch.__version__, device=m.device.type,
      input_sha256=input_sha,
      prediction_sha256=hashlib.sha256(cif.read_bytes()).hexdigest())
  with metadata.open('x') as fp:
    fp.write(json.dumps(run, indent=2) + '\n')
  print('Saved', name, flush=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('action', choices=('export', 'features', 'fold'))
  parser.add_argument('output', type=Path)
  parser.add_argument('--model', choices=CHECKPOINTS, required=True)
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
      schedule = (args.schedule or 'jax') if args.action == 'fold' else None
      native(folder, name, args.model, schedule)


if __name__ == '__main__':
  main()
