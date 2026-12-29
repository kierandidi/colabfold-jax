"""Offline CPU references for the 300M and 600M ESMFold2 releases from FastPLMs.

Use the stack interpreter for export and a source checkout of FastPLMs on
PYTHONPATH for features and fold. See ESMFOLD2_FASTPLMS.md.
"""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path

from dev.atomworks_matrix import esmfold2_native as shared

CHECKPOINTS = {
    'esmfold2_lm300m': ('ESMFold2-300', 'b76d9e3063571de5d43825f26f07bd4da2e906f8'),
    'esmfold2_lm600m': ('ESMFold2-600', '38fa0be7397a485afd4a752202447693098f3d50'),
}


def sample_options(model, schedule):
  # The experimental model iterates range(num_loops + 1). The JAX port
  # runs 20 passes and the checkpoint's 15-point schedule. The CUDA port
  # runs 4 passes and 200 schedule points. Compare one draw in each case.
  if schedule == 'jax':
    loops, steps = 19, 15
  elif schedule == 'cuda':
    loops, steps = 3, 200
  elif schedule == 'stock':
    # The public fold() wrapper overrides the checkpoint's forward defaults.
    defaults = inspect.signature(model.fold).parameters
    loops = defaults['num_loops'].default
    steps = defaults['num_sampling_steps'].default
    if (loops, steps, defaults['num_diffusion_samples'].default,
        defaults['max_inference_sigma'].default) != (3, 50, 1, 256.):
      raise ValueError('Unexpected FastPLMs fold() defaults')
  else:
    raise ValueError(schedule)
  return dict(num_loops=loops, num_sampling_steps=steps,
              num_diffusion_samples=1, max_inference_sigma=256.)


def native(folder, name, model, schedule):
  import torch
  from dev.oracles import esmfold2_upstream_runner as runner
  from fastplms.models.esmfold2 import seed_context

  record = json.loads((folder / 'input.json').read_text())
  if record['model'] != model or record['job']['modelSeeds'] != [1]:
    raise ValueError('Expected an export for the requested model with seed 1')
  repo, revision = CHECKPOINTS[model]
  checkpoint = Path(runner._HUB) / f'models--Synthyra--{repo}' / 'snapshots' / revision
  m = runner.load_fastplms(model, checkpoint, load_esmc=schedule is not None)
  if m.config.fastplms_checkpoint_repo_id != f'Synthyra/{repo}':
    raise ValueError('Checkpoint model differs from the requested model')
  if m.config.msa_conditioning or not m.config.disable_msa_features:
    raise ValueError('Expected a FastPLMs checkpoint without MSA conditioning')
  try:
    features, chains = runner._features(record['job'], model=model, seed=1)
  except ValueError as exc:
    if (schedule or name not in shared.CUSTOM
        or str(exc) != f'CCD component {shared.CUSTOM[name]} not found'):
      raise
    (folder / 'refusal.txt').write_text(str(exc))
    print(name, exc, flush=True)
    return
  msa_fields = {'msa', 'msa_attention_mask', 'deletion_mean', 'has_deletion', 'deletion_value'}
  if msa_fields & features.keys():
    raise ValueError('Unexpected MSA features from FastPLMs')
  fields = shared.save_features(folder / 'native.npz', features, chains, runner)
  print(name, len(fields['asym_id']), 'tokens,', len(fields['atom_token']), 'atoms', flush=True)
  if not schedule:
    return
  options = sample_options(m, schedule)
  print(name, schedule, options, flush=True)
  batch = {k: v.to(m.device) if torch.is_tensor(v) else v for k, v in features.items()}
  with torch.no_grad(), seed_context(1):
    y = m(**batch, **options)
  xyz = y['sample_atom_coords'][0].float().cpu().numpy()
  mask = features['atom_attention_mask'][0].numpy().astype(bool)
  # Keep controls separate from the JAX schedule and from one another.
  dest = folder if schedule == 'jax' else folder.parent / schedule / name
  dest.mkdir(parents=True, exist_ok=True)
  cif = dest / f'{name}_model.cif'
  shared.write_prediction(cif, fields, record['author_ids'], xyz[mask])
  run = dict(
      model=model, case=name, schedule=schedule, seed=1, sample_index=0,
      trunk_passes=options['num_loops'] + 1, **options,
      checkpoint=f'Synthyra/{repo}', revision=revision,
      tower=m.config.esmc_id, tower_revision=m._esmc_source_revision,
      tower_precision=m.esmc_precision_status.resolved,
      torch=torch.__version__, device=m.device.type,
      input_sha256=hashlib.sha256((folder / 'input.json').read_bytes()).hexdigest(),
      prediction_sha256=hashlib.sha256(cif.read_bytes()).hexdigest())
  (dest / 'reference.json').write_text(json.dumps(run, indent=2) + '\n')


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('action', choices=('export', 'features', 'fold'))
  parser.add_argument('output', type=Path)
  parser.add_argument('--model', choices=CHECKPOINTS, required=True)
  parser.add_argument('--cases', nargs='+', choices=shared.NAMES)
  parser.add_argument('--schedule', choices=('jax', 'cuda', 'stock'), action='append')
  args = parser.parse_args()
  if args.action == 'fold' and not args.cases:
    parser.error('Select the cases to fold explicitly with --cases')
  if args.schedule and args.action != 'fold':
    parser.error('Only fold accepts --schedule')
  for name in args.cases or shared.NAMES:
    folder = args.output / name
    if args.action == 'export':
      folder.mkdir(parents=True, exist_ok=False)
      shared.export(Path(os.environ['ATOMWORKS_CASES']), name, folder, args.model)
    elif args.action == 'features':
      native(folder, name, args.model, None)
    else:
      for schedule in args.schedule or ['jax']:
        native(folder, name, args.model, schedule)


if __name__ == '__main__':
  main()
