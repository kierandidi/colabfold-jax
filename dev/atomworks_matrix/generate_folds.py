"""Generate candidate CIFs explicitly, outside the regression tests."""
import argparse
import functools
import json
import os
from pathlib import Path

from dev.atomworks_matrix import cases, replay
from dev.atomworks_matrix.check_jax import MODELS, load


def generate(model, sources, output):
  import jax
  from absl import flags
  from alphafold3.inference import make_model_runner, predict_structure, write_outputs

  if not flags.FLAGS.is_parsed():
    flags.FLAGS(['generate_folds'], known_only=True)
  weights = Path(os.environ['FOLD_MATRIX_WEIGHTS']).resolve(strict=True)
  runner = make_model_runner(model, device=jax.devices('gpu')[0], model_dir=weights,
                             download_weights=False)

  @functools.cache
  def predict(name):
    folder = output / name
    folder.mkdir(parents=True, exist_ok=False)
    job = load(sources, model, name, prepared_path=folder / 'prepared.cif')
    results = predict_structure(job, runner)
    write_outputs(results, folder, name, model_name=runner.model_name, save_full_outputs=False)
    summary = json.loads((folder / f'{name}_summary_confidences.json').read_text())
    if model == 'bioemu2':
      assert summary.get('overall_plddt') is None
      assert (folder / f'{name}_physicality.json').is_file()
    else:
      assert 0 <= summary['overall_plddt'] <= 1
    path = (folder / f'{name}_model.cif').resolve(strict=True)
    replay.save(sources / f'{name}.cif', path, engine='jax', model=model)
    return path

  return predict


def main():
  model = os.environ['FOLD_MATRIX_MODEL']
  if model not in MODELS:
    raise ValueError(f'Unknown model {model}')
  sources = Path(os.environ['ATOMWORKS_CASES'])
  names = [n for n in cases.CASES if not cases.refusal(model, n)]
  if os.environ.get('FOLD_MATRIX_CROPS') == '1':
    sources = sources / 'crops'
    names = ['context', 'bare']
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--cases', nargs='+', choices=names, default=names)
  selected = parser.parse_args().cases
  output = Path(os.environ['FOLD_MATRIX_OUTPUT'])
  predict = generate(model, sources, output)
  for name in selected:
    print(predict(name), flush=True)


if __name__ == '__main__':
  main()
