"""Score precomputed CIFs. Missing outputs fail without starting inference."""

import os
from pathlib import Path

import pytest
from dev.atomworks_matrix import cases, cif_paths, quality, replay
from dev.atomworks_matrix.check_jax import MODELS

MODEL = os.environ['FOLD_MATRIX_MODEL']
if MODEL not in MODELS:
  raise pytest.UsageError(f'Expected one of {MODELS}, got {MODEL!r}')
CROPS = os.environ.get('FOLD_MATRIX_CROPS') == '1'
NAMES = ['context', 'bare'] if CROPS else [n for n in cases.CASES if not cases.refusal(MODEL, n)]


@pytest.fixture(scope='module')
def sources(saved_root):
  return saved_root / 'crops' if CROPS else saved_root


@pytest.fixture(scope='module')
def prediction(sources):
  output = Path(os.environ['FOLD_MATRIX_OUTPUT'])

  def recorded(name):
    return replay.load(
        cif_paths.find(sources, name), output, engine='jax', model=MODEL,
        allow_unverified=os.environ.get('FOLD_MATRIX_ALLOW_UNVERIFIED') == '1')

  return recorded


@pytest.mark.parametrize('name', NAMES)
def test_prediction(sources, prediction, name, record_property):
  path = prediction(name)
  quality.assess(cif_paths.find(sources, name), path, MODEL, record_property)
  if name == '1arx_custom_hem':
    quality.compare_heme(cif_paths.find(sources, '1arx'), prediction('1arx'), path)
