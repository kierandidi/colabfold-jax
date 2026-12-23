"""Shared, local-only fixture directory for explicit matrix invocations."""

import os
from pathlib import Path

import pytest
from dev.atomworks_matrix import cases


@pytest.fixture(scope='session')
def root():
  directory = Path(os.environ['ATOMWORKS_CASES'])
  missing = [name for name in cases.CASES if not (directory / f'{name}.cif').is_file()]
  assert not missing, f'Run build.py first. Missing {missing}'
  return directory


@pytest.fixture(scope='session')
def saved_root():
  """A partial archive only needs the fixtures selected for replay."""
  return Path(os.environ['ATOMWORKS_CASES'])
