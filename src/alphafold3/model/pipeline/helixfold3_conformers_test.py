"""Helix's cached reference frame must survive feature preparation unchanged."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
from alphafold3.constants import helixfold3_conformers, residue_names
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features


@pytest.mark.parametrize('reverse', [False, True])
def test_helix_reference_frames_preserve_names_masks_and_modified_residues(reverse):
  conformers = helixfold3_conformers.as_conformers()
  # Include a custom one-token residue reading UNK, an atomised SEP reading
  # SER, and padding. None may receive a standard residue's reference frame.
  codes = list(conformers) + ['UNK', 'SER', 'SER', 'ALA']
  width, size = 25, len(codes)
  names = np.full((size, width), '', dtype='U4')
  expected = np.arange(size * width * 3, dtype=np.float32).reshape(size, width, 3)
  mask = np.zeros((size, width), bool)
  for i, code in enumerate(codes):
    atom_names, coords = conformers[code]
    order = np.arange(len(atom_names))[::-1] if reverse else np.arange(len(atom_names))
    names[i, :len(order)] = np.asarray(atom_names)[order]
    mask[i, :len(order)] = True
    if i < len(conformers):
      expected[i, :len(order)] = coords[order]
  mask[-1] = False
  chars = np.zeros((size, width, 4), np.int32)
  for index, name in np.ndenumerate(names):
    chars[index][:len(name)] = [ord(c) - 32 for c in name]
  original = np.arange(size * width * 3, dtype=np.float32).reshape(size, width, 3)
  residue = np.arange(size)
  residue[-2] = residue[-3]
  layout = SimpleNamespace(res_name=np.repeat(np.asarray(codes)[:, None], width, axis=1))
  layout.res_name[-4] = 'CUSTOM'
  layout.res_name[-3:-1] = 'SEP'
  batch = dict(ref_pos=original.copy(), ref_mask=mask, ref_atom_name_chars=chars,
               aatype=np.array([residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP.index(c) for c in codes]),
               asym_id=np.ones(size), residue_index=residue, token_atoms_layout=layout)
  # Isolate this convention but obtain its switch from the actual registry.
  spec = copy.copy(model_registry.get('helixfold3'))
  spec.featurise = {'helixfold3_conformers': spec.featurise['helixfold3_conformers']}
  model_features.apply(batch, spec)
  np.testing.assert_array_equal(batch['ref_pos'], expected)
  assert batch['ref_pos'].dtype == original.dtype
  # This is the vendor's raw ILE CB frame, not merely its internal distances.
  ile_names, ile = conformers['ILE']
  np.testing.assert_array_equal(ile[ile_names.index('CB')],
                               np.array([-0.201095074, -0.745923519, -0.570948541], np.float32))
