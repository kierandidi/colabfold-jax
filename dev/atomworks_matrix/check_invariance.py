"""Check that reordering CIF link and template rows preserves consumed features."""

from collections import Counter

import numpy as np
import pytest
from biotite.structure.io.pdbx import CIFCategory, CIFFile
from dev.atomworks_matrix import cases
from dev.atomworks_matrix.check_jax import MODELS, load, make_batch


def bond_rows(batch, prefix):
  """Pair the token and atom gathers before comparing their unordered rows."""
  for family in ('polymer_ligand', 'ligand_ligand'):
    key = f'{prefix}tokens_to_{family}_bonds:gather_'
    if key + 'idxs' not in batch:
      continue
    idxs, mask = batch.pop(key + 'idxs'), batch.pop(key + 'mask')
    # Some models reuse inactive gather slots. Match token_bond_matrix:
    # both endpoints must be present. Keep both masks and row multiplicity.
    active = mask.all(axis=1)
    parts = [np.where(active[:, None], idxs, 0), mask]
    if family == 'polymer_ligand':
      atom = f'{prefix}token_atoms_to_polymer_ligand_bonds:gather_'
      parts.extend([batch.pop(atom + 'idxs'), batch.pop(atom + 'mask')])
    else:
      order = batch.pop(prefix + 'ligand_ligand_bond_order')
      parts.append(np.where(active, order, 0))
    yield key, Counter(map(tuple, np.column_stack(parts)))


def numeric_features(batch):
  arrays = {k: v for k, v in batch.items() if getattr(v, 'dtype', None) is not None
            and v.dtype.kind in 'biuf'}
  bonds = dict(bond_rows(arrays, ''))
  bonds.update(bond_rows(arrays, 'struct/'))
  return arrays, bonds


@pytest.mark.parametrize('model,name', [
    (m, n) for m in MODELS for n in ('modified_1a1e', 'hydrated_retinal', 'cropped_2w3o',
                                      'mse_template', '4kpy')
    if not cases.refusal(m, n)
    # RF3 refuses hydrated_retinal (unresolved C15 valence in rf3_link_chemistry)
    # and assigns multi-metal bridges like 4kpy A:478 by AtomWorks 3.0.4's
    # last-declared-bond rule (checked directly below).
    and not (m == 'rosettafold3' and n in ('hydrated_retinal', '4kpy'))
])
def test_link_order(root, tmp_path, model, name):
  data = CIFFile.read(root / f'{name}.cif')
  for key in list(data.block):
    if key == 'struct_conn' or key.startswith('condition_'):
      data.block[key] = CIFCategory({
          field: col.as_array(str)[::-1] for field, col in data.block[key].items()})
  data.write(tmp_path / f'{name}.cif')
  left, right = (numeric_features(make_batch(load(folder, model, name), model))
                 for folder in (root, tmp_path))
  assert left[0].keys() == right[0].keys()
  for key, values in left[0].items():
    np.testing.assert_array_equal(values, right[0][key], strict=True, err_msg=key)
  assert left[1] == right[1]


def test_inactive_slots_do_not_hide_changed_bonds():
  key = 'tokens_to_ligand_ligand_bonds:gather_'

  def rows(last_index, orders, active):
    return dict(bond_rows({
        key + 'idxs': np.array([[1, 2], [3, 4], [5, last_index]]),
        key + 'mask': np.array([[1, 1], [1, 1], [active, active]], bool),
        'ligand_ligand_bond_order': np.array(orders),
    }, ''))

  reference = rows(6, [1, 2, 0], False)
  assert reference == rows(9, [1, 2, 5], False)
  assert reference != rows(6, [2, 1, 0], False)
  assert reference != rows(6, [1, 2, 0], True)
  assert rows(6, [1, 2, 1], True) != rows(9, [1, 2, 1], True)


def test_rf3_unit_at_shared_metal_site(root):
  # A478 contacts both manganese ions. In the deposited assembly AtomWorks
  # assigns it to K, with A546. A660 belongs to the other ion (J).
  model = 'rosettafold3'
  batch = make_batch(load(root, model, '4kpy'), model)
  layout = batch['token_atoms_layout'].item()

  def unit(chain, residue):
    selected = (layout.chain_id[:, 0] == chain) & (layout.res_id[:, 0] == residue)
    value, = np.unique(batch['asym_id'][selected])
    return value

  assert unit('A', 478) == unit('A', 546) == unit('K', 1)
  assert unit('A', 660) == unit('J', 1) != unit('K', 1)


@pytest.mark.parametrize('name, expected', [
    ('1y26', {11: ('F', 3), 12: ('C', 2)}),
    ('2w3o', {61: ('F', 3), 63: ('E', 2)}),
    ('3wrh', {85: ('D', 3), 94: ('D', 3), 95: ('D', 3), 97: ('D', 3), 358: ('C', 2)}),
    ('4kpy', {478: ('K', 3), 546: ('K', 3), 660: ('J', 2), 685: ('O', 4)}),
])
def test_rf3_unit_copy_numbers(root, name, expected):
  # Foundry aad357b with AtomWorks 2.2.1, supplied coordination bonds.
  # get_within_entity_idx sorts the final unit IDs. Our indices start at 1.
  batch = make_batch(load(root, 'rosettafold3', name), 'rosettafold3')
  layout = batch['token_atoms_layout'].item()
  chain = layout.chain_id[:, 0]
  for residue, (ligand, copy) in expected.items():
    selected = (chain == 'A') & (layout.res_id[:, 0] == residue)
    assert selected.any()
    unit, = np.unique(batch['asym_id'][chain == ligand])
    assert np.all(batch['asym_id'][selected] == unit)
    assert np.all(batch['sym_id'][selected] == copy)
  if name == '2w3o':
    # E and F have generated component aliases. I remains a CCD calcium.
    ions = np.isin(chain, ['E', 'F', 'I'])
    assert len(np.unique(batch['entity_id'][ions])) == 1
    np.testing.assert_array_equal(batch['sym_id'][ions], [1, 2, 3])
