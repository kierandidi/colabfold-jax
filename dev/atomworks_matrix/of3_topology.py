"""Run OpenFold3's unmodified tokenization and bond primitives on annotated graphs."""

import sys
from pathlib import Path

import biotite.structure as struc
import numpy as np
import openfold3
from openfold3.core.data.primitives.featurization.structure import create_token_bonds
from openfold3.core.data.primitives.featurization.template import create_template_feature_precursor_of3
from openfold3.core.data.primitives.structure import cleanup, template, tokenization
from openfold3.core.data.primitives.structure.component import BiotiteCCDWrapper
from openfold3.core.data.resources.residues import MoleculeType, get_with_unknown_3_to_idx


def coordinate_templates(path, atoms, count):
  """Map the supplied coordinate targets through the original template code."""
  slices = {}
  for cif in path.parent.glob(f'{path.stem}.*.cif'):
    chain = cif.stem.split('.')[-1]
    query = atoms[atoms.chain_id == chain]
    target = template.parse_template_structure(
        None, None, f'target_{chain}', 'cif', BiotiteCCDWrapper(), cif_path=cif)
    # The matrix's coordinate targets use sequential template labels. The
    # matching query residues retain their authored numbers, including gaps.
    residues = query.res_id[struc.get_residue_starts(query)]
    mapping = np.stack([residues, np.arange(1, len(residues) + 1)], axis=1)
    entry = template.TemplateCacheEntry(index=0, release_date='', idx_map=mapping)
    slices[chain] = []
    template.map_token_pos_to_template_residues(slices[chain], entry, query, target)
    assert len(slices[chain]) == 1
  if not slices:
    return {}
  features = create_template_feature_precursor_of3(
      template.TemplateSliceCollection(slices), 4, count)
  return dict(template_types=get_with_unknown_3_to_idx(features.res_names),
              frames=features.frame_atom_coords, beta=features.pseudo_beta_atom_coords)


def process(path):
  with np.load(path) as data:
    atoms = struc.AtomArray(len(data['atom_name']))
    for key in ('chain_id', 'atom_name', 'res_name', 'res_id', 'element'):
      atoms.set_annotation(key, data[key])
    atoms.set_annotation('molecule_type_id', np.array([MoleculeType[x] for x in data['kind']]))
    atoms.bonds = struc.BondList(len(atoms), data['bonds'])

  # Keep the entire authored covalent topology, including disulfides. The
  # training-time distance and polymer filters would change the graph.
  atoms = cleanup.prefilter_bonds(
      atoms, remove_inter_chain_dative=True, remove_inter_chain_poly_links=False,
      remove_intra_chain_poly_links=False, remove_longer_than=None)
  atoms = cleanup.remove_std_residue_terminal_atoms(atoms)
  tokenization.tokenize_atom_array(atoms)
  tokens, starts = np.unique(atoms.token_id, return_index=True)
  bonds = create_token_bonds(atoms, tokens).numpy()
  np.savez(path.with_suffix('.native.npz'), chain_id=atoms.chain_id,
           res_id=atoms.res_id, atom_name=atoms.atom_name, token=atoms.token_id,
           restype=get_with_unknown_3_to_idx(atoms.res_name[starts]), bonds=bonds,
           **coordinate_templates(path, atoms, len(tokens)))


if __name__ == '__main__':
  source, inputs = map(Path, sys.argv[1:])
  if Path(openfold3.__file__).resolve().parents[1] != source.resolve():
    raise RuntimeError(f'Unexpected OpenFold3 import from {openfold3.__file__}')
  for item in sorted(inputs.glob('*.input.npz')):
    process(item)
