"""Materialize single-assembly, offline test inputs from the January 2026 snapshot."""

import argparse
import os
from itertools import pairwise
from pathlib import Path

import biotite.structure as struc
import numpy as np
from alphafold3.common import input_controls
from alphafold3.common.annotated_cif import explicit_bond_categories
from atomworks.enums import ChainType
from atomworks.io import CIFWriteConfig, atom_array_to_file, parse
from atomworks.io.config import ParseConfig
from atomworks.io.transforms.atom_array import (
  add_id_and_entity_annotations,
  add_iid_annotations,
)
from atomworks.io.utils.annotator import ensure_annotations
from atomworks.io.utils.atom_array_plus import concatenate_atom_array_plus
from atomworks.io.utils.ccd import atom_array_from_ccd_code
from atomworks.io.utils.chain import create_chain_id_generator
from atomworks.io.utils.io_utils import read_any
from biotite.structure.io.pdbx import CIFCategory, CIFFile

HARD = '6lyz 5ocm 6wtf 3wbm 4kpy 6mtg 7rxs 1ivo 5w40 3wrh 4ndz'.split()


def load(root, code, *, asym=False, **options):
  config = ParseConfig.from_preset(
      'rcsb', hydrogen_policy='remove', return_atom_array_plus=True,
      add_bond_types_from_struct_conn=('covale', 'disulf', 'metalc'), **options)
  path = root / 'refs/1a1e.cif' if code == '1a1e' else root / 'pdb' / code[1:3] / f'{code}.cif.gz'
  parsed = parse(path, config=config)
  atoms = parsed['asym_unit'][0] if asym else parsed['assemblies']['1'][0]
  ensure_annotations(atoms, 'is_polymer', 'is_protein', 'is_nucleic_acid')
  return atoms


def crystal(root, code):
  atoms = load(root, code)
  terminal = ((atoms.is_protein & (atoms.atom_name == 'OXT')) |
              (atoms.is_nucleic_acid & (atoms.atom_name == 'OP3')))
  # Keep unresolved ligand sites and their topology. Polymer gaps stay numbered.
  return atoms[~terminal & (~atoms.is_polymer | np.isfinite(atoms.coord).all(axis=1))]


def phosphates(atoms):
  """Split a PTM into its parent and an explicitly linked custom component."""
  atoms = atoms.copy()
  labels = create_chain_id_generator(unavailable_chain_ids=list(set(atoms.chain_id)))
  moved = np.zeros(len(atoms), bool)
  starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)
  for start, stop in pairwise(starts):
    parent = {'SEP': 'SER', 'PTR': 'TYR', 'TPO': 'THR'}.get(atoms.res_name[start])
    if parent:
      atoms.res_name[start:stop] = parent
      idx = np.flatnonzero(np.isin(atoms.atom_name[start:stop], ['P', 'O1P', 'O2P', 'O3P'])) + start
      assert len(idx) == 4
      moved[idx] = True
      atoms.chain_id[idx] = next(labels)
  assert moved.any()
  atoms.res_name[moved] = 'L:0'
  atoms.res_id[moved] = 1
  atoms.is_polymer[moved] = False
  atoms.is_protein[moved] = False
  atoms.chain_type[moved] = ChainType.NON_POLYMER
  atoms.chem_comp_type[moved] = 'NON-POLYMER'
  atoms.hetero[moved] = True
  atoms = atoms[np.argsort(moved, kind='stable')]
  atoms.set_annotation('transformation_id', np.full(len(atoms), '1'))
  return add_iid_annotations(add_id_and_entity_annotations(atoms), overwrite=True)


def restore_stereo(root, cif):
  """AtomWorks writes CCD coordinates without the atom stereochemistry column."""
  table = cif.block.get('chem_comp_atom')
  if table is None:
    return
  # Only unmodified CCD entries in these fixtures. Never infer R/S for aliases
  # or for the synthetic phosphate groups from their input coordinates.
  codes = set('NAP SA8 TMP CSD 7ZT NAG SCY COA CAM BDP GLC GNS NDG A3P IDR TPO SEP 5HC MSE'.split())
  components = table['comp_id'].as_array(str)
  if not codes.intersection(components):
    return
  names = table['atom_id'].as_array(str)
  labels = np.full(table.row_count, '?')
  for code in codes.intersection(components):
    ref = CIFFile.read(root / 'ccd' / code[0] / code / f'{code}.cif').block['chem_comp_atom']
    stereo = dict(zip(ref['atom_id'].as_array(str), ref['pdbx_stereo_config'].as_array(str),
                      strict=True))
    selected = components == code
    assert len(stereo) == selected.sum() and set(stereo) == set(names[selected])
    labels[selected] = [stereo[atom] for atom in names[selected]]
  table['pdbx_stereo_config'] = labels


def write(root, name, atoms, *, mask=None, internal=False, msa=False, hit=False, site_ids=None,
          controls=None):
  atoms = atoms.copy()
  if 'entity_id' in atoms.get_annotation_categories():
    atoms.del_annotation('entity_id')
  for chain in np.unique(atoms.chain_id):
    sel = atoms.chain_id == chain
    if not atoms.is_polymer[sel].any():
      atoms.res_id[sel] = struc.get_all_residue_positions(atoms[sel]) + 1
  extra = explicit_bond_categories(atoms)
  if controls is not None:
    extra[input_controls.CATEGORY] = input_controls.category(controls)
  if msa:
    extra['msa_paths_by_chain_id'] = {'A': f'{name[:4]}_A.a3m.gz'}
  if hit:
    extra['template_hits_by_chain_id'] = {'A': '5ocm.hits.a3m'}
  if internal:
    idx = np.flatnonzero(mask)
    extra['condition_CoordinateGroup_1_atom'] = {'idx0': idx, 'val': np.full(len(idx), 7)}
    # Saved targets deliberately disagree with atom_site. Never use side chains.
    xyz = (atoms.coord[idx] + 10).astype(float)
    kind = 'InternalCoordinate'
  else:
    # Keep explicit nan rows, including completely unconditioned structures.
    idx = np.arange(len(atoms))
    xyz = np.full((len(atoms), 3), np.nan)
    if mask is not None:
      xyz[mask] = atoms.coord[mask]
    kind = 'coordinate'
  extra[f'condition_{kind}_1_atom'] = {'idx0': idx, **{f'val{i}': xyz[:, i] for i in range(3)}}
  path = root / f'{name}.cif'
  config = CIFWriteConfig(id=name, author="AtomWorks matrix", include_entity_categories=True, date='?', time='?',
                          save_standard_annotations=False, extra_categories=extra)
  atom_array_to_file(atoms, path, config=config)
  cif = CIFFile.read(path)
  restore_stereo(root, cif)
  if site_ids is not None:
    cif.block['atom_site']['id'] = site_ids
  if name == 'linear_protein':
    # Passive metadata must survive input preparation without becoming templates.
    sites = cif.block['atom_site']
    first = sites['label_seq_id'].as_array(int) == 1
    names = sites['label_atom_id'].as_array(str)
    sites['condition_sequence_1_residue'] = np.where(first, '<M>', sites['label_comp_id'].as_array(str))
    sites['condition_index_1_residue'] = np.full(len(first), 'False')
    sites['condition_hotspot_1_atom'] = np.where(first, 'True', 'False')
    sites['condition_rasa-binned_1_atom'] = np.where(first, 3, 0)
    sites['condition_hbond_1_atom'] = np.select([first & (names == 'N'), first & (names == 'O')], [1, 2])
    sites['condition_index-group_1_token'] = np.full(len(first), 17)
    sites['condition_cath-label_1_residue'] = np.full(len(first), '2.60.40.x')
    for code, probability in [('ALA', .25), ('GLY', .75)]:
      sites[f'condition_sequence-probability-{code}_1_residue'] = np.where(first, probability, np.nan)
    cif.block['condition_distance_2_atom'] = CIFCategory({
        'idx0': [0, len(first) - 1], 'idx1': [len(first) - 1, 0], 'val0': [16.25, 16.25]})
  cif.write(path)
  print(name, len(atoms), flush=True)


def crop_controls(root, dimer):
  """Same 31 residues twice, with or without the omitted chain context."""
  folder = root / 'crops'
  folder.mkdir(exist_ok=True)
  first = dimer[dimer.chain_id == 'A']
  starts = struc.get_residue_starts(first)
  assert first.res_id[starts].tolist() == list(range(1, 21))
  indices = [1, 2, 3, 4, 9, 10, 11, 12, 16, 17, 18]
  context = dict(residues=first.res_name[starts].tolist(), indices=indices)
  keep = np.isin(dimer.res_id, first.res_id[starts[indices]])
  crop = dimer[keep | (dimer.chain_id == 'B')]
  write(folder, 'bare', crop)
  write(folder, 'context', crop, controls={'chains': {'A': {'proteinContext': context}}})


def build(root):
  for code in HARD + ['7psx', '1y26']:
    atoms = crystal(root, code)
    write(root, code, atoms)
    if code == '1y26':
      write(root, '1y26_msa', atoms, msa=True)

  heme = crystal(root, '1arx')
  renamed = heme.copy()
  renamed._custom_ccd_registry['L:0'] = atom_array_from_ccd_code('HEM')
  renamed.res_name[renamed.res_name == 'HEM'] = 'L:0'
  peptide = crystal(root, '2w3o')
  for name, atoms in [('1arx', heme), ('1arx_custom_hem', renamed), ('2w3o', peptide)]:
    write(root, name, atoms, mask=atoms.chain_id == 'A')
    write(root, name + '_single_sequence', atoms)
  write(root, '2w3o_msa', peptide, msa=True)
  write(root, 'split_2w3o_phosphates', phosphates(peptide))
  # Fixed 64-residue crop, retaining the gaps and both polymer chains.
  ranges = [(15, 18), (36, 39), (42, 56), (67, 83), (88, 90), (95, 107)]
  keep = np.isin(peptide.res_id, [i for lo, hi in ranges for i in range(lo, hi + 1)])
  indices = np.flatnonzero(((peptide.chain_id == 'A') & keep) | (peptide.chain_id == 'C'))
  crop = peptide[indices]
  write(root, 'cropped_2w3o', crop, mask=crop.is_protein, site_ids=indices)

  # The public fixture includes 47 rebuilt atoms absent from the deposition.
  ptr = load(root, '1a1e', asym=True, add_missing_atoms=True)
  ptr = ptr[(ptr.atom_name != 'OXT') & np.isfinite(ptr.coord).all(axis=1)]
  write(root, 'modified_1a1e', phosphates(ptr))
  retinal = load(root, '1c3w', asym=True, remove_waters=False)
  keep = (((retinal.chain_id == 'A') & np.isin(retinal.res_id, range(204, 211))) |
          (retinal.res_name == 'RET'))
  write(root, 'bonded_retinal', retinal[keep])
  keep[np.flatnonzero(struc.filter_solvent(retinal))[0]] = True
  write(root, 'hydrated_retinal', retinal[keep])

  for code, name in [('1crn', 'crambin'), ('1l2y', 'linear_protein'), ('1a8o', 'mse_template')]:
    atoms = load(root, code, add_missing_atoms=False, convert_mse_to_met=False,
                 remove_ccds=(), remove_waters=False, altloc='first')
    atoms = atoms[atoms.is_protein]
    if code == '1a8o':
      # Two assembly copies of the same deposited chain need distinct labels.
      for iid, label in zip(np.unique(atoms.chain_iid), 'BC', strict=True):
        atoms.chain_id[atoms.chain_iid == iid] = label
      write(root, name, atoms, mask=(atoms.atom_name != 'OXT') & np.isfinite(atoms.coord).all(axis=1))
      continue
    write(root, name, atoms)
    gapped = atoms.copy()
    gapped.res_id *= 3
    if code == '1crn':
      write(root, 'gapped_crambin', gapped)
      write(root, 'crambin_template', atoms, mask=np.ones(len(atoms), bool))
      write(root, 'internal_backbone', atoms,
            mask=np.isin(atoms.atom_name, ['N', 'CA', 'C', 'O']), internal=True)
    else:
      write(root, 'numbered_linear_protein', gapped)
      other = atoms.copy()
      other.chain_id[:] = 'B'
      other.coord += 30
      dimer = concatenate_atom_array_plus([atoms, other])
      write(root, 'linear_protein_dimer', dimer)
      crop_controls(root, dimer)

  # Reconstruct the aligned hit from the deposited sequence, including the
  # insertion and missing query positions, without a live database search.
  block = read_any(root / 'pdb/oc/5ocm.cif.gz').block
  seq = ''.join(block['entity_poly']['pdbx_seq_one_letter_code_can'].as_array(str)[0].split())
  hit = '-' + seq[4:80] + seq[80].lower() + seq[81:186] + '-' + seq[186:289] + '-----'
  (root / '5ocm.hits.a3m').write_text(
      '>5ocm_A/5-289 [subseq from] mol:protein length:291\n' + hit + '\n')
  query = load(root, '9fm7', asym=True)
  write(root, 'template_hit', query[(query.chain_id == 'A') & query.is_protein], hit=True)


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('root', type=Path)
  args = parser.parse_args()
  if Path(os.environ.get('CCD_MIRROR_PATH', '')).resolve() != (args.root / 'ccd').resolve():
    parser.error('Set CCD_MIRROR_PATH to ROOT/ccd before starting Python')
  build(args.root)
