# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0. To view a copy of
# this license, visit https://creativecommons.org/licenses/by-nc-sa/4.0/

"""Per-model featurisation conventions, applied to a featurised batch.

`global_config.model` decides which forward branches run; a few families also
need the INPUT built their way. Those differences are conventions their weights
were trained under, not preferences -- getting one wrong is silent, and shows up
as a fold that is merely mediocre.

Applied on the finished batch rather than threaded through the featuriser: each
one rewrites a handful of plain index arrays, so the layout machinery upstream
stays untouched and stock AlphaFold 3 is byte-identical to before.

    batch = model_features.apply(batch, model_registry.get('opendde'), ...)
"""

from __future__ import annotations

import os
import warnings

import numpy as np
from alphafold3.common import ccd_coordination
from alphafold3.common import folding_input as input_lib
from alphafold3.constants import decoded_ccd
from alphafold3.constants import residue_names


def _key_window(batch, policy, k_size=None, prefix=''):
  """Rewrite the atom-attention key window on a FINISHED batch.

  Three models needed three windows and got three near-identical functions. The
  arithmetic is the same in all of them -- each block of `q_size` queries takes
  `k_size` keys centred on it, starting at `block_start - (k_size - q_size)//2`,
  and the same four gather arrays are rewritten -- so what actually differs is
  the END POLICY, and for ESMFold2 the width:

    'slide'  AF3's own (features.py AtomCrossAtt, "Shift subsets with
             out-of-bound indices"): shift an out-of-range window bodily back
             inside the real atom count, so every block keeps k_size valid keys.
    'wrap'   chai-1: the window modulo the padded atom count (`% num_atoms` in
             its traced graph), so the first block's leading keys land in
             padding and are masked out -- its end blocks genuinely see fewer
             real neighbours.
    'pad'    opendde/protenix (rearrange_qk_to_dense_trunk): clip and mask, so
             edge blocks see fewer neighbours AND the ones they see sit at
             DIFFERENT key slots, which misaligns the per-slot pair bias too.
    'slide_qblock'
             IntelliFold-2: 'slide', but the edge is the atom count ROUNDED UP
             to a whole query block, not the real atom count. if2 reshapes its
             flat atom axis into windows (`b (n w) -> b n w`), so it must first
             pad the axis to a multiple of 32 -- and its edge windows are then
             aligned to THAT length. On 6MRR (574 real atoms) its last two
             blocks take keys 448..575, where AF3's slide gives 446..573: two
             extra REAL keys on our side, because 574 and 575 are padding for
             if2 and masked. Two atoms, and it is the whole of if2's atom
             encoder residual -- see the localisation in the commit message.

  Rewritten on the finished batch rather than threaded through AF3's
  featurisation: the key gathers are plain index arrays over the flat queries
  layout, so the window is the only thing that has to change and the rest of the
  layout machinery stays untouched.
  """
  q_mask = np.asarray(batch[f'{prefix}token_atoms_to_queries:gather_mask'])
  num_subsets, q_size = np.asarray(
      batch[f'{prefix}token_atoms_to_queries:gather_idxs']).shape
  n_padded = num_subsets * q_size
  kk = f'{prefix}queries_to_keys:gather_idxs'
  if k_size is None:
    k_size = np.asarray(batch[kk]).shape[1]
  else:
    # only when a width is REQUESTED: a tiny input cannot hold it, and the
    # window is then the whole list. Taking this on the width read back from the
    # batch would silently reshape arrays the other two policies keep.
    k_size = min(k_size, n_padded)
  starts = np.arange(num_subsets) * q_size + (q_size - k_size) // 2
  flat_mask = q_mask.reshape(-1)
  if policy == 'slide':
    starts = np.clip(starts, 0, n_padded - k_size)
  elif policy == 'slide_qblock':
    # The edge is the REAL atom count rounded up to a whole query block. Not
    # `n_padded` (that is num_tokens * max_atoms, far past the real atoms, so
    # nothing would ever slide) and not the real count itself (that is AF3's
    # own convention, which features.py already applies).
    n_real = int(flat_mask.sum())
    bound = -(-n_real // q_size) * q_size
    starts = np.clip(starts, 0, max(bound - k_size, 0))
  window = starts[:, None] + np.arange(k_size)[None, :]

  if policy == 'wrap':
    window = window % n_padded
    keep = flat_mask[window]
  elif policy == 'pad':
    in_bounds = (window >= 0) & (window < n_padded)
    window = np.clip(window, 0, n_padded - 1)
    keep = in_bounds & flat_mask[window]
  elif policy in ('slide', 'slide_qblock'):
    keep = flat_mask[window]
  else:
    raise ValueError(f'unknown key-window policy {policy!r}')

  batch[kk] = window.astype(np.asarray(batch[kk]).dtype)
  batch[f'{prefix}queries_to_keys:gather_mask'] = keep
  tok = np.asarray(batch[f'{prefix}tokens_to_queries:gather_idxs']).reshape(-1)
  tk = f'{prefix}tokens_to_keys:gather_idxs'
  batch[tk] = tok[window].astype(np.asarray(batch[tk]).dtype)
  tok_mask = np.asarray(
      batch[f'{prefix}tokens_to_queries:gather_mask']).reshape(-1)[window]
  batch[f'{prefix}tokens_to_keys:gather_mask'] = (
      keep if policy == 'pad' else tok_mask)
  return batch


def _circular_key_window(batch, prefix=''):
  """chai-1's atom-attention key window wraps; AF3's is shifted in-bounds.

  Both models give each block of 32 queries a 128-key window centred on it, and
  both compute the same window: block_start - 48 .. block_start + 79. They only
  differ at the ends. AF3 slides an out-of-range window bodily back inside the
  real atom count, so every block keeps 128 valid keys. chai takes the window
  modulo the padded atom count (`% num_atoms` in its traced graph), so the first
  block's leading 48 keys land in padding and are masked out -- the end blocks
  genuinely see fewer real neighbours.

  Rewritten on the finished batch rather than threaded through AF3's
  featurisation: the three key gathers are plain index arrays over the flat
  queries layout, so the window is the only thing that has to change and the
  rest of the layout machinery stays untouched.
  """
  return _key_window(batch, 'wrap', prefix=prefix)

def _padded_key_window(batch, prefix=''):
  """opendde/protenix zero-PAD the atom-attention key window; AF3 slides it.

  Both give each block of 32 queries a 128-key window centred on it:
  block_start - 48 .. block_start + 79. AF3 then shifts any window that runs off
  either end bodily back inside the real atom count, so every block keeps 128
  valid keys (features.py AtomCrossAtt: "Shift subsets with out-of-bound
  indices"). opendde's rearrange_qk_to_dense_trunk instead pads the key sequence
  with (n_keys - n_queries) // 2 = 48 zeros on the left and the matching amount
  on the right, and masks those slots -- its edge blocks genuinely see fewer
  neighbours, and the neighbours they do see sit at DIFFERENT key slots than
  ours, so the per-slot pair bias is misaligned too.

  Verified against native's own bookkeeping: for 1EHZ its pad_info reads
  k_pad_left 48 / k_pad_right 54, and its v_lm disagreed with ours on 2.5% of
  window entries -- all of them in blocks 0, 1 and the last two, which is exactly
  the set of blocks where sliding and padding differ.

  Only the four edge blocks change, which is a small share of a long chain but a
  large one of a short chain: 4 of 51 query blocks for 1EHZ's 1626 atoms against
  4 of 18 for 6MRR's 574.
  """
  return _key_window(batch, 'pad', prefix=prefix)

def _drop_atoms_by_name(batch, names):
  """Mask out atoms another model's tokenizer does not create.

  AF3 gives the C-terminal residue an OXT; chai-1 does not -- its 6MRR run has
  573 atoms where ours has 574, and the extra one is exactly that OXT (verified
  against chai's own AtomRefPos/AtomNameOneHot dump). One atom in 574 sounds
  ignorable, but it lands in the last token's pooled atom representation and in
  the atom-pair window around it, and the trunk amplifies s_init error several
  fold per pass.

  The atom layout is COMPACTED (real atoms first, 18 full blocks of 32 here), so
  dropping an atom that is not last would renumber every atom after it. This
  only masks: the dense slot keeps its coordinates and simply stops being real,
  which is what every consumer already keys off.
  """
  chars = np.asarray(batch['ref_atom_name_chars'])
  decode = lambda row: ''.join(
      chr(int(c) + 32) if 0 <= c < 64 else '' for c in row).strip()
  ref_mask = np.array(batch['ref_mask'])
  n_atoms_per_token = ref_mask.shape[1]
  # STANDARD RESIDUES ONLY. Every vendor that drops these drops them from
  # standard residues and keeps them elsewhere, and says so: of3's
  # `remove_std_residue_terminal_atoms` is named for it ("terminal atoms can be
  # kept for any non-standard residues, as they are tokenized per-atom") and
  # rf3's filter carries `& ~is_atomized`.
  #
  # It is not pedantry, because these names mean different things in different
  # residues. **O3P is a sidechain atom of phosphoserine.** Dropping by name
  # alone took our SEP-20 ubiquitin to 604 atoms where of3's own featuriser has
  # 605 -- we removed the OXT correctly and then removed a phosphate oxygen that
  # native keeps. An ATOMISED residue is one token per atom, so it is identified
  # here by its token holding exactly one real atom.
  # `n_real > 1` alone identifies an atomised residue ONLY under AF3's
  # convention, where each of its atoms is its own token. boltz2 keeps a
  # modified residue as ONE token holding every atom
  # (`modified_as_one_token`), so that test called phosphoserine a standard
  # residue and dropped its O3P -- the hazard this comment block already
  # warned about, reintroduced through the other knob. `is_modified` is set by
  # `_mark_modified_residues`, which apply() runs BEFORE this, so the flag is
  # the reliable test and the atom count is the fallback for models that do not
  # set it.
  #
  # Measured on ACSEFGHIKLWY with SEP at 3, boltz2: dropping O3P leaves the
  # phosphate under-coordinated and collapses P-O1P and P-O2P to ~0.5 of ideal
  # (mean bond ratio 0.880, rms 0.395 A). Keeping it reads 0.987 at rms 0.080,
  # which is genuine Boltz-2's own 0.986-1.011 at 0.043-0.076.
  n_real = ref_mask.sum(axis=1)
  modified = np.asarray(batch.get('is_modified',
                                  np.zeros(ref_mask.shape[0], bool))
                        ).astype(bool).reshape(-1)
  drop = {(t, a) for t in range(ref_mask.shape[0])
          for a in range(n_atoms_per_token)
          if ref_mask[t, a] and decode(chars[t, a]) in names
          and n_real[t] > 1 and not modified[t]}
  return _mask_atoms(batch, drop)


def _mask_atoms(batch, drop):
  """Mask (token, atom slot) pairs out of every atom gather and compact the layouts; see _drop_atoms_by_name."""
  if not drop:
    return 0
  ref_mask = np.array(batch['ref_mask'])
  n_atoms_per_token = ref_mask.shape[1]
  flat = {t * n_atoms_per_token + a for t, a in drop}
  for t, a in drop:
    ref_mask[t, a] = False
  batch['ref_mask'] = ref_mask
  # The NAME goes too, so a dropped slot is indistinguishable from an empty one.
  # A consumer that counts a token's real atoms by name (the per-atom
  # confidence heads by rank, PER_ATOM_HEADS_BY_RANK) otherwise counted the
  # masked 5'-terminal OP3 that RF3's drop removes, and read every atom of that
  # nucleotide off by one (rna pLDDT corr 0.89 against stock RF3).
  if 'ref_atom_name_chars' in batch:
    chars = np.array(batch['ref_atom_name_chars'])
    for t, a in drop:
      chars[t, a] = 0
    batch['ref_atom_name_chars'] = chars
  if 'pred_dense_atom_mask' in batch:
    pdm = np.array(batch['pred_dense_atom_mask'])
    for t, a in drop:
      pdm[t, a] = False
    batch['pred_dense_atom_mask'] = pdm

  # queries carry the dropped atoms too; clear them before anything gathered
  # THROUGH the queries (the key window) is rebuilt from them.
  q_idxs = np.asarray(batch['token_atoms_to_queries:gather_idxs'])
  q_mask = np.array(batch['token_atoms_to_queries:gather_mask'])
  dead_queries = set()
  for r, c in zip(*np.nonzero(q_mask)):
    if int(q_idxs[r, c]) in flat:
      q_mask[r, c] = False
      dead_queries.add(r * q_idxs.shape[1] + c)
  batch['token_atoms_to_queries:gather_mask'] = q_mask

  for key, dead in (('queries_to_token_atoms', flat),
                    ('token_atoms_to_pseudo_beta', flat),
                    ('queries_to_keys', dead_queries)):
    idxs = np.asarray(batch[f'{key}:gather_idxs'])
    mask = np.array(batch[f'{key}:gather_mask'])
    if key == 'queries_to_token_atoms':
      # this one is indexed BY (token, atom), so drop by position
      for t, a in drop:
        mask[t, a] = False
    else:
      mask &= ~np.isin(idxs, list(dead))
    batch[f'{key}:gather_mask'] = mask

  _remove_dropped_atoms_from_layouts(batch, drop)
  return len(drop)


def _remove_dropped_atoms_from_layouts(batch, drop):
  '''REMOVE the dropped atoms from the layouts, the way the vendors do.

  Masking a finished batch is not the same thing as the vendor never emitting
  the atom, because a mask leaves a HOLE in the flat atom axis and two things
  are cut on that axis:

    * the 32-atom attention windows. Every block after the hole has a different
      membership than the vendor's compacted axis. This is the whole of the
      openfold3/openbind0 atom-encoder regression of 2026-09-12 (14 BAD cells
      that read corr 1.000000 two days earlier, with the gate headers reading
      `574 real atoms` before and `573` after). rf3, if2 and boltz2 took the
      same drop and stayed exact only because their native adapters consume our
      flat features hole and all, so it cancels on both sides.
    * the mmCIF gather, which reaches users. `flat_output_layout` and
      `empty_output_struc` are built during featurisation and the drop never
      touched them, so the model stopped predicting an atom the output still
      asked for -- and `predicted_structure_from_coords` writes a missing atom
      at (0, 0, 0) behind a `logging.warning`. openfold3 and boltz2 were handing
      back 574 output atoms for 573 predicted ones.

  `token_atoms_mask` is just `atom_name.astype(bool)`, so blanking the name
  compacts the flat axis by itself; the AtomCrossAtt gathers are then rebuilt
  from the compacted layout and the output layout is filtered to match.
  '''
  import dataclasses

  from alphafold3.model import features as _features

  lay = _features._unwrap(batch.get('token_atoms_layout'))
  if lay is None:
    return

  names = np.array(lay.atom_name, copy=True)
  gone = [(str(lay.chain_id[t, a]), int(lay.res_id[t, a]), str(names[t, a]))
          for t, a in drop if names[t, a]]
  for t, a in drop:
    names[t, a] = ''
  lay = dataclasses.replace(lay, atom_name=names)
  batch['token_atoms_layout'] = np.array(lay, object)

  # Rebuild the atom cross-attention gathers on the COMPACTED axis. The subset
  # sizes and the padded atom count are read back off the batch rather than
  # re-derived from config, so this cannot drift from the arrays it replaces.
  q_idxs = np.asarray(batch['token_atoms_to_queries:gather_idxs'])
  num_subsets, q_size = q_idxs.shape
  k_size = np.asarray(batch['queries_to_keys:gather_idxs']).shape[1]
  shapes = _features.PaddingShapes(
      num_tokens=lay.shape[0], msa_size=0, num_chains=0, num_templates=0,
      num_atoms=num_subsets * q_size)
  # `flat_atom_order` ranks the rows of the OLD flat axis, so removing rows
  # invalidates it. No model needs both today -- opendde is the only one with a
  # structural atom order and it KEEPS its terminal atoms (918/1204 against its
  # own featuriser) -- so this refuses the combination rather than silently
  # dropping a permutation that reorders every atom.
  if batch.get('flat_atom_order') is not None:
    raise NotImplementedError(
        'dropping atoms from a model that also permutes the flat atom axis '
        '(flat_atom_order) would need the permutation re-ranked over the '
        'remaining atoms; no model currently does both')
  aca = _features.AtomCrossAtt.compute_features(
      all_token_atoms_layout=lay,
      queries_subset_size=q_size,
      keys_subset_size=k_size,
      padding_shapes=shapes)
  batch.update(aca.as_data_dict())

  # The OUTPUT side: drop the same atoms from the flat output layout and from
  # the empty structure the coordinates are written into, so nothing is left
  # asking for an atom the model no longer predicts.
  fol = _features._unwrap(batch.get('flat_output_layout'))
  struc = _features._unwrap(batch.get('empty_output_struc'))
  if fol is None or not gone:
    return
  keep = np.ones(fol.shape[0], bool)
  gone_set = set(gone)
  for i in range(fol.shape[0]):
    if (str(fol.chain_id[i]), int(fol.res_id[i]),
        str(fol.atom_name[i])) in gone_set:
      keep[i] = False
  if keep.all():
    return
  batch['flat_output_layout'] = np.array(fol[keep], object)
  if struc is not None:
    # empty_output_struc is indexed 1:1 by flat_output_layout, so the SAME
    # boolean is applied to both. Filtering by atom NAME instead would also
    # remove atoms that were deliberately kept -- an OXT inside an atomised
    # residue, which is exactly the distinction the drop itself is careful
    # about.
    if struc.num_atoms != keep.shape[0]:
      raise ValueError(
          'empty_output_struc has %d atoms, flat_output_layout %d -- they are '
          'meant to be 1:1' % (struc.num_atoms, keep.shape[0]))
    batch['empty_output_struc'] = np.array(struc.filter(mask=keep), object)




def _override_ref_conformers(batch, conformers, tokens=None, own_residue_only=False):
  """Replace ref_pos with another model's reference conformers, by atom name.

  AF3 (and so featurise_spec) takes reference coordinates from the CCD ideal
  values. chai-1 instead ships a pre-generated RDKit cache
  (`conformers_v1.apkl`), and the difference is not cosmetic: rebuilding chai's
  ATOM feature stream from our conformers lands at 40% relative error, while the
  same code with chai's own positions is exact to the bfloat16 floor. The
  feature goes straight into a Linear, so it is not pose-invariant.

  Worth knowing that this asymmetry is deliberate on chai's side and applies to
  POLYMERS ONLY: its tokenizer returns the cached conformer unchanged for
  standard residues but calls `center_random_augment()` -- a random rotation
  plus a random translation -- for ligands and non-standard residues. So a
  ligand's reference pose is fresh noise on every run by design, and only the
  polymer conformers have to be matched.

  `conformers` maps a residue code to (atom_names, positions). Atoms whose names
  are absent (AF3's terminal OXT, which chai's conformers do not carry) keep the
  coordinates they already had.

  own_residue_only: a token whose residue is not the restype's own code keeps its conformer -- boltz2's one-token
  modified residue reads UNK but is its own component (boltz 2.2.1 data/parse/schema.py:645-795), and UNK's table
  would rewrite the six atoms it shares by name.
  """
  from alphafold3.constants import residue_names
  layout = batch.get('token_atoms_layout') if own_residue_only else None
  if layout is not None:
    layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout

  pos = np.array(batch['ref_pos'])
  mask = np.asarray(batch['ref_mask'])
  chars = np.asarray(batch['ref_atom_name_chars'])
  aatype = np.asarray(batch['aatype'])
  decode = lambda row: ''.join(
      chr(int(c) + 32) if 0 <= c < 64 else '' for c in row).strip()

  names_3 = residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP

  # NEVER SUBSTITUTE INTO AN ATOMISED RESIDUE. AF3 atomises a modified residue
  # into one token per atom and gives every one of them the PARENT restype -- so
  # a phospho-serine's ten tokens all say SER, and a table keyed on restype
  # happily rewrites the six atoms SER has (N, CA, CB, OG, C, O) while the
  # phosphate (P, O1P, O2P, O3P) keeps its CCD coordinates. The result is one
  # conformer stitched from two frames that do not align: measured on SEP, the
  # OG-P bond in ref_pos comes out at 0.43 A against a 1.61 ideal -- a ratio of
  # 0.268 -- while CB-OG, whose atoms come from the same side of the seam, is
  # fine. The model is then asked to place a group whose reference geometry is
  # already broken.
  #
  # An atomised residue is exactly "more than one token sharing (asym_id,
  # residue_index)", which is the convention that defines it.
  asym = np.asarray(batch['asym_id']).reshape(-1)
  resi_all = np.asarray(batch['residue_index']).reshape(-1)
  counts = {}
  for key in zip(asym.tolist(), resi_all.tolist()):
    counts[key] = counts.get(key, 0) + 1
  atomised = np.array([counts[k] > 1 for k in zip(asym.tolist(),
                                                  resi_all.tolist())])

  n_replaced = 0
  for t in range(pos.shape[0]) if tokens is None else tokens:
    if atomised[t]:
      continue
    code = names_3[int(aatype[t])] if int(aatype[t]) < len(names_3) else None
    entry = conformers.get(code)
    if entry is None:
      continue
    if layout is not None and str(layout.res_name[t, int(np.argmax(mask[t]))]) != code:
      continue
    ref_names, ref_pos = entry
    lookup = {n: i for i, n in enumerate(ref_names)}
    for a in range(pos.shape[1]):
      if not mask[t, a]:
        continue
      j = lookup.get(decode(chars[t, a]))
      if j is not None:
        pos[t, a] = ref_pos[j]
        n_replaced += 1
  batch['ref_pos'] = pos.astype(np.asarray(batch['ref_pos']).dtype)
  return n_replaced


def _zero_unknown_nucleotide_ref_pos(batch):
  """Zero ref_pos on non-atomised unknown nucleotides (N, DN) to match stock ESMFold2."""
  aatype = np.asarray(batch['aatype']).reshape(-1)
  is_nuc = (
      (np.asarray(batch['is_rna']).reshape(-1) > 0)
      | (np.asarray(batch['is_dna']).reshape(-1) > 0)
  )
  asym = np.asarray(batch['asym_id']).reshape(-1)
  resi = np.asarray(batch['residue_index']).reshape(-1)
  counts = {}
  for key in zip(asym.tolist(), resi.tolist()):
    counts[key] = counts.get(key, 0) + 1
  atomised = np.array([counts[k] > 1 for k in zip(asym.tolist(), resi.tolist())])
  unk_nuc = (aatype == 30) & is_nuc & (~atomised)
  if not np.any(unk_nuc):
    return 0
  pos = np.array(batch['ref_pos'])
  pos[unk_nuc] = 0.0
  batch['ref_pos'] = pos.astype(np.asarray(batch['ref_pos']).dtype)
  return int(np.sum(unk_nuc))


def _raw_last_conformer(batch):
  """boltz2 never centres or rotates its last conformer group: give it boltz's stored conformer, raw."""
  from alphafold3.constants import boltz2_conformers
  uid = np.asarray(batch['ref_space_uid'])
  mask = np.asarray(batch['ref_mask']) > 0
  if not mask.any():
    return 0
  last = int(uid[mask].max())
  tokens = np.nonzero(((uid == last) & mask).any(-1))[0].tolist()
  return _override_ref_conformers(batch, boltz2_conformers.as_conformers(), tokens=tokens,
                                 own_residue_only=True)


def _zero_msa(batch):
  """chai-1's single-sequence path: an all-gap MSA, profile and deletion zero.

  Zeroing the PROFILE too, not just the mask: chai's no-MSA path feeds an
  all-gap MSA whose profile and deletion mean are identically zero, whereas AF3's
  featuriser would still hold the query's own profile. Leaving it in adds a term
  chai does not have. (Checked against chai's own captured feature stream from a
  no-MSA run: every row is the GAP class with profile and deletion_mean zero.)
  """
  for key in ('msa_mask', 'profile', 'deletion_mean'):
    batch[key] = np.zeros_like(np.asarray(batch[key]))
  return batch


def _chai_tokenise(rows):
  """a3m rows -> (tokens, deletions) as chai's a3m tokeniser makes them: capitals and '-' are columns in our protein
  classes (other capitals X), lower case counts as a deletion capped at 255, anything else is skipped."""
  from alphafold3.constants import residue_names
  lut = np.full(256, 20, np.int64)
  for c, i in residue_names.PROTEIN_TYPES_ONE_LETTER_WITH_UNKNOWN_AND_GAP_TO_INT.items():
    lut[ord(c)] = i
  width = sum(c.isupper() or c == '-' for c in rows[0])
  tok = np.full((len(rows), width), 21, np.int64)
  dele = np.zeros((len(rows), width), np.int64)
  for i, row in enumerate(rows):
    b = np.frombuffer(row.encode(), np.uint8)
    col = ((b >= 65) & (b <= 90)) | (b == 45)
    low = np.cumsum((b >= 97) & (b <= 122))
    at = np.flatnonzero(col)[:width]
    ins = low[at]
    tok[i, :at.size] = lut[b[at]]
    dele[i, :at.size] = np.minimum(np.diff(ins, prepend=0), 255)
  return tok, dele


_CHAI_UNIREF_QUOTA = 9999   # msa_dataset_source_to_quota[UNIREF90] 10_000, minus the query


def _np126_argsort(v):
  """numpy 1.26's generic `argsort(kind='quicksort')` (npysort/quicksort.cpp
  aquicksort_: introsort, median of three, insertion sort at 16 or fewer, heapsort
  past 2*floor(log2 n) depth), index for index."""
  v = list(v)
  n = len(v)
  t = list(range(n))
  if n < 2:
    return t

  def heapsort(pl, num):
    a = lambda i: pl + i - 1          # 1-based into t
    for l in range(num >> 1, 0, -1):
      tmp = t[a(l)]
      i, j = l, l << 1
      while j <= num:
        if j < num and v[t[a(j)]] < v[t[a(j + 1)]]:
          j += 1
        if v[tmp] < v[t[a(j)]]:
          t[a(i)] = t[a(j)]
          i, j = j, j + j
        else:
          break
      t[a(i)] = tmp
    m = num
    while m > 1:
      tmp = t[a(m)]
      t[a(m)] = t[a(1)]
      m -= 1
      i, j = 1, 2
      while j <= m:
        if j < m and v[t[a(j)]] < v[t[a(j + 1)]]:
          j += 1
        if v[tmp] < v[t[a(j)]]:
          t[a(i)] = t[a(j)]
          i, j = j, j + j
        else:
          break
      t[a(i)] = tmp

  pl, pr = 0, n - 1
  stack, depths = [], []
  cdepth = (n.bit_length() - 1) * 2
  while True:
    if cdepth < 0:
      heapsort(pl, pr - pl + 1)
    else:
      while pr - pl > 15:
        pm = pl + ((pr - pl) >> 1)
        if v[t[pm]] < v[t[pl]]:
          t[pm], t[pl] = t[pl], t[pm]
        if v[t[pr]] < v[t[pm]]:
          t[pr], t[pm] = t[pm], t[pr]
        if v[t[pm]] < v[t[pl]]:
          t[pm], t[pl] = t[pl], t[pm]
        vp = v[t[pm]]
        pi, pj = pl, pr - 1
        t[pm], t[pj] = t[pj], t[pm]
        while True:
          pi += 1
          while v[t[pi]] < vp:
            pi += 1
          pj -= 1
          while vp < v[t[pj]]:
            pj -= 1
          if pi >= pj:
            break
          t[pi], t[pj] = t[pj], t[pi]
        pk = pr - 1
        t[pi], t[pk] = t[pk], t[pi]
        if pi - pl < pr - pi:
          stack.append((pi + 1, pr))
          pr = pi - 1
        else:
          stack.append((pl, pi - 1))
          pl = pi + 1
        cdepth -= 1
        depths.append(cdepth)
      for pi in range(pl + 1, pr + 1):
        vi = t[pi]
        vp = v[vi]
        pj = pi
        while pj > pl and vp < v[t[pj - 1]]:
          t[pj] = t[pj - 1]
          pj -= 1
        t[pj] = vi
    if not stack:
      break
    pl, pr = stack.pop()
    cdepth = depths.pop()
  return t


def _chai_unpaired_order(chain):
  """The order chai lays a chain's UNPAIRED rows in, as indices into its single a3m's rows past the query that are not
  in the pair a3m (the rows our merged MSA holds for it, in a3m order).

  chai's ColabFold path writes the chain's aligned.pqt as the pair a3m's rows then those single rows, each with a
  source (`query`, `uniref90` for a UniRef header, else `bfd_uniclust`). Its reader (parse_aligned_pqt_to_msa_context)
  groups by source -- pandas groupby: groups in source-NAME order, each its first quota-1 rows -- and then sorts by
  source PRIORITY with sort_values' default quicksort, which is not stable: rows sharing a source come out scrambled,
  differently for every row count. pair_and_merge_msas then puts each chain's leftover rows side by side IN THAT ORDER,
  so which rows of two chains share an MSA row -- what the outer product reads -- is that scramble. numpy 1.26's sort
  (chai-lab's pin; on a CPU without AVX-512 it takes the generic introsort ported above), index for index.
  """
  from alphafold3.data import parsers
  def rows(a3m):
    seqs, descs = parsers.parse_fasta(a3m or '')
    return [(d, r) for r, d in zip(seqs, descs) if r]
  paired = [(d, r) for d, r in rows(chain.paired_msa) if set(r) != {'-'}]
  single = rows(chain.unpaired_msa)
  if not paired:
    paired = single[:1]
  in_paired = {r for _, r in paired}
  singles = [i for i, (_, r) in enumerate(single) if i > 0 and r not in in_paired]
  heads = [d for d, _ in paired] + [single[i][0] for i in singles]
  src = ['query'] + ['uniref90' if h.startswith('UniRef') else 'bfd_uniclust' for h in heads[1:]]
  quota = {'uniref90': 10000, 'bfd_uniclust': 1000000, 'query': 1000000}
  priority = {'query': -1, 'uniref90': 0, 'bfd_uniclust': 2}
  grouped = []
  for name in sorted(set(src)):
    grouped += [i for i, x in enumerate(src) if x == name][:quota[name] - 1]
  order = [grouped[k] for k in _np126_argsort([priority[src[i]] for i in grouped])]
  first_single = len(paired)
  return [i - first_single for i in order if i >= first_single]


def _chain_asym_ids(batch, fold_input):
  """Map input chain IDs to batch asym IDs, omitting chains removed by cleaning.

  Cleaning can reorder or drop chains. Token layouts retain their IDs, so use
  those rather than input positions. Legacy batches without a layout use
  input positions, which assumes their token chains still follow input order.
  """
  lay = batch.get('token_atoms_layout')
  lay = lay.item() if getattr(lay, 'ndim', None) == 0 else lay
  if lay is None:
    return {str(chain.id): i + 1 for i, chain in enumerate(fold_input.chains)}
  asym = np.asarray(batch['asym_id']).reshape(-1)
  chain = np.asarray(lay.chain_id)[:, 0].astype(str)   # a token's chain id fills its row; padding rows are ''
  # a residue atomised for a bond to a ligand takes the ligand's asym_id (_ligand_bonded_units, atomworks' pn_unit
  # move) and keeps its chain id, so a chain's first token can carry another chain's asym_id: take the first one no
  # other chain's tokens carry, which is the chain's own (atomworks still finds it by chain_id, msa.py:644-651)
  carried = {}
  for t in np.flatnonzero(chain):
    if asym[t]:
      carried.setdefault(int(asym[t]), set()).add(chain[t])
  ids = {}
  for t in np.flatnonzero(chain):
    if asym[t] and len(carried[int(asym[t])]) == 1:
      ids.setdefault(chain[t], int(asym[t]))
  for t in np.flatnonzero(chain):
    if asym[t]:
      ids.setdefault(chain[t], int(asym[t]))      # a chain whose every token moved: the first one, as before
  return ids


def _ligand_residue_restype(batch, fold_input):
  """OpenFold3's restype for a CCD ligand that is a standard residue: its own, not UNK.

  OpenFold3 types every token by its residue name (openfold3 0.5.0 core/data/pipelines/featurization/structure.py:86-91,
  get_with_unknown_3_to_idx(res_name)), so a free GLU, TRP, A (AMP) or DA ligand reads its amino acid or nucleotide
  where AlphaFold 3's featuriser gives a ligand token UNK. Any other ligand (ATP, GDP, a SMILES ligand) stays UNK.
  aatype only: the channel the rest of the OpenFold3 path reads it from."""
  from alphafold3.common import folding_input as fi
  from alphafold3.constants import residue_names
  layout = batch.get('token_atoms_layout')
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  if layout is None:
    return batch
  vocab = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP)
  own = {name: vocab.index(name) for name in list(residue_names.PROTEIN_TYPES)
         + ['A', 'G', 'C', 'U', 'DA', 'DG', 'DC', 'DT']}
  asym = np.asarray(batch['asym_id']).reshape(-1)
  amask = np.asarray(batch['ref_mask']).astype(bool)
  asym_of = _chain_asym_ids(batch, fold_input)
  aatype = np.array(batch['aatype'], copy=True)
  for chain in fold_input.chains:
    if not isinstance(chain, fi.Ligand) or not chain.ccd_ids:
      continue
    grp = asym_of.get(str(chain.id))
    if grp is None:
      continue                  # the cleaning dropped this chain
    for t in np.flatnonzero(asym == grp):
      live = np.flatnonzero(amask[t])
      if live.size and str(layout.res_name[t, live[0]]) in own:
        aatype[t] = own[str(layout.res_name[t, live[0]])]
  batch['aatype'] = aatype
  return batch


def _free_standard_residue_bonds(batch, fold_input):
  """RoseTTAFold3's bonds inside a free standard residue: a ligand GLU, TRP, A or DA keeps its CCD bonds.

  atomworks atomises such a ligand and bonds its atoms as it bonds any other ligand's (token_bonds over the CCD bond
  table: free GLU 9, A 25, DA 24, TRP 16, measured with rc-foundry 1.0.0 on atomworks 3.0.4 and 3.1.0), where AF3's
  featuriser adds the intra-ligand graph for non-standard names only (features.py, `is_non_standard`), leaving such a
  ligand's atoms unbonded. Each bond goes in once per direction, with its CCD order (_ccd_bond_orders)."""
  from alphafold3.common import folding_input as fi
  from alphafold3.constants import decoded_ccd
  from alphafold3.constants import residue_names
  from alphafold3.model import features as _feat
  layout = batch.get('token_atoms_layout')
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  if layout is None:
    return batch
  standard = set(residue_names.PROTEIN_TYPES) | {'A', 'G', 'C', 'U', 'DA', 'DG', 'DC', 'DT'}
  ccd = decoded_ccd.get_ccd(user_ccd=getattr(fold_input, 'user_ccd', None))
  amask = np.asarray(batch['ref_mask']).astype(bool)
  asym = np.asarray(batch['asym_id']).reshape(-1)
  asym_of = _chain_asym_ids(batch, fold_input)
  by_order = {}
  for chain in fold_input.chains:
    if not isinstance(chain, fi.Ligand) or not chain.ccd_ids:
      continue
    grp = asym_of.get(str(chain.id))
    if grp is None:
      continue                  # the cleaning dropped this chain
    atom_token = {}
    for t in np.flatnonzero(asym == grp):
      for s in np.flatnonzero(amask[t]):
        atom_token[(int(layout.res_id[t, s]), str(layout.res_name[t, s]), str(layout.atom_name[t, s]))] = int(t)
    for res_id, res_name in {(r, n) for r, n, _ in atom_token}:
      if res_name not in standard:
        continue
      for (a, b), code in _feat._ccd_bond_orders(ccd, res_name).items():
        ta, tb = atom_token.get((res_id, res_name, a)), atom_token.get((res_id, res_name, b))
        if ta is not None and tb is not None and ta != tb:
          by_order.setdefault(code, []).append((ta, tb))
  for code, pairs in sorted(by_order.items()):
    _add_token_bonds(batch, pairs, code)
  return batch


def _chain_sequence_indices(fold_input, chain, residue_ids):
  """Authored batch residue IDs -> zero-based query/MSA columns."""
  numbering = (getattr(fold_input, 'residue_numbering', None) or {}).get(chain.id)
  if numbering is None:
    return np.asarray(residue_ids, dtype=np.int64) - 1
  indices = {int(residue): i for i, residue in enumerate(numbering)}
  return np.asarray([indices[int(residue)] for residue in residue_ids], dtype=np.int64)


def _authored_residue_id(fold_input, chain, position):
  numbering = (getattr(fold_input, 'residue_numbering', None) or {}).get(chain.id)
  return int(position) if numbering is None else int(numbering[int(position) - 1])


def _chai_msa(batch, fold_input):
  """chai-1's MSA inputs where AF3's differ, once any chain has an alignment.

  A protein chain with an alignment: chai counts the classes of its MSA rows, deduplicated by their tokens, in the
  MSA's uint8 dtype, so each count wraps at 256 before it is normalised by their sum (MSAProfileGenerator's
  scatter_add); its deletion mean is over the same rows. AF3's profile is the true frequency over the undeduplicated
  unpaired rows: on mono825's 10128-row MSA the two correlate 0.44, and native's in place of ours takes s_init from
  corr 0.952 to 0.970 against native's.

  Every other polymer chain is chai's single-sequence context: its sequence string (a modification written "(CCD)")
  through the protein a3m tokeniser, so a DNA A/C/G/T reads ALA/CYS/GLY/THR, as the query row and as a one-hot profile,
  and no other row (masked). AF3 gives it its own classes and real gap rows. Ligands keep create_msa_feat's handling.
  Token-identical rows are then masked, as chai drops them.
  """
  import string
  from alphafold3.common import folding_input as fi
  from alphafold3.constants import residue_names
  from alphafold3.data import parsers

  asym = np.asarray(batch['asym_id']).reshape(-1)
  resi = np.asarray(batch['residue_index']).reshape(-1)
  profile = np.array(batch['profile'], np.float32)
  del_mean = np.array(batch['deletion_mean'], np.float32)
  msa = np.array(batch['msa'])
  mask = np.array(batch['msa_mask'])
  dele = np.array(batch['deletion_matrix'], dtype=np.uint8)
  # chai's colabfold reader: a UniRef* header is UNIREF90 (2), anything else BFD_UNICLUST (0); matched to our rows by
  # their residues on the chain's columns, first a3m occurrence wins
  source = np.full(msa.shape[0], 2, np.int32)
  vocab = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP)
  af3_std = {'B': 'D', 'J': 'X', 'O': 'X', 'U': 'C', 'Z': 'E'}
  af3_cls = {
      c: vocab.index(residue_names.PROTEIN_COMMON_ONE_TO_THREE.get(
          af3_std.get(c, c), residue_names.UNK))
      for c in string.ascii_uppercase
  }
  af3_cls['-'] = vocab.index(residue_names.GAP)
  gap_cls = af3_cls['-']
  pad_cls = residue_names.POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP
  asym_of = _chain_asym_ids(batch, fold_input)
  for chain in fold_input.chains:
    group = asym_of.get(str(chain.id))
    sel = np.flatnonzero(asym == group) if group is not None else np.array([], int)
    if isinstance(chain, fi.Ligand) or not sel.size:
      continue
    col = _chain_sequence_indices(fold_input, chain, resi[sel])
    rows, heads = [], []
    if isinstance(chain, fi.ProteinChain):
      for a3m in (chain.paired_msa, chain.unpaired_msa):
        seqs, descs = parsers.parse_fasta(a3m or '')
        rows += [r for r in seqs if r]
        heads += [d for r, d in zip(seqs, descs) if r]
    if len(rows) > 1:
      # chai's per-source quota (parse_aligned_pqt_to_msa_context): at most 9999 UNIREF90 rows, BFD_UNICLUST unlimited
      uniref = np.cumsum([h.startswith('UniRef') for h in heads[1:]])
      kept = [0] + [i + 1 for i, h in enumerate(heads[1:]) if not h.startswith('UniRef') or uniref[i] <= _CHAI_UNIREF_QUOTA]
      rows, heads = [rows[i] for i in kept], [heads[i] for i in kept]
      raw_tok, raw_dl = _chai_tokenise(rows)
      q_tok = _chai_tokenise([chain.sequence])[0][0]
      msa[0, sel] = q_tok[col]
      dele[0, sel] = 0
      n_paired = int(np.asarray(batch.get('num_paired_alignments', 0)))
      if len(chain.sequence) <= 4:
        # AF3's short-chain gate (len <= 4) drops supplied alignments; rebuild
        # Chai's rows directly from the original A3M records.
        start = max(n_paired, 1)
        need = start + len(raw_tok) - 1
        if need > msa.shape[0]:
          extra = need - msa.shape[0]
          msa = np.concatenate([msa, np.full((extra, msa.shape[1]), pad_cls, msa.dtype)], axis=0)
          mask = np.concatenate([mask, np.zeros((extra, mask.shape[1]), mask.dtype)], axis=0)
          dele = np.concatenate([dele, np.zeros((extra, dele.shape[1]), dele.dtype)], axis=0)
          source = np.concatenate([source, np.full(extra, 2, source.dtype)], axis=0)
        for j, (t_row, d_row, h) in enumerate(zip(raw_tok[1:], raw_dl[1:], heads[1:])):
          dst = start + j
          msa[dst, sel] = t_row[col]
          mask[dst, sel] = True
          dele[dst, sel] = d_row[col]
          source[dst] = 2 if h.startswith('UniRef') else 0
        if 'num_alignments' in batch and need > int(np.asarray(batch['num_alignments'])):
          batch['num_alignments'] = np.asarray(need, dtype=np.asarray(batch['num_alignments']).dtype)
      else:
        cols = sel[np.sort(np.unique(resi[sel], return_index=True)[1])]   # first token of each residue
        want = {}
        for r, h, t_row, d_row in zip(rows[1:], heads[1:], raw_tok[1:], raw_dl[1:]):
          key = bytes(af3_cls.get(c, vocab.index(residue_names.UNK)) for c in r if not c.islower())
          want.setdefault(key, []).append((t_row, d_row, 2 if h.startswith('UniRef') else 0))
        used = {}
        for k in np.flatnonzero(mask[:, cols].any(-1))[1:]:
          if (msa[k, cols] == gap_cls).all():
            continue
          key = bytes(msa[k, cols].astype(np.uint8))
          entries = want.get(key)
          if entries is not None:
            idx = used.get(key, 0)
            t_row, d_row, hit_src = entries[min(idx, len(entries) - 1)]
            used[key] = idx + 1
            source[k] = hit_src
            msa[k, sel] = t_row[col]
            dele[k, sel] = d_row[col]
          elif k >= n_paired and len(kept) < len(uniref) + 1:
            mask[k, sel] = False                     # a UniRef row past the quota
    if len(rows) > 1:
      tok, dl = _chai_tokenise([chain.sequence] + rows)
      _, keep = np.unique(tok, axis=0, return_index=True)
      keep = np.sort(keep)
      tok, dl = tok[keep], dl[keep]
      counts = np.stack([(tok == c).sum(0) for c in range(profile.shape[-1])], -1) % 256
      profile[sel] = (counts / np.maximum(counts.sum(-1, keepdims=True), 1))[col]
      del_mean[sel] = dl.mean(0)[col]
      continue
    mods = dict((pos, ccd) for ccd, pos in
                (chain.ptms if isinstance(chain, fi.ProteinChain) else chain.modifications))
    # chai-lab tokenises a chain with no alignment from its entity sequence, one letter a residue: a modified one is
    # gemmi's letter for its code, else X (chai_lab 0.6.1 all_atom_entity_data.py:85-87, sequence.py:55-72)
    from alphafold3.constants import chai1_esm_letters
    text = ''.join(chai1_esm_letters.esm_letter(mods[i + 1]) if i + 1 in mods else c
                   for i, c in enumerate(chain.sequence))
    query = _chai_tokenise([text])[0][0]
    q = query[np.minimum(col, query.size - 1)]
    msa[0, sel], msa[1:, sel], mask[1:, sel], dele[:, sel] = q, 31, False, 0
    profile[sel] = np.eye(profile.shape[-1], dtype=np.float32)[q]
    del_mean[sel] = 0
  batch['profile'] = profile.astype(np.asarray(batch['profile']).dtype)
  batch['deletion_mean'] = del_mean.astype(np.asarray(batch['deletion_mean']).dtype)
  # a ligand token is UNK in chai's query row and masked padding in every other row, so the a3m's own query copy
  # differs from row 0 there and survives the dedupe below whenever the input has a ligand
  lig = np.flatnonzero(np.asarray(batch['is_ligand']).astype(bool).reshape(-1) & np.asarray(batch['seq_mask']).astype(bool).reshape(-1))
  if lig.size:
    msa[0, lig] = vocab.index(residue_names.UNK)
    msa[1:, lig] = residue_names.POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP
    # native also masks these cells, but our MSA module then moved minisog's riboflavin 1.4 -> 4.5 A from native: opt-in
    if os.environ.get('AF3_CHAI_LIG_MASK'):
      mask[1:, lig] = False
    profile[lig] = np.eye(profile.shape[-1], dtype=np.float32)[vocab.index(residue_names.UNK)]   # its 1-row context
    batch['profile'] = profile.astype(np.asarray(batch['profile']).dtype)
  # each chain's unpaired rows in chai's order (_chai_unpaired_order), when two or more chains have them: the rows
  # past the paired block are the chains' unpaired rows side by side, in a3m order
  n_paired = int(np.asarray(batch.get('num_paired_alignments', 1)))
  n_rows = int(np.asarray(batch.get('num_alignments', msa.shape[0])))
  per_chain = []
  for chain in fold_input.chains:
    group = asym_of.get(str(chain.id))
    sel = np.flatnonzero(asym == group) if group is not None else np.array([], int)
    if isinstance(chain, fi.ProteinChain) and sel.size and mask[n_paired:n_rows][:, sel].any():
      per_chain.append((sel, chain))
  if len(per_chain) > 1:
    for sel, chain in per_chain:
      order = _chai_unpaired_order(chain)
      live = len(order)
      # past its own rows a chain's block is gap padding (AF3 pads the shorter chains); our rows must be chai's
      pad = (msa[n_paired + live:n_rows][:, sel] == residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP.index(
          residue_names.GAP)).all()
      if n_paired + live > n_rows or not pad:
        continue                      # not chai's rows (a quota or dedupe edge): leave the a3m order
      # a chain whose every unpaired row repeats a paired one has none left (order empty): chai pads its whole
      # unpaired block, as it does any chain shorter than the deepest (pair_and_merge_msas -> merge_main_msas_by_chain)
      src_rows = n_paired + np.asarray(order, dtype=np.int64)
      dst_rows = n_paired + np.arange(live)
      for arr in (msa, mask, dele):
        block = arr[src_rows][:, sel].copy()
        arr[np.ix_(dst_rows, sel)] = block
      # a chain with fewer unpaired rows than the deepest: chai pads its cells (MSAContext.pad) -- the pad
      # class, masked, no deletion -- where AF3 writes live gap cells
      pad_rows = np.arange(n_paired + live, n_rows)
      msa[np.ix_(pad_rows, sel)] = residue_names.POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP
      mask[np.ix_(pad_rows, sel)] = False
      dele[np.ix_(pad_rows, sel)] = 0
  source[0] = 4                       # MSADataSource.QUERY, as create_msa_feat reads row 0 anyway
  # chai drops token-identical rows of the joined MSA (AF3 keeps the paired and the unpaired query, and duplicates)
  live = np.flatnonzero(mask.any(-1))
  _, first = np.unique(msa[live], axis=0, return_index=True)
  mask[np.setdiff1d(live, live[first])] = False
  batch['msa'], batch['msa_mask'], batch['deletion_matrix'] = msa, mask, dele
  batch['msa_source'] = source
  return batch


def _empty_template_gap(batch, gap_index=21, slots='first'):
  """A vendor's "no template" slot is a GAP template, not a zero template.

  Both pipelines pad the template axis to 4 slots and mask every atom, so the
  distogram, the unit vector and both masks come out zero either way. The
  RESTYPE one-hot does not: AF3's `empty_template_features` fills `aatype` with
  0, protenix's featuriser fills its one empty template with the GAP class and
  zero-pads the other three. Measured on native protenix1 at ubiquitin, its
  template_aatype is exactly that -- slot 0 all 31 (gap), slots 1-3 all 0.

  Protenix builds this empty slot independently for each chain before merging
  the chains. A template on one chain therefore does not suppress the empty
  slot on another chain. OpenDDE's all-slot dummy is a batch-level fallback.

  `slots` is the vendor's own padding, and the two differ:

    'first'  protenix -- ONE empty template with the gap restype, then three
             zero-padded slots ([31, 0, 0, 0] measured off its dump).
    'all'    opendde -- `make_dummy_feature` fills the WHOLE (4, N) block with
             31, commented "# gap" (data/utils.py), so every slot is a gap
             template.
    'atoms'  openfold3/openbind0 -- `create_template_feature_precursor_of3` starts every (slot, token) as GAP and
             writes only what a template covers, so an empty slot, and a chain without templates in a complex, read
             GAP even when another chain or slot has a real template; AF3 pads those with 0.

  `gap_index` is in OUR vocabulary: `template_modules._AF3_TO_OF3` maps 21 -> 31,
  which is the class the converted `a_proj` column expects.
  """
  aatype = batch.get('template_aatype')
  mask = batch.get('template_atom_mask')
  if aatype is None or mask is None:
    return
  aatype, mask = np.asarray(aatype), np.asarray(mask)
  if slots == 'atoms':
    if aatype.shape[0]:
      batch['template_aatype'] = np.where(mask.any(-1), aatype, gap_index).astype(aatype.dtype)
    return
  if slots == 'first' and aatype.shape[0] and 'asym_id' in batch:
    asym = np.asarray(batch['asym_id'])
    aatype = aatype.copy()
    for chain in np.unique(asym):
      if chain > 0 and not mask[:, asym == chain].any():
        aatype[0, asym == chain] = gap_index
    batch['template_aatype'] = aatype
    return
  if not aatype.shape[0] or mask.any():
    return                                  # no slots, or a real template
  aatype = aatype.copy()
  if slots == 'all':
    aatype[:] = gap_index
  else:
    aatype[0] = gap_index
  batch['template_aatype'] = aatype


def _rebuild_profile(batch):
  """Profile and deletion mean from the MSA rows that are live, per column.

  The C++ msa_profile is a plain frequency over a chain's rows; this is that,
  over whatever rows are live after a featurisation step edited the MSA.
  """
  msa = np.asarray(batch['msa'])
  mask = np.asarray(batch['msa_mask']) > 0
  depth = np.maximum(mask.sum(0), 1)
  if 'profile' in batch:
    prof = np.asarray(batch['profile'])
    oh = np.eye(prof.shape[-1], dtype=np.float32)[msa] * mask[..., None]
    batch['profile'] = (oh.sum(0) / depth[:, None]).astype(prof.dtype)
  if 'deletion_matrix' in batch and 'deletion_mean' in batch:
    dm = np.asarray(batch['deletion_matrix'], np.float32) * mask
    batch['deletion_mean'] = (dm.sum(0) / depth).astype(
        np.asarray(batch['deletion_mean']).dtype)
  return batch


def _ligand_query_unk(batch):
  """Boltz-2's MSA row for a NON-POLYMER token is protein UNK, not a gap.

  AF3 writes the gap class into a ligand token's MSA column; boltz's MSA
  encoding writes the token's res_type, which for a ligand atom is UNK. The
  profile follows. Measured against boltz's featuriser (vendor_native_parity
  boltz2 ion): s_inputs differed at exactly the MG token, profile {gap: 1}
  against {UNK: 1}, msa_profile_encoding max|d| 0.40.
  """
  from alphafold3.constants import residue_names
  lig = np.asarray(batch.get('is_ligand', np.zeros(0))) > 0
  if not lig.any() or 'msa' not in batch:
    return batch
  unk = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP).index(
      residue_names.UNK)
  msa = np.array(batch['msa'])
  msa[0, lig] = unk
  batch['msa'] = msa
  return _rebuild_profile(batch)


def _dedupe_query_row(batch):
  """Boltz-2's MSA: the a3m as given, so the query appears ONCE.

  AF3 concatenates a paired and an unpaired MSA, each beginning with the query,
  so our batch carries the query twice; protenix does the same (see
  _dedupe_self_msa, which must leave a real alignment alone FOR PROTENIX). Stock
  boltz does not: its batch for a 4-row a3m is 4 rows, query first, and a chain
  with no alignment is one row. Measured against boltz's own featuriser on
  2026-10-18 (vendor_native_parity.py boltz2): our 5-row ubiquitin MSA read
  trunk pair max|d|/rms 0.39, and the PSU RNA's 2 rows 2.0.

  The second live row is dropped when it is the query again on every column
  that is not a modified residue -- the query row there was set to UNK by
  _mark_modified_residues and the unpaired copy still holds the parent. Then the
  profile and deletion mean are rebuilt from the rows that remain, per column,
  as the C++ msa_profile does (a plain frequency over that chain's rows).
  """
  msa = np.asarray(batch['msa'])
  mask = np.asarray(batch['msa_mask']) > 0
  live = np.flatnonzero(mask.any(-1))
  if live.size < 2:
    return batch
  a, b = live[0], live[1]
  mod = np.asarray(batch.get('is_modified', np.zeros(msa.shape[1]))) > 0
  cols = ~mod & mask[a] & mask[b]
  if not np.array_equal(msa[a][cols], msa[b][cols]):
    return batch
  # REMOVED, not masked. The row axis is free before padding, and a masked row
  # is only equivalent to an absent one if every MSA operation honours the
  # mask exactly -- which is a property to test, not to assume.
  keep = np.ones(msa.shape[0], bool)
  keep[b] = False
  for k in ('msa', 'msa_mask', 'deletion_matrix'):
    if k in batch:
      batch[k] = np.asarray(batch[k])[keep]
  msa, mask = np.asarray(batch['msa']), np.asarray(batch['msa_mask']) > 0
  if 'num_alignments' in batch:
    batch['num_alignments'] = np.asarray(
        np.asarray(batch['num_alignments']) - 1,
        dtype=np.asarray(batch['num_alignments']).dtype)
  return _rebuild_profile(batch)
def _hf3_features(batch):
  """HelixFold3's featuriser where it departs from AF3's on the same tokens
  (stock-HelixFold3 comparison, vendor_native_parity dna / ligand_ccd / ion / ptm):
    * the atom NAME characters of every atom token -- ligand atoms, ions, the
      atoms of an atomised modified residue -- are blank (pipeline_aa_utils
      fills ref_atom_name_chars only for standard residues);
    * a ligand token's query MSA row reads UNK, not GAP.
  Only the name FEATURE is blanked: the layout keeps its names, which are what
  index the atoms (see _mask_atoms).
  """
  from alphafold3.constants import residue_names
  vocab = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP)
  gap, unk = vocab.index(residue_names.GAP), vocab.index(residue_names.UNK)
  ref_mask = np.asarray(batch['ref_mask']).astype(bool)
  atom_token = ref_mask.sum(axis=1) == 1
  if 'ref_atom_name_chars' in batch:
    chars = np.array(batch['ref_atom_name_chars'])
    chars[atom_token] = 0
    batch['ref_atom_name_chars'] = chars
  ligand = np.asarray(batch['is_ligand']).astype(bool).reshape(-1)
  if ligand.any() and 'msa' in batch:
    msa = np.array(batch['msa'])
    # every copy of the query row (AF3 builds one per block), so they still dedupe
    query = (msa[:, ~ligand] == msa[0, ~ligand]).all(-1)
    msa[np.ix_(query, ligand)] = unk
    batch['msa'] = msa
  return batch


def _hf3_profile(batch):
  """HelixFold3's profile of a protein or RNA token: the class frequencies over the MERGED
  MSA's rows -- paired block and every chain's unpaired block, gaps counted -- where AF3
  takes each chain's own rows (stock-HelixFold3 paired_msa: 1/73 steps against our 1/49).
  A DNA or ligand token's is the GAP one-hot. Runs after the MSA's final dedupe (which
  rebuilds the profile), on the rows the model reads."""
  # a DNA token's query row is its restype -- for a modified nucleotide the nucleic unknown,
  # which a DNA token reads as DN -- where ours carried the parent base
  dna = np.asarray(batch['is_dna']).astype(bool).reshape(-1)
  if dna.any():
    m = np.array(batch['msa'])
    m[0, dna] = np.asarray(batch['aatype']).reshape(-1)[dna]
    batch['msa'] = m
  msa = np.asarray(batch['msa'])
  live = np.asarray(batch['msa_mask']).astype(bool).any(-1)
  prof = np.array(batch['profile'])
  n_cls = prof.shape[-1]
  counts = np.zeros(msa.shape[1:] + (n_cls,), np.float64)
  rows = msa[live]
  for c in range(n_cls):
    counts[..., c] = (rows == c).sum(0)
  freq = counts / max(int(live.sum()), 1)
  keep = (np.asarray(batch['is_protein']).astype(bool) | np.asarray(batch['is_rna']).astype(bool)).reshape(-1)
  prof[keep] = freq[keep]
  # a DNA or ligand token's profile is the GAP one-hot: it has no MSA of its own
  from alphafold3.constants import residue_names
  gap = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP).index(residue_names.GAP)
  prof[~keep] = 0.0
  prof[~keep, gap] = 1.0
  batch['profile'] = prof.astype(np.asarray(batch['profile']).dtype)
  return batch


def _dna_gap_msa(batch):
  """OpenFold3 adds query rows for protein and RNA only (colabfold_msa_server): a DNA chain reads gap in every MSA row
  and a zero profile and deletion mean; a ligand token's profile is zero too (ours: a gap one-hot)."""
  from alphafold3.constants import residue_names
  dna = np.asarray(batch['is_dna']).astype(bool).reshape(-1)
  prof = np.array(batch['profile'])
  prof[dna | np.asarray(batch['is_ligand']).astype(bool).reshape(-1)] = 0.0
  batch['profile'] = prof
  if not dna.any():
    return batch
  msa = np.array(batch['msa'])
  msa[:, dna] = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP).index(residue_names.GAP)
  batch['msa'] = msa
  for k in ('deletion_matrix', 'deletion_mean'):
    v = np.array(batch[k])
    v[..., dna] = 0
    batch[k] = v
  if not any(np.asarray(batch[k]).any() for k in ('is_protein', 'is_rna') if k in batch):
    _dedupe_self_msa(batch)           # no protein or RNA: OF3's MSA is the one dummy row
  return batch


def _a3m_row_parser(rna=False):
  """parse(line): an a3m row's class per aligned column and the insertions (lower case) before each. rna: an RNA
  chain's letters, T read as U and any other letter the unknown nucleotide (atomworks'
  RNA_NUCLEOTIDE_ONE_LETTER_ASCII_TO_INT_LOOKUP_TABLE)."""
  import string
  from alphafold3.constants import residue_names
  vocab = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP)
  lut = np.full(256, vocab.index(residue_names.UNK), np.int32)
  for c in string.ascii_uppercase:
    if rna:
      lut[ord(c)] = vocab.index({'T': 'U'}.get(c, c) if c in 'ACGUT' else residue_names.UNK_NUCLEIC_ONE_LETTER)
    else:
      lut[ord(c)] = vocab.index(residue_names.PROTEIN_COMMON_ONE_TO_THREE.get(c, residue_names.UNK))
  lut[ord('-')] = vocab.index(residue_names.GAP)

  def parse(line):
    a = np.frombuffer(line.encode(), np.uint8)
    ins = (a >= ord('a')) & (a <= ord('z'))
    keep = np.flatnonzero(~ins)
    cum = np.concatenate([[0], np.cumsum(ins)])[keep]
    return lut[a[keep]], np.diff(np.concatenate([[0], cum]))
  return parse


def _set_msa(batch, msa, dele, real, gap, *, clip_deletions=True):
  """Writes a rebuilt MSA, every row live on the real tokens, over the batch's, padded with masked gap rows to the depth
  the batch had; returns that padding for the caller's other per-row features."""
  n_row = msa.shape[0]
  rows = max(n_row, np.asarray(batch['msa']).shape[0])
  pad = lambda x, v: np.concatenate([x, np.full((rows - n_row,) + x.shape[1:], v, x.dtype)]) if rows > n_row else x
  batch['msa'] = pad(msa, gap).astype(np.asarray(batch['msa']).dtype)
  batch['msa_mask'] = pad(np.broadcast_to(real, msa.shape), False).astype(np.asarray(batch['msa_mask']).dtype)
  if clip_deletions:
    dt = np.asarray(batch['deletion_matrix']).dtype
    lim = np.iinfo(dt).max if np.issubdtype(dt, np.integer) else np.inf
    batch['deletion_matrix'] = pad(np.minimum(dele, lim), 0).astype(dt)     # int8 as AF3's safe_cast_int8
  else:
    batch['deletion_matrix'] = pad(dele, 0).astype(np.int32)
  if 'num_alignments' in batch:
    batch['num_alignments'] = np.asarray(n_row, np.asarray(batch['num_alignments']).dtype)
  return pad


_BOLTZ_MAX_MSA_SEQS = 8192    # `boltz predict --max_msa_seqs`: parse_csv keeps this many unique rows per chain
_IF2_MAX_MSA_SEQS = 16384     # run_intellifold.py process_inputs(max_msa_seqs=16384): parse_a3m / parse_csv cap
_BOLTZ_MAX_PAIRS, _BOLTZ_MAX_TOTAL = 8192, 16384    # construct_paired_msa; inference max_seqs is const.max_msa_seqs


def _boltz_surviving_deletions(per_seq):
  """The deletions stock boltz's featuriser keeps, per sequence index -> per-residue counts.

  featurizerv2.construct_paired_msa maps deletions with

      for sequence in chain_msa.sequences:
          chain_deletions = chain_deletions[del_start:del_end]   # reassigns the array it slices
          for deletion_data in chain_deletions: deletions[(chain, seq_idx, res_idx)] = ...

  so after the first sequence the array is that sequence's slice, and every later slice indexes into it. The first
  sequence is the query, which has no insertions: the array empties and NO row keeps a deletion. Stock boltz-2 runs
  with zero deletion values and deletion mean (vendor_native_parity boltz2 deep_msa: deletion_mean 0.22 apart before
  this). Emulated literally, entries landing on the CURRENT sequence's index, not their owner's, as boltz keys them.
  """
  entries, bounds = [], []
  for k, d in enumerate(per_seq):
    nz = np.flatnonzero(d)
    bounds.append((len(entries), len(entries) + nz.size))
    entries += [(int(r), d[r]) for r in nz]
  arr, kept = entries, {}
  for k, (start, end) in enumerate(bounds):
    arr = arr[start:end]
    if arr:
      out = np.zeros_like(per_seq[k])
      for r, v in arr:
        if r < out.size:
          out[r] = v
      kept[k] = out
  return kept


def _boltz_msa(batch, fold_input, variant='boltz2'):
  """Boltz-2's MSA as `boltz predict` builds it from a chain's key,sequence CSV (query, paired rows keyed 1.., then
  the unpaired rows): parse_csv drops repeats of a sequence (gaps removed, insertions upper-cased) and stops at 8192
  rows; construct_paired_msa lays rows sharing a key across chains side by side (msa_paired 1 for those chains), fills
  the other chains of a paired row and then the unpaired rows from each chain's remaining sequences, to 16384. Its
  `visited` set never matches, so a paired sequence comes round again in the unpaired block, as in AF3. A chain
  without an MSA (ligand, nucleic, protein without alignments) has its query (UNK on a ligand) and then gaps. Profile
  and deletion mean are over every row, the latter of the deletion value (pi / 2) * arctan(d / 3) -- of the deletions
  boltz's mapping keeps, which is none (_boltz_surviving_deletions).

  variant='intellifold2': IntelliFold's fork of the same featuriser (intellifold/data/feature/featurizer.py) --
  its CLI parses up to 16384 rows per chain (run_intellifold.py max_msa_seqs); its deletion mapping slices each
  sequence's own deletions (every deletion kept, as AF3); the query row stays AF3's (its ligand rows are not UNK); and
  profile and deletion mean (raw counts) are PER CHAIN over the first `msa_valid_depths` rows of the paired MSA, that
  depth being the chain's own SEQUENCE count (prepare_msa_arrays), not its row count: with pairing the first rows
  hold the paired block and the tail of the chain's unpaired rows (and a shallower chain's gap rows) is not counted.
  Neither boltz's profile (every row) nor AF3's (the chain's unpaired MSA) -- vendor_native_parity intellifold2
  paired_msa: target_feat corr 0.9957 before this."""
  if2 = variant == 'intellifold2'
  import collections
  from alphafold3.common import folding_input as fi
  from alphafold3.constants import residue_names
  from alphafold3.data import parsers

  vocab = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP)
  gap, unk = vocab.index(residue_names.GAP), vocab.index(residue_names.UNK)
  parse = _a3m_row_parser()
  asym = np.asarray(batch['asym_id']).reshape(-1)
  resi = np.asarray(batch['residue_index']).reshape(-1)
  real = np.asarray(batch['seq_mask']).astype(bool).reshape(-1)
  lig = np.asarray(batch['is_ligand']).astype(bool).reshape(-1)
  query = np.asarray(batch['msa'])[0].copy()
  if not if2:
    query[lig & real] = unk
  max_seqs = _IF2_MAX_MSA_SEQS if if2 else _BOLTZ_MAX_MSA_SEQS
  asym_of = _chain_asym_ids(batch, fold_input)

  groups = {i: asym_of[str(c.id)] for i, c in enumerate(fold_input.chains)
            if str(c.id) in asym_of}
  chains = [i for i, group in groups.items() if (real & (asym == group)).any()]
  seqs = {}
  for i in chains:
    c = fold_input.chains[i]
    if not isinstance(c, fi.ProteinChain):
      continue
    paired = parsers.parse_fasta(c.paired_msa or '')[0][1:]
    unpaired = parsers.parse_fasta(c.unpaired_msa or '')[0][1:]
    if not paired and not unpaired:
      continue
    seen, rows = set(), []
    # the CSV's query row is the chain sequence as typed (a modified position keeps its letter)
    typed = getattr(c, '_sequence', c.sequence)
    # with a pair a3m, boltz's compute_msa keys the CSV's query 0 too (`keys = [idx for idx, s in enumerate(paired)]`),
    # so the query pairs across chains as a row of its own after row 0 (vendor_native_parity boltz2 paired_msa: 26
    # paired rows, ours 25 without it)
    for key, line in ([(0 if paired else None, typed)] + [(k + 1, r) for k, r in enumerate(paired)]
                      + [(None, r) for r in unpaired]):
      line = line.strip()
      flat = line.replace('-', '').upper()
      # compute_msa drops a paired row that is all gaps (`keys = [idx for idx, s in enumerate(paired) if s != "-" *
      # len(s)]`, boltz main.py and intellifold data_tools.py), keeping the other rows' keys; parse_csv itself keeps
      # the first all-gap row it meets, so an unpaired one stays
      if not line or flat in seen or (key not in (None, 0) and line == '-' * len(line)):
        continue
      seen.add(flat)
      rows.append((key, line))
      if len(rows) >= max_seqs:
        break
    seqs[i] = rows
  # construct_paired_msa
  taxonomy = {}
  for i in chains:
    for j, (key, _) in enumerate(seqs.get(i, ())):
      if key is not None:
        taxonomy.setdefault(key, []).append((i, j))
  taxonomy = sorted([v for v in taxonomy.values() if len(v) > 1], key=lambda v: len({i for i, _ in v}), reverse=True)
  available = {i: collections.deque(range(1, len(seqs.get(i, [None])))) for i in chains}
  pairing, is_paired = [{i: 0 for i in chains}], [{i: 1 for i in chains}]
  for pairs in taxonomy:
    occ = {}
    for i, j in pairs:
      occ.setdefault(i, []).append(j)
    for k in range(max(len(v) for v in occ.values())):
      row = {i: v[k % len(v)] for i, v in occ.items()}
      flag = {i: int(i in row) for i in chains}
      for i in chains:
        if i not in row:
          row[i] = available[i].popleft() if available[i] else -1
      pairing.append(row)
      is_paired.append(flag)
      if len(pairing) >= _BOLTZ_MAX_PAIRS:
        break
    if len(pairing) >= _BOLTZ_MAX_PAIRS:
      break
  left = max(len(v) for v in available.values())
  for _ in range(min(_BOLTZ_MAX_TOTAL - len(pairing), left)):
    pairing.append({i: available[i].popleft() if available[i] else -1 for i in chains})
    is_paired.append({i: 0 for i in chains})
  pairing, is_paired = pairing[:_BOLTZ_MAX_TOTAL], is_paired[:_BOLTZ_MAX_TOTAL]
  n_row, n_tok = len(pairing), asym.size
  msa = np.full((n_row, n_tok), gap, np.int32)
  dele = np.zeros((n_row, n_tok), np.float32)
  flag = np.zeros((n_row, n_tok), np.float32)
  msa[0] = query
  for i in chains:
    sel = np.flatnonzero(real & (asym == groups[i]))
    flag[:, sel] = np.asarray([p[i] for p in is_paired], np.float32)[:, None]
    if i not in seqs:
      continue
    col = _chain_sequence_indices(fold_input, fold_input.chains[i], resi[sel])
    idx = np.asarray([p[i] for p in pairing])
    kept = (dict(enumerate(parse(q)[1] for _, q in seqs[i])) if if2
            else _boltz_surviving_deletions([parse(q)[1] for _, q in seqs[i]]))
    # every row past the first that holds one of this chain's sequences -- the query too, which a keyed query pairs
    # into a row of its own
    for r in np.flatnonzero(idx >= 0)[np.flatnonzero(idx >= 0) > 0]:
      tok, d = parse(seqs[i][idx[r]][1])
      if tok.size > col.max():          # boltz indexes by residue; a row shorter than its chain is malformed, skip it
        msa[r, sel] = tok[col]
        dele[r, sel] = kept.get(int(idx[r]), np.zeros_like(d))[col]
  n_cls = np.asarray(batch['profile']).shape[-1]
  if if2:
    profile = np.zeros((n_tok, n_cls), np.float32)
    del_mean = np.zeros(n_tok, np.float32)
    for i in chains:
      sel = np.flatnonzero(real & (asym == groups[i]))
      depth = len(seqs.get(i, [None]))      # msa_valid_depths: the chain's own sequence count, not its rows
      sub = np.minimum(msa[:depth][:, sel], n_cls - 1)
      profile[sel] = (np.arange(n_cls) == sub[..., None]).mean(0)
      del_mean[sel] = dele[:depth][:, sel].mean(0)
    pad = _set_msa(batch, msa, dele, real, gap, clip_deletions=False)
    batch['msa_paired'] = pad(flag, 0)
    batch['profile'] = profile.astype(np.asarray(batch['profile']).dtype)
    batch['deletion_mean'] = del_mean.astype(np.asarray(batch['deletion_mean']).dtype)
    return batch
  counts = np.bincount((np.arange(n_tok) * n_cls + np.minimum(msa, n_cls - 1)).ravel(),
                       minlength=n_tok * n_cls).reshape(n_tok, n_cls).astype(np.float32)
  pad = _set_msa(batch, msa, dele, real, gap)
  batch['msa_paired'] = pad(flag, 0)
  batch['profile'] = (counts / n_row).astype(np.asarray(batch['profile']).dtype)
  batch['deletion_mean'] = ((np.pi / 2) * np.arctan(dele / 3.0)).mean(0).astype(np.asarray(batch['deletion_mean']).dtype)
  return batch


_RF3_MAX_MSA_SEQS = 10000      # rf3 build_af3_transform_pipeline max_msa_sequences and n_msa


def _rf3_join_by_tax_id(msas, gap):
  """atomworks join_multiple_msas_by_tax_id(dense=True) over per-entity MSAs (dicts of msa, ins, tax_ids, padded;
  query first, its TaxID 'query'): returns each entity's columns of the joined MSA, in the order given.

  The entities are joined left to right. Each join keeps the rows whose TaxID both sides share (never ''), ordered by
  (is the query's TaxID, TaxID as a string, identity to the query) all descending -- ties in reverse row order, as
  the reversed lexsort leaves them -- and a TaxID's k-th copy pairs with the other side's k-th; the rest are unpaired.
  Dense: the rows paired in any join come first; each entity's never-paired rows, less those all gap in its own
  columns, follow in file order, stacked side by side and padded (gap, marked padded) to the deepest entity."""
  def matched(m, shared):
    idx = np.flatnonzero(np.isin(m['tax_ids'], shared))
    tax = m['tax_ids'][idx]
    sim = (m['msa'][idx] == m['msa'][0:1]).mean(axis=1)
    return idx[np.lexsort((sim, tax, (tax == m['tax_ids'][0]).astype(int)))[::-1]]

  def numbered(tax):
    seen = {}
    out = []
    for t in tax:
      out.append('%s_%d' % (t, seen.get(t, 0)))
      seen[t] = seen.get(t, 0) + 1
    return np.array(out)

  def join(a, b):
    shared = a['tax_ids'][np.isin(a['tax_ids'], b['tax_ids'])]
    shared = shared[shared != '']
    ia, ib = matched(a, shared), matched(b, shared)
    na, nb = numbered(a['tax_ids'][ia]), numbered(b['tax_ids'][ib])
    ia, ib = ia[np.isin(na, nb)], ib[np.isin(nb, na)]
    ua = np.setdiff1d(np.arange(a['msa'].shape[0]), ia)
    ub = np.setdiff1d(np.arange(b['msa'].shape[0]), ib)
    la, lb = a['msa'].shape[1], b['msa'].shape[1]
    def stack(key, fill_val, dtype):
      return np.concatenate([
          np.concatenate([a[key][ia], b[key][ib]], axis=1),
          np.concatenate([a[key][ua], np.full((ua.size, lb), fill_val, dtype)], axis=1),
          np.concatenate([np.full((ub.size, la), fill_val, dtype), b[key][ub]], axis=1)])
    any_a = a.get('any_paired', np.zeros(a['msa'].shape[0], bool))
    return dict(msa=stack('msa', gap, a['msa'].dtype), ins=stack('ins', 0, a['ins'].dtype),
                padded=stack('padded', True, bool),
                tax_ids=np.concatenate([a['tax_ids'][ia], a['tax_ids'][ua], b['tax_ids'][ub]]),
                any_paired=np.concatenate([np.ones(ia.size, bool), any_a[ua], np.zeros(ub.size, bool)]))

  out = msas[0]
  for b in msas[1:]:
    out = join(out, b)
  paired = out['any_paired']
  bounds = np.cumsum([0] + [m['msa'].shape[1] for m in msas])
  blocks = []
  for lo, hi in zip(bounds[:-1], bounds[1:]):
    keep = ~np.all(out['msa'][~paired, lo:hi] == gap, axis=1)
    blocks.append((out['msa'][~paired, lo:hi][keep], out['ins'][~paired, lo:hi][keep]))
  depth = max(m.shape[0] for m, _ in blocks)
  result = []
  for (lo, hi), (m, i) in zip(zip(bounds[:-1], bounds[1:]), blocks):
    extra = depth - m.shape[0]
    result.append(dict(
        msa=np.concatenate([out['msa'][paired, lo:hi], m, np.full((extra, hi - lo), gap, m.dtype)]),
        ins=np.concatenate([out['ins'][paired, lo:hi], i, np.zeros((extra, hi - lo), i.dtype)]),
        padded=np.concatenate([out['padded'][paired, lo:hi], np.zeros(m.shape, bool), np.ones((extra, hi - lo), bool)]),
        # add_residue_is_paired_feature: a paired row's own (unpadded) residues; the query row is set by the caller
        is_paired=np.concatenate([~out['padded'][paired, lo:hi], np.zeros((depth, hi - lo), bool)])))
  return result


def _rf3_msa(batch, fold_input):
  """RoseTTAFold3's MSA as atomworks builds it from one a3m per protein or RNA entity (query, paired rows, unpaired rows):
  parse_a3m keeps the first 10000 sequences, no deduplication. One entity with an MSA is used as read. Several are
  joined by TaxID as atomworks' join_multiple_msas_by_tax_id(dense=True) does (_rf3_join_by_tax_id): the queries and
  the rows whose TaxIDs are shared pair, the rest of each entity's rows lose those all gap in its own columns and are
  stacked side by side, padded with gaps. pairedMsa row r pairs with row r of every other chain, keyed 900000+r -
  ColabFold's MMseqs2 pairing, row r one organism in every chain - and an unpaired row pairs nothing: a header's
  `TaxID=N` is not read (every model takes ColabFold's pairs as given, 2026-12-05). A chain without an MSA has its query (restype)
  and then padding. Profile and insertion mean count non-padded rows only; the insertion mean is the mean raw count
  through 2/pi * arctan(mean / 3) (featurize_msa_like_af3: ins_mean = transform_ins_counts(ins_mean), msa.py:866).
  Every row is kept: a homolog identical to the query once its insertions are stripped is still a row (and a paired
  one), so the query-row dedupe that rf3's dedupe_self_msa asks for applies only when this did not build the MSA."""
  from alphafold3.common import folding_input as fi
  from alphafold3.constants import residue_names
  from alphafold3.data import parsers

  vocab = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP)
  gap, unk = vocab.index(residue_names.GAP), vocab.index(residue_names.UNK)
  parse = _a3m_row_parser()
  rna_parse = _a3m_row_parser(rna=True)
  asym = np.asarray(batch['asym_id']).reshape(-1)
  resi = np.asarray(batch['residue_index']).reshape(-1)
  real = np.asarray(batch['seq_mask']).astype(bool).reshape(-1)
  query = np.asarray(batch['msa'])[0].copy()
  aatype = np.asarray(batch['aatype']).reshape(-1)
  # entities with an MSA, in chain order: (sequence, paired, unpaired) -> (classes, insertions, TaxIDs), query first
  entity_msa, chain_entity = {}, {}
  for i, c in enumerate(fold_input.chains):
    rna = isinstance(c, fi.RnaChain)
    if not (rna or isinstance(c, fi.ProteinChain)):
      continue                  # atomworks loads an alignment for a protein or an RNA chain (msa.py:270-287)
    p_seq, p_desc = parsers.parse_fasta(getattr(c, 'paired_msa', None) or '')
    u_seq, u_desc = parsers.parse_fasta(c.unpaired_msa or '')
    if len(p_seq) < 2 and len(u_seq) < 2:
      continue
    # atomworks' entity is the chain's residue NAMES, so a copy carrying a modified residue is an entity of its own
    # (and is joined to, i.e. pairs with, its unmodified copies), and a protein never shares an entity with an RNA
    # chain spelling the same letters
    mods = tuple(sorted((str(code), int(pos)) for code, pos in
                        (getattr(c, 'ptms', None) or getattr(c, 'modifications', None) or ())))
    key = (type(c).__name__, c.sequence, mods, getattr(c, 'paired_msa', None), c.unpaired_msa)
    if key not in entity_msa:
      # a paired row with no aligned residue is ColabFold's placeholder for an organism this chain lacks: atomworks
      # has no such row (a missing species, msa.py:1164), so it is neither counted nor paired
      rows = [(s.strip(), str(900000 + r) if r else '') for r, (s, d) in enumerate(zip(p_seq, p_desc))
              if any('A' <= ch <= 'Z' for ch in s)]
      rows += [(s.strip(), '') for s, d in list(zip(u_seq, u_desc))[1 if rows else 0:]]
      rows = [(s, t) for s, t in rows if s] or [(c.sequence, '')]
      rows = rows[:_RF3_MAX_MSA_SEQS]
      parsed = [(rna_parse if rna else parse)(s) for s, _ in rows]
      width = max(len(t) for t, _ in parsed)
      msa_e = np.full((len(rows), width), gap, np.int32)
      ins_e = np.zeros((len(rows), width), np.float32)
      for r, (t, d) in enumerate(parsed):
        msa_e[r, :t.size], ins_e[r, :t.size] = t, d
      tax = np.array(['query'] + [t for _, t in rows[1:]])
      entity_msa[key] = dict(msa=msa_e, ins=ins_e, tax_ids=tax, padded=np.zeros(msa_e.shape, bool),
                             is_paired=np.zeros(msa_e.shape, bool))
    chain_entity[i] = key
  if len(entity_msa) > 1:
    entity_msa = dict(zip(entity_msa, _rf3_join_by_tax_id(list(entity_msa.values()), gap)))
  # rows past the query: (classes, insertions, padded, paired across chains) per entity
  entity_rows = {k: list(zip(v['msa'][1:], v['ins'][1:], v['padded'][1:], v['is_paired'][1:]))
                 for k, v in entity_msa.items()}
  n_row = 1 + max([len(v) for v in entity_rows.values()], default=0)
  n_tok = asym.size
  msa = np.full((n_row, n_tok), gap, np.int32)
  dele = np.zeros((n_row, n_tok), np.float32)
  padded = np.ones((n_row, n_tok), bool)
  padded[0] = False
  # RF3's msa_stack[..., 34] (residue_is_paired): the whole query row once any chain has an alignment, and a row paired
  # across chains on its own chains' residues; 0 elsewhere, and everywhere on the query-only path
  is_paired = np.zeros((n_row, n_tok), np.float32)
  is_paired[0] = float(bool(entity_rows))
  msa[0] = np.where(query == gap, aatype, query)     # a token with no alignment reads its own restype in row 0
  # an atomised residue (several tokens on one residue) is a ligand to atomworks: no alignment, and UNK in row 0
  # unless it is a standard residue (atomised for a bond to a ligand), which keeps its own letter
  _, inv, cnt = np.unique(np.stack([asym, resi]), axis=1, return_inverse=True, return_counts=True)
  atomised = real & (cnt[inv.reshape(-1)] > 1)
  layout = batch.get('token_atoms_layout')
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  if layout is not None and atomised.any():
    from alphafold3.model.pipeline import chiral_features
    standard = chiral_features._standard_residues()
    amask = np.asarray(batch['ref_mask']).astype(bool)
    for t in np.flatnonzero(atomised):
      a = np.flatnonzero(amask[t])
      if not a.size or str(layout.res_name[t, a[0]]) not in standard:
        msa[0, t] = unk
  asym_of = _chain_asym_ids(batch, fold_input)
  for i, key in chain_entity.items():
    grp = asym_of.get(str(fold_input.chains[i].id))
    if grp is None:
      continue                  # the cleaning dropped this chain
    sel = np.flatnonzero(real & (asym == grp) & ~atomised)
    if not sel.size:
      continue                  # every residue atomised: a ligand to atomworks, no MSA columns (msa.py:671-674)
    col = _chain_sequence_indices(fold_input, fold_input.chains[i], resi[sel])
    for r, (tok, d, pad, pair) in enumerate(entity_rows[key], start=1):
      if tok.size > col.max():
        msa[r, sel], dele[r, sel] = tok[col], d[col]
        padded[r, sel], is_paired[r, sel] = pad[col], pair[col]
      else:
        padded[r, sel] = False
  live = ~padded
  n_cls = np.asarray(batch['profile']).shape[-1]
  counts = np.bincount((np.arange(n_tok) * n_cls + np.minimum(msa, n_cls - 1))[live],
                       minlength=n_tok * n_cls).reshape(n_tok, n_cls).astype(np.float32)
  n_live = np.maximum(live.sum(0), 1)
  pad = _set_msa(batch, msa, dele, real, gap)
  batch['msa_paired'] = pad(is_paired, 0)
  batch['profile'] = (counts / n_live[:, None]).astype(np.asarray(batch['profile']).dtype)
  batch['deletion_mean'] = ((2 / np.pi) * np.arctan((dele * live).sum(0) / n_live / 3.0)).astype(
      np.asarray(batch['deletion_mean']).dtype)
  return batch


def _ccd_restype(batch, fold_input, *, dna_unknown=False):
  """Protenix's restype for a non-standard residue (add_cano_seq_resname): the CCD one_letter_code read for the
  residue's own CCD type (peptide -> the amino acid or UNK, DNA -> D + letter or DN, RNA -> letter or N, else UNK), where
  AF3 takes the CCD parent -- PCA is GLN there (one letter Q), GLU here (parent GLU)."""
  from alphafold3.constants import chemical_components, residue_names
  layout = batch.get('token_atoms_layout')
  if layout is None or 'aatype' not in batch:
    return batch
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  ccd = chemical_components.Ccd(user_ccd=getattr(fold_input, 'user_ccd', None) if fold_input is not None else None)
  standard = _standard_residue_names()
  vocab = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP)
  amask = np.asarray(batch['ref_mask']).astype(bool)
  aatype = np.array(batch['aatype'], copy=True)
  cache = {}
  for t in range(aatype.shape[0]):
    a = np.flatnonzero(amask[t])
    if not a.size:
      continue
    name = str(layout.res_name[t, a[0]])
    if name in standard:
      continue
    if name not in cache:
      entry = ccd.get(name) or {}
      kind = ''.join(entry.get('_chem_comp.type', ())).upper()
      one = ''.join(entry.get('_chem_comp.one_letter_code', ())).strip()
      one = one if len(one) == 1 and one != '?' else ''
      if 'PEPTIDE' in kind and kind != 'PEPTIDE-LIKE':
        res = residue_names.PROTEIN_COMMON_ONE_TO_THREE.get(one, residue_names.UNK)
      elif 'DNA' in kind:
        res = 'D' + one if 'D' + one in vocab else residue_names.UNK_DNA
        if dna_unknown and res == residue_names.UNK_DNA:
          res = residue_names.UNK_NUCLEIC_ONE_LETTER
      elif 'RNA' in kind:
        res = one if one in ('A', 'G', 'C', 'U') else residue_names.UNK_RNA
      else:
        res = residue_names.UNK
      cache[name] = vocab.index(res) if res in vocab else vocab.index(residue_names.UNK)
    aatype[t] = cache[name]
  batch['aatype'] = aatype.astype(np.asarray(batch['aatype']).dtype)
  return batch


def _unresolved_leaving_atoms(batch, fold_input):
  """chai: a ligand's leaving group at a declared bond stays a token it does not place.

  The atom keeps its reference features (in the atom encoder, as chai's atom_ref_mask) but is not a predicted atom
  (chai's atom_exists_mask false), so its predicted-atom mask goes to zero; the polymer side's leaving atoms are
  dropped outright (ccd_leaving_atoms='polymer'). Measured on stock chai: NAG on an Asn keeps O1 as token 27,
  atom_ref_mask true, atom_exists false.
  """
  from alphafold3.constants import chemical_components, mmcif_names
  from alphafold3.model.pipeline import structure_cleaning
  pairs = getattr(fold_input, 'covalent_bond_pairs',
                  getattr(fold_input, 'bonded_atom_pairs', None)) or ()
  layout = batch.get('token_atoms_layout')
  if not pairs or layout is None or 'pred_dense_atom_mask' not in batch:
    return batch
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  ligand = {str(c.id) for c in fold_input.chains if type(c).__name__ == 'Ligand'}
  res_name_of = {}
  for c, r, n in zip(layout.chain_id.ravel(), layout.res_id.ravel(), layout.res_name.ravel()):
    if c:
      res_name_of.setdefault((str(c), int(r)), str(n))
  ccd = chemical_components.Ccd(user_ccd=getattr(fold_input, 'user_ccd', None))
  drop = structure_cleaning.declared_bond_leaving_atoms(pairs, res_name_of, ccd)
  mask = np.array(batch['pred_dense_atom_mask'], copy=True)
  for (chain, res), names in drop.items():
    if chain not in ligand:
      continue
    hit = (layout.chain_id == chain) & (layout.res_id == res) & np.isin(layout.atom_name, list(names))
    mask[hit] = 0
  batch['pred_dense_atom_mask'] = mask.astype(np.asarray(batch['pred_dense_atom_mask']).dtype)
  return batch


def _declared_bond_charge(batch, fold_input):
  """RF3's formal charges at a declared bond, as atomworks' link chemistry leaves them (rf3_link_chemistry).

  atomworks 3.0.4 (what `pip install rc-foundry` 1.0.0 resolves, its pin `atomworks[ml]>=3.0.2,<3.1`) builds each component from its CCD
  entry with hydrogens, adds the declared bonds, and runs io/utils/link_chemistry.py resolve_link_chemistry: leaving
  groups go, lost bond orders come back on a terminal O/S/N, hydrogens are displaced, and a TABLE of transitions sets
  the charges. Measured against stock RF3 (rc-foundry 1.0.0 + atomworks 3.0.4; 3.1.0 reads the same): an N-glycosylated Asn ND2 gives up a
  hydrogen and stays 0 (the earlier `bond degree - valence` rule read +1, atomworks 2.2.1's behaviour); a
  heavy-atom-only ligand carbon that loses a leaving O stays 0 (that rule read -2); a cacodylate bonded at AS gives
  O1's double bond to O2, which goes -1 -> 0; ATP's PG bonded to Lys NZ makes O1G -1. A metal coordination bond takes
  no part (link_chemistry._get_inter_residue_bonds drops BondType.COORDINATION), and one pair given twice is one bond.
  """
  from alphafold3.common import folding_input as fi
  from alphafold3.constants import chemical_components
  from alphafold3.model.pipeline import rf3_link_chemistry as lc
  pairs = getattr(fold_input, 'bonded_atom_pairs', None) or ()
  layout = batch.get('token_atoms_layout')
  if not pairs or layout is None or 'ref_charge' not in batch:
    return batch
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  types = getattr(fold_input, 'bonded_atom_types', None) or ('covale',) * len(pairs)
  orders = getattr(fold_input, 'bonded_atom_orders', None) or ('sing',) * len(pairs)
  ccd = chemical_components.Ccd(user_ccd=getattr(fold_input, 'user_ccd', None))
  chains = {str(c.id): c for c in fold_input.chains}
  amask = np.asarray(batch['ref_mask']).astype(bool)

  def res_name(chain, res):
    where = np.argwhere((layout.chain_id == chain) & (layout.res_id == res) & (layout.res_name != ''))
    return str(layout.res_name[tuple(where[0])]) if len(where) else None

  residues, index = [], {}

  def residue(chain, res):
    """the residue's index in `residues`, its CCD graph added (None: not in the batch)"""
    key = (chain, res)
    if key not in index:
      name, c = res_name(chain, res), chains.get(chain)
      entry = ccd.get(name) if name else None
      if not entry or c is None:
        index[key] = None
        return None
      polymer = not isinstance(c, fi.Ligand)
      nucleic = isinstance(c, (fi.RnaChain, fi.DnaChain))
      first, last = ('P', "O3'") if nucleic else ('N', 'C')
      ends = ((first,) if polymer and res > 1 else ()) + ((last,) if polymer and res < len(c.sequence) else ())
      index[key] = len(residues)
      residues.append(lc.residue_from_ccd(name, entry, finite=not polymer, polymer_atoms=ends))
    return index[key]

  links = []

  def atom(r, name):
    names = residues[r].names
    return names.index(name) if name in names else None

  for pair, kind, order in zip(pairs, types, orders):
    if kind == 'metalc':
      continue
    (ca, ra, aa), (cb, rb, ab) = ((str(x[0]), int(x[1]), str(x[2])) for x in pair)
    if (ca, ra) == (cb, rb):
      continue                  # an intra-residue bond is no link (atomworks' _get_inter_residue_bonds)
    ia, ib = residue(ca, ra), residue(cb, rb)
    if ia is None or ib is None:
      continue                  # not in the batch (cleaning dropped it) or a SMILES ligand: no CCD graph, as before
    xa, xb = atom(ia, aa), atom(ib, ab)
    if xa is None or xb is None:
      raise ValueError('rosettafold3: a declared bond names %s/%d/%s - %s/%d/%s, an atom its component does not have'
                       % (ca, ra, aa, cb, rb, ab))
    # atomworks' struct_conn orders (bonds.py): sing..quad kept, '?' / '.' inferred from the CCD, anything else
    # (arom, delo, pi, poly) refused -- "Unsupported struct_conn bond order"
    explicit = {'sing': 1, 'doub': 2, 'trip': 3, 'quad': 4}
    if order in explicit:
      value = explicit[order]
    elif order in ('?', '.', ''):
      value = lc.infer_link_order((residues[ia], aa), (residues[ib], ab))
    else:
      raise ValueError('rosettafold3: bond order %r on %s/%d/%s - %s/%d/%s is not one atomworks takes (sing, doub, '
                       'trip, quad, or ? / . to infer it)' % (order, ca, ra, aa, cb, rb, ab))
    links.append(((ia, xa), (ib, xb), value))
  if not links:
    return batch
  # the polymer links of every linked polymer residue: the leaving groups they take (H2, OXT) are part of the product
  for (chain, res), r in list(index.items()):
    if r is None:
      continue
    c = chains[chain]
    if isinstance(c, fi.Ligand):
      continue
    nucleic = isinstance(c, (fi.RnaChain, fi.DnaChain))
    first, last = ('P', "O3'") if nucleic else ('N', 'C')
    for other, mine, theirs in ((res - 1, first, last), (res + 1, last, first)):
      if not 1 <= other <= len(c.sequence):
        continue
      q = residue(chain, other)
      if q is None:
        continue
      x, y = atom(r, mine), atom(q, theirs)
      if x is not None and y is not None:
        links.append(((r, x), (q, y), 1))
  changed = lc.link_product_charges(residues, links)
  charge = np.array(batch['ref_charge'], copy=True)
  for (chain, res), r in index.items():
    if r is None:
      continue
    for (rr, name), value in changed.items():
      if rr != r:
        continue
      where = np.argwhere(amask & (layout.chain_id == chain) & (layout.res_id == res) & (layout.atom_name == name))
      for t, s in where:
        charge[t, s] = value
  batch['ref_charge'] = charge.astype(np.asarray(batch['ref_charge']).dtype)
  return batch


def _dedupe_self_msa(batch, query_once=False):
  """ESMFold2's self-MSA is the query ONCE, not the query twice.

  AF3 concatenates a paired and an unpaired MSA, and each one begins with the
  query -- so a chain with no alignments at all arrives with `num_alignments 2`
  and two IDENTICAL unmasked rows. Native ESMFold2's own featuriser emits a
  depth-1 MSA for that input: its dump carries `feat.msa` at (1, 1, 68), and
  `esmfold2_reference.self_msa` is the query alone.

  Two identical rows are NOT free, even though an outer-product MEAN over
  duplicates is unchanged. Measured on 6MRR at one pass: the trunk's MSA
  injection reads std 619.2 against native's 593.9 (corr 0.998823), and feeding
  the reference the same duplicated row reproduces our number to 3.7e-07 --
  which is what identified the depth, rather than the encoder, as the
  difference. The pair-weighted averaging and the row transition are what make
  it depth-sensitive.

  IT FIRES ONLY ON A SELF-MSA -- one where EVERY live row is the query. With a
  real alignment the duplicate is NOT ours to drop: protenix builds a paired and
  an unpaired MSA exactly as AF3 does, so its own batch for a 4-row a3m carries
  FIVE rows (paired query, unpaired query, three homologs). The depth-1
  behaviour these vendors show is the NO-ALIGNMENT case, where their pipelines
  skip the MSA path and synthesise a single dummy row.

  Getting that wrong is expensive and quiet: dropping the duplicate alongside a
  real MSA cost 2.3 A on ubiquitin (ours 4.024 against native's 1.704, both
  stable across processes), and the earlier version of this docstring asserted
  the opposite -- "a real alignment whose first row happens to be the query is
  left alone" -- while the code dropped it anyway.
  """
  if 'msa' not in batch:
    return batch                      # a partial batch, as the unit tests build
  msa = np.asarray(batch['msa'])
  mask = np.asarray(batch['msa_mask'])
  live = np.flatnonzero(mask.any(-1))
  if live.size < 2:
    return batch
  a, b = live[0], live[1]
  if not np.array_equal(msa[a], msa[b]):
    return batch
  # query_once: ESMFold2 builds its MSA from the a3m alone, so beside a real alignment too the query appears once
  if not query_once and not all(np.array_equal(msa[a], msa[i]) for i in live[1:]):
    return batch                      # a real alignment: not a self-MSA
  m = mask.copy()
  m[b] = False
  batch['msa_mask'] = m
  if 'num_alignments' in batch:
    batch['num_alignments'] = np.asarray(
        np.asarray(batch['num_alignments']) - 1, dtype=np.asarray(
            batch['num_alignments']).dtype)
  return batch


def _esm_deletion_mean(batch):
  """ESMFold2's deletion_mean is the mean over MSA rows of its deletion VALUE, (pi / 2) * arctan(d / 3), not of the counts."""
  if 'deletion_matrix' not in batch or 'deletion_mean' not in batch:
    return batch
  live = np.asarray(batch['msa_mask']).any(-1)
  if not live.any():
    return batch
  value = (np.pi / 2) * np.arctan(np.asarray(batch['deletion_matrix'], np.float32)[live] / 3.0)
  batch['deletion_mean'] = value.mean(0).astype(np.asarray(batch['deletion_mean']).dtype)
  return batch


def _complex_msa_profile(batch, unk=20):
  """ESMFold2's profile is a mean over the whole complex MSA, where a chain without an MSA has its query (UNK on a ligand) in row 0 and gaps below."""
  if 'msa' not in batch:
    return batch
  from alphafold3.cpp import msa_profile
  msa = np.asarray(batch['msa']).copy()
  live = np.flatnonzero(np.asarray(batch['msa_mask']).any(-1))
  if live.size == 0:
    return batch
  lig = np.flatnonzero(np.asarray(batch['is_ligand']).astype(bool) & np.asarray(batch['seq_mask']).astype(bool))
  msa[live[0], lig] = unk
  batch['msa'] = msa.astype(np.asarray(batch['msa']).dtype)
  if 'profile' in batch:
    n = np.asarray(batch['profile']).shape[-1]
    batch['profile'] = msa_profile.compute_msa_profile(msa=np.minimum(msa[live], n - 1), num_residue_types=n).astype(np.float32)
  return batch


def _native_nonprotein_msa(batch, unk=20, gap=21):
  """OpenDDE's MSA on non-protein tokens: a ligand reads UNK in every row and profile, a nucleic chain's all-gap rows repeat its query."""
  if 'msa' not in batch:
    return
  msa = np.asarray(batch['msa']).copy()
  mask = np.asarray(batch['msa_mask']).copy()
  live = np.flatnonzero(mask.any(-1))
  lig = np.asarray(batch['is_ligand']).astype(bool)
  nuc = (np.asarray(batch['is_rna']) | np.asarray(batch['is_dna'])).astype(bool)
  real = np.asarray(batch['seq_mask']).astype(bool)
  asym = np.asarray(batch['asym_id'])
  cols = np.flatnonzero(lig & real)
  msa[np.ix_(live, cols)] = unk
  mask[np.ix_(live, cols)] = True
  for a in np.unique(asym[nuc & real]):
    c = np.flatnonzero((asym == a) & nuc & real)
    rows = live[(msa[np.ix_(live, c)] == gap).all(-1)]
    msa[np.ix_(rows, c)] = msa[live[0], c]
    mask[np.ix_(rows, c)] = True
  if 'profile' in batch:
    profile = np.asarray(batch['profile']).copy()
    profile[cols] = 0.0
    profile[cols, unk] = 1.0
    batch['profile'] = profile
  batch['msa'] = msa.astype(np.asarray(batch['msa']).dtype)
  batch['msa_mask'] = mask
  return batch


def _unknown_masked(batch, unk=20, gap=21, unk_nucleic=30):
  """OpenDDE 2.0.0's unknown polymer residue (UNK, N, DN): a masked position, its identity cleared.

  data/design/model_view.py sanitize_masked_external_features, run on every inference batch
  (data/inference/featurizer.py): at a protein, RNA or DNA token whose residue is the unknown one, every MSA row is
  GAP but the query's, which keeps its unknown; the profile is rebuilt from that column (msa_mask-weighted, as there);
  deletions and the deletion mean are zero; a template's restype is UNK at a protein position, and every template's
  atoms are gone there. 1.1.0 kept the alignment's letters, as AF3 does. The atoms are the backbone alone
  (sanitize_unknown_residue_atoms: N CA C O, or a nucleotide's sugar-phosphate) - for a protein that is ccd_unk off,
  AF3's own GLY-shaped UNK.
  """
  if 'msa' not in batch or 'aatype' not in batch:
    return batch
  aatype = np.asarray(batch['aatype']).reshape(-1)
  real = np.asarray(batch['seq_mask']).astype(bool).reshape(-1)
  layout = batch.get('token_atoms_layout')
  if layout is not None:
    layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
    ref_mask = batch.get('ref_mask')
    if ref_mask is not None:
      ref_mask_b = np.asarray(ref_mask).astype(bool)
      first_atom = np.argmax(ref_mask_b, axis=1)
      has_atom = ref_mask_b.any(axis=1)
      res_name = np.where(
          has_atom,
          layout.res_name[np.arange(aatype.size), first_atom].astype(str),
          '',
      )
    else:
      res_name = np.asarray(layout.res_name[:, 0], dtype=str).reshape(-1)
    protein = np.asarray(batch['is_protein']).astype(bool).reshape(-1) & (res_name == 'UNK')
    nucleic = (
        (np.asarray(batch['is_rna']).astype(bool).reshape(-1) & (res_name == 'N'))
        | (np.asarray(batch['is_dna']).astype(bool).reshape(-1) & (res_name == 'DN'))
    )
  else:
    protein = np.asarray(batch['is_protein']).astype(bool).reshape(-1) & (aatype == unk)
    nucleic = ((np.asarray(batch['is_rna']) | np.asarray(batch['is_dna'])).astype(bool).reshape(-1)
               & (aatype == unk_nucleic))
  cols = np.flatnonzero((protein | nucleic) & real)
  if not cols.size:
    return batch
  msa = np.array(batch['msa'], copy=True)
  mask = np.asarray(batch['msa_mask'])
  msa[:, cols] = gap
  msa[0, cols] = aatype[cols]
  batch['msa'] = msa
  if 'profile' in batch:
    profile = np.array(batch['profile'], copy=True)
    weight = mask[:, cols].astype(np.float32)
    count = np.zeros((cols.size, profile.shape[-1]), np.float32)
    for j in range(cols.size):
      np.add.at(count[j], msa[:, cols[j]], weight[:, j])
    profile[cols] = (count / np.maximum(weight.sum(0), 1.0)[:, None]).astype(profile.dtype)
    batch['profile'] = profile
  if 'deletion_matrix' in batch:
    dele = np.array(batch['deletion_matrix'], copy=True)
    dele[:, cols] = 0
    batch['deletion_matrix'] = dele
  if 'deletion_mean' in batch:
    mean = np.array(batch['deletion_mean'], copy=True)
    mean[cols] = 0
    batch['deletion_mean'] = mean
  if 'template_aatype' in batch:
    taa = np.array(batch['template_aatype'], copy=True)
    taa[:, np.flatnonzero(protein & real)] = unk
    batch['template_aatype'] = taa
  for key in ('template_atom_mask', 'template_atom_positions'):
    if key in batch:
      v = np.array(batch[key], copy=True)
      v[:, cols] = 0
      batch[key] = v
  return batch


def _protein_lm_indices(batch, fold_input=None):
  """Return protein token indices, their source LM rows, and source row count.

  Towers concatenate one row per protein residue in input-chain order. Cleaning
  can reorder or remove chains, and atomisation repeats a residue across tokens.
  Resolve both by chain ID and input residue numbering. Without fold_input, retain
  the legacy contract: LM residues already follow the batch's chain order.
  """
  idxs = np.flatnonzero(np.asarray(batch['is_protein']).astype(bool))
  asym = np.asarray(batch['asym_id']).reshape(-1)[idxs]
  resi = np.asarray(batch['residue_index']).reshape(-1)[idxs]
  if fold_input is None:
    rank, order = {}, []
    for key in zip(asym.tolist(), resi.tolist()):
      order.append(rank.setdefault(key, len(rank)))
    return idxs, np.asarray(order, np.int64), len(rank)

  from alphafold3.common import folding_input as fi
  asym_of = _chain_asym_ids(batch, fold_input)
  sources, offset = {}, 0
  for chain in fold_input.chains:
    if not isinstance(chain, fi.ProteinChain):
      continue
    length = len(chain.sequence)
    group = asym_of.get(str(chain.id))
    if group is not None:
      numbering = (fold_input.residue_numbering or {}).get(chain.id, range(1, length + 1))
      sources[group] = {int(residue): offset + i for i, residue in enumerate(numbering)}
    # Dropped chains still occupy rows in the tower's concatenated output.
    offset += length
  order = []
  for group, residue in zip(asym.tolist(), resi.tolist()):
    if group not in sources:
      raise ValueError(f'no input protein chain for batch asym_id {group}')
    if residue not in sources[group]:
      raise ValueError(f'residue {residue} absent from input protein chain {group}')
    order.append(sources[group][residue])
  return idxs, np.asarray(order, np.int64), offset


def _attach_esm(batch, esm, fold_input=None):
  """Put ESM2 residue embeddings on protein tokens, zero elsewhere.

  With fold_input, rows follow its protein chains, as esm.embed produces them.
  Otherwise rows must already follow batch order; legacy per-token rows are
  also accepted. Atomised tokens share their parent residue's row.
  """
  rows = np.asarray(esm, np.float32)
  is_protein = np.asarray(batch['is_protein']).astype(bool)
  out = np.zeros(is_protein.shape + (rows.shape[-1],), np.float32)
  idxs, order, n_residues = _protein_lm_indices(batch, fold_input)
  if len(rows) == n_residues:
    out[idxs] = rows[order]
  elif fold_input is None and len(rows) == len(idxs):
    out[idxs] = rows
  else:
    raise ValueError(f'esm has {len(rows)} rows but expected {n_residues} '
                     f'protein residues for {len(idxs)} batch protein tokens')
  batch['esm_embeddings'] = out
  return batch


def _wide_key_window(batch, k_size, prefix=''):
  """Rebuild the atom-attention key window at a WIDER size than AF3's 128.

  AF3 gives each block of 32 queries 128 keys, which is a +/-48 window. ESMFold2
  attends +/-64, so 128 keys cannot hold its window however they are centred:
  the graph masks to +/-64 by rank, but a query can only see keys the SUBSET
  contains, and the subset was ten short of the window for a typical interior
  query (129 keys wanted, 119 median seen). Silent -- attention over a truncated
  key set is still well-formed attention.

  Rewritten on the finished batch, like _circular_key_window: the key gathers
  are index arrays over the flat queries layout, so the window is the only thing
  that changes.
  """
  return _key_window(batch, 'slide', k_size=k_size, prefix=prefix)

def _attach_lm_pair(batch, lm_pair, fold_input=None):
  """ESMFold2's language-model PAIR representation, from alphafold3.model.esm.

  With fold_input, both axes follow its protein residues, as lm_pair_for
  produces them. Without it, a full pair array is already in batch token order,
  or a protein-only array follows the batch's protein residue order.

  A pair rep covering only the protein tokens is scattered into the full token grid with zeros elsewhere. Native
  ESMFold2 instead runs its shim over every token, zero hidden states off protein; `_attach_lm_hidden` does that.
  """
  lm = np.asarray(lm_pair, np.float32)
  n = np.asarray(batch['token_index']).shape[-1]
  if fold_input is not None:
    idxs, rows, n_residues = _protein_lm_indices(batch, fold_input)
    if lm.shape[:2] != (n_residues, n_residues):
      raise ValueError(f'lm_pair is {lm.shape[:2]} but expected '
                       f'{n_residues} input protein residues on both axes')
    full = np.zeros((n, n, lm.shape[-1]), np.float32)
    full[np.ix_(idxs, idxs)] = lm[np.ix_(rows, rows)]
    batch['lm_pair'] = full
    return batch
  real = int(np.asarray(batch.get('seq_mask', np.ones(n))).astype(bool).sum())
  if lm.shape[:2] == (real, real) and real < n:
    # every REAL token's pair rep (the harness's vendor states cover ligands too), the batch padded to a bucket:
    # the real tokens lead, the padding stays zero
    full = np.zeros((n, n, lm.shape[-1]), np.float32)
    full[:real, :real] = lm
    lm = full
  if lm.shape[:2] != (n, n):
    is_protein = np.asarray(batch['is_protein']).astype(bool)
    idxs = np.flatnonzero(is_protein)
    # ONE ROW PER RESIDUE, NOT PER TOKEN. The language model reads a sequence,
    # so its rows are residues; AF3 ATOMISES a modified residue into one token
    # per atom, all of them protein. Keying on the protein-token COUNT therefore
    # failed on any PTM -- `lm_pair is (76, 76) but the batch has 85 tokens
    # (85 of them protein)` on phospho-ubiquitin -- and ESMFold2 could not be
    # given its language model at all on such an input.
    #
    # So map each protein token to the row of ITS RESIDUE, which is the same
    # parent-residue convention AF3 uses for an atomised residue's restype. With
    # nothing atomised every residue is one token and this is exactly the
    # identity it replaces.
    asym = np.asarray(batch['asym_id']).reshape(-1)[idxs]
    resi = np.asarray(batch['residue_index']).reshape(-1)[idxs]
    rank, rows = {}, []
    for key in zip(asym.tolist(), resi.tolist()):
      rows.append(rank.setdefault(key, len(rank)))
    rows = np.asarray(rows, np.int64)
    if lm.shape[:2] != (len(rank), len(rank)):
      raise ValueError(
          f'lm_pair is {lm.shape[:2]} but the batch has {n} tokens '
          f'({len(idxs)} of them protein, spanning {len(rank)} residues)')
    full = np.zeros((n, n, lm.shape[-1]), np.float32)
    full[np.ix_(idxs, idxs)] = lm[np.ix_(rows, rows)]
    lm = full
  batch['lm_pair'] = lm
  return batch


def _attach_lm_hidden(batch, rows, shim_params, fold_input=None):
  """ESMFold2's language-model pair as native builds it: ESM-C's states (residues, layers, width) on every token,
  zeros where a token is not protein (and with no protein chain at all), then the shim over the whole token grid.
  A protein token takes its residue's row, which covers an atomised modified residue.
  """
  from alphafold3.model import esm

  n = np.asarray(batch['token_index']).shape[-1]
  layers, width = np.shape(shim_params['combine'])[0], np.shape(shim_params['lm_norm/scale'])[0]
  hidden = np.zeros((n, layers, width), np.float32)
  idxs = np.flatnonzero(np.asarray(batch['is_protein']).astype(bool))
  if rows is not None and len(idxs):
    idxs, order, n_residues = _protein_lm_indices(batch, fold_input)
    if len(rows) != n_residues:
      raise ValueError(f'ESM-C has {len(rows)} rows but expected {n_residues} '
                       f'protein residues for {len(idxs)} batch protein tokens')
    hidden[idxs] = np.asarray(rows, np.float32)[order]
  batch['lm_pair'] = np.asarray(esm.shim(hidden, shim_params), np.float32)
  return batch


def _centre_conformers(batch):
  """Subtract each conformer group's own mean from ref_pos -- see
  model_config.CENTRE_REF_CONFORMERS for who does this and why it matters.

  Grouped by `ref_space_uid`, which is the grouping those natives use, and
  MASKED: an unmasked mean would drag the centre toward padding atoms. Padding
  keeps zero afterwards, because the mask is what every consumer reads and a
  nonzero coordinate there would put real numbers where the graph expects none.
  """
  if 'ref_pos' not in batch:
    # Nothing to centre. A real featurised batch always carries the reference
    # structure, but a caller can hand `apply` a partial batch -- the unit
    # tests build atom-window-only batches -- and a featurisation step should
    # skip a convention it has no input for rather than raise.
    return
  pos = np.array(batch['ref_pos'], dtype=np.float32)
  mask = np.asarray(batch['ref_mask']) > 0
  uid = np.asarray(batch['ref_space_uid'])
  flat = pos.reshape(-1, 3)
  fm = mask.reshape(-1)
  fu = uid.reshape(-1).astype(np.int64)
  if not fu.size:
    return
  n = int(fu.max()) + 1
  w = fm.astype(np.float32)
  count = np.bincount(fu, weights=w, minlength=n)
  centre = np.stack(
      [np.bincount(fu, weights=w * flat[:, k], minlength=n) for k in range(3)],
      axis=-1) / np.maximum(count, 1.0)[:, None]
  flat = (flat - centre[fu]) * w[:, None]
  batch['ref_pos'] = flat.reshape(pos.shape)


def _translate_conformers(batch, max_translation=1.0, normal=False):
  """Protenix's inference ref_pos augmentation after the centring: each conformer group moves by U(-1, 1) per axis.

  normal=True is the N(0, 1) shift instead, for the families whose own augmentation centres, rotates and then moves
  each conformer by a standard normal: Boltz-2 (featurizerv2.py center_random_augmentation, s_trans 1) and OpenFold3 /
  OpenBind-0 (featurization/conformer.py centre_random_augmentation, scale_trans 1). features.py's
  random_augmentation already turned each residue; the centring knob then took its shift away, so these three read
  every conformer at the origin where their weights were trained on N(0, 1).
  """
  if 'ref_pos' not in batch:
    return
  pos = np.array(batch['ref_pos'], dtype=np.float32)
  mask = np.asarray(batch['ref_mask']) > 0
  uid = np.asarray(batch['ref_space_uid']).reshape(-1).astype(np.int64)
  if not uid.size:
    return
  # seeded by the per-seed conformers, so every seed is reproducible; native draws from numpy's global state
  import hashlib
  rng = np.random.default_rng(np.frombuffer(hashlib.sha256(pos.tobytes()).digest()[:8], np.uint64)[0])
  shift = (rng.standard_normal(size=(int(uid.max()) + 1, 3)) if normal
           else rng.uniform(-max_translation, max_translation, size=(int(uid.max()) + 1, 3))).astype(np.float32)
  flat = pos.reshape(-1, 3) + shift[uid] * mask.reshape(-1)[:, None]
  batch['ref_pos'] = flat.reshape(pos.shape)


def _intellifold2_conformers(batch):
  """IntelliFold-2's reference frame: every standard residue on its CCD cache's one conformer, uncentred, and then ONE
  uniform rotation and N(0, 1) shift for the whole ref_pos (featurizer.py: center_random_augmentation(ref_pos[None],
  ..., centering=False)) - where features.py's random_augmentation turns and moves each residue on its own."""
  if 'ref_pos' not in batch:
    return
  from alphafold3.constants import intellifold2_conformers
  import hashlib
  # seeded by the positions BEFORE the override - features.py's per-seed draw - since a protein's tabled conformers
  # are the same for every seed and would give every seed the same motion, where native draws one afresh
  seed = np.frombuffer(hashlib.sha256(np.asarray(batch['ref_pos'], np.float32).tobytes()).digest()[:8], np.uint64)[0]
  _override_ref_conformers(batch, intellifold2_conformers.as_conformers())
  pos = np.array(batch['ref_pos'], dtype=np.float32)
  mask = np.asarray(batch['ref_mask']) > 0
  rng = np.random.default_rng(seed)
  q = rng.standard_normal(4); q /= np.linalg.norm(q)
  a, b, c, d = q
  rot = np.array([[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                  [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
                  [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d]], np.float32)
  shift = rng.standard_normal(3).astype(np.float32)
  flat = pos.reshape(-1, 3)
  moved = flat @ rot.T + shift
  batch['ref_pos'] = np.where(mask.reshape(-1)[:, None], moved, flat).reshape(pos.shape).astype(pos.dtype)


# threads per SM by compute capability, for torch's launch grid; the SM count comes from the device
_THREADS_PER_SM = {(7, 0): 2048, (7, 5): 1024, (8, 0): 2048, (8, 6): 1536, (8, 7): 1536, (8, 9): 1536,
                   (9, 0): 2048, (10, 0): 2048, (10, 3): 2048, (12, 0): 1536, (12, 1): 1536}
NATIVE_RNG_PASSES = 64


def _device_grid_params():
  """(SM count, max threads per SM) of the device this process runs on, for torch's dropout/randperm grids"""
  import jax
  dev = jax.devices()[0]
  sms = int(getattr(dev, 'core_count', 0) or 1)
  try:
    cc = tuple(int(x) for x in str(getattr(dev, 'compute_capability', '8.0')).split('.')[:2])
  except ValueError:
    # a ROCm device reports its gfx name: no CUDA launch grid to mirror, protenix folded nowhere on AMD
    cc = None
  return sms, _THREADS_PER_SM.get(cc, 2048)


def _msa_depth(batch):
  """rows of the MSA with any real position"""
  n_tok = int(np.asarray(batch['seq_mask']).sum())
  return int(np.asarray(batch['msa_mask']).astype(bool)[:, :n_tok].any(-1).sum())


def _crop_msa_padding(batch):
  """For a model that runs every MSA row it is given: crop the padding to a power-of-two bucket over the real rows"""
  if 'msa' not in batch:
    return
  mask = np.asarray(batch['msa_mask'])
  rows = mask.shape[0]
  depth = min(rows, max(1024, 1 << max(0, _msa_depth(batch) - 1).bit_length()))
  # live rows first, in order: chai's dedupe masks duplicates in place, and a plain [:depth] cut real rows past them
  # (msa_gappy kept 4139 of its 6529)
  live = mask.any(-1)
  order = np.concatenate([np.flatnonzero(live), np.flatnonzero(~live)])[:depth]
  for key in ('msa', 'msa_mask', 'deletion_matrix', 'msa_source'):
    if key in batch:
      batch[key] = np.asarray(batch[key])[order]


def _native_rng(batch, seed, pair_channel, fold_input, mc_apply_rate=None, num_msa=None):
  """Protenix's MC dropout and per-pass MSA subsets as native draws them for this seed -- see protenix_rng.

  `mc_apply_rate`: the model's mc_dropout_apply_rate when it is not protenix's (Mol-1: 0.0). `num_msa` (--num_msa):
  protenix's sample_cutoff, at most that many of a pass's drawn rows; None reads the whole draw (its test cutoff,
  16384, is past the buffer)."""
  from alphafold3.common import folding_input
  from alphafold3.constants import chemical_components
  from alphafold3.model.pipeline import protenix_rng
  polymers = (folding_input.ProteinChain, folding_input.RnaChain, folding_input.DnaChain)
  # native builds each entity once, and copies of a chain are one entity
  entities = list(dict.fromkeys((type(c), tuple(c.to_ccd_sequence())) for c in fold_input.chains
                                if isinstance(c, polymers)))
  draws = protenix_rng.leaving_group_draws([codes for _, codes in entities],
                                           chemical_components.Ccd(user_ccd=fold_input.user_ccd))
  n_tok = int(np.asarray(batch['seq_mask']).sum())
  n_msa = _msa_depth(batch)
  sms, tps = _device_grid_params()
  mc, rows, offsets = protenix_rng.replay(
      seed, leaving_draws=draws, n_msa=n_msa, n_tokens=n_tok, pair_channel=pair_channel,
      passes=NATIVE_RNG_PASSES, sms=sms, threads_per_sm=tps, cutoff=num_msa,
      **({} if mc_apply_rate is None else {'mc_apply_rate': mc_apply_rate}))
  keep = np.zeros((NATIVE_RNG_PASSES, np.asarray(batch['msa_mask']).shape[0]), bool)
  for k, r in enumerate(rows):
    keep[k, r] = True
  batch['px_seed'] = np.asarray(seed, np.int32)
  # AF3_PX_NO_MC_DROPOUT=1: replay the MSA row draws only, no MC dropout (pairs with native's
  # --mc_dropout_apply_rate 0, PROTENIX_NO_RNG): isolates the dropout replay
  batch['px_mc_dropout'] = np.asarray(np.zeros_like(mc) if os.environ.get('AF3_PX_NO_MC_DROPOUT') else mc, np.int32)
  batch['px_msa_rows'] = keep
  batch['px_drop_offset'] = np.asarray(offsets, np.int32)
  batch['px_n_tokens'] = np.asarray(n_tok, np.int32)
  batch['px_grid'] = np.asarray(protenix_rng.grid_size(n_tok * n_tok * pair_channel, sms, tps), np.int32)


# the elements OpenFold3 keeps a bond to: any other ligand atom is a metal, whose bonds it drops before tokenising
_OF3_NONMETALS = frozenset(('B', 'C', 'N', 'O', 'F', 'SI', 'P', 'S', 'CL', 'AS', 'SE', 'BR', 'I'))


def _ligand_atom_element(fold_input, ccd, end):
  """The element of a declared bond's ligand end, from its component's CCD entry; None when it cannot be told."""
  from alphafold3.common import folding_input as fi
  chain = next((c for c in fold_input.chains if c.id == end[0]), None)
  if not isinstance(chain, fi.Ligand):
    return None
  if chain.ccd_ids:
    if not 0 < int(end[1]) <= len(chain.ccd_ids):
      return None
    entry = ccd.get(chain.ccd_ids[int(end[1]) - 1]) or {}
    for name, sym in zip(entry.get('_chem_comp_atom.atom_id', ()), entry.get('_chem_comp_atom.type_symbol', ())):
      if name == end[2]:
        return str(sym).upper()
    return None
  # a SMILES ligand's atoms are named element + counter
  import re
  m = re.match(r'[A-Za-z]+', str(end[2]))
  return m.group(0).upper() if m else None


def _ligand_bonded_residues(fold_input, rule=True):
  """(chain_id, res_id) of every polymer residue a declared bond ties to a ligand.

  rule 'of3': OpenFold3's tokeniser (openfold3 0.5.0 core/data/primitives/structure/tokenization.py:90-136,182-209)
  atomises a canonical residue joined to another residue by a non-peptide, non-phosphodiester bond, after its query
  parser has dropped a bond to a metal -- so a bond to a metal atom atomises nothing.
  """
  polymers = {c.id for c in fold_input.chains if type(c).__name__ in ('ProteinChain', 'RnaChain', 'DnaChain')}
  ccd = None
  if rule == 'of3':
    from alphafold3.constants import chemical_components
    ccd = chemical_components.Ccd(user_ccd=getattr(fold_input, 'user_ccd', None))
  out = set()
  # RF3 follows the supplied-AtomArray path (all retained adjacency); OF3's
  # parser excludes coordination before its modified-residue tokenization.
  pairs = (getattr(fold_input, 'covalent_bond_pairs', fold_input.bonded_atom_pairs)
           if rule == 'of3' else fold_input.bonded_atom_pairs)
  for a, b in pairs or ():
    if (a[0] in polymers) != (b[0] in polymers):
      poly, lig = (a, b) if a[0] in polymers else (b, a)
      if rule == 'of3' and _ligand_atom_element(fold_input, ccd, lig) not in _OF3_NONMETALS:
        continue
      out.add((str(poly[0]), int(poly[1])))
  return frozenset(out)


def _entity_keys(fold_input, rule):
  """chain_id -> entity key for a polymer chain, by the lab's rule; {} keeps AF3's (residue names: the kind and the
  modifications count).

    'kind'     boltz-2 and intellifold-2 group chains by (entity type, sequence) (boltz 2.2.1 data/parse/schema.py:1037):
               a protein and its phosphorylated form are one entity, DNA and RNA spelt alike are two.
    'letters'  openfold3/openbind0 key an entity on the sequence string alone (openfold3 0.5.0
               core/data/primitives/structure/query.py:547).
  """
  if not rule:
    return {}
  from alphafold3.common import folding_input as fi
  out = {}
  for c in fold_input.chains:
    if isinstance(c, (fi.ProteinChain, fi.RnaChain, fi.DnaChain)):
      letters = getattr(c, '_sequence', None) or c.sequence
      out[str(c.id)] = (f'{type(c).__name__}:' if rule == 'kind' else 'polymer:') + letters
  return out


def _unknown_residues(fold_input):
  """(chain_id, res_id) of every unknown amino acid (X) in a protein chain."""
  from alphafold3.common import folding_input as fi
  numbering = fold_input.residue_numbering or {}
  out = set()
  for chain in fold_input.chains:
    if isinstance(chain, fi.ProteinChain):
      nums = numbering.get(chain.id)
      out.update(
          (str(chain.id), int(nums[i]) if nums is not None else i + 1)
          for i, c in enumerate(chain.sequence) if c == 'X'
      )
  return frozenset(out)


def _mse_residues(fold_input):
  """(chain_id, res_id) of every selenomethionine: AF3 keeps MSE on one token like MET, a model whose tokeniser
  knows only the 20 standard amino acids (helixfold3: pipeline_aa_utils atomises everything outside STANDARD_LIST)
  gives it one token per atom."""
  from alphafold3.common import folding_input as fi
  numbering = fold_input.residue_numbering or {}
  return frozenset((str(c.id), int(numbering[c.id][pos - 1]) if c.id in numbering else int(pos))
                   for c in fold_input.chains if isinstance(c, fi.ProteinChain)
                   for name, pos in c.ptms if name == 'MSE')


def _mse_to_met(fold_input):
  """A copy of `fold_input` with every selenomethionine a plain MET, as the vendor's parser reads it.

  boltz (schema.py: `res_corrected = res_name if res_name != "MSE" else "MET"`), IntelliFold's fork of it, and protenix
  and its forks (json_to_feature.py: MSE -> MET, SE -> SD) fold MSE as MET: one MET token, SD a sulphur. Stock
  Protenix v2.0.0 / v1.0.0, Mol-1, OpenDDE v1.1.0 / v2, Boltz-2 and IntelliFold v2.0.4 all give MSE at 6 of a 17-mer
  the token [N CA C O CB CG SD CE] (sulphur). A declared bond to the selenium follows to SD.

  The input is returned changed, nothing is remembered: the job's output then carries MET, as the vendors write it.
  """
  from alphafold3.common import folding_input as fi
  converted, chains = set(), []
  for c in fold_input.chains:
    if isinstance(c, fi.ProteinChain) and any(code == 'MSE' for code, _ in c.ptms):
      seq = list(getattr(c, '_sequence', c.sequence))
      for code, pos in c.ptms:
        if code == 'MSE':
          seq[pos - 1] = 'M'
          converted.add((str(c.id), fold_input.authored_residue_id(c.id, pos)))
      c = type(c)(id=c.id, sequence=''.join(seq), ptms=[m for m in c.ptms if m[0] != 'MSE'],
                  description=c.description, paired_msa=c.paired_msa, unpaired_msa=c.unpaired_msa,
                  templates=c.templates)
    chains.append(c)
  if not converted:
    return fold_input

  def end(atom):
    return (atom[0], atom[1], 'SD') if (str(atom[0]), int(atom[1])) in converted and atom[2] == 'SE' else atom

  import dataclasses
  pairs = fold_input.bonded_atom_pairs
  if pairs:
    pairs = [(end(a), end(b)) for a, b in pairs]
  return dataclasses.replace(fold_input, chains=chains, bonded_atom_pairs=pairs)


def _largest_modified_residue(fold_input):
  """Slots for the biggest modified polymer residue (CCD heavy atoms), so a model that keeps one on a single token, as
  boltz does whatever its size, never truncates or splits it; None when 24 suffice."""
  from alphafold3.common import folding_input as fi
  from alphafold3.constants import chemical_components
  ccd = chemical_components.Ccd(user_ccd=getattr(fold_input, 'user_ccd', None))
  most = 0
  for chain in fold_input.chains:
    mods = (chain.ptms if isinstance(chain, fi.ProteinChain) else
            chain.modifications if isinstance(chain, (fi.RnaChain, fi.DnaChain)) else ())
    for name, _ in mods:
      entry = ccd.get(name) or {}
      most = max(most, sum(e not in ('H', 'D') for e in entry.get('_chem_comp_atom.type_symbol', ())))
  return -(-most // 8) * 8 if most > 24 else None


def _boltz_msa_dedupe(fold_input):
  """A chain's MSA as a boltz-derived a3m parser keeps it (IntelliFold data/parse/a3m.py): a row whose sequence with
  gaps removed and insertions upper-cased repeats an earlier one is dropped, the query first. AF3 keeps every row
  (vendor_native_parity intellifold2 deep_msa: its 2144-row a3m reads 2048 rows natively, s_inputs 0.21 apart)."""
  import dataclasses
  from alphafold3.common import folding_input as fi
  from alphafold3.data import parsers

  def dedupe(a3m):
    if not a3m:
      return a3m
    seqs, descs = parsers.parse_fasta(a3m)
    seen, lines = set(), []
    for q, d in zip(seqs, descs):
      key = q.replace('-', '').upper()
      if q and key not in seen:
        seen.add(key)
        lines += ['>' + d, q]
    return '\n'.join(lines) + '\n'
  chains = []
  for c in fold_input.chains:
    if isinstance(c, fi.ProteinChain) and c.unpaired_msa:
      c = fi.ProteinChain(id=c.id, sequence=getattr(c, '_sequence', c.sequence), ptms=c.ptms,
                          description=c.description, unpaired_msa=dedupe(c.unpaired_msa), paired_msa=c.paired_msa,
                          templates=c.templates)
    chains.append(c)
  return dataclasses.replace(fold_input, chains=chains)


INPUT_HAD_TEMPLATES = False


def _hf3_chain_order(fold_input):
  """HelixFold3's chain order (helixfold/data/pipeline_aa.py process_with_all_msa_chain_features):
  protein then RNA chains, regrouped together by the MSA pairing so identical sequences sit
  together (in order of first appearance), then DNA, then ligands, each in input order. Its token order --
  and with it the diffusion RoPE positions and the flat atom windows -- follows; chain ids are kept."""
  import dataclasses
  from alphafold3.common import folding_input as fi

  def key(c):   # msa_pipeline_protein.add_assembly_features groups by sequence string
    return (c.sequence, tuple(getattr(c, 'ptms', None) or getattr(c, 'modifications', None) or ()))

  def grouped(chains):
    order = list(dict.fromkeys(key(c) for c in chains))
    return sorted(chains, key=lambda c: order.index(key(c)))   # stable within a group
  protein = [c for c in fold_input.chains if isinstance(c, fi.ProteinChain)]
  rna = [c for c in fold_input.chains if isinstance(c, fi.RnaChain)]
  dna = [c for c in fold_input.chains if isinstance(c, fi.DnaChain)]
  rest = [c for c in fold_input.chains if not isinstance(c, (fi.ProteinChain, fi.RnaChain, fi.DnaChain))]
  return dataclasses.replace(fold_input, chains=grouped(protein + rna) + dna + rest)


_AF3_PIPELINE_MAX_SEQUENCES = 50000    # AF3's data/pipeline.py: its UniProt search's max_sequences


def _pair_raw_hits_by_species(fold_input):
  """An AlphaFold 3 pipeline job's raw pairedMsa hits, paired by species and written back row-aligned.

  AF3's pipeline writes each protein chain's UniProt hits as its pairedMsa, still to be paired by species
  (msa_pairing.create_paired_features); the models that read a pairedMsa BY ROW (Boltz-2, IntelliFold-2, RF3,
  Chai-1) laid row k of each chain side by side, so different organisms shared a row. When some row names two
  different species across chains, and the chains' depths differ or reach the pipeline's 50,000 cap, the rows are
  paired here exactly as AF3 pairs them (600 hits a species, 8,192 rows) and each chain's pairedMsa becomes that
  block -- an all-gap row where a chain has no hit for the species -- with its unused hits appended to its unpaired
  rows. A row-aligned block (ColabFold's, whose rows name no UniProt species, or equal depths below the cap) stays
  as given. colabfold-cpp fc7437d (rowAlignBySpecies).
  """
  import dataclasses
  from alphafold3.common import folding_input as fi
  from alphafold3.cpp import msa_features
  from alphafold3.data import parsers
  from alphafold3.model import msa_pairing
  chains = [c for c in fold_input.chains if isinstance(c, fi.ProteinChain) and c.paired_msa]
  if len(chains) < 2:
    return fold_input
  parsed = []
  for c in chains:
    seqs, descs = parsers.parse_fasta(c.paired_msa)
    parsed.append((seqs, descs, np.array(msa_features.extract_species_ids(descs), dtype=object)))
  species_at, mixed = {}, False
  for _, _, species in parsed:
    for r in range(1, len(species)):
      if species[r] and species_at.setdefault(r, species[r]) != species[r]:
        mixed = True
  depths = {len(seqs) for seqs, _, _ in parsed if len(seqs) > 1}
  if not mixed or not depths or (len(depths) == 1 and min(depths) < _AF3_PIPELINE_MAX_SEQUENCES):
    return fold_input
  # the row indices AF3's pairing picks, through its own function: msa_all_seq carries each row's index (+ an offset
  # that keeps it clear of the gap index a missing hit is padded with)
  offset = 1000
  feats = [{'chain_id': str(c.id), 'msa_species_identifiers_all_seq': species,
            'msa_all_seq': (np.arange(len(seqs), dtype=np.int32) + offset)[:, None],
            'deletion_matrix_all_seq': np.zeros((len(seqs), 1), np.float32)}
           for c, (seqs, _, species) in zip(chains, parsed)]
  paired = msa_pairing.create_paired_features(
      feats, max_paired_sequences=8192, nonempty_chain_ids={str(c.id) for c in chains}, max_hits_per_species=600)
  picked = [np.where(p['msa_all_seq'][:, 0] >= offset, p['msa_all_seq'][:, 0] - offset, -1) for p in paired]
  print(f'pairedMsa: raw hits not row-aligned; {len(picked[0]) - 1} rows paired by species')
  new = {}
  for c, (seqs, descs, _), rows in zip(chains, parsed, picked):
    width = len(seqs[0])
    block = ''.join(f'>-\n{"-" * width}\n' if r < 0 else f'>{descs[r]}\n{seqs[r]}\n' for r in rows)
    used = set(int(r) for r in rows)
    unpaired = c.unpaired_msa or f'>{descs[0]}\n{seqs[0]}\n'
    left = ''.join(f'>{descs[r]}\n{seqs[r]}\n' for r in range(1, len(seqs)) if r not in used)
    new[c.id] = fi.ProteinChain(id=c.id, sequence=getattr(c, '_sequence', c.sequence), ptms=c.ptms,
                                description=c.description, templates=c.templates, paired_msa=block,
                                unpaired_msa=unpaired.rstrip('\n') + '\n' + left if left else unpaired)
  return dataclasses.replace(fold_input, chains=tuple(new.get(c.id, c) for c in fold_input.chains))


# chain ids of the free standard residues prepare_input turned into one-residue polymer chains (free_residue_one_token);
# process-wide, set on every prepare_input call
FREE_RESIDUE_CHAINS = frozenset()

_FREE_AMINO_ACIDS = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E', 'GLY': 'G',
                     'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S',
                     'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'}


class _FreeResidueChain(input_lib.ProteinChain):
  """A ProteinChain the vendor's MSA featuriser still reads as a LIGAND: it does not decide whether the MSA is paired
  (protenix make_msa_feature gives a `ligand` entity no MSA, so a monomer plus a free GLU stays unpaired: msa (2, 77)
  in genuine Protenix v2.0.0 and Mol-1, where counting it as a second protein paired the query once)."""
  decides_msa_pairing = False


class _FreeSelenomethionine(_FreeResidueChain):
  """A free MSE read as MET (mse_to_met): one MET token whose atoms stay in MSE's CCD order (_free_mse_atom_order)."""


def _free_residues_as_polymers(fold_input, mse_as_met=False):
  """The Protenix family's free standard residue: one token, as a residue of its kind.

  A ligand that is one standard amino acid or nucleotide (CCD GLU, TRP, A, DA, ...) gets its polymer type from its
  CCD entry in Protenix's parser and is tokenised like a residue: one token, its own restype, is_protein / is_rna /
  is_dna, every heavy atom kept (OXT, OP3) -- measured with genuine Protenix-v2's SampleDictToFeatures and
  OpenDDE 1.1.0 / 2.0.0's (GLU 10 atoms, TRP 15, A 23, DA 22, one token each; GDP stays one token an atom). AF3
  atomises every ligand. Here such a chain becomes a one-residue protein, RNA or DNA chain with no alignment; its MSA
  column is put back to what the vendors give a ligand (_free_residue_msa). A free residue named in a declared bond
  stays a ligand, as colabfold-cpp b671ae4 keeps it (its bonds came apart on one token).
  mse_as_met: a free MSE is a free MET too, the parser having renamed it (json_to_feature MSE -> MET, SE -> SD) before
  it asks the CCD for the type: stock Protenix v2.0.0 gives it one MET token, is_protein, restype 12, atoms
  [N CA C O OXT CB CG SD CE] (MSE's order, SD a sulphur).
  """
  global FREE_RESIDUE_CHAINS
  from alphafold3.common import folding_input as fi
  pairs = getattr(fold_input, 'covalent_bond_pairs', fold_input.bonded_atom_pairs)
  bonded = {str(e[0]) for pair in (pairs or ()) for e in pair}
  chains, free = [], set()
  for c in fold_input.chains:
    code = c.ccd_ids[0] if isinstance(c, fi.Ligand) and c.ccd_ids and len(c.ccd_ids) == 1 else None
    if code is None or str(c.id) in bonded:
      chains.append(c)
    elif code == 'MSE' and mse_as_met:
      chains.append(_FreeSelenomethionine(id=c.id, sequence='M', ptms=[], description=c.description,
                                          unpaired_msa='', paired_msa='', templates=[]))
    elif code in _FREE_AMINO_ACIDS:
      chains.append(_FreeResidueChain(id=c.id, sequence=_FREE_AMINO_ACIDS[code], ptms=[], description=c.description,
                                      unpaired_msa='', paired_msa='', templates=[]))
    elif code in ('A', 'G', 'C', 'U'):
      chains.append(fi.RnaChain(id=c.id, sequence=code, modifications=[], description=c.description, unpaired_msa=''))
    elif code in ('DA', 'DG', 'DC', 'DT'):
      chains.append(fi.DnaChain(id=c.id, sequence=code[1], modifications=[], description=c.description))
    else:
      chains.append(c)
      continue
    if chains[-1] is not c:
      free.add(str(c.id))
  FREE_RESIDUE_CHAINS = frozenset(free)
  if not free:
    return fold_input
  import dataclasses
  return dataclasses.replace(fold_input, chains=tuple(chains))


def _free_mse_atom_order(batch, fold_input):
  """A free MSE read as MET keeps MSE's atom order: its token's slots are put in MSE's CCD heavy-atom order (SE named
  SD), OXT moving from MET's last slot to after O. The per-slot features move with their atom; a gather naming an atom
  (pseudo-beta, a bond) follows it; the query/key layouts follow the slots, which is what puts the atoms in that order.
  Returns {token: perm} (new slot i holds old slot perm[i]) for the structural batch, which OpenDDE builds from a
  fresh featurisation in MET's order (_free_mse_structural_gather).
  """
  from alphafold3.constants import decoded_ccd
  chains = {str(c.id) for c in fold_input.chains if isinstance(c, _FreeSelenomethionine)}
  layout = batch.get('token_atoms_layout')
  if not chains or layout is None:
    return {}
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  entry = decoded_ccd.get_ccd().get('MSE')
  order = ['SD' if n == 'SE' else n for n, e in zip(entry['_chem_comp_atom.atom_id'], entry['_chem_comp_atom.type_symbol'])
           if e not in ('H', 'D')]
  num_tokens, num_slots = np.asarray(batch['ref_mask']).shape
  perms = {}
  for t in np.flatnonzero(np.isin(layout.chain_id[:, 0].astype(str), list(chains))):
    names = [str(n) for n in layout.atom_name[t]]
    live = [n for n in names if n]
    want = [n for n in order if n in live]
    if sorted(want) != sorted(live) or names[:len(live)] != live:
      raise ValueError('free MSE token %d: atoms %s are not MSE\'s %s' % (t, live, order))
    perm = np.arange(num_slots)
    perm[:len(want)] = [names.index(n) for n in want]          # new slot i holds old slot perm[i]
    for key, value in list(batch.items()):
      shape = getattr(value, 'shape', ())
      if key.startswith('template_') and len(shape) >= 3 and shape[1:3] == (num_tokens, num_slots):
        v = np.array(value, copy=True); v[:, t] = v[:, t][:, perm]; batch[key] = v
      elif len(shape) >= 2 and shape[:2] == (num_tokens, num_slots) and ':' not in key:
        v = np.array(value, copy=True); v[t] = v[t][perm]; batch[key] = v
    for field in ('atom_name', 'atom_element', 'res_name', 'res_id', 'chain_id', 'chain_type'):
      arr = getattr(layout, field, None)
      if arr is not None and getattr(arr, 'shape', ())[:2] == (num_tokens, num_slots):
        arr[t] = arr[t][perm]
    perms[int(t)] = perm
    inverse = np.argsort(perm)
    if 'residue_center_index' in batch:          # a slot index: the centre atom's new slot
      rci = np.array(batch['residue_center_index'], copy=True); rci[t] = inverse[int(rci[t])]
      batch['residue_center_index'] = rci
    for key in [k for k in batch if k.startswith('token_atoms_to_') and k.endswith(':gather_idxs')
                and not k.startswith('token_atoms_to_queries')]:
      idx = np.array(batch[key], copy=True)
      hit = ((idx // num_slots) == t) & np.asarray(batch[key.replace(':gather_idxs', ':gather_mask')], bool)
      idx[hit] = t * num_slots + inverse[idx[hit] % num_slots]
      batch[key] = idx
  return perms


def _free_mse_structural_gather(batch, perms):
  """OpenDDE's structural batch comes from refeaturise(), a featurisation with the free MSE token still in MET's slot
  order, so structbook/residue_atom_gather's rows for it index MET's slots. Its structural tokens are already in the
  order stock OpenDDE gives (backbone N CA C O OXT, then CB CG SD CE), so only the residue side is re-indexed: row t,
  slot i, reads what MET's slot perm[i] read."""
  key = 'structbook/residue_atom_gather'
  if not perms or key not in batch:
    return batch
  gather = np.array(batch[key], copy=True)
  for t, perm in perms.items():
    gather[t] = gather[t][perm]
  batch[key] = gather
  return batch


def _free_residue_msa(batch, unk=20, *, hf3=False):
  """A free residue kept on one token (_free_residues_as_polymers) is still a ligand to the vendors' MSA featuriser:
  UNK in every row and in the profile, no deletions (genuine Protenix-v2 InferenceMSAFeaturizer.make_msa_feature).
  HelixFold3 keeps is_ligand=1, query MSA row = restype, remaining rows and profile = GAP
  (PaddleHelix pipeline_aa_utils.py:198, 788, 943)."""
  layout = batch.get('token_atoms_layout')
  if not FREE_RESIDUE_CHAINS or layout is None or 'msa' not in batch:
    return batch
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  cols = np.flatnonzero(np.isin(layout.chain_id[:, 0].astype(str), list(FREE_RESIDUE_CHAINS)))
  if not cols.size:
    return batch
  if hf3:
    for key, val in (('is_ligand', 1), ('is_protein', 0), ('is_rna', 0), ('is_dna', 0)):
      if key in batch:
        v = np.array(batch[key], copy=True)
        v[..., cols] = val
        batch[key] = v
    if 'empty_output_struc' in batch:
      from alphafold3.constants import mmcif_names
      raw_s = batch['empty_output_struc']
      s = raw_s.item() if getattr(raw_s, 'ndim', None) == 0 else raw_s
      new_types = np.where(
          np.isin(s._chains.id.astype(str), list(FREE_RESIDUE_CHAINS)),
          mmcif_names.NON_POLYMER_CHAIN, s._chains.type)
      s = s.copy_and_update(chains=s._chains.copy_and_update(type=new_types))
      batch['empty_output_struc'] = np.array(s, dtype=object) if getattr(raw_s, 'ndim', None) == 0 else s
  msa = np.array(batch['msa'], copy=True)
  mask = np.array(batch['msa_mask'], copy=True)
  live = np.flatnonzero(mask.any(-1))
  if hf3:
    msa[np.ix_(live, cols)] = 21
    if live.size:
      msa[live[0], cols] = np.asarray(batch['aatype']).reshape(-1)[cols]
  else:
    msa[np.ix_(live, cols)] = unk
  mask[np.ix_(live, cols)] = True
  batch['msa'], batch['msa_mask'] = msa, mask
  for key in ('deletion_matrix', 'deletion_mean'):
    if key in batch:
      v = np.array(batch[key], copy=True)
      v[..., cols] = 0
      batch[key] = v
  if 'profile' in batch:
    profile = np.array(batch['profile'], copy=True)
    profile[cols] = 0.0
    profile[cols, 21 if hf3 else unk] = 1.0
    batch['profile'] = profile
  return batch


def _check_input_conditioning(fold_input, spec):
  """Warn about unused JSON MSAs without changing model-specific context."""
  if fold_input.bonds_are_topology:
    check_constraints_supported(fold_input, spec)
    return
  check_templates_supported(fold_input, spec)
  for chain in fold_input.chains:
    if isinstance(chain, input_lib.RnaChain) and chain.unpaired_msa and 'rna' not in spec.msa_chain_types:
      warnings.warn(f'{spec.name} ignores supplied RNA MSAs on JSON inputs', UserWarning, stacklevel=3)
    elif (isinstance(chain, input_lib.ProteinChain) and 'protein' not in spec.msa_chain_types
          and (chain.unpaired_msa or chain.paired_msa)):
      warnings.warn(f'{spec.name} ignores supplied protein MSAs on JSON inputs', UserWarning, stacklevel=3)


def prepare_input(fold_input, spec, *, ccd=None):
  """The input-side conventions, applied before featurisation: a copy of `fold_input` as the model's featuriser sees it.

  mse_to_met: a selenomethionine is folded as MET (boltz, intellifold, the protenix family); atomize_mse: one token per
  atom (its tokeniser knows the 20 standard residues only); neither: AF3's one MSE token.
  dedupe_unpaired_msa: the protenix featuriser deduplicates each protein chain's unpaired MSA, ignoring insertions,
  where AF3 keeps a supplied MSA as given (msa_featurizer RawMsa, dedup=True); the paired MSA stays as given in both.
  of3_main_msa: OpenFold3 reads the first N rows of a protein or RNA chain's main MSA (max_seq_counts colabfold_main) and
  deduplicates them, ignoring insertions, before its profile and deletion mean; AF3 keeps every row and profiles them all.
  ccd_unk: an unknown amino acid keeps the CCD UNK atoms (N CA C O CB CG) where AF3 builds it as GLY ('cb': N CA C O CB,
  boltz); process-wide, set on
  every call so the next featurisation follows this model.
  atomize_ligand_bonded: a polymer residue a declared bond ties to a ligand is one token per atom (atomworks'
  covalent_modifications); process-wide like ccd_unk.
  atomize_unknown: an unknown amino acid (X, read as the CCD UNK) is one token per atom, as atomworks tokenises any
  residue outside its standard set (stock-RF3 comparison: 6 tokens where AF3 builds 1).
  drop_inner_terminal_atoms: True -- OXT only at a chain's last residue and OP3 only at its first, also on modified
  residues (atomworks); 'leaving' -- a modified polymer residue's CCD leaving atoms unless it ends the chain (esm);
  'leaving_all' -- every non-standard polymer residue's CCD leaving atoms, ends included (of3);
  'chai' -- OXT/OXT' off every non-standard amino acid, OP3 kept on every non-standard nucleotide (chai);
  process-wide like ccd_unk, applied by the pipeline before tokenising.
  """
  ccd_coordination.validate_model_input(
      fold_input,
      ccd if ccd is not None else decoded_ccd.get_ccd(user_ccd=fold_input.user_ccd),
  )
  _check_input_conditioning(fold_input, spec)
  knobs = spec.featurise
  if knobs.get('mse_to_met'):
    fold_input = _mse_to_met(fold_input)
  from alphafold3.model import features as af3_features
  from alphafold3.structure import chemical_components as struc_chem_comps
  struc_chem_comps.UNK_AS_GLY = 'ALA' if knobs.get('ccd_unk') == 'cb' else not knobs.get('ccd_unk')
  af3_features.ATOMIZED_RESIDUES = (
      (_ligand_bonded_residues(fold_input, knobs['atomize_ligand_bonded']) if knobs.get('atomize_ligand_bonded')
       else frozenset())
      | (_unknown_residues(fold_input) if knobs.get('atomize_unknown') else frozenset())
      | (_mse_residues(fold_input) if knobs.get('atomize_mse') else frozenset()))
  af3_features.ENTITY_KEYS = _entity_keys(fold_input, knobs.get('entity_key'))
  from alphafold3.model.pipeline import pipeline as af3_pipeline
  af3_pipeline.INNER_TERMINAL_ATOMS = knobs.get('drop_inner_terminal_atoms') or False
  af3_pipeline.MAX_ATOMS_PER_TOKEN = (_largest_modified_residue(fold_input) if knobs.get('modified_as_one_token')
                                      else None)
  if knobs.get('boltz_msa_dedupe'):
    fold_input = _boltz_msa_dedupe(fold_input)
  from alphafold3.model.pipeline import structure_cleaning
  structure_cleaning.SORT_CHAINS = not knobs.get('hf3_chain_order')
  from alphafold3.common import folding_input as fi
  fi.SHARED_SMILES_LIGAND_NAMES = bool(knobs.get('shared_smiles_ligand_names'))
  if knobs.get('hf3_chain_order'):
    fold_input = _hf3_chain_order(fold_input)
  # whether templates were SUPPLIED, before a policy prefilters them away (helixfold3 picks its
  # featurisation mode on this); process-wide like ccd_unk
  global INPUT_HAD_TEMPLATES
  INPUT_HAD_TEMPLATES = any(getattr(c, 'templates', None) for c in fold_input.chains)
  if knobs.get('templates'):
    # how this model reads its templates (altloc, modified residues, alignment, prefilter): template_policy
    from alphafold3.model.pipeline import template_policy
    fold_input = template_policy.apply(fold_input, knobs['templates'])
  global FREE_RESIDUE_CHAINS
  FREE_RESIDUE_CHAINS = frozenset()
  if knobs.get('free_residue_one_token'):
    fold_input = _free_residues_as_polymers(fold_input, mse_as_met=bool(knobs.get('mse_to_met')))
  if knobs.get('species_pair_raw_hits'):
    fold_input = _pair_raw_hits_by_species(fold_input)
  cap = knobs.get('of3_main_msa')
  if not (knobs.get('dedupe_unpaired_msa') or cap or knobs.get('pair_as_unpair')):
    return fold_input
  import dataclasses
  import string
  from alphafold3.common import folding_input
  from alphafold3.data import parsers
  strip = str.maketrans('', '', string.ascii_lowercase)

  def dedupe(a3m):
    seqs, descs = parsers.parse_fasta(a3m)
    seen, lines = set(), []
    keep_repeats = cap and not knobs.get('of3_main_msa_dedupe', True) and not knobs.get('dedupe_unpaired_msa')
    for s, d in list(zip(seqs, descs))[:cap]:
      if keep_repeats or s.translate(strip) not in seen:
        seen.add(s.translate(strip))
        lines += [f'>{d}', s]
    return '\n'.join(lines) + '\n'

  chains = []
  for c in fold_input.chains:
    if isinstance(c, folding_input.ProteinChain) and (c.unpaired_msa or (knobs.get('pair_as_unpair') and c.paired_msa)):
      unpaired = c.unpaired_msa or ''
      if knobs.get('pair_as_unpair') and c.paired_msa:
        # protenix msa_pair_as_unpair: the paired rows join the unpaired MSA (paired first), deduplicated
        unpaired = c.paired_msa.rstrip('\n') + '\n' + unpaired
      # the sequence as typed (.sequence is the CCD-parent letters)
      c = folding_input.ProteinChain(id=c.id, sequence=getattr(c, '_sequence', c.sequence), ptms=c.ptms,
                                     description=c.description, unpaired_msa=dedupe(unpaired), paired_msa=c.paired_msa,
                                     templates=c.templates)
    elif cap and isinstance(c, folding_input.RnaChain) and c.unpaired_msa:
      c = folding_input.RnaChain(id=c.id, sequence=getattr(c, '_sequence', c.sequence), modifications=c.modifications,
                                 description=c.description, unpaired_msa=dedupe(c.unpaired_msa))
    chains.append(c)
  return dataclasses.replace(fold_input, chains=chains)


def input_has_msa(fold_input):
  """Whether any chain of the input carries an alignment -- what `has_msa` means.

  One definition for every caller of `apply`: the CLI computed it inline and
  dev/oracles/fold_check.py passed a constant False, so a gate on an input WITH
  an MSA featurised it as if it had none.
  """
  # An a3m holding only the query ('>q\nSEQ', AF3's single-sequence form) is
  # not an alignment: chai, the one model that reads this, then takes its empty
  # single-sequence MSA (every row padding, profile zero), as stock chai does for
  # the same input (stock-chai comparison, protein case).
  def aligned(a3m):
    return bool(a3m) and sum(line.startswith('>') for line in a3m.splitlines()) > 1
  return any(aligned(getattr(chain, 'unpaired_msa', None))
             or aligned(getattr(chain, 'paired_msa', None))
             for chain in fold_input.chains)


def _mask_padded_atoms(batch, prefix=''):
  """A padded atom-query slot is padding, not an atom.

  AF3's AtomCrossAtt featuriser (DeepMind's as well) fills the query slots past the real atoms with the LAST padded
  dense slot and a gather mask of True, so in a bucket-padded batch every one of them is a live query and a live key --
  1152 of 1536 at a 52-token protein padded to 64. They carry zero reference features, but they still enter every real
  atom's attention. Here a query is live only where it gathers a real atom (ref_mask), and each key, token->query and
  token->key mask follows the query it indexes. An unpadded batch already reads exactly this, so it is untouched.
  """
  qk = prefix + 'token_atoms_to_queries:gather_'
  if qk + 'mask' not in batch or prefix + 'ref_mask' not in batch:
    return batch
  ref = np.asarray(batch[prefix + 'ref_mask']).astype(bool).reshape(-1)
  q_idx = np.asarray(batch[qk + 'idxs'])
  q_mask = np.asarray(batch[qk + 'mask']).astype(bool) & ref[np.clip(q_idx, 0, ref.size - 1)]
  batch[qk + 'mask'] = q_mask.astype(np.asarray(batch[qk + 'mask']).dtype)
  flat = q_mask.reshape(-1)
  tq = prefix + 'tokens_to_queries:gather_mask'
  if tq in batch:
    batch[tq] = (np.asarray(batch[tq]).astype(bool) & q_mask).astype(np.asarray(batch[tq]).dtype)
  for name in ('queries_to_keys', 'tokens_to_keys'):
    km = prefix + name + ':gather_mask'
    kidx = prefix + 'queries_to_keys:gather_idxs'
    if km in batch and kidx in batch:
      live = flat[np.clip(np.asarray(batch[kidx]), 0, flat.size - 1)]
      batch[km] = (np.asarray(batch[km]).astype(bool) & live).astype(np.asarray(batch[km]).dtype)
  return batch


def _bioemu2_features(batch, fold_input, cyclic=None):
  """BioEmu2 reads its own features, not the AF3 batch: attach them under
  `bioemu2/`, with the maps back to the AF3 token-atom layout the output is
  written in (`af3_index`: each (token, slot) -> a BioEmu2 atom or -1;
  `af3_token`: each AF3 token -> a BioEmu2 token or -1).

  BIOEMU2_MODE picks the mode (`structure`, the default, or `equilibrium`);
  BIOEMU2_SAMPLER=edm_gd|edm_fk|edm_fkc steers sampling with BioEmu2's physicality
  potentials (network/bioemu2_steering.py) -- its presets of the same names --
  or with the potentials of a BioEmu2 `--potentials` YAML (BIOEMU2_POTENTIALS);
  BIOEMU2_CONTACTS=<json> conditions on contacts (bioemu2_features.load_contacts);
  BIOEMU2_X0=<mmCIF> propagates from that structure instead (equilibrium mode),
  BIOEMU2_LAG_NS (default 1) later, chained BIOEMU2_STEPS times (default 1);
  bioemu2_features.SMILES_TEMPLATES lets a parity harness hand in the vendor's
  own conformer draw for a SMILES ligand.
  """
  import os
  from alphafold3.constants import decoded_ccd
  from alphafold3.model import features as _features
  from alphafold3.model.pipeline import bioemu2_features as bf
  if fold_input is None:
    raise ValueError('bioemu2 needs fold_input= to build its features')
  mode = bf.mode()
  lay = _features._unwrap(batch.get('token_atoms_layout'))
  n_af3 = lay.atom_name.shape[0]
  ccd = decoded_ccd.get_ccd(user_ccd=fold_input.user_ccd)
  contacts = (bf.load_contacts(os.environ['BIOEMU2_CONTACTS'])
              if os.environ.get('BIOEMU2_CONTACTS') else None)
  if fold_input.constraints:
    from alphafold3.common import folding_input as fi
    _check_constraints(fold_input, 'bioemu2', pocket=False)
    if contacts:
      raise ValueError('bioemu2: contacts given both as the input\'s constraints and BIOEMU2_CONTACTS; use one')
    contacts = []
    for c in fold_input.constraints:
      if not 4.0 <= c.max_distance <= 20.0:
        raise ValueError(f'bioemu2: maxDistance {c.max_distance} is outside [4, 20] A, the range it was trained on')
      contacts.append(tuple((*t[:2], t[2] if len(t) == 3 else None) for t in (c.token1, c.token2)) + (c.max_distance,))
  preset = os.environ.get('BIOEMU2_SAMPLER', 'edm')
  if preset not in ('edm', 'edm_gd', 'edm_fk', 'edm_fkc'):
    raise ValueError(f'BIOEMU2_SAMPLER={preset!r}: want edm, edm_gd, edm_fk or edm_fkc')
  f, keys, topo = bf.featurise(fold_input, ccd, mode=mode, smiles_templates=bf.SMILES_TEMPLATES,
                               contacts=contacts, return_topology=True,
                               cyclic_chains=_cyclic_chain_ids(cyclic, fold_input) if cyclic else ())
  if os.environ.get('BIOEMU2_X0'):
    # propagation: from this frame, BIOEMU2_LAG_NS later, BIOEMU2_STEPS times
    f = bf.add_propagation(f, bf.x0_from_mmcif(os.environ['BIOEMU2_X0'], keys),
                           float(os.environ.get('BIOEMU2_LAG_NS', '1.0')),
                           int(os.environ.get('BIOEMU2_STEPS', '1')))
  t = f['res_type'].shape[0]
  n = int(f['atom_pad_mask'].sum())
  if n_af3 > t:     # the AF3 batch is bucket-padded: pad ours to match, so one compile serves a bucket
    f = bf.pad_tokens(f, n_af3)
    n_pad = -(-n // 256) * 256
    if n_pad > f['template_coords'].shape[0]:
      f = bf.pad_atoms(f, n_pad)
  where = {k: i for i, k in enumerate(keys)}
  for ch in fold_input.chains:      # a SMILES ligand: AF3 keeps RDKit's SMILES order
    if getattr(ch, 'smiles', None):
      ids = [i for i, k in enumerate(keys) if k[0] == ch.id]
      order = bf.smiles_order(ch.smiles, bf.SMILES_TEMPLATES.get(ch.id) or bf.smiles_template(ch.smiles))
      af3_names = [str(x) for x in lay.atom_name[lay.chain_id == ch.id] if str(x)]
      for i, o in zip(ids, order):
        where[(ch.id, 1, af3_names[o])] = i
  af3_index = np.full(lay.atom_name.shape, -1, np.int32)
  for ti in range(lay.atom_name.shape[0]):
    for a in range(lay.atom_name.shape[1]):
      name = str(lay.atom_name[ti, a])
      if name:
        af3_index[ti, a] = where.get((str(lay.chain_id[ti, a]), int(lay.res_id[ti, a]), name), -1)
  # atoms AF3 lays out and BioEmu2 never predicts (every C-terminal OXT, every
  # 5' OP3, a leaving atom): out of the output layout, not written at the origin
  named = np.vectorize(lambda x: bool(str(x)))(lay.atom_name)
  drop = list(zip(*np.nonzero(named & (af3_index < 0))))
  if drop:
    _remove_dropped_atoms_from_layouts(batch, [(int(t), int(a)) for t, a in drop])
  tok_of_atom = f['token_idx_at_atom']
  first = np.where(af3_index >= 0, af3_index, np.iinfo(np.int32).max).min(1)
  af3_token = np.where(first < np.iinfo(np.int32).max,
                       tok_of_atom[np.minimum(first, len(tok_of_atom) - 1)], -1).astype(np.int32)
  # (a cyclic chain is not wrapped here: it reaches BioEmu2 as its ring's bond, bf.ring_bonds)
  for k, v in f.items():
    batch['bioemu2/' + k] = np.asarray(v)
  if preset != 'edm':
    # steering: every potential's tables, on BioEmu2's (padded) atom axis
    from alphafold3.model.network import bioemu2_steering as ns
    from alphafold3.model.pipeline import bioemu2_steering as st
    topo = dict(topo, n_pad=f['template_coords'].shape[0])
    t = ns.host_tables(st.tables(topo, ccd, ligand_tables=bf.STEERING_LIGAND_TABLES or None),
                       ns.active_specs())
    for k, v in t.items():
      if k != 'graph_bonds':
        batch['bioemu2steer/' + k] = np.asarray(v)
    batch['bioemu2steer/preset_' + preset] = np.zeros(0, np.int32)
  batch['bioemu2/af3_index'] = af3_index
  batch['bioemu2/af3_token'] = af3_token
  return batch


def _first_atom_of_token(tok_of_atom, num_tokens):
  """Each token's first atom (a model's own atom->token map), -1 for none."""
  tok_of_atom = np.asarray(tok_of_atom).reshape(-1)
  first = np.full(num_tokens, -1, np.int64)
  for a in range(len(tok_of_atom) - 1, -1, -1):
    t = int(tok_of_atom[a])
    if 0 <= t < num_tokens:
      first[t] = a
  return first


def _cyclic_chain_ids(cyclic, fold_input):
  """cyclic (True: every polymer chain, or chain ids) as a set of chain ids, refused by name."""
  polymer = {c.id for c in fold_input.chains if not isinstance(c, input_lib.Ligand)}
  wanted = polymer if cyclic is True else set(cyclic)
  unknown = wanted - {c.id for c in fold_input.chains}
  if unknown:
    raise ValueError(f'no chain(s) {sorted(unknown)} in this input')
  if wanted - polymer:
    raise ValueError(f'chain(s) {sorted(wanted - polymer)} are ligands; only a '
                     'protein, RNA or DNA chain can be cyclic')
  return wanted


def _cyclic_period_by_chain_id(token_chain_ids, residue_index, cyclic, fold_input):
  """cyclic_period (see cyclic_period) for a model with its own token axis.

  token_chain_ids names each token's chain (None for padding); cyclic is True
  (every polymer chain) or chain ids. A chain's period is its residue count.
  """
  wanted = _cyclic_chain_ids(cyclic, fold_input)
  residue_index = np.asarray(residue_index).reshape(-1)
  ids = np.asarray([c if c is not None else '' for c in token_chain_ids], object)
  period = np.zeros(len(residue_index), np.int32)
  for chain_id in wanted:
    sel = ids[:len(residue_index)] == chain_id
    period[sel] = len(np.unique(residue_index[sel]))
  return period


def _ofold_features(batch, fold_input, cyclic=None, seed=None):
  """OFold reads its own features (pipeline/ofold_features.py), not the AF3
  batch: attach them under `ofold/`, with the maps back to the AF3 token-atom
  layout the output is written in (`af3_index`: each (token, slot) -> an OFold
  atom or -1; `af3_token`: each AF3 token -> an OFold token or -1). The
  reference conformers are augmented from `seed`, as OFold augments them."""
  from alphafold3.constants import decoded_ccd
  from alphafold3.model import features as _features
  from alphafold3.model.pipeline import ofold_features as of
  if fold_input is None:
    raise ValueError('ofold needs fold_input= to build its features')
  lay = _features._unwrap(batch.get('token_atoms_layout'))
  ccd = decoded_ccd.get_ccd(user_ccd=fold_input.user_ccd)
  f, keys = of.featurise(fold_input, ccd, augment=True, seed=0 if seed is None else int(seed))
  where = {k: i for i, k in enumerate(keys)}
  af3_index = np.full(lay.atom_name.shape, -1, np.int32)
  for ti in range(lay.atom_name.shape[0]):
    for a in range(lay.atom_name.shape[1]):
      name = str(lay.atom_name[ti, a])
      if name:
        af3_index[ti, a] = where.get((str(lay.chain_id[ti, a]), int(lay.res_id[ti, a]), name), -1)
  # atoms AF3 lays out and OFold never predicts (a leaving atom OFold drops):
  # out of the output layout, not written at the origin
  named = np.vectorize(lambda x: bool(str(x)))(lay.atom_name)
  drop = list(zip(*np.nonzero(named & (af3_index < 0))))
  if drop:
    _remove_dropped_atoms_from_layouts(batch, [(int(t), int(a)) for t, a in drop])
  first = np.where(af3_index >= 0, af3_index, np.iinfo(np.int32).max).min(1)
  tok_of_atom = f['atom_to_token']
  af3_token = np.where(first < np.iinfo(np.int32).max,
                       tok_of_atom[np.minimum(first, len(tok_of_atom) - 1)], -1).astype(np.int32)
  if cyclic:
    # its relative buckets take the residue offset as AF3's do, so a cyclic
    # chain wraps there the same way (network/ofold.py relative_buckets)
    f['cyclic_period'] = _cyclic_period_by_chain_id(
        [keys[i][0] if 0 <= i < len(keys) else None
         for i in _first_atom_of_token(tok_of_atom, len(f['residue_index']))],
        f['residue_index'], cyclic, fold_input)
  template = f.pop('template')
  for k, v in f.items():
    batch['ofold/' + k] = np.asarray(v)
  for k, v in template.items():
    batch['ofold/template/' + k] = np.asarray(v)
  batch['ofold/af3_index'] = af3_index
  batch['ofold/af3_token'] = af3_token
  return batch


def apply(batch, spec, *, refeaturise=None, model_dir=None, esm=None,
          has_msa=True, fold_input=None, cyclic=None, lm_pair=None, seed=None, lm_hidden=None,
          lm_pair_input_order=False, num_msa=None):
  """Apply `spec`'s featurisation conventions to a featurised batch, in place.

  spec is a model_registry.ModelSpec; the work is driven by spec.featurise.
  A model with no entries there (alphafold3, openfold3, intellifold2) passes
  through untouched.

  refeaturise is a zero-argument callable that repeats the featurisation that
  produced `batch`. Only opendde needs it: its structural-token layout is built
  by re-running the featuriser under a capture of the tokenizer's internals.

  model_dir is where this model's weights live; chai-1 reads its own standard
  residue conformers from there.

  cyclic is not a per-model convention at all -- it wraps the shared relative
  position encoding, so every family here honours it. It is applied whether or
  not the model declares anything.

  lm_hidden (ESM-C rows or None, shim params) builds ESMFold2's language-model pair over every token, as native
  does; lm_pair is a finished one. With fold_input, esm/lm_hidden rows follow
  its protein residue order, before cleaning. lm_pair retains its batch-order
  contract unless lm_pair_input_order=True explicitly selects input residues.
  """
  knobs = spec.featurise
  check_constraints_supported(fold_input, spec)
  if knobs.get('bioemu2_features'):
    return _bioemu2_features(batch, fold_input, cyclic)
  if knobs.get('ofold_features'):
    return _ofold_features(batch, fold_input, cyclic, seed)
  if cyclic:
    from alphafold3.model import model_config  # pylint: disable=g-import-not-at-top
    if spec.name in model_config.RELPOS_SAME_RESIDUE_INDEX:
      # HelixFold3 gates its residue-offset bins on an EQUAL residue index, so it
      # is told no offset between two residues at all: a ring has nothing to wrap
      # there, and folding it anyway would quietly fold a linear chain.
      raise ValueError(
          'HelixFold3 reads no residue offset between residues (its relative '
          'position is gated on an equal residue index), so it cannot be told '
          'a chain is cyclic: fold it with another model')
    cyclic_period(batch, cyclic, fold_input=fold_input)
  # A KNOB, not a name test, and the registry derives it from
  # model_config.CENTRE_REF_CONFORMERS so the two cannot drift. It has to be a
  # knob because every caller guards this whole step on `if spec.featurise:` --
  # a model with an empty entry never gets here at all, which silently skipped
  # openfold3 and openbind0 when this was a name test.
  import os
  if (knobs.get('centre_conformers')
      and not os.environ.get('AF3_NO_CENTRE_CONFORMERS')):
    _centre_conformers(batch)
  if knobs.get('translate_conformers') and not os.environ.get('AF3_NO_TRANSLATE_CONFORMERS'):
    _translate_conformers(batch)
  if knobs.get('normal_shift_conformers'):
    _translate_conformers(batch, normal=True)
  if knobs.get('intellifold2_conformers'):
    _intellifold2_conformers(batch)
  if not knobs:
    return batch

  if knobs.get('modified_as_one_token'):
    if fold_input is None:
      raise ValueError(f'{spec.name} needs fold_input= to find its modified '
                       'residues')
    # The single token is produced at featurisation time
    # (flatten_non_standard_residues=False); what is left is the pair of signals
    # boltz2 reads on it.
    _mark_modified_residues(batch, fold_input, unknown_restype=True)
    _modified_self_bonds(batch, fold_input)

  if knobs.get('atomize_ligand_bonded') and knobs['atomize_ligand_bonded'] != 'of3':
    _ligand_bonded_units(batch, fold_input)        # atomworks' pn_unit move; OpenFold3 keeps the residue in its chain
  if knobs.get('atomized_backbone_bonds'):
    _atomized_backbone_bonds(batch, fold_input, mode=knobs['atomized_backbone_bonds'])
    if knobs['atomized_backbone_bonds'] == 'both_atomized':
      _drop_metal_token_bonds(batch, fold_input)
  if knobs.get('declared_polymer_bonds'):
    _declared_polymer_bonds(batch, fold_input, rule=knobs['declared_polymer_bonds'])
  if knobs.get('declared_bond_feature'):
    _declared_bond_feature(batch, fold_input)
  if knobs.get('constraints') == 'boltz2' and fold_input is not None and fold_input.constraints:
    _boltz2_constraints(batch, fold_input)
  if knobs.get('constraints') == 'chai1' and fold_input is not None and fold_input.constraints:
    _chai1_constraints(batch, fold_input)
  if knobs.get('atomized_unknown_restype'):
    from alphafold3.model.pipeline import chiral_features
    # before restype_alignment, which reads `aatype` to rewrite profile and msa.
    mode = knobs['atomized_unknown_restype']
    chiral_features.apply_unknown_restype_on_atomized(
        batch, nucleic=mode in ('nucleic', 'esm', 'aatype'), nucleic_unknown=30 if mode == 'chai' else None,
        channels=('aatype',) if mode == 'aatype' else ('aatype', 'profile', 'msa'), msa_nucleic_only=mode == 'esm')
  if knobs.get('ligand_residue_restype') and fold_input is not None:
    _ligand_residue_restype(batch, fold_input)
  if knobs.get('free_residue_bonds') and fold_input is not None:
    _free_standard_residue_bonds(batch, fold_input)
  if knobs.get('query_letter_msa'):
    from alphafold3.model.pipeline import chiral_features
    mode = knobs['query_letter_msa']
    # 'all_if_msa' (opendde): stock runs InferenceMSAFeaturizer, which writes the typed letter on nucleic query rows,
    # only under --use_msa true; without it make_dummy_feature reads restype. An alignment on ANY chain implies
    # --use_msa true (--use_rna_msa requires it), so this is the input's has_msa, RNA alignments included.
    # make_dummy_feature reads restype on EVERY token, an atomised protein residue's too (add_cano_seq_resname: PXZ,
    # with no CCD one-letter code, is UNK), so without --use_msa nothing is rewritten, not only the nucleic rows
    if mode != 'all_if_msa' or has_msa:
      nucleic = mode == 'all' or mode == 'all_if_msa'
      chiral_features.apply_query_letter_on_atomized(batch, fold_input, nucleic=nucleic)
  if knobs.get('ccd_restype'):
    from alphafold3.model import model_config
    _ccd_restype(batch, fold_input, dna_unknown=spec.family in model_config.PROTENIX_DN_CLASS)
  if knobs.get('atomized_element_names'):
    from alphafold3.model.pipeline import chiral_features
    chiral_features.apply_atomized_element_names(batch)
  if knobs.get('restype_alignment'):
    from alphafold3.model.pipeline import chiral_features
    chiral_features.apply_restype_alignment_on_atomized(batch)
  if knobs.get('drop_atoms'):
    _drop_atoms_by_name(batch, knobs['drop_atoms'])
  if knobs.get('ccd_leaving_atoms'):
    _check_ccd_leaving(batch, fold_input, polymer_only=knobs['ccd_leaving_atoms'] == 'polymer',
                       implicit_backbone=knobs.get('drop_inner_terminal_atoms') == 'keep_all')
  if knobs.get('std_conformers'):
    from alphafold3.constants import chai1_conformers
    _override_ref_conformers(batch, chai1_conformers.as_conformers())
  if knobs.get('helixfold3_conformers'):
    from alphafold3.constants import helixfold3_conformers
    _override_ref_conformers(batch, helixfold3_conformers.as_conformers(), own_residue_only=True)
  if knobs.get('raw_last_conformer'):
    _raw_last_conformer(batch)
  if knobs.get('esmfold2_ref_pos'):
    # ESMFold2's atom encoder reads its ccd.pkl conformers (see
    # constants/esmfold2_ref_pos.py), not the CCD ideal values AF3 uses.
    # Substituted by atom NAME through the same helper chai1's conformers use,
    # so an atom the table does not carry -- AF3's terminal OXT -- keeps the
    # coordinate it already had rather than being zeroed.
    from alphafold3.constants import esmfold2_ref_pos
    _override_ref_conformers(batch, esmfold2_ref_pos.as_conformers())
    # Stock prepare_input.py zeroes ref_pos for unknown nucleotides (N, DN)
    # because they have no CCD conformer; AF3's pipeline gave them CCD coords.
    _zero_unknown_nucleotide_ref_pos(batch)
  # after any refeaturise above, BEFORE the key-window rewrites below (they read the live-query mask)
  if knobs.get('mask_padded_atoms'):
    _mask_padded_atoms(batch)
    if 'struct/token_atoms_to_queries:gather_mask' in batch:
      _mask_padded_atoms(batch, prefix='struct/')
  if knobs.get('atom_keys_subset_size') and not os.environ.get(
      'AF3_NO_ESM_WIDE_KEYS'):
    # AF3_NO_ESM_WIDE_KEYS=1 is the A/B for this fidelity fix, in the style of
    # AF3_NO_ESM_REF_POS and AF3_NO_ESM_DROP_OXT -- the key subset is the only
    # atom-side feature that differs between esmfold2 and the models that place
    # an atomised entity correctly, so it has to be separable from them.
    _wide_key_window(batch, knobs['atom_keys_subset_size'])
  if knobs.get('qblock_keys'):
    _key_window(batch, 'slide_qblock')
  if knobs.get('circular_keys'):
    _circular_key_window(batch)
  if knobs.get('padded_keys'):
    _padded_key_window(batch)
  if knobs.get('chirals'):
    from alphafold3.model.pipeline import chiral_features
    chiral_features.attach_chiral_features(batch, fold_input=fold_input)
  if knobs.get('zero_msa_without_alignment') and not has_msa:
    _zero_msa(batch)
  if knobs.get('chai_msa') and has_msa and fold_input is not None:
    _chai_msa(batch, fold_input)
  if knobs.get('dna_gap_msa'):
    _dna_gap_msa(batch)
  if knobs.get('hf3_features'):
    _hf3_features(batch)
  boltz_builds = bool(knobs.get('boltz_msa') and fold_input is not None and 'msa' in batch)
  if knobs.get('modified_restype') == 'protein_letter' and fold_input is not None:
    # before _boltz_msa, which takes its query row from msa[0] and profiles each chain over its own rows
    _modified_restype_protein_letter(batch, fold_input, rebuild_profile=not boltz_builds)
  if boltz_builds:
    _boltz_msa(batch, fold_input, knobs['boltz_msa'] if isinstance(knobs['boltz_msa'], str) else 'boltz2')
  rf3_built = bool(knobs.get('rf3_msa') and fold_input is not None and 'msa' in batch)
  if rf3_built:
    _rf3_msa(batch, fold_input)
  boltz_built = boltz_builds
  if knobs.get('dedupe_self_msa') == 'query' and not boltz_built and not rf3_built:
    # (_boltz_msa writes boltz's rows itself, the query once -- or twice when a keyed query pairs into a row of its
    # own, which this would drop; _rf3_msa writes the query once and keeps every row atomworks keeps, a homolog
    # identical to the query included)
    dm = np.array(batch['deletion_mean']) if knobs.get('hf3_features') and 'deletion_mean' in batch else None
    _dedupe_query_row(batch)
    if dm is not None:
      # helixfold3 takes a nucleic chain's deletion mean over that chain's own rows (AF3's per-chain value), not over
      # the merged depth the rebuild divides by
      nuc = (np.asarray(batch['is_protein']) == 0) & (np.asarray(batch['is_ligand']) == 0)
      batch['deletion_mean'] = np.where(nuc, dm, np.asarray(batch['deletion_mean'])).astype(dm.dtype)
  elif knobs.get('dedupe_self_msa'):
    _dedupe_self_msa(batch, query_once=knobs['dedupe_self_msa'] == 'query_once')
  if knobs.get('ligand_msa_unk'):
    _ligand_query_unk(batch)
  if knobs.get('rdkit_bond_orders'):
    _rdkit_bond_orders(batch, fold_input)
  if knobs.get('smiles_atom_names') == 'boltz' and fold_input is not None:
    _boltz_smiles_atom_names(batch, fold_input)
  if knobs.get('modified_restype') in ('protein_unknown', 'hf3') and fold_input is not None:
    _modified_restype_protein_unknown(batch, fold_input,
                                      nucleic_unknown=knobs['modified_restype'] == 'hf3')
  if knobs.get('unresolved_leaving_atoms') and fold_input is not None:
    _unresolved_leaving_atoms(batch, fold_input)
  if knobs.get('declared_bond_charge') and fold_input is not None:
    _declared_bond_charge(batch, fold_input)
  if knobs.get('of3_msa_rows'):
    _of3_msa_rows(batch, fold_input)
  if knobs.get('native_nonprotein_msa'):
    _native_nonprotein_msa(batch)
  mse_perms = {}
  if knobs.get('free_residue_one_token'):
    _free_residue_msa(batch, hf3=bool(knobs.get('hf3_features')))
    if fold_input is not None:
      mse_perms = _free_mse_atom_order(batch, fold_input)
  if knobs.get('complex_msa_profile'):
    _complex_msa_profile(batch)
  if knobs.get('esm_deletion_mean'):
    _esm_deletion_mean(batch)
  if knobs.get('zero_profile'):
    # AFTER complex_msa_profile / esm_deletion_mean, which rebuild both. The experimental ESMFold2 line with disable_msa_features (Synthyra's lm-tier pair): the model zeroes the
    # profile and deletion mean inside its forward, so they reach the inputs embedder as zeros whatever the input
    for key in ('profile', 'deletion_mean'):
      if key in batch:
        batch[key] = np.zeros_like(np.asarray(batch[key]))
  if knobs.get('hf3_features') and 'msa' in batch and 'profile' in batch:
    _hf3_profile(batch)
  if knobs.get('full_msa') or knobs.get('native_rng'):
    _crop_msa_padding(batch)
  if knobs.get('native_rng') and seed is not None and fold_input is not None:
    _native_rng(batch, seed, knobs['native_rng'], fold_input, knobs.get('native_rng_mc_rate'), num_msa=num_msa)
  if knobs.get('templates') and fold_input is not None:
    # template_policy's one batch-level rule (modified='unk_restype'), before the gap fill reads the atom masks
    from alphafold3.model.pipeline import template_policy
    if template_policy.resolve(knobs['templates'])['modified'] == 'unk_restype':
      template_policy.unknown_restype_templates(batch, fold_input)
  if knobs.get('template_atomized_centers') and fold_input is not None:
    from alphafold3.model.pipeline import template_policy
    template_policy.atomized_template_centers(batch, fold_input)
  # 'no_msa': helixfold3 builds its GAP-typed mock templates only in its no-MSA mode; when it
  # runs its MSA pipeline an absent template is four zero slots typed ALA, AF3's own padding
  # (its MSA pipeline runs whenever a chain carries an alignment OR templates)
  msa_mode = has_msa or INPUT_HAD_TEMPLATES or (
      fold_input is not None and any(getattr(c, 'templates', None) for c in fold_input.chains))
  if knobs.get('empty_template_gap') and not (knobs['empty_template_gap'] == 'no_msa' and msa_mode):
    _empty_template_gap(batch, slots=knobs.get('empty_template_gap_slots',
                                               'first'))
  elif knobs.get('empty_template_gap') == 'no_msa' and batch.get('template_aatype') is not None:
    # ...though even there its RNA, DNA and ligand tokens read GAP in every slot
    # (pipeline_aa_utils.mock_msa_template_if_nonexist); only protein takes AF3's padding
    aatype = np.array(batch['template_aatype'])
    other = (np.asarray(batch['is_protein']) == 0) & (np.asarray(batch['seq_mask']) > 0)
    aatype[:, other] = 21
    batch['template_aatype'] = aatype
  if knobs.get('unknown_masked'):
    # (after the template gap fill: 2.0.0 sanitises the finished features, its dummy templates included)
    _unknown_masked(batch)
  if knobs.get('lm_pair') and lm_hidden is not None:
    _attach_lm_hidden(batch, *lm_hidden, fold_input=fold_input)
  elif knobs.get('lm_pair') and lm_pair is not None:
    if lm_pair_input_order and fold_input is None:
      raise ValueError('lm_pair_input_order needs fold_input=')
    _attach_lm_pair(batch, lm_pair, fold_input=fold_input if lm_pair_input_order else None)
  if knobs.get('esm') and esm is not None:
    _attach_esm(batch, esm, fold_input=fold_input)

  if knobs.get('opendde'):
    if refeaturise is None:
      raise ValueError('opendde needs refeaturise= to build its structural '
                       'token layout')
    from alphafold3.model.pipeline import structural_features
    batch = structural_features.attach_structural_batch(
        batch, refeaturise, struct_num_tokens=knobs.get('struct_num_tokens'))
    if 'cyclic_period' in batch:
      # The diffusion runs on the structural batch, and its relative encoding
      # reads struct/cyclic_period: each structural token takes its chain's
      # period, or the ring would wrap in the trunk and not in the denoiser.
      period_of = {}
      for a_, p_ in zip(np.asarray(batch['asym_id']).reshape(-1),
                        np.asarray(batch['cyclic_period']).reshape(-1)):
        if p_ > 0:
          period_of[int(a_)] = int(p_)
      struct_asym = np.asarray(batch['struct/asym_id']).reshape(-1)
      batch['struct/cyclic_period'] = np.asarray(
          [period_of.get(int(a_), 0) for a_ in struct_asym], np.int32)
    batch = _free_mse_structural_gather(batch, mse_perms)
    if knobs.get('padded_keys'):
      # the structural-token layout has its own atom windows, and it is the one
      # the diffusion runs on -- both need the convention.
      _padded_key_window(batch, prefix='struct/')
  return batch


def _modified_restype_protein_unknown(batch, fold_input, nucleic_unknown=False):
  """OpenFold3 types EVERY non-standard residue -- SEP, PSU, 5CM alike -- as the
  protein unknown (featurization/structure.py:85, residues.py:320), where we keep
  the parent or a nucleic unknown. Its MSA and profile already agree with ours,
  so only the restype moves. Stock-OF3 comparison: ptm / rna_mod / dna_mod."""
  asym = np.asarray(batch['asym_id']).reshape(-1)
  resi = np.asarray(batch['residue_index']).reshape(-1)
  aatype = np.array(batch['aatype'])
  asym_of = _chain_asym_ids(batch, fold_input)
  for chain in fold_input.chains:
    mods = (getattr(chain, 'ptms', None)
            or getattr(chain, 'modifications', None) or ())
    # helixfold3: a modified NUCLEOTIDE reads the nucleic unknown (30), which a DNA
    # token then carries as HelixFold3's DN (model.hf3_dn_columns)
    from alphafold3.common import folding_input as fi
    nucleic = nucleic_unknown and not isinstance(chain, fi.ProteinChain)
    grp = asym_of.get(str(chain.id))
    if grp is None:
      continue                  # the cleaning dropped this chain
    for _code, residue in mods:
      numbering = (fold_input.residue_numbering or {}).get(chain.id)
      rid = int(residue) if numbering is None else numbering[int(residue) - 1]
      parent = dict(fold_input.residue_type_aliases).get(_code, _code)
      value = residue_names.POLYMER_TYPES_ORDER_WITH_UNKNOWN_AND_GAP.get(parent, 30 if nucleic else 20)
      aatype[(asym == grp) & (resi == rid)] = value
  batch['aatype'] = aatype
  return batch


def _of3_msa_rows(batch, fold_input=None):
  """OpenFold3's MSA rows on chains it does not align, and its row count.

  Only protein and RNA chains get alignments there. A DNA or ligand token reads
  the GAP in every row and an all-zero profile, where we wrote the query base or a
  one-hot gap profile. The block always carries the query plus each chain's dummy
  row -- two rows for a heteromer with no paired MSA, where AF3's unpaired dedupe
  (features.py) leaves one -- and with no protein or RNA chain at all it is ONE
  all-gap row. Measured against stock OpenFold3 0.4.5 / v0.5.0
  (vendor_native_parity: dna, protein_dna, ligand_ccd, ion, heterodimer).

  With a precomputed paired MSA, OF3 stacks its query block, then the paired
  block AS GIVEN -- whose first row is the query again -- then the main MSA
  minus the paired rows (create_paired_from_precomputed / create_main): the query
  sits in rows 0 and 1, and a chain with no paired MSA reads the gap in row 1
  (its gap-filled placeholder). Measured: paired_msa, 74 rows to our 73.
  """
  if 'msa' not in batch:
    return batch
  if fold_input is not None and any(_has_alignment(getattr(c, 'paired_msa', None)) for c in fold_input.chains):
    _of3_paired_query_row(batch, fold_input)
  from alphafold3.constants import residue_names
  gap = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP).index(
      residue_names.GAP)
  msa = np.array(batch['msa'])
  mask = np.array(batch['msa_mask'])
  real = np.asarray(batch['seq_mask']).astype(bool).reshape(-1)
  aligned = ((np.asarray(batch['is_protein']) | np.asarray(batch['is_rna']))
             .astype(bool).reshape(-1) & real)
  unaligned = real & ~aligned
  live = np.flatnonzero(mask.any(-1))
  msa[np.ix_(live, np.flatnonzero(unaligned))] = gap
  keys = [k for k in ('msa', 'msa_mask', 'deletion_matrix') if k in batch]
  arrays = {'msa': msa, 'msa_mask': mask}
  arrays.update({k: np.asarray(batch[k]) for k in keys if k not in arrays})
  depth = msa.shape[0]
  if not aligned.any():
    rows = live[:1]                       # one all-gap row
  elif live.size == 1:                    # the dummy row AF3 deduped away
    rows = np.concatenate([live, live])
  else:
    rows = None
  if rows is not None:
    # The chosen rows FIRST, then padded back to the input depth with masked
    # zero rows. Returning only the live rows shrank the row axis below num_msa,
    # and the trunk's truncation then gathered past its end (see
    # featurization.truncate_msa_batch).
    def _repad(v):
      v = v[rows]
      out = np.zeros((depth,) + v.shape[1:], v.dtype)
      out[:len(rows)] = v
      return out
    arrays = {k: _repad(v) for k, v in arrays.items()}
  for k, v in arrays.items():
    batch[k] = v
  if 'num_alignments' in batch:
    batch['num_alignments'] = np.asarray(
        int(np.asarray(batch['msa_mask']).any(-1).sum()),
        dtype=np.asarray(batch['num_alignments']).dtype)
  # The profile is NOT rebuilt from these rows: OF3 profiles its own
  # deduplicated main MSA (of3_main_msa), and a duplicated query row leaves the
  # frequencies unchanged. Only the unaligned tokens' profile goes to zero.
  if 'profile' in batch:
    prof = np.array(batch['profile'])
    prof[unaligned] = 0.0
    batch['profile'] = prof
  return batch


def _has_alignment(a3m):
  """An a3m with a row beyond the query (a query-only a3m is no alignment: OF3 gets no file for it)."""
  return bool(a3m) and sum(line.startswith('>') for line in a3m.splitlines()) > 1


def _of3_paired_query_row(batch, fold_input):
  """A copy of the query row at row 1, gap on the chains with no paired MSA (see _of3_msa_rows)."""
  from alphafold3.constants import residue_names
  gap = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP).index(residue_names.GAP)
  asym = np.asarray(batch['asym_id']).reshape(-1)
  asym_of = _chain_asym_ids(batch, fold_input)
  paired = [grp for c in fold_input.chains if _has_alignment(getattr(c, 'paired_msa', None))
            and (grp := asym_of.get(str(c.id))) is not None]
  unpaired_tok = ~np.isin(asym, paired)
  # The table keeps its depth, so the last row goes: OpenFold3 caps its whole MSA at max_rows (16384) rows, query
  # and paired block included, truncating the main block to fit (sample_processing/msa.py create_main), and AF3's
  # table is that same 16384 deep -- a full table loses its last main row on both sides.
  for k in ('msa', 'msa_mask', 'deletion_matrix'):
    if k not in batch:
      continue
    v = np.asarray(batch[k])
    row = v[:1].copy()
    if k == 'msa':
      row[0, unpaired_tok] = gap
    elif k == 'deletion_matrix':
      row[0, unpaired_tok] = 0
    batch[k] = np.concatenate([v[:1], row, v[1:-1]], 0)


def _modified_restype_protein_letter(batch, fold_input, rebuild_profile=True):
  """IntelliFold's type for a modified residue: its CCD one-letter code read
  through the PROTEIN letter table, else protein UNK -- for a nucleotide too.

  parse_ccd_residue (schema.py:619-626) maps `_chem_comp.one_letter_code`
  through the protein table whatever the chain, so 5CM ('C') is CYS and PSU
  ('U', not a protein letter) is protein UNK, where we gave DC and N. The query
  row and profile follow, as the restype writes them in its featuriser.
  Measured against stock IntelliFold v2.0.4 (vendor_native_parity rna_mod,
  dna_mod).

  rebuild_profile=False when _boltz_msa runs next: it takes this query row and
  profiles each chain over that chain's own rows, where a rebuild over every
  live row counted the protein's homolog rows in a nucleic chain's column (its
  profile 2/3 gap with two homologs; stock: the query one-hot).
  """
  from alphafold3.constants import decoded_ccd
  ccd = decoded_ccd.get_ccd(user_ccd=getattr(fold_input, 'user_ccd', None))
  letters = 'ARNDCQEGHILKMFPSTWYV'
  asym = np.asarray(batch['asym_id']).reshape(-1)
  resi = np.asarray(batch['residue_index']).reshape(-1)
  aatype = np.array(batch['aatype'])
  msa = np.array(batch['msa']) if 'msa' in batch else None
  changed = False
  asym_of = _chain_asym_ids(batch, fold_input)
  for chain in fold_input.chains:
    mods = (getattr(chain, 'ptms', None)
            or getattr(chain, 'modifications', None) or ())
    grp = asym_of.get(str(chain.id))
    if grp is None:
      continue                  # the cleaning dropped this chain
    for code, residue in mods:
      entry = ccd.get(code) or {}
      one = (entry.get('_chem_comp.one_letter_code') or ['X'])[0].upper()
      restype = letters.index(one) if len(one) == 1 and one in letters else 20   # protein UNK
      toks = np.flatnonzero((asym == grp) & (resi == _authored_residue_id(fold_input, chain, residue)))
      aatype[toks] = restype
      if msa is not None:
        msa[0, toks] = restype
      changed = changed or toks.size > 0
  if changed:
    batch['aatype'] = aatype
    if msa is not None:
      batch['msa'] = msa
      if rebuild_profile:
        _rebuild_profile(batch)
  return batch


def _modified_self_bonds(batch, fold_input):
  """Boltz-2's token_bonds[t, t] for a modified residue held as one token.

  Boltz's tokenizer (tokenize/boltz2.py) maps every recorded bond -- ligands'
  and non-standard residues', never standard ones' -- onto tokens and writes
  `type + 1` at each, so a single-token modified residue gets ONE self-bond
  whose type is its LAST bond between atoms that are present. Measured against
  boltz on SEP and PSU (vendor_native_parity ptm, rna_mod): (t, t) set with
  code 2 (SINGLE + 1), and z_init's bond terms off by up to 7.7 at exactly
  that pair until this.
  """
  from alphafold3.constants import decoded_ccd
  ccd = decoded_ccd.get_ccd(user_ccd=getattr(fold_input, 'user_ccd', None))
  asym_of = _chain_asym_ids(batch, fold_input)
  code_of = {}
  for chain in fold_input.chains:
    grp = asym_of.get(str(chain.id))
    if grp is None:
      continue                  # the cleaning dropped this chain
    mods = (getattr(chain, 'ptms', None)
            or getattr(chain, 'modifications', None) or ())
    for code, residue in mods:
      code_of[(grp, _authored_residue_id(fold_input, chain, residue))] = code
  residue_index = np.asarray(batch['residue_index'])
  asym_id = np.asarray(batch['asym_id'])
  chars = np.asarray(batch['ref_atom_name_chars'])
  rmask = np.asarray(batch['ref_mask']).astype(bool)
  out = np.zeros(residue_index.shape, np.int32)
  # boltz const.bond_type_ids: OTHER 0, SINGLE 1, DOUBLE 2, TRIPLE 3, AROMATIC 4
  order = {'SING': 1, 'DOUB': 2, 'TRIP': 3}
  for t in range(residue_index.shape[0]):
    code = code_of.get((int(asym_id[t]), int(residue_index[t])))
    c = ccd.get(code) if code else None
    if not c:
      continue
    present = {''.join(chr(int(x) + 32) for x in row).strip()
               for row, m in zip(chars[t], rmask[t]) if m}
    arom = c.get('_chem_comp_bond.pdbx_aromatic_flag',
                 ['N'] * len(c['_chem_comp_bond.atom_id_1']))
    last = None
    for a, b, o, ar in zip(c['_chem_comp_bond.atom_id_1'],
                           c['_chem_comp_bond.atom_id_2'],
                           c['_chem_comp_bond.value_order'], arom):
      if a in present and b in present:
        last = 4 if ar == 'Y' else order.get(o, 0)
    if last is not None:
      out[t] = last + 1
  batch['self_bond_type'] = out
  # And its REPRESENTATIVE ATOM is the token's first atom, not CB: boltz takes
  # a standard residue's from its fixed table and anything else -- UNK, which a
  # modified token is -- from atom 0 (token_to_rep_atom, r_set_to_rep_atom and
  # token_to_center_atom all read N for SEP). The confidence head measures its
  # distances between these, so CB left PAE/PDE/pLDDT off at max|d|/rms 0.45.
  key = 'token_atoms_to_pseudo_beta:gather_idxs'
  if key in batch and out.any():
    gi = np.array(batch[key])
    slots = rmask.shape[1]
    flat = gi.reshape(-1)
    for t in np.flatnonzero(out):
      flat[t] = t * slots + int(np.argmax(rmask[t]))
    batch[key] = flat.reshape(gi.shape)
  return batch


def _boltz_smiles_atom_names(batch, fold_input):
  """Name a SMILES ligand's atoms the way boltz does: element + canonical rank.

  boltz (parse/schema.py) adds hydrogens, ranks EVERY atom with RDKit's
  CanonicalRankAtoms and names each `SYMBOL + (rank + 1)` -- ibuprofen's heavy
  atoms become C28, C31, C29, ... where AF3's user CCD names them C1, C2, ....
  Atom names are a model INPUT (their characters are embedded per atom), so the
  convention is not cosmetic: s_inputs read corr 0.62 against boltz on a SMILES
  ligand until this. One token per heavy atom, in the SMILES' own atom order.
  """
  from rdkit import Chem
  from rdkit.Chem import AllChem
  asym_id = np.asarray(batch['asym_id'])
  chars = np.array(batch['ref_atom_name_chars'])
  mask = np.asarray(batch['ref_mask']).astype(bool)
  asym_of = _chain_asym_ids(batch, fold_input)
  for chain in fold_input.chains:
    smiles = getattr(chain, 'smiles', None)
    if not smiles:
      continue
    mol = AllChem.AddHs(Chem.MolFromSmiles(smiles))
    rank = list(AllChem.CanonicalRankAtoms(mol))
    names = [a.GetSymbol().upper() + str(rank[a.GetIdx()] + 1)
             for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    grp = asym_of.get(str(chain.id))
    tokens = np.flatnonzero(asym_id == grp) if grp is not None else np.array([], int)
    if len(tokens) != len(names):
      continue      # not one token per heavy atom; leave AF3's names alone
    for t, nm in zip(tokens, names):
      slot = int(np.argmax(mask[t]))
      code = [ord(c) - 32 for c in nm[:4]] + [0] * (4 - len(nm[:4]))
      chars[t, slot] = code
    _smiles_bond_orders(batch, tokens, Chem.MolFromSmiles(smiles))
  batch['ref_atom_name_chars'] = chars
  return batch


def _rdkit_bond_orders(batch, fold_input):
  """A CCD component's ligand-ligand bond ORDERS as RDKit types them (features.rdkit_ccd_bond_orders).

  features._ccd_bond_orders reads the CCD's pdbx_aromatic_flag, which is N on rings RDKit perceives as aromatic
  (uracil, guanine's six-membered ring, a pyridone); boltz reads RDKit's bond types (boltz 2.2.1
  data/parse/schema.py:766). Only a bond inside one CCD residue is retyped; a link between residues stays COVALENT,
  and a component from the job's userCCD, a metal complex or one RDKit cannot sanitise keeps the CCD's flags. A SMILES
  ligand is typed from its own mol afterwards (_boltz_smiles_atom_names)."""
  from alphafold3.constants import chemical_components
  from alphafold3.cpp import cif_dict
  from alphafold3.model import features
  key = 'tokens_to_ligand_ligand_bonds:gather_idxs'
  layout = batch.get('token_atoms_layout')
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  if key not in batch or 'ligand_ligand_bond_order' not in batch or layout is None:
    return batch
  user_text = getattr(fold_input, 'user_ccd', None) if fold_input is not None else None
  user = set(cif_dict.parse_multi_data_cif(user_text)) if user_text else set()
  ccd = chemical_components.Ccd()
  pairs = np.asarray(batch[key])
  gmask = np.asarray(batch.get('tokens_to_ligand_ligand_bonds:gather_mask',
                               np.ones_like(pairs))).astype(bool).all(-1)
  asym = np.asarray(batch['asym_id']).reshape(-1)
  resi = np.asarray(batch['residue_index']).reshape(-1)
  amask = np.asarray(batch['ref_mask']).astype(bool)
  orders = np.array(batch['ligand_ligand_bond_order'])

  def atom(t):
    live = np.flatnonzero(amask[t])
    return (str(layout.res_name[t, live[0]]), str(layout.atom_name[t, live[0]])) if live.size else (None, None)

  for k, (a, b) in enumerate(pairs):
    a, b = int(a), int(b)
    if not gmask[k] or (asym[a], resi[a]) != (asym[b], resi[b]):
      continue
    (res, name_a), (res_b, name_b) = atom(a), atom(b)
    if res is None or res != res_b or res in user:
      continue
    table = features.rdkit_ccd_bond_orders(ccd, res)
    if table is not None:
      orders[k] = table.get(tuple(sorted((name_a, name_b))), orders[k])
  batch['ligand_ligand_bond_order'] = orders
  return batch


def _smiles_bond_orders(batch, tokens, mol):
  """Ligand-ligand bond ORDERS for a SMILES ligand, from its RDKit mol.

  features._ccd_bond_orders reads a component's CCD bond table and a SMILES
  ligand has none, so every one of its bonds was OTHER. boltz types them from
  the sanitised mol -- SINGLE / DOUBLE / TRIPLE / AROMATIC -- which is what its
  type_bonds embedding was trained on: 30 pairs of ibuprofen read
  token_bonds_type max|d| 7.1 until this. `tokens` are the ligand's tokens in
  heavy-atom order (one per atom).
  """
  from alphafold3.model import features
  key = 'tokens_to_ligand_ligand_bonds:gather_idxs'
  if key not in batch or 'ligand_ligand_bond_order' not in batch:
    return
  from rdkit import Chem
  code = {Chem.BondType.SINGLE: features.BOND_ORDER_SINGLE,
          Chem.BondType.DOUBLE: features.BOND_ORDER_DOUBLE,
          Chem.BondType.TRIPLE: features.BOND_ORDER_TRIPLE,
          Chem.BondType.AROMATIC: features.BOND_ORDER_AROMATIC}
  atom_of = {int(t): i for i, t in enumerate(tokens)}
  pairs = np.asarray(batch[key])
  gmask = np.asarray(batch.get('tokens_to_ligand_ligand_bonds:gather_mask',
                               np.ones_like(pairs))).astype(bool).all(-1)
  orders = np.array(batch['ligand_ligand_bond_order'])
  for k, (a, b) in enumerate(pairs):
    if not gmask[k] or int(a) not in atom_of or int(b) not in atom_of:
      continue
    bond = mol.GetBondBetweenAtoms(atom_of[int(a)], atom_of[int(b)])
    if bond is not None:
      orders[k] = code.get(bond.GetBondType(), features.BOND_ORDER_OTHER)
  batch['ligand_ligand_bond_order'] = orders


def _modified_residue_positions(fold_input, asym_of):
  """Return (asym_id, 1-based residue index) for each retained modification."""
  positions = set()
  for chain in fold_input.chains:
    grp = asym_of.get(str(chain.id))
    if grp is None:
      continue                  # the cleaning dropped this chain
    mods = (getattr(chain, 'ptms', None)
            or getattr(chain, 'modifications', None) or ())
    for _code, residue in mods:
      positions.add((grp, _authored_residue_id(fold_input, chain, residue)))
  return positions


def _mark_modified_residues(batch, fold_input, unknown_restype=False):
  """Add `is_modified`, and optionally give those tokens the unknown restype.

  Only Boltz-2 reads either, and it needs BOTH: its modified-residue conditioning
  and the unknown restype are the joint signature it was trained to read as "this
  token is a modified residue, take its shape from the reference conformer".
  Measured on phospho-ubiquitin with the residue kept as one token: restype alone
  leaves the phosphate 6.42 A out, the flag alone 6.53 A, and the two together
  3.10 A with a chemically correct 1.61 A OG-P bond. Every other family ignores
  both and keeps AlphaFold 3's convention, the PARENT restype -- which is why
  the restype change is opt-in rather than implied by there being modifications.

  Tokens are found by (chain, residue index) rather than by position: under
  AlphaFold 3's convention a modified residue is ATOMISED into one token per
  atom, so several tokens share one residue index.
  """
  from alphafold3.constants import residue_names

  wanted = _modified_residue_positions(fold_input, _chain_asym_ids(batch, fold_input))
  residue_index = np.asarray(batch['residue_index'])
  asym_id = np.asarray(batch['asym_id'])
  flag = np.zeros(residue_index.shape, np.int32)
  for token in range(residue_index.shape[0]):
    if (int(asym_id[token]), int(residue_index[token])) in wanted:
      flag[token] = 1
  batch['is_modified'] = flag
  if unknown_restype and flag.any():
    vocab = list(residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP)
    unknown = vocab.index(residue_names.UNK)
    sel = flag.astype(bool)
    # genuine Boltz-2 (tokenize/boltz2.py, a modified residue tokenised at residue level): res_type is its CHAIN's
    # unknown, get_unk_token(chain) - a nucleic chain's N (our 30; a DNA chain's DN reads 30 too and model.py adds
    # Boltz's DN row on a DNA token). The protein unknown on a modified RNA base stretched 2'-O-methylguanosine's
    # O2'-CM2 to 2.6-2.7 A where genuine Boltz-2 holds 1.55-1.71.
    nucleic = np.zeros(flag.shape, bool)
    for k in ('is_rna', 'is_dna'):
      if k in batch:
        nucleic |= np.asarray(batch[k]).astype(bool).reshape(-1)
    aatype = np.array(batch['aatype'])
    aatype[sel & ~nucleic] = unknown
    aatype[sel & nucleic] = residue_names.POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP - 1
    batch['aatype'] = aatype
    if batch.get('msa') is not None:
      # boltz builds the query row from its tokens, so a modified residue reads the protein UNK there (and in the
      # query's copies), a nucleotide too; homolog rows keep their own letters
      msa, prof = np.array(batch['msa']), np.array(batch['profile'], np.float32)
      live = np.asarray(batch['msa_mask']).astype(bool)
      for chain in np.unique(asym_id[sel]):
        cols = np.flatnonzero(asym_id == chain)
        query = (msa[:, cols] == msa[0, cols]).all(-1) & live[:, cols].any(-1)
        for t in np.flatnonzero(sel & (asym_id == chain)):
          old = int(msa[0, t])
          n = max(int(live[:, t].sum()), 1)
          prof[t, old] -= query.sum() / n
          prof[t, unknown] += query.sum() / n
          msa[query, t] = unknown
      batch['msa'], batch['profile'] = msa, np.clip(prof, 0.0, 1.0).astype(np.asarray(batch['profile']).dtype)
    # ...and its representative atom is its first (parse_ccd_residue's atom_center=0, atom_disto=0)
    key = 'token_atoms_to_pseudo_beta'
    if f'{key}:gather_idxs' in batch:
      idxs = np.array(batch[f'{key}:gather_idxs'])
      mask = np.array(batch[f'{key}:gather_mask'])
      ref_mask = np.asarray(batch['ref_mask']).astype(bool)
      for t in np.nonzero(sel)[0]:
        on = np.nonzero(ref_mask[t])[0]
        if on.size:
          idxs[t] = t * ref_mask.shape[1] + int(on[0])
          mask[t] = True
      batch[f'{key}:gather_idxs'] = idxs
      batch[f'{key}:gather_mask'] = mask
  return batch


def cyclic_period(batch, chains=True, fold_input=None):
  """Wrap the relative-position encoding, so a chain has no N- or C-terminus.

  Not an AlphaFold 3 feature and not specific to any one model: the encoding is
  shared, so every family in this package honours it (see
  featurization.create_relative_encoding). A period of 0 means "not cyclic", so
  leaving this off is byte-identical to before.

  chains=True makes every polymer chain wrap at its own length; a sequence of
  chain ids wraps only those (fold_input maps the ids to asym_ids); a dict gives
  explicit per-chain periods, keyed by asym_id.

  The period is the chain's RESIDUE count, not its token count: a ligand
  contributes many tokens at one residue index, and wrapping on token count
  would misplace every polymer offset in the same chain.
  """
  asym_id = np.asarray(batch['asym_id'])
  residue_index = np.asarray(batch['residue_index'])
  period = np.zeros(asym_id.shape, np.int32)
  def wrap_at_own_length(a):
    selected = asym_id == a
    period[selected] = len(np.unique(residue_index[selected]))

  if chains is True:
    is_ligand = (np.asarray(batch['is_ligand']).astype(bool)
                 if 'is_ligand' in batch else np.zeros(asym_id.shape, bool))
    is_water = (np.asarray(batch['is_water']).astype(bool)
                if 'is_water' in batch else np.zeros(asym_id.shape, bool))
    polymer = (asym_id > 0) & ~is_ligand & ~is_water
    for a in np.unique(asym_id[polymer]):
      wrap_at_own_length(a)
  elif isinstance(chains, dict):
    for key, value in chains.items():
      period[asym_id == int(key)] = int(value)
  else:
    if fold_input is None:
      raise ValueError('naming cyclic chains by id needs fold_input=')
    by_id = _chain_asym_ids(batch, fold_input)
    unknown = set(chains) - set(by_id)
    if unknown:
      raise ValueError(f'no chain(s) {sorted(unknown)} in this input; it has '
                       f'{sorted(by_id)}')
    for chain_id in chains:
      wrap_at_own_length(by_id[chain_id])
  batch['cyclic_period'] = period
  return batch


# Backbone atom pair that links residue i to residue i+1, per polymer class.
_LINK_ATOMS = (('C', 'N'), ("O3'", 'P'))


def _ccd_is_ligand(name, ccd_kind):
  """protenix get_mol_type: a residue whose CCD type is neither peptide (PEPTIDE-LIKE aside), DNA nor RNA is a ligand;
  PEPTIDE-LIKE (PNA) is left out, as native carries no links between those."""
  kind = ccd_kind(name)
  return bool(kind) and not ('PEPTIDE' in kind or 'DNA' in kind or 'RNA' in kind)


def _atomized_backbone_bonds(batch, fold_input=None, mode=True):
  """Restore the peptide bonds AlphaFold 3 drops at every atomised residue.

  AF3 extracts inter-residue bonds only where one side is a LIGAND chain
  (inter_chain_bonds.get_polymer_ligand_and_ligand_ligand_bonds), so a residue that
  is atomised INSIDE a polymer chain keeps its own CCD bonds and its declared
  covalent links but loses the backbone bond to each neighbour. AF3 does not miss
  them -- its relative-position encoding still places the atoms on one chain,
  because they share a residue index -- but atomworks emits them, so RF3 was trained
  with them present. On 5KX0, a 26-residue cyclic peptide with 11 atomised
  D-residues, native RF3's token_bonds carries 97 pairs and ours carried 83: every
  one of the 14 missing was a junction bond at an atomised residue.

  Bonds are written into the free (masked-off) rows of the ligand-ligand gather, so
  the batch keeps its shapes. Both directions are written: atomworks' matrix is
  symmetric, and AF3's featurisation gives only one direction.

  Not applied to the head-to-tail bond of a cyclic chain -- see cyclic_period, which
  is how every model in this package is told about that, and which is shared rather
  than RF3-specific.

  mode 'both_atomized': of3 -- token_bonds keeps a bond only when BOTH atoms are atomised (filter_fully_atomized_bonds), so
  a link counts between two consecutive non-standard residues and never to a standard neighbour.
  mode 'protenix': protenix's get_bond_features drops std-std, std-unstd and inter-unstd polymer bonds, so a link
  counts only where a partner's CCD type makes it a ligand (ACE, the PXZ chromophore), not a modified peptide.
  mode 'esm': esm's compute_token_bonds -- protein links only (prev C - N, C - next N) at an atomised residue, and a
  residue without that atom (PXZ, ACE, NH2) links through its first atomised token; no nucleic links, no CCD extras.
  """

  layout = batch.get('token_atoms_layout')
  if layout is None:
    return batch
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout

  ref_mask = np.asarray(batch['ref_mask']).astype(bool)
  num_token, num_dense = ref_mask.shape[-2], ref_mask.shape[-1]

  standard = _standard_residue_names()
  # residues in token order: (chain, res_id) -> [res_name, {atom_name: token}]
  residues = {}
  for t in range(num_token):
    for s in range(num_dense):
      if not ref_mask[t, s]:
        continue
      name = str(layout.atom_name[t, s])
      if not name:
        continue
      rkey = (str(layout.chain_id[t, s]), int(layout.res_id[t, s]))
      entry = residues.setdefault(rkey, [str(layout.res_name[t, s]), {}])
      entry[1].setdefault(name, t)

  from alphafold3.model import features as af3_features
  atomized = af3_features.ATOMIZED_RESIDUES
  ccd_kind = None
  if mode == 'protenix':
    from alphafold3.constants import chemical_components
    _ccd = chemical_components.Ccd(user_ccd=getattr(fold_input, 'user_ccd', None))
    ccd_kind = lambda name: ''.join((_ccd.get(name) or {}).get('_chem_comp.type', ())).upper()
  # a declared bond between two consecutive residues is their link (isoAsp joins through CG, not C)
  linked = {frozenset(((str(a[0]), int(a[1])), (str(b[0]), int(b[1]))))
            for a, b in (getattr(fold_input, 'bonded_atom_pairs', None) or ())}
  wanted = []
  keys = list(residues)
  position = fold_input.model_residue_id if fold_input is not None else lambda c, r: r
  for first, second in zip(keys, keys[1:]):
    if first[0] != second[0] or position(*second) != position(*first) + 1:
      continue                              # different chain, or a numbering gap
    (name_a, atoms_a), (name_b, atoms_b) = residues[first], residues[second]
    # esm counts a residue as atom-tokenised by its restype being protein UNK, so
    # an unknown amino acid (X), one token, links to both neighbours too
    # (compute_token_bonds is_atom_tokenized; stock-ESMFold2 unknown case)
    std_a = name_a in standard and not (mode == 'esm' and name_a == 'UNK')
    std_b = name_b in standard and not (mode == 'esm' and name_b == 'UNK')
    if std_a and std_b and first not in atomized and second not in atomized:
      continue                              # AF3 does not drop this one
    if frozenset((first, second)) in linked:
      continue
    if mode == 'both_atomized' and not ((name_a not in standard or first in atomized) and
                                        (name_b not in standard or second in atomized)):
      continue                              # of3 filter_fully_atomized_bonds: both partners atomised
    if mode == 'protenix' and not (_ccd_is_ligand(name_a, ccd_kind) or _ccd_is_ligand(name_b, ccd_kind)):
      continue                              # protenix drops polymer-polymer links: a partner must be a ligand by CCD type
    if mode == 'esm':
      prot = np.asarray(batch['is_protein']).astype(bool).reshape(-1)
      if not (prot[next(iter(atoms_a.values()))] and prot[next(iter(atoms_b.values()))]):
        continue
      lead = lambda atoms: min(atoms.values())
      wanted.append((atoms_a.get('C', lead(atoms_a)), atoms_b.get('N', lead(atoms_b))))
      continue
    for tail, head in _LINK_ATOMS:
      if tail in atoms_a and head in atoms_b:
        wanted.append((atoms_a[tail], atoms_b[head]))
        break
  # a backbone link is a single bond
  _add_token_bonds(batch, wanted, 1)
  if not atomized or mode in ('esm', 'protenix'):
    return batch
  # a standard residue atomised for its ligand bond (features.ATOMIZED_RESIDUES) has no bonds of its own in AF3's table:
  # its CCD bonds, by order (of3's token_bonds keep them too: both ends are atomised)
  from alphafold3.constants import chemical_components
  ccd = chemical_components.Ccd(user_ccd=getattr(fold_input, 'user_ccd', None))
  order_code = {'SING': 1, 'DOUB': 2, 'TRIP': 3, 'AROM': 4}
  by_order = {}
  for rkey in atomized:
    if rkey not in residues:
      continue
    name, atoms = residues[rkey]
    entry = ccd.get(name) or {}
    for x, y, o in zip(entry.get('_chem_comp_bond.atom_id_1', ()), entry.get('_chem_comp_bond.atom_id_2', ()),
                       entry.get('_chem_comp_bond.value_order', ())):
      if x in atoms and y in atoms and atoms[x] != atoms[y]:
        by_order.setdefault(order_code.get(str(o).upper(), 1), []).append((atoms[x], atoms[y]))
  for code, pairs in by_order.items():
    _add_token_bonds(batch, pairs, code)
  return batch


def _ligand_bonded_units(batch, fold_input):
  """RoseTTAFold3's asym_id, entity_id and sym_id, as atomworks 2.2.1 numbers them (stock RF3, foundry 4010e3e2e).

  atomworks' unit is the pn_unit: a polymer chain, or a set of ligand chains joined by declared bonds
  (add_pn_unit_id_annotation: pn_unit_id ','.join(sorted(chain ids)), pn_unit_iid each id + '_1').
    entity   chain entities are numbered over the chain ids sorted as TEXT, then pn_unit entities over the sorted
             pn_unit ids, each new key taking the next number (annotate_entities) -- before any residue moves.
    move     a polymer residue bonded to a ligand is atomised and moved into that ligand's pn_unit, keeping its
             entity (flag_and_reassign_covalent_modifications). The loop walks the declared bonds in order and each
             one moves the WHOLE residue, so a residue bonded to two ligand units ends in the LAST one's.
    asym_id  the rank of the token's pn_unit_iid among the sorted (TEXT) iids: 'AA_1' < 'A_1' < 'B_1'.
    sym_id   the rank of the pn_unit_iid within its entity, same sort (get_within_entity_idx).
  Ids are 1-based here where atomworks counts from 0. Token ORDER is left as featurised: atomworks orders chains by id
  as text too, but the network is equivariant to a permutation of whole chains.

  Keep all retained adjacency here, matching RF3's supplied-AtomArray path:
  InferenceInput.from_atom_array -> AnnotateCovalentModifications -> AtomWorks'
  flag_and_reassign_covalent_modifications (no bond-type filter). See the
  annotated-CIF documentation for the distinct native file-parser policy.
  """
  from alphafold3.model import features as af3_features
  layout = batch.get('token_atoms_layout')
  if layout is None or fold_input is None:
    return batch
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  real = np.asarray(batch['seq_mask']).astype(bool).reshape(-1)
  amask = np.asarray(batch['ref_mask']).astype(bool)
  first = np.where(amask.any(-1), amask.argmax(-1), 0)
  rows = np.arange(amask.shape[0])
  chain = np.asarray(layout.chain_id)[rows, first].astype(str)
  res = np.asarray(layout.res_id)[rows, first].astype(int)
  present = set(chain[real])
  chains = [c for c in fold_input.chains if str(c.id) in present]
  ligands = {str(c.id) for c in chains if isinstance(c, input_lib.Ligand)}
  pairs = tuple(getattr(fold_input, 'bonded_atom_pairs', None) or ())

  def chain_key(c):
    if isinstance(c, input_lib.Ligand):
      return ('ligand', tuple(c.ccd_ids) if c.ccd_ids else ('smiles', str(c.smiles)))
    return (type(c).__name__, tuple(c.to_ccd_sequence()))
  key_of = {str(c.id): chain_key(c) for c in chains}

  # pn_units: ligand chains joined by a declared bond are one
  root = {cid: cid for cid in ligands}
  def find(x):
    while root[x] != x:
      root[x] = root[root[x]]
      x = root[x]
    return x
  lig_bonds = []
  for a, b in pairs:
    ca, cb = str(a[0]), str(b[0])
    if ca in ligands and cb in ligands and ca != cb:
      root[find(ca)] = find(cb)
      lig_bonds.append((a, b))
  members = {}
  for cid in ligands:
    members.setdefault(find(cid), []).append(cid)
  unit_id = {str(c.id): str(c.id) for c in chains}
  for group in members.values():
    for cid in group:
      unit_id[cid] = ','.join(sorted(group))
  iid = lambda uid: ','.join(f'{x}_1' for x in uid.split(','))

  # pn_unit entities, numbered over the sorted pn_unit ids
  def unit_key(uid):
    ids = uid.split(',')
    if len(ids) == 1:
      return ('unit', key_of[ids[0]])
    inside = set(ids)
    bonds = sorted(tuple(sorted(((key_of[str(x[0])], int(x[1]), str(x[2])), (key_of[str(y[0])], int(y[1]), str(y[2])))))
                   for x, y in lig_bonds if str(x[0]) in inside)
    return ('unit', tuple(sorted(key_of[i] for i in ids)), tuple(bonds))
  entity_of_unit, numbered = {}, {}
  for uid in sorted(set(unit_id.values())):
    entity_of_unit[uid] = numbered.setdefault(unit_key(uid), len(numbered) + 1)

  # a residue bonded to a ligand moves into the ligand's pn_unit; the last declared bond decides
  atomized = af3_features.ATOMIZED_RESIDUES
  moved = {}
  for a, b in pairs:
    for poly, lig in ((a, b), (b, a)):
      if str(lig[0]) in ligands and str(poly[0]) not in ligands and (str(poly[0]), int(poly[1])) in atomized:
        moved[(str(poly[0]), int(poly[1]))] = iid(unit_id[str(lig[0])])

  tok_iid = np.array([moved.get((c, int(r)), iid(unit_id[c])) if ok else '' for c, r, ok in zip(chain, res, real)],
                     dtype=object)
  tok_entity = np.array([entity_of_unit[unit_id[c]] if ok else 0 for c, ok in zip(chain, real)])
  asym_rank = {u: k for k, u in enumerate(sorted(set(tok_iid[real])), start=1)}
  sym_rank = {}
  for e in sorted(set(tok_entity[real])):
    for k, u in enumerate(sorted(set(tok_iid[real & (tok_entity == e)])), start=1):
      sym_rank[(e, u)] = k
  # Preserve original job-chain asym_id for TM d0 normalization and interface
  # selection while network features keep RF3's merged pn_unit asym_id.
  batch.setdefault('output_asym_id', np.array(batch['asym_id'], copy=True))
  asym, entity, sym = (np.array(batch[k], copy=True) for k in ('asym_id', 'entity_id', 'sym_id'))
  for t in np.flatnonzero(real):
    asym[t] = asym_rank[tok_iid[t]]
    entity[t] = tok_entity[t]
    sym[t] = sym_rank[(tok_entity[t], tok_iid[t])]
  batch['asym_id'], batch['entity_id'], batch['sym_id'] = asym, entity, sym
  return batch


def _drop_metal_token_bonds(batch, fold_input):
  """of3: a declared bond to a metal atom is no token bond.

  OpenFold3 0.5.0 drops a bond to a metal before tokenising, and its token bonds join atomised tokens alone
  (cleanup.py create_token_bonds -> filter_fully_atomized_bonds); the residue it names stays one token
  (_ligand_bonded_residues 'of3'). AF3's featurisation still gathers the bond, which joined that residue's token to the
  metal (calmodulin Asp21 OD1 - Ca: (20, 149) both ways), and the residue collapsed onto itself in the fold. Masked out
  of both bond gathers; native's featurise.h does the same.
  """
  from alphafold3.common import folding_input as fi
  from alphafold3.constants import chemical_components
  layout = batch.get('token_atoms_layout')
  pairs_in = getattr(fold_input, 'bonded_atom_pairs', None) if fold_input is not None else None
  if layout is None or not pairs_in:
    return batch
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  ligands = {c.id for c in fold_input.chains if isinstance(c, fi.Ligand)}
  ccd = chemical_components.Ccd(user_ccd=getattr(fold_input, 'user_ccd', None))
  metal = lambda end: end[0] in ligands and _ligand_atom_element(fold_input, ccd, end) not in _OF3_NONMETALS
  ref_mask = np.asarray(batch['ref_mask']).astype(bool)
  token_of = {}
  res_tokens = {}
  for t, s in zip(*np.nonzero(ref_mask)):
    cid, rid, aname = str(layout.chain_id[t, s]), int(layout.res_id[t, s]), str(layout.atom_name[t, s])
    token_of.setdefault((cid, rid, aname), int(t))
    res_tokens.setdefault((cid, rid), set()).add(int(t))
  drop = set()
  for a, b in pairs_in:
    a, b = (str(a[0]), int(a[1]), str(a[2])), (str(b[0]), int(b[1]), str(b[2]))
    ma, mb = metal(a), metal(b)
    if not (ma or mb):
      continue
    # AF3's polymer-ligand bond gather may map an atomised polymer residue's bond
    # onto its representative/CA token rather than the specific sidechain atom token,
    # so drop every bond between the metal token and any token of the partner residue.
    ta_set = {token_of[a]} if (ma and a in token_of) else res_tokens.get((a[0], a[1]), set())
    tb_set = {token_of[b]} if (mb and b in token_of) else res_tokens.get((b[0], b[1]), set())
    for ta in ta_set:
      for tb in tb_set:
        drop |= {(ta, tb), (tb, ta)}
  if not drop:
    return batch
  for key in ('tokens_to_polymer_ligand_bonds', 'tokens_to_ligand_ligand_bonds'):
    if f'{key}:gather_idxs' not in batch:
      continue
    idxs = np.asarray(batch[f'{key}:gather_idxs'])
    hit = np.array([(int(x), int(y)) in drop for x, y in idxs], bool).reshape(-1)
    if hit.any():
      mask = np.array(batch[f'{key}:gather_mask'])
      mask[hit] = False
      batch[f'{key}:gather_mask'] = mask
  return batch


def _add_token_bonds(batch, pairs, order_code):
  """Token pairs, both directions, into the free (masked-off) rows of the ligand-ligand bond gather, so the batch keeps
  its shapes; grown if it has too few. order_code is the pairs' bond order."""
  key = 'tokens_to_ligand_ligand_bonds'
  idxs = np.array(batch[f'{key}:gather_idxs'])
  mask = np.array(batch[f'{key}:gather_mask'])
  order = batch.get('ligand_ligand_bond_order')
  present = {(int(a), int(b))
             for (a, b), ok in zip(idxs, mask.all(axis=1)) if ok}
  new = []
  for a, b in pairs:
    for pair in ((a, b), (b, a)):
      if pair not in present:
        present.add(pair)
        new.append(pair)
  if not new:
    return batch

  free = np.flatnonzero(~mask.all(axis=1))
  if free.size < len(new):
    # AF3 sizes this gather from the bond table, so a batch whose only bonds are
    # the ones we are adding arrives with no spare rows. Grow it rather than drop
    # bonds; the bond axis is not a bucketed dimension.
    grow = len(new) - free.size
    idxs = np.concatenate([idxs, np.zeros((grow, 2), idxs.dtype)])
    mask = np.concatenate([mask, np.zeros((grow, 2), mask.dtype)])
    if order is not None:
      order = np.concatenate([np.asarray(order),
                              np.zeros((grow,), np.asarray(order).dtype)])
    free = np.flatnonzero(~mask.all(axis=1))
  rows = free[:len(new)]
  idxs[rows] = np.asarray(new, idxs.dtype)
  mask[rows] = True
  batch[f'{key}:gather_idxs'] = idxs
  batch[f'{key}:gather_mask'] = mask
  if order is not None:
    order = np.array(order)
    order[rows] = order_code
    batch['ligand_ligand_bond_order'] = order
  return batch


def _filter_continuous_polymer_bonds(batch, fold_input):
  """Apply Protenix's polymer exclusion to bonds already in the AF3 gathers.

  The shared featuriser can supply explicit polymer-polymer bonds before the
  model-specific additions run. Protenix/OpenDDE get_bond_features excludes
  inter-residue polymer bonds, then restores only discontinuous ones. Keep
  intra-residue bonds, ligand links, chain breaks and inter-chain crosslinks.
  This changes the network feature only; the authored topology stays intact.
  """
  from alphafold3.constants import chemical_components

  layout = batch.get('token_atoms_layout')
  if layout is None:
    return
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  ccd = chemical_components.Ccd(user_ccd=getattr(fold_input, 'user_ccd', None))
  polymer, kinds = {}, {}
  for name in np.unique(layout.res_name):
    kind = ''.join((ccd.get(str(name)) or {}).get('_chem_comp.type', ())).upper()
    kinds[str(name)] = kind
    polymer[str(name)] = ('PEPTIDE' in kind and kind != 'PEPTIDE-LIKE'
                         or 'DNA' in kind or 'RNA' in kind)
  position = getattr(fold_input, 'model_residue_id', lambda chain, residue: residue)
  token_residues, residue_names = [], {}
  for t, mask in enumerate(np.asarray(batch['ref_mask']).astype(bool)):
    live = np.flatnonzero(mask)
    if not live.size:
      token_residues.append(None)
      continue
    s = live[0]
    chain, residue = str(layout.chain_id[t, s]), int(layout.res_id[t, s])
    residue_names[chain, residue] = str(layout.res_name[t, s])
    token_residues.append((chain, position(chain, residue),
                           polymer[str(layout.res_name[t, s])]))
  # Relative positions imply the ordinary linear backbone only. The vendor
  # removes every other adjacent-polymer bond from token_bonds as well, but
  # that would silently lose an authored disulfide, sidechain staple or
  # noncanonical backbone linkage. Refuse before changing either gather.
  for a, b in getattr(fold_input, 'bonded_atom_pairs', None) or ():
    a, b = tuple(a), tuple(b)
    na, nb = residue_names.get(a[:2]), residue_names.get(b[:2])
    if not (polymer.get(na) and polymer.get(nb) and a[0] == b[0]):
      continue
    pa, pb = position(a[0], int(a[1])), position(b[0], int(b[1]))
    if abs(pa - pb) != 1:
      continue
    if pa > pb:
      a, b, na, nb = b, a, nb, na
    peptide = all('PEPTIDE' in kinds[n] for n in (na, nb))
    nucleic = all('DNA' in kinds[n] or 'RNA' in kinds[n] for n in (na, nb))
    if ((peptide and (a[2], b[2]) == ('C', 'N'))
        or (nucleic and (a[2], b[2]) == ("O3'", 'P'))):
      continue
    raise ValueError(
        'Protenix/Mol1/OpenDDE cannot represent an explicit non-backbone '
        f'bond between adjacent polymer residues: {a!r} -- {b!r}')
  for prefix in ('tokens_to_polymer_ligand_bonds', 'tokens_to_ligand_ligand_bonds'):
    if f'{prefix}:gather_idxs' not in batch:
      continue
    mask = np.array(batch[f'{prefix}:gather_mask'])
    for row in np.flatnonzero(mask.all(axis=1)):
      a, b = batch[f'{prefix}:gather_idxs'][row]
      left, right = token_residues[a], token_residues[b]
      if (left is not None and right is not None and left[2] and right[2]
          and left[0] == right[0] and abs(left[1] - right[1]) == 1):
        mask[row] = False
    batch[f'{prefix}:gather_mask'] = mask


def _restraint_bond_pairs(fold_input, *, implicit_nucleic=False):
  """Project annotated topology to added restraints without changing the graph."""
  pairs = getattr(fold_input, 'bonded_atom_pairs', None) or ()
  kinds = getattr(fold_input, 'bonded_atom_types', None) or ('covale',) * len(pairs)
  if not pairs or not fold_input.bonds_are_topology:
    return tuple(pair for pair, kind in zip(pairs, kinds, strict=True) if kind == 'covale')
  positions, standard = {}, {}
  chains = tuple(fold_input.protein_chains)
  if implicit_nucleic:
    chains += (*fold_input.rna_chains, *fold_input.dna_chains)
  for chain in chains:
    protein = isinstance(chain, input_lib.ProteinChain)
    letters = (residue_names.PROTEIN_TYPES_ONE_LETTER if protein else
               'ACGU' if isinstance(chain, input_lib.RnaChain) else 'ACGT')
    numbers = (fold_input.residue_numbering or {}).get(chain.id, range(1, len(chain.sequence) + 1))
    modified = {position for _, position in (chain.ptms if protein else chain.modifications)}
    for position, (number, letter) in enumerate(zip(numbers, chain.sequence, strict=True), 1):
      key = (chain.id, int(number))
      positions[key] = fold_input.model_residue_id(chain.id, int(number)) if fold_input.model_residue_numbering else position
      if position not in modified and letter in letters:
        standard[key] = ('C', 'N') if protein else ("O3'", 'P')
  orders = fold_input.bonded_atom_orders or ('?',) * len(pairs)
  retained = []
  for (a, b), order, kind in zip(pairs, orders, kinds, strict=True):
    if kind != 'covale':
      continue
    ka, kb = tuple(a[:2]), tuple(b[:2])
    if ka in standard and kb in standard and a[0] == b[0] and order == 'sing':
      left, right = sorted((a, b), key=lambda atom: positions[tuple(atom[:2])])
      if (standard[ka] == standard[kb] == (left[2], right[2])
          and positions[tuple(right[:2])] == positions[tuple(left[:2])] + 1):
        continue
    retained.append((a, b))
  return tuple(retained)


def _declared_polymer_bonds(batch, fold_input, rule='all'):
  """bondedAtomPairs that AF3 does not featurise, as token bonds, by the vendor's own rule.

  AF3 keeps a declared bond with a ligand on one side, a modified (atomised) residue's included, one way; a bond between
  two polymer residues never reaches its token bonds.

    'all'            boltz-2: its tokeniser makes every bond between two tokens a token bond (type + 1). A disulfide to
                     a D-Cys folded 21.7 A apart without it, against native's 2.4.
    'discontinuous'  protenix and opendde: `include_discont_poly_poly_bonds=True` at inference keeps a polymer-polymer
                     bond only between residues more than one apart or in different chains (head-to-tail ring closures,
                     staples, lactones), and every bond of a non-standard residue to a ligand.
    'ligand'         rf3: atomworks drops every bond between two non-atomised tokens, but keeps a modified (atomised)
                     residue's bonds, to a ligand or to another residue (BF6's backbone links).
  """
  from alphafold3.model import features

  rule = 'all' if rule is True else rule
  if rule == 'discontinuous' and fold_input is not None:
    _filter_continuous_polymer_bonds(batch, fold_input)
  if rule in ('all', 'esm'):
    # Sequence builders leave ordinary RNA/DNA connectivity implicit.
    # Serializing a structure's topology must not add those bonds as restraints.
    pairs_in = _restraint_bond_pairs(fold_input, implicit_nucleic=True)
  elif rule == 'discontinuous':
    # Protenix/Mol1/OpenDDE explicitly exclude struct_conn metalc in their parsers.
    pairs_in = getattr(fold_input, 'covalent_bond_pairs',
                       getattr(fold_input, 'bonded_atom_pairs', None))
  else:
    # RF3 uses all retained bond adjacency, including coordination.
    pairs_in = getattr(fold_input, 'bonded_atom_pairs', None)
  layout = batch.get('token_atoms_layout')
  if not pairs_in or layout is None:
    return batch
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  covalent_pairs = {frozenset(pair) for pair in (
      getattr(fold_input, 'covalent_bond_pairs', pairs_in) or ())} if rule == 'ligand' else set()
  polymers = {c.id for c in fold_input.chains if type(c).__name__ in ('ProteinChain', 'RnaChain', 'DnaChain')}
  standard = _standard_residue_names()
  ref_mask = np.asarray(batch['ref_mask']).astype(bool)
  token_of, res_name = {}, {}
  for t, s in zip(*np.nonzero(ref_mask)):
    key = (str(layout.chain_id[t, s]), int(layout.res_id[t, s]), str(layout.atom_name[t, s]))
    token_of.setdefault(key, int(t))
    res_name[key[:2]] = str(layout.res_name[t, s])
  pairs = []
  ccd_kind = None
  if rule == 'discontinuous':
    from alphafold3.constants import chemical_components
    _ccd = chemical_components.Ccd(user_ccd=getattr(fold_input, 'user_ccd', None))
    ccd_kind = lambda name: ''.join((_ccd.get(name) or {}).get('_chem_comp.type', ())).upper()
  for a, b in pairs_in:
    a, b = tuple(a), tuple(b)
    extra_retained_edge = rule == 'ligand' and frozenset((a, b)) not in covalent_pairs
    poly_a, poly_b = a[0] in polymers, b[0] in polymers
    if poly_a and poly_b:
      if rule == 'ligand' and all(
          res_name.get((str(p[0]), int(p[1]))) in standard
          and (str(p[0]), int(p[1])) not in features.ATOMIZED_RESIDUES
          for p in (a, b)):
        continue                            # rf3: kept only from an atomised (non-standard) residue
      if (rule == 'discontinuous' and a[0] == b[0]
          and abs(fold_input.model_residue_id(a[0], int(a[1]))
                  - fold_input.model_residue_id(b[0], int(b[1]))) <= 1
          and not (_ccd_is_ligand(res_name.get((str(a[0]), int(a[1])), ''), ccd_kind)
                   or _ccd_is_ligand(res_name.get((str(b[0]), int(b[1])), ''), ccd_kind))):
        continue                            # adjacent polymer residues: protenix leaves the link to the chain
    elif poly_a or poly_b:
      poly = a if poly_a else b
      if (res_name.get((str(poly[0]), int(poly[1]))) in standard
          and not (extra_retained_edge and (str(poly[0]), int(poly[1])) in features.ATOMIZED_RESIDUES)):
        continue                            # AF3 featurises a standard residue's bond to a ligand itself
    elif not extra_retained_edge:
      continue                              # ligand-ligand: AF3's own
    # RF3's supplied graph also retains coordination, which AF3's covalent-only
    # gathers omit, including ligand-ligand and atomized standard-residue edges.
    ta, tb = token_of.get(a), token_of.get(b)
    if ta is not None and tb is not None and ta != tb:
      pairs.append((ta, tb))
  return _add_token_bonds(batch, pairs, features.BOND_ORDER_COVALENT)


def _check_ccd_leaving(batch, fold_input, polymer_only=False, implicit_backbone=False):
  """Warn if a declared bond's CCD leaving atom is still in the layout: the featuriser has to drop it before
  tokenising (featurise_input's ccd_leaving_atoms, which an older caller does not pass)."""
  from absl import logging
  from alphafold3.constants import chemical_components
  from alphafold3.model.pipeline import structure_cleaning

  pairs_in = (getattr(fold_input, 'covalent_bond_pairs', fold_input.bonded_atom_pairs)
              if fold_input is not None else None)
  if pairs_in and implicit_backbone and fold_input.bonds_are_topology:
    pairs_in = _restraint_bond_pairs(fold_input, implicit_nucleic=True)
  layout = batch.get('token_atoms_layout')
  if not pairs_in or layout is None:
    return
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  ref_mask = np.asarray(batch['ref_mask']).astype(bool)
  present, res_name = set(), {}
  for t, a in zip(*np.nonzero(ref_mask)):
    key = (str(layout.chain_id[t, a]), int(layout.res_id[t, a]))
    present.add(key + (str(layout.atom_name[t, a]),))
    res_name[key] = str(layout.res_name[t, a])
  ccd = chemical_components.Ccd(user_ccd=getattr(fold_input, 'user_ccd', None))
  from alphafold3.common import folding_input as fi
  ligand = {c.id for c in fold_input.chains if isinstance(c, fi.Ligand)} if polymer_only else set()
  left = sorted(k + (n,) for k, names in structure_cleaning.declared_bond_leaving_atoms(pairs_in, res_name, ccd).items()
                for n in names if k + (n,) in present and k[0] not in ligand)
  if left:
    logging.warning('declared-bond leaving atoms still present (featurised without ccd_leaving_atoms?): %s', left[:8])


def _declared_bond_feature(batch, fold_input):
  """chai-1's TokenBondRestraint: a (tokens, tokens) 0/1 matrix with [left, right] = 1 for each declared bond, every
  kind (polymer-polymer, residue-ligand, ligand-ligand), in its declared direction only; nothing else, not even a
  ligand's own bonds. chai-lab fills it from its covalent restraints and glycan strings (chai1.py,
  get_atom_covalent_bond_pairs_from_constraints) and projects it into both its trunk and its structure pair inputs.
  Annotated structures carry topology instead of added restraints: only their known standard backbone links are
  intrinsic. Keep the complete graph for chemistry/output and omit those links from this projection alone."""
  num = np.asarray(batch['ref_mask']).shape[0]
  out = np.zeros((num, num), np.float32)
  pairs_in = _restraint_bond_pairs(fold_input, implicit_nucleic=True)
  layout = batch.get('token_atoms_layout')
  if pairs_in and layout is not None:
    layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
    ref_mask = np.asarray(batch['ref_mask']).astype(bool)
    token_of = {}
    for t, s in zip(*np.nonzero(ref_mask)):
      token_of.setdefault((str(layout.chain_id[t, s]), int(layout.res_id[t, s]), str(layout.atom_name[t, s])), int(t))
    for a, b in pairs_in:
      ta, tb = token_of.get(tuple(a)), token_of.get(tuple(b))
      if ta is not None and tb is not None:
        out[ta, tb] = 1.0
  batch['declared_bonds'] = out
  return batch


def check_template_features_supported(fold_input, batch):
  """Refuse annotated template requests the native featurizer skipped."""
  if not fold_input.bonds_are_topology:
    return
  supplied = [c.id for c in fold_input.protein_chains if c.templates]
  if not supplied:
    return
  layout = batch['token_atoms_layout']
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  coverage = np.asarray(batch['template_atom_mask']).any(axis=(0, 2))
  for chain in supplied:
    tokens = np.asarray(layout.chain_id[:, 0]) == chain
    if not coverage[tokens].any():
      raise ValueError(f'Chain {chain}: supplied templates have no encoded coordinates; '
                       'the upstream featurizer skips protein chains with four or fewer tokens')


def check_constraints_supported(fold_input, spec):
  """Reject supplied conditioning that the selected model cannot consume."""
  if fold_input is None:
    return
  if fold_input.bonds_are_topology:
    if not spec.supports_templates and (fold_input.template_search_chains or any(
        c.templates or c.templates is None for c in fold_input.protein_chains)):
      raise ValueError(f'{spec.name} has no encoder for supplied structural templates')
    if 'protein' not in spec.msa_chain_types and any(
        c.unpaired_msa or c.paired_msa or c.unpaired_msa is None or c.paired_msa is None
        for c in fold_input.protein_chains):
      raise ValueError(f'{spec.name} has no encoder for supplied MSAs')
    if 'rna' not in spec.msa_chain_types and any(
        c.unpaired_msa or c.unpaired_msa is None for c in fold_input.rna_chains):
      raise ValueError(f'{spec.name} has no encoder for supplied RNA MSAs')
  if spec.engine == 'af2':
    from alphafold3.af2.features import protein_chains
    protein_chains(fold_input)
  if not getattr(fold_input, 'constraints', ()):
    return
  knobs = spec.featurise or {}
  if not (knobs.get('constraints') or knobs.get('bioemu2_features')):
    raise ValueError(
        f'{spec.name} was not trained with pocket or contact conditioning and cannot honour the input\'s '
        '`constraints`; boltz2 and chai1 take pocket and contact constraints, bioemu2 contacts only')
  _check_constraints(fold_input, spec.name, pocket=knobs.get('constraints') in ('boltz2', 'chai1'))


def check_templates_supported(fold_input, spec):
  """Refuse supplied templates for models without a template stack, naming the chain."""
  if fold_input is None or spec.supports_templates:
    return
  for c in fold_input.chains:
    if getattr(c, 'templates', None):
      raise ValueError(f'chain {c.id}: {spec.name} has no template stack and cannot use the input\'s templates; '
                       'remove them (or set "templates": []) to fold without')


def _check_constraints(fold_input, model, pocket=True, force=False):
  """Refuse what `model` cannot honour rather than drop it: a pocket where only contacts are trained, and `force`
  (boltz's inference-time steering potential, not implemented here)."""
  from alphafold3.common import folding_input as fi
  for k, c in enumerate(fold_input.constraints):
    if not pocket and isinstance(c, fi.PocketConstraint):
      raise ValueError(f'constraints[{k}]: {model} was trained with contact conditioning only, not pockets')
    if c.force and not force:
      raise ValueError(f'constraints[{k}]: force (steering the sampler toward the constraint) is not implemented '
                       f'for {model}; drop it to condition the network only')


def _constraint_tokens(batch, fold_input):
  """Per token, in batch order: (chain_id, res_id, atom names), read off the token-atom layout after every
  featurisation rewrite, plus the set of ligand chain ids. Padding tokens have chain_id ''."""
  from alphafold3.common import folding_input as fi
  layout = batch.get('token_atoms_layout')
  layout = layout.item() if getattr(layout, 'ndim', None) == 0 else layout
  ref_mask = np.asarray(batch['ref_mask']).astype(bool)
  num = ref_mask.shape[0]
  sequence_positions = {chain: {residue: i for i, residue in enumerate(numbers, 1)}
                        for chain, numbers in (fold_input.residue_numbering or {}).items()}
  tokens = [('', 0, set()) for _ in range(num)]
  for t in range(num):
    live = np.nonzero(ref_mask[t])[0]
    if live.size:
      s = live[0]
      chain, residue = str(layout.chain_id[t, s]), int(layout.res_id[t, s])
      residue = sequence_positions.get(chain, {}).get(residue, residue)
      tokens[t] = (chain, residue,
                   {str(layout.atom_name[t, a]) for a in live})
  ligand = {c.id for c in fold_input.chains if isinstance(c, fi.Ligand)}
  return tokens, ligand


def _boltz_token_matches(tokens, ligand, spec, where):
  """Token indices a constraint endpoint names, as boltz's token_spec_to_ids resolves it: a polymer residue by
  (chain, residue) -- every token of it --, a ligand atom by (chain, atom name) -- its one atom token."""
  chain, res = spec[0], spec[1]
  atom = spec[2] if len(spec) == 3 else None
  if chain in ligand:
    if atom is None:
      raise ValueError(f'{where} {list(spec)}: a ligand token is named by its atom, [chain, res_id, atom_name]')
    hit = [t for t, (c, r, names) in enumerate(tokens) if c == chain and r == res and atom in names]
  else:
    if atom is not None:
      raise ValueError(f'{where} {list(spec)}: boltz2 conditions polymer residues, [chain, res_id], not atoms')
    hit = [t for t, (c, r, _) in enumerate(tokens) if c == chain and r == res]
  if not hit:
    raise ValueError(f'{where} {list(spec)} names no token of the input')
  return hit


def _boltz2_constraints(batch, fold_input):
  """boltz-2's contact_conditioning and contact_threshold (featurizerv2.py process_token_features, inference
  branch): every pair UNSELECTED; a pocket marks [binder, pocket] BINDER>POCKET and [pocket, binder] POCKET>BINDER
  at its distance, for every token of each pocket residue; then a contact marks CONTACT both ways between the FIRST
  token each end names. Later writes win. All UNSELECTED becomes all UNSPECIFIED, padding -1 (a zero one-hot)."""
  from alphafold3.common import folding_input as fi
  from alphafold3.model.pipeline import bioemu2_features as bf
  _check_constraints(fold_input, 'boltz2')
  tokens, ligand = _constraint_tokens(batch, fold_input)
  num = len(tokens)
  cls = np.full((num, num), bf.CONTACT_CLASSES['UNSELECTED'], np.int32)
  thr = np.zeros((num, num), np.float32)
  pockets = [(k, c) for k, c in enumerate(fold_input.constraints) if isinstance(c, fi.PocketConstraint)]
  contacts = [(k, c) for k, c in enumerate(fold_input.constraints) if isinstance(c, fi.ContactConstraint)]
  for k, c in pockets:
    binder = np.array([tok[0] == c.binder for tok in tokens])
    for spec in c.contacts:
      for t in _boltz_token_matches(tokens, ligand, spec, f'constraints[{k}] pocket'):
        cls[binder, t] = bf.CONTACT_CLASSES['BINDER>POCKET']
        cls[t, binder] = bf.CONTACT_CLASSES['POCKET>BINDER']
        thr[binder, t] = thr[t, binder] = c.max_distance
  for k, c in contacts:
    i = _boltz_token_matches(tokens, ligand, c.token1, f'constraints[{k}] token1')[0]
    j = _boltz_token_matches(tokens, ligand, c.token2, f'constraints[{k}] token2')[0]
    cls[i, j] = cls[j, i] = bf.CONTACT_CLASSES['CONTACT']
    thr[i, j] = thr[j, i] = c.max_distance
  if np.all(cls == bf.CONTACT_CLASSES['UNSELECTED']):
    cls[:] = bf.CONTACT_CLASSES['UNSPECIFIED']
  pad = np.array([not tok[0] for tok in tokens])
  cls[pad, :] = cls[:, pad] = -1
  thr[pad, :] = thr[:, pad] = 0
  batch['contact_conditioning'] = cls
  batch['contact_threshold'] = thr
  return batch


def _chai1_constraints(batch, fold_input):
  """chai-1's TokenDistanceRestraint and TokenPairPocketRestraint (generators/token_dist_restraint.py,
  token_pair_pocket_restraint.py; restraint_context.load_manual_restraints_for_chai1): distances, -1 where none. A
  contact sets [token1, token2] only -- not symmetric --, a pocket [pocket residue, every token of the binder chain].
  Each end must be a standard protein residue of exactly one token (chai names it by its one-letter code and
  asserts the match); a ligand can only be a pocket's binder. Where chai-lab logs the failure and drops EVERY
  restraint, this raises."""
  from alphafold3.common import folding_input as fi
  from alphafold3.constants import residue_names
  _check_constraints(fold_input, 'chai1')
  tokens, _ = _constraint_tokens(batch, fold_input)
  seq = {c.id: c.sequence for c in fold_input.chains if isinstance(c, fi.ProteinChain)}

  def residue(spec, where):
    if len(spec) == 3:
      raise ValueError(f'{where} {list(spec)}: chai1 conditions residues, [chain, res_id], not atoms')
    chain, res = spec
    if chain not in seq:
      raise ValueError(f'{where} {list(spec)}: chai1 restrains protein residues only (a ligand only as a binder)')
    if isinstance(res, bool) or not isinstance(res, (int, np.integer)) or res < 1 or res > len(seq[chain]):
      raise ValueError(
          f'{where} {list(spec)}: residue {res} out of range 1..{len(seq[chain])} for chain {chain!r}'
      )
    if seq[chain][res - 1] not in residue_names.PROTEIN_TYPES_ONE_LETTER + ('X',):
      raise ValueError(f'{where} {list(spec)}: chai1 restrains standard residues only')
    hit = [t for t, (c, r, _) in enumerate(tokens) if c == chain and r == res]
    if len(hit) != 1:
      raise ValueError(f'{where} {list(spec)}: chai1 wants a residue of exactly one token, found {len(hit)}')
    return hit[0]

  num = len(tokens)
  contact = np.full((num, num), -1.0, np.float32)
  pocket = np.full((num, num), -1.0, np.float32)
  for k, c in enumerate(fold_input.constraints):
    if isinstance(c, fi.ContactConstraint):
      contact[residue(c.token1, f'constraints[{k}] token1'), residue(c.token2, f'constraints[{k}] token2')] = (
          c.max_distance)
    else:
      binder = np.array([tok[0] == c.binder for tok in tokens])
      for spec in c.contacts:
        pocket[residue(spec, f'constraints[{k}] pocket'), binder] = c.max_distance
  batch['token_distance_restraint'] = contact
  batch['token_pair_pocket_restraint'] = pocket
  return batch


def _standard_residue_names():
  from alphafold3.model.pipeline import chiral_features
  return chiral_features._standard_residues()
