"""Regression tests for ofold_features MSA parsing and template extraction."""

import json
import types
import numpy as np
import pytest

from alphafold3 import structure
from alphafold3.common import folding_input as fi
from alphafold3.constants import decoded_ccd
from alphafold3.constants import mmcif_names
from alphafold3.model.pipeline import ofold_features


def _featurise(inp: fi.Input) -> dict:
  return ofold_features.featurise(
      inp, decoded_ccd.get_ccd(), augment=False, seed=0, return_keys=False,
  )


def _protein_chain_arrays(
    chain_id: str,
    res_names: list[str],
    x_offset: float = 0.0,
) -> dict[str, np.ndarray]:
  """Build backbone (N, CA, C, CB) atom arrays for a synthetic protein chain."""
  cids, ctypes, rids, rnames, anames, elems, xs, ys, zs = (
      [], [], [], [], [], [], [], [], [],
  )
  for idx, rn in enumerate(res_names, start=1):
    base_x = x_offset + idx * 4.0
    atoms = [
        ('N', 'N', base_x, 0.0, 0.0),
        ('CA', 'C', base_x + 1.45, 0.0, 0.0),
        ('C', 'C', base_x + 2.0, 1.4, 0.0),
    ]
    if rn != 'GLY':
      atoms.append(('CB', 'C', base_x + 1.9, -0.8, 1.2))
    for an, el, x, y, z in atoms:
      cids.append(chain_id)
      ctypes.append(mmcif_names.PROTEIN_CHAIN)
      rids.append(idx)
      rnames.append(rn)
      anames.append(an)
      elems.append(el)
      xs.append(x)
      ys.append(y)
      zs.append(z)
  return {
      'chain_id': np.array(cids, dtype=object),
      'chain_type': np.array(ctypes, dtype=object),
      'res_id': np.array(rids, dtype=np.int32),
      'res_name': np.array(rnames, dtype=object),
      'atom_name': np.array(anames, dtype=object),
      'atom_element': np.array(elems, dtype=object),
      'atom_x': np.array(xs, dtype=np.float64),
      'atom_y': np.array(ys, dtype=np.float64),
      'atom_z': np.array(zs, dtype=np.float64),
  }


def _concat_arrays(*parts: dict[str, np.ndarray]) -> structure.Structure:
  merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
  return structure.from_atom_arrays(**merged)


def _protein_input(
    chains: list[dict],
    name: str = 'ofold_test',
) -> fi.Input:
  return fi.Input.from_json(json.dumps({
      'dialect': 'alphafold3',
      'version': 2,
      'name': name,
      'modelSeeds': [1],
      'sequences': [{'protein': ch} for ch in chains],
  }))


@pytest.mark.parametrize(
    'text',
    [
        '',
        '   \n\t\n',
        '# comment line\n; semicolon comment\n',
        '>ss_pred\nCCCC\n>sa_conf\n9999\n>aa_info\nAAAA\n>hit_consensus\nACDE\n',
    ],
)
def test_read_a3m_handles_empty_and_annotation_only_inputs(text: str):
  """_read_a3m returns empty seqs/dels instead of IndexError when no rows remain."""
  seqs, dels = ofold_features._read_a3m(text)
  assert seqs == []
  assert dels.shape == (0, 0)
  assert dels.dtype == np.int64


def test_featurise_handles_comment_and_annotation_only_msas():
  """Comment- or annotation-only unpaired/paired A3Ms degrade cleanly."""
  inp = _protein_input([{
      'id': 'A',
      'sequence': 'ACDEFGH',
      'unpairedMsa': '# no hits\n>ss_pred\nCCCCCCC\n',
      'pairedMsa': '>q_consensus\nACDEFGH\n',
      'templates': [],
  }])
  feats = _featurise(inp)
  assert feats['msa_tokens'].shape == (1, 7)
  np.testing.assert_array_equal(
      feats['msa_tokens'][0],
      [ofold_features.TOKEN_INDEX[c] for c in 'ACDEFGH'],
  )

  # Valid unpairedMsa combined with annotation-only pairedMsa keeps unpaired rows.
  inp2 = _protein_input([{
      'id': 'A',
      'sequence': 'ACDEFGH',
      'unpairedMsa': '>q\nACDEFGH\n>h1\nACDEFGW\n',
      'pairedMsa': '# header only\n>ss_pred\nCCCCCCC\n',
      'templates': [],
  }])
  feats2 = _featurise(inp2)
  assert feats2['msa_tokens'].shape == (2, 7)
  assert feats2['msa_tokens'][1, -1] == ofold_features.TOKEN_INDEX['W']


def test_msa_features_keeps_paired_only_msa_on_heterodimer():
  """Chains with pairedMsa and empty unpairedMsa still pair rows across heterodimers."""
  inp = _protein_input([
      {
          'id': 'A',
          'sequence': 'ACDEFG',
          'unpairedMsa': '',
          'pairedMsa': '>qA\nACDEFG\n>p1\nACDDYG\n>p2\n------\n',
          'templates': [],
      },
      {
          'id': 'B',
          'sequence': 'HIKLMN',
          'unpairedMsa': '',
          'pairedMsa': '>qB\nHIKLMN\n>p1\nHIKLMW\n>p2\nHIKLMQ\n',
          'templates': [],
      },
  ])
  feats = _featurise(inp)
  msa = feats['msa_tokens']
  assert msa.shape == (3, 12)
  # Row 1 carries paired homolog p1 for both chains.
  np.testing.assert_array_equal(
      msa[1, :6], [ofold_features.TOKEN_INDEX[c] for c in 'ACDDYG'],
  )
  np.testing.assert_array_equal(
      msa[1, 6:], [ofold_features.TOKEN_INDEX[c] for c in 'HIKLMW'],
  )
  # Row 2 has GAP on chain A (all-gap paired row) and paired homolog p2 on chain B.
  assert (msa[2, :6] == ofold_features.GAP).all()
  np.testing.assert_array_equal(
      msa[2, 6:], [ofold_features.TOKEN_INDEX[c] for c in 'HIKLMQ'],
  )


def test_msa_features_mixed_paired_only_and_unpaired_heterodimer():
  """A paired-only partner chain still pairs with a chain that also has unpairedMsa."""
  inp = _protein_input([
      {
          'id': 'A',
          'sequence': 'ACDEFG',
          'unpairedMsa': '>qA\nACDEFG\n>u1\nACDEFW\n',
          'pairedMsa': '>qA\nACDEFG\n>p1\nACDDYG\n',
          'templates': [],
      },
      {
          'id': 'B',
          'sequence': 'HIKLMN',
          'unpairedMsa': '',
          'pairedMsa': '>qB\nHIKLMN\n>p1\nHIKLMW\n',
          'templates': [],
      },
  ])
  feats = _featurise(inp)
  msa = feats['msa_tokens']
  # Row 0: query, Row 1: paired p1 on A+B, Row 2: unpaired u1 on A (GAP on B).
  assert msa.shape == (3, 12)
  np.testing.assert_array_equal(
      msa[1, :6], [ofold_features.TOKEN_INDEX[c] for c in 'ACDDYG'],
  )
  np.testing.assert_array_equal(
      msa[1, 6:], [ofold_features.TOKEN_INDEX[c] for c in 'HIKLMW'],
  )
  np.testing.assert_array_equal(
      msa[2, :6], [ofold_features.TOKEN_INDEX[c] for c in 'ACDEFW'],
  )
  assert (msa[2, 6:] == ofold_features.GAP).all()


@pytest.mark.parametrize(
    ('unpaired_msa', 'paired_msa'),
    [
        ('>q\nACDE\n>h1\nACDF\n', ''),             # unpaired shorter than chain (4 vs 6)
        ('>q\nACDEFGHIK\n>h1\nACDEFGHIL\n', ''),   # unpaired longer than chain (9 vs 6)
        ('>q\nACDEFG\n', '>q\nACDE\n>p1\nACDF\n'), # paired shorter than chain (4 vs 6)
        ('', '>q\nACDEFGHIK\n>p1\nACDEFGHIL\n'),   # paired-only longer than chain (9 vs 6)
    ],
)
def test_msa_features_rejects_width_mismatch(unpaired_msa: str, paired_msa: str):
  """MSA aligned width must match the chain's residue length."""
  inp = _protein_input([{
      'id': 'A',
      'sequence': 'ACDEFG',
      'unpairedMsa': unpaired_msa,
      'pairedMsa': paired_msa,
      'templates': [],
  }])
  with pytest.raises(ValueError, match='width'):
    _featurise(inp)


def test_msa_features_accepts_residue_width_msa_with_atomized_modification():
  """Width validation uses residue count, not expanded token count on modified residues."""
  inp = _protein_input([{
      'id': 'A',
      'sequence': 'ASDEFG',
      'modifications': [{'ptmType': 'SEP', 'ptmPosition': 2}],
      'unpairedMsa': '>q\nASDEFG\n>h1\nATDEFW\n',
      'pairedMsa': '',
      'templates': [],
  }])
  feats = _featurise(inp)
  # 5 standard residues + 10 heavy atoms of SEP = 15 tokens; 2 MSA rows.
  assert feats['msa_tokens'].shape[0] == 2
  assert feats['msa_tokens'].shape[1] > 6
  assert feats['msa_tokens'][1, -1] == ofold_features.TOKEN_INDEX['W']


def test_template_chain_skips_leading_ligand_and_mismatched_polymer():
  """_template_chain picks the matching polymer chain rather than chain_ids[0]."""
  prot = _protein_chain_arrays('B', ['ALA', 'CYS', 'ASP', 'GLU', 'PHE', 'GLY'], x_offset=20.0)

  # Case 1: Leading non-polymer (ZN) chain A before protein chain B.
  lig = {
      'chain_id': np.array(['A'], dtype=object),
      'chain_type': np.array([mmcif_names.NON_POLYMER_CHAIN], dtype=object),
      'res_id': np.array([1], dtype=np.int32),
      'res_name': np.array(['ZN'], dtype=object),
      'atom_name': np.array(['ZN'], dtype=object),
      'atom_element': np.array(['ZN'], dtype=object),
      'atom_x': np.array([0.0]),
      'atom_y': np.array([0.0]),
      'atom_z': np.array([0.0]),
  }
  cif_lig_first = _concat_arrays(lig, prot).to_mmcif()
  tmpl_lig_first = fi.Template(
      mmcif=cif_lig_first,
      query_to_template_map={i: i for i in range(6)},
  )
  xyz, mask, classes = ofold_features._template_chain(tmpl_lig_first, 'protein')
  assert xyz.shape == (6, 4, 3)
  assert mask[:, :3].all()  # N, CA, C present on all 6 protein residues
  np.testing.assert_array_equal(
      classes, [ofold_features.TOKEN_INDEX[c] for c in 'ACDEFG'],
  )

  # Case 2: Leading DNA chain A before protein chain B.
  dna = {
      'chain_id': np.array(['A', 'A', 'A'], dtype=object),
      'chain_type': np.array([mmcif_names.DNA_CHAIN] * 3, dtype=object),
      'res_id': np.array([1, 1, 1], dtype=np.int32),
      'res_name': np.array(['DA', 'DA', 'DA'], dtype=object),
      'atom_name': np.array(["C4'", "C1'", "C3'"], dtype=object),
      'atom_element': np.array(['C', 'C', 'C'], dtype=object),
      'atom_x': np.array([0.0, 1.0, 2.0]),
      'atom_y': np.array([0.0, 0.0, 1.0]),
      'atom_z': np.array([0.0, 0.0, 0.0]),
  }
  cif_dna_first = _concat_arrays(dna, prot).to_mmcif()
  tmpl_dna_first = fi.Template(
      mmcif=cif_dna_first,
      query_to_template_map={i: i for i in range(6)},
  )
  xyz2, mask2, classes2 = ofold_features._template_chain(tmpl_dna_first, 'protein')
  np.testing.assert_allclose(xyz2, xyz, atol=1e-3)
  np.testing.assert_array_equal(mask2, mask)
  np.testing.assert_array_equal(classes2, classes)

  # End-to-end featurise with ligand-first template succeeds and populates slot 0.
  inp = _protein_input([{
      'id': 'A',
      'sequence': 'ACDEFG',
      'unpairedMsa': '',
      'pairedMsa': '',
      'templates': [{'mmcif': cif_lig_first, 'queryIndices': list(range(6)), 'templateIndices': list(range(6))}],
  }])
  feats = _featurise(inp)
  np.testing.assert_array_equal(
      feats['template']['residue_type_ids'][0],
      [ofold_features.TOKEN_INDEX[c] for c in 'ACDEFG'],
  )
  assert feats['template']['backbone_frame_mask'][0].sum() == 36.0


def test_template_chain_handles_no_polymer_chains():
  """A ligand-only template mmCIF returns empty arrays instead of crashing or reading ligand."""
  lig_struc = structure.from_atom_arrays(
      chain_id=np.array(['A'], dtype=object),
      chain_type=np.array([mmcif_names.NON_POLYMER_CHAIN], dtype=object),
      res_id=np.array([1], dtype=np.int32),
      res_name=np.array(['ZN'], dtype=object),
      atom_name=np.array(['ZN'], dtype=object),
      atom_element=np.array(['ZN'], dtype=object),
      atom_x=np.array([0.0]),
      atom_y=np.array([0.0]),
      atom_z=np.array([0.0]),
  )
  tmpl = fi.Template(mmcif=lig_struc.to_mmcif(), query_to_template_map={0: 0})
  xyz, mask, classes = ofold_features._template_chain(tmpl, 'protein')
  assert xyz.shape == (0, 4, 3)
  assert mask.shape == (0, 4)
  assert classes.shape == (0,)


def test_template_features_skips_out_of_bounds_and_negative_indices():
  """Out-of-bounds and negative template indices are skipped rather than crashing or wrapping."""
  prot_cif = structure.from_atom_arrays(
      **_protein_chain_arrays('A', ['ALA', 'CYS', 'ASP']),
  ).to_mmcif()

  # Out-of-bounds template index (s=10 >= 3) via standard Input JSON.
  inp = _protein_input([{
      'id': 'A',
      'sequence': 'ACDEFG',
      'unpairedMsa': '',
      'pairedMsa': '',
      'templates': [{
          'mmcif': prot_cif,
          'queryIndices': [0, 1, 2, 3],
          'templateIndices': [0, 1, 2, 10],
      }],
  }])
  feats = _featurise(inp)
  res0 = feats['template']['residue_type_ids'][0]
  np.testing.assert_array_equal(
      res0[:3], [ofold_features.TOKEN_INDEX[c] for c in 'ACD'],
  )
  assert (res0[3:] == ofold_features.GAP).all()
  assert feats['template']['backbone_frame_mask'][0, :3, :3].all()
  assert not feats['template']['backbone_frame_mask'][0, 3:].any()

  # Direct call with negative template index s=-1 must NOT wrap around to xyz[-1] (ASP).
  stub_tmpl = types.SimpleNamespace(
      mmcif=prot_cif,
      query_to_template_map={0: 0, 1: -1, 2: 99, 99: 0},
  )
  stub_chain = types.SimpleNamespace(templates=[stub_tmpl])
  out = ofold_features._template_features(
      fold_input=None,
      chains=[stub_chain],
      chain_kind=['protein'],
      token_chain=np.zeros(6, dtype=np.int64),
      position=np.arange(6, dtype=np.int64),
      T=6,
  )
  assert out['residue_type_ids'][0, 0] == ofold_features.TOKEN_INDEX['A']
  assert (out['residue_type_ids'][0, 1:] == ofold_features.GAP).all()
  assert out['backbone_frame_mask'][0, 0, 0] == 1.0
  assert not out['backbone_frame_mask'][0, 1:].any()
