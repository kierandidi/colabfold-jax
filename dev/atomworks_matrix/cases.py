"""Frozen fixture dimensions. Keep the oracle independent of the model adapters."""

# Atoms in the assembly, explicit inter-residue links (including peptide bonds).
CASES = {
    '6lyz': (1000, 132), '5ocm': (4267, 576), '6wtf': (4397, 543),
    '3wbm': (3714, 386), '4kpy': (5954, 710), '6mtg': (4721, 578),
    '7rxs': (1072, 123), '1ivo': (8813, 1163), '5w40': (2611, 333),
    '3wrh': (3261, 409), '4ndz': (12947, 1613), '7psx': (1262, 94),
    '1y26': (1514, 72), '1y26_msa': (1514, 72), '2w3o': (817, 108),
    '2w3o_msa': (817, 108), '2w3o_single_sequence': (817, 108),
    '1arx': (2538, 355), '1arx_custom_hem': (2538, 355),
    '1arx_single_sequence': (2538, 355), '1arx_custom_hem_single_sequence': (2538, 355),
    'cropped_2w3o': (491, 57), 'split_2w3o_phosphates': (817, 110),
    'modified_1a1e': (1760, 214), 'bonded_retinal': (69, 7), 'hydrated_retinal': (70, 7),
    'crambin': (327, 48), 'gapped_crambin': (327, 48), 'crambin_template': (327, 48),
    'internal_backbone': (327, 48), 'mse_template': (1112, 140),
    'linear_protein': (154, 19), 'numbered_linear_protein': (154, 19),
    'linear_protein_dimer': (308, 38), 'template_hit': (2155, 290),
}

# Chain -> (mapped residues, selected atoms) after template alphabet filtering.
TARGETS = {
    '2w3o': {'A': (100, 747)},
    '1arx': {'A': (336, 2464)},
    '1arx_custom_hem': {'A': (336, 2464)},
    'cropped_2w3o': {'A': (56, 424), 'C': (8, 59)},
    'internal_backbone': {'A': (46, 184)},
    'crambin_template': {'A': (46, 326)},
    'mse_template': {'B': (70, 555), 'C': (70, 555)},
}
METALS = {
    '6wtf', '4kpy', '3wrh', '1y26', '1y26_msa', '2w3o', '2w3o_msa',
    '2w3o_single_sequence', 'split_2w3o_phosphates', '1arx', '1arx_custom_hem',
    '1arx_single_sequence', '1arx_custom_hem_single_sequence',
}
DISULFIDES = {
    '6lyz', '1ivo', '4ndz', 'crambin', 'gapped_crambin', 'crambin_template',
    'internal_backbone', 'mse_template', '1arx', '1arx_custom_hem',
    '1arx_single_sequence', '1arx_custom_hem_single_sequence',
}
RETINAL = {'bonded_retinal', 'hydrated_retinal'}
LINEAR = {'linear_protein', 'numbered_linear_protein', 'linear_protein_dimer'}


def refusal(model, name):
  """The first unsupported feature must be diagnosed, including mixed cases."""
  if name == '1y26_msa' and (
      model.startswith('af2_') or model in {'bioemu2', 'boltz2', 'chai1', 'intellifold2'}
  ):
    return 'RNA MSA'
  if model.startswith('af2_') and name not in LINEAR and name != 'template_hit':
    return 'AlphaFold 2'
  if model.startswith('esmfold2') or model == 'bioemu2':
    if name in TARGETS:
      return 'coordinate template'
    if name == 'template_hit':
      return 'template search hits'
  if model.startswith('esmfold2') and name in METALS | RETINAL:
    return 'single inter-residue'
  if model == 'rosettafold3' and name in DISULFIDES:
    return 'RoseTTAFold3 cannot encode noncanonical link'
  return None
