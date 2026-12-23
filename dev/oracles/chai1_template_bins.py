"""Read an already aligned template with chai-lab v0.6.1 on CPU."""

import json
from pathlib import Path
import sys

import gemmi
import numpy as np
import torch
from chai_lab.data.dataset.structure.all_atom_residue_tokenizer import AllAtomResidueTokenizer
from chai_lab.data.dataset.templates.context import TemplateContext
from chai_lab.data.dataset.templates.load import get_template_data
from chai_lab.data.features.generators.templates import TemplateDistogramGenerator
from chai_lab.data.parsing.msas.a3m import tokenize_sequences_to_arrays
from chai_lab.data.parsing.templates.template_hit import TemplateHit
from chai_lab.data.sources.rdkit import RefConformerGenerator


def save_distogram(job_path, out, hit_a3m=None):
  """Enter after Kalign so the saved query-to-template map stays fixed."""
  [entry] = json.loads(job_path.read_text())['sequences']
  chain = entry['protein']
  [template] = chain['templates']
  sequence = chain['sequence']
  cif = out.with_suffix('.cif')
  cif.write_text(template['mmcif'])
  line = ''.join(hit_a3m.read_text().splitlines()[1:]) if hit_a3m else sequence
  tokens, deletions = tokenize_sequences_to_arrays([line])
  # Chai removes unresolved residues before indexing the hit. 5OCM lacks
  # label_seq_id 1, so its SEQRES offset 4 becomes resolved offset 3.
  sites = gemmi.cif.read_string(template['mmcif']).sole_block()
  resolved = sorted({int(i) - 1 for i, atom in sites.find(
      ['_atom_site.label_seq_id', '_atom_site.label_atom_id']) if atom == 'CA'})
  indices = [resolved.index(i) for i in template['templateIndices']]
  hit = TemplateHit(
      query_pdb_id=chain['id'], query_sequence=sequence, index=0, pdb_id='hit',
      chain_id='A', hit_start=min(indices),
      hit_end=max(indices) + 1,
      hit_tokens=torch.from_numpy(tokens[0]).int(),
      deletion_matrix=torch.from_numpy(deletions[0]),
      query_seq_realigned=line, cif_path=cif)
  valid = hit.hit_valid_mask
  assert hit.indices_query[valid].tolist() == template['queryIndices']
  assert hit.indices_hit[valid].tolist() == indices
  loaded = get_template_data(
      template_hits=iter([hit]),
      query_crop_indices=torch.arange(len(sequence)),
      tokenizer=AllAtomResidueTokenizer(RefConformerGenerator()),
      strict_subsequence_check=True, drop_unresolved_from_hits=True)
  assert len(loaded) == 1
  context = TemplateContext.from_loaded_templates(n_tokens=len(sequence), templates=loaded)
  assert int(context.template_mask.sum()) == len(template['queryIndices'])
  batch = {'inputs': {
      'template_distances': context.template_distances[None],
      'token_asym_id': torch.ones(1, len(sequence), dtype=torch.int32)}}
  bins = TemplateDistogramGenerator().generate(batch)[0, 0, :, :, 0]
  np.save(out, bins.numpy().astype(np.uint8))


if __name__ == '__main__':
  save_distogram(*map(Path, sys.argv[1:]))
