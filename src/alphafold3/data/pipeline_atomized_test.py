"""Regression tests for preserving atomized protein query sequences in DataPipeline."""

import datetime
from unittest import mock

import numpy as np
import pytest

from alphafold3.common import folding_input
from alphafold3.common import resources
from alphafold3.common.testing import data
from alphafold3.constants import mmcif_names
from alphafold3.data import msa
from alphafold3.data import pipeline


def _make_data_pipeline() -> pipeline.DataPipeline:
  seqres_path = data.Data(
      resources.ROOT
      / 'test_data/miniature_databases/'
      / 'pdb_seqres_2022_09_28__subsampled_1000.fasta'
  ).path()
  rfam_path = data.Data(
      resources.ROOT
      / 'test_data/miniature_databases/'
      / 'rfam_14_4_clustered_rep_seq__subsampled_1000.fasta'
  ).path()
  pdb_path = data.Data(
      resources.ROOT / 'test_data/miniature_databases/pdb_mmcif'
  ).path()
  return pipeline.DataPipeline(
      pipeline.DataPipelineConfig(
          jackhmmer_binary_path='jackhmmer',
          nhmmer_binary_path='nhmmer',
          hmmalign_binary_path='hmmalign',
          hmmsearch_binary_path='hmmsearch',
          hmmbuild_binary_path='hmmbuild',
          small_bfd_database_path=seqres_path,
          mgnify_database_path=seqres_path,
          uniprot_cluster_annot_database_path=seqres_path,
          uniref90_database_path=seqres_path,
          ntrna_database_path=rfam_path,
          rfam_database_path=rfam_path,
          rna_central_database_path=rfam_path,
          pdb_database_path=pdb_path,
          seqres_database_path=seqres_path,
          max_template_date=datetime.date(2021, 9, 30),
      )
  )


def _atomized_fold_input(
    *,
    unpaired_msa: str | None,
    paired_msa: str | None,
    templates,
    template_search_chains: tuple[str, ...] = (),
) -> folding_input.Input:
  chain = folding_input.ProteinChain(
      id='A',
      sequence='CACAC',
      ptms=[('L:1', 1), ('L:2', 3)],
      unpaired_msa=unpaired_msa,
      paired_msa=paired_msa,
      templates=templates,
  )
  return folding_input.Input(
      name='atomized_disulfide',
      chains=(chain,),
      rng_seeds=(1,),
      bonds_are_topology=True,
      residue_type_aliases=(('L:1', 'CYS'), ('L:2', 'CYS')),
      template_search_chains=template_search_chains,
  )


def test_process_preserves_atomized_sequence_on_custom_msa_and_templates():
  dp = _make_data_pipeline()
  fold_input = _atomized_fold_input(
      unpaired_msa='>query\nCACAC\n>hit\nCACAC\n',
      paired_msa='',
      templates=(),
  )
  processed = dp.process(fold_input)
  chain = processed.protein_chains[0]
  assert chain._sequence == 'CACAC'
  assert chain.unpaired_msa == '>query\nCACAC\n>hit\nCACAC\n'
  assert chain.paired_msa == '>Original query\nCACAC\n'


def test_process_uses_atomized_source_sequence_for_msa_search():
  dp = _make_data_pipeline()
  fold_input = _atomized_fold_input(
      unpaired_msa=None,
      paired_msa=None,
      templates=(),
  )
  empty_msa = msa.Msa.from_empty(
      query_sequence='CACAC', chain_poly_type=mmcif_names.PROTEIN_CHAIN
  )
  with mock.patch.object(
      pipeline,
      '_get_protein_msa_and_templates',
      return_value=(empty_msa, empty_msa, None),
  ) as search:
    processed = dp.process(fold_input)

  search.assert_called_once()
  assert search.call_args.kwargs['sequence'] == 'CACAC'
  chain = processed.protein_chains[0]
  assert chain._sequence == 'CACAC'
  assert chain.unpaired_msa == '>Original query\nCACAC\n'
  assert chain.paired_msa == '>Original query\nCACAC\n'


@pytest.mark.parametrize('via_template_search_chains', [False, True])
def test_process_uses_atomized_source_sequence_for_template_only_search(
    via_template_search_chains,
):
  dp = _make_data_pipeline()
  target = folding_input.Template(
      mmcif='target_cif', query_to_template_map={}, coordinate_target=True
  )
  fold_input = _atomized_fold_input(
      unpaired_msa='>query\nCACAC\n',
      paired_msa='',
      templates=(target,) if via_template_search_chains else None,
      template_search_chains=('A',) if via_template_search_chains else (),
  )
  fake_hits = mock.Mock()
  fake_hits.get_hits_with_structures.return_value = []
  with mock.patch.object(
      pipeline, '_get_protein_templates', return_value=fake_hits
  ) as search:
    processed = dp.process(fold_input)

  search.assert_called_once()
  assert search.call_args.kwargs['sequence'] == 'CACAC'
  assert search.call_args.kwargs['input_msa_a3m'] == '>query\nCACAC\n'
  chain = processed.protein_chains[0]
  assert chain._sequence == 'CACAC'
  assert chain.paired_msa == '>Original query\nCACAC\n'
  if via_template_search_chains:
    assert chain.templates == (target,)


def test_ordinary_json_without_aliases_keeps_stock_chain_sequence_semantics():
  dp = _make_data_pipeline()
  chain = folding_input.ProteinChain(
      id='A',
      sequence='ASDFG',
      ptms=[('UNK', 2)],
      unpaired_msa='',
      paired_msa='',
      templates=(),
  )
  fold_input = folding_input.Input(
      name='stock_unknown_ptm', chains=(chain,), rng_seeds=(1,)
  )
  processed = dp.process(fold_input)
  out_chain = processed.protein_chains[0]
  assert out_chain._sequence == 'AXDFG'
  assert out_chain.unpaired_msa == '>Original query\nAXDFG\n'
  assert out_chain.paired_msa == '>Original query\nAXDFG\n'


def test_annotated_cif_atomized_chain_survives_data_pipeline_and_featurisation(tmp_path):
  pytest.importorskip('atomworks')
  import biotite.structure as struc
  from biotite.structure import concatenate
  from biotite.structure.info import residue
  from alphafold3.common.annotated_cif import annotated_cif_to_input, write_annotated_cif
  from alphafold3.constants import decoded_ccd
  from alphafold3.data.featurisation import featurise_input
  from alphafold3.model import model_registry
  from alphafold3.model.pipeline import model_features

  codes = ('CYS', 'ALA', 'CYS', 'ALA', 'GLY')
  parts = []
  for number, code in enumerate(codes, start=1):
    atoms = residue(code)
    atoms = atoms[(atoms.element != 'H') & (atoms.atom_name != 'OXT')]
    atoms.chain_id[:] = 'A'
    atoms.res_id[:] = number
    atoms.coord += number * np.array([5.0, 0.0, 0.0])
    parts.append(atoms)
  atoms = concatenate(parts)
  for a, b in (
      ((1, 'C'), (2, 'N')),
      ((2, 'C'), (3, 'N')),
      ((3, 'C'), (4, 'N')),
      ((4, 'C'), (5, 'N')),
      ((1, 'SG'), (3, 'SG')),
  ):
    indices = [
        np.flatnonzero((atoms.res_id == n) & (atoms.atom_name == name))[0]
        for n, name in (a, b)
    ]
    atoms.bonds.add_bond(*indices, struc.BondType.SINGLE)

  cif_path = tmp_path / 'disulfide.cif'
  write_annotated_cif(
      atoms,
      cif_path,
      folding_controls={
          'chains': {
              'A': {
                  'unpairedMsa': '>query\nCACAG\n>homolog\nCGCAG\n',
                  'pairedMsa': '',
                  'proteinContext': {
                      'residues': ['GLY', 'CYS', 'ALA', 'CYS', 'ALA', 'GLY'],
                      'indices': [1, 2, 3, 4, 5],
                  },
              }
          }
      },
  )

  inp = annotated_cif_to_input(cif_path, model='openfold3')
  assert inp.residue_type_aliases
  assert inp.protein_chains[0]._sequence == 'CACAG'

  dp = _make_data_pipeline()
  processed = dp.process(inp)
  assert processed.protein_chains[0]._sequence == 'CACAG'
  # proteinContext round-trip through JSON must remain valid.
  assert folding_input.Input.from_json(processed.to_json()).protein_context == inp.protein_context

  # Featurisation must not fail with First MSA sequence CACAG != query_sequence XAXAG.
  spec = model_registry.get('openfold3')
  prepared = model_features.prepare_input(processed, spec)
  batches = featurise_input(
      prepared,
      decoded_ccd.get_ccd(user_ccd=prepared.user_ccd),
      buckets=(64,),
      **model_registry.featurise_kwargs(spec),
  )
  assert len(batches) == 1
