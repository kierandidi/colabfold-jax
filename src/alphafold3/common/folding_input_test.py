# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the
# License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# To request access to the AlphaFold 3 model parameters, follow the process set
# out at https://github.com/google-deepmind/alphafold3. You may only use these
# if received directly from Google. Use is subject to terms of use available at
# https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md

from collections import UserString
from collections.abc import Mapping, Sequence
import copy
import dataclasses
import gzip
import io
import itertools
import json
import lzma
import numbers
import pathlib
import pickle
import sys
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from alphafold3.common import folding_input
from alphafold3.common import resources
from alphafold3.common.testing import data
from alphafold3.constants import chemical_components
from alphafold3.constants import mmcif_names
from alphafold3.cpp import cif_dict
from etils.epath import testing as epath_testing
import numpy as np
import pytest
import zstandard as zstd

# The seed to use when mocking _sample_rng_seed().
_SAMPLE_RNG_SEED = 1234567890


class InputTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()

    mock.patch.object(
        folding_input,
        '_sample_rng_seed',
        return_value=_SAMPLE_RNG_SEED,
    ).start()

  def tearDown(self):
    super().tearDown()
    mock.patch.stopall()

  def test_template_equality(self):
    template_1 = folding_input.Template(
        mmcif='irrelevant', query_to_template_map={0: 1, 1: 4, 2: 3}
    )
    template_2 = folding_input.Template(
        mmcif='irrelevant', query_to_template_map={1: 4, 2: 3, 0: 1}
    )

    with self.subTest('eq'):
      self.assertEqual(template_1, template_1)
      self.assertEqual(template_1, template_2)
    with self.subTest('hash'):
      self.assertEqual(hash(template_1), hash(template_1))
      self.assertEqual(hash(template_1), hash(template_2))

  def test_template_mapping_order(self):
    template_1 = folding_input.Template(
        mmcif='irrelevant',
        query_to_template_map={4: 4, 3: 3, 2: 2, 1: 1},
    )
    self.assertEqual(template_1.query_to_template_map, {4: 4, 3: 3, 2: 2, 1: 1})

  @parameterized.named_parameters(
      ('empty_query_to_template_map', {}),
      ('one_entry_query_to_template_map', {1: 1, 2: 2, 3: 3, 4: 4}),
  )
  def test_template_dict_roundtrip(self, query_to_template_map):
    template = folding_input.Template(
        mmcif='irrelevant', query_to_template_map=query_to_template_map
    )
    self.assertEqual(
        template, folding_input.Template.from_dict(template.to_dict())
    )

  def test_templates_from_dict_with_template_indices_none(self):
    template_dict = {
        'mmcif': 'irrelevant',
        'queryIndices': [],
        'templateIndices': None,
    }
    template = folding_input.Template.from_dict(template_dict)
    self.assertEqual(
        template,
        folding_input.Template(mmcif='irrelevant', query_to_template_map={}),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='negative_query_index_first_pos',
          query_to_template_map={-1: 0, 1: 1},
          expected_error='Query residue index -1 at position 1',
      ),
      dict(
          testcase_name='negative_query_index_second_pos',
          query_to_template_map={0: 0, -5: 1},
          expected_error='Query residue index -5 at position 2',
      ),
      dict(
          testcase_name='negative_template_index_first_pos',
          query_to_template_map={0: -1, 1: 1},
          expected_error='Template residue index -1 at position 1',
      ),
      dict(
          testcase_name='negative_template_index_second_pos',
          query_to_template_map={0: 0, 1: -3},
          expected_error='Template residue index -3 at position 2',
      ),
  )
  def test_template_negative_index_error(
      self, query_to_template_map, expected_error
  ):
    with self.assertRaisesRegex(ValueError, expected_error):
      folding_input.Template(
          mmcif='tst', query_to_template_map=query_to_template_map
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='first_template_first_pos',
          templates=[
              folding_input.Template(mmcif='tst', query_to_template_map={5: 0})
          ],
          expected_error=(
              'Query residue index 5 at position 1 .+ length 4 for template 1'
          ),
      ),
      dict(
          testcase_name='first_template_second_pos',
          templates=[
              folding_input.Template(
                  mmcif='tst', query_to_template_map={0: 0, 6: 1}
              )
          ],
          expected_error=(
              'Query residue index 6 at position 2 .+ length 4 for template 1'
          ),
      ),
      dict(
          testcase_name='second_template_second_pos',
          templates=[
              folding_input.Template(
                  mmcif='tst', query_to_template_map={0: 0, 3: 1}
              ),
              folding_input.Template(
                  mmcif='tst', query_to_template_map={1: 0, 10: 2}
              ),
          ],
          expected_error=(
              'Query residue index 10 at position 2 .+ length 4 for template 2'
          ),
      ),
      dict(
          testcase_name='query_index_equal_to_length',
          templates=[
              folding_input.Template(mmcif='tst', query_to_template_map={4: 0})
          ],
          expected_error=(
              'Query residue index 4 at position 1 .+ length 4 for template 1'
          ),
      ),
  )
  def test_protein_chain_template_query_index_too_large_error(
      self, templates, expected_error
  ):
    with self.assertRaisesRegex(ValueError, expected_error):
      folding_input.ProteinChain(
          id='A', sequence='ABCD', ptms=[], templates=templates
      )

  def test_protein_to_ccd_sequence(self):
    protein_chain = folding_input.ProteinChain(
        id='A', sequence='ABCDEFGHIJ', ptms=[('HY3', 1), ('P1L', 5)]
    )
    self.assertEqual(
        protein_chain.to_ccd_sequence(),
        ['HY3', 'UNK', 'CYS', 'ASP', 'P1L', 'PHE', 'GLY', 'HIS', 'ILE', 'UNK'],
    )

  def test_rna_to_ccd_sequence(self):
    rna_chain = folding_input.RnaChain(
        id='A', sequence='AGCUN', modifications=[('2MG', 2), ('5MC', 4)]
    )
    self.assertEqual(
        rna_chain.to_ccd_sequence(),
        ['A', '2MG', 'C', '5MC', 'N'],
    )

  def test_dna_to_ccd_sequence(self):
    dna_chain = folding_input.DnaChain(
        id='A', sequence='AGCTN', modifications=[('6OG', 1), ('6MA', 2)]
    )
    self.assertEqual(
        dna_chain.to_ccd_sequence(),
        ['6OG', '6MA', 'DC', 'DT', 'DN'],
    )

  def test_sequence_not_upper_case_error(self):
    with self.subTest('protein_lowercase'):
      with self.assertRaisesRegex(ValueError, 'upper case letters'):
        folding_input.ProteinChain(id='A', sequence='DeepMind', ptms=[])
    with self.subTest('protein_non_ascii'):
      with self.assertRaisesRegex(ValueError, 'upper case letters'):
        folding_input.ProteinChain(id='A', sequence='ŘEŘICHA', ptms=[])
    with self.subTest('rna_lowercase'):
      with self.assertRaisesRegex(ValueError, 'upper case letters'):
        folding_input.RnaChain(id='A', sequence='acgu', modifications=[])
    with self.subTest('dna_lowercase'):
      with self.assertRaisesRegex(ValueError, 'upper case letters'):
        folding_input.DnaChain(id='A', sequence='acgt', modifications=[])

  def test_protein_to_single_letter_sequence(self):
    protein_chain = folding_input.ProteinChain(
        id='A', sequence='ABCDEFGHIJ', ptms=[('UNK', 1), ('P1L', 5)]
    )
    self.assertEqual(protein_chain.sequence, 'XXCDCFGHIX')

  def test_protein_to_single_letter_sequence_unknowns(self):
    protein_chain = folding_input.ProteinChain(
        id='A', sequence='BJOUXZ', ptms=[]
    )
    self.assertEqual(protein_chain.sequence, 'XXXXXX')

  def test_rna_to_single_letter_sequence(self):
    rna_chain = folding_input.RnaChain(
        id='A', sequence='AGCUNZ', modifications=[('N', 2), ('5MC', 4)]
    )
    self.assertEqual(rna_chain.sequence, 'ANCCNN')

  def test_dna_to_single_letter_sequence(self):
    dna_chain = folding_input.DnaChain(
        id='A', sequence='AGCTNZ', modifications=[('DN', 1), ('6MA', 2)]
    )
    self.assertEqual(dna_chain.sequence, 'NACTNN')

  @parameterized.named_parameters(
      ('modified_sequence', 'CC', [], None, None, None),
      ('modified_ptms', 'AB', [('HY3', 1)], None, None, None),
      ('modified_unpaired_msa', 'AB', [], '>query\nAB\n>u1\n-B', None, None),
      ('modified_paired_msa', 'AB', [], None, '>query\nAB\n>p1\n-B', None),
      ('modified_templates', 'AB', [], None, None, []),
  )
  def test_protein_hash_without_id(
      self, sequence, ptms, unpaired_msa, paired_msa, templates
  ):
    protein_1 = folding_input.ProteinChain(
        id='A',
        sequence='AB',
        ptms=[],
        unpaired_msa=None,
        paired_msa=None,
        templates=None,
    )
    protein_2 = folding_input.ProteinChain(
        id='A',
        sequence=sequence,
        ptms=ptms,
        unpaired_msa=unpaired_msa,
        paired_msa=paired_msa,
        templates=templates,
    )
    self.assertNotEqual(
        protein_1.hash_without_id(), protein_2.hash_without_id()
    )

  @parameterized.named_parameters(
      ('modified_sequence', 'GG', [], None),
      ('modified_modifications', 'AC', [('HY3', 1)], None),
      ('modified_unpaired_msa', 'AC', [], '>query\nAB\n>u1\n-C'),
  )
  def test_rna_hash_without_id(self, sequence, modifications, unpaired_msa):
    rna_1 = folding_input.RnaChain(
        id='A',
        sequence='AC',
        modifications=[],
        unpaired_msa=None,
    )
    rna_2 = folding_input.RnaChain(
        id='A',
        sequence=sequence,
        modifications=modifications,
        unpaired_msa=unpaired_msa,
    )
    self.assertNotEqual(rna_1.hash_without_id(), rna_2.hash_without_id())

  @parameterized.named_parameters(
      ('modified_sequence', 'GG', []),
      ('modified_modifications', 'AC', [('HY3', 1)]),
  )
  def test_dna_hash_without_id(self, sequence, modifications):
    dna_1 = folding_input.DnaChain(
        id='A',
        sequence='AC',
        modifications=[],
    )
    dna_2 = folding_input.DnaChain(
        id='A',
        sequence=sequence,
        modifications=modifications,
    )
    self.assertNotEqual(dna_1.hash_without_id(), dna_2.hash_without_id())

  def test_ligand_hash_without_id(self):
    self.assertNotEqual(
        folding_input.Ligand(id='A', ccd_ids=['ARG']),
        folding_input.Ligand(id='A', ccd_ids=['GLY']),
    )
    self.assertNotEqual(
        folding_input.Ligand(id='A', smiles='C1=CC1'),
        folding_input.Ligand(id='A', smiles='C=C'),
    )

  @parameterized.named_parameters(
      ('templates_None', None),
      ('templates_empty', []),
      (
          'templates_non_empty',
          [folding_input.Template(mmcif='tst', query_to_template_map={0: 1})],
      ),
      (
          'templates_with_empty_map',
          [folding_input.Template(mmcif='tst', query_to_template_map={})],
      ),
  )
  def test_protein_dict_roundtrip(self, templates):
    protein_chain = folding_input.ProteinChain(
        id='A',
        sequence='ABCDEFGHIJ',
        ptms=[('HY3', 1), ('P1L', 5)],
        description='Protein chain',
        paired_msa='>query\nABCDEFGHIJ\n>p1\nABCDEFGHIJ',
        unpaired_msa='>query\nABCDEFGHIJ\n>u1\nABCDEFGHIJ',
        templates=templates,
    )
    self.assertEqual(
        protein_chain,
        protein_chain.from_dict(protein_chain.to_dict()),
    )

  def test_rna_dict_roundtrip(self):
    rna_chain = folding_input.RnaChain(
        id='A',
        sequence='AGCUN',
        modifications=[('2MG', 2), ('5MC', 4)],
        description='RNA chain',
        unpaired_msa='>query\nAGCUN\n>u1\nA-C-N',
    )
    self.assertEqual(rna_chain, rna_chain.from_dict(rna_chain.to_dict()))

  def test_dna_dict_roundtrip(self):
    dna_chain = folding_input.DnaChain(
        id='A',
        sequence='AGCTN',
        modifications=[('6OG', 1), ('6MA', 2)],
        description='DNA chain',
    )
    self.assertEqual(dna_chain, dna_chain.from_dict(dna_chain.to_dict()))

  def test_ligand_dict_roundtrip(self):
    ligand = folding_input.Ligand(id='A', ccd_ids=['NAG', 'NAG'])
    self.assertEqual(ligand, ligand.from_dict(ligand.to_dict()))

  def test_from_json(self):
    test_json = data.Data(resources.ROOT / 'common/test_data/').load(
        'alphafold_input.json'
    )

    af_input = folding_input.Input.from_json(test_json)

    test_template_mmcif = data.Data(resources.ROOT / 'common/test_data/').load(
        'test_template.mmcif'
    )

    exp_input = folding_input.Input(
        name='Test Fold Job Number One',
        chains=[
            folding_input.ProteinChain(
                id='A',
                sequence='PREACHINGS',
                ptms=[('HY3', 1), ('P1L', 5)],
                unpaired_msa='>query\nPREACHINGS\n>unpaired seq 1\nPREA--INGS',
                paired_msa='>query\nPREACHINGS\n>paired seq 1\n--EACHINGS',
                templates=None,
            ),
            folding_input.ProteinChain(
                id='AA',
                sequence='REACHER',
                ptms=[],
                unpaired_msa=None,
                paired_msa=None,
                templates=[
                    folding_input.Template(
                        mmcif=test_template_mmcif,
                        query_to_template_map={
                            0: 0,
                            1: 1,
                            2: 2,
                            4: 3,
                            5: 4,
                            6: 8,
                        },
                    )
                ],
            ),
            folding_input.DnaChain(
                id='C',
                sequence='GATTACA',
                modifications=[('6OG', 1), ('6MA', 2)],
            ),
            folding_input.DnaChain(
                id='D',
                sequence='TGTAATC',
                modifications=[],
            ),
            folding_input.RnaChain(
                id='E',
                sequence='GUAC',
                modifications=[('2MG', 1), ('5MC', 4)],
                unpaired_msa='>query\nGUAC\n>unpaired seq 1\nGUACaa',
            ),
            folding_input.Ligand(id='F', ccd_ids=['ATP']),
            folding_input.Ligand(id='G', ccd_ids=['HEM']),
            folding_input.Ligand(id='H', ccd_ids=['HEM']),
            folding_input.Ligand(id='I', ccd_ids=['MG']),
            folding_input.Ligand(id='II', ccd_ids=['MG']),
            folding_input.Ligand(id='J', ccd_ids=['NAG', 'FUC']),
            folding_input.Ligand(id='JJ', ccd_ids=['NA']),
            folding_input.Ligand(id='X', ccd_ids=['NA']),
            folding_input.Ligand(id='Y', ccd_ids=['NA']),
            folding_input.Ligand(
                id='Z',
                smiles='c1nc(c2c(n1)n(cn2)[C@H]3[C@@H]([C@@H]([C@H](O3)CO[P@@](=O)(O)O[P@](=O)(O)OP(=O)(O)O)O)O)N',
            ),
        ],
        rng_seeds=[10, 42],
        bonded_atom_pairs=[
            (('A', 1, 'CA'), ('AA', 1, 'CA')),
            (('A', 1, 'CA'), ('G', 1, 'CHA')),
            (('J', 1, 'O6'), ('J', 2, 'C1')),
        ],
    )

    self.assertEqual(af_input, exp_input)

  @parameterized.named_parameters(
      ('no_compression', lambda d: d),
      ('gzip_compression', gzip.compress),
      ('xz_compression', lzma.compress),
      ('zstd_compression', zstd.compress),
  )
  def test_from_json_with_external_data(self, compress_fn):
    unpaired_msa = '>query\nDEEPMIND'
    paired_msa = '>query\nDEEPMIND'
    template_mmcif = data.Data(resources.ROOT / 'common/test_data/').load(
        'test_template.mmcif'
    )
    unpaired_rna_msa = '>query\nGGG'
    paired_msa_bytes = compress_fn(paired_msa.encode('utf-8'))
    unpaired_msa_bytes = compress_fn(unpaired_msa.encode('utf-8'))
    template_mmcif_bytes = compress_fn(template_mmcif.encode('utf-8'))
    unpaired_rna_msa_bytes = compress_fn(unpaired_rna_msa.encode('utf-8'))

    unpaired_msa_path = self.create_tempfile(
        'unpaired_msa.a3m', content=unpaired_msa_bytes, mode='wb'
    ).full_path
    paired_msa_path = self.create_tempfile(
        'paired_msa.a3m', content=paired_msa_bytes, mode='wb'
    ).full_path
    template_mmcif_path = self.create_tempfile(
        'test_template.mmcif', content=template_mmcif_bytes, mode='wb'
    ).full_path
    unpaired_rna_msa_path = self.create_tempfile(
        'unpaired_rna_msa.a3m', content=unpaired_rna_msa_bytes, mode='wb'
    ).full_path

    test_json = json.dumps({
        'name': 'test_input',
        'modelSeeds': [1],
        'sequences': [
            {
                'protein': {
                    'id': 'A',
                    'sequence': 'DEEPMIND',
                    'unpairedMsaPath': unpaired_msa_path,
                    'pairedMsaPath': paired_msa_path,
                    'templates': [{
                        'mmcifPath': template_mmcif_path,
                        'queryIndices': [0, 1, 2, 3, 4, 5],
                        'templateIndices': [0, 1, 2, 3, 4, 5],
                    }],
                }
            },
            {
                'rna': {
                    'id': 'B',
                    'sequence': 'GGG',
                    'unpairedMsaPath': unpaired_rna_msa_path,
                }
            },
        ],
        'dialect': folding_input.JSON_DIALECT,
        'version': folding_input.JSON_VERSION,
    })

    af_input = folding_input.Input.from_json(test_json)
    self.assertEqual(af_input.protein_chains[0].unpaired_msa, unpaired_msa)
    self.assertEqual(af_input.protein_chains[0].paired_msa, paired_msa)
    self.assertIsNotNone(af_input.protein_chains[0].templates)
    self.assertEqual(
        af_input.protein_chains[0].templates[0].mmcif, template_mmcif
    )

  def test_from_json_with_external_data_relative_path(self):
    unpaired_msa = '>query\nDEEPMIND'

    # Write the MSA file to a temporary directory.
    unpaired_msa_path = self.create_tempfile(
        'unpaired_msa.a3m', content=unpaired_msa, mode='wt'
    ).full_path
    # Now pretend that the JSON file is in the same directory as the MSA file.
    json_path = unpaired_msa_path.replace('unpaired_msa.a3m', 'input.json')
    unpaired_msa_path = 'unpaired_msa.a3m'

    test_json = json.dumps({
        'name': 'test_input',
        'modelSeeds': [1],
        'sequences': [
            {
                'protein': {
                    'id': 'A',
                    'sequence': 'DEEPMIND',
                    'unpairedMsaPath': unpaired_msa_path,
                }
            },
        ],
        'dialect': folding_input.JSON_DIALECT,
        'version': folding_input.JSON_VERSION,
    })

    af_input = folding_input.Input.from_json(
        test_json, json_path=pathlib.Path(json_path)
    )
    self.assertEqual(af_input.protein_chains[0].unpaired_msa, unpaired_msa)

  def test_from_json_external_and_internal_data(self):
    base_json = {
        'name': 'test_input',
        'modelSeeds': [1],
        'sequences': [
            {
                'protein': {
                    'id': 'A',
                    'sequence': 'DEEPMIND',
                    'unpairedMsa': '>query\nDEEPMIND',
                    'pairedMsa': '>query\nDEEPMIND',
                    'templates': [{
                        'mmcif': 'data_TEST',
                        'queryIndices': [0, 1, 2, 3, 4, 5],
                        'templateIndices': [0, 1, 2, 3, 4, 5],
                    }],
                },
            },
            {
                'rna': {
                    'id': 'B',
                    'sequence': 'GGG',
                    'unpairedMsa': '>query\nGGG',
                },
            },
        ],
        'dialect': folding_input.JSON_DIALECT,
        'version': folding_input.JSON_VERSION,
    }

    with self.subTest('protein_unpaired_msa'):
      test_json = copy.deepcopy(base_json)
      test_json['sequences'][0]['protein']['unpairedMsaPath'] = 'unpaired.a3m'
      with self.assertRaisesRegex(ValueError, 'unpairedMsa/unpairedMsaPath'):
        folding_input.Input.from_json(json.dumps(test_json))

    with self.subTest('protein_paired_msa'):
      test_json = copy.deepcopy(base_json)
      test_json['sequences'][0]['protein']['pairedMsaPath'] = 'paired.a3m'
      with self.assertRaisesRegex(ValueError, 'pairedMsa/pairedMsaPath'):
        folding_input.Input.from_json(json.dumps(test_json))

    with self.subTest('protein_templates'):
      test_json = copy.deepcopy(base_json)
      test_json['sequences'][0]['protein']['templates'][0][  # pyrefly: ignore[unsupported-operation]
          'mmcifPath'
      ] = 'template.cif'
      with self.assertRaisesRegex(ValueError, 'mmcif/mmcifPath'):
        folding_input.Input.from_json(json.dumps(test_json))

    with self.subTest('rna_unpaired_msa'):
      test_json = copy.deepcopy(base_json)
      test_json['sequences'][1]['rna']['unpairedMsaPath'] = 'unpaired.a3m'
      with self.assertRaisesRegex(ValueError, 'unpairedMsa/unpairedMsaPath'):
        folding_input.Input.from_json(json.dumps(test_json))

  def test_fill_missing_fields_protein(self):
    protein_chain = folding_input.ProteinChain(
        id='A', sequence='ACDE', ptms=[('UNK', 1)]
    )
    self.assertEqual(
        protein_chain.fill_missing_fields(),
        folding_input.ProteinChain(
            id='A',
            sequence='ACDE',
            ptms=[('UNK', 1)],
            description=None,
            unpaired_msa='',
            paired_msa='',
            templates=[],
        ),
    )

  def test_fill_missing_fields_rna(self):
    rna_chain = folding_input.RnaChain(
        id='A', sequence='ACDE', modifications=[('UNK', 1)]
    )
    self.assertEqual(
        rna_chain.fill_missing_fields(),
        folding_input.RnaChain(
            id='A',
            sequence='ACDE',
            modifications=[('UNK', 1)],
            description=None,
            unpaired_msa='',
        ),
    )

  @parameterized.named_parameters(
      ('fill_missing_fields', True), ('do_not_fill_missing_fields', False)
  )
  def test_to_json(self, fill_missing_fields):
    test_json = data.Data(resources.ROOT / 'common/test_data/').load(
        'alphafold_input.json'
    )
    af_input = folding_input.Input.from_json(test_json)
    if fill_missing_fields:
      af_input = af_input.fill_missing_fields()
    af_input_json = af_input.to_json()
    af_round_trip = folding_input.Input.from_json(af_input_json)
    with self.subTest('round_trip'):
      self.assertEqual(af_input, af_round_trip)
    with self.subTest('no_newlines_in_template_indices'):
      self.assertIn('"queryIndices": [0, 1, 2, 4, 5, 6]', af_input_json)
      self.assertIn('"templateIndices": [0, 1, 2, 3, 4, 8]', af_input_json)

  def test_with_multiple_seeds(self):
    af_input = folding_input.Input(
        name='test_input',
        chains=[folding_input.ProteinChain(id='A', sequence='ACDE', ptms=[])],
        rng_seeds=[1337],
    )
    af_input_with_multiple_seeds = af_input.with_multiple_seeds(3)
    self.assertEqual(af_input_with_multiple_seeds.rng_seeds, (1337, 1338, 1339))

  def test_with_multiple_seeds_with_too_many_existing_seeds(self):
    af_input = folding_input.Input(
        name='test_input',
        chains=[folding_input.ProteinChain(id='A', sequence='ACDE', ptms=[])],
        rng_seeds=[1, 2],
    )
    with self.assertRaises(ValueError):
      af_input.with_multiple_seeds(3)

  @parameterized.parameters(0, 1)
  def test_with_multiple_seeds_bad_number_of_seeds(self, num_seeds):
    af_input = folding_input.Input(
        name='test_input',
        chains=[folding_input.ProteinChain(id='A', sequence='ACDE', ptms=[])],
        rng_seeds=[1],
    )
    with self.assertRaises(ValueError):
      af_input.with_multiple_seeds(num_seeds)

  def test_to_json_sequence_deduplication(self):
    af_input = {
        'name': 'test_input',
        'modelSeeds': [1337],
        'sequences': [
            {'protein': {'id': ['PA', 'PB'], 'sequence': 'RRR'}},
            {'protein': {'id': 'PC', 'sequence': 'RRR'}},
            {'rna': {'id': ['RA', 'RB'], 'sequence': 'UUU'}},
            {'rna': {'id': 'RC', 'sequence': 'UUU'}},
            {'dna': {'id': ['DA', 'DB'], 'sequence': 'AAA'}},
            {'dna': {'id': 'DC', 'sequence': 'AAA'}},
            {'ligand': {'id': ['A', 'B'], 'ccdCodes': ['GLY']}},
            {'ligand': {'id': ['C', 'D'], 'ccdCodes': ['GLY']}},
            {'ligand': {'id': 'E', 'ccdCodes': ['GLY']}},
        ],
        'bondedAtomPairs': None,
        'userCCD': None,
        'dialect': 'alphafold3',
        'version': 3,
    }
    round_trip_input = json.loads(
        folding_input.Input.from_json(json.dumps(af_input)).to_json()
    )
    self.assertLen(round_trip_input['sequences'], 4)
    self.assertLen(round_trip_input['sequences'][0]['protein']['id'], 3)
    self.assertLen(round_trip_input['sequences'][1]['rna']['id'], 3)
    self.assertLen(round_trip_input['sequences'][2]['dna']['id'], 3)
    self.assertLen(round_trip_input['sequences'][3]['ligand']['id'], 5)

  def test_to_json_sequence_deduplication_round_trip(self):
    af_input = {
        'name': 'test_input',
        'modelSeeds': [1337],
        'sequences': [
            {
                'protein': {
                    'id': ['A', 'B', 'C', 'D'],
                    'sequence': 'AAA',
                    'modifications': [],
                    'unpairedMsa': None,
                    'pairedMsa': None,
                    'templates': None,
                }
            },
            {
                'protein': {
                    'id': ['E', 'F'],
                    'sequence': 'EEE',
                    'modifications': [],
                    'unpairedMsa': None,
                    'pairedMsa': None,
                    'templates': None,
                }
            },
            {
                'rna': {
                    'id': 'G',
                    'sequence': 'GGG',
                    'modifications': [],
                    'unpairedMsa': None,
                }
            },
        ],
        'bondedAtomPairs': None,
        'userCCD': None,
        'dialect': 'alphafold3',
        'version': folding_input.JSON_VERSION,
    }
    round_trip_input = json.loads(
        folding_input.Input.from_json(json.dumps(af_input)).to_json()
    )
    self.assertEqual(af_input, round_trip_input)

  def test_to_json_keeps_chain_order_of_interleaved_duplicates(self):
    # Two identical chains separated by a different chain: to_json must not
    # move the chain in between, as the chain order fixes the token order and
    # the asym_id/entity_id/sym_id assignment in to_structure().
    af_input = {
        'name': 'test_input',
        'modelSeeds': [1337],
        'sequences': [
            {'protein': {'id': 'A', 'sequence': 'RRR'}},
            {'ligand': {'id': 'B', 'ccdCodes': ['GLY']}},
            {'protein': {'id': 'C', 'sequence': 'RRR'}},
        ],
        'bondedAtomPairs': None,
        'userCCD': None,
        'dialect': 'alphafold3',
        'version': folding_input.JSON_VERSION,
    }
    fold_input = folding_input.Input.from_json(json.dumps(af_input))
    round_trip = folding_input.Input.from_json(fold_input.to_json())
    self.assertEqual(
        [chain.id for chain in round_trip.chains],
        [chain.id for chain in fold_input.chains],
    )
    self.assertEqual(round_trip, fold_input)

  def test_from_json_some_chain_ids_given(self):
    test_json = data.Data(resources.ROOT / 'common/test_data/').load(
        'alphafold_input.json'
    )
    test_json = test_json.replace('"id": "A",', '')
    with self.assertRaises(ValueError):
      folding_input.Input.from_json(test_json)

  def test_from_json_chain_id_duplicates(self):
    test_json = data.Data(resources.ROOT / 'common/test_data/').load(
        'alphafold_input.json'
    )
    test_json = test_json.replace('"id": "A",', '"id": "AA",')
    with self.assertRaises(ValueError):
      folding_input.Input.from_json(test_json)

  def test_rna_paired_msa_unsupported(self):
    rna_input = {'rna': {'sequence': 'GG', 'pairedMsa': '>seq 1\nGG'}}
    with self.assertRaises(ValueError):
      folding_input.RnaChain.from_dict(rna_input)

  @parameterized.parameters(
      ('100d', 0, 0, 0, 1, 0),  # 100d has only RNA/DNA hybrid chains + ligand.
      ('2pv7', 2, 0, 0, 4, 27),
      (
          '2ppb_trimmed',
          5,
          1,
          2,
          6,
          78,
      ),  # 2x chains, but defined using bioassembly.
  )
  def test_from_mmcif(
      self,
      pdb_id,
      exp_num_protein_chains,
      exp_num_rna_chains,
      exp_num_dna_chains,
      exp_num_ligands,
      exp_num_bonds,
  ):
    mmcif = data.Data(
        resources.ROOT / 'test_data/miniature_databases/pdb_mmcif'
    ).load(f'{pdb_id}.cif')
    fold_input = folding_input.Input.from_mmcif(
        mmcif, ccd=chemical_components.Ccd()
    )
    self.assertEqual(fold_input.name, pdb_id.upper())
    with self.subTest('protein_chains'):
      self.assertLen(fold_input.protein_chains, exp_num_protein_chains)
    with self.subTest('rna_chains'):
      self.assertLen(fold_input.rna_chains, exp_num_rna_chains)
    with self.subTest('dna_chains'):
      self.assertLen(fold_input.dna_chains, exp_num_dna_chains)
    with self.subTest('ligands'):
      self.assertLen(fold_input.ligands, exp_num_ligands)
    with self.subTest('bonds'):
      self.assertLen(fold_input.bonded_atom_pairs or [], exp_num_bonds)

  def test_from_mmcif_round_trip(self):
    fold_input = folding_input.Input(
        name='test_input',
        chains=[
            folding_input.ProteinChain(
                id='A',
                sequence='PREACHINGS',
                ptms=[('HY3', 1), ('P1L', 5)],
            ),
            folding_input.ProteinChain(
                id='B',
                sequence='REACHER',
                ptms=[],
            ),
            folding_input.RnaChain(
                id='C',
                sequence='GUAC',
                modifications=[('2MG', 1), ('5MC', 4)],
            ),
            folding_input.DnaChain(
                id='D',
                sequence='GATTACA',
                modifications=[('6OG', 1), ('6MA', 2)],
            ),
            folding_input.DnaChain(
                id='E',
                sequence='TGTAATC',
                modifications=[],
            ),
            folding_input.Ligand(id='F', ccd_ids=['ATP']),
            folding_input.Ligand(id='G', ccd_ids=['HEM']),
            folding_input.Ligand(id='H', ccd_ids=['MG']),
            folding_input.Ligand(id='I', ccd_ids=['NA']),
            folding_input.Ligand(
                id='J',
                smiles='c1nc(c2c(n1)n(cn2)[C@H]3[C@@H]([C@@H]([C@H](O3)CO[P@@](=O)(O)O[P@](=O)(O)OP(=O)(O)O)O)O)N',
            ),
        ],
        # Warning: The seeds are wiped out when converting to mmCIF,
        # so just hack this by setting it to the same as mocked sampled seed
        # value.
        rng_seeds=[_SAMPLE_RNG_SEED],
        bonded_atom_pairs=[
            (('A', 1, 'CA'), ('B', 1, 'CA')),
            (('A', 1, 'CA'), ('F', 1, 'C4')),
        ],
    )

    mmcif_str = fold_input.to_structure(
        ccd=chemical_components.Ccd()
    ).to_mmcif()
    fold_input_from_mmcif = folding_input.Input.from_mmcif(
        mmcif_str, ccd=chemical_components.Ccd()
    )
    self.assertIsNotNone(fold_input_from_mmcif.bonded_atom_pairs)
    self.assertIsInstance(fold_input_from_mmcif.bonded_atom_pairs[0][0][1], int)
    self.assertEqual(fold_input_from_mmcif, fold_input)

  def test_to_structure(self):
    folding_input_with_ptms = folding_input.Input(
        name='test',
        chains=[
            folding_input.ProteinChain(
                id='A',
                sequence='KAGTAGT',
                ptms=[],
                unpaired_msa='',
                paired_msa='',
                templates=[],
            ),
            folding_input.ProteinChain(
                id='B',
                sequence='CKTCGSCGT',
                ptms=[('ALY', 2), ('SEP', 6)],
                unpaired_msa='',
                paired_msa='',
                templates=[],
            ),
            folding_input.RnaChain(
                id='C',
                sequence='ACACU',
                modifications=[('4OC', 4)],
                unpaired_msa='',
            ),
            folding_input.DnaChain(
                id='D',
                sequence='AGTAGT',
                modifications=[],
            ),
            folding_input.DnaChain(
                id='E',
                sequence='TAGATAGA',
                modifications=[('8OG', 3)],
            ),
            folding_input.Ligand(id='F', ccd_ids=['ADP']),
            folding_input.Ligand(id='G', ccd_ids=['CLA']),
            folding_input.Ligand(id='H', ccd_ids=['MG']),
            folding_input.Ligand(id='I', ccd_ids=['NAG', 'FUC']),
        ],
        bonded_atom_pairs=[(('I', 1, 'O6'), ('I', 2, 'C1'))],
        rng_seeds=[42],
    )

    struc = folding_input_with_ptms.to_structure(ccd=chemical_components.Ccd())
    self.assertEqual(struc.name, 'test')
    self.assertEqual(struc.num_chains, 9)
    self.assertEqual(struc.filter_to_entity_type(protein=True).num_chains, 2)
    self.assertEqual(struc.filter_to_entity_type(rna=True).num_chains, 1)
    self.assertEqual(struc.filter_to_entity_type(dna=True).num_chains, 2)
    self.assertEqual(struc.filter_to_entity_type(ligand=True).num_chains, 4)

    self.assertCountEqual(
        struc.chain_res_name_sequence().values(),
        [
            ('LYS', 'ALA', 'GLY', 'THR', 'ALA', 'GLY', 'THR'),
            ('CYS', 'ALY', 'THR', 'CYS', 'GLY', 'SEP', 'CYS', 'GLY', 'THR'),
            ('A', 'C', 'A', '4OC', 'U'),
            ('DA', 'DG', 'DT', 'DA', 'DG', 'DT'),
            ('DT', 'DA', '8OG', 'DA', 'DT', 'DA', 'DG', 'DA'),
            ('ADP',),
            ('CLA',),
            ('MG',),
            ('NAG', 'FUC'),
        ],
    )
    self.assertEqual(
        struc.chains_table.type.tolist(),
        [mmcif_names.PROTEIN_CHAIN] * 2
        + [mmcif_names.RNA_CHAIN] * 1
        + [mmcif_names.DNA_CHAIN] * 2
        + [mmcif_names.NON_POLYMER_CHAIN] * 3
        + [mmcif_names.BRANCHED_CHAIN],
    )
    self.assertLen(struc.bonds_table, 1)
    self.assertEqual(
        struc.bonds_table.type.tolist(), [mmcif_names.COVALENT_BOND]
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='first_bond_first_atom_bad',
          bonded_atom_pairs=[(('P', 2, 'UNK'), ('L', 1, 'C1'))],
          component_name='ASN',
          chain_id='P',
          res_id=2,
      ),
      dict(
          testcase_name='first_bond_second_atom_bad',
          bonded_atom_pairs=[(('P', 1, 'ND2'), ('L', 1, 'UNK'))],
          component_name='NAG',
          chain_id='L',
          res_id=1,
      ),
      dict(
          testcase_name='first_bond_both_atoms_bad',
          bonded_atom_pairs=[(('P', 1, 'UNK'), ('L', 1, 'UNK2'))],
          component_name='ASN',
          chain_id='P',
          res_id=1,
      ),
      dict(
          testcase_name='second_bond_second_atom_bad',
          bonded_atom_pairs=[
              (('P', 1, 'ND2'), ('L', 1, 'C1')),
              (('L', 1, 'O4'), ('L', 2, 'UNK')),
          ],
          component_name='NAG',
          chain_id='L',
          res_id=2,
      ),
  )
  def test_to_structure_bad_bonds(
      self, bonded_atom_pairs, component_name, chain_id, res_id
  ):
    fold_input = folding_input.Input(
        name='bad_bonds_test',
        chains=[
            folding_input.ProteinChain(id='P', sequence='NNNNN', ptms=[]),
            folding_input.Ligand(id='L', ccd_ids=['NAG', 'NAG']),
        ],
        bonded_atom_pairs=bonded_atom_pairs,
        rng_seeds=[1],
    )
    with self.assertRaisesRegex(
        ValueError,
        f'Bonded atom "UNK" was not found in the list of atoms of the chemical'
        rf' component {component_name}.+\(chain_id={chain_id}, res_id={res_id},'
        r' atom_name=UNK\).+',
    ):
      fold_input.to_structure(ccd=chemical_components.Ccd())

  def test_bonds_unset_chain_ids(self):
    test_json = json.dumps(
        {
            'name': 'test_input',
            'modelSeeds': [4, 2],
            'bondedAtomPairs': [[['F', 1, 'C4'], ['G', 1, 'CHA']]],
            'sequences': [
                {'ligand': {'ccdCodes': ['ATP']}},
                {'ligand': {'ccdCodes': ['HEM']}},
            ],
            'dialect': folding_input.JSON_DIALECT,
            'version': folding_input.JSON_VERSION,
        },
        indent=2,
    )
    with self.assertRaisesRegex(ValueError, 'unset IDs'):
      folding_input.Input.from_json(test_json)

  def test_bonds_invalid_chain_ids(self):
    test_json = json.dumps(
        {
            'name': 'test_input',
            'modelSeeds': [4, 2],
            'bondedAtomPairs': [[['A', 1, 'C4'], ['G', 1, 'CHA']]],
            'sequences': [
                {'ligand': {'id': 'F', 'ccdCodes': ['ATP']}},
                {'ligand': {'id': 'G', 'ccdCodes': ['HEM']}},
            ],
            'dialect': folding_input.JSON_DIALECT,
            'version': folding_input.JSON_VERSION,
        },
        indent=2,
    )
    with self.assertRaisesRegex(ValueError, 'Invalid chain ID'):
      folding_input.Input.from_json(test_json)

  def test_bonds_invalid_residue_ids(self):
    test_json = json.dumps(
        {
            'name': 'test_input',
            'modelSeeds': [4, 2],
            'bondedAtomPairs': [[['F', 1, 'C4'], ['G', 2, 'CHA']]],
            'sequences': [
                {'ligand': {'id': 'F', 'ccdCodes': ['ATP']}},
                {'ligand': {'id': 'G', 'ccdCodes': ['HEM']}},
            ],
            'dialect': folding_input.JSON_DIALECT,
            'version': folding_input.JSON_VERSION,
        },
        indent=2,
    )
    with self.assertRaisesRegex(ValueError, 'Invalid residue ID'):
      folding_input.Input.from_json(test_json)

  def test_bonds_not_unique(self):
    test_json = json.dumps(
        {
            'name': 'test_input',
            'modelSeeds': [4, 2],
            'bondedAtomPairs': [
                [['F', 1, 'C4'], ['F', 1, 'CHA']],
                [['F', 1, 'C4'], ['F', 1, 'CHA']],
            ],
            'sequences': [
                {'ligand': {'id': 'F', 'ccdCodes': ['ATP']}},
                {'ligand': {'id': 'G', 'ccdCodes': ['HEM']}},
            ],
            'dialect': folding_input.JSON_DIALECT,
            'version': folding_input.JSON_VERSION,
        },
        indent=2,
    )
    with self.assertRaisesRegex(ValueError, 'Bonds are not unique'):
      folding_input.Input.from_json(test_json)

  def test_bonds_bad_format(self):
    test_json = json.dumps(
        {
            'name': 'test_input',
            'modelSeeds': [4, 2],
            'bondedAtomPairs': [[['F', 'ATP', 'C4'], ['G', 'HEM', 'CHA']]],
            'sequences': [
                {'ligand': {'id': 'F', 'ccdCodes': ['ATP']}},
                {'ligand': {'id': 'G', 'ccdCodes': ['HEM']}},
            ],
            'dialect': folding_input.JSON_DIALECT,
            'version': folding_input.JSON_VERSION,
        },
        indent=2,
    )
    with self.assertRaisesRegex(ValueError, 'must have 3 components'):
      folding_input.Input.from_json(test_json)

  def test_bonds_smiles(self):
    test_json = json.dumps(
        {
            'name': 'test_input',
            'modelSeeds': [4, 2],
            'bondedAtomPairs': [[['F', 1, 'C4'], ['G', 1, 'CHA']]],
            'sequences': [
                {'ligand': {'id': 'F', 'ccdCodes': ['ATP']}},
                {'ligand': {'id': 'G', 'smiles': 'C=C'}},
            ],
            'dialect': folding_input.JSON_DIALECT,
            'version': folding_input.JSON_VERSION,
        },
        indent=2,
    )
    with self.assertRaisesRegex(ValueError, 'unsupported SMILES ligand G'):
      folding_input.Input.from_json(test_json)

  def test_user_ccd_single_component(self):
    ccd = chemical_components.Ccd()
    exp_input = folding_input.Input(
        name='Test Fold Job Number One',
        chains=[folding_input.ProteinChain(id='A', sequence='RRR', ptms=[])],
        rng_seeds=[10],
        user_ccd=cif_dict.CifDict(ccd['ARG']).to_string(),
    )
    actual_input = folding_input.Input.from_json(exp_input.to_json())
    self.assertEqual(actual_input, exp_input)

  def test_user_ccd_multiple_components(self):
    ccd = chemical_components.Ccd()
    arg_component = cif_dict.CifDict(ccd['ARG'])
    gly_component = cif_dict.CifDict(ccd['GLY'])
    exp_input = folding_input.Input(
        name='Test Fold Job Number One',
        chains=[folding_input.ProteinChain(id='A', sequence='RRR', ptms=[])],
        rng_seeds=[10],
        user_ccd=arg_component.to_string() + gly_component.to_string(),
    )
    actual_input = folding_input.Input.from_json(exp_input.to_json())
    self.assertEqual(actual_input, exp_input)

  def test_user_ccd_path(self):
    ccd = chemical_components.Ccd()
    arg_cif = cif_dict.CifDict(ccd['ARG']).to_string()

    user_ccd_path = self.create_tempfile(
        'user_ccd.cif', content=arg_cif, mode='wt'
    ).full_path

    exp_input = folding_input.Input(
        name='Test Fold Job Number One',
        chains=[folding_input.ProteinChain(id='A', sequence='RRR', ptms=[])],
        rng_seeds=[10],
        user_ccd=arg_cif,
    )

    input_json = json.loads(exp_input.to_json())
    assert isinstance(input_json, dict)
    del input_json['userCCD']
    input_json['userCCDPath'] = user_ccd_path
    actual_input = folding_input.Input.from_json(json.dumps(input_json))
    self.assertEqual(actual_input, exp_input)

  def test_user_ccd_missing_keys(self):
    ccd = chemical_components.Ccd()
    bad_arg_component = dict(ccd['ARG'].items())
    gly_component = cif_dict.CifDict(ccd['GLY'])
    del bad_arg_component['_chem_comp_atom.pdbx_model_Cartn_x_ideal']
    bad_arg_component = cif_dict.CifDict(bad_arg_component)
    with self.assertRaisesRegex(
        ValueError,
        "ARG .* these keys: {'_chem_comp_atom.pdbx_model_Cartn_x_ideal'}",
    ):
      folding_input.Input(
          name='Test Fold Job Number One',
          chains=[folding_input.ProteinChain(id='A', sequence='P', ptms=[])],
          rng_seeds=[10],
          user_ccd=bad_arg_component.to_string() + gly_component.to_string(),
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='with_dialect_and_version',
          test_json={
              'name': 'test_input',
              'sequences': [{'ligand': {'id': 'F', 'ccdCodes': ['ATP']}}],
              'dialect': folding_input.JSON_DIALECT,
              'version': folding_input.JSON_VERSION,
          },
          error_message=None,
      ),
      dict(
          testcase_name='unsupported_dialect',
          test_json={
              'name': 'test_input',
              'sequences': [{'ligand': {'id': 'F', 'ccdCodes': ['ATP']}}],
              'dialect': 'alphafold',
              'version': folding_input.JSON_VERSION,
          },
          error_message=(
              'AlphaFold 3 input JSON has unsupported dialect: alphafold,'
              ' expected alphafold3.'
          ),
      ),
      dict(
          testcase_name='unsupported_version',
          test_json={
              'name': 'test_input',
              'sequences': [{'ligand': {'id': 'F', 'ccdCodes': ['ATP']}}],
              'dialect': folding_input.JSON_DIALECT,
              'version': 50,
          },
          error_message=(
              'AlphaFold 3 input JSON has unsupported version: 50, expected one'
              f' of {folding_input.JSON_VERSIONS}.'
          ),
      ),
      dict(
          testcase_name='missing_dialect',
          test_json={
              'name': 'test_input',
              'sequences': [{'ligand': {'id': 'F', 'ccdCodes': ['ATP']}}],
              'version': folding_input.JSON_VERSION,
          },
          error_message=(
              'AlphaFold 3 input JSON must contain `dialect` and `version`'
              ' fields.'
          ),
      ),
      dict(
          testcase_name='missing_version',
          test_json={
              'name': 'test_input',
              'sequences': [{'ligand': {'id': 'F', 'ccdCodes': ['ATP']}}],
              'dialect': folding_input.JSON_DIALECT,
          },
          error_message=(
              'AlphaFold 3 input JSON must contain `dialect` and `version`'
              ' fields.'
          ),
      ),
  )
  def test_version_and_dialect(self, test_json: str, error_message: str | None):
    if error_message is not None:
      with self.assertRaisesWithLiteralMatch(ValueError, error_message):
        folding_input.Input.from_json(json.dumps(test_json, indent=2))

  @parameterized.named_parameters(
      dict(
          testcase_name='protein_simple',
          json_dict={
              'sequence': 'REACHER',
              'count': 1,
          },
          seq_id='A',
          expected_protein_chain=folding_input.ProteinChain(
              id='A', sequence='REACHER', ptms=[]
          ),
      ),
      dict(
          testcase_name='protein_modifications',
          json_dict={
              'sequence': 'PREACHINGS',
              'modifications': [
                  {'ptmType': 'CCD_HY3', 'ptmPosition': 1},
                  {'ptmType': 'CCD_P1L', 'ptmPosition': 5},
              ],
              'count': 1,
          },
          seq_id='A',
          expected_protein_chain=folding_input.ProteinChain(
              id='A',
              sequence='PREACHINGS',
              ptms=[('HY3', 1), ('P1L', 5)],
          ),
      ),
  )
  def test_protein_chain_from_alphafoldserver_dict(
      self,
      json_dict: Mapping[str, Any],
      seq_id: str,
      expected_protein_chain: folding_input.ProteinChain,
  ):
    protein_chain = folding_input.ProteinChain.from_alphafoldserver_dict(
        json_dict, seq_id
    )
    self.assertEqual(protein_chain, expected_protein_chain)

  def test_rna_chain_from_alphafoldserver_dict(self):
    json_dict = {
        'sequence': 'GUAC',
        'modifications': [
            {'modificationType': 'CCD_2MG', 'basePosition': 1},
            {'modificationType': 'CCD_5MC', 'basePosition': 4},
        ],
        'count': 1,
    }
    seq_id = 'A'
    expected_rna_chain = folding_input.RnaChain(
        id=seq_id, sequence='GUAC', modifications=[('2MG', 1), ('5MC', 4)]
    )
    rna_chain = folding_input.RnaChain.from_alphafoldserver_dict(
        json_dict, seq_id
    )
    self.assertEqual(rna_chain, expected_rna_chain)

  def test_dna_chain_from_alphafoldserver_dict(self):
    json_dict = {
        'sequence': 'AGTAGT',
        'modifications': [
            {'modificationType': 'CCD_6OG', 'basePosition': 1},
            {'modificationType': 'CCD_6MA', 'basePosition': 2},
        ],
        'count': 1,
    }
    seq_id = 'A'
    expected_dna_chain = folding_input.DnaChain(
        id=seq_id, sequence='AGTAGT', modifications=[('6OG', 1), ('6MA', 2)]
    )
    dna_chain = folding_input.DnaChain.from_alphafoldserver_dict(
        json_dict, seq_id
    )
    self.assertEqual(dna_chain, expected_dna_chain)

  @parameterized.named_parameters(
      dict(
          testcase_name='ligand',
          json_dict={
              'ligand': 'CCD_ATP',
              'count': 1,
          },
          seq_id='A',
          expected_ligand=folding_input.Ligand(id='A', ccd_ids=['ATP']),
      ),
      dict(
          testcase_name='ion',
          json_dict={
              'ion': 'MG',
              'count': 1,
          },
          seq_id='A',
          expected_ligand=folding_input.Ligand(id='A', ccd_ids=['MG']),
      ),
  )
  def test_ligand_from_alphafoldserver_dict(
      self,
      json_dict: Mapping[str, Any],
      seq_id: str,
      expected_ligand: folding_input.Ligand,
  ):
    ligand = folding_input.Ligand.from_alphafoldserver_dict(json_dict, seq_id)
    self.assertEqual(ligand, expected_ligand)

  @parameterized.named_parameters(
      dict(
          testcase_name='simple_no_glycans',
          test_json={
              'name': 'test 1',
              'modelSeeds': ['2', '3'],
              'sequences': [
                  {
                      'proteinChain': {
                          'sequence': 'PREACHER',
                          'modifications': [
                              {'ptmType': 'CCD_HY3', 'ptmPosition': 1},
                              {'ptmType': 'CCD_P1L', 'ptmPosition': 5},
                          ],
                          'count': 2,
                      }
                  },
                  {'rnaSequence': {'sequence': 'GUAC', 'count': 1}},
                  {
                      'rnaSequence': {
                          'sequence': 'AGCU',
                          'modifications': [
                              {
                                  'modificationType': 'CCD_2MG',
                                  'basePosition': 1,
                              },
                              {
                                  'modificationType': 'CCD_5MC',
                                  'basePosition': 4,
                              },
                          ],
                          'count': 1,
                      }
                  },
                  {'dnaSequence': {'sequence': 'TGTAATC', 'count': 1}},
                  {'ligand': {'ligand': 'CCD_ATP', 'count': 1}},
                  {'ligand': {'ligand': 'CCD_HEM', 'count': 2}},
                  {'ion': {'ion': 'NA', 'count': 3}},
              ],
          },
          expected_folding_input=folding_input.Input(
              name='test 1',
              chains=[
                  folding_input.ProteinChain(
                      id='A', sequence='PREACHER', ptms=[('HY3', 1), ('P1L', 5)]
                  ),
                  folding_input.ProteinChain(
                      id='B', sequence='PREACHER', ptms=[('HY3', 1), ('P1L', 5)]
                  ),
                  folding_input.RnaChain(
                      id='C', sequence='GUAC', modifications=[]
                  ),
                  folding_input.RnaChain(
                      id='D',
                      sequence='AGCU',
                      modifications=[('2MG', 1), ('5MC', 4)],
                  ),
                  folding_input.DnaChain(
                      id='E', sequence='TGTAATC', modifications=[]
                  ),
                  folding_input.Ligand(id='F', ccd_ids=['ATP']),
                  folding_input.Ligand(id='G', ccd_ids=['HEM']),
                  folding_input.Ligand(id='H', ccd_ids=['HEM']),
                  folding_input.Ligand(id='I', ccd_ids=['NA']),
                  folding_input.Ligand(id='J', ccd_ids=['NA']),
                  folding_input.Ligand(id='K', ccd_ids=['NA']),
              ],
              rng_seeds=[2, 3],
          ),
      ),
      dict(
          testcase_name='no_protein_templates',
          test_json={
              'name': 'test 1',
              'modelSeeds': ['2'],
              'sequences': [
                  {
                      'proteinChain': {
                          'sequence': 'AA',
                          'useStructureTemplate': True,
                      }
                  },
                  {
                      'proteinChain': {
                          'sequence': 'BB',
                          'useStructureTemplate': False,
                      }
                  },
              ],
          },
          expected_folding_input=folding_input.Input(
              name='test 1',
              chains=[
                  folding_input.ProteinChain(
                      id='A', sequence='AA', ptms=[], templates=None
                  ),
                  folding_input.ProteinChain(
                      id='B', sequence='BB', ptms=[], templates=[]
                  ),
              ],
              rng_seeds=[2],
          ),
      ),
      dict(
          testcase_name='error_on_glycans',
          test_json={
              'name': 'test 1',
              'modelSeeds': ['4', '5'],
              'sequences': [
                  {
                      'proteinChain': {
                          'sequence': 'PREACHER',
                          'modifications': [
                              {'ptmType': 'CCD_HY3', 'ptmPosition': 1},
                              {'ptmType': 'CCD_P1L', 'ptmPosition': 5},
                          ],
                          'glycans': [
                              {'residues': 'NAG(NAG)(BMA)', 'position': 8},
                              {'residues': 'BMA', 'position': 10},
                          ],
                          'count': 2,
                      }
                  },
              ],
          },
          error_message=(
              'Specifying glycans in the'
              f' `{folding_input.ALPHAFOLDSERVER_JSON_DIALECT}` format is not'
              ' supported.'
          ),
      ),
      dict(
          testcase_name='error_on_max_template_date',
          test_json={
              'name': 'test 1',
              'modelSeeds': ['4', '5'],
              'sequences': [
                  {
                      'proteinChain': {
                          'sequence': 'AAA',
                          'maxTemplateDate': '2024-08-01',
                      }
                  },
              ],
          },
          error_message=(
              'Specifying maxTemplateDate in the'
              f' `{folding_input.ALPHAFOLDSERVER_JSON_DIALECT}` format is not '
              'supported, use the --max_template_date flag instead.'
          ),
      ),
      dict(
          testcase_name='with_dialect_and_version',
          test_json={
              'name': 'test',
              'modelSeeds': [],
              'sequences': [
                  {'proteinChain': {'sequence': 'TEACHINGS', 'count': 1}},
                  {'dnaSequence': {'sequence': 'TAGGACA', 'count': 1}},
              ],
              'dialect': folding_input.ALPHAFOLDSERVER_JSON_DIALECT,
              'version': folding_input.ALPHAFOLDSERVER_JSON_VERSION,
          },
          expected_folding_input=folding_input.Input(
              name='test',
              chains=[
                  folding_input.ProteinChain(
                      id='A', sequence='TEACHINGS', ptms=[]
                  ),
                  folding_input.DnaChain(
                      id='B', sequence='TAGGACA', modifications=[]
                  ),
              ],
              rng_seeds=[_SAMPLE_RNG_SEED],
          ),
      ),
      dict(
          testcase_name='unsupported_dialect',
          test_json={
              'name': 'test',
              'modelSeeds': [],
              'sequences': [
                  {'proteinChain': {'sequence': 'TEACHINGS', 'count': 1}},
                  {'dnaSequence': {'sequence': 'TAGGACA', 'count': 1}},
              ],
              'dialect': 'alphafold3server',
              'version': folding_input.ALPHAFOLDSERVER_JSON_VERSION,
          },
          error_message=(
              'AlphaFold Server input JSON has unsupported dialect:'
              ' alphafold3server, expected alphafoldserver.'
          ),
      ),
      dict(
          testcase_name='unsupported_version',
          test_json={
              'name': 'test',
              'modelSeeds': [],
              'sequences': [
                  {'proteinChain': {'sequence': 'TEACHINGS', 'count': 1}},
                  {'dnaSequence': {'sequence': 'TAGGACA', 'count': 1}},
              ],
              'dialect': folding_input.ALPHAFOLDSERVER_JSON_DIALECT,
              'version': 2,
          },
          error_message=(
              'AlphaFold Server input JSON has unsupported version: 2,'
              ' expected 1.'
          ),
      ),
      dict(
          testcase_name='only_specify_dialect',
          test_json={
              'name': 'test',
              'modelSeeds': [],
              'sequences': [
                  {'proteinChain': {'sequence': 'TEACHINGS', 'count': 1}},
                  {'dnaSequence': {'sequence': 'TAGGACA', 'count': 1}},
              ],
              'dialect': folding_input.ALPHAFOLDSERVER_JSON_DIALECT,
          },
          error_message=(
              'AlphaFold Server input JSON must either contain both `dialect`'
              ' and `version` fields, or neither. If neither is specified, it'
              ' is assumed that'
              f' `dialect="{folding_input.ALPHAFOLDSERVER_JSON_DIALECT}"` and'
              f' `version="{folding_input.ALPHAFOLDSERVER_JSON_VERSION}"`.'
          ),
      ),
      dict(
          testcase_name='only_specify_version',
          test_json={
              'name': 'test',
              'modelSeeds': [],
              'sequences': [
                  {'proteinChain': {'sequence': 'TEACHINGS', 'count': 1}},
                  {'dnaSequence': {'sequence': 'TAGGACA', 'count': 1}},
              ],
              'version': 7,
          },
          error_message=(
              'AlphaFold Server input JSON must either contain both `dialect`'
              ' and `version` fields, or neither. If neither is specified, it'
              ' is assumed that'
              f' `dialect="{folding_input.ALPHAFOLDSERVER_JSON_DIALECT}"` and'
              f' `version="{folding_input.ALPHAFOLDSERVER_JSON_VERSION}"`.'
          ),
      ),
  )
  def test_from_alphafoldserver_fold_job(
      self,
      test_json: Mapping[str, Any],
      expected_folding_input: folding_input.Input | None = None,
      error_message: str | None = None,
  ):
    """Test loading AlphafoldServer JSON to Input."""
    if error_message is not None:
      with self.assertRaisesWithLiteralMatch(ValueError, error_message):
        folding_input.Input.from_alphafoldserver_fold_job(test_json)
    else:
      self.assertEqual(
          folding_input.Input.from_alphafoldserver_fold_job(test_json),
          expected_folding_input,
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='alphafold_server',
          test_json=[
              {
                  'name': 'test0',
                  'modelSeeds': [],
                  'sequences': [
                      {'proteinChain': {'sequence': 'TEACHINGS', 'count': 1}},
                      {'dnaSequence': {'sequence': 'TAGGACA', 'count': 1}},
                  ],
                  'dialect': folding_input.ALPHAFOLDSERVER_JSON_DIALECT,
                  'version': folding_input.ALPHAFOLDSERVER_JSON_VERSION,
              },
              {
                  'name': 'test1',
                  'modelSeeds': [],
                  'sequences': [
                      {'proteinChain': {'sequence': 'PREACHINGS', 'count': 1}},
                      {'dnaSequence': {'sequence': 'GATTACA', 'count': 1}},
                  ],
                  'dialect': folding_input.ALPHAFOLDSERVER_JSON_DIALECT,
                  'version': folding_input.ALPHAFOLDSERVER_JSON_VERSION,
              },
          ],
          expected_fold_inputs=[
              folding_input.Input(
                  name='test0',
                  chains=[
                      folding_input.ProteinChain(
                          id='A', sequence='TEACHINGS', ptms=[]
                      ),
                      folding_input.DnaChain(
                          id='B', sequence='TAGGACA', modifications=[]
                      ),
                  ],
                  rng_seeds=[_SAMPLE_RNG_SEED],
              ),
              folding_input.Input(
                  name='test1',
                  chains=[
                      folding_input.ProteinChain(
                          id='A', sequence='PREACHINGS', ptms=[]
                      ),
                      folding_input.DnaChain(
                          id='B', sequence='GATTACA', modifications=[]
                      ),
                  ],
                  rng_seeds=[_SAMPLE_RNG_SEED],
              ),
          ],
      ),
      dict(
          testcase_name='alphafold3',
          test_json={
              'name': 'test_input',
              'modelSeeds': [1, 2, 3],
              'sequences': [
                  {'ligand': {'id': 'F', 'ccdCodes': ['ATP']}},
                  {'ligand': {'id': 'G', 'ccdCodes': ['HEM']}},
              ],
              'dialect': folding_input.JSON_DIALECT,
              'version': folding_input.JSON_VERSION,
          },
          expected_fold_inputs=[
              folding_input.Input(
                  name='test_input',
                  chains=[
                      folding_input.Ligand(id='F', ccd_ids=['ATP']),
                      folding_input.Ligand(id='G', ccd_ids=['HEM']),
                  ],
                  rng_seeds=[1, 2, 3],
              ),
          ],
      ),
  )
  def test_load_fold_inputs_from_path(
      self, test_json, expected_fold_inputs: Sequence[folding_input.Input]
  ):
    """Test loading fold inputs from a JSON string."""
    temp_file = self.create_tempfile()
    with open(temp_file.full_path, 'w') as f:
      f.write(json.dumps(test_json, indent=2))

    self.assertEqual(
        list(
            folding_input.load_fold_inputs_from_path(
                pathlib.Path(temp_file.full_path)
            )
        ),
        expected_fold_inputs,
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='alphafold_server_not_list',
          test_json={
              'name': 'test0',
              'modelSeeds': [],
              'sequences': [
                  {'proteinChain': {'sequence': 'TEACHINGS', 'count': 1}},
              ],
              'dialect': folding_input.ALPHAFOLDSERVER_JSON_DIALECT,
              'version': folding_input.ALPHAFOLDSERVER_JSON_VERSION,
          },
          error_message='Failed.*AlphaFold 3 dialect.*',
      ),
      dict(
          testcase_name='alphafold3_json_as_list',
          test_json=[
              {
                  'name': 'test_input',
                  'modelSeeds': [1, 2, 3],
                  'sequences': [
                      {'ligand': {'id': 'F', 'ccdCodes': ['ATP']}},
                      {'ligand': {'id': 'G', 'ccdCodes': ['HEM']}},
                  ],
                  'dialect': folding_input.JSON_DIALECT,
                  'version': folding_input.JSON_VERSION,
              },
          ],
          error_message='Failed.*AlphaFold Server dialect.*',
      ),
  )
  def test_load_fold_inputs_from_path_error(self, test_json, error_message):
    """Test loading fold inputs from a JSON string."""
    temp_file = self.create_tempfile()
    with open(temp_file.full_path, 'w') as f:
      f.write(json.dumps(test_json, indent=2))

    with self.assertRaisesRegex(ValueError, error_message):
      list(
          folding_input.load_fold_inputs_from_path(
              pathlib.Path(temp_file.full_path)
          )
      )

  def test_load_fold_inputs_from_dir(self):
    """Test loading fold inputs from a directory."""
    temp_dir = self.create_tempdir()
    temp_dir.create_file(
        'test0.json',
        content=json.dumps([
            {
                'name': 'test0',
                'modelSeeds': [],
                'sequences': [
                    {'proteinChain': {'sequence': 'TEACHINGS', 'count': 1}},
                ],
                'dialect': folding_input.ALPHAFOLDSERVER_JSON_DIALECT,
                'version': folding_input.ALPHAFOLDSERVER_JSON_VERSION,
            },
            {
                'name': 'test1',
                'modelSeeds': [],
                'sequences': [
                    {'proteinChain': {'sequence': 'PREACHINGS', 'count': 1}},
                ],
                'dialect': folding_input.ALPHAFOLDSERVER_JSON_DIALECT,
                'version': folding_input.ALPHAFOLDSERVER_JSON_VERSION,
            },
        ]),
    )
    temp_dir.create_file(
        'test1.json',
        content=json.dumps({
            'name': 'test_input',
            'modelSeeds': [1, 2, 3],
            'sequences': [
                {'ligand': {'id': 'F', 'ccdCodes': ['ATP']}},
            ],
            'dialect': folding_input.JSON_DIALECT,
            'version': folding_input.JSON_VERSION,
        }),
    )
    temp_dir.create_file(
        'ignored_file.txt',
        content=json.dumps({'ignored_job': 'ignored'}),
    )
    self.assertEqual(
        [
            folding_input.Input(
                name='test0',
                chains=[
                    folding_input.ProteinChain(
                        id='A', sequence='TEACHINGS', ptms=[]
                    ),
                ],
                rng_seeds=[_SAMPLE_RNG_SEED],
            ),
            folding_input.Input(
                name='test1',
                chains=[
                    folding_input.ProteinChain(
                        id='A', sequence='PREACHINGS', ptms=[]
                    ),
                ],
                rng_seeds=[_SAMPLE_RNG_SEED],
            ),
            folding_input.Input(
                name='test_input',
                chains=[
                    folding_input.Ligand(id='F', ccd_ids=['ATP']),
                ],
                rng_seeds=[1, 2, 3],
            ),
        ],
        list(
            folding_input.load_fold_inputs_from_dir(
                pathlib.Path(temp_dir.full_path)
            )
        ),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='alphafold_server_no_rng_seeds',
          test_json={
              'name': 'test_input',
              'modelSeeds': [],
              'sequences': [
                  {'proteinChain': {'sequence': 'TEACHINGS', 'count': 1}},
              ],
              'dialect': folding_input.ALPHAFOLDSERVER_JSON_DIALECT,
              'version': folding_input.ALPHAFOLDSERVER_JSON_VERSION,
          },
          expected_folding_input=folding_input.Input(
              name='test_input',
              chains=[
                  folding_input.ProteinChain(
                      id='A', sequence='TEACHINGS', ptms=[]
                  )
              ],
              rng_seeds=[_SAMPLE_RNG_SEED],
          ),
      ),
      dict(
          testcase_name='alphafold_server_with_rng_seeds',
          test_json={
              'name': 'test_input',
              'modelSeeds': [1, 2, 3],
              'sequences': [
                  {'ligand': {'ligand': 'CCD_ATP', 'count': 1}},
              ],
              'dialect': folding_input.ALPHAFOLDSERVER_JSON_DIALECT,
              'version': folding_input.ALPHAFOLDSERVER_JSON_VERSION,
          },
          expected_folding_input=folding_input.Input(
              name='test_input',
              chains=[folding_input.Ligand(id='A', ccd_ids=['ATP'])],
              rng_seeds=[1, 2, 3],
          ),
      ),
  )
  def test_from_alphafoldserver_fold_job_rng_seeds(
      self,
      test_json: Mapping[str, Any],
      expected_folding_input: folding_input.Input,
  ):
    """Specifically checks behaviour with rng seeds."""
    self.assertEqual(
        folding_input.Input.from_alphafoldserver_fold_job(test_json),
        expected_folding_input,
    )

  def test_folding_input_requires_rng_seed(self):
    """Checks that folding input requires rng seeds."""
    with self.assertRaisesWithLiteralMatch(
        ValueError, 'Input must have at least one RNG seed.'
    ):
      folding_input.Input(
          name='test_input',
          chains=[folding_input.Ligand(id='F', ccd_ids=['ATP'])],
          rng_seeds=[],
      )

  @parameterized.named_parameters(
      ('empty', ''), ('blank', ' '), ('non_permitted', 'ř*')
  )
  def test_folding_input_valid_name(self, name):
    """Checks that folding input requires a name."""
    with self.assertRaisesRegex(ValueError, 'Input name must be non-empty'):
      folding_input.Input(
          name=name,
          chains=[folding_input.Ligand(id='F', ccd_ids=['ATP'])],
          rng_seeds=[1],
      )

  @parameterized.parameters(
      ('Hi1.-_', 'Hi1.-_'), ('Hi 1', 'Hi_1'), ('Seven(ty)', 'Seventy')
  )
  def test_folding_input_sanitised_name(self, name, exp_sanitised_name):
    fold_input = folding_input.Input(
        name=name,
        chains=[folding_input.Ligand(id='F', ccd_ids=['ATP'])],
        rng_seeds=[1],
    )
    self.assertEqual(fold_input.sanitised_name(), exp_sanitised_name)

  def test_folding_input_descriptions(self):
    """Checks round trip of protein/rna/dna/ligand descriptions."""
    fold_input = folding_input.Input(
        name='test_input',
        chains=[
            folding_input.ProteinChain(
                id='A', sequence='RRR', ptms=[], description='Protein desc'
            ),
            folding_input.ProteinChain(
                id='B', sequence='RRR', ptms=[]  # No description
            ),
            folding_input.RnaChain(
                id='C', sequence='AU', modifications=[], description='RNA desc'
            ),
            folding_input.RnaChain(
                id='D', sequence='AU', modifications=[]  # No description
            ),
            folding_input.DnaChain(
                id='E', sequence='AG', modifications=[], description='DNA desc'
            ),
            folding_input.DnaChain(
                id='F', sequence='AG', modifications=[]  # No description
            ),
            folding_input.Ligand(
                id='G', ccd_ids=['ATP'], description='Ligand desc'
            ),
            folding_input.Ligand(id='H', ccd_ids=['ATP']),  # No description
        ],
        rng_seeds=[1],
    )
    fold_input_json = fold_input.to_json()
    reconstructed_fold_input = folding_input.Input.from_json(fold_input_json)

    with self.subTest('descriptions_in_json'):
      self.assertIn('Protein desc', fold_input_json)
      self.assertIn('RNA desc', fold_input_json)
      self.assertIn('DNA desc', fold_input_json)
      self.assertIn('Ligand desc', fold_input_json)
    with self.subTest('input_reconstructed'):
      self.assertEqual(reconstructed_fold_input, fold_input)

  def test_input_json_requires_rng_seed(self):
    """Checks that input JSON requires rng seeds."""
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        'AlphaFold 3 input JSON must specify at least one rng seed in'
        ' `modelSeeds`.',
    ):
      folding_input.Input.from_json(
          json.dumps({
              'name': 'test_input',
              'modelSeeds': [],
              'sequences': [{'ligand': {'id': 'G', 'ccdCodes': ['HEM']}}],
              'dialect': folding_input.JSON_DIALECT,
              'version': folding_input.JSON_VERSION,
          })
      )

  def test_ligand_invalid_smiles(self):
    with self.assertRaisesWithLiteralMatch(
        ValueError, 'Unable to make RDKit Mol from SMILES: invalid_smiles'
    ):
      folding_input.Input.from_json(
          json.dumps({
              'name': 'test_input',
              'modelSeeds': [0],
              'sequences': [
                  {'ligand': {'id': 'A', 'smiles': 'invalid_smiles'}},
              ],
              'dialect': folding_input.JSON_DIALECT,
              'version': folding_input.JSON_VERSION,
          })
      )

  def test_ligand_ccd_codes_string(self):
    """Checks that the CCD codes are not a string."""
    with self.assertRaisesRegex(
        ValueError, 'CCD codes must be a list of strings, got str instead'
    ):
      folding_input.Input.from_json(
          json.dumps({
              'name': 'test_input',
              'modelSeeds': [10],
              'sequences': [{'ligand': {'id': 'G', 'ccdCodes': 'HEM'}}],
              'dialect': folding_input.JSON_DIALECT,
              'version': folding_input.JSON_VERSION,
          })
      )

  def test_ligand_ccd_codes_and_smiles_set(self):
    with self.assertRaisesRegex(
        ValueError, 'Ligand cannot have both CCD code and SMILES set'
    ):
      folding_input.Input.from_json(
          json.dumps({
              'name': 'test_input',
              'modelSeeds': [10],
              'sequences': [
                  {'ligand': {'id': 'G', 'ccdCodes': ['HEM'], 'smiles': 'O=O'}}
              ],
              'dialect': folding_input.JSON_DIALECT,
              'version': folding_input.JSON_VERSION,
          })
      )

  @parameterized.parameters(
      {'unpaired_msa_path': 'unpaired.fa'},
      {'unpaired_msa_path': 'gs://my-bucket/unpaired.fa'},
  )
  def test_load_inputs_from_epath(self, unpaired_msa_path):
    input_json = json.dumps({
        'dialect': 'alphafold3',
        'version': 1,
        'name': 'test_gcs_job',
        'modelSeeds': [1],
        'sequences': [{
            'protein': {
                'id': 'A',
                'sequence': 'MAEVT',
                'unpairedMsaPath': unpaired_msa_path,
            }
        }],
    })
    msa_content = '>seq1\nMAEVT'

    def mock_exists(original_fn, path):
      if str(path).endswith((
          'my-bucket/alphafold_input.json',
          'my-bucket/unpaired.fa',
      )):
        return True
      return original_fn(path)

    def mock_open(original_fn, path, mode):
      if str(path).endswith('my-bucket/alphafold_input.json'):
        return io.StringIO(input_json)
      elif str(path).endswith('my-bucket/unpaired.fa'):
        return io.BytesIO(msa_content.encode())
      return original_fn(path, mode)

    with epath_testing.mock_epath(exists=mock_exists, open=mock_open):
      fold_inputs = list(
          folding_input.load_fold_inputs_from_path(
              'gs://my-bucket/alphafold_input.json'
          )
      )
      self.assertLen(fold_inputs, 1)
      self.assertEqual(fold_inputs[0].name, 'test_gcs_job')
      chain = fold_inputs[0].chains[0]
      assert isinstance(chain, folding_input.ProteinChain)
      self.assertEqual(chain.unpaired_msa, msa_content)

  def test_rna_modifications(self):
    rna_chain = folding_input.RnaChain(
        id='A', sequence='AU', modifications=[('2MG', 1)]
    )
    self.assertSequenceEqual(rna_chain.modifications, [('2MG', 1)])

  def test_dna_modifications(self):
    dna_chain = folding_input.DnaChain(
        id='A', sequence='AG', modifications=[('6OG', 1)]
    )
    self.assertSequenceEqual(dna_chain.modifications, [('6OG', 1)])


class SampleRandomSeedTest(parameterized.TestCase):
  """Separate test class for _sample_rng_seed() where it's not mocked."""

  def test_sample_random_seed(self):
    """Checks that random seed is sampled when not specified."""
    seeds = [folding_input._sample_rng_seed() for _ in range(100)]

    self.assertLessEqual(np.max(seeds), 2**32 - 1)
    self.assertGreaterEqual(np.min(seeds), 0)

    # It's too strong to check that all the seeds are unique, but we can check
    # that they are at least reasonably random.
    self.assertGreater(np.var(seeds), 0)



# This fork's own round-trip check (kept beside upstream's tests for 07c21c4).
@pytest.mark.parametrize('sequences', [('AA', 'SS', 'AA'), ('AA', 'AA', 'SS'), ('AA', 'SS', 'SS', 'AA')])
def test_json_roundtrip_preserves_chain_order(sequences):
  chains = tuple(folding_input.ProteinChain(
      id=chr(65 + i), sequence=sequence, ptms=(), unpaired_msa='', paired_msa='', templates=(),
  ) for i, sequence in enumerate(sequences))
  original = folding_input.Input(
      name='chain_order', chains=chains, rng_seeds=(1,),
      bonded_atom_pairs=((('A', 1, 'N'), (chains[-1].id, 2, 'C')),),
  )
  serialized = original.to_json()
  restored = folding_input.Input.from_json(serialized)
  assert restored == original
  assert [chain.id for chain in restored.chains] == [chain.id for chain in chains]
  groups = json.loads(serialized)['sequences']
  assert len(groups) == 1 + sum(left != right for left, right in zip(sequences, sequences[1:]))

class CyclicChainsTest(parameterized.TestCase):
  """`cyclicChains` and an entity's `"cyclic": true` (this fork)."""

  def _job(self, **extra):
    job = {'dialect': 'alphafold3', 'version': 3, 'name': 'cyc', 'modelSeeds': [1],
           'sequences': [{'protein': {'id': ['A', 'B'], 'sequence': 'ACDEFG'}},
                         {'rna': {'id': 'C', 'sequence': 'ACGU'}},
                         {'ligand': {'id': 'D', 'ccdCodes': ['ATP']}}]}
    job.update(extra)
    return job

  def test_absent_is_empty_and_not_written(self):
    fold_input = folding_input.Input.from_json(json.dumps(self._job()))
    self.assertEqual(fold_input.cyclic_chains, ())
    self.assertNotIn('cyclicChains', json.loads(fold_input.to_json()))

  def test_entity_flag_and_list_unite_in_chain_order(self):
    job = self._job(cyclicChains=['C'])
    job['sequences'][0]['protein']['cyclic'] = True
    fold_input = folding_input.Input.from_json(json.dumps(job))
    self.assertEqual(fold_input.cyclic_chains, ('A', 'B', 'C'))
    again = folding_input.Input.from_json(fold_input.to_json())
    self.assertEqual(again.cyclic_chains, ('A', 'B', 'C'))

  @parameterized.named_parameters(
      ('ligand', {'cyclicChains': ['D']}, 'ligand'),
      ('unknown', {'cyclicChains': ['Z']}, 'no chain'),
      ('not_a_list', {'cyclicChains': 'A'}, 'list'),
  )
  def test_refused(self, extra, message):
    with self.assertRaisesRegex(ValueError, message):
      folding_input.Input.from_json(json.dumps(self._job(**extra)))

  def test_entity_flag_refused_on_a_ligand_and_when_not_boolean(self):
    job = self._job()
    job['sequences'][2]['ligand']['cyclic'] = True
    with self.assertRaisesRegex(ValueError, 'ligand'):
      folding_input.Input.from_json(json.dumps(job))
    job = self._job()
    job['sequences'][0]['protein']['cyclic'] = 'yes'
    with self.assertRaisesRegex(ValueError, 'true or false'):
      folding_input.Input.from_json(json.dumps(job))


class FoldingInputValidationTest(parameterized.TestCase):
  """Regression tests for Ligand, bond metadata, model_residue_numbering, and from_mmcif validation."""

  def _minimal_job(self, **extra):
    job = {
        'dialect': folding_input.JSON_DIALECT,
        'version': folding_input.JSON_VERSION,
        'name': 'val_test',
        'modelSeeds': [1],
        'sequences': [
            {'protein': {'id': 'A', 'sequence': 'ACDE'}},
            {'ligand': {'id': 'B', 'ccdCodes': ['ATP']}},
        ],
    }
    job.update(extra)
    return job

  def test_ligand_rejects_empty_smiles_and_empty_ccd_ids(self):
    for bad_smiles in ('', '   ', 123, ['CCO']):
      with self.assertRaisesRegex(ValueError, 'Unable to make RDKit Mol from SMILES'):
        folding_input.Ligand(id='L', smiles=bad_smiles)
      with self.assertRaisesRegex(ValueError, 'Unable to make RDKit Mol from SMILES'):
        folding_input.Ligand.from_dict({'ligand': {'id': 'L', 'smiles': bad_smiles}})

    with self.assertRaisesRegex(ValueError, 'at least one CCD ID'):
      folding_input.Ligand(id='L', ccd_ids=[])
    with self.assertRaisesRegex(ValueError, 'at least one CCD ID'):
      folding_input.Ligand.from_dict({'ligand': {'id': 'L', 'ccdCodes': []}})
    for bad_code in ('', '   ', '\t\n', 123, None):
      with self.assertRaisesRegex(ValueError, 'non-empty strings'):
        folding_input.Ligand(id='L', ccd_ids=[bad_code])
    for bad_seq in ('ATP', b'ATP', bytearray(b'ATP'), 123):
      with self.assertRaisesRegex(ValueError, 'list of strings'):
        folding_input.Ligand(id='L', ccd_ids=bad_seq)

    # Empty ccdCodes alongside smiles must be rejected as conflicting, not silently drop smiles.
    with self.assertRaisesRegex(ValueError, 'cannot have both CCD code and SMILES'):
      folding_input.Ligand.from_dict(
          {'ligand': {'id': 'L', 'ccdCodes': [], 'smiles': 'CCO'}}
      )
    with self.assertRaisesRegex(ValueError, 'cannot have both CCD code and SMILES'):
      folding_input.Ligand.from_dict(
          {'ligand': {'id': 'L', 'ccdCodes': ['ATP'], 'smiles': ''}}
      )
    with self.assertRaisesRegex(ValueError, 'Unknown ligand type'):
      folding_input.Ligand.from_dict(
          {'ligand': {'id': 'L', 'ccdCodes': None, 'smiles': None}}
      )
    # Explicit null on the unused field still constructs the set representation.
    lig = folding_input.Ligand.from_dict(
        {'ligand': {'id': 'L', 'ccdCodes': None, 'smiles': 'CCO'}}
    )
    self.assertEqual(lig.smiles, 'CCO')
    self.assertIsNone(lig.ccd_ids)
    lig_ccd = folding_input.Ligand.from_dict(
        {'ligand': {'id': 'L', 'ccdCodes': ['ATP'], 'smiles': None}}
    )
    self.assertEqual(lig_ccd.ccd_ids, ('ATP',))
    self.assertIsNone(lig_ccd.smiles)

  def test_bonded_atom_pairs_rejects_bool_res_id_and_bad_metadata_types(self):
    for bad_bonds in ('abc', '', 123, 0, False, {}):
      with self.assertRaisesRegex(ValueError, 'bondedAtomPairs must be a list'):
        folding_input.Input.from_json(
            json.dumps(self._minimal_job(bondedAtomPairs=bad_bonds))
        )
    for bad_bond in (['abc'], ['ab'], [123], [[['A', 1, 'CA']]]):
      with self.assertRaisesRegex(ValueError, 'must have 2 atoms'):
        folding_input.Input.from_json(
            json.dumps(self._minimal_job(bondedAtomPairs=bad_bond))
        )
    for pair in (
        [['bad', ['B', 1, 'C4']]],
        [[['A', 1, 'CA'], 'bad']],
        [[['A', True, 'CA'], ['B', 1, 'C4']]],
        [[['A', 1, 'CA'], ['B', True, 'C4']]],
        [[['A', False, 'CA'], ['B', 1, 'C4']]],
    ):
      with self.assertRaisesRegex(ValueError, 'must have 3 components'):
        folding_input.Input.from_json(
            json.dumps(self._minimal_job(bondedAtomPairs=pair))
        )

    valid_pair = [[['A', 1, 'CA'], ['B', 1, 'C4']]]
    for bad_types in ('covale', '?', 123, [1], [None], [['covale']]):
      with self.assertRaises(ValueError):
        folding_input.Input.from_json(
            json.dumps(
                self._minimal_job(
                    bondedAtomPairs=valid_pair, bondedAtomTypes=bad_types
                )
            )
        )
    for bad_orders in ('?', 'sing', 123, [1], [None], [['sing']]):
      with self.assertRaises(ValueError):
        folding_input.Input.from_json(
            json.dumps(
                self._minimal_job(
                    bondedAtomPairs=valid_pair, bondedAtomOrders=bad_orders
                )
            )
        )
    for bad_seq in (bytearray(b'covale'), memoryview(b'')):
      with self.assertRaises(ValueError):
        folding_input.Input(
            name='bad_seq_types',
            rng_seeds=[1],
            chains=[folding_input.ProteinChain(id='A', sequence='AA', ptms=[])],
            bonded_atom_pairs=((('A', 1, 'CA'), ('A', 2, 'CA')),),
            bonded_atom_types=bad_seq,
        )
      with self.assertRaises(ValueError):
        folding_input.Input(
            name='bad_seq_orders',
            rng_seeds=[1],
            chains=[folding_input.ProteinChain(id='A', sequence='AA', ptms=[])],
            bonded_atom_pairs=((('A', 1, 'CA'), ('A', 2, 'CA')),),
            bonded_atom_orders=bad_seq,
        )
    with self.assertRaises(ValueError):
      folding_input.Ligand(id='L', ccd_ids=memoryview(b''))

    # Direct Input(bonded_atom_pairs=...) validation & hashable normalization.
    direct_chain = [folding_input.ProteinChain(id='A', sequence='AA', ptms=[])]
    for bad_direct_pairs in (
        123,
        'ab',
        b'ab',
        bytearray(b'ab'),
        memoryview(b'ab'),
        {'a': 1},
    ):
      with self.assertRaisesRegex(ValueError, 'bonded_atom_pairs must be a sequence'):
        folding_input.Input(
            name='bad_direct_pairs',
            rng_seeds=[1],
            chains=direct_chain,
            bonded_atom_pairs=bad_direct_pairs,
        )
    for bad_direct_bond in (
        ['ab'],
        [b'ab'],
        [123],
        [[['A', 1, 'CA']]],
        [[['A', 1, 'CA'], ['A', 2, 'CA'], ['A', 2, 'N']]],
    ):
      with self.assertRaisesRegex(ValueError, 'must have 2 atoms'):
        folding_input.Input(
            name='bad_direct_bond',
            rng_seeds=[1],
            chains=direct_chain,
            bonded_atom_pairs=bad_direct_bond,
        )
    for bad_direct_atom in (
        ((('A', True, 'CA'), ('A', 2, 'CA')),),
        ((('A', False, 'CA'), ('A', 2, 'CA')),),
        ((('A', 1.5, 'CA'), ('A', 2, 'CA')),),
        ((('A', [], 'CA'), ('A', 2, 'CA')),),
        ((('A', np.timedelta64(1, 'D'), 'CA'), ('A', 2, 'CA')),),
        ((('A', np.timedelta64(1), 'CA'), ('A', 2, 'CA')),),
        (('abc', ('A', 2, 'CA')),),
        (((1, 1, 'CA'), ('A', 2, 'CA')),),
        ((('A', 1, 2), ('A', 2, 'CA')),),
    ):
      with self.assertRaisesRegex(ValueError, 'must have 3 components'):
        folding_input.Input(
            name='bad_direct_atom',
            rng_seeds=[1],
            chains=direct_chain,
            bonded_atom_pairs=bad_direct_atom,
        )
    norm_direct = folding_input.Input(
        name='norm_direct_pairs',
        rng_seeds=[1],
        chains=direct_chain,
        bonded_atom_pairs=[[['A', np.int64(1), 'CA'], ['A', np.int32(2), 'CA']]],
    )
    self.assertEqual(
        norm_direct.bonded_atom_pairs, ((('A', 1, 'CA'), ('A', 2, 'CA')),)
    )
    self.assertIs(type(norm_direct.bonded_atom_pairs[0][0][1]), int)
    self.assertIs(type(norm_direct.bonded_atom_pairs[0][1][1]), int)
    self.assertIsInstance(hash(norm_direct), int)

    # Positive control: valid bondedAtomTypes and bondedAtomOrders still parse cleanly.
    parsed = folding_input.Input.from_json(
        json.dumps(
            self._minimal_job(
                bondedAtomPairs=valid_pair,
                bondedAtomTypes=['covale'],
                bondedAtomOrders=['SING'],
            )
        )
    )
    self.assertEqual(parsed.bonded_atom_types, ('covale',))
    self.assertEqual(parsed.bonded_atom_orders, ('sing',))

  def test_model_residue_numbering_without_explicit_residue_numbering(self):
    # Chain A has implicit default 1..N numbering (omitted from residue_numbering).
    inp = folding_input.Input(
        name='default_numbering',
        rng_seeds=[1],
        chains=[folding_input.ProteinChain(id='A', sequence='AAA', ptms=[])],
        model_residue_numbering={'A': (1, 2, 5)},
    )
    self.assertEqual(inp.model_residue_id('A', 1), 1)
    self.assertEqual(inp.model_residue_id('A', 2), 2)
    self.assertEqual(inp.model_residue_id('A', 3), 5)

    # Mixed: chain B has explicit residue_numbering while chain A uses implicit 1..N.
    mixed = folding_input.Input(
        name='mixed_numbering',
        rng_seeds=[1],
        chains=[
            folding_input.ProteinChain(id='A', sequence='AA', ptms=[]),
            folding_input.ProteinChain(id='B', sequence='AA', ptms=[]),
        ],
        residue_numbering={'B': (10, 20)},
        model_residue_numbering={'A': (1, 4), 'B': (1, 8)},
    )
    self.assertEqual(mixed.model_residue_id('A', 2), 4)
    self.assertEqual(mixed.model_residue_id('B', 20), 8)

    # Length mismatch, unknown chain ID, and duplicate residue IDs fail with ValueError.
    with self.assertRaises(ValueError):
      folding_input.Input(
          name='bad_len',
          rng_seeds=[1],
          chains=[folding_input.ProteinChain(id='A', sequence='AAA', ptms=[])],
          model_residue_numbering={'A': (1, 2)},
      )
    with self.assertRaises(ValueError):
      folding_input.Input(
          name='bad_res_len',
          rng_seeds=[1],
          chains=[folding_input.ProteinChain(id='A', sequence='AAA', ptms=[])],
          residue_numbering={'A': (10, 20)},
      )
    with self.assertRaisesRegex(ValueError, 'no chain'):
      folding_input.Input(
          name='unknown_chain',
          rng_seeds=[1],
          chains=[folding_input.ProteinChain(id='A', sequence='AAA', ptms=[])],
          model_residue_numbering={'Z': (1, 2, 3)},
      )
    with self.assertRaisesRegex(ValueError, 'no chain'):
      folding_input.Input(
          name='unknown_res_chain',
          rng_seeds=[1],
          chains=[folding_input.ProteinChain(id='A', sequence='AAA', ptms=[])],
          residue_numbering={'Z': (1, 2, 3)},
      )
    with self.assertRaisesRegex(ValueError, 'no chain'):
      folding_input.Input(
          name='unknown_both_chain',
          rng_seeds=[1],
          chains=[folding_input.ProteinChain(id='A', sequence='AAA', ptms=[])],
          residue_numbering={'Z': (10, 20, 30)},
          model_residue_numbering={'Z': (1, 2, 3)},
      )
    with self.assertRaisesRegex(ValueError, 'duplicate residue IDs'):
      folding_input.Input(
          name='dup_res_ids',
          rng_seeds=[1],
          chains=[folding_input.ProteinChain(id='A', sequence='AAA', ptms=[])],
          residue_numbering={'A': (10, 10, 20)},
      )

    # Non-mapping containers, non-sequence IDs, and non-integral/bool/float/unhashable
    # elements fail with ValueError (not TypeError or silent float truncation).
    for field in ('residue_numbering', 'model_residue_numbering'):
      for bad_mapping in ([('A', (1, 2, 3))], 123, 'A'):
        with self.assertRaisesRegex(ValueError, 'must be a mapping'):
          folding_input.Input(
              name='bad_mapping',
              rng_seeds=[1],
              chains=[folding_input.ProteinChain(id='A', sequence='AAA', ptms=[])],
              **{field: bad_mapping},
          )
      for bad_ids in (
          None,
          123,
          '123',
          b'123',
          bytearray(b'123'),
          memoryview(b'123'),
          {1, 2, 3},
          {'a': 1, 'b': 2, 'c': 3},
          (1.2, 1.8, 2.5),
          (False, True, 2),
          ('1', '2', '3'),
          ([1], [2], [3]),
          (1, None, 3),
      ):
        with self.assertRaisesRegex(ValueError, 'must be a sequence of ints'):
          folding_input.Input(
              name='bad_ids',
              rng_seeds=[1],
              chains=[folding_input.ProteinChain(id='A', sequence='AAA', ptms=[])],
              **{field: {'A': bad_ids}},
          )

    # NumPy integer scalars in a sequence are accepted and normalized to plain int.
    np_inp = folding_input.Input(
        name='np_int_ids',
        rng_seeds=[1],
        chains=[folding_input.ProteinChain(id='A', sequence='AAA', ptms=[])],
        residue_numbering={'A': (np.int64(10), np.int64(20), np.int64(30))},
        model_residue_numbering={'A': [np.int32(1), np.int32(2), np.int32(5)]},
    )
    self.assertEqual(np_inp.residue_numbering, {'A': (10, 20, 30)})
    self.assertTrue(all(type(x) is int for x in np_inp.residue_numbering['A']))
    self.assertEqual(np_inp.model_residue_numbering, {'A': (1, 2, 5)})
    self.assertTrue(all(type(x) is int for x in np_inp.model_residue_numbering['A']))
    self.assertEqual(np_inp.model_residue_id('A', 30), 5)

    # Duplicate model_residue_numbering IDs are rejected just like residue_numbering.
    with self.assertRaisesRegex(ValueError, 'duplicate residue IDs'):
      folding_input.Input(
          name='dup_model_res_ids',
          rng_seeds=[1],
          chains=[folding_input.ProteinChain(id='A', sequence='AAA', ptms=[])],
          model_residue_numbering={'A': (1, 1, 2)},
      )

    # np.timedelta64 is a numbers.Integral subclass in NumPy, yet fails int().
    for field in ('residue_numbering', 'model_residue_numbering'):
      for td in (np.timedelta64(1, 'D'), np.timedelta64(1)):
        with self.assertRaisesRegex(ValueError, 'must be a sequence of ints'):
          folding_input.Input(
              name='timedelta_res_id',
              rng_seeds=[1],
              chains=[folding_input.ProteinChain(id='A', sequence='AAA', ptms=[])],
              **{field: {'A': (td, 2, 3)}},
          )

    # Custom Mapping yielding an unhashable key raises ValueError, not TypeError.
    class _UnhashableKeyMap(Mapping):
      def __iter__(self):
        yield ['A']
      def __len__(self):
        return 1
      def __getitem__(self, key):
        return (1, 2, 3)

    for field in ('residue_numbering', 'model_residue_numbering'):
      with self.assertRaisesRegex(ValueError, 'no chain'):
        folding_input.Input(
            name='unhashable_key_map',
            rng_seeds=[1],
            chains=[folding_input.ProteinChain(id='A', sequence='AAA', ptms=[])],
            **{field: _UnhashableKeyMap()},
        )

  def test_from_mmcif_skips_unsupported_polymer_before_residue_numbering(self):
    ccd = chemical_components.Ccd()
    # DNA/RNA hybrid chains pass structure.from_mmcif(include_other=False) and are
    # skipped in Input.from_mmcif when strict_polymer_types=False.
    mmcif_str = """data_test_hybrid_poly
_entry.id test_hybrid_poly
loop_
_entity.id
_entity.type
1 polymer
2 polymer
loop_
_entity_poly.entity_id
_entity_poly.type
_entity_poly.pdbx_strand_id
1 'polypeptide(L)' A
2 'polydeoxyribonucleotide/polyribonucleotide hybrid' B
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
1 1 ALA
1 2 GLY
2 10 DA
2 20 A
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
B 2
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N  N  . ALA A 1 1 ? 0.0 0.0 0.0 1.0 10.0 1 A 1
ATOM 2 C  CA . ALA A 1 1 ? 1.5 0.0 0.0 1.0 10.0 1 A 1
ATOM 3 N  N  . GLY A 1 2 ? 3.0 0.0 0.0 1.0 10.0 2 A 1
ATOM 4 C  CA . GLY A 1 2 ? 4.5 0.0 0.0 1.0 10.0 2 A 1
ATOM 5 P  P  . DA  B 2 10 ? 10.0 0.0 0.0 1.0 10.0 10 B 1
ATOM 6 P  P  . A   B 2 20 ? 13.0 0.0 0.0 1.0 10.0 20 B 1
#
"""
    # With strict_polymer_types=False, chain B (DNA/RNA hybrid) is skipped and must not
    # pollute residue_numbering with an orphan chain key.
    inp = folding_input.Input.from_mmcif(mmcif_str, ccd, strict_polymer_types=False)
    self.assertEqual([c.id for c in inp.chains], ['A'])
    self.assertIsNone(inp.residue_numbering)

    # Even if the skipped unsupported polymer chain has duplicate residue IDs (via
    # _pdbx_poly_seq_scheme insertion codes), strict_polymer_types=False skips it cleanly.
    dup_skipped = mmcif_str.replace(
        'loop_\n_struct_asym.id',
        'loop_\n_pdbx_poly_seq_scheme.asym_id\n_pdbx_poly_seq_scheme.entity_id\n'
        '_pdbx_poly_seq_scheme.seq_id\n_pdbx_poly_seq_scheme.mon_id\n'
        '_pdbx_poly_seq_scheme.pdb_seq_num\n_pdbx_poly_seq_scheme.pdb_strand_id\n'
        '_pdbx_poly_seq_scheme.pdb_ins_code\n'
        'A 1 1 ALA 1 A ?\nA 1 2 GLY 2 A ?\n'
        'B 2 10 DA 10 B ?\nB 2 10 DA 10 B A\n'
        'loop_\n_struct_asym.id',
    ).replace(
        '2 20 A', '2 10 DA',
    ).replace(
        'A   B 2 20 ? 13.0 0.0 0.0 1.0 10.0 20 B 1',
        'DA  B 2 10 A 13.0 0.0 0.0 1.0 10.0 10 B 1',
    )
    inp_dup = folding_input.Input.from_mmcif(
        dup_skipped, ccd, strict_polymer_types=False
    )
    self.assertEqual([c.id for c in inp_dup.chains], ['A'])
    self.assertIsNone(inp_dup.residue_numbering)

    # With strict_polymer_types=True, the unsupported hybrid polymer raises before numbering
    # even when the skipped chain carries duplicate residue IDs.
    for strict_cif in (mmcif_str, dup_skipped):
      with self.assertRaisesRegex(ValueError, 'Unsupported polymer type'):
        folding_input.Input.from_mmcif(
            strict_cif, ccd, strict_polymer_types=True
        )

  def test_direct_constructor_bond_validation_and_frozen_numbering(self):
    chains = [
        folding_input.ProteinChain(id='A', sequence='AAA', ptms=[]),
        folding_input.Ligand(id='B', ccd_ids=['ATP']),
        folding_input.Ligand(id='S', smiles='CCO'),
    ]
    # Direct constructor rejects unknown chain IDs, out-of-range residue IDs,
    # SMILES ligand endpoints, and duplicate bonds.
    with self.assertRaisesRegex(ValueError, 'Invalid chain ID'):
      folding_input.Input(
          name='bad_chain',
          rng_seeds=[1],
          chains=chains,
          bonded_atom_pairs=[(('Z', 1, 'CA'), ('B', 1, 'C4'))],
      )
    for bad_res in (0, -1, 4):
      with self.assertRaisesRegex(ValueError, 'Invalid residue ID'):
        folding_input.Input(
            name='bad_res',
            rng_seeds=[1],
            chains=chains,
            bonded_atom_pairs=[(('A', bad_res, 'CA'), ('B', 1, 'C4'))],
        )
    with self.assertRaisesRegex(ValueError, 'unsupported SMILES ligand S'):
      folding_input.Input(
          name='smiles_bond',
          rng_seeds=[1],
          chains=chains,
          bonded_atom_pairs=[(('A', 1, 'CA'), ('S', 1, 'C1'))],
      )
    with self.assertRaisesRegex(ValueError, 'Bonds are not unique'):
      folding_input.Input(
          name='dup_bond',
          rng_seeds=[1],
          chains=chains,
          bonded_atom_pairs=[
              (('A', 1, 'CA'), ('B', 1, 'C4')),
              (('A', 1, 'CA'), ('B', 1, 'C4')),
          ],
      )

    # With explicit residue_numbering, bonds are validated against authored IDs.
    with self.assertRaisesRegex(ValueError, 'Invalid residue ID'):
      folding_input.Input(
          name='bad_authored_res',
          rng_seeds=[1],
          chains=chains,
          residue_numbering={'A': (10, 20, 30)},
          bonded_atom_pairs=[(('A', 1, 'CA'), ('B', 1, 'C4'))],
      )
    caller_res = {'A': [10, 20, 30]}
    caller_mod = {'A': [1, 2, 5]}
    inp = folding_input.Input(
        name='authored_ok',
        rng_seeds=[1],
        chains=chains,
        residue_numbering=caller_res,
        model_residue_numbering=caller_mod,
        bonded_atom_pairs=[(('A', 20, 'CA'), ('B', 1, 'C4'))],
        bonded_atom_types=['covale'],
        bonded_atom_orders=['SING'],
    )
    caller_res['A'].append(40)
    caller_res['B'] = [99]
    caller_mod['A'][0] = 999
    self.assertEqual(inp.residue_numbering, {'A': (10, 20, 30)})
    self.assertEqual({'A': (10, 20, 30)}, inp.residue_numbering)
    self.assertEqual(inp.model_residue_numbering, {'A': (1, 2, 5)})
    self.assertEqual(inp.model_residue_id('A', 20), 2)
    with self.assertRaises(TypeError):
      inp.residue_numbering['A'] = (1, 2, 3)  # type: ignore[index]
    with self.assertRaises(TypeError):
      inp.model_residue_numbering['A'] = (1, 2, 3)  # type: ignore[index]

    # Pickling, deepcopy, and dataclasses.replace work cleanly with frozen mappings.
    for clone in (
        pickle.loads(pickle.dumps(inp)),
        copy.deepcopy(inp),
        dataclasses.replace(inp, name='authored_ok'),
    ):
      self.assertEqual(clone, inp)
      self.assertEqual(clone.model_residue_id('A', 30), 5)
      with self.assertRaises(TypeError):
        clone.residue_numbering['A'] = (1, 2, 3)  # type: ignore[index]

    # UserString is rejected anywhere a non-string sequence is required.
    with self.assertRaisesRegex(ValueError, 'CCD codes must be a list of strings'):
      folding_input.Ligand(id='L', ccd_ids=UserString('ATP'))
    with self.assertRaisesRegex(ValueError, 'bonded_atom_pairs must be a sequence'):
      folding_input.Input(
          name='us_bonds',
          rng_seeds=[1],
          chains=chains,
          bonded_atom_pairs=UserString('ab'),  # type: ignore[arg-type]
      )
    with self.assertRaisesRegex(ValueError, 'Bond types must be a sequence'):
      folding_input.Input(
          name='us_types',
          rng_seeds=[1],
          chains=chains,
          bonded_atom_pairs=[(('A', 1, 'CA'), ('B', 1, 'C4'))],
          bonded_atom_types=UserString('covale'),  # type: ignore[arg-type]
      )
    with self.assertRaisesRegex(ValueError, 'Bond orders must be a sequence'):
      folding_input.Input(
          name='us_orders',
          rng_seeds=[1],
          chains=chains,
          bonded_atom_pairs=[(('A', 1, 'CA'), ('B', 1, 'C4'))],
          bonded_atom_orders=UserString('sing'),  # type: ignore[arg-type]
      )
    for field in ('residue_numbering', 'model_residue_numbering'):
      with self.assertRaisesRegex(ValueError, 'must be a sequence of ints'):
        folding_input.Input(
            name='us_num',
            rng_seeds=[1],
            chains=chains,
            **{field: {'A': UserString('123')}},
        )

    # Empty/whitespace bond atom names and self-bonds are rejected in both
    # direct Input(...) and Input.from_json(...), while reversed bond pairs
    # remain accepted (matching upstream from_json exact-pair uniqueness and
    # RF3 link-chemistry parity tests).
    for bad_name in ('', '   ', '\t\n'):
      with self.assertRaisesRegex(ValueError, 'must have 3 components'):
        folding_input.Input(
            name='blank_atom_name',
            rng_seeds=[1],
            chains=chains,
            bonded_atom_pairs=[(('A', 1, bad_name), ('B', 1, 'C4'))],
        )
      for bad_pair in (
          [['A', 1, bad_name], ['B', 1, 'C4']],
          [['A', 1, 'CA'], ['B', 1, bad_name]],
      ):
        with self.assertRaisesRegex(ValueError, 'must have 3 components'):
          folding_input.Input.from_json(
              json.dumps(self._minimal_job(bondedAtomPairs=[bad_pair]))
          )
    with self.assertRaisesRegex(ValueError, 'cannot connect an atom to itself'):
      folding_input.Input(
          name='self_bond',
          rng_seeds=[1],
          chains=chains,
          bonded_atom_pairs=[(('A', 1, 'CA'), ('A', 1, 'CA'))],
      )
    with self.assertRaisesRegex(ValueError, 'cannot connect an atom to itself'):
      folding_input.Input.from_json(
          json.dumps(
              self._minimal_job(
                  bondedAtomPairs=[[['A', 1, 'CA'], ['A', 1, 'CA']]]
              )
          )
      )
    rev_direct = folding_input.Input(
        name='rev_bond',
        rng_seeds=[1],
        chains=chains,
        bonded_atom_pairs=[
            (('A', 1, 'CA'), ('B', 1, 'C4')),
            (('B', 1, 'C4'), ('A', 1, 'CA')),
        ],
    )
    self.assertEqual(
        rev_direct.bonded_atom_pairs,
        ((('A', 1, 'CA'), ('B', 1, 'C4')), (('B', 1, 'C4'), ('A', 1, 'CA'))),
    )
    rev_json = folding_input.Input.from_json(
        json.dumps(
            self._minimal_job(
                bondedAtomPairs=[
                    [['A', 1, 'CA'], ['B', 1, 'C4']],
                    [['B', 1, 'C4'], ['A', 1, 'CA']],
                ]
            )
        )
    )
    self.assertEqual(
        rev_json.bonded_atom_pairs,
        ((('A', 1, 'CA'), ('B', 1, 'C4')), (('B', 1, 'C4'), ('A', 1, 'CA'))),
    )

    # _FrozenNumbering is tuple-backed and cannot be mutated, reassigned, or re-initialized.
    self.assertFalse(hasattr(inp.residue_numbering, '_data'))
    for attr in ('_items', '_sorted_keys', '_sorted_values', '_data'):
      with self.assertRaises(TypeError):
        setattr(inp.residue_numbering, attr, ())
      with self.assertRaises(TypeError):
        delattr(inp.residue_numbering, attr)
    with self.assertRaises(TypeError):
      inp.residue_numbering.__init__({'A': (1, 2, 3)})  # type: ignore[misc]
    self.assertEqual(inp.residue_numbering, {'A': (10, 20, 30)})
    self.assertEqual(repr(inp.residue_numbering), "{'A': (10, 20, 30)}")
    for proto in range(pickle.HIGHEST_PROTOCOL + 1):
      roundtripped = pickle.loads(pickle.dumps(inp.residue_numbering, protocol=proto))
      self.assertEqual(roundtripped, {'A': (10, 20, 30)})
      with self.assertRaises(TypeError):
        roundtripped._items = ()  # type: ignore[misc]
      with self.assertRaises(TypeError):
        roundtripped.__init__({'A': (1, 2, 3)})  # type: ignore[misc]

    # Sequence subclasses whose __len__ disagrees with iteration count are rejected.
    class _LyingSequence(Sequence):
      def __init__(self, fake_len: int, items: tuple[Any, ...]):
        self._fake_len = fake_len
        self._items = items

      def __len__(self) -> int:
        return self._fake_len

      def __getitem__(self, idx: int) -> Any:
        return self._items[idx]

      def __iter__(self):
        return iter(self._items)

    with self.assertRaisesRegex(ValueError, 'has 2 residue IDs, expected 3'):
      folding_input.Input(
          name='lying_res_numbering',
          rng_seeds=[1],
          chains=chains,
          residue_numbering={'A': _LyingSequence(3, (10, 20))},
      )
    with self.assertRaisesRegex(ValueError, 'has 4 residue IDs, expected 3'):
      folding_input.Input(
          name='lying_model_numbering',
          rng_seeds=[1],
          chains=chains,
          model_residue_numbering={'A': _LyingSequence(3, (1, 2, 3, 4))},
      )
    with self.assertRaisesRegex(ValueError, 'Bond types must match'):
      folding_input.Input(
          name='lying_bond_types',
          rng_seeds=[1],
          chains=chains,
          bonded_atom_pairs=[(('A', 1, 'CA'), ('B', 1, 'C4'))],
          bonded_atom_types=_LyingSequence(1, ('covale', 'covale')),
      )
    with self.assertRaisesRegex(ValueError, 'Bond orders must match'):
      folding_input.Input(
          name='lying_bond_orders',
          rng_seeds=[1],
          chains=chains,
          bonded_atom_pairs=[(('A', 1, 'CA'), ('B', 1, 'C4'))],
          bonded_atom_orders=_LyingSequence(1, ()),
      )
    with self.assertRaisesRegex(ValueError, 'bonded_atom_pairs length'):
      folding_input.Input(
          name='lying_outer_pairs',
          rng_seeds=[1],
          chains=chains,
          bonded_atom_pairs=_LyingSequence(2, ((('A', 1, 'CA'), ('B', 1, 'C4')),)),
      )
    with self.assertRaisesRegex(ValueError, 'must have 2 atoms'):
      folding_input.Input(
          name='lying_bond_short',
          rng_seeds=[1],
          chains=chains,
          bonded_atom_pairs=[_LyingSequence(2, (('A', 1, 'CA'),))],
      )
    with self.assertRaisesRegex(ValueError, 'must have 2 atoms'):
      folding_input.Input(
          name='lying_bond_long',
          rng_seeds=[1],
          chains=chains,
          bonded_atom_pairs=[
              _LyingSequence(2, (('A', 1, 'CA'), ('B', 1, 'C4'), ('A', 2, 'N')))
          ],
      )
    with self.assertRaisesRegex(ValueError, 'must have 3 components'):
      folding_input.Input(
          name='lying_atom_short',
          rng_seeds=[1],
          chains=chains,
          bonded_atom_pairs=[(_LyingSequence(3, ('A', 1)), ('B', 1, 'C4'))],
      )
    with self.assertRaisesRegex(ValueError, 'must have 3 components'):
      folding_input.Input(
          name='lying_atom_long',
          rng_seeds=[1],
          chains=chains,
          bonded_atom_pairs=[
              (_LyingSequence(3, ('A', 1, 'CA', 'EXTRA')), ('B', 1, 'C4'))
          ],
      )

    # _FrozenNumbering is tuple-backed (no mutable _data dict) and must not leak
    # any mutable state via reflected richcompare, |, or |=.
    leaked: list[Any] = []

    class _LeakProbe:
      def __eq__(self, other: object) -> bool:
        leaked.append(other)
        return False

      def __ne__(self, other: object) -> bool:
        leaked.append(other)
        return True

      def __gt__(self, other: object) -> bool:
        leaked.append(other)
        return False

      def __ror__(self, other: object) -> object:
        leaked.append(other)
        return {'leaked': other}

    probe = _LeakProbe()
    self.assertFalse(hasattr(inp.residue_numbering, '_data'))
    self.assertFalse(inp.residue_numbering == probe)
    self.assertTrue(inp.residue_numbering != probe)
    self.assertFalse(inp.residue_numbering < probe)
    merged = inp.residue_numbering | probe
    self.assertIsInstance(merged, dict)
    self.assertTrue(leaked)
    self.assertTrue(all(x is inp.residue_numbering for x in leaked))
    self.assertFalse(any(isinstance(x, dict) for x in leaked))
    with self.assertRaises(TypeError):
      inp.residue_numbering |= {'A': (1, 2, 3)}  # type: ignore[operator]
    self.assertEqual(inp.residue_numbering, {'A': (10, 20, 30)})

    # copy.copy, copy.deepcopy, and dataclasses.asdict work cleanly on _FrozenNumbering.
    copied_num = copy.copy(inp.residue_numbering)
    deepcopied_num = copy.deepcopy(inp.residue_numbering)
    self.assertEqual(copied_num, {'A': (10, 20, 30)})
    self.assertEqual(deepcopied_num, {'A': (10, 20, 30)})
    as_dict = dataclasses.asdict(inp)
    self.assertEqual(as_dict['residue_numbering'], {'A': (10, 20, 30)})

    # Byte containers are rejected as bond or numbering sequences.
    for bad_seq in (b'AB', bytearray(b'AB'), memoryview(b'AB'), UserString('AB')):
      with self.assertRaises(ValueError):
        folding_input.Input(
            name='bytes_pairs',
            rng_seeds=[1],
            chains=chains,
            bonded_atom_pairs=bad_seq,  # type: ignore[arg-type]
        )
      with self.assertRaises(ValueError):
        folding_input.Input(
            name='bytes_bond',
            rng_seeds=[1],
            chains=chains,
            bonded_atom_pairs=[bad_seq],  # type: ignore[list-item]
        )
      with self.assertRaises(ValueError):
        folding_input.Input(
            name='bytes_types',
            rng_seeds=[1],
            chains=chains,
            bonded_atom_pairs=[(('A', 1, 'CA'), ('B', 1, 'C4'))],
            bonded_atom_types=bad_seq,  # type: ignore[arg-type]
        )
      with self.assertRaises(ValueError):
        folding_input.Input(
            name='bytes_orders',
            rng_seeds=[1],
            chains=chains,
            bonded_atom_pairs=[(('A', 1, 'CA'), ('B', 1, 'C4'))],
            bonded_atom_orders=bad_seq,  # type: ignore[arg-type]
        )
    for bad_atom in (
        b'abc',
        bytearray(b'abc'),
        memoryview(b'abc'),
        UserString('abc'),
    ):
      with self.assertRaisesRegex(ValueError, 'must have 3 components'):
        folding_input.Input(
            name='bytes_atom',
            rng_seeds=[1],
            chains=chains,
            bonded_atom_pairs=[(bad_atom, ('B', 1, 'C4'))],  # type: ignore[list-item]
        )

    # Ligand rejects lying ccd_ids sequences and normalizes str subclasses to plain str.
    with self.assertRaisesRegex(ValueError, 'does not match'):
      folding_input.Ligand(id='L', ccd_ids=_LyingSequence(2, ('ATP',)))

    class _WeirdStr(str):
      def __eq__(self, other: object) -> bool:
        return super().__eq__(other)

      def __hash__(self) -> int:
        return super().__hash__()

    class _BoolIndex:
      def __index__(self) -> bool:
        return True

    numbers.Integral.register(_BoolIndex)

    class _DistinctStr(str):
      def __hash__(self) -> int:
        return id(self)

      def __eq__(self, other: object) -> bool:
        return self is other

    class _LyingMapping(Mapping):
      def __init__(self, declared_len: int, items: tuple[tuple[str, tuple[int, ...]], ...]):
        self._declared_len = declared_len
        self._items = items

      def __len__(self) -> int:
        return self._declared_len

      def __iter__(self):
        return (k for k, _ in self._items)

      def __getitem__(self, key: str) -> tuple[int, ...]:
        for k, v in self._items:
          if k == key:
            return v
        raise KeyError(key)

    class _EqAllUnhashable:
      __hash__ = None

      def __eq__(self, other: object) -> bool:
        return True

    class _BadHashEqAll:
      def __hash__(self) -> int:
        return hash('A') ^ 1

      def __eq__(self, other: object) -> bool:
        return True

    lig_ccd = folding_input.Ligand(id='L', ccd_ids=[_WeirdStr('ATP')])
    self.assertIs(type(lig_ccd.ccd_ids[0]), str)
    lig_smi = folding_input.Ligand(id='S', smiles=_WeirdStr('CCO'))
    self.assertIs(type(lig_smi.smiles), str)

    norm_inp = folding_input.Input(
        name='weird_str_norm',
        rng_seeds=[1],
        chains=chains,
        residue_numbering={_WeirdStr('A'): (10, 20, 30)},
        model_residue_numbering={_WeirdStr('A'): (1, 2, 3)},
        bonded_atom_pairs=[((_WeirdStr('A'), 10, _WeirdStr('CA')), (_WeirdStr('B'), 1, _WeirdStr('C4')))],
        bonded_atom_types=[_WeirdStr('covale')],
        bonded_atom_orders=[_WeirdStr('SING')],
    )
    self.assertIs(type(next(iter(norm_inp.residue_numbering))), str)
    self.assertIs(type(next(iter(norm_inp.model_residue_numbering))), str)
    a0, a1 = norm_inp.bonded_atom_pairs[0]
    self.assertIs(type(a0[0]), str)
    self.assertIs(type(a0[2]), str)
    self.assertIs(type(a1[0]), str)
    self.assertIs(type(a1[2]), str)
    self.assertIs(type(norm_inp.bonded_atom_types[0]), str)
    self.assertIs(type(norm_inp.bonded_atom_orders[0]), str)

    # Duplicate normalized str-subclass chain keys and lying Mappings are rejected.
    k1, k2 = _DistinctStr('A'), _DistinctStr('A')
    with self.assertRaisesRegex(ValueError, 'duplicate chain'):
      folding_input.Input(
          name='dup_norm_chain',
          rng_seeds=[1],
          chains=chains,
          residue_numbering={k1: (1, 2, 3), k2: (10, 20, 30)},
      )
    with self.assertRaisesRegex(ValueError, 'Duplicate normalized chain key'):
      folding_input._FrozenNumbering({k1: (1, 2, 3), k2: (10, 20, 30)})
    with self.assertRaisesRegex(ValueError, 'does not match'):
      folding_input.Input(
          name='lying_map',
          rng_seeds=[1],
          chains=chains,
          residue_numbering=_LyingMapping(2, (('A', (1, 2, 3)),)),
      )
    # _FrozenNumbering enforces hashability and hash agreement on non-str keys.
    with self.assertRaises(TypeError):
      _ = [] in norm_inp.residue_numbering
    with self.assertRaises(TypeError):
      _ = _EqAllUnhashable() in norm_inp.residue_numbering
    with self.assertRaises(TypeError):
      _ = norm_inp.residue_numbering[_EqAllUnhashable()]  # type: ignore[index]
    self.assertNotIn(_BadHashEqAll(), norm_inp.residue_numbering)
    # Huge sequence rejected by declared_len before materialization.
    with self.assertRaisesRegex(ValueError, 'has 1000000000 residue IDs, expected 3'):
      folding_input.Input(
          name='huge_range',
          rng_seeds=[1],
          chains=chains,
          residue_numbering={'A': range(10**9)},
      )

    with self.assertRaisesRegex(ValueError, 'must be a sequence of ints'):
      folding_input.Input(
          name='bool_index_num',
          rng_seeds=[1],
          chains=chains,
          residue_numbering={'A': (_BoolIndex(), 2, 3)},  # type: ignore[dict-item]
      )
    with self.assertRaisesRegex(ValueError, 'must have 3 components'):
      folding_input.Input(
          name='bool_index_bond',
          rng_seeds=[1],
          chains=chains,
          bonded_atom_pairs=[(('A', _BoolIndex(), 'CA'), ('B', 1, 'C4'))],  # type: ignore[list-item]
      )

  def test_from_mmcif_deduplicates_struct_conn_and_preserves_numbering(self):
    ccd = chemical_components.Ccd()
    # Non-contiguous polymer numbering (10, 20) + branched glycan + duplicate & reversed _struct_conn.
    mmcif_str = """data_test_lig_num_dedup
_entry.id test_lig_num_dedup
loop_
_entity.id
_entity.type
1 polymer
2 branched
loop_
_entity_poly.entity_id
_entity_poly.type
_entity_poly.pdbx_strand_id
1 'polypeptide(L)' A
loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
1 10 ALA
1 20 CYS
loop_
_pdbx_entity_branch.entity_id
_pdbx_entity_branch.type
2 oligosaccharide
loop_
_pdbx_entity_branch_list.entity_id
_pdbx_entity_branch_list.num
_pdbx_entity_branch_list.comp_id
2 1 NAG
2 2 NAG
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
B 2
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
ATOM 1 C CA . ALA A 1 10 ? 0.0 0.0 0.0 1.0 10.0 10 ALA A CA 1
ATOM 2 S SG . CYS A 1 20 ? 1.5 0.0 0.0 1.0 10.0 20 CYS A SG 1
HETATM 3 C C1 . NAG B 2 1 ? 3.0 0.0 0.0 1.0 10.0 1 NAG B C1 1
HETATM 4 O O4 . NAG B 2 1 ? 4.0 0.0 0.0 1.0 10.0 1 NAG B O4 1
HETATM 5 C C1 . NAG B 2 2 ? 5.2 0.0 0.0 1.0 10.0 2 NAG B C1 1
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_label_comp_id
_struct_conn.ptnr1_label_seq_id
_struct_conn.ptnr1_label_atom_id
_struct_conn.ptnr1_symmetry
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_label_comp_id
_struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_label_atom_id
_struct_conn.ptnr2_symmetry
covale1 covale A CYS 20 SG 1_555 B NAG 1 C1 1_555
covale2 covale B NAG 1 C1 1_555 A CYS 20 SG 1_555
covale3 covale B NAG 1 O4 1_555 B NAG 2 C1 1_555
covale4 covale B NAG 1 O4 1_555 B NAG 2 C1 1_555
"""
    inp = folding_input.Input.from_mmcif(mmcif_str, ccd)
    self.assertEqual(inp.residue_numbering, {'A': (10, 20)})
    self.assertEqual(
        inp.bonded_atom_pairs,
        (
            (('A', 20, 'SG'), ('B', 1, 'C1')),
            (('B', 1, 'O4'), ('B', 2, 'C1')),
        ),
    )
    struc = inp.to_structure(ccd=ccd)
    self.assertLen(list(struc.iter_bonds()), 2)

  def test_plain_int_spoof_subclasses_and_noncontiguous_branched_ligand(self):
    # _to_plain_int uses int.__index__ and np.generic.item so int/np.integer subclasses
    # overriding __int__/__index__/item cannot spoof values or crash with TypeError,
    # spoofed __class__ mocks fail with ValueError, and _FrozenNumbering normalizes values.
    class _SpoofInt(int):
      def __int__(self):
        return 999

      def __index__(self):
        return 888

    class _BadInt(int):
      def __int__(self):
        raise TypeError('boom')

      def __index__(self):
        raise TypeError('boom')

    class _SpoofNpInt(np.int64):
      def __index__(self):
        return 999

      def item(self):
        return 888

    class _SpoofStrClass:
      @property
      def __class__(self):
        return str

    class _SpoofIntClass:
      @property
      def __class__(self):
        return int

    class _DistinctChainId(str):
      def __hash__(self):
        return id(self)

      def __eq__(self, other):
        return self is other

    class _NoStrSeq(Sequence):
      def __init__(self, items):
        self._items = items

      def __len__(self):
        return len(self._items)

      def __getitem__(self, idx):
        return self._items[idx]

      def __str__(self):
        raise AssertionError('diagnostic __str__ must not run on valid bond')

    class _InfiniteLyingSeq(Sequence):
      def __init__(self, declared: int = 2):
        self._declared = declared
        self.yielded = 0

      def __len__(self):
        return self._declared

      def __getitem__(self, idx):
        return idx + 1

      def __iter__(self):
        while True:
          self.yielded += 1
          yield 1

    class _CustomIntegral(numbers.Integral):
      def __init__(self, v):
        self._v = v

      def __index__(self):
        return self._v

      def __int__(self):
        return int(self._v)

      __add__ = __radd__ = __neg__ = __pos__ = __abs__ = __mul__ = __rmul__ = (
          __truediv__
      ) = __rtruediv__ = __pow__ = __rpow__ = __floordiv__ = __rfloordiv__ = (
          __mod__
      ) = __rmod__ = __lt__ = __le__ = __eq__ = __lshift__ = __rlshift__ = (
          __rshift__
      ) = __rrshift__ = __and__ = __rand__ = __xor__ = __rxor__ = __or__ = (
          __ror__
      ) = __invert__ = __trunc__ = __floor__ = __ceil__ = __round__ = (
          lambda self, *args: NotImplemented
      )

    self.assertEqual(folding_input._to_plain_int(_SpoofInt(7)), 7)
    self.assertIs(type(folding_input._to_plain_int(_SpoofInt(7))), int)
    self.assertEqual(folding_input._to_plain_int(_BadInt(5)), 5)
    self.assertIs(type(folding_input._to_plain_int(_BadInt(5))), int)
    self.assertEqual(folding_input._to_plain_int(_SpoofNpInt(6)), 6)
    self.assertIs(type(folding_input._to_plain_int(_SpoofNpInt(6))), int)
    self.assertIsNone(folding_input._to_plain_str(_SpoofStrClass()))
    self.assertIsNone(folding_input._to_plain_int(_SpoofIntClass()))
    self.assertIsNone(
        folding_input._to_plain_int(_CustomIntegral(_SpoofIntClass()))
    )
    self.assertEqual(
        folding_input._to_plain_int(_CustomIntegral(_SpoofInt(12))), 12
    )
    self.assertIs(
        type(folding_input._to_plain_int(_CustomIntegral(_SpoofInt(12)))), int
    )
    self.assertEqual(
        folding_input._to_plain_int(_CustomIntegral(_BadInt(13))), 13
    )

    fn = folding_input._FrozenNumbering({'A': [_SpoofInt(10), _BadInt(20)]})
    self.assertEqual(fn['A'], (10, 20))
    self.assertTrue(all(type(x) is int for x in fn['A']))
    with self.assertRaisesRegex(ValueError, 'must be a mapping'):
      folding_input._FrozenNumbering([('A', (1, 2))])  # type: ignore[arg-type]
    with self.assertRaisesRegex(ValueError, 'must be a sequence of ints'):
      folding_input._FrozenNumbering({'A': [True, 2]})
    with self.assertRaisesRegex(ValueError, 'must be a sequence of ints'):
      folding_input._FrozenNumbering({'A': '12'})
    inf_seq = _InfiniteLyingSeq(2)
    with self.assertRaisesRegex(ValueError, 'does not match'):
      folding_input._FrozenNumbering({'A': inf_seq})
    self.assertEqual(inf_seq.yielded, 3)

    # Chain ID str subclasses are normalized for duplicate detection and lookup,
    # and valid bonds do not eagerly invoke __str__ for diagnostic messages.
    with self.assertRaisesRegex(ValueError, 'duplicate IDs'):
      folding_input.Input(
          name='dup_chain_subclass',
          rng_seeds=[1],
          chains=[
              folding_input.Ligand(id=_DistinctChainId('A'), ccd_ids=['NAG']),
              folding_input.Ligand(id='A', ccd_ids=['NAG']),
          ],
      )
    inp_sub_id = folding_input.Input(
        name='chain_subclass_and_lazy_diag',
        rng_seeds=[1],
        chains=[
            folding_input.Ligand(
                id=_DistinctChainId('B'), ccd_ids=['NAG', 'NAG']
            )
        ],
        residue_numbering={'B': (_SpoofNpInt(5), _SpoofInt(9))},
        bonded_atom_pairs=[
            _NoStrSeq((
                _NoStrSeq(('B', _SpoofNpInt(5), 'O4')),
                _NoStrSeq(('B', _SpoofInt(9), 'C1')),
            ))
        ],
    )
    self.assertEqual(inp_sub_id.residue_numbering, {'B': (5, 9)})
    self.assertEqual(
        inp_sub_id.bonded_atom_pairs, ((('B', 5, 'O4'), ('B', 9, 'C1')),)
    )
    with self.assertRaisesRegex(ValueError, 'must have 3 components'):
      folding_input.Input(
          name='spoof_class_bond',
          rng_seeds=[1],
          chains=[folding_input.Ligand(id='B', ccd_ids=['NAG', 'NAG'])],
          bonded_atom_pairs=[
              ((_SpoofStrClass(), 1, 'O4'), ('B', 2, 'C1'))  # type: ignore[list-item]
          ],
      )
    with self.assertRaisesRegex(ValueError, 'must have 3 components'):
      folding_input.Input(
          name='spoof_int_class_bond',
          rng_seeds=[1],
          chains=[folding_input.Ligand(id='B', ccd_ids=['NAG', 'NAG'])],
          bonded_atom_pairs=[
              (('B', _SpoofIntClass(), 'O4'), ('B', 2, 'C1'))  # type: ignore[list-item]
          ],
      )

    # Explicit non-contiguous branched ligand numbering (5, 9) round-trips through
    # to_structure() and remaps to 1-based positions in to_json().
    ccd = chemical_components.Ccd()
    inp_noncontig = folding_input.Input(
        name='noncontig_branch',
        chains=[folding_input.Ligand(id='B', ccd_ids=['NAG', 'NAG'])],
        rng_seeds=[1],
        residue_numbering={'B': (_SpoofInt(5), _BadInt(9))},
        bonded_atom_pairs=[(('B', _SpoofInt(5), 'O4'), ('B', _BadInt(9), 'C1'))],
    )
    self.assertEqual(inp_noncontig.residue_numbering, {'B': (5, 9)})
    self.assertEqual(
        inp_noncontig.bonded_atom_pairs, ((('B', 5, 'O4'), ('B', 9, 'C1')),)
    )
    struc_nc = inp_noncontig.to_structure(ccd=ccd)
    self.assertEqual(list(struc_nc.residues_table.id), [5, 9])
    nc_bonds = list(struc_nc.iter_bonds())
    self.assertLen(nc_bonds, 1)
    self.assertEqual(int(nc_bonds[0][0]['res_id']), 5)
    self.assertEqual(int(nc_bonds[0][1]['res_id']), 9)
    nc_json = json.loads(inp_noncontig.to_json())
    self.assertEqual(
        nc_json['bondedAtomPairs'], [[['B', 1, 'O4'], ['B', 2, 'C1']]]
    )

    # Branched mmCIF parsed via from_mmcif preserves struct_conn bond through to_structure().
    mmcif_branched = """data_test_noncontig_branch
_entry.id test_noncontig_branch
loop_
_entity.id
_entity.type
1 branched
loop_
_pdbx_entity_branch.entity_id
_pdbx_entity_branch.type
1 oligosaccharide
loop_
_pdbx_entity_branch_list.entity_id
_pdbx_entity_branch_list.num
_pdbx_entity_branch_list.comp_id
1 5 NAG
1 9 NAG
loop_
_struct_asym.id
_struct_asym.entity_id
B 1
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
HETATM 1 C C1 . NAG B 1 5 ? 0.0 0.0 0.0 1.0 0.0 5 B 1
HETATM 2 O O4 . NAG B 1 5 ? 1.4 0.0 0.0 1.0 0.0 5 B 1
HETATM 3 C C1 . NAG B 1 9 ? 2.8 0.0 0.0 1.0 0.0 9 B 1
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_label_comp_id
_struct_conn.ptnr1_label_seq_id
_struct_conn.ptnr1_label_atom_id
_struct_conn.ptnr1_symmetry
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_label_comp_id
_struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_label_atom_id
_struct_conn.ptnr2_symmetry
covale1 covale B NAG 5 O4 1_555 B NAG 9 C1 1_555
"""
    inp_b = folding_input.Input.from_mmcif(mmcif_branched, ccd)
    self.assertIsNone(inp_b.residue_numbering)
    self.assertEqual(
        inp_b.bonded_atom_pairs, ((('B', 1, 'O4'), ('B', 2, 'C1')),)
    )
    struc_b = inp_b.to_structure(ccd=ccd)
    self.assertLen(list(struc_b.iter_bonds()), 1)

  def test_chain_id_and_cyclic_chains_normalization(self):
    ccd = chemical_components.Ccd()

    class _BadHashStr(str):
      def __hash__(self):
        return 7777

      def __eq__(self, other):
        return False

      def __str__(self):
        return 'CORRUPTED'

    p = folding_input.ProteinChain(id=_BadHashStr('A'), sequence='AC', ptms=[])
    r = folding_input.RnaChain(id=_BadHashStr('B'), sequence='AU', modifications=[])
    d = folding_input.DnaChain(id=_BadHashStr('C'), sequence='AT', modifications=[])
    lig = folding_input.Ligand(id=_BadHashStr('D'), ccd_ids=['NAG'])
    for ch, expected_id in ((p, 'A'), (r, 'B'), (d, 'C'), (lig, 'D')):
      self.assertIs(type(ch.id), str)
      self.assertEqual(ch.id, expected_id)

    inp = folding_input.Input(
        name='v13_norm',
        chains=[p, r, d, lig],
        rng_seeds=[1],
        cyclic_chains=[_BadHashStr('A'), _BadHashStr('B')],
        residue_numbering={'A': (-(1 << 31), (1 << 31) - 1)},
        model_residue_numbering={'A': (1, 2)},
        bonded_atom_pairs=((('A', (1 << 31) - 1, 'SG'), ('D', 1, 'C1')),),
    )
    self.assertEqual(inp.cyclic_chains, ('A', 'B'))
    self.assertTrue(all(type(cid) is str for cid in inp.cyclic_chains))
    struc = inp.to_structure(ccd=ccd)
    self.assertEqual(
        tuple(int(x) for x in struc.residues_table.id[:2]),
        (-(1 << 31), (1 << 31) - 1),
    )
    roundtripped = folding_input.Input.from_json(inp.to_json())
    self.assertEqual(roundtripped.cyclic_chains, ('A', 'B'))

    # Sets and frozensets are accepted for cyclic_chains and ordered canonically.
    inp_set = folding_input.Input(
        name='cyclic_set',
        chains=[p, r],
        rng_seeds=[1],
        cyclic_chains=frozenset({_BadHashStr('B'), _BadHashStr('A')}),
    )
    self.assertEqual(inp_set.cyclic_chains, ('A', 'B'))
    self.assertTrue(all(type(cid) is str for cid in inp_set.cyclic_chains))

  def test_int32_bounds_and_integral_index_protocol(self):
    # Out-of-range int32 residue IDs rejected for residue_numbering,
    # model_residue_numbering, and _FrozenNumbering.
    for bad_id in (-(1 << 31) - 1, 1 << 31, 10**20):
      for field in ('residue_numbering', 'model_residue_numbering'):
        with self.assertRaisesRegex(ValueError, 'int32'):
          folding_input.Input(
              name='bad_int32',
              chains=[folding_input.ProteinChain(id='A', sequence='AC', ptms=[])],
              rng_seeds=[1],
              **{field: {'A': (1, bad_id)}},
          )
      with self.assertRaisesRegex(ValueError, 'int32'):
        folding_input._FrozenNumbering({'A': (1, bad_id)})

    # numbers.Integral descriptor protocol for __index__: classmethod & callable accepted;
    # staticmethod expecting an arg and bool-returning __index__ rejected cleanly.
    class _BaseCustomIntegral(numbers.Integral):
      def __int__(self): return 0
      def __abs__(self): return 0
      def __add__(self, other): return NotImplemented
      def __and__(self, other): return NotImplemented
      def __ceil__(self): return 0
      def __eq__(self, other): return False
      def __floor__(self): return 0
      def __floordiv__(self, other): return NotImplemented
      def __int__(self): return 0
      def __invert__(self): return 0
      def __le__(self, other): return False
      def __lshift__(self, other): return NotImplemented
      def __lt__(self, other): return False
      def __mod__(self, other): return NotImplemented
      def __mul__(self, other): return NotImplemented
      def __neg__(self): return 0
      def __or__(self, other): return NotImplemented
      def __pos__(self): return 0
      def __pow__(self, exponent, modulus=None): return NotImplemented
      def __radd__(self, other): return NotImplemented
      def __rand__(self, other): return NotImplemented
      def __rfloordiv__(self, other): return NotImplemented
      def __rlshift__(self, other): return NotImplemented
      def __rmod__(self, other): return NotImplemented
      def __rmul__(self, other): return NotImplemented
      def __ror__(self, other): return NotImplemented
      def __round__(self, ndigits=None): return 0
      def __rpow__(self, base): return NotImplemented
      def __rrshift__(self, other): return NotImplemented
      def __rshift__(self, other): return NotImplemented
      def __rtruediv__(self, other): return NotImplemented
      def __rxor__(self, other): return NotImplemented
      def __truediv__(self, other): return NotImplemented
      def __trunc__(self): return 0
      def __xor__(self, other): return NotImplemented

    class _ClassmethodIndex(_BaseCustomIntegral):
      @classmethod
      def __index__(cls):
        return 7

    class _CallableIndexObj:
      def __call__(self):
        return 9

    class _NonDescriptorIndex(_BaseCustomIntegral):
      __index__ = _CallableIndexObj()

    class _StaticmethodIndex(_BaseCustomIntegral):
      @staticmethod
      def __index__(self_arg):
        return 11

    class _BoolReturningIndex(_BaseCustomIntegral):
      def __int__(self):
        return 1

      def __index__(self):
        return True

    fn_ok = folding_input._FrozenNumbering(
        {'A': (_ClassmethodIndex(), _NonDescriptorIndex())}
    )
    self.assertEqual(fn_ok['A'], (7, 9))
    self.assertTrue(all(type(x) is int for x in fn_ok['A']))

    for bad_int in (_StaticmethodIndex(), _BoolReturningIndex()):
      with self.assertRaises(ValueError):
        folding_input._FrozenNumbering({'A': (1, bad_int)})

    class _VirtualIntegral:
      pass

    numbers.Integral.register(_VirtualIntegral)
    with self.assertRaises(ValueError):
      folding_input._FrozenNumbering({'A': (1, _VirtualIntegral())})

  def test_bounded_containers_spoofed_classes_and_virtual_abcs(self):
    # OverflowError / sys.maxsize / huge declared lengths rejected in O(1).
    for huge in (range(1 << 100), range(sys.maxsize)):
      with self.assertRaises(ValueError):
        folding_input.Input(
            name='huge_range',
            chains=[folding_input.ProteinChain(id='A', sequence='AC', ptms=[])],
            rng_seeds=[1],
            residue_numbering={'A': huge},
        )
      with self.assertRaises(ValueError):
        folding_input.Ligand(id='L', ccd_ids=huge)  # type: ignore[arg-type]

    # Incremental O(1) validation on large ranges with invalid element 0.
    with self.assertRaisesRegex(ValueError, 'non-empty strings'):
      folding_input.Ligand(id='L', ccd_ids=range(10**9))  # type: ignore[arg-type]
    with self.assertRaisesRegex(ValueError, 'must have 2 atoms'):
      folding_input.Input(
          name='huge_bonds',
          chains=[folding_input.ProteinChain(id='A', sequence='AC', ptms=[])],
          rng_seeds=[1],
          bonded_atom_pairs=range(10**9),  # type: ignore[arg-type]
      )
    with self.assertRaisesRegex(ValueError, 'must be a string'):
      folding_input.Input(
          name='huge_cyclic',
          chains=[folding_input.ProteinChain(id='A', sequence='AC', ptms=[])],
          rng_seeds=[1],
          cyclic_chains=range(10**9),  # type: ignore[arg-type]
      )

    class _HugeLenMapping(Mapping):
      def __init__(self, declared):
        self._declared = declared
        self.iter_called = False

      def __getitem__(self, key):
        raise KeyError(key)

      def __iter__(self):
        self.iter_called = True
        return iter(())

      def __len__(self):
        return self._declared

    for declared in (1 << 100, sys.maxsize):
      with self.assertRaises(ValueError):
        folding_input.Input(
            name='huge_map',
            chains=[folding_input.ProteinChain(id='A', sequence='AC', ptms=[])],
            rng_seeds=[1],
            residue_numbering=_HugeLenMapping(declared),
        )
      with self.assertRaises(ValueError):
        folding_input._FrozenNumbering(_HugeLenMapping(declared))

    # Pre-materialization check rejects mappings claiming more chains than exist without iterating.
    too_many_chains = _HugeLenMapping(10**9)
    with self.assertRaisesRegex(ValueError, 'at most 1 chains'):
      folding_input.Input(
          name='too_many_chains_map',
          chains=[folding_input.ProteinChain(id='A', sequence='AC', ptms=[])],
          rng_seeds=[1],
          residue_numbering=too_many_chains,
      )
    self.assertFalse(too_many_chains.iter_called)

    # Spoofed __class__, mappings, scalars, and virtual ABCs without protocol methods.
    class _SpoofList:
      @property
      def __class__(self):
        return list

    class _SpoofDict:
      @property
      def __class__(self):
        return dict

    class _SpoofStr:
      @property
      def __class__(self):
        return str

    class _VirtualMapping:
      pass

    Mapping.register(_VirtualMapping)

    class _VirtualSeq:
      pass

    Sequence.register(_VirtualSeq)

    with self.assertRaises(ValueError):
      folding_input.Ligand(id='L', ccd_ids=_SpoofList())  # type: ignore[arg-type]
    with self.assertRaises(ValueError):
      folding_input.Ligand(id='L', ccd_ids=_VirtualSeq())  # type: ignore[arg-type]
    with self.assertRaises(ValueError):
      folding_input.Ligand.from_dict({'ligand': {'id': 'L', 'ccdCodes': _SpoofList()}})
    for bad_map in (_SpoofDict(), _VirtualMapping()):
      with self.assertRaises(ValueError):
        folding_input.Input(
            name='bad_map',
            chains=[folding_input.ProteinChain(id='A', sequence='AC', ptms=[])],
            rng_seeds=[1],
            residue_numbering=bad_map,  # type: ignore[arg-type]
        )
      with self.assertRaises(ValueError):
        folding_input._FrozenNumbering(bad_map)  # type: ignore[arg-type]

    for bad_cyclic in (
        [_SpoofStr()],
        {'A': True},
        123,
        _SpoofList(),
        _VirtualSeq(),
        itertools.repeat('A'),
    ):
      with self.assertRaises(ValueError):
        folding_input.Input(
            name='bad_cyclic',
            chains=[folding_input.ProteinChain(id='A', sequence='AC', ptms=[])],
            rng_seeds=[1],
            cyclic_chains=bad_cyclic,  # type: ignore[arg-type]
        )

    with self.assertRaises(ValueError):
      folding_input.Input(
          name='spoof_bonds',
          chains=[folding_input.ProteinChain(id='A', sequence='AC', ptms=[])],
          rng_seeds=[1],
          bonded_atom_pairs=_SpoofList(),  # type: ignore[arg-type]
      )

    # Lying mapping yielding unbounded entries is bounded by declared length + 1.
    map_iter_count = 0

    class _InfiniteLyingMap(Mapping):
      def __getitem__(self, key):
        return (1, 2)

      def __iter__(self):
        nonlocal map_iter_count
        while True:
          map_iter_count += 1
          yield 'A'

      def __len__(self):
        return 1

    with self.assertRaisesRegex(ValueError, 'mapping length 1 does not match 2'):
      folding_input.Input(
          name='inf_map',
          chains=[folding_input.ProteinChain(id='A', sequence='AC', ptms=[])],
          rng_seeds=[1],
          residue_numbering=_InfiniteLyingMap(),
      )
    self.assertLessEqual(map_iter_count, 3)

    cyclic_iter_count = 0

    class _InfiniteLyingSeq(Sequence):
      def __getitem__(self, idx):
        return 'A'

      def __iter__(self):
        nonlocal cyclic_iter_count
        while True:
          cyclic_iter_count += 1
          yield 'A'

      def __len__(self):
        return 1

    with self.assertRaisesRegex(ValueError, 'Sequence length 1 does not match 2'):
      folding_input.Input(
          name='inf_cyclic',
          chains=[folding_input.ProteinChain(id='A', sequence='AC', ptms=[])],
          rng_seeds=[1],
          cyclic_chains=_InfiniteLyingSeq(),
      )
    self.assertLessEqual(cyclic_iter_count, 3)

  def test_ligand_valid_ccd_ids_does_not_call_str_or_repr(self):
    class _NoReprSeq(Sequence):
      def __init__(self, items):
        self._items = items

      def __getitem__(self, idx):
        return self._items[idx]

      def __len__(self):
        return len(self._items)

      def __str__(self):
        raise AssertionError('unexpected __str__ on valid ccd_ids')

      def __repr__(self):
        raise AssertionError('unexpected __repr__ on valid ccd_ids')

    lig_lazy = folding_input.Ligand(id='L', ccd_ids=_NoReprSeq(['ATP']))
    self.assertEqual(lig_lazy.ccd_ids, ('ATP',))


if __name__ == '__main__':
  absltest.main()
