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

"""Model input dataclass."""

import bisect
from collections import UserString
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence, Set as AbstractSet
import dataclasses
import gzip
import itertools
import json
import logging
import lzma
import math
from numbers import Integral
import random
import re
import string
import sys
from typing import Any, BinaryIO, Final, Self, TypeAlias, cast

from alphafold3 import structure
from alphafold3.common import crosslinks as crosslinks_lib
from alphafold3.constants import chemical_components
from alphafold3.constants import mmcif_names
from alphafold3.constants import residue_names
from alphafold3.cpp import cif_dict
from alphafold3.structure import mmcif as mmcif_lib
from etils import epath
import numpy as np
import rdkit.Chem as rd_chem
import zstandard as zstd

BondAtomId: TypeAlias = tuple[str, int, str]


def is_implicit_peptide_bond(
    left: BondAtomId, right: BondAtomId, *, single: bool, standard: bool
) -> bool:
  """Recognize a standard peptide using sequence positions, not authored IDs."""
  left, right = sorted((left, right), key=lambda atom: atom[1])
  return (single and standard and left[0] == right[0]
          and right[1] == left[1] + 1 and (left[2], right[2]) == ('C', 'N'))


# A constraint endpoint: (chain_id, res_id) for a residue, (chain_id, res_id, atom_name) for one atom. 1-based res_id,
# written in the JSON as ["A", 12] or ["L", 1, "C3"], as bondedAtomPairs writes atoms.
ConstraintToken: TypeAlias = tuple[str, int] | tuple[str, int, str]


def _constraint_token(raw, where):
  if (not isinstance(raw, (list, tuple)) or len(raw) not in (2, 3) or not isinstance(raw[0], str)
      or not isinstance(raw[1], int) or isinstance(raw[1], bool) or (len(raw) == 3 and not isinstance(raw[2], str))):
    raise ValueError(f'{where}: a constraint token is [chain_id, res_id] or [chain_id, res_id, atom_name], got {raw!r}')
  if raw[1] < 1:
    raise ValueError(f'{where}: res_id is 1-based, got {raw!r}')
  return tuple(raw)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class PocketConstraint:
  """The binder chain is to sit within max_distance (Angstrom) of every listed pocket residue.

  Honoured by the models trained with pocket conditioning (boltz2, chai1); a model that is not refuses the input.
  """
  binder: str
  contacts: tuple[ConstraintToken, ...]
  max_distance: float
  force: bool = False

  def to_dict(self):
    return {'pocket': {'binder': self.binder, 'contacts': [list(t) for t in self.contacts],
                       'maxDistance': self.max_distance, **({'force': True} if self.force else {})}}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ContactConstraint:
  """Two tokens (a residue, or one atom) are to lie within max_distance (Angstrom) of each other.

  Honoured by the models trained with contact conditioning (boltz2, chai1, bioemu2); others refuse the input.
  """
  token1: ConstraintToken
  token2: ConstraintToken
  max_distance: float
  force: bool = False

  def to_dict(self):
    return {'contact': {'token1': list(self.token1), 'token2': list(self.token2),
                        'maxDistance': self.max_distance, **({'force': True} if self.force else {})}}


def _parse_constraint(raw, i):
  where = f'constraints[{i}]'
  if not isinstance(raw, dict) or len(raw) != 1 or next(iter(raw)) not in ('pocket', 'contact'):
    raise ValueError(f'{where}: expected {{"pocket": {{...}}}} or {{"contact": {{...}}}}, got {raw!r}')
  kind, body = next(iter(raw.items()))
  allowed = {'pocket': {'binder', 'contacts', 'maxDistance', 'force'},
             'contact': {'token1', 'token2', 'maxDistance', 'force'}}[kind]
  _validate_keys(body.keys(), allowed)
  if 'maxDistance' not in body:
    raise ValueError(f'{where}: {kind} needs maxDistance (Angstrom)')
  d = body['maxDistance']
  if (isinstance(d, bool) or not isinstance(d, (int, float))
      or not math.isfinite(d) or not 0 < float(d) <= 3.4028234663852886e38):
    raise ValueError(
        f'{where}: maxDistance must be a finite positive float32 number of Angstrom, got {d!r}'
    )
  force = body.get('force', False)
  if not isinstance(force, bool):
    raise ValueError(f'{where}: force must be true or false, got {force!r}')
  if kind == 'pocket':
    if not isinstance(body.get('binder'), str):
      raise ValueError(f'{where}: pocket needs a binder chain id')
    contacts = body.get('contacts') or []
    if not contacts:
      raise ValueError(f'{where}: pocket needs at least one contact residue')
    return PocketConstraint(binder=body['binder'], max_distance=float(d), force=force,
                            contacts=tuple(_constraint_token(t, where) for t in contacts))
  if 'token1' not in body or 'token2' not in body:
    raise ValueError(f'{where}: contact needs token1 and token2')
  return ContactConstraint(token1=_constraint_token(body['token1'], where),
                           token2=_constraint_token(body['token2'], where), max_distance=float(d), force=force)

JSON_DIALECT: Final[str] = 'alphafold3'
JSON_VERSIONS: Final[tuple[int, ...]] = (1, 2, 3, 4)
JSON_VERSION: Final[int] = JSON_VERSIONS[-1]

ALPHAFOLDSERVER_JSON_DIALECT: Final[str] = 'alphafoldserver'
ALPHAFOLDSERVER_JSON_VERSION: Final[int] = 1


def _validate_keys(actual: Collection[str], expected: Collection[str]):
  """Validates that the JSON doesn't contain any extra unwanted keys."""
  if bad_keys := set(actual) - set(expected):
    raise ValueError(f'Unexpected JSON keys in: {", ".join(sorted(bad_keys))}')


def _read_file(
    *,
    path: epath.PathLike,
    json_path: epath.PathLike | None,
) -> str:
  """Reads a maybe compressed (gzip, xz, zstd) file from the given path.

  Args:
    path: The path to the file to read. This can be either absolute path, or a
      path relative to the JSON file.
    json_path: The path to the JSON file. If None, the path must be absolute.

  Returns:
    The contents of the file.
  """
  path = epath.Path(path)
  if not path.is_absolute():
    if json_path is None:
      raise ValueError('json_path must be specified if path is not absolute.')
    path = (epath.Path(json_path).parent / path).resolve()

  with path.open('rb') as f:
    first_six_bytes = f.read(6)
    f.seek(0)

    # Detect the compression type using the magic number in the header.
    if first_six_bytes[:2] == b'\x1f\x8b':
      with gzip.open(cast(BinaryIO, f), 'rt') as gzip_f:
        return cast(str, gzip_f.read())
    elif first_six_bytes == b'\xfd\x37\x7a\x58\x5a\x00':
      with lzma.open(cast(BinaryIO, f), 'rt') as xz_f:
        return cast(str, xz_f.read())
    elif first_six_bytes[:4] == b'\x28\xb5\x2f\xfd':
      with zstd.open(cast(BinaryIO, f), 'rt') as zstd_f:
        return cast(str, zstd_f.read())
    else:
      return f.read().decode('utf-8')


class Template:
  """Structural template input."""

  __slots__ = ('_mmcif', '_query_to_template', '_coordinate_target')

  def __init__(self, *, mmcif: str, query_to_template_map: Mapping[int, int],
               coordinate_target: bool = False):
    """Initializes the template.

    Args:
      mmcif: The structural template in mmCIF format. The mmCIF should have only
        one protein chain.
      query_to_template_map: A mapping from query residue index to template
        residue index.
    """
    if not mmcif:
      raise ValueError('The template mmCIF must be a non-empty string.')

    self._mmcif = mmcif
    self._coordinate_target = coordinate_target
    # Needed to make the Template class hashable.
    self._query_to_template = tuple(query_to_template_map.items())

    for pos, (query_index, hit_index) in enumerate(
        query_to_template_map.items(), start=1
    ):
      if query_index < 0:
        raise ValueError(
            f'Query residue index {query_index} at position {pos} is negative.'
        )
      if hit_index < 0:
        raise ValueError(
            f'Template residue index {hit_index} at position {pos} is negative.'
        )

  @property
  def coordinate_target(self) -> bool:
    """Internal provenance: preserve the authored map instead of realigning."""
    return self._coordinate_target

  @property
  def query_to_template_map(self) -> Mapping[int, int]:
    return dict(self._query_to_template)

  @property
  def mmcif(self) -> str:
    return self._mmcif

  def __hash__(self) -> int:
    return hash((self._mmcif, tuple(sorted(self._query_to_template)), self._coordinate_target))

  def __eq__(self, other: object) -> bool:
    if not isinstance(other, Template):
      return NotImplemented
    mmcifs_equal = self._mmcif == other._mmcif
    maps_equal = sorted(self._query_to_template) == sorted(
        other._query_to_template
    )
    return mmcifs_equal and maps_equal and self.coordinate_target == other.coordinate_target

  @classmethod
  def from_dict(
      cls,
      json_dict: Mapping[str, Any],
      json_path: epath.PathLike | None = None,
  ) -> Self:
    """Constructs Template from the AlphaFold JSON dict.

    Args:
      json_dict: JSON dict representing the template, must have keys 'mmcif' or
        'mmcifPath', 'queryIndices', and 'templateIndices'.
      json_path: The path to the JSON file, used to resolve paths inside that
        are relative to it.
    """
    _validate_keys(
        json_dict.keys(),
        {'mmcif', 'mmcifPath', 'queryIndices', 'templateIndices', 'coordinateTarget'},
    )
    coordinate_target = json_dict.get('coordinateTarget', False)
    if not isinstance(coordinate_target, bool):
      raise ValueError('Template coordinateTarget must be a boolean')
    mmcif = json_dict.get('mmcif', None)
    mmcif_path = json_dict.get('mmcifPath', None)
    if mmcif and mmcif_path:
      raise ValueError('Only one of mmcif/mmcifPath can be set.')
    if mmcif and len(mmcif) < 256 and epath.Path(mmcif).exists():
      raise ValueError('Set the template path using the "mmcifPath" field.')
    if mmcif_path:
      mmcif = _read_file(path=mmcif_path, json_path=json_path)
    query_indices = json_dict['queryIndices']
    # AlphaFold < 3.0.4 used None for an empty template mapping.
    template_indices = json_dict['templateIndices'] or []
    if len(query_indices) != len(template_indices):
      raise ValueError('Template queryIndices and templateIndices must have equal lengths')
    if any(not isinstance(i, int) or isinstance(i, bool) or i < 0
           for i in (*query_indices, *template_indices)):
      raise ValueError('Template indices must be nonnegative integers')
    if len(set(query_indices)) != len(query_indices) or len(set(template_indices)) != len(template_indices):
      raise ValueError('Template indices must be unique on each side of the mapping')
    if not isinstance(mmcif, str) or not mmcif.strip():
      raise ValueError('Template requires nonempty mmcif or mmcifPath')
    query_to_template_map = dict(zip(query_indices, template_indices, strict=True))
    return cls(
        mmcif=mmcif,
        query_to_template_map=query_to_template_map,
        coordinate_target=coordinate_target,
    )

  def to_dict(self) -> Mapping[str, Any]:
    """Converts Template to an AlphaFold JSON dict."""
    result: dict[str, Any] = {
        'mmcif': self._mmcif,
        'queryIndices': [m[0] for m in self._query_to_template],
        'templateIndices': [m[1] for m in self._query_to_template],
    }
    if self._coordinate_target:
      result['coordinateTarget'] = True
    return result


class ProteinChain:
  """Protein chain input."""

  __slots__ = (
      '_id',
      '_sequence',
      '_ptms',
      '_description',
      '_paired_msa',
      '_unpaired_msa',
      '_templates',
  )

  def __init__(
      self,
      *,
      id: str,  # pylint: disable=redefined-builtin
      sequence: str,
      ptms: Sequence[tuple[str, int]],
      description: str | None = None,
      paired_msa: str | None = None,
      unpaired_msa: str | None = None,
      templates: Sequence[Template] | None = None,
  ):
    """Initializes a single protein chain input.

    Args:
      id: Unique protein chain identifier.
      sequence: The amino acid sequence of the chain.
      ptms: A list of tuples containing the post-translational modification type
        and the (1-based) residue index where the modification is applied.
      description: An optional textual description of the protein chain.
      paired_msa: Paired A3M-formatted MSA for this chain. This MSA is not
        deduplicated and will be used to compute paired features. If None, this
        field is unset and must be filled in by the data pipeline before
        featurisation. If set to an empty string, it will be treated as a custom
        MSA with no sequences.
      unpaired_msa: Unpaired A3M-formatted MSA for this chain. This will be
        deduplicated and used to compute unpaired features. If None, this field
        is unset and must be filled in by the data pipeline before
        featurisation. If set to an empty string, it will be treated as a custom
        MSA with no sequences.
      templates: A list of structural templates for this chain. If None, this
        field is unset and must be filled in by the data pipeline before
        featurisation. The list can be empty or contain up to 20 templates.
    """
    if not re.fullmatch(r'[A-Z]*', sequence):
      raise ValueError(
          f'Protein must contain only upper case letters, got "{sequence}"'
      )
    if any(not 0 < mod[1] <= len(sequence) for mod in ptms):
      raise ValueError(f'Invalid protein modification index: {ptms}')
    if any(mod[0].startswith('CCD_') for mod in ptms):
      raise ValueError(
          f'Protein ptms must not contain the "CCD_" prefix, got {ptms}'
      )

    for template_pos, template in enumerate(templates or [], start=1):
      for pos, query_index in enumerate(
          template.query_to_template_map.keys(), start=1
      ):
        if query_index >= len(sequence):
          raise ValueError(
              f'Query residue index {query_index} at position {pos} is out of'
              f' range for the query sequence of length {len(sequence)} for'
              f' template {template_pos}.'
          )

    # Use hashable containers for ptms and templates.
    plain_id = _to_plain_str(id)
    self._id = plain_id if plain_id is not None else id
    self._sequence = sequence
    self._ptms = tuple(ptms)
    self._description = description
    self._paired_msa = paired_msa
    self._unpaired_msa = unpaired_msa
    self._templates = tuple(templates) if templates is not None else None

  @property
  def id(self) -> str:
    return self._id

  @property
  def sequence(self) -> str:
    """Returns a single-letter sequence, taking modifications into account.

    Uses 'X' for all unknown residues.
    """
    return ''.join([
        residue_names.CCD_NAME_TO_ONE_LETTER.get(r, 'X')
        for r in self.to_ccd_sequence()
    ])

  @property
  def ptms(self) -> Sequence[tuple[str, int]]:
    return self._ptms

  @property
  def description(self) -> str | None:
    return self._description

  @property
  def paired_msa(self) -> str | None:
    return self._paired_msa

  @property
  def unpaired_msa(self) -> str | None:
    return self._unpaired_msa

  @property
  def templates(self) -> Sequence[Template] | None:
    return self._templates

  def __len__(self) -> int:
    return len(self._sequence)

  def __eq__(self, other: object) -> bool:
    if not isinstance(other, ProteinChain):
      return NotImplemented
    return (
        self._id == other._id
        and self._sequence == other._sequence
        and self._ptms == other._ptms
        and self._description == other._description
        and self._paired_msa == other._paired_msa
        and self._unpaired_msa == other._unpaired_msa
        and self._templates == other._templates
    )

  def __hash__(self) -> int:
    return hash((
        self._id,
        self._sequence,
        self._ptms,
        self._description,
        self._paired_msa,
        self._unpaired_msa,
        self._templates,
    ))

  def hash_without_id(self) -> int:
    """Returns a hash ignoring the ID - useful for deduplication."""
    return hash((
        self._sequence,
        self._ptms,
        self._description,
        self._paired_msa,
        self._unpaired_msa,
        self._templates,
    ))

  @classmethod
  def from_alphafoldserver_dict(
      cls, json_dict: Mapping[str, Any], seq_id: str
  ) -> Self:
    """Constructs ProteinChain from the AlphaFoldServer JSON dict."""
    _validate_keys(
        json_dict.keys(),
        {
            'sequence',
            'glycans',
            'modifications',
            'count',
            'maxTemplateDate',
            'useStructureTemplate',
        },
    )
    sequence = json_dict['sequence']

    if 'glycans' in json_dict:
      raise ValueError(
          f'Specifying glycans in the `{ALPHAFOLDSERVER_JSON_DIALECT}` format'
          ' is not supported.'
      )

    if 'maxTemplateDate' in json_dict:
      raise ValueError(
          f'Specifying maxTemplateDate in the `{ALPHAFOLDSERVER_JSON_DIALECT}`'
          ' format is not supported, use the --max_template_date flag instead.'
      )

    templates = None  # Search for templates unless explicitly disabled.
    if not json_dict.get('useStructureTemplate', True):
      templates = []  # Do not use any templates.

    ptms = [
        (mod['ptmType'].removeprefix('CCD_'), mod['ptmPosition'])
        for mod in json_dict.get('modifications', [])
    ]
    return cls(id=seq_id, sequence=sequence, ptms=ptms, templates=templates)

  @classmethod
  def from_dict(
      cls,
      json_dict: Mapping[str, Any],
      json_path: epath.PathLike | None = None,
      seq_id: str | None = None,
  ) -> Self:
    """Constructs ProteinChain from the AlphaFold JSON dict."""
    json_dict = json_dict['protein']
    _validate_keys(
        json_dict.keys(),
        {
            'id',
            'sequence',
            'modifications',
            'description',
            'unpairedMsa',
            'unpairedMsaPath',
            'pairedMsa',
            'pairedMsaPath',
            'templates',
        },
    )

    sequence = json_dict['sequence']
    ptms = [
        (mod['ptmType'], mod['ptmPosition'])
        for mod in json_dict.get('modifications', [])
    ]

    unpaired_msa = json_dict.get('unpairedMsa', None)
    unpaired_msa_path = json_dict.get('unpairedMsaPath', None)
    if unpaired_msa and unpaired_msa_path:
      raise ValueError('Only one of unpairedMsa/unpairedMsaPath can be set.')
    if (
        unpaired_msa
        and len(unpaired_msa) < 256
        and epath.Path(unpaired_msa).exists()
    ):
      raise ValueError(
          'Set the unpaired MSA path using the "unpairedMsaPath" field.'
      )
    elif unpaired_msa_path:
      unpaired_msa = _read_file(path=unpaired_msa_path, json_path=json_path)

    paired_msa = json_dict.get('pairedMsa', None)
    paired_msa_path = json_dict.get('pairedMsaPath', None)
    if paired_msa and paired_msa_path:
      raise ValueError('Only one of pairedMsa/pairedMsaPath can be set.')
    if paired_msa and len(paired_msa) < 256 and epath.Path(paired_msa).exists():
      raise ValueError(
          'Set the paired MSA path using the "pairedMsaPath" field.'
      )
    elif paired_msa_path:
      paired_msa = _read_file(path=paired_msa_path, json_path=json_path)

    raw_templates = json_dict.get('templates', None)

    if raw_templates is None:
      templates = None
    else:
      if not isinstance(raw_templates, list):
        raise ValueError(f'Templates must be a list, got {type(raw_templates)}')
      templates = []
      for raw_template in raw_templates:
        templates.append(Template.from_dict(raw_template, json_path=json_path))

    return cls(
        id=seq_id or json_dict['id'],
        sequence=sequence,
        ptms=ptms,
        description=json_dict.get('description', None),
        paired_msa=paired_msa,
        unpaired_msa=unpaired_msa,
        templates=templates,
    )

  def to_dict(
      self, seq_id: str | Sequence[str] | None = None
  ) -> Mapping[str, Mapping[str, Any]]:
    """Converts ProteinChain to an AlphaFold JSON dict."""
    if self._templates is None:
      templates = None
    else:
      templates = [t.to_dict() for t in self._templates]
    contents = {
        'id': seq_id or self._id,
        'sequence': self._sequence,
        'modifications': [
            {'ptmType': ptm[0], 'ptmPosition': ptm[1]} for ptm in self._ptms
        ],
        'unpairedMsa': self._unpaired_msa,
        'pairedMsa': self._paired_msa,
        'templates': templates,
    }
    if self._description is not None:
      contents['description'] = self._description
    return {'protein': contents}

  def to_ccd_sequence(self) -> Sequence[str]:
    """Converts to a sequence of CCD codes."""
    ccd_coded_seq = [
        residue_names.PROTEIN_COMMON_ONE_TO_THREE.get(res, residue_names.UNK)
        for res in self._sequence
    ]
    for ptm_code, ptm_index in self._ptms:
      ccd_coded_seq[ptm_index - 1] = ptm_code
    return ccd_coded_seq

  def fill_missing_fields(self) -> 'ProteinChain':
    """Fill missing MSA and template fields with default values."""
    return ProteinChain(
        id=self._id,
        sequence=self._sequence,
        ptms=self._ptms,
        description=self._description,
        unpaired_msa=self._unpaired_msa or '',
        paired_msa=self._paired_msa or '',
        templates=self._templates or [],
    )


class RnaChain:
  """RNA chain input."""

  __slots__ = (
      '_id',
      '_sequence',
      '_modifications',
      '_description',
      '_unpaired_msa',
  )

  def __init__(
      self,
      *,
      id: str,  # pylint: disable=redefined-builtin
      sequence: str,
      modifications: Sequence[tuple[str, int]],
      description: str | None = None,
      unpaired_msa: str | None = None,
  ):
    """Initializes a single strand RNA chain input.

    Args:
      id: Unique RNA chain identifier.
      sequence: The RNA sequence of the chain.
      modifications: A list of tuples containing the modification type and the
        (1-based) residue index where the modification is applied.
      description: An optional textual description of the RNA chain.
      unpaired_msa: Unpaired A3M-formatted MSA for this chain. This will be
        deduplicated and used to compute unpaired features. If None, this field
        is unset and must be filled in by the data pipeline before
        featurisation. If set to an empty string, it will be treated as a custom
        MSA with no sequences.
    """
    if not re.fullmatch(r'[A-Z]*', sequence):
      raise ValueError(
          f'RNA must contain only upper case letters, got "{sequence}"'
      )
    if any(not 0 < mod[1] <= len(sequence) for mod in modifications):
      raise ValueError(f'Invalid RNA modification index: {modifications}')
    if any(mod[0].startswith('CCD_') for mod in modifications):
      raise ValueError(
          'RNA modifications must not contain the "CCD_" prefix, got'
          f' {modifications}'
      )
    plain_id = _to_plain_str(id)
    self._id = plain_id if plain_id is not None else id
    self._sequence = sequence
    # Use hashable container for modifications.
    self._modifications = tuple(modifications)
    self._description = description
    self._unpaired_msa = unpaired_msa

  @property
  def id(self) -> str:
    return self._id

  @property
  def sequence(self) -> str:
    """Returns a single-letter sequence, taking modifications into account.

    Uses 'N' for all unknown residues.
    """
    return ''.join([
        residue_names.CCD_NAME_TO_ONE_LETTER.get(r, 'N')
        for r in self.to_ccd_sequence()
    ])

  @property
  def modifications(self) -> Sequence[tuple[str, int]]:
    return self._modifications

  @property
  def description(self) -> str | None:
    return self._description

  @property
  def unpaired_msa(self) -> str | None:
    return self._unpaired_msa

  def __len__(self) -> int:
    return len(self._sequence)

  def __eq__(self, other: object) -> bool:
    if not isinstance(other, RnaChain):
      return NotImplemented
    return (
        self._id == other._id
        and self._sequence == other._sequence
        and self._modifications == other._modifications
        and self._description == other._description
        and self._unpaired_msa == other._unpaired_msa
    )

  def __hash__(self) -> int:
    return hash((
        self._id,
        self._sequence,
        self._modifications,
        self._description,
        self._unpaired_msa,
    ))

  def hash_without_id(self) -> int:
    """Returns a hash ignoring the ID - useful for deduplication."""
    return hash((
        self._sequence,
        self._modifications,
        self._description,
        self._unpaired_msa,
    ))

  @classmethod
  def from_alphafoldserver_dict(
      cls, json_dict: Mapping[str, Any], seq_id: str
  ) -> Self:
    """Constructs RnaChain from the AlphaFoldServer JSON dict."""
    _validate_keys(json_dict.keys(), {'sequence', 'modifications', 'count'})
    sequence = json_dict['sequence']
    modifications = [
        (mod['modificationType'].removeprefix('CCD_'), mod['basePosition'])
        for mod in json_dict.get('modifications', [])
    ]
    return cls(id=seq_id, sequence=sequence, modifications=modifications)

  @classmethod
  def from_dict(
      cls,
      json_dict: Mapping[str, Any],
      json_path: epath.PathLike | None = None,
      seq_id: str | None = None,
  ) -> Self:
    """Constructs RnaChain from the AlphaFold JSON dict."""
    json_dict = json_dict['rna']
    _validate_keys(
        json_dict.keys(),
        {
            'id',
            'sequence',
            'modifications',
            'description',
            'unpairedMsa',
            'unpairedMsaPath',
        },
    )
    sequence = json_dict['sequence']
    modifications = [
        (mod['modificationType'], mod['basePosition'])
        for mod in json_dict.get('modifications', [])
    ]

    unpaired_msa = json_dict.get('unpairedMsa', None)
    unpaired_msa_path = json_dict.get('unpairedMsaPath', None)
    if unpaired_msa and unpaired_msa_path:
      raise ValueError('Only one of unpairedMsa/unpairedMsaPath can be set.')
    if (
        unpaired_msa
        and len(unpaired_msa) < 256
        and epath.Path(unpaired_msa).exists()
    ):
      raise ValueError(
          'Set the unpaired MSA path using the "unpairedMsaPath" field.'
      )
    elif unpaired_msa_path:
      unpaired_msa = _read_file(path=unpaired_msa_path, json_path=json_path)

    return cls(
        id=seq_id or json_dict['id'],
        sequence=sequence,
        modifications=modifications,
        description=json_dict.get('description', None),
        unpaired_msa=unpaired_msa,
    )

  def to_dict(
      self, seq_id: str | Sequence[str] | None = None
  ) -> Mapping[str, Mapping[str, Any]]:
    """Converts RnaChain to an AlphaFold JSON dict."""
    contents = {
        'id': seq_id or self._id,
        'sequence': self._sequence,
        'modifications': [
            {'modificationType': mod[0], 'basePosition': mod[1]}
            for mod in self._modifications
        ],
        'unpairedMsa': self._unpaired_msa,
    }
    if self._description is not None:
      contents['description'] = self._description
    return {'rna': contents}

  def to_ccd_sequence(self) -> Sequence[str]:
    """Converts to a sequence of CCD codes."""
    mapping = {r: r for r in residue_names.RNA_TYPES}  # Same 1-letter and CCD.
    ccd_coded_seq = [
        mapping.get(res, residue_names.UNK_RNA) for res in self._sequence
    ]
    for ccd_code, modification_index in self._modifications:
      ccd_coded_seq[modification_index - 1] = ccd_code
    return ccd_coded_seq

  def fill_missing_fields(self) -> 'RnaChain':
    """Fill missing MSA fields with default values."""
    return RnaChain(
        id=self._id,
        sequence=self._sequence,
        modifications=self._modifications,
        description=self._description,
        unpaired_msa=self._unpaired_msa or '',
    )


class DnaChain:
  """Single strand DNA chain input."""

  __slots__ = ('_id', '_sequence', '_modifications', '_description')

  def __init__(
      self,
      *,
      id: str,  # pylint: disable=redefined-builtin
      sequence: str,
      modifications: Sequence[tuple[str, int]],
      description: str | None = None,
  ):
    """Initializes a single strand DNA chain input.

    Args:
      id: Unique DNA chain identifier.
      sequence: The DNA sequence of the chain.
      modifications: A list of tuples containing the modification type and the
        (1-based) residue index where the modification is applied.
      description: An optional textual description of the DNA chain.
    """
    if not re.fullmatch(r'[A-Z]*', sequence):
      raise ValueError(
          f'DNA must contain only upper case letters, got "{sequence}"'
      )
    if any(not 0 < mod[1] <= len(sequence) for mod in modifications):
      raise ValueError(f'Invalid DNA modification index: {modifications}')
    if any(mod[0].startswith('CCD_') for mod in modifications):
      raise ValueError(
          'DNA modifications must not contain the "CCD_" prefix, got'
          f' {modifications}'
      )
    plain_id = _to_plain_str(id)
    self._id = plain_id if plain_id is not None else id
    self._sequence = sequence
    # Use hashable container for modifications.
    self._modifications = tuple(modifications)
    self._description = description

  @property
  def id(self) -> str:
    return self._id

  @property
  def sequence(self) -> str:
    """Returns a single-letter sequence, taking modifications into account.

    Uses 'N' for all unknown residues.
    """
    return ''.join([
        residue_names.CCD_NAME_TO_ONE_LETTER.get(r, 'N')
        for r in self.to_ccd_sequence()
    ])

  @property
  def modifications(self) -> Sequence[tuple[str, int]]:
    return self._modifications

  @property
  def description(self) -> str | None:
    return self._description

  def __len__(self) -> int:
    return len(self._sequence)

  def __eq__(self, other: object) -> bool:
    if not isinstance(other, DnaChain):
      return NotImplemented
    return (
        self._id == other._id
        and self._sequence == other._sequence
        and self._modifications == other._modifications
        and self._description == other._description
    )

  def __hash__(self) -> int:
    return hash(
        (self._id, self._sequence, self._modifications, self._description)
    )

  def hash_without_id(self) -> int:
    """Returns a hash ignoring the ID - useful for deduplication."""
    return hash((self._sequence, self._modifications, self._description))

  @classmethod
  def from_alphafoldserver_dict(
      cls, json_dict: Mapping[str, Any], seq_id: str
  ) -> Self:
    """Constructs DnaChain from the AlphaFoldServer JSON dict."""
    _validate_keys(json_dict.keys(), {'sequence', 'modifications', 'count'})
    sequence = json_dict['sequence']
    modifications = [
        (mod['modificationType'].removeprefix('CCD_'), mod['basePosition'])
        for mod in json_dict.get('modifications', [])
    ]
    return cls(id=seq_id, sequence=sequence, modifications=modifications)

  @classmethod
  def from_dict(
      cls, json_dict: Mapping[str, Any], seq_id: str | None = None
  ) -> Self:
    """Constructs DnaChain from the AlphaFold JSON dict."""
    json_dict = json_dict['dna']
    _validate_keys(
        json_dict.keys(), {'id', 'sequence', 'modifications', 'description'}
    )
    sequence = json_dict['sequence']
    modifications = [
        (mod['modificationType'], mod['basePosition'])
        for mod in json_dict.get('modifications', [])
    ]
    return cls(
        id=seq_id or json_dict['id'],
        sequence=sequence,
        modifications=modifications,
        description=json_dict.get('description', None),
    )

  def to_dict(
      self, seq_id: str | Sequence[str] | None = None
  ) -> Mapping[str, Mapping[str, Any]]:
    """Converts DnaChain to an AlphaFold JSON dict."""
    contents = {
        'id': seq_id or self._id,
        'sequence': self._sequence,
        'modifications': [
            {'modificationType': mod[0], 'basePosition': mod[1]}
            for mod in self._modifications
        ],
    }
    if self._description is not None:
      contents['description'] = self._description
    return {'dna': contents}

  def to_ccd_sequence(self) -> Sequence[str]:
    """Converts to a sequence of CCD codes."""
    ccd_coded_seq = [
        residue_names.DNA_COMMON_ONE_TO_TWO.get(res, residue_names.UNK_DNA)
        for res in self._sequence
    ]
    for ccd_code, modification_index in self._modifications:
      ccd_coded_seq[modification_index - 1] = ccd_code
    return ccd_coded_seq


# Set per model by model_features.prepare_input: name a SMILES ligand after the first chain carrying the same
# SMILES, so its copies share a component and an entity (helixfold3 names one per input entry, then groups by it).
SHARED_SMILES_LIGAND_NAMES = False


_VALID_BOND_TYPES: Final[frozenset[str]] = frozenset({'covale', 'metalc'})
_VALID_BOND_ORDERS: Final[frozenset[str]] = frozenset(
    {'sing', 'doub', 'trip', 'quad', 'arom', 'delo', 'pi', 'poly', '?', '.'}
)


class _FrozenNumbering(Mapping[str, tuple[int, ...]]):
  """Immutable, picklable mapping for residue numbering fields."""

  __slots__ = ('_items', '_sorted_keys', '_sorted_values')

  def __init__(self, data: Mapping[str, tuple[int, ...]]) -> None:
    try:
      object.__getattribute__(self, '_items')
    except AttributeError:
      pass
    else:
      raise TypeError(f"'{type(self).__name__}' object is immutable")
    norm: dict[str, tuple[int, ...]] = {}
    for k, v in _iter_bounded_mapping(
        data,
        f'Residue numbering must be a mapping, got {type(data).__name__}',
        'Residue numbering mapping is too large.',
        lambda decl, actual: (
            f'Mapping length {decl} does not match {actual} iterated entries.'
        ),
    ):
      plain_k = _to_plain_str(k)
      if plain_k is None:
        raise ValueError(f'Residue numbering key must be a string, got {k!r}')
      if plain_k in norm:
        raise ValueError(
            f'Duplicate normalized chain key {plain_k!r} in residue numbering'
        )
      plain_v: list[int] = []
      for r in _iter_bounded_sequence(
          v,
          lambda pk=plain_k, val=v: (
              f'Residue numbering for chain {pk!r} must be a sequence of ints,'
              f' got {val!r}'
          ),
      ):
        plain_r = _to_plain_int(r)
        if plain_r is None:
          raise ValueError(
              f'Residue numbering for chain {plain_k!r} must be a sequence of'
              f' ints, got {v!r}'
          )
        if not _INT32_MIN <= plain_r <= _INT32_MAX:
          raise ValueError(
              f'Residue numbering for chain {plain_k!r} contains out-of-range'
              f' int32 residue ID {plain_r}'
          )
        plain_v.append(plain_r)
      norm[plain_k] = tuple(plain_v)
    items = tuple(norm.items())
    sorted_items = sorted(items, key=lambda pair: pair[0])
    object.__setattr__(self, '_items', items)
    object.__setattr__(self, '_sorted_keys', tuple(k for k, _ in sorted_items))
    object.__setattr__(self, '_sorted_values', tuple(v for _, v in sorted_items))

  @classmethod
  def _from_normalized(
      cls, norm: dict[str, tuple[int, ...]]
  ) -> '_FrozenNumbering':
    obj = cls.__new__(cls)
    items = tuple(norm.items())
    sorted_items = sorted(items, key=lambda pair: pair[0])
    object.__setattr__(obj, '_items', items)
    object.__setattr__(obj, '_sorted_keys', tuple(k for k, _ in sorted_items))
    object.__setattr__(obj, '_sorted_values', tuple(v for _, v in sorted_items))
    return obj

  def __setattr__(self, name: str, value: Any) -> None:
    raise TypeError(f"'{type(self).__name__}' object is immutable")

  def __delattr__(self, name: str) -> None:
    raise TypeError(f"'{type(self).__name__}' object is immutable")

  def __getitem__(self, key: str) -> tuple[int, ...]:
    if type(key) is str:
      idx = bisect.bisect_left(self._sorted_keys, key)
      if idx < len(self._sorted_keys) and self._sorted_keys[idx] == key:
        return self._sorted_values[idx]
      raise KeyError(key)
    key_hash = hash(key)
    for k, v in self._items:
      if hash(k) == key_hash and k == key:
        return v
    raise KeyError(key)

  def __iter__(self) -> Iterator[str]:
    return (k for k, _ in self._items)

  def __len__(self) -> int:
    return len(self._items)

  def __repr__(self) -> str:
    return repr(dict(self._items))

  def __reduce__(
      self,
  ) -> tuple[type['_FrozenNumbering'], tuple[dict[str, tuple[int, ...]]]]:
    return (_FrozenNumbering, (dict(self._items),))


_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1


def _is_non_bytes_sequence(value: Any) -> bool:
  value_type = type(value)
  return issubclass(value_type, Sequence) and not issubclass(
      value_type, (str, UserString, bytes, bytearray, memoryview, Mapping)
  )


def _iter_bounded_mapping(
    value: Any,
    type_error_msg: str,
    overflow_error_msg: str,
    len_error_msg: Callable[[int, int], str],
    *,
    max_len: int | None = None,
    max_len_error_msg: Callable[[int], str] | None = None,
) -> Iterator[tuple[Any, Any]]:
  if not issubclass(type(value), Mapping):
    raise ValueError(type_error_msg)
  try:
    declared_len = len(value)
  except OverflowError as exc:
    raise ValueError(overflow_error_msg) from exc
  except TypeError as exc:
    raise ValueError(type_error_msg) from exc
  if declared_len < 0 or declared_len >= sys.maxsize:
    raise ValueError(overflow_error_msg)
  if max_len is not None and declared_len > max_len:
    if max_len_error_msg is not None:
      raise ValueError(max_len_error_msg(declared_len))
    raise ValueError(
        f'Mapping length {declared_len} exceeds maximum {max_len}.'
    )
  try:
    items_iter = iter(value.items())
  except (AttributeError, TypeError) as exc:
    raise ValueError(type_error_msg) from exc
  actual_len = 0
  for entry in items_iter:
    actual_len += 1
    if actual_len > declared_len:
      raise ValueError(len_error_msg(declared_len, actual_len))
    try:
      k, v = entry
    except (TypeError, ValueError) as exc:
      raise ValueError(type_error_msg) from exc
    yield k, v
  if actual_len != declared_len:
    raise ValueError(len_error_msg(declared_len, actual_len))


def _iter_bounded_sequence(
    value: Any,
    type_error_msg: str | Callable[[], str],
    len_error_msg: str | Callable[[int, int], str] | None = None,
    *,
    expected_len: int | None = None,
    expected_len_msg: str | Callable[[int, int], str] | None = None,
    allow_set: bool = False,
) -> Iterator[Any]:
  value_type = type(value)
  is_valid = _is_non_bytes_sequence(value) or (
      allow_set
      and issubclass(value_type, AbstractSet)
      and not issubclass(
          value_type, (str, UserString, bytes, bytearray, memoryview, Mapping)
      )
  )
  if not is_valid:
    msg = type_error_msg() if callable(type_error_msg) else type_error_msg
    raise ValueError(msg)
  try:
    declared_len = len(value)
  except OverflowError as exc:
    if expected_len is not None:
      raise ValueError(
          f'Sequence length exceeds platform limit, expected {expected_len}.'
      ) from exc
    raise ValueError('Sequence length exceeds platform limit.') from exc
  except TypeError as exc:
    msg = type_error_msg() if callable(type_error_msg) else type_error_msg
    raise ValueError(msg) from exc
  if declared_len < 0 or declared_len >= sys.maxsize:
    if expected_len is not None:
      raise ValueError(
          f'Sequence length exceeds platform limit, expected {expected_len}.'
      )
    raise ValueError('Sequence length exceeds platform limit.')
  if expected_len is not None and declared_len != expected_len:
    msg_src = expected_len_msg if expected_len_msg is not None else len_error_msg
    if callable(msg_src):
      msg = msg_src(declared_len, declared_len)
    elif msg_src is not None:
      msg = msg_src
    else:
      msg = f'Expected sequence of length {expected_len}, got {declared_len}.'
    raise ValueError(msg)
  try:
    iterator = iter(value)
  except TypeError as exc:
    msg = type_error_msg() if callable(type_error_msg) else type_error_msg
    raise ValueError(msg) from exc

  def _raise_len_mismatch(actual: int) -> None:
    if callable(len_error_msg):
      msg = len_error_msg(declared_len, actual)
    elif len_error_msg is not None:
      msg = len_error_msg
    else:
      msg = (
          f'Sequence length {declared_len} does not match {actual}'
          ' iterated elements.'
      )
    raise ValueError(msg)

  actual_len = 0
  for item in iterator:
    actual_len += 1
    if actual_len > declared_len:
      _raise_len_mismatch(actual_len)
    yield item
  if actual_len != declared_len:
    _raise_len_mismatch(actual_len)


def _materialize_sequence(
    value: Any,
    type_error_msg: str | Callable[[], str],
    len_error_msg: str | Callable[[int, int], str] | None = None,
    *,
    expected_len: int | None = None,
    expected_len_msg: str | Callable[[int, int], str] | None = None,
) -> tuple[Any, ...]:
  return tuple(
      _iter_bounded_sequence(
          value,
          type_error_msg,
          len_error_msg,
          expected_len=expected_len,
          expected_len_msg=expected_len_msg,
      )
  )


def _to_plain_str(value: Any) -> str | None:
  cls = type(value)
  if not issubclass(cls, str):
    return None
  if cls is str:
    return value
  return str.__getitem__(value, slice(None))


def _lookup_special(cls: type[Any], name: str) -> Any:
  for base in cls.__mro__:
    if name in base.__dict__:
      return base.__dict__[name]
  return None


def _to_plain_int(value: Any) -> int | None:
  cls = type(value)
  if issubclass(cls, (bool, np.timedelta64)) or not issubclass(cls, Integral):
    return None
  if issubclass(cls, int):
    return value if cls is int else int.__index__(value)
  if issubclass(cls, np.integer):
    return np.generic.item(value)
  index_attr = _lookup_special(cls, '__index__')
  if index_attr is None:
    return None
  try:
    descr_get = _lookup_special(type(index_attr), '__get__')
    bound = (
        descr_get(index_attr, value, cls)
        if descr_get is not None
        else index_attr
    )
    raw = bound()
  except (TypeError, ValueError, OverflowError):
    return None
  raw_cls = type(raw)
  if issubclass(raw_cls, bool) or not issubclass(raw_cls, int):
    return None
  return raw if raw_cls is int else int.__index__(raw)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Ligand:
  """Ligand input.

  Attributes:
    id: Unique ligand "chain" identifier.
    ccd_ids: The Chemical Component Dictionary or user-defined CCD IDs of the
      chemical components of the ligand. Typically, this is just a single ID,
      but some ligands are composed of multiple components. If that is the case,
      a bond linking these components should be added to the bonded_atom_pairs
      Input field.
    smiles: The SMILES representation of the ligand.
    description: An optional textual description of the ligand.
  """

  id: str
  ccd_ids: Sequence[str] | None = None
  smiles: str | None = None
  description: str | None = None

  def __post_init__(self):
    plain_id = _to_plain_str(self.id)
    if plain_id is not None and type(self.id) is not str:
      object.__setattr__(self, 'id', plain_id)

    if (self.ccd_ids is None) == (self.smiles is None):
      raise ValueError('Ligand must have one of CCD ID or SMILES set.')

    if self.smiles is not None:
      plain_smiles = _to_plain_str(self.smiles)
      if plain_smiles is None or not plain_smiles.strip():
        raise ValueError(f'Unable to make RDKit Mol from SMILES: {self.smiles}')
      mol = rd_chem.MolFromSmiles(plain_smiles)
      if not mol or mol.GetNumAtoms() == 0:
        raise ValueError(f'Unable to make RDKit Mol from SMILES: {plain_smiles}')
      object.__setattr__(self, 'smiles', plain_smiles)

    # Use hashable types for ccd_ids.
    if self.ccd_ids is not None:
      normalized_ccd_ids: list[str] = []
      for code in _iter_bounded_sequence(
          self.ccd_ids,
          lambda raw=self.ccd_ids: (
              'CCD codes must be a list of strings, got '
              f'{type(raw).__name__} instead: {raw}'
          ),
      ):
        plain_code = _to_plain_str(code)
        if plain_code is None or not plain_code.strip():
          raise ValueError(
              f'CCD codes must be non-empty strings, got: {code!r}'
          )
        normalized_ccd_ids.append(plain_code)
      if not normalized_ccd_ids:
        raise ValueError('Ligand must have at least one CCD ID.')
      object.__setattr__(self, 'ccd_ids', tuple(normalized_ccd_ids))

  def __len__(self) -> int:
    if self.ccd_ids is not None:
      return len(self.ccd_ids)
    else:
      return 1

  def hash_without_id(self) -> int:
    """Returns a hash ignoring the ID - useful for deduplication."""
    return hash((self.ccd_ids, self.smiles, self.description))

  @classmethod
  def from_alphafoldserver_dict(
      cls, json_dict: Mapping[str, Any], seq_id: str
  ) -> Self:
    """Constructs Ligand from the AlphaFoldServer JSON dict."""
    # Ligand can be specified either as a ligand, or ion (special-case).
    _validate_keys(json_dict.keys(), {'ligand', 'ion', 'count'})
    if 'ligand' in json_dict:
      return cls(id=seq_id, ccd_ids=[json_dict['ligand'].removeprefix('CCD_')])
    elif 'ion' in json_dict:
      return cls(id=seq_id, ccd_ids=[json_dict['ion']])
    else:
      raise ValueError(f'Unknown ligand type: {json_dict}')

  @classmethod
  def from_dict(
      cls, json_dict: Mapping[str, Any], seq_id: str | None = None
  ) -> Self:
    """Constructs Ligand from the AlphaFold JSON dict."""
    json_dict = json_dict['ligand']
    _validate_keys(
        json_dict.keys(), {'id', 'ccdCodes', 'smiles', 'description'}
    )
    has_ccd = json_dict.get('ccdCodes') is not None
    has_smiles = json_dict.get('smiles') is not None
    if has_ccd and has_smiles:
      raise ValueError(
          'Ligand cannot have both CCD code and SMILES set at the same time, '
          f'got CCD: {json_dict["ccdCodes"]} and SMILES: {json_dict["smiles"]}'
      )

    if has_ccd:
      ccd_codes = json_dict['ccdCodes']
      if not issubclass(type(ccd_codes), (list, tuple)):
        raise ValueError(
            'CCD codes must be a list of strings, got '
            f'{type(ccd_codes).__name__} instead: {ccd_codes}'
        )
      return cls(
          id=seq_id or json_dict['id'],
          ccd_ids=ccd_codes,
          description=json_dict.get('description', None),
      )
    elif has_smiles:
      return cls(
          id=seq_id or json_dict['id'],
          smiles=json_dict['smiles'],
          description=json_dict.get('description', None),
      )
    else:
      raise ValueError(f'Unknown ligand type: {json_dict}')

  def to_dict(
      self, seq_id: str | Sequence[str] | None = None
  ) -> Mapping[str, Mapping[str, Any]]:
    """Converts Ligand to an AlphaFold JSON dict."""
    contents = {'id': seq_id or self.id}
    if self.ccd_ids is not None:
      contents['ccdCodes'] = self.ccd_ids
    if self.smiles is not None:
      contents['smiles'] = self.smiles
    if self.description is not None:
      contents['description'] = self.description
    return {'ligand': contents}


def _sample_rng_seed() -> int:
  """Sample a random seed for AlphaFoldServer job."""
  # See https://alphafoldserver.com/faq#what-are-seeds-and-how-are-they-set.
  return random.randint(0, 2**32 - 1)


def _validate_user_ccd_keys(keys: Sequence[str], component_name: str) -> None:
  """Validates the keys of the user-defined CCD dictionary."""
  mandatory_keys = (
      '_chem_comp.id',
      '_chem_comp.name',
      '_chem_comp.type',
      '_chem_comp.formula',
      '_chem_comp.mon_nstd_parent_comp_id',
      '_chem_comp.pdbx_synonyms',
      '_chem_comp.formula_weight',
      '_chem_comp_atom.comp_id',
      '_chem_comp_atom.atom_id',
      '_chem_comp_atom.type_symbol',
      '_chem_comp_atom.charge',
      '_chem_comp_atom.pdbx_model_Cartn_x_ideal',
      '_chem_comp_atom.pdbx_model_Cartn_y_ideal',
      '_chem_comp_atom.pdbx_model_Cartn_z_ideal',
      '_chem_comp_bond.atom_id_1',
      '_chem_comp_bond.atom_id_2',
      '_chem_comp_bond.value_order',
      '_chem_comp_bond.pdbx_aromatic_flag',
  )
  required_keys = set(mandatory_keys)
  # Bondless components (e.g. ions) legitimately omit the whole bond category.
  if not any(key.startswith('_chem_comp_bond.') for key in keys):
    required_keys = {key for key in required_keys if not key.startswith('_chem_comp_bond.')}
  if missing_keys := required_keys - set(keys):
    raise ValueError(
        f'Component {component_name} in the user-defined CCD is missing these'
        f' keys: {missing_keys}'
    )


ProteinContext: TypeAlias = tuple[tuple[str, ...], tuple[int, ...]]


def parse_protein_context(chain: ProteinChain, value: object) -> ProteinContext:
  """Require an ordered subsequence with exact retained CCD identities."""
  error = f'Chain {chain.id}: invalid proteinContext'
  if not isinstance(value, dict) or set(value) != {'residues', 'indices'}:
    raise ValueError(error)
  residues, indices = value['residues'], value['indices']
  if (not isinstance(residues, list)
      or any(not isinstance(code, str) or not re.fullmatch('[A-Z0-9]{1,5}', code)
             for code in residues)):
    raise ValueError(f'{error} CCD codes')
  if (not isinstance(indices, list) or len(indices) != len(chain.sequence)
      or any(type(i) is not int or not 0 <= i < len(residues) for i in indices)
      or any(i >= j for i, j in zip(indices, indices[1:]))):
    raise ValueError(f'{error} indices')
  # Atomization gives linked products internal L:<n> aliases. Their query
  # sequence still records the original canonical amino acid.
  expected = [
      residue_names.PROTEIN_COMMON_ONE_TO_THREE.get(letter, code)
      if re.fullmatch(r'L:[0-9]+', code) else code
      for code, letter in zip(chain.to_ccd_sequence(), chain._sequence, strict=True)]
  if [residues[i] for i in indices] != expected:
    raise ValueError(f'{error}: retained residue does not match the structure')
  return tuple(residues), tuple(indices)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Input:
  """AlphaFold input.

  Attributes:
    name: The name of the target.
    chains: Protein chains, RNA chains, DNA chains, or ligands.
    protein_chains: Protein chains.
    rna_chains: RNA chains.
    dna_chains: Single strand DNA chains.
    ligands: Ligand (including ion) inputs.
    rng_seeds: Random number generator seeds, one for each model execution.
    bonded_atom_pairs: A list of tuples of atoms that are bonded to each other.
      Each atom is defined by a tuple of (chain_id, res_id, atom_name). Chain
      IDs must be set if there are any bonded atoms. Residue IDs are 1-indexed.
      Atoms in ligands defined by SMILES can't be bonded since SMILES doesn't
      define unique atom names.
    user_ccd: Optional user-defined chemical component dictionary in the CIF
      format. This can be used to provide additional CCD entries that are not
      present in the default CCD and thus define arbitrary new ligands. This is
      more expressive than SMILES since it allows to name all atoms within the
      ligand which in turn makes it possible to define bonds using those atoms.
    constraints: Pocket and contact constraints (this fork; JSON `constraints`).
      Only models trained with pocket/contact conditioning honour them, and a
      model that is not refuses an input that carries any.
    crosslinks: af3x's `crosslinks` (this fork), as written:
      [{"name": "DSSO", "residue_pairs": [[["A", 53], ["B", 66]], ...]}].
      Held unexpanded, one (name, (chain, residue), (chain, residue)) per pair,
      so it round-trips; `expand_crosslinks` turns each pair into a crosslinker
      ligand and its two bonds (common/crosslinks.py).
    cyclic_chains: Ids of polymer chains to fold as head-to-tail CYCLIC (this
      fork): the relative-position offset within each wraps modulo the chain's
      residue count, so its termini read as neighbours. JSON: a job-level
      `cyclicChains` list and/or `"cyclic": true` on a protein, RNA or DNA
      entity (every copy of it); the two are united. Not an AlphaFold 3 field.
  """

  name: str
  chains: Sequence[ProteinChain | RnaChain | DnaChain | Ligand]
  rng_seeds: Sequence[int]
  bonded_atom_pairs: Sequence[tuple[BondAtomId, BondAtomId]] | None = None
  user_ccd: str | None = None
  bonded_atom_types: Sequence[str] | None = None
  # Authored output metadata; model bond encoders retain their existing policy.
  bonded_atom_orders: Sequence[str] | None = None
  # Internal annotated-structure provenance; public JSON bonds remain explicit
  # restraints. Chai/Boltz restraint projections may omit intrinsic peptides.
  bonds_are_topology: bool = False
  residue_type_aliases: tuple[tuple[str, str], ...] = ()
  # Authored labels for host-side addressing/output; model positions may differ.
  residue_numbering: Mapping[str, Sequence[int]] | None = dataclasses.field(default=None, hash=False)
  model_residue_numbering: Mapping[str, Sequence[int]] | None = dataclasses.field(default=None, hash=False)
  _model_residue_ids: Mapping[tuple[str, int], int] = dataclasses.field(init=False, repr=False, compare=False, hash=False)
  _residue_to_seq_idx: Mapping[tuple[str, int], int] = dataclasses.field(init=False, repr=False, compare=False, hash=False)
  coordinate_template_chains: tuple[str, ...] = ()
  # Search results supplement retained coordinate targets on these chains.
  template_search_chains: tuple[str, ...] = ()
  constraints: Sequence[PocketConstraint | ContactConstraint] = ()
  crosslinks: Sequence[tuple[str, tuple[str, int], tuple[str, int]]] = ()
  cyclic_chains: Sequence[str] = ()
  # Original CCD sequence and zero-based retained indices for an annotated crop.
  # Chain IDs survive regrouping, while author labels need not be consecutive.
  protein_context: Mapping[str, ProteinContext] = dataclasses.field(default_factory=dict, hash=False)

  def __post_init__(self):
    if not self.rng_seeds:
      raise ValueError('Input must have at least one RNG seed.')

    if any(seed < 0 or seed > 2**32 - 1 for seed in self.rng_seeds):
      raise ValueError(
          f'RNG seeds must be 32-bit unsigned integers, got {self.rng_seeds}'
      )

    if not self.name.strip() or not self.sanitised_name():
      raise ValueError(
          'Input name must be non-empty and contain at least one valid'
          ' character (letters, numbers, dots, dashes, underscores).'
      )

    # Use hashable types for chains, rng_seeds, and bonded_atom_pairs.
    chains = tuple(self.chains)
    rng_seeds = tuple(self.rng_seeds)
    chain_ids: list[str] = []
    for c in chains:
      plain_id = _to_plain_str(c.id)
      if plain_id is None or not re.fullmatch(r'[A-Z]+', plain_id):
        raise ValueError(
            f'IDs must be upper case letters, got: {[ch.id for ch in chains]}'
        )
      chain_ids.append(plain_id)
    if len(set(chain_ids)) != len(chain_ids):
      raise ValueError('Input JSON contains sequences with duplicate IDs.')

    object.__setattr__(self, 'chains', chains)
    object.__setattr__(self, 'rng_seeds', rng_seeds)

    by_id = dict(zip(chain_ids, self.chains, strict=True))
    for field in ('residue_numbering', 'model_residue_numbering'):
      if (numbering := getattr(self, field)) is not None:
        normalized: dict[str, tuple[int, ...]] = {}
        for chain, ids in _iter_bounded_mapping(
            numbering,
            f'{field} must be a mapping from chain ID to residue IDs',
            f'{field}: mapping length exceeds platform limit for '
            f'{type(numbering).__name__}',
            lambda decl, actual, f=field: (
                f'{f}: mapping length {decl} does not match {actual} iterated'
                ' entries'
            ),
            max_len=len(by_id),
            max_len_error_msg=lambda decl, f=field, n=len(by_id): (
                f'{f}: mapping has {decl} chain entries, at most {n} chains'
                ' in the input'
            ),
        ):
          plain_chain = _to_plain_str(chain)
          if plain_chain is None or plain_chain not in by_id:
            raise ValueError(f'{field}: no chain {chain!r} in the input')
          if plain_chain in normalized:
            raise ValueError(f'{field}: duplicate chain {plain_chain!r}')
          expected_len = len(by_id[plain_chain])
          parsed_ids: list[int] = []
          for res_id in _iter_bounded_sequence(
              ids,
              f'{field}: residue IDs for chain {plain_chain!r} must be a'
              ' sequence of ints',
              lambda _decl, actual, f=field, c=plain_chain, exp=expected_len: (
                  f'{f}: chain {c!r} has {actual} residue IDs, expected {exp}'
              ),
              expected_len=expected_len,
              expected_len_msg=lambda decl, _actual, f=field, c=plain_chain, exp=expected_len: (
                  f'{f}: chain {c!r} has {decl} residue IDs, expected {exp}'
              ),
          ):
            plain_id = _to_plain_int(res_id)
            if plain_id is None:
              raise ValueError(
                  f'{field}: residue IDs for chain {plain_chain!r} must be a'
                  ' sequence of ints'
              )
            if not (_INT32_MIN <= plain_id <= _INT32_MAX):
              raise ValueError(
                  f'{field}: chain {plain_chain!r} has residue ID {plain_id}'
                  f' outside int32 range [{_INT32_MIN}, {_INT32_MAX}]'
              )
            parsed_ids.append(plain_id)
          ids_tuple = tuple(parsed_ids)
          if len(set(ids_tuple)) != len(ids_tuple):
            raise ValueError(
                f'{field}: chain {plain_chain!r} has duplicate residue IDs'
            )
          normalized[plain_chain] = ids_tuple
        object.__setattr__(
            self, field, _FrozenNumbering._from_normalized(normalized)
        )
    model_residue_ids: dict[tuple[str, int], int] = {}
    for chain, numbers in (self.model_residue_numbering or {}).items():
      authored_numbers = (self.residue_numbering or {}).get(chain)
      if authored_numbers is None:
        authored_numbers = range(1, len(by_id[chain]) + 1)
      for authored, model in zip(authored_numbers, numbers, strict=True):
        model_residue_ids[(chain, authored)] = model
    object.__setattr__(self, '_model_residue_ids', model_residue_ids)
    seq_idx: dict[tuple[str, int], int] = {}
    for chain, numbers in (self.residue_numbering or {}).items():
      for idx, authored in enumerate(numbers):
        seq_idx[(chain, authored)] = idx
    object.__setattr__(self, '_residue_to_seq_idx', seq_idx)

    if self.bonded_atom_pairs is not None:
      normalized_pairs: list[tuple[BondAtomId, BondAtomId]] = []
      canonical_pairs: set[tuple[BondAtomId, BondAtomId]] = set()
      for bond in _iter_bounded_sequence(
          self.bonded_atom_pairs,
          'bonded_atom_pairs must be a sequence of bond pairs, got '
          f'{type(self.bonded_atom_pairs).__name__}.',
          lambda decl, actual: (
              f'bonded_atom_pairs length {decl} does not match {actual}'
              ' iterated bond pairs.'
          ),
      ):
        bond_atoms = _materialize_sequence(
            bond,
            lambda b=bond: (
                f'Bond {b} must have 2 atoms, got {type(b).__name__}.'
            ),
            lambda _decl, _actual, b=bond: f'Bond {b} must have 2 atoms.',
            expected_len=2,
            expected_len_msg=lambda decl, _actual, b=bond: (
                f'Bond {b} must have 2 atoms, got {decl}.'
            ),
        )
        norm_atoms: list[BondAtomId] = []
        for atom in bond_atoms:
          atom_parts = _materialize_sequence(
              atom,
              lambda a=atom, b=bond: (
                  f'Atom {a} in bond {b} must have 3 components: '
                  '(chain_id: str, res_id: int, atom_name: str).'
              ),
              lambda _decl, _actual, a=atom, b=bond: (
                  f'Atom {a} in bond {b} must have 3 components: '
                  '(chain_id: str, res_id: int, atom_name: str).'
              ),
              expected_len=3,
          )
          if (
              (chain_id := _to_plain_str(atom_parts[0])) is None
              or (res_id := _to_plain_int(atom_parts[1])) is None
              or (atom_name := _to_plain_str(atom_parts[2])) is None
              or not atom_name.strip()
          ):
            raise ValueError(
                f'Atom {atom} in bond {bond} must have 3 components: '
                '(chain_id: str, res_id: int, atom_name: str).'
            )
          norm_atoms.append((chain_id, res_id, atom_name))
        for chain_id, res_id, _ in norm_atoms:
          if chain_id not in by_id:
            raise ValueError(f'Invalid chain ID(s) in bond {bond}')
          chain_obj = by_id[chain_id]
          if (
              self.residue_numbering is not None
              and chain_id in self.residue_numbering
          ):
            if (chain_id, res_id) not in seq_idx:
              raise ValueError(f'Invalid residue ID(s) in bond {bond}')
          elif not 0 < res_id <= len(chain_obj):
            raise ValueError(f'Invalid residue ID(s) in bond {bond}')
          if isinstance(chain_obj, Ligand) and chain_obj.smiles is not None:
            raise ValueError(
                f'Bond {bond} involves an unsupported SMILES ligand {chain_id}'
            )
        if norm_atoms[0] == norm_atoms[1]:
          raise ValueError(f'Bond {bond} cannot connect an atom to itself')
        pair = (norm_atoms[0], norm_atoms[1])
        canonical = pair if pair[0] <= pair[1] else (pair[1], pair[0])
        if canonical in canonical_pairs:
          raise ValueError(
              f'Bonds are not unique: {normalized_pairs + [pair]}'
          )
        canonical_pairs.add(canonical)
        normalized_pairs.append(pair)
      object.__setattr__(self, 'bonded_atom_pairs', tuple(normalized_pairs))

    if self.bonded_atom_types is not None:
      expected_bonds = len(self.bonded_atom_pairs or ())
      raw_types = _materialize_sequence(
          self.bonded_atom_types,
          'Bond types must be a sequence of strings',
          'Bond types must match bonded atom pairs',
          expected_len=expected_bonds,
      )
      bond_types: list[str] = []
      for value in raw_types:
        plain_type = _to_plain_str(value)
        if plain_type is None or plain_type not in _VALID_BOND_TYPES:
          raise ValueError('Unsupported bond type')
        bond_types.append(plain_type)
      object.__setattr__(self, 'bonded_atom_types', tuple(bond_types))

    if self.bonded_atom_orders is not None:
      expected_bonds = len(self.bonded_atom_pairs or ())
      raw_orders = _materialize_sequence(
          self.bonded_atom_orders,
          'Bond orders must be a sequence of strings',
          'Bond orders must match bonded atom pairs',
          expected_len=expected_bonds,
      )
      orders: list[str] = []
      for value in raw_orders:
        plain_order = _to_plain_str(value)
        if plain_order is None:
          raise ValueError('Unsupported bond order')
        lower = plain_order.lower()
        if lower not in _VALID_BOND_ORDERS:
          raise ValueError('Unsupported bond order')
        orders.append(lower)
      object.__setattr__(self, 'bonded_atom_orders', tuple(orders))

    object.__setattr__(self, 'constraints', tuple(self.constraints))
    cyclic: set[str] = set()
    for chain_id in _iter_bounded_sequence(
        self.cyclic_chains,
        'cyclicChains must be a list of chain ids',
        allow_set=True,
    ):
      plain_chain_id = _to_plain_str(chain_id)
      if plain_chain_id is None:
        raise ValueError(f'cyclicChains: chain id {chain_id!r} must be a string')
      if plain_chain_id not in by_id:
        raise ValueError(f'cyclicChains: no chain {chain_id!r} in the input')
      if isinstance(by_id[plain_chain_id], Ligand):
        raise ValueError(
            f'cyclicChains: chain {plain_chain_id!r} is a ligand; only a protein, RNA'
            ' or DNA chain can be cyclic')
      cyclic.add(plain_chain_id)
    # chain order, so two spellings of one job compare equal
    object.__setattr__(self, 'cyclic_chains',
                       tuple(cid for cid in chain_ids if cid in cyclic))
    lengths = {
        cid: (len(c.sequence) if hasattr(c, 'sequence') else None)
        for cid, c in zip(chain_ids, self.chains, strict=True)
    }

    def _check(tok, what):
      if tok[0] not in lengths:
        raise ValueError(f'{what}: no chain {tok[0]!r} in the input')
      n = lengths[tok[0]]
      if isinstance(tok[1], bool) or not isinstance(tok[1], int) or tok[1] < 1:
        raise ValueError(
            f'{what}: residue {tok[1]} must be a positive integer for chain {tok[0]!r}'
        )
      if n is not None and tok[1] > n:
        raise ValueError(f'{what}: residue {tok[1]} is beyond chain {tok[0]!r} ({n} residues)')
    for k, c in enumerate(self.constraints):
      d = c.max_distance
      if (isinstance(d, bool) or not isinstance(d, (int, float))
          or not math.isfinite(d) or not 0 < float(d) <= 3.4028234663852886e38):
        raise ValueError(
            f'constraints[{k}]: maxDistance must be a finite positive float32 number of Angstrom, got {d!r}'
        )
      if isinstance(c, PocketConstraint):
        _check((c.binder, 1), f'constraints[{k}] binder')
        for t in c.contacts:
          _check(t, f'constraints[{k}] pocket residue')
      else:
        _check(c.token1, f'constraints[{k}] token1')
        _check(c.token2, f'constraints[{k}] token2')

    if self.user_ccd is not None:
      for component_name, component_cif in cif_dict.parse_multi_data_cif(
          self.user_ccd
      ).items():
        _validate_user_ccd_keys(component_cif.keys(), component_name)

  @property
  def protein_chains(self) -> Sequence[ProteinChain]:
    return [chain for chain in self.chains if isinstance(chain, ProteinChain)]

  @property
  def rna_chains(self) -> Sequence[RnaChain]:
    return [chain for chain in self.chains if isinstance(chain, RnaChain)]

  @property
  def dna_chains(self) -> Sequence[DnaChain]:
    return [chain for chain in self.chains if isinstance(chain, DnaChain)]

  @property
  def ligands(self) -> Sequence[Ligand]:
    return [chain for chain in self.chains if isinstance(chain, Ligand)]

  def expand_crosslinks(
      self, ccd: chemical_components.Ccd | None = None, remove_overlapping: bool = True
  ) -> tuple[Self, list[tuple[str, tuple[str, int], tuple[str, int]]]]:
    """-> (this input with each crosslink a ligand chain and two bonds, the pairs dropped as overlapping).

    Through the JSON, so the expanded input is exactly what that JSON would load as."""
    if not self.crosslinks:
      return self, []
    raw = json.loads(self.to_json())
    raw, dropped = crosslinks_lib.expand_json(
        raw, ccd or chemical_components.Ccd(user_ccd=self.user_ccd), remove_overlapping)
    expanded = Input.from_json(json.dumps(raw))
    # JSON addresses polymers by sequence position. Restore authored atom
    # addresses and all structural provenance after adding the linker chains.
    def authored(atom):
      chain, residue, name = atom
      numbers = (self.residue_numbering or {}).get(chain)
      return (chain, numbers[residue - 1] if numbers is not None else residue, name)
    original = {c.id: c for c in self.chains}
    return dataclasses.replace(
        self, chains=[original.get(c.id, c) for c in expanded.chains],
        bonded_atom_pairs=tuple(tuple(authored(a) for a in pair) for pair in expanded.bonded_atom_pairs or ()),
        bonded_atom_types=expanded.bonded_atom_types, bonded_atom_orders=expanded.bonded_atom_orders,
        user_ccd=expanded.user_ccd, crosslinks=(),
    ), dropped

  def sanitised_name(self) -> str:
    """Returns sanitised version of the name that can be used as a filename."""
    spaceless_name = self.name.replace(' ', '_')
    allowed_chars = set(string.ascii_letters + string.digits + '_-.')
    return ''.join(l for l in spaceless_name if l in allowed_chars)

  @classmethod
  def from_alphafoldserver_fold_job(cls, fold_job: Mapping[str, Any]) -> Self:
    """Constructs Input from an AlphaFoldServer fold job."""

    # Validate the fold job has the correct format.
    _validate_keys(
        fold_job.keys(),
        {'name', 'modelSeeds', 'sequences', 'dialect', 'version'},
    )
    if 'dialect' not in fold_job and 'version' not in fold_job:
      dialect = ALPHAFOLDSERVER_JSON_DIALECT
      version = ALPHAFOLDSERVER_JSON_VERSION
    elif 'dialect' in fold_job and 'version' in fold_job:
      dialect = fold_job['dialect']
      version = fold_job['version']
    else:
      raise ValueError(
          'AlphaFold Server input JSON must either contain both `dialect` and'
          ' `version` fields, or neither. If neither is specified, it is'
          f' assumed that `dialect="{ALPHAFOLDSERVER_JSON_DIALECT}"` and'
          f' `version="{ALPHAFOLDSERVER_JSON_VERSION}"`.'
      )

    if dialect != ALPHAFOLDSERVER_JSON_DIALECT:
      raise ValueError(
          f'AlphaFold Server input JSON has unsupported dialect: {dialect}, '
          f'expected {ALPHAFOLDSERVER_JSON_DIALECT}.'
      )

    # For now, there is only one AlphaFold Server JSON version.
    if version != ALPHAFOLDSERVER_JSON_VERSION:
      raise ValueError(
          f'AlphaFold Server input JSON has unsupported version: {version}, '
          f'expected {ALPHAFOLDSERVER_JSON_VERSION}.'
      )

    # Parse the chains.
    chains = []
    for sequence in fold_job['sequences']:
      if 'proteinChain' in sequence:
        for _ in range(sequence['proteinChain'].get('count', 1)):
          chains.append(
              ProteinChain.from_alphafoldserver_dict(
                  sequence['proteinChain'],
                  seq_id=mmcif_lib.int_id_to_str_id(len(chains) + 1),
              )
          )
      elif 'rnaSequence' in sequence:
        for _ in range(sequence['rnaSequence'].get('count', 1)):
          chains.append(
              RnaChain.from_alphafoldserver_dict(
                  sequence['rnaSequence'],
                  seq_id=mmcif_lib.int_id_to_str_id(len(chains) + 1),
              )
          )
      elif 'dnaSequence' in sequence:
        for _ in range(sequence['dnaSequence'].get('count', 1)):
          chains.append(
              DnaChain.from_alphafoldserver_dict(
                  sequence['dnaSequence'],
                  seq_id=mmcif_lib.int_id_to_str_id(len(chains) + 1),
              )
          )
      elif 'ion' in sequence:
        for _ in range(sequence['ion'].get('count', 1)):
          chains.append(
              Ligand.from_alphafoldserver_dict(
                  sequence['ion'],
                  seq_id=mmcif_lib.int_id_to_str_id(len(chains) + 1),
              )
          )
      elif 'ligand' in sequence:
        for _ in range(sequence['ligand'].get('count', 1)):
          chains.append(
              Ligand.from_alphafoldserver_dict(
                  sequence['ligand'],
                  seq_id=mmcif_lib.int_id_to_str_id(len(chains) + 1),
              )
          )
      else:
        raise ValueError(f'Unknown sequence type: {sequence}')

    if 'modelSeeds' in fold_job and fold_job['modelSeeds']:
      rng_seeds = [int(seed) for seed in fold_job['modelSeeds']]
    else:
      rng_seeds = [_sample_rng_seed()]

    return cls(name=fold_job['name'], chains=chains, rng_seeds=rng_seeds)

  @classmethod
  def from_json(
      cls, json_str: str, json_path: epath.PathLike | None = None
  ) -> Self:
    """Loads the input from the AlphaFold JSON string."""
    raw_json = json.loads(json_str)

    _validate_keys(
        raw_json.keys(),
        {
            'dialect',
            'version',
            'name',
            'modelSeeds',
            'sequences',
            'bondedAtomPairs',
            'bondedAtomTypes',
            'bondedAtomOrders',
            'userCCD',
            'userCCDPath',
            'constraints',
            'crosslinks',
            'cyclicChains',
        },
    )

    if 'dialect' not in raw_json or 'version' not in raw_json:
      raise ValueError(
          'AlphaFold 3 input JSON must contain `dialect` and `version` fields.'
      )

    if raw_json['dialect'] != JSON_DIALECT:
      raise ValueError(
          'AlphaFold 3 input JSON has unsupported dialect:'
          f' {raw_json["dialect"]}, expected {JSON_DIALECT}.'
      )

    if raw_json['version'] not in JSON_VERSIONS:
      raise ValueError(
          'AlphaFold 3 input JSON has unsupported version:'
          f' {raw_json["version"]}, expected one of {JSON_VERSIONS}.'
      )

    if 'sequences' not in raw_json:
      raise ValueError('AlphaFold 3 input JSON does not contain any sequences.')

    if 'modelSeeds' not in raw_json or not raw_json['modelSeeds']:
      raise ValueError(
          'AlphaFold 3 input JSON must specify at least one rng seed in'
          ' `modelSeeds`.'
      )

    sequences = raw_json['sequences']

    # Make sure sequence IDs are all set.
    raw_sequence_ids = [next(iter(s.values())).get('id') for s in sequences]
    if all(raw_sequence_ids):
      sequence_ids = []
      for sequence_id in raw_sequence_ids:
        if isinstance(sequence_id, list):
          sequence_ids.append(sequence_id)
        else:
          sequence_ids.append([sequence_id])
    else:
      raise ValueError(
          'AlphaFold 3 input JSON contains sequences with unset IDs.'
      )

    chains = []
    contexts = {}
    cyclic_chains = []
    raw_cyclic = raw_json.get('cyclicChains')
    if raw_cyclic is not None:
      if not issubclass(type(raw_cyclic), list):
        raise ValueError('cyclicChains must be a list of chain ids')
      cyclic_chains.extend(raw_cyclic)
    for seq_ids, sequence in zip(sequence_ids, sequences, strict=True):
      if len(sequence) != 1:
        raise ValueError(f'Chain {seq_ids} has more than 1 sequence.')
      # `"cyclic": true` on an entity (this fork, as Boltz writes it): every
      # copy of it is cyclic. Taken off before the entity's own key check.
      kind, body = next(iter(sequence.items()))
      if isinstance(body, dict) and 'cyclic' in body:
        body = dict(body)
        flag = body.pop('cyclic')
        sequence = {kind: body}
        if flag is not None:
          if not isinstance(flag, bool):
            raise ValueError(f'Chain {seq_ids}: cyclic must be true or false')
          if flag and kind == 'ligand':
            raise ValueError(
                f'Chain {seq_ids} is a ligand; only a protein, RNA or DNA'
                ' chain can be cyclic')
          if flag:
            cyclic_chains.extend(seq_ids)
      has_context = 'protein' in sequence and 'proteinContext' in sequence['protein']
      if has_context:
        context = sequence['protein'].pop('proteinContext')
      for seq_id in seq_ids:
        if 'protein' in sequence:
          chain = ProteinChain.from_dict(sequence, json_path, seq_id)
          if has_context:
            contexts[seq_id] = parse_protein_context(chain, context)
          chains.append(chain)
        elif 'rna' in sequence:
          chains.append(RnaChain.from_dict(sequence, json_path, seq_id))
        elif 'dna' in sequence:
          chains.append(DnaChain.from_dict(sequence, seq_id=seq_id))
        elif 'ligand' in sequence:
          chains.append(Ligand.from_dict(sequence, seq_id=seq_id))
        else:
          raise ValueError(f'Unknown sequence type: {sequence}')

    bonded_atom_pairs = None
    if (bonds := raw_json.get('bondedAtomPairs')) is not None:
      if not issubclass(type(bonds), (list, tuple)):
        raise ValueError(
            f'bondedAtomPairs must be a list of bond pairs, got {type(bonds).__name__}.'
        )
      if bonds:
        bonded_atom_pairs = bonds

    user_ccd = raw_json.get('userCCD')
    user_ccd_path = raw_json.get('userCCDPath')
    if user_ccd and user_ccd_path:
      raise ValueError('Only one of userCCD/userCCDPath can be set.')
    if user_ccd and len(user_ccd) < 256 and epath.Path(user_ccd).exists():
      raise ValueError('Set the user CCD path using the "userCCDPath" field.')
    elif user_ccd_path:
      user_ccd = _read_file(path=user_ccd_path, json_path=json_path)

    return cls(
        name=raw_json['name'],
        chains=chains,
        rng_seeds=[int(seed) for seed in raw_json['modelSeeds']],
        bonded_atom_pairs=bonded_atom_pairs,
        user_ccd=user_ccd,
        bonded_atom_types=raw_json.get('bondedAtomTypes'),
        bonded_atom_orders=raw_json.get('bondedAtomOrders'),
        protein_context=contexts,
        constraints=tuple(_parse_constraint(c, i) for i, c in enumerate(raw_json.get('constraints') or [])),
        crosslinks=tuple(crosslinks_lib.flat(raw_json.get('crosslinks') or [])),
        cyclic_chains=tuple(cyclic_chains),
    )

  @classmethod
  def from_mmcif(
      cls, mmcif_str: str, ccd: chemical_components.Ccd, *,
      strict_polymer_types: bool = False,
      fix_mse_residues: bool = True,
  ) -> Self:
    """Loads the input from an mmCIF string.

    WARNING: Since rng seeds are not stored in mmCIFs, an rng seed is sampled
    in the returned `Input`.

    Args:
      mmcif_str: The mmCIF string.
      ccd: The chemical components dictionary.
      fix_mse_residues: Whether to replace selenomethionine with methionine.
      strict_polymer_types: Preserve declared D-peptides,
        rejecting any other polymer type unsupported by the input classes.

    Returns:
      The input in an Input format.
    """

    struc = structure.from_mmcif(
        mmcif_str,
        fix_mse_residues=fix_mse_residues,
        # Fix arginine atom names. This is not needed since the input discards
        # any atom-level data, but kept for consistency with the paper.
        fix_arginines=True,
        # Fix unknown DNA residues to the correct unknown DNA residue type.
        fix_unknown_dna=True,
        # Do not include water molecules.
        include_water=False,
        # The annotated converter preserves declared polymer chemistry explicitly.
        include_other=strict_polymer_types,
        # Include the specific bonds defined in the mmCIF bond table, e.g.
        # covalent bonds for PTMs.
        include_bonds=True,
    )

    # Create default bioassembly, expanding structures implied by stoichiometry.
    struc = struc.generate_bioassembly(None)

    sequences = struc.chain_single_letter_sequence(
        include_missing_residues=True
    )
    # Per-chain res_id (label_seq_id), aligned 1:1 with `sequences` above (same
    # include_missing_residues). Captured so gaps in the input numbering (e.g. a
    # crop) survive the sequence-only Input round-trip into `residue_index`.
    res_ids_by_chain = {
        chain: struc.residues_table.id[struc.residues_table.chain_key == key]
        for chain, key in zip(struc.chains_table.id, struc.chains_table.key, strict=True)
    }

    chains = []
    residue_numbering: dict[str, Sequence[int]] = {}

    def _record_residue_numbering(chain_id: str) -> None:
      chain_res_ids = [int(res_id) for res_id in res_ids_by_chain[chain_id]]
      # res_id -> position lookup (to_structure) and relpos both require
      # unique numbering within a chain; fail loudly rather than mis-map.
      if len(set(chain_res_ids)) != len(chain_res_ids):
        raise ValueError(
            f'Chain {chain_id} has duplicate residue IDs {chain_res_ids};'
            ' residue numbering (e.g. from insertion codes) must be unique.'
        )
      # Only record numbering that departs from the implicit default: a
      # chain absent from the mapping already means contiguous 1..N (see
      # the `residue_numbering` docstring). Recording the default
      # explicitly made from_mmcif(x.to_structure()) != x for every Input
      # built without residue_numbering, since __eq__ compares the field.
      if chain_res_ids != list(range(1, len(chain_res_ids) + 1)):
        residue_numbering[chain_id] = chain_res_ids

    for chain_id, chain_type in zip(
        struc.chains_table.id, struc.chains_table.type
    ):
      sequence = sequences[chain_id]

      if chain_type in mmcif_names.NON_POLYMER_CHAIN_TYPES:
        residues = list(struc.chain_res_name_sequence()[chain_id])
        if all(ccd.get(res) is not None for res in residues):
          chains.append(Ligand(id=chain_id, ccd_ids=residues))
        elif len(residues) == 1:
          comp_name = residues[0]
          comps = struc.chemical_components_data
          if comps is None:
            raise ValueError(
                'Missing mmCIF chemical components data - this is required for '
                f'a non-CCD ligand {comp_name} defined using SMILES string.'
            )
          chains.append(
              Ligand(id=chain_id, smiles=comps.chem_comp[comp_name].pdbx_smiles)
          )
        else:
          raise ValueError(
              'Multi-component ligand must be defined using CCD IDs, defining'
              ' using SMILES is supported only for single-component ligands. '
              f'Got {residues}'
          )
        _record_residue_numbering(chain_id)
      else:
        is_protein = chain_type == mmcif_names.PROTEIN_CHAIN or (
            strict_polymer_types
            and chain_type == mmcif_names.POLYPEPTIDE_D_CHAIN
        )
        if not (
            is_protein
            or chain_type == mmcif_names.RNA_CHAIN
            or chain_type == mmcif_names.DNA_CHAIN
        ):
          if strict_polymer_types:
            raise ValueError(
                f'Unsupported polymer type {chain_type!r} in chain {chain_id}'
            )
          continue

        residues = struc.chain_res_name_sequence()[chain_id]
        fixed = struc.chain_res_name_sequence(
            fix_non_standard_polymer_res=True
        )[chain_id]
        modifications = [
            (orig, i + 1)
            for i, (orig, fixed) in enumerate(zip(residues, fixed, strict=True))
            if orig != fixed
        ]

        _record_residue_numbering(chain_id)

        if is_protein:
          chains.append(
              ProteinChain(id=chain_id, sequence=sequence, ptms=modifications)
          )
        elif chain_type == mmcif_names.RNA_CHAIN:
          chains.append(
              RnaChain(
                  id=chain_id, sequence=sequence, modifications=modifications
              )
          )
        elif chain_type == mmcif_names.DNA_CHAIN:
          chains.append(
              DnaChain(
                  id=chain_id, sequence=sequence, modifications=modifications
              )
          )

    bonded_atom_pairs = []
    seen_bonds: set[tuple[BondAtomId, BondAtomId]] = set()
    chain_ids = {c.id for c in chains}
    for atom_a, atom_b, _ in struc.iter_bonds():
      if atom_a['chain_id'] in chain_ids and atom_b['chain_id'] in chain_ids:
        beg = (
            str(atom_a['chain_id']),
            int(atom_a['res_id']),
            str(atom_a['atom_name']),
        )
        end = (
            str(atom_b['chain_id']),
            int(atom_b['res_id']),
            str(atom_b['atom_name']),
        )
        canonical = (beg, end) if beg <= end else (end, beg)
        if canonical not in seen_bonds:
          seen_bonds.add(canonical)
          bonded_atom_pairs.append((beg, end))

    return cls(
        name=struc.name,
        chains=chains,
        # mmCIFs don't store rng seeds, so we need to sample one here.
        rng_seeds=[_sample_rng_seed()],
        bonded_atom_pairs=bonded_atom_pairs or None,
        residue_numbering=residue_numbering or None,
    )

  @property
  def covalent_bond_pairs(self):
    """Declared links that can remove covalent leaving groups."""
    pairs = tuple(self.bonded_atom_pairs or ())
    return pairs if self.bonded_atom_types is None else tuple(
        pair for pair, kind in zip(pairs, self.bonded_atom_types, strict=True)
        if kind != 'metalc')

  def authored_residue_id(self, chain: str, position: int) -> int:
    """Map a 1-based polymer sequence position to its authored residue ID."""
    numbers = (self.residue_numbering or {}).get(chain)
    return int(numbers[position - 1]) if numbers is not None else int(position)

  def model_residue_id(self, chain: str, residue: int) -> int:
    """Map an authored residue ID to its model position, retaining crop gaps."""
    return self._model_residue_ids.get((chain, residue), residue)

  def to_structure(self, ccd: chemical_components.Ccd) -> structure.Structure:
    """Converts Input to a Structure.

    WARNING: This method does not preserve the rng seeds.

    Args:
      ccd: The chemical components dictionary.

    Returns:
      The input in a structure.Structure format.
    """
    ids: list[str] = []
    sequences: list[str] = []
    poly_types: list[str] = []
    formats: list[structure.SequenceFormat] = []

    for chain in self.chains:
      ids.append(chain.id)
      match chain:
        case ProteinChain():
          sequences.append('(' + ')('.join(chain.to_ccd_sequence()) + ')')
          poly_types.append(mmcif_names.PROTEIN_CHAIN)
          formats.append(structure.SequenceFormat.CCD_CODES)
        case RnaChain():
          sequences.append('(' + ')('.join(chain.to_ccd_sequence()) + ')')
          poly_types.append(mmcif_names.RNA_CHAIN)
          formats.append(structure.SequenceFormat.CCD_CODES)
        case DnaChain():
          sequences.append('(' + ')('.join(chain.to_ccd_sequence()) + ')')
          poly_types.append(mmcif_names.DNA_CHAIN)
          formats.append(structure.SequenceFormat.CCD_CODES)
        case Ligand():
          if chain.ccd_ids is not None:
            sequences.append('(' + ')('.join(chain.ccd_ids) + ')')
            if len(chain.ccd_ids) == 1:
              poly_types.append(mmcif_names.NON_POLYMER_CHAIN)
            else:
              poly_types.append(mmcif_names.BRANCHED_CHAIN)
            formats.append(structure.SequenceFormat.CCD_CODES)
          elif chain.smiles is not None:
            # Convert to `<unique ligand ID>:<smiles>` format that is expected
            # by structure.from_sequences_and_bonds.
            # SHARED_SMILES_LIGAND_NAMES (helixfold3): copies of one SMILES are one component, so one entity
            name = chain.id if not SHARED_SMILES_LIGAND_NAMES else next(
                c.id for c in self.chains if isinstance(c, Ligand) and c.smiles == chain.smiles)
            sequences.append(f'LIG_{name}:{chain.smiles}')
            poly_types.append(mmcif_names.NON_POLYMER_CHAIN)
            formats.append(structure.SequenceFormat.LIGAND_SMILES)
          else:
            raise ValueError('Ligand must have one of CCD ID or SMILES set.')

    # res_id -> 0-based position within a chain. bonded_atom_pairs reference
    # residues by res_id, which is contiguous 1..N unless residue_numbering
    # carries gaps; in that case map through the numbering rather than assuming
    # res_id - 1 == position.
    def _res_position(chain_id: str, res_id: int) -> int:
      if self.residue_numbering is None or chain_id not in self.residue_numbering:
        return res_id - 1
      pos = self._residue_to_seq_idx.get((chain_id, res_id))
      if pos is None:
        raise ValueError(f'{res_id} is not in residue_numbering for chain {chain_id}')
      return pos

    # Remap bond chain IDs from chain IDs to chain indices and convert to
    # 0-based residue indexing.
    bonded_atom_pairs = []
    chain_indices = {cid: i for i, cid in enumerate(ids)}
    if self.bonded_atom_pairs is not None:
      for bond_beg, bond_end in self.bonded_atom_pairs:
        bonded_atom_pairs.append((
            (
                chain_indices[bond_beg[0]],
                _res_position(bond_beg[0], bond_beg[1]),
                bond_beg[2],
            ),
            (
                chain_indices[bond_end[0]],
                _res_position(bond_end[0], bond_end[1]),
                bond_end[2],
            ),
        ))

    result = structure.from_sequences_and_bonds(
        sequences=sequences,
        chain_types=poly_types,
        sequence_formats=formats,
        chain_ids=ids,
        bonded_atom_pairs=bonded_atom_pairs,
        ccd=ccd,
        name=self.sanitised_name(),
        bond_type=mmcif_names.COVALENT_BOND,
        release_date=None,
    )
    if self.bonded_atom_types is not None:
      bond_types = result.bonds.type.copy()
      bond_types[:] = self.bonded_atom_types
      result = result.copy_and_update(
          bonds=result.bonds.copy_and_update(type=bond_types))
    if self.residue_numbering:
      numbering = result.residues_table.id.copy()
      for chain, key in zip(result.chains_table.id, result.chains_table.key, strict=True):
        if chain in self.residue_numbering:
          numbering[result.residues_table.chain_key == key] = self.residue_numbering[chain]
      result = result.copy_and_update_residues(res_id=numbering)
    return result

  def to_json(self) -> str:
    """Serialize ColabFold JSON; typed bonds are extensions to stock AF3 JSON."""
    # Group only consecutive identical chains to preserve chain order on a JSON
    # round-trip (chain order determines token order and mmCIF ID assignment).
    sequences = []
    for _, group in itertools.groupby(
        self.chains, key=lambda c: (c.hash_without_id(), self.protein_context.get(c.id))
    ):
      chains = list(group)
      seq_id = [c.id for c in chains] if len(chains) > 1 else chains[0].id
      entry = chains[0].to_dict(seq_id=seq_id)
      if chains[0].id in self.protein_context:
        residues, indices = self.protein_context[chains[0].id]
        entry['protein']['proteinContext'] = dict(residues=residues, indices=indices)
      sequences.append(entry)

    def json_atom(atom: BondAtomId) -> BondAtomId:
      chain_id, res_id, atom_name = atom
      if self.residue_numbering is not None and chain_id in self.residue_numbering:
        pos = self._residue_to_seq_idx.get((chain_id, res_id))
        if pos is None:
          raise ValueError(f'{res_id} is not in residue_numbering for chain {chain_id}')
        res_id = pos + 1
      return chain_id, res_id, atom_name

    bonded_atom_pairs = self.bonded_atom_pairs
    if bonded_atom_pairs is not None:
      bonded_atom_pairs = tuple(
          (json_atom(a), json_atom(b)) for a, b in bonded_atom_pairs
      )

    alphafold_json = json.dumps(
        {
            'dialect': JSON_DIALECT,
            'version': JSON_VERSION,
            'name': self.name,
            'sequences': sequences,
            'modelSeeds': self.rng_seeds,
            'bondedAtomPairs': bonded_atom_pairs,
            **({'bondedAtomTypes': self.bonded_atom_types}
               if self.bonded_atom_types is not None else {}),
            **({'bondedAtomOrders': self.bonded_atom_orders}
               if self.bonded_atom_orders is not None else {}),
            'userCCD': self.user_ccd,
            # written only when present, so an input without them serialises as before
            **({'constraints': [c.to_dict() for c in self.constraints]} if self.constraints else {}),
            **({'crosslinks': crosslinks_lib.regroup(self.crosslinks)} if self.crosslinks else {}),
            **({'cyclicChains': list(self.cyclic_chains)} if self.cyclic_chains else {}),
        },
        indent=2,
    )
    # Remove newlines from the query/template indices arrays. We match the
    # queryIndices/templatesIndices with a non-capturing group. We then match
    # the entire region between the square brackets by looking for lines
    # containing only whitespace, number, or a comma.
    return re.sub(
        r'("(?:queryIndices|templateIndices)": \[)([\s\n\d,]+)(\],?)',
        lambda mtch: mtch[1] + re.sub(r'\n\s+', ' ', mtch[2].strip()) + mtch[3],
        alphafold_json,
    )

  def fill_missing_fields(self) -> Self:
    """Fill missing MSA and template fields with default values."""
    with_missing_fields = [
        c.fill_missing_fields()
        if isinstance(c, (ProteinChain, RnaChain))
        else c
        for c in self.chains
    ]
    return dataclasses.replace(self, chains=with_missing_fields)

  def with_multiple_seeds(self, num_seeds: int) -> Self:
    """Returns a copy of the input with num_seeds rng seeds."""
    if num_seeds <= 1:
      raise ValueError('Number of seeds must be greater than 1.')
    if len(self.rng_seeds) != 1:
      raise ValueError('Input must have one rng seed to set multiple seeds.')

    return dataclasses.replace(
        self,
        rng_seeds=list(range(self.rng_seeds[0], self.rng_seeds[0] + num_seeds)),
    )


def load_fold_inputs_from_path(json_path: epath.PathLike) -> Iterator[Input]:
  """Loads multiple fold inputs from a JSON string."""
  json_path = epath.Path(json_path)
  json_str = json_path.read_text()

  # Parse the JSON string, so we can detect its format.
  raw_json = json.loads(json_str)

  if isinstance(raw_json, list):
    # AlphaFold Server JSON.
    logging.info('Loading %d fold jobs from %s', len(raw_json), json_path)
    for fold_job_idx, fold_job in enumerate(raw_json):
      try:
        yield Input.from_alphafoldserver_fold_job(fold_job)
      except ValueError as e:
        raise ValueError(
            f'Failed to load fold job {fold_job_idx} from {json_path}'
            f' (AlphaFold Server dialect): {e}'
        ) from e
  else:
    # AlphaFold 3 JSON.
    try:
      yield Input.from_json(json_str, json_path)
    except ValueError as e:
      raise ValueError(
          f'Failed to load input from {json_path} (AlphaFold 3 dialect): {e}'
      ) from e


def load_fold_inputs_from_dir(input_dir: epath.PathLike) -> Iterator[Input]:
  """Loads multiple fold inputs from all JSON files in a given input_dir.

  Args:
    input_dir: The directory containing the JSON files.

  Yields:
    The fold inputs from all JSON files in the input directory.
  """
  input_dir = epath.Path(input_dir)
  for file_path in sorted(input_dir.glob('*.json')):
    if not file_path.is_file():
      continue

    yield from load_fold_inputs_from_path(file_path)
