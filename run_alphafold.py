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

"""AlphaFold 3 structure prediction script.

AlphaFold 3 source code is licensed under Apache License, Version 2.0. To view a
copy of this license, visit http://www.apache.org/licenses/LICENSE-2.0

To request access to the AlphaFold 3 model parameters, follow the process set
out at https://github.com/google-deepmind/alphafold3. You may only use these
if received directly from Google. Use is subject to terms of use available at
https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md
"""

from collections.abc import Callable, Sequence
import json
import csv
import dataclasses
import datetime
import enum
import functools
import io
import logging
import math
import os
import pickle
import pathlib
import sys

# Reuse this module if an embedding caller imports the RFD4 compatibility API.
if __name__ == "__main__":
  sys.modules["run_alphafold"] = sys.modules[__name__]

# Silence tokamax CPU-fallback errors before any other imports fire them.
# tokamax logs at ERROR when a GPU kernel isn't available, then falls back
# silently — these are not real errors on CPU-only machines.
logging.getLogger('tokamax').setLevel(logging.CRITICAL)
import shutil
import string
import textwrap
import threading
import time
from typing import overload
import warnings

from absl import app
from absl import flags
from absl import logging as absl_logging
from alphafold3.common import crosslinks as crosslinks_lib
from alphafold3.common import folding_input
from alphafold3.common import resources
from alphafold3.constants import chemical_components
from alphafold3.constants import decoded_ccd
import alphafold3.cpp
from alphafold3.data import featurisation
from alphafold3.data import pipeline
from alphafold3.data.tools import shards
from alphafold3.model import config_factory
from alphafold3.model import features
from alphafold3.model import model_config
from alphafold3.model import model
from alphafold3.model import model_registry
from alphafold3.model.pipeline import model_features
from alphafold3.model.components import platform as _platform
from alphafold3.model import params
from alphafold3.common.output_cif import finalize_prediction_cif, finalize_prediction_cif_dict
from alphafold3.model import post_processing
from alphafold3.model import weights
from alphafold3.model.components import utils
from etils import epath
import haiku as hk
# Suppress "Unable to initialize backend 'tpu'" at JAX import time.
logging.getLogger('jax._src.xla_bridge').setLevel(logging.ERROR)
# Suppress XLA C++ delay-kernel timing noise (cuda_timer.cc).
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
import jax
from jax import numpy as jnp
import numpy as np
import tokamax

_HOME_DIR = epath.Path('~').expanduser()
_DEFAULT_MODEL_DIR = _HOME_DIR / 'models'
_DEFAULT_DB_DIR = _HOME_DIR / 'public_databases'


@enum.unique
class JaxBackend(enum.StrEnum):
  AUTO = enum.auto()
  CPU = enum.auto()
  GPU = enum.auto()
  TPU = enum.auto()
  MPS = enum.auto()  # Apple Metal Performance Shaders (MPS).


# Input and output paths.
_JSON_PATH = epath.DEFINE_path(
    'json_path',
    None,
    'Path to the input JSON file.',
)
_CIF_PATH = epath.DEFINE_path(
    'cif_path', None, 'Path to an annotated structural CIF or a JSON-mode CIF request.',
)
_INPUT_DIR = epath.DEFINE_path(
    'input_dir',
    None,
    'Path to the directory containing input JSON files.',
)
_OUTPUT_DIR = epath.DEFINE_path(
    'output_dir',
    None,
    'Path to a directory where the results will be saved.',
)
MODEL_DIR = epath.DEFINE_path(
    'model_dir',
    None,
    'Path to the model to use for inference. Defaults to $HOME/models for'
    ' AlphaFold 3 itself, and to a per-model cache directory for the ported'
    ' models, whose converted weights are fetched on first use.',
)
_DOWNLOAD_WEIGHTS = flags.DEFINE_bool(
    'download_weights',
    True,
    'Whether a ported model whose weights are not in --model_dir may fetch the'
    ' published conversion. Never applies to AlphaFold 3 itself, whose'
    ' parameters must be requested from Google DeepMind.',
)

# Control which stages to run.
_RUN_DATA_PIPELINE = flags.DEFINE_bool(
    'run_data_pipeline',
    True,
    'Whether to run the data pipeline on the fold inputs.',
)
_RUN_INFERENCE = flags.DEFINE_bool(
    'run_inference',
    True,
    'Whether to run inference on the fold inputs.',
)

# Binary paths.
_JACKHMMER_BINARY_PATH = flags.DEFINE_string(
    'jackhmmer_binary_path',
    shutil.which('jackhmmer'),
    'Path to the Jackhmmer binary.',
)
_NHMMER_BINARY_PATH = flags.DEFINE_string(
    'nhmmer_binary_path',
    shutil.which('nhmmer'),
    'Path to the Nhmmer binary.',
)
_HMMALIGN_BINARY_PATH = flags.DEFINE_string(
    'hmmalign_binary_path',
    shutil.which('hmmalign'),
    'Path to the Hmmalign binary.',
)
_HMMSEARCH_BINARY_PATH = flags.DEFINE_string(
    'hmmsearch_binary_path',
    shutil.which('hmmsearch'),
    'Path to the Hmmsearch binary.',
)
_HMMBUILD_BINARY_PATH = flags.DEFINE_string(
    'hmmbuild_binary_path',
    shutil.which('hmmbuild'),
    'Path to the Hmmbuild binary.',
)

# Database paths.
DB_DIR = flags.DEFINE_multi_string(
    'db_dir',
    (_DEFAULT_DB_DIR.as_posix(),),
    'Path to the directory containing the databases. Can be specified multiple'
    ' times to search multiple directories in order.',
)
_SMALL_BFD_DATABASE_PATH = flags.DEFINE_string(
    'small_bfd_database_path',
    '${DB_DIR}/bfd-first_non_consensus_sequences.fasta',
    'Small BFD database path, used for protein MSA search.',
)
_SMALL_BFD_Z_VALUE = flags.DEFINE_integer(
    'small_bfd_z_value',
    None,
    'The Z-value representing the database size in number of sequences for'
    ' E-value calculation. Must be set for sharded databases.',
    lower_bound=0,
)
_MGNIFY_DATABASE_PATH = flags.DEFINE_string(
    'mgnify_database_path',
    '${DB_DIR}/mgy_clusters_2022_05.fa',
    'Mgnify database path, used for protein MSA search.',
)
_MGNIFY_Z_VALUE = flags.DEFINE_integer(
    'mgnify_z_value',
    None,
    'The Z-value representing the database size in number of sequences for'
    ' E-value calculation. Must be set for sharded databases.',
    lower_bound=0,
)
_UNIPROT_CLUSTER_ANNOT_DATABASE_PATH = flags.DEFINE_string(
    'uniprot_cluster_annot_database_path',
    '${DB_DIR}/uniprot_all_2021_04.fa',
    'UniProt database path, used for protein paired MSA search.',
)
_UNIPROT_CLUSTER_ANNOT_Z_VALUE = flags.DEFINE_integer(
    'uniprot_cluster_annot_z_value',
    None,
    'The Z-value representing the database size in number of sequences for'
    ' E-value calculation. Must be set for sharded databases.',
    lower_bound=0,
)
_UNIREF90_DATABASE_PATH = flags.DEFINE_string(
    'uniref90_database_path',
    '${DB_DIR}/uniref90_2022_05.fa',
    'UniRef90 database path, used for MSA search. The MSA obtained by '
    'searching it is used to construct the profile for template search.',
)
_UNIREF90_Z_VALUE = flags.DEFINE_integer(
    'uniref90_z_value',
    None,
    'The Z-value representing the database size in number of sequences for'
    ' E-value calculation. Must be set for sharded databases.',
    lower_bound=0,
)
_NTRNA_DATABASE_PATH = flags.DEFINE_string(
    'ntrna_database_path',
    '${DB_DIR}/nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta',
    'NT-RNA database path, used for RNA MSA search.',
)
_NTRNA_Z_VALUE = flags.DEFINE_float(
    'ntrna_z_value',
    None,
    'The Z-value representing the database size in megabases for E-value'
    ' calculation. Must be set for sharded databases.',
    lower_bound=0.0,
)
_RFAM_DATABASE_PATH = flags.DEFINE_string(
    'rfam_database_path',
    '${DB_DIR}/rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta',
    'Rfam database path, used for RNA MSA search.',
)
_RFAM_Z_VALUE = flags.DEFINE_float(
    'rfam_z_value',
    None,
    'The Z-value representing the database size in megabases for E-value'
    ' calculation. Must be set for sharded databases.',
    lower_bound=0.0,
)
_RNA_CENTRAL_DATABASE_PATH = flags.DEFINE_string(
    'rna_central_database_path',
    '${DB_DIR}/rnacentral_active_seq_id_90_cov_80_linclust.fasta',
    'RNAcentral database path, used for RNA MSA search.',
)
_RNA_CENTRAL_Z_VALUE = flags.DEFINE_float(
    'rna_central_z_value',
    None,
    'The Z-value representing the database size in megabases for E-value'
    ' calculation. Must be set for sharded databases.',
    lower_bound=0.0,
)
_PDB_DATABASE_PATH = epath.DEFINE_path(
    'pdb_database_path',
    '${DB_DIR}/mmcif_files',
    'PDB database directory with mmCIF files path, used for template search.',
)
_SEQRES_DATABASE_PATH = flags.DEFINE_string(
    'seqres_database_path',
    '${DB_DIR}/pdb_seqres_2022_09_28.fasta',
    'PDB sequence database path, used for template search.',
)


def _resolve_jax_backend() -> JaxBackend:
  """Returns the backend to run on, auto-detecting a GPU if --jax_backend=auto."""
  if _JAX_BACKEND.value != JaxBackend.AUTO:
    return _JAX_BACKEND.value
  try:
    has_gpu = bool(jax.local_devices(backend='gpu'))
  except RuntimeError:
    has_gpu = False  # JAX has no GPU backend registered at all.
  if has_gpu:
    return JaxBackend.GPU
  # A TPU IS NOT A CPU. Without this the next line called a Colab TPU runtime
  # "CPU-only", and everything below then placed the fold on the VM's CPU --
  # with the accelerator sitting idle and nothing in the output saying so.
  try:
    has_tpu = bool(jax.local_devices(backend='tpu'))
  except RuntimeError:
    has_tpu = False
  if has_tpu:
    return JaxBackend.TPU
  print('No JAX GPU or TPU backend found, falling back to CPU-only inference.')
  return JaxBackend.CPU


def _num_cpus_for_msa_tools() -> int:
  try:
    # Unfortunately, os.process_cpu_count() is only available in Python 3.13+.
    num_cpus = len(os.sched_getaffinity(0))
  except AttributeError:
    num_cpus = os.cpu_count()  # MacOS doesn't have os.sched_getaffinity().
  return min(num_cpus if num_cpus is not None else 8, 8)


# Number of CPUs to use for MSA tools.
_JACKHMMER_N_CPU = flags.DEFINE_integer(
    'jackhmmer_n_cpu',
    _num_cpus_for_msa_tools(),
    'Number of CPUs to use for Jackhmmer. Defaults to min(cpu_count, 8). Going'
    ' above 8 CPUs provides very little additional speedup.',
    lower_bound=0,
)
_JACKHMMER_MAX_PARALLEL_SHARDS = flags.DEFINE_integer(
    'jackhmmer_max_parallel_shards',
    None,
    'Maximum number of shards to search against in parallel. If unset, one'
    ' Jackhmmer instance will be run per shard. Only applicable if the'
    ' database is sharded.',
    lower_bound=1,
)
_NHMMER_N_CPU = flags.DEFINE_integer(
    'nhmmer_n_cpu',
    _num_cpus_for_msa_tools(),
    'Number of CPUs to use for Nhmmer. Defaults to min(cpu_count, 8). Going'
    ' above 8 CPUs provides very little additional speedup.',
    lower_bound=0,
)
_NHMMER_MAX_PARALLEL_SHARDS = flags.DEFINE_integer(
    'nhmmer_max_parallel_shards',
    None,
    'Maximum number of shards to search against in parallel. If unset, one'
    ' Nhmmer instance will be run per shard. Only applicable if the'
    ' database is sharded.',
    lower_bound=1,
)
_HMMSEARCH_N_CPU = flags.DEFINE_integer(
    'hmmsearch_n_cpu',
    _num_cpus_for_msa_tools(),
    'Number of CPUs to use for Hmmsearch. Defaults to min(cpu_count, 8). Going'
    ' above 8 CPUs provides very little additional speedup.',
    lower_bound=0,
)

# Data pipeline configuration.
_RESOLVE_MSA_OVERLAPS = flags.DEFINE_bool(
    'resolve_msa_overlaps',
    True,
    'Whether to deduplicate unpaired MSA against paired MSA. The default'
    ' behaviour matches the method described in the AlphaFold 3 paper. Set this'
    ' to false if providing custom paired MSA using the unpaired MSA field to'
    ' keep it exactly as is as deduplication against the paired MSA could break'
    ' the manually crafted pairing between MSA sequences.',
)
_MAX_TEMPLATE_DATE = flags.DEFINE_string(
    'max_template_date',
    '2021-09-30',  # By default, use the date from the AlphaFold 3 paper.
    'Maximum template release date to consider. Format: YYYY-MM-DD. All'
    ' templates released after this date will be ignored. Controls also whether'
    ' to allow use of model coordinates for a chemical component from the CCD'
    ' if RDKit conformer generation fails and the component does not have ideal'
    ' coordinates set. Only for components that have been released before this'
    ' date the model coordinates can be used as a fallback.',
)
_CONFORMER_MAX_ITERATIONS = flags.DEFINE_integer(
    'conformer_max_iterations',
    None,  # Default to RDKit default parameters value.
    'Optional override for maximum number of iterations to run for RDKit '
    'conformer search.',
    lower_bound=0,
)
_FIX_STANDALONE_GLYCANS = flags.DEFINE_bool(
    'fix_standalone_glycans',
    False,
    'AlphaFold 3 model training and evaluation filtered out leaving atoms from'
    ' glycan ligands even if they were not bonded to anything ("standalone"'
    ' glycans). Setting this flag to True fixes this undesirable behavior, but'
    ' moves away from the regime where AlphaFold 3 was trained and evaluated.'
    ' It is recommended to set this flag to True when using the AF3-LA'
    ' parameters.',
)

# JAX inference performance tuning.
_CACHE_DIR = flags.DEFINE_string(
    'cache_dir',
    '/tmp/alphafold_cache',
    'Directory for all inference caches (JAX compilation and tokamax'
    ' autotuning). Persists within a session. For cross-session persistence on'
    ' Colab, point to a mounted Google Drive path.',
)
_GPU_DEVICE = flags.DEFINE_integer(
    'gpu_device',
    0,
    'Optional override for the JAX device to use for inference. Uses zero-based'
    ' indexing. Defaults to the 0th device on the system. Useful on multi-GPU'
    ' systems to pin each run to a specific GPU. Note that if GPUs are already'
    ' pre-filtered by the environment (e.g. by using CUDA_VISIBLE_DEVICES),'
    ' this flag refers to the GPU index after the filtering has been done.'
    ' Contrary to its name, this flag is also used for CPU and MPS devices.',
    lower_bound=0,
)
_JAX_BACKEND = flags.DEFINE_enum_class(
    'jax_backend',
    default=JaxBackend.AUTO,
    enum_class=JaxBackend,
    help=(
        'JAX backend to use. "gpu" uses a GPU for inference. "cpu" uses a CPU'
        ' only for inference which is much slower than using a GPU, but can be'
        ' useful for testing or running on systems without a GPU supported by'
        ' JAX. "mps" uses a GPU on Apple Silicon. If you set this flag to "cpu"'
        ' or "mps", you must also set --flash_attention_implementation=xla.'
        ' "auto" (the default) uses a GPU if JAX exposes one and otherwise falls'
        ' back to the CPU, setting --flash_attention_implementation=xla for you.'
    ),
)
_BUCKETS = flags.DEFINE_list(
    'buckets',
    # pyformat: disable
    ['32', '64', '128', '256', '384', '512', '768', '1024', '1280', '1536',
     '2048', '2560', '3072', '3584', '4096', '4608', '5120'],
    # pyformat: enable
    'Strictly increasing order of token sizes for which to cache compilations.'
    ' For any input with more tokens than the largest bucket size, a new bucket'
    ' is created for exactly that number of tokens.',
)
_FLASH_ATTENTION_IMPLEMENTATION = flags.DEFINE_enum(
    'flash_attention_implementation',
    default='auto',
    enum_values=['auto', 'triton', 'cudnn', 'xla', 'volta', 'pallas'],
    help=(
        "Flash attention implementation to use. 'auto' (the default) asks"
        ' alphafold3.model.components.platform, which picks per compute'
        ' capability: Triton on A100/H100, cuDNN on Ada and consumer Ampere'
        ' (which cannot launch the Triton kernels -- too little shared memory'
        ' -- but run cuDNN fine), XLA below Ampere and on CPU. The old default'
        " was 'triton', which is unrunnable on most of those cards, so every"
        ' caller had to carry its own copy of that table -- and the notebook'
        ' copy said XLA for Ada, costing 2.6x on triangle attention (11.89 ms'
        ' -> 4.50 ms at 384 tokens, bit-identical; 20% off a whole fold).'
        " 'triton' and 'cudnn' are the fused kernels and need Ampere or later;"
        " 'volta' is Milot Mirdita's colabfold-legacy-kernels, the only fused"
        ' attention sm_70/sm_75 can run (3x XLA on a T4, in float16);'
        " 'pallas' is his colabfold-kernels, a Pallas flash attention with a"
        ' non-batched bias that sizes its blocks to the device, so it launches'
        ' on the Ada and consumer-Ampere cards tokamax refuses -- 3.3x cuDNN'
        ' and 11.9x XLA on an A10. Both grew a BACKWARD in the 0.4.0 releases'
        ' (dQ/dK/dV and dBias), so either can now serve a gradient; on Ada'
        " tokamax's Triton is still the faster one to backpropagate through"
        ' (7.1 ms against pallas 12.6 at N=384), which is what the platform'
        ' table picks for a design run;'
        " 'xla' is portable and the one every device has."
    ),
)
_GLU_KERNEL = flags.DEFINE_enum(
    'glu_kernel',
    default='auto',
    enum_values=['auto', 'tokamax', 'pallas', 'volta', 'xla'],
    help=(
        "Which GLU kernel the triangle multiplication uses. 'auto' (the"
        ' default) follows --flash_attention_implementation, which is what'
        ' every caller got before this flag existed. They are separable'
        ' because an A100 wants them different: there the fused attentions are'
        ' within noise of each other while tokamax\'s GLU is worth NOTHING'
        " over plain XLA (1.013 ms against 1.009 at N=384) and Milot Mirdita's"
        ' Pallas GLU is 1.20x at every size measured.'
        " 'xla' selects portable XLA for the AF3 graph's triangle and transition"
        ' GLUs, declining the fused transition kernel as well (BioEmu2, which'
        ' runs outside that graph, still takes it).'
    ),
)
_NUM_SAMPLING_STEPS = flags.DEFINE_integer(
    'num_sampling_steps',
    None,
    'Denoising steps the diffusion sampler takes. None keeps the model\'s own'
    " default, which is what every released number was measured at. It is a"
    ' flag because step count is a REAL variable when something is placed'
    ' wrongly: a group that gets worse with more steps is being pushed by the'
    ' loop, and one that is flat is not short of budget. ESMFold2 defaults to'
    ' 15, AF3 to 200.',
    lower_bound=1,
)
_NUM_RECYCLES = flags.DEFINE_integer(
    'num_recycles',
    10,
    'Number of recycles to use during inference.',
    lower_bound=1,
)
_DROPOUT = flags.DEFINE_bool(
    'dropout',
    False,
    'Run the network WITH the dropout it was trained with, instead of the'
    ' deterministic inference path. AlphaFold 3 was trained with 0.25 dropout'
    ' in the pair stacks and 0.15 in the MSA module (SI Algorithms 8/16/17,'
    ' section 5.5); the released inference code strips it, and this package'
    ' carries it so a run can use it as a stochastic regulariser -- which makes'
    ' repeated seeds explore rather than repeat. Applies to every af3-family'
    ' model, since they share the graph. Off by default: prediction is meant to'
    ' be deterministic.',
)
_NUM_DIFFUSION_SAMPLES = flags.DEFINE_integer(
    'num_diffusion_samples',
    5,
    'Number of diffusion samples to generate.',
    lower_bound=1,
)
_NUM_SEEDS = flags.DEFINE_integer(
    'num_seeds',
    None,
    'Number of seeds to use for inference. If set, only a single seed must be'
    ' provided in the input JSON. AlphaFold 3 will then generate random seeds'
    ' in sequence, starting from the single seed specified in the input JSON.'
    ' The full input JSON produced by AlphaFold 3 will include the generated'
    ' random seeds. If not set, AlphaFold 3 will use the seeds as provided in'
    ' the input JSON.',
    lower_bound=1,
)

# Output controls.
_SAVE_EMBEDDINGS = flags.DEFINE_bool(
    'save_embeddings',
    False,
    'Whether to save the final trunk single and pair embeddings in the output.'
    ' Note that the embeddings are large float16 arrays: num_tokens * 384'
    ' + num_tokens * num_tokens * 128.',
)
_SAVE_DISTOGRAM = flags.DEFINE_bool(
    'save_distogram',
    False,
    'Whether to save the final distogram in the output. Note that the distogram'
    ' is a large float16 array: num_tokens * num_tokens * 64.',
)
_SAVE_TERMS_OF_USE = flags.DEFINE_bool(
    'save_terms_of_use',
    True,
    'Whether to save the terms of use as an MD file in the output directory'
    ' and add the license to the output mmCIF file.',
)
_FORCE_OUTPUT_DIR = flags.DEFINE_bool(
    'force_output_dir',
    False,
    'Whether to force the output directory to be used even if it already exists'
    ' and is non-empty. Useful to set this to True to run the data pipeline and'
    ' the inference separately, but use the same output directory.',
)
_COMPRESS_LARGE_OUTPUT_FILES = flags.DEFINE_bool(
    'compress_large_output_files',
    False,
    'If True, compresses the output mmCIF and confidences JSON files (the two'
    ' largest files) using zstandard. Note that embeddings and distogram, if'
    ' saved, are already stored in a compressed format.',
)

# Which model family to run. `alphafold3` is DeepMind's own; the rest are ported
# AF3-family models whose weights we convert offline (see converters/README.md)
# and load from --model_dir. The name selects the forward branches, the config
# shapes and the sampler constants all at once -- see
# alphafold3.model.model_registry.
# AlphaFold 2 is in this list too. It does not ride the AF3 graph -- see
# alphafold3.af2 -- so it is dispatched on `spec.engine`, and its weights are
# DeepMind's own params_model_*.npz read from --model_dir rather than a
# converted blob.
_MODEL = flags.DEFINE_enum(
    'model',
    'alphafold3',
    sorted(list(model_registry.MODEL_SPECS) + list(model_registry.AF2_SPECS)),
    'Which model to run. Its weights must already be in --model_dir: conversion'
    ' is a separate offline step (python -m converters.convert --model NAME'
    ' --out DIR), so a run never needs torch or the original checkpoint.'
    ' The af2_* models instead want a directory holding AlphaFold 2\'s'
    ' params/params_model_*.npz.',
)

_USE_ESM_EMBEDDINGS = flags.DEFINE_bool(
    'use_esm_embeddings',
    None,
    'Run this model with its protein language model: ON by default for the two'
    ' ported models that fold from one, which are a different model without it'
    ' -- chai-1 from ESM2 3B (its token feature stream is mostly ESM2 -- a'
    ' natural protein folds to 5.70 A without it where chai-1 reaches 0.642),'
    ' and ESMFold2 from ESM-C, which is its alternative to an MSA rather than an'
    ' extra on top of one -- a variant with no MSA encoder folds to ~14 A'
    ' without it. --nouse_esm_embeddings turns it off (and warns). The tower'
    ' runs in-process and is downloaded on first use (2.5 GB for ESM2, 5.5 GB'
    ' for ESM-C 6B). WHICH tower is read from the model, not chosen here:'
    ' ESMFold2 variants are trained against step-matched ESM-C snapshots.'
    ' Passing it to any other model is an error.',
)

_REMOVE_OVERLAPPING_CROSSLINKS = flags.DEFINE_bool(
    'remove_overlapping_crosslinks',
    True,
    'An input\'s `crosslinks` (af3x\'s format; common/crosslinks.py) each become'
    ' a crosslinker ligand bonded to its two residues. A residue can carry one:'
    ' in input order, a pair touching a residue an earlier pair used is dropped'
    ' (and reported). False refuses such an input instead.',
)

_SAMPLE_CROSSLINK_COMBINATIONS = flags.DEFINE_integer(
    'sample_crosslink_combinations',
    None,
    'Fold every combination of this many of an input\'s crosslinks, each as its'
    ' own job named after the pairs it keeps (af3x\'s option). Unset: every'
    ' crosslink in one job.',
    lower_bound=1,
)

_FEATURISE_OFF = flags.DEFINE_list(
    'featurise_off',
    [],
    'Input conventions to switch OFF for this model, by name (see'
    ' model_registry._FEATURISE), e.g. --featurise_off=padded_keys. For'
    ' measuring whether a convention is load-bearing: each one is silent when'
    ' wrong, so the only way to know what it buys is to run without it.',
)
_CYCLIC = flags.DEFINE_list(
    'cyclic',
    [],
    'Chains to treat as CYCLIC -- their relative-position encoding wraps, so'
    ' they have no N- or C-terminus. Pass chain ids ("A,B"), or "all" for every'
    ' polymer chain. This is not an AlphaFold 3 feature and is not specific to'
    ' any one model: the encoding is shared, so every model here honours it,'
    ' and a chain left out is byte-identical to before.',
)
# BioEmu2 (--model bioemu2). Each sets the BIOEMU2_* variable of the same name,
# which the featuriser, the sampler and the physicality report read.
_BIOEMU2_MODE = flags.DEFINE_enum(
    'bioemu2_mode', None, ['structure', 'equilibrium'],
    'BioEmu2: predict a structure (default) or sample its equilibrium ensemble.')
_BIOEMU2_SAMPLER = flags.DEFINE_enum(
    'bioemu2_sampler', None, ['edm', 'edm_gd', 'edm_fk', 'edm_fkc'],
    'BioEmu2: steer sampling with its physicality potentials -- edm_gd (gradient'
    ' guidance), edm_fk (and Feynman-Kac resampling), edm_fkc (the FK corrector).'
    ' The samples of a fold are the particles.')
_BIOEMU2_POTENTIALS = flags.DEFINE_string(
    'bioemu2_potentials', None,
    'BioEmu2: a --potentials YAML replacing the default steering potentials.')
_BIOEMU2_CONTACTS = flags.DEFINE_string(
    'bioemu2_contacts', None,
    'BioEmu2: a JSON list of contacts to condition on, in its Contact form'
    ' ([{"token1": {"asym_id": "A", "res_id": 12}, "token2": {...}, "max_distance": 6}]).')
_BIOEMU2_PROPAGATE_FROM = flags.DEFINE_string(
    'bioemu2_propagate_from', None,
    'BioEmu2: propagate from this structure (an mmCIF of the same input, e.g. a'
    ' sample) instead of sampling: each sample is a trajectory of'
    ' --bioemu2_propagation_steps lag-time steps. Implies equilibrium mode.')
_BIOEMU2_LAG_NS = flags.DEFINE_float(
    'bioemu2_lag_ns', None, 'BioEmu2 propagation: the lag per step, in ns (default 1).')
_BIOEMU2_PROPAGATION_STEPS = flags.DEFINE_integer(
    'bioemu2_propagation_steps', None, 'BioEmu2 propagation: steps per trajectory (default 1).',
    lower_bound=1)
_BIOEMU2_PHYSICALITY = flags.DEFINE_enum(
    'bioemu2_physicality', None,
    ['high_quality', 'no_violations', 'high_quality_per_residue', 'no_filter'],
    'BioEmu2: the physicality report preset (default high_quality); nothing is removed.')
_WEIGHTS_PRECISION = flags.DEFINE_enum(
    'weights_precision', 'int8', ['fp32', 'fp16', 'int8'],
    'Which published form of the weights to fetch. int8 is the DEFAULT: the same'
    ' weights stored smaller (12.4 GB of models becomes 2.6) and expanded on'
    ' load, which is what makes them practical on a metered or slow connection'
    ' such as Colab. Measured cost on rosettafold3: within sampling noise on'
    ' protein, ligand, RNA and a D/L peptide, with stereochemistry unchanged --'
    ' see README.md (the weight-size table); every published int8 blob is gated by'
    ' dev/int8_roundtrip_check.py at the 1/256 int8 floor. fp32 is published too'
    ' and is the exact bytes the converters wrote, if you want them. Ignored'
    ' when --model_dir points at weights you already have.')

_LOWERCACHE_DIR = flags.DEFINE_string(
    'lowercache_dir',
    None,
    'Directory of SERIALIZED EXECUTABLES (jax.experimental.serialize_executable).'
    ' The persistent compile cache stores the compiled binary but NOT the trace'
    ' and lowering in front of it, and on this model that floor is 10.75 s of a'
    ' 24.22 s first fold at 256 tokens (measured: same input, two seeds in one'
    ' process -> 24.22 s then 13.47 s). A serialized executable skips it. The'
    ' blob is valid only for the same jax/jaxlib, GPU model, XLA flags, model'
    ' config and input signature; a miss falls back to tracing and WRITES the'
    ' blob, so the first run populates the directory and later runs load it.',
)
_PRECOMPILE = flags.DEFINE_list(
    'precompile',
    [],
    'Token counts to compile the model for, then exit without folding, e.g.'
    ' --precompile=128,256. XLA compiles per input shape, and with --cache_dir'
    ' the executable persists -- so this moves a cold compile out of a user\'s'
    ' first fold and into a step that can run at install time. Measured on'
    ' esmfold2_fast at 128 tokens: a first real fold goes from 102 s to 44 s,'
    ' and to 29 s once the language-model tower is warm too. It folds a DUMMY'
    ' protein with zero language-model features. This covers that synthetic'
    ' feature signature only, not every input in a token bucket or the language'
    ' tower. To warm production inputs, run those inputs with the same model,'
    ' settings and cache directory. See docs/performance.md.',
)

_DYNAMIC_RECYCLES = flags.DEFINE_bool(
    'dynamic_recycles',
    False,
    'Pass the recycle count into the model as a traced argument instead of'
    ' baking it into the graph. The count is otherwise a Python int, so every'
    ' --num_recycles value compiles its own executable and a persistent'
    ' compile cache built at one value misses at every other. With this, one'
    ' executable serves them all -- which is what makes a SHIPPED cache'
    ' useful, since a user who changes the recycle count would otherwise pay a'
    ' full compile. Prediction only: lax.fori_loop with a dynamic bound is not'
    ' reverse-differentiable, so the design path must leave this off.',
)

_STEPWISE_RECYCLES = flags.DEFINE_bool(
    'stepwise_recycles',
    False,
    'Compile ONE trunk pass and call it once per recycle from Python, instead'
    ' of a fori_loop whose trip count is baked into the graph. One executable'
    ' then serves every --num_recycles value -- which is what makes a shipped'
    ' compile cache useful -- and the embeddings are available between passes,'
    ' so a caller can show what each recycle changed. Prediction only, and NOT'
    ' bit-identical to the fused path: each pass gets an independently split'
    ' PRNG key rather than one carried through a scan.',
)

# Set to a callable(pass_index, embeddings) to observe each recycle; used by the
# notebook to draw the structure as it converges. Left None, costs nothing.
_TRUNK_CALLBACK = [None]

# ...and its sibling, for the frames themselves: a callable(kind, index, data)
# with kind 'recycle' or 'diffusion', which is what staged_fold's `on_frame`
# takes. _TRUNK_CALLBACK has existed for the notebook all along and this had
# not, so an in-process caller could observe the trunk and not the sampler --
# and the notebook therefore drove staged_fold ITSELF, reimplementing
# featurisation, extraction and the output writing around it. That is where
# `__identifier__`, the batch's invalid types, the compile cache and the
# sample count each went missing once. With this it calls process_fold_input
# like everything else.
_FRAME_CALLBACK = [None]

# How many denoise steps go in one dispatch. Frames still arrive one per step;
# this only decides how often the host is involved. 1 is the finest and the
# slowest.
_LIVE_CHUNK = [10]

_NUM_EXTRA_MSA = flags.DEFINE_integer(
    'num_extra_msa',
    None,
    "AlphaFold 2 ONLY: rows for its second, 'extra' MSA stack -- the cheap"
    ' pass over sequences the clustered stack did not take (default 1024).'
    ' AlphaFold 3 has one MSA stack and no equivalent, so this is ignored'
    ' there. Like --num_msa it is a memory dial rather than a speed one, and'
    ' a different value is a different compiled executable.',
)
_NUM_MSA = flags.DEFINE_integer(
    'num_msa',
    None,
    'MSA rows the trunk subsamples to (default 1024, keeping the query at row'
    ' 0). Featurisation always produces a fixed 16384-row buffer, so this is'
    ' about what the trunk READS, not what is downloaded. Barely a speed dial'
    ' -- 1 vs 1024 measured 0.4% at 512 tokens -- but it lowers memory, and a'
    ' different value is a different compiled executable.',
)

_AF2_NUM_MODELS = flags.DEFINE_integer(
    'af2_num_models',
    1,
    "How many of AlphaFold 2's five parameter sets to run, for --model=af2_*."
    ' Each is a separately trained model rather than a seed, so running several'
    ' and ranking them is what ColabFold does and why num_models exists there.'
    ' All five are downloaded and loaded either way; this decides how many are'
    ' USED. Ignored by the AF3-family models, which have one set of weights.',
)

_NOJIT = flags.DEFINE_bool(
    'nojit',
    False,
    'Disable JAX JIT compilation. Useful for debugging.',
)

_USE_MSA_SERVER = flags.DEFINE_bool(
    'use_msa_server',
    False,
    'Query the ColabFold/MMseqs2 server to generate MSAs for protein and RNA'
    ' chains that are missing them. Requires internet access. Results are'
    ' cached in --cache_dir so subsequent runs skip the network.',
)

_MSA_SERVER_URL = flags.DEFINE_string(
    'msa_server_url',
    'https://api.colabfold.com',
    'URL of the ColabFold MSA server.',
)

_MSA_SERVER_USER_AGENT = flags.DEFINE_string(
    'msa_server_user_agent',
    'alphafold3/1.0',
    'HTTP User-Agent string sent to the MSA server.',
)


# make_model_config and _bfloat16_default MOVED TO THE LIBRARY
# (alphafold3.model.config_factory). Design code needs a configured model
# in-process and cannot import a script to get one -- see that module's
# docstring, and staged.py's. Re-exported so the CLI's own callers are
# unaffected.
_bfloat16_default = config_factory.bfloat16_default
make_model_config = config_factory.make_model_config


def _runtime_flag(flag):
  """Library callers use defaults without parsing the process's command line."""
  return flag.value if flags.FLAGS.is_parsed() else flag.default


class ModelRunner:
  """Helper class to run structure prediction stages."""

  def __init__(
      self,
      config: model.Model.Config,
      device: jax.Device,
      model_dir: epath.PathLike,
      use_dropout: bool = False,
  ):
    self._model_config = config
    self._device = device
    self._model_dir = epath.Path(model_dir)
    # Traced, not baked: `_pair_dropout` computes its rate as
    # jnp.where(use_dropout, rate, 0), so OFF is an exact identity
    # (bernoulli(keep=1) is all-ones) and toggling costs no recompile.
    self._use_dropout = use_dropout
    self._autotune_result = self._load_autotune_cache()
    self._autotune_attempted = False
    self._lowercache_memo = {}
    self._jitted_apply = None

  @property
  def model_dir(self) -> epath.Path:
    return self._model_dir

  @property
  def model_name(self) -> str:
    """Which family this runner was built for (global_config.model)."""
    return getattr(self._model_config, "model_name", self._model_config.global_config.model)

  @property
  def _autotune_cache_path(self) -> str | None:
    return (
        os.path.join(_runtime_flag(_CACHE_DIR), 'tokamax_autotune.json')
        if _runtime_flag(_CACHE_DIR) else None
    )

  def _load_autotune_cache(self):
    path = self._autotune_cache_path
    if path and os.path.exists(path):
      print(f'Loading tokamax autotune cache from {path}')
      try:
        with open(path) as f:
          return tokamax.AutotuningResult.load(f)
      except (OSError, ValueError) as err:
        logging.warning('Ignoring unreadable tokamax autotune cache %s: %s', path, err)
    return None

  @functools.cached_property
  def model_params(self) -> hk.Params:
    """Loads model parameters from the model directory.

    A converted model ships a shape manifest beside its blob (written by
    converters/shapes.py). When one is present it is the graph's own statement of
    the parameter tree, so any gap in the weights is reported and filled with
    zeros here rather than surfacing as an opaque haiku error mid-forward -- or,
    worse, not surfacing at all.
    """
    loaded = params.get_model_haiku_params(model_dir=self._model_dir)
    return loaded

  # _preinit_tokamax_context MOVED TO platform.preinit_tokamax_context: the
  # same retrace bites anything that builds a model in-process, not just this
  # script.
  _preinit_tokamax_context = staticmethod(_platform.preinit_tokamax_context)

  def live_model(self):
    """Staged, frame-by-frame fold. See alphafold3.model.staged.

    The driver moved into the library so design code can import it without
    importing this script; what is left here is the binding of config and
    parameters that a CLI run already has.
    """
    from alphafold3.model import staged
    return staged.staged_fold(
        self._model_config, self.model_params, jit=not _runtime_flag(_NOJIT),
        chunk=_LIVE_CHUNK[0], use_dropout=self._use_dropout,
        on_trunk=_TRUNK_CALLBACK[0])

  def _stepwise_model(self):
    """--stepwise_recycles: live_model without the callbacks.

    It WAS a second copy of the same loop, which is how an embed-stage fix
    landed here and not in live_model -- the driver the notebook actually
    uses -- and the duplicate trunk trace it was meant to remove stayed.
    """
    run = self.live_model()
    return lambda rng_key, batch: run(rng_key, batch,
                                      on_frame=_FRAME_CALLBACK[0])

  @functools.cached_property
  def _model(
      self,
  ) -> Callable[[jnp.ndarray, features.BatchDict], model.ModelResult]:
    """Loads model parameters and returns a jitted model forward pass."""

    @hk.transform
    def forward_fn(batch, num_trunk_passes=None):
      return model.Model(self._model_config)(
          batch, use_dropout=self._use_dropout,
          num_trunk_passes_override=num_trunk_passes)

    if _runtime_flag(_STEPWISE_RECYCLES):
      return self._stepwise_model()

    apply_fn = forward_fn.apply
    if not _runtime_flag(_NOJIT):
      # No `device=`: jit's backend/device arguments are deprecated, and they
      # were redundant here -- run_inference already device_puts the batch on
      # self._device, and jax runs a computation where its committed inputs
      # are. Passing it only bought a DeprecationWarning on every run.
      apply_fn = jax.jit(apply_fn)
    # before anything is traced -- see _preinit_tokamax_context
    self._preinit_tokamax_context()
    extra = {}
    if _runtime_flag(_DYNAMIC_RECYCLES):
      n = model.num_trunk_passes(self._model_config.num_recycles,
                                 self._model_config.global_config.model)
      extra['num_trunk_passes'] = jnp.asarray(n, jnp.int32)
    if _runtime_flag(_LOWERCACHE_DIR) and not _runtime_flag(_NOJIT):
      self._jitted_apply = apply_fn
      self._lowercache_extra = extra
      return self._lowercached_model
    return functools.partial(apply_fn, self.model_params, **extra)

  def _lowercache_key(self, rng_key, batch) -> str:
    """What a serialized executable is only valid for.

    The persistent compile cache keys on the program and the stack; this has to
    key on the same things PLUS the input signature, because a blob is an
    executable for ONE set of avals. XLA flags are in here because they change
    the program, and device_kind because an executable is built for a card.
    """
    import hashlib
    import jaxlib
    def avals(tree):
      return [(getattr(x, 'shape', None), str(getattr(x, 'dtype', type(x))))
              for x in jax.tree_util.tree_leaves(tree)]
    material = repr([
        jax.__version__, getattr(jaxlib, '__version__', '?'),
        str(getattr(self._device or jax.devices()[0], 'device_kind', '?')),
        os.environ.get('XLA_FLAGS', ''),
        os.environ.get('AF3_SAMPLER_BF16', ''),
        self.model_name, repr(self._model_config), self._use_dropout,
        avals(self.model_params), avals(rng_key), sorted(batch),
        avals([batch[k] for k in sorted(batch)]),
        # an executable is built for the kwargs it was lowered with, and
        # --dynamic_recycles passes one
        sorted(getattr(self, '_lowercache_extra', {})),
        avals(getattr(self, '_lowercache_extra', {})),
    ])
    return hashlib.sha256(material.encode()).hexdigest()[:32]

  def _lowercached_model(self, rng_key, batch):
    """The jitted apply, with trace+lowering served from disk when it can be.

    A miss lowers, compiles and WRITES the blob, so the directory populates
    itself; only the trace and lowering are skipped on a hit, and the executable
    is the same one jit would have produced (checked: a serialize round trip
    returns bit-identical values).
    """
    from jax.experimental import serialize_executable as _se
    key = self._lowercache_key(rng_key, batch)
    got = self._lowercache_memo.get(key)
    if got is None:
      d = epath.Path(_runtime_flag(_LOWERCACHE_DIR))
      path = d / f'{key}.bin'
      t0 = time.time()
      if path.exists():
        try:
          blob, in_tree, out_tree = pickle.loads(path.read_bytes())
          got = _se.deserialize_and_load(blob, in_tree, out_tree)
          print(f'  lowercache HIT  {path.name} in {time.time() - t0:.2f} s')
        except Exception as err:   # a blob from another stack: say so, retrace
          print(f'  lowercache blob unusable ({type(err).__name__}: {err}); '
                'lowering instead')
          got = None
      if got is None:
        lowered = self._jitted_apply.lower(
            self.model_params, rng_key, batch,
            **getattr(self, '_lowercache_extra', {}))
        got = lowered.compile()
        print(f'  lowercache MISS: lowered and compiled in '
              f'{time.time() - t0:.2f} s')
        try:
          d.mkdir(parents=True, exist_ok=True)
          payload = pickle.dumps(_se.serialize(got))
          path.write_bytes(payload)
          print(f'  lowercache WROTE {path.name} '
                f'({len(payload) / 1e6:.1f} MB)')
        except Exception as err:
          print(f'  lowercache could not be written ({type(err).__name__}: '
                f'{err}); this run is unaffected')
      self._lowercache_memo[key] = got
    return got(self.model_params, rng_key, batch,
               **getattr(self, '_lowercache_extra', {}))

  def run_inference(
      self, featurised_example: features.BatchDict, rng_key: jnp.ndarray
  ) -> model.ModelResult:
    """Computes a forward pass of the model on a featurised example."""
    featurised_example = jax.device_put(
        jax.tree_util.tree_map(
            jnp.asarray, utils.remove_invalidly_typed_feats(featurised_example)
        ),
        self._device,
    )

    # ONCE PER PROCESS, and say why if it fails. On a failure this left
    # _autotune_result None, so every later inference tried again -- once per
    # seed, per bucket, per fold job -- and swallowed the reason each time:
    # silent repeated work with nothing to diagnose from. Anthropic's af3_jax
    # optimization kit reports the same thing against this fork as its FIX1
    # lever ('stock calls tokamax.autotune() before the first inference of
    # every new bucket size and the call raises on this stack').
    if (self._autotune_result is None and self._autotune_cache_path
        and not self._autotune_attempted):
      self._autotune_attempted = True
      try:
        self._autotune_result = tokamax.autotune(self._model, rng_key, featurised_example)
        os.makedirs(os.path.dirname(os.path.abspath(self._autotune_cache_path)), exist_ok=True)
        payload = self._autotune_result.dumps()
        temporary = f'{self._autotune_cache_path}.{os.getpid()}.tmp'
        try:
          with open(temporary, 'w') as f:
            f.write(payload)
          os.replace(temporary, self._autotune_cache_path)
        finally:
          if os.path.exists(temporary):
            os.unlink(temporary)
        print(f'Tokamax autotune cache saved to {self._autotune_cache_path}')
        print('Subsequent runs will load this cache and skip autotuning.')
      except Exception as err:  # pylint: disable=broad-except
        print('TOKAMAX autotune unavailable, continuing without it: '
              f'{type(err).__name__}: {err}')

    if self._autotune_result is not None:
      with self._autotune_result:
        result = self._model(rng_key, featurised_example)
    else:
      result = self._model(rng_key, featurised_example)
    result = jax.tree.map(np.asarray, result)
    result = jax.tree.map(
        lambda x: x.astype(jnp.float32) if x.dtype == jnp.bfloat16 else x,
        result,
    )
    result = dict(result)
    bad = result.get('diffusion_samples', {}).get('bioemu2_nonfinite_step')
    if bad is not None and int(bad) >= 0:
      raise ValueError('BioEmu2 edm_fkc: non-finite potential energy or particle'
                       f' log-weight at step {int(bad)}')
    # A ported blob may carry no meta record; the identifier is provenance
    # stamped into the output, so fall back to the model's own name.
    meta = self.model_params.get('__meta__', {}).get('__identifier__')
    identifier = (np.asarray(meta).tobytes() if meta is not None
                  else self.model_name.encode())
    result['__identifier__'] = identifier
    return result

  def extract_inference_results(
      self,
      batch: features.BatchDict,
      result: model.ModelResult,
      target_name: str,
  ) -> list[model.InferenceResult]:
    """Extracts inference results from model outputs."""
    return list(
        model.Model.get_inference_result(
            batch=batch, result=result, target_name=target_name,
            model_name=self.model_name,
        )
    )

  def extract_embeddings(
      self, result: model.ModelResult, num_tokens: int
  ) -> dict[str, np.ndarray] | None:
    """Extracts embeddings from model outputs."""
    embeddings = {}
    if 'single_embeddings' in result:
      embeddings['single_embeddings'] = result['single_embeddings'][
          :num_tokens
      ].astype(np.float16)
    if 'pair_embeddings' in result:
      embeddings['pair_embeddings'] = result['pair_embeddings'][
          :num_tokens, :num_tokens
      ].astype(np.float16)
    return embeddings or None

  def extract_distogram(
      self, result: model.ModelResult, num_tokens: int
  ) -> np.ndarray | None:
    """Extracts distogram from model outputs."""
    if 'distogram' not in result['distogram']:
      return None
    distogram = result['distogram']['distogram'][:num_tokens, :num_tokens, :]
    return distogram


def make_model_runner(
    model_name: str,
    device: jax.Device,
    model_dir: epath.PathLike | None = None,
    *,
    num_recycles: int | None = None,
    num_sampling_steps: int | None = None,
    num_diffusion_samples: int = 5,
    use_templates: bool = True,
    use_dropout: bool = False,
    num_msa: int | None = None,
    num_extra_msa: int | None = None,
    bfloat16: str | None = None,
    flash_attention_implementation: str = 'auto',
    glu_kernel: str = 'auto',
    weights_precision: str = 'int8',
    download_weights: bool = True,
    return_embeddings: bool = False,
    return_distogram: bool = False,
):
  """Build any registered predictor using its own engine and default budgets.

  Weights are located/downloaded here and loaded lazily by ``model_params``.
  Template support defaults on for resident AF2 runners, whose later requests
  may contain templates. AF3-family template settings come from the registry.
  """
  spec = model_registry.get(model_name)
  model_name = spec.name
  if spec.engine == 'af2':
    from alphafold3.af2 import inference as af2_inference

    model_dir = weights.ensure_af2_params(model_dir, download=download_weights)
    kwargs = {}
    if num_msa is not None:
      kwargs['num_msa'] = num_msa
    if num_extra_msa is not None:
      kwargs['num_extra_msa'] = num_extra_msa
    if bfloat16 is not None:
      if bfloat16 not in ('none', 'all', 'intermediate'):
        raise ValueError(f'AF2 does not support bfloat16={bfloat16!r}')
      kwargs['use_bfloat16'] = bfloat16 != 'none'
    return af2_inference.AF2ModelRunner(
        spec, device=device, model_dir=model_dir,
        num_recycles=3 if num_recycles is None else num_recycles,
        use_templates=use_templates, use_dropout=use_dropout, **kwargs)
  if flash_attention_implementation == 'auto':
    device_platform = getattr(device, 'platform', None)
    if device_platform in ('cpu', 'mps'):
      flash_attention_implementation = 'xla'
      if glu_kernel == 'auto':
        glu_kernel = 'xla'
    else:
      cap_str = getattr(device, 'compute_capability', None)
      _picked = _platform.attention_config(
          device_platform if device_platform in ('gpu', 'tpu') else None,
          float(cap_str) if cap_str else None,
      )
      flash_attention_implementation = _picked['attention']
      if glu_kernel == 'auto' and _picked.get('glu'):
        glu_kernel = _picked['glu']
  model_dir = weights.ensure_weights(
      model_name, model_dir, download=download_weights,
      precision=weights_precision)
  return ModelRunner(
      config=make_model_config(
          model_name=model_name,
          num_recycles=(spec.default_num_recycles if num_recycles is None else num_recycles),
          num_sampling_steps=num_sampling_steps,
          num_diffusion_samples=num_diffusion_samples,
          flash_attention_implementation=flash_attention_implementation,
          glu_kernel=glu_kernel, bfloat16=bfloat16, num_msa=num_msa,
          return_embeddings=return_embeddings, return_distogram=return_distogram),
      device=device, model_dir=model_dir, use_dropout=use_dropout)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ResultsForSeed:
  """Stores the inference results (diffusion samples) for a single seed.

  Attributes:
    seed: The seed used to generate the samples.
    inference_results: The inference results, one per sample.
    full_fold_input: The fold input that must also include the results of
      running the data pipeline - MSA and templates.
    embeddings: The final trunk single and pair embeddings, if requested.
    distogram: The token distance histogram, if requested.
  """

  seed: int
  inference_results: Sequence[model.InferenceResult]
  full_fold_input: folding_input.Input
  embeddings: dict[str, np.ndarray] | None = None
  distogram: np.ndarray | None = None


def _precompile(model_runner, model_name, model_dir, token_counts):
  """Compile the model for each token count, then return without folding.

  A DUMMY sequence is folded through the ordinary code path. That is
  deliberate: the persistent cache key covers the whole jit configuration, so
  rebuilding the graph some other way is a way to compile something subtly
  different, and driving the real path cannot drift from what a fold does. By
  the time this runs the parameters are loaded anyway.

  Token counts alone do not define the signature: MSA depth, structural tokens,
  bond axes and model settings can also change it. The zero language features
  below do not warm the language tower. Use ordinary prediction on representative
  inputs when warming a cache for real workloads.
  """
  from alphafold3.constants import decoded_ccd
  from alphafold3.model import model_registry

  spec = model_registry.get(model_name)
  ccd = decoded_ccd.get_ccd()
  for n_tokens in token_counts:
    t0 = time.time()
    fold_input = folding_input.Input(
        name='precompile', rng_seeds=[0],
        chains=[folding_input.ProteinChain(
            id='A', sequence='G' * max(n_tokens - 60, 8), ptms=[],
            unpaired_msa='', paired_msa='', templates=[])])
    featurise = lambda **kw: featurisation.featurise_input(
        fold_input=fold_input, ccd=ccd, buckets=[n_tokens], **kw)
    batch = featurise()[0]
    if spec.featurise:
      n = int(np.asarray(batch['token_index']).shape[-1])
      lm_pair = None
      if spec.featurise.get('lm_pair'):
        lm_pair = np.zeros(
            (n, n, model_runner._model_config.evoformer.pair_channel),
            np.float32)
      esm = None
      if spec.featurise.get('esm'):
        esm = np.zeros((int(np.asarray(batch['is_protein']).sum()), 2560),
                       np.float32)
      batch = model_features.apply(
          batch, spec, refeaturise=featurise, model_dir=model_dir, esm=esm,
          has_msa=False, fold_input=fold_input, lm_pair=lm_pair)
    jax.block_until_ready(
        model_runner.run_inference(batch, jax.random.PRNGKey(0)))
    print(f'  compiled {model_name} for {n_tokens} tokens in '
          f'{time.time() - t0:.1f} s')
  print('Precompiled synthetic feature signatures. Reuse --cache_dir; '
        'different settings, features or language-tower lengths may compile.')


def _protein_sequences(fold_input):
  return [c.sequence for c in fold_input.chains
          if isinstance(c, folding_input.ProteinChain)]


def _resolve_esm(use_esm, fold_input, model_runner):
  """Resolve ESM2 rows or ESM-C rows and shim parameters for featurisation.

  Both families fold from a language model, but they consume different things:
  chai-1 takes ESM2's last hidden state as a TOKEN feature, and ESMFold2 takes
  ESM-C's states through its own shim to become a PAIR representation. One flag
  covers both because the choice is the model's, not the user's.

  Resolved HERE rather than in main because it depends on the sequence, and one
  run can hold several fold inputs.
  """
  spec = model_registry.get(model_runner.model_name)
  if use_esm is None:
    use_esm = spec.language_model is not None
  if not use_esm:
    return None, None
  if spec.language_model is None:
    raise ValueError(f'{spec.name} does not read a language model')
  from alphafold3.model import weights as weights_lib
  from alphafold3.model import esm

  model_name = spec.name
  sequences = _protein_sequences(fold_input)

  if model_name == 'chai1':
    if not sequences:
      # The ESM2 projection has no bias, so no protein rows contribute zero.
      return None, None
    print('Running the ESM2 tower for chai-1...')
    # Rows follow input-chain order; model_features maps them to cleaned batch
    # tokens by chain ID and residue index.
    # chai-lab hands ESM2 its entity sequence, each residue as gemmi's tabulated
    # one-letter code when that is one of the twenty (chai_lab 0.6.1
    # data/parsing/structure/sequence.py:55-72): a modified residue reads its
    # parent's letter where gemmi lists one (SEP -> S, PCA -> E) and X otherwise
    # (HY3, a cap) -- constants/chai1_esm_letters.py.
    from alphafold3.constants import chai1_esm_letters
    sequences = []
    for c in fold_input.chains:
      if not isinstance(c, folding_input.ProteinChain):
        continue
      mods = {p: code for code, p in (c.ptms or ())}
      sequences.append(''.join(
          chai1_esm_letters.esm_letter(mods[i + 1]) if i + 1 in mods else a
          for i, a in enumerate(c.sequence)))
    rows = esm.embed(sequences, weights_lib.default_dir('esm2'), 'esm2')
    print(f'ESM2 embeddings {rows.shape}')
    return rows, None

  tower = spec.language_model
  print(f'Running the {tower} tower for {model_name}'
        f'{"" if len(sequences) == 1 else f" ({len(sequences)} chains)"}...')
  # Expand hidden states onto the full token grid before the shim: its biases
  # contribute to RNA, DNA and ligand pairs even without any protein chains.
  sequences = [
      ''.join('X' if i + 1 in {p for _, p in (c.ptms or ())} else a
              for i, a in enumerate(c.sequence))
      for c in fold_input.chains if isinstance(c, folding_input.ProteinChain)]
  rows = (esm.embed(sequences, weights_lib.default_dir(tower), 'esmc', tower)
          if sequences else None)
  return None, (rows, esm.load_shim_params(model_runner.model_dir, model_name))


_FEATURISE_LOCK = threading.RLock()


def _snapshot_model_feature_globals() -> dict[str, object]:
  return {
      'ATOMIZED_RESIDUES': features.ATOMIZED_RESIDUES,
      'INPUT_HAD_TEMPLATES': model_features.INPUT_HAD_TEMPLATES,
      'FREE_RESIDUE_CHAINS': model_features.FREE_RESIDUE_CHAINS,
  }


def _restore_model_feature_globals(snapshot: dict[str, object]) -> None:
  features.ATOMIZED_RESIDUES = snapshot['ATOMIZED_RESIDUES']
  model_features.INPUT_HAD_TEMPLATES = snapshot['INPUT_HAD_TEMPLATES']
  model_features.FREE_RESIDUE_CHAINS = snapshot['FREE_RESIDUE_CHAINS']


def prepare_structure_examples(
    fold_input: folding_input.Input,
    model_runner: ModelRunner,
    *,
    buckets: Sequence[int] | None = None,
    ref_max_modified_date: datetime.date | None = None,
    conformer_max_iterations: int | None = None,
    resolve_msa_overlaps: bool = True,
    fix_standalone_glycans: bool = False,
    use_esm: bool | None = None,
    featurise_off: Sequence[str] = (),
    cyclic: bool | Sequence[str] = False,
    defer_esm: bool = False,
) -> tuple[folding_input.Input, list[features.BatchDict], dict[str, object] | None]:
  """CPU-side featurisation and pre-forward output validation.

  Returns ``(prepared_fold_input, featurised_examples, deferred_apply_ctx)``.
  When ``defer_esm=True`` and the model uses a GPU language tower (Chai-1 or
  ESMFold2), ``model_features.apply`` is deferred to ``run_prepared_structure``
  so a background CPU producer thread never contends with GPU inference.
  """
  ccd = decoded_ccd.get_ccd(user_ccd=fold_input.user_ccd)
  original_user_ccd = fold_input.user_ccd
  fold_input, dropped = fold_input.expand_crosslinks(ccd=ccd)
  if fold_input.user_ccd != original_user_ccd:
    ccd = decoded_ccd.get_ccd(user_ccd=fold_input.user_ccd)
  for linker, a, b in dropped:
    logging.warning('Dropped overlapping crosslink %s %s-%s', linker, a, b)
  print(f'Featurising data with {len(fold_input.rng_seeds)} seed(s)...')
  featurisation_start_time = time.time()
  spec = model_registry.get(model_runner.model_name)
  if featurise_off:
    spec = spec.without(featurise_off)
  model_features.check_constraints_supported(fold_input, spec)
  with _FEATURISE_LOCK:
    fold_input = model_features.prepare_input(fold_input, spec, ccd=ccd)
    featurise = functools.partial(
        featurisation.featurise_input,
        fold_input=fold_input,
        buckets=buckets,
        ccd=ccd,
        **model_registry.featurise_kwargs(spec),
        ref_max_modified_date=ref_max_modified_date,
        conformer_max_iterations=conformer_max_iterations,
        resolve_msa_overlaps=resolve_msa_overlaps,
        fix_standalone_glycans=fix_standalone_glycans,
    )
    featurised_examples = list(featurise(verbose=True))
    for example in featurised_examples:
      model_features.check_template_features_supported(fold_input, example)
    if featurise_off:
      print(f'Featurisation conventions switched OFF: {", ".join(featurise_off)}')
    deferred = None
    needs_gpu_esm = bool(
        defer_esm
        and (spec.featurise or cyclic)
        and use_esm is not False
        and spec.language_model is not None
    )
    if (spec.featurise or cyclic) and needs_gpu_esm:
      deferred = {
          'spec': spec,
          'featurise': featurise,
          'use_esm': use_esm,
          'cyclic': cyclic,
          'globals': _snapshot_model_feature_globals(),
      }
    elif spec.featurise or cyclic:
      featurised_examples = _apply_model_features(
          featurised_examples, fold_input, model_runner, spec, featurise,
          use_esm=use_esm, cyclic=cyclic,
      )
  if featurised_examples and deferred is None:
    # Validate identities, declared links and CCD publication once before any forward.
    _validate_output_layout(featurised_examples[0], fold_input)
  print(
      f'Featurising data with {len(fold_input.rng_seeds)} seed(s) took'
      f' {time.time() - featurisation_start_time:.2f} seconds.'
  )
  return fold_input, featurised_examples, deferred


def _validate_output_layout(
    example: features.BatchDict, fold_input: folding_input.Input
) -> None:
  layout = features.ConvertModelOutput.from_data_dict(example)
  empty = layout.empty_output_struc
  if hasattr(empty, 'to_mmcif_dict'):
    finalize_prediction_cif_dict(empty.to_mmcif_dict(), fold_input)
  else:
    finalize_prediction_cif(empty.to_mmcif(), fold_input)


def _apply_model_features(
    featurised_examples: Sequence[features.BatchDict],
    fold_input: folding_input.Input,
    model_runner: ModelRunner,
    spec: model_registry.ModelSpec,
    featurise,
    *,
    use_esm: bool | None,
    cyclic: bool | Sequence[str],
) -> list[features.BatchDict]:
  has_msa = model_features.input_has_msa(fold_input, spec)
  esm_embeddings, lm_hidden = _resolve_esm(use_esm, fold_input, model_runner)
  applied = []
  cached_lm_pair = None
  cached_tokens = None
  for example, seed in zip(featurised_examples, fold_input.rng_seeds, strict=True):
    reuse_lm = (
        cached_lm_pair is not None
        and cached_tokens is not None
        and np.array_equal(example['token_index'], cached_tokens)
    )
    out = model_features.apply(
        example, spec,
        refeaturise=lambda: featurise(verbose=False),
        model_dir=model_runner.model_dir,
        esm=esm_embeddings,
        lm_hidden=None if reuse_lm else lm_hidden,
        lm_pair=cached_lm_pair if reuse_lm else None,
        has_msa=has_msa,
        fold_input=fold_input,
        cyclic=cyclic,
        seed=seed,
        num_msa=_runtime_flag(_NUM_MSA),
    )
    if cached_lm_pair is None and lm_hidden is not None and 'lm_pair' in out:
      cached_lm_pair = out['lm_pair']
      cached_tokens = np.array(example['token_index'], copy=True)
    applied.append(out)
  return applied


def run_prepared_structure(
    fold_input: folding_input.Input,
    featurised_examples: Sequence[features.BatchDict],
    model_runner: ModelRunner,
    *,
    deferred: dict[str, object] | None = None,
) -> Sequence[ResultsForSeed]:
  """Run GPU inference and extraction on examples prepared by prepare_structure_examples."""
  if deferred is not None:
    with _FEATURISE_LOCK:
      saved = _snapshot_model_feature_globals()
      try:
        if 'globals' in deferred:
          _restore_model_feature_globals(deferred['globals'])
        featurised_examples = _apply_model_features(
            featurised_examples, fold_input, model_runner,
            deferred['spec'], deferred['featurise'],
            use_esm=deferred['use_esm'], cyclic=deferred['cyclic'],
        )
      finally:
        _restore_model_feature_globals(saved)
    if featurised_examples:
      _validate_output_layout(featurised_examples[0], fold_input)
  print(
      'Running model inference and extracting output structure samples with'
      f' {len(fold_input.rng_seeds)} seed(s)...'
  )
  all_inference_start_time = time.time()
  all_inference_results = []
  runner_model = getattr(model_runner, 'model_name', None)
  is_af2 = False
  if isinstance(runner_model, str):
    try:
      is_af2 = model_registry.get(runner_model).engine == 'af2'
    except (KeyError, ValueError):
      is_af2 = False
  if is_af2:
    n_sets = getattr(model_runner, 'num_param_sets', 1)
    if int(_runtime_flag(_AF2_NUM_MODELS)) > 1 and not hasattr(
        model_runner, 'num_param_sets'
    ):
      raise RuntimeError(
          '--af2_num_models > 1 needs a runner that reports num_param_sets; '
          f'{type(model_runner).__name__} does not. On Colab this means the '
          'overlay did not carry af2/inference.py -- check dev/live/overlay.txt.')
    n_models = max(1, min(int(_runtime_flag(_AF2_NUM_MODELS)), n_sets))
  else:
    n_sets = 1
    n_models = 1
  if n_models > 1:
    print(f'Using {n_models} of {n_sets} AlphaFold 2 parameter sets; each is a '
          'sample of the seed.')
  for seed, example in zip(fold_input.rng_seeds, featurised_examples):
    inference_start_time = time.time()
    rng_key = jax.random.PRNGKey(seed)
    inference_results, embeddings, distogram = [], None, None
    for model_index in range(n_models):
      label = (f'seed {seed}' if n_models == 1
               else f'seed {seed}, model {model_index + 1}/{n_models}')
      print(f'Running model inference with {label}...')
      one_start = time.time()
      result = (model_runner.run_inference(example, rng_key, model_index)
                if n_models > 1 else model_runner.run_inference(example, rng_key))
      print(f'Running model inference with {label} took'
            f' {time.time() - one_start:.2f} seconds.')
      part = model_runner.extract_inference_results(
          batch=example, result=result, target_name=fold_input.name)
      inference_results.extend(part)
      if embeddings is None:
        num_tokens = len(part[0].metadata['token_chain_ids'])
        embeddings = model_runner.extract_embeddings(
            result=result, num_tokens=num_tokens)
        distogram = model_runner.extract_distogram(
            result=result, num_tokens=num_tokens)
    if model_runner.model_name == 'bioemu2':
      from alphafold3.model.pipeline import bioemu2_physicality
      bioemu2_physicality.annotate(inference_results, fold_input)
    print(f'Extracting inference results with seed {seed} took'
          f' {time.time() - inference_start_time:.2f} seconds.')
    all_inference_results.append(
        ResultsForSeed(
            seed=seed,
            inference_results=inference_results,
            full_fold_input=fold_input,
            embeddings=embeddings,
            distogram=distogram,
        )
    )
  print(
      'Running model inference and extracting output structures with'
      f' {len(fold_input.rng_seeds)} seed(s) took'
      f' {time.time() - all_inference_start_time:.2f} seconds.'
  )
  return all_inference_results


def predict_structure(
    fold_input: folding_input.Input,
    model_runner: ModelRunner,
    *,
    buckets: Sequence[int] | None = None,
    ref_max_modified_date: datetime.date | None = None,
    conformer_max_iterations: int | None = None,
    resolve_msa_overlaps: bool = True,
    fix_standalone_glycans: bool = False,
    use_esm: bool | None = None,
    featurise_off: Sequence[str] = (),
    cyclic: bool | Sequence[str] = False,
) -> Sequence[ResultsForSeed]:
  """Runs the full inference pipeline to predict structures for each seed."""
  prepared, examples, deferred = prepare_structure_examples(
      fold_input,
      model_runner,
      buckets=buckets,
      ref_max_modified_date=ref_max_modified_date,
      conformer_max_iterations=conformer_max_iterations,
      resolve_msa_overlaps=resolve_msa_overlaps,
      fix_standalone_glycans=fix_standalone_glycans,
      use_esm=use_esm,
      featurise_off=featurise_off,
      cyclic=cyclic,
  )
  return run_prepared_structure(prepared, examples, model_runner, deferred=deferred)


def write_fold_input_json(
    fold_input: folding_input.Input,
    output_dir: epath.PathLike,
) -> None:
  """Writes the input JSON to the output directory."""
  output_dir = epath.Path(output_dir)
  output_dir.mkdir(parents=True, exist_ok=True)
  path = output_dir / f'{fold_input.sanitised_name()}_data.json'
  print(f'Writing model input JSON to {path}')
  path.write_text(fold_input.to_json())


def write_outputs(
    all_inference_results: Sequence[ResultsForSeed],
    output_dir: epath.PathLike,
    job_name: str,
    *,
    compress_large_output_files: bool = False,
    save_terms_of_use: bool = True,
    save_full_outputs: bool = True,
    model_name: str | None = None,
) -> None:
  """Write predictions, or only the top structure and summary when compact.

  Library callers can select output terms with ``model_name`` without parsing
  CLI flags. Full per-sample outputs remain the default.
  """
  ranking_scores = []
  physicality = []
  max_ranking_score = None
  max_ranking_result = None
  max_ranking_input = None

  if not job_name or os.path.basename(job_name) != job_name or all(c == '.' for c in job_name) or '\\' in job_name:
    raise ValueError(f'Unsafe job_name for output files: {job_name!r}')

  output_terms = model_registry.get(model_name or _runtime_flag(_MODEL)).output_terms()

  output_dir = epath.Path(output_dir)
  output_dir.mkdir(parents=True, exist_ok=True)
  for results_for_seed in all_inference_results:
    seed = results_for_seed.seed
    for sample_idx, result in enumerate(results_for_seed.inference_results):
      if save_full_outputs:
        sample_dir = output_dir / f'seed-{seed}_sample-{sample_idx}'
        sample_dir.mkdir(parents=True, exist_ok=True)
        post_processing.write_output(
            inference_result=result,
            output_dir=sample_dir,
            name=f'{job_name}_seed-{seed}_sample-{sample_idx}',
            compress=compress_large_output_files,
            fold_input=results_for_seed.full_fold_input,
            keep_license=save_terms_of_use,
        )
      if 'physicality' in result.metadata:
        if save_full_outputs:
          (sample_dir / f'{job_name}_seed-{seed}_sample-{sample_idx}_physicality.json').write_text(
              json.dumps(result.metadata['physicality'], indent=2) + '\n')
        physicality.append({'seed': seed, 'sample': sample_idx, **{
            k: result.metadata['physicality'][k] for k in ('status', 'reason')
            if k in result.metadata['physicality']}})
      ranking_score = float(result.metadata['ranking_score'])
      # WHICH model produced it. The name is already in the sample's mmCIF
      # (`_software.version`, from InferenceResult.model_id), but finding out
      # that model_4 won meant opening five files. For AF3 this is the version
      # string and constant across samples, so the column is only added when
      # the samples actually differ.
      model_tag = getattr(result, 'model_id', b'') or b''
      if isinstance(model_tag, bytes):
        model_tag = model_tag.rstrip(b'\x00').decode('ascii', 'replace')
      ranking_scores.append((seed, sample_idx, ranking_score, model_tag))
      if (
          max_ranking_score is None
          or (
              math.isfinite(ranking_score)
              and (
                  not math.isfinite(max_ranking_score)
                  or ranking_score > max_ranking_score
              )
          )
      ):
        max_ranking_score = ranking_score
        max_ranking_result = result
        max_ranking_input = results_for_seed.full_fold_input

    if save_full_outputs and (embeddings := results_for_seed.embeddings):
      embeddings_dir = output_dir / f'seed-{seed}_embeddings'
      embeddings_dir.mkdir(parents=True, exist_ok=True)
      post_processing.write_embeddings(
          embeddings=embeddings,
          output_dir=embeddings_dir,
          name=f'{job_name}_seed-{seed}',
      )

    if save_full_outputs and (distogram := results_for_seed.distogram) is not None:
      distogram_dir = output_dir / f'seed-{seed}_distogram'
      distogram_dir.mkdir(parents=True, exist_ok=True)
      distogram_path = distogram_dir / f'{job_name}_seed-{seed}_distogram.npz'
      with io.BytesIO() as bio:
        np.savez_compressed(bio, distogram=distogram.astype(np.float16))
        distogram_path.write_bytes(bio.getvalue())

  if max_ranking_result is not None:  # True iff ranking_scores non-empty.
    post_processing.write_output(
        inference_result=max_ranking_result,
        output_dir=output_dir,
        # The output terms of use are the same for all seeds/samples.
        terms_of_use=output_terms if save_terms_of_use else None,
        name=job_name,
        compress=compress_large_output_files,
        fold_input=max_ranking_input,
        keep_license=save_terms_of_use,
        save_full_confidences=save_full_outputs,
    )
    # Save csv of ranking scores with seeds and sample indices, to allow easier
    # comparison of ranking scores across different runs.
    if not save_full_outputs:
      if top_physicality := max_ranking_result.metadata.get('physicality'):
        (output_dir / f'{job_name}_physicality.json').write_text(json.dumps(top_physicality, indent=2) + '\n')
      return
    if physicality:
      (output_dir / f'{job_name}_physicality.json').write_text(json.dumps(physicality, indent=2) + '\n')
    ranking_scores_csv_path = output_dir / f'{job_name}_ranking_scores.csv'
    with ranking_scores_csv_path.open('w') as f:
      writer = csv.writer(f)
      tags = {r[3] for r in ranking_scores}
      if len(tags) > 1:
        writer.writerow(['seed', 'sample', 'ranking_score', 'model'])
        writer.writerows(ranking_scores)
      else:
        # One model, so the column would be the same word five times.
        writer.writerow(['seed', 'sample', 'ranking_score'])
        writer.writerows([r[:3] for r in ranking_scores])
  else:
    raise ValueError('No inference samples were produced')


def replace_db_dir(
    path_with_db_dir: epath.PathLike, db_dirs: Sequence[str]
) -> str:
  """Replaces the DB_DIR placeholder in a path with the given DB_DIR."""
  path_with_db_dir = os.fspath(path_with_db_dir)
  template = string.Template(path_with_db_dir)
  if 'DB_DIR' in template.get_identifiers():
    for db_dir in db_dirs:
      path = template.substitute(DB_DIR=db_dir)
      if epath.Path(path).exists():
        return path
    raise FileNotFoundError(
        f'{path_with_db_dir} with ${{DB_DIR}} not found in any of {db_dirs}.'
    )
  if (sharded_paths := shards.get_sharded_paths(path_with_db_dir)) is not None:
    db_exists = all(epath.Path(p).exists() for p in sharded_paths)
  else:
    db_exists = epath.Path(path_with_db_dir).exists()
  if not db_exists:
    raise FileNotFoundError(f'{path_with_db_dir} does not exist.')
  return path_with_db_dir


@overload
def process_fold_input(
    fold_input: folding_input.Input,
    data_pipeline_config: pipeline.DataPipelineConfig | None,
    *,
    model_runner: None,
    output_dir: epath.PathLike,
    buckets: Sequence[int] | None = None,
    use_esm: bool | None = None,
    featurise_off: Sequence[str] = (),
    cyclic: bool | Sequence[str] = False,
    ref_max_modified_date: datetime.date | None = None,
    conformer_max_iterations: int | None = None,
    resolve_msa_overlaps: bool = True,
    fix_standalone_glycans: bool = False,
    force_output_dir: bool = False,
    compress_large_output_files: bool = False,
    save_terms_of_use: bool = True,
) -> folding_input.Input:
  ...


@overload
def process_fold_input(
    fold_input: folding_input.Input,
    data_pipeline_config: pipeline.DataPipelineConfig | None,
    *,
    model_runner: ModelRunner,
    output_dir: epath.PathLike,
    buckets: Sequence[int] | None = None,
    use_esm: bool | None = None,
    featurise_off: Sequence[str] = (),
    cyclic: bool | Sequence[str] = False,
    ref_max_modified_date: datetime.date | None = None,
    conformer_max_iterations: int | None = None,
    resolve_msa_overlaps: bool = True,
    fix_standalone_glycans: bool = False,
    force_output_dir: bool = False,
    compress_large_output_files: bool = False,
    save_terms_of_use: bool = True,
) -> Sequence[ResultsForSeed]:
  ...


def process_fold_input(
    fold_input: folding_input.Input,
    data_pipeline_config: pipeline.DataPipelineConfig | None,
    *,
    model_runner: ModelRunner | None,
    output_dir: epath.PathLike,
    buckets: Sequence[int] | None = None,
    use_esm: bool | None = None,
    featurise_off: Sequence[str] = (),
    cyclic: bool | Sequence[str] = False,
    ref_max_modified_date: datetime.date | None = None,
    conformer_max_iterations: int | None = None,
    resolve_msa_overlaps: bool = True,
    fix_standalone_glycans: bool = False,
    force_output_dir: bool = False,
    compress_large_output_files: bool = False,
    save_terms_of_use: bool = True,
) -> folding_input.Input | Sequence[ResultsForSeed]:
  """Runs data pipeline and/or inference on a single fold input.

  Args:
    fold_input: Fold input to process.
    data_pipeline_config: Data pipeline config to use. If None, skip the data
      pipeline.
    model_runner: Model runner to use. If None, skip inference.
    output_dir: Output directory to write to.
    buckets: Bucket sizes to pad the data to, to avoid excessive re-compilation
      of the model. If None, calculate the appropriate bucket size from the
      number of tokens. If not None, must be a sequence of at least one integer,
      in strictly increasing order. Will raise an error if the number of tokens
      is more than the largest bucket size.
    ref_max_modified_date: Optional maximum date that controls whether to allow
      use of model coordinates for a chemical component from the CCD if RDKit
      conformer generation fails and the component does not have ideal
      coordinates set. Only for components that have been released before this
      date the model coordinates can be used as a fallback.
    conformer_max_iterations: Optional override for maximum number of iterations
      to run for RDKit conformer search.
    resolve_msa_overlaps: Whether to deduplicate unpaired MSA against paired
      MSA. The default behaviour matches the method described in the AlphaFold 3
      paper. Set this to false if providing custom paired MSA using the unpaired
      MSA field to keep it exactly as is as deduplication against the paired MSA
      could break the manually crafted pairing between MSA sequences.
    fix_standalone_glycans: If True, standalone glycans are preserved when
      filter_leaving_atoms is True. This is False by default to match the
      AlphaFold 3 paper. Note that the model has been trained with the default
      setting, so setting this to True may cause non-standard behaviour of the
      model.
    force_output_dir: If True, do not create a new output directory even if the
      existing one is non-empty. Instead use the existing output directory and
      potentially overwrite existing files. If False, create a new timestamped
      output directory instead if the existing one is non-empty.
    compress_large_output_files: If True, compress large output files (mmCIF and
      confidences JSON) using zstandard.
    save_terms_of_use: If True, write the terms of use to the output directory
      and add the license to the output mmCIF file.

  Returns:
    The processed fold input, or the inference results for each seed.

  Raises:
    ValueError: If the fold input has no chains.
  """
  print(f'\nRunning fold job {fold_input.name}...')
  fold_input, dropped = fold_input.expand_crosslinks()
  for linker, a, b in dropped:
    logging.warning('Dropped overlapping crosslink %s %s-%s', linker, a, b)

  if not fold_input.chains:
    raise ValueError('Fold input has no chains.')

  output_dir = epath.Path(output_dir)
  if not force_output_dir and output_dir.exists() and any(output_dir.iterdir()):
    new_output_dir = (
        output_dir.parent
        / f'{output_dir.name}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}'
    )
    print(
        f'Output will be written in {new_output_dir} since {output_dir} is'
        ' non-empty.'
    )
    output_dir = new_output_dir
  else:
    print(f'Output will be written in {output_dir}')

  if data_pipeline_config is None:
    print('Skipping data pipeline...')
  else:
    print('Running data pipeline...')
    fold_input = pipeline.DataPipeline(data_pipeline_config).process(fold_input)

  if _runtime_flag(_USE_MSA_SERVER):
    from alphafold3.data import msa_server as _msa_server
    _msa_server.save_msas(fold_input, output_dir)

  write_fold_input_json(fold_input, output_dir)
  if model_runner is None:
    print('Skipping model inference...')
    output = fold_input
  else:
    print(
        f'Predicting 3D structure for {fold_input.name} with'
        f' {len(fold_input.rng_seeds)} seed(s)...'
    )
    all_inference_results = predict_structure(
        fold_input=fold_input,
        model_runner=model_runner,
        buckets=buckets,
        use_esm=use_esm,
        featurise_off=featurise_off,
        cyclic=cyclic,
        ref_max_modified_date=ref_max_modified_date,
        conformer_max_iterations=conformer_max_iterations,
        resolve_msa_overlaps=resolve_msa_overlaps,
        fix_standalone_glycans=fix_standalone_glycans,
    )
    print(f'Writing outputs with {len(fold_input.rng_seeds)} seed(s)...')
    write_outputs(
        all_inference_results=all_inference_results,
        output_dir=output_dir,
        job_name=fold_input.sanitised_name(),
        compress_large_output_files=compress_large_output_files,
        save_terms_of_use=save_terms_of_use,
    )
    output = all_inference_results

  print(f'Fold job {fold_input.name} done, output written to {output_dir}\n')
  return output


def main(_):
  # Suppress tokamax noise: autotuning cache-miss spam and CPU-fallback errors
  # for gated_linear_unit (tokamax logs at ERROR but handles the fallback).
  # tokamax uses absl logging, which has its own handler that doesn't propagate
  # to the root logger — so we attach the filter to both.
  class _SuppressTokamax(logging.Filter):
    def filter(self, record):
      msg = record.getMessage()
      return 'Autotuning cache miss' not in msg and 'Failed to run implementation' not in msg
  _tokamax_filter = _SuppressTokamax()
  logging.getLogger().addFilter(_tokamax_filter)
  logging.getLogger('absl').addFilter(_tokamax_filter)
  try:
    absl_logging.get_absl_handler().addFilter(_tokamax_filter)
  except Exception:
    pass

  # Suppress int64-truncation UserWarning from featurization (expected without
  # JAX_ENABLE_X64).
  warnings.filterwarnings('ignore', message='.*int64.*')

  # Reduce absl verbosity so pipeline INFO logs (bucket sizes etc.) are hidden.
  absl_logging.set_verbosity(absl_logging.WARNING)

  if _CACHE_DIR.value is not None:
    _jax_cache = os.path.join(_CACHE_DIR.value, 'jax')
    os.makedirs(_jax_cache, exist_ok=True)
    jax.config.update('jax_compilation_cache_dir', _jax_cache)
    # Deliberately NOT lowering jax_persistent_cache_min_{entry_size_bytes,
    # compile_time_secs}. Tried on 6MRR/openbind0: it grows the cache 3.5 -> 4.1 MB
    # and changes a warm start by 0.04 s (16.35 -> 16.31), because what the
    # defaults exclude is not where the time is.
    #
    # Where it IS, measured cold vs warm across two processes with this cache:
    #   first inference   69.09 s  ->  16.35 s     (the cache is worth ~53 s)
    #   later inference    5.45 s  ->   5.44 s
    # The 10.8 s that survives is TRACING AND LOWERING, which the persistent
    # cache cannot skip -- it stores the compiled executable, but JAX still has
    # to trace and lower the graph to know which entry to fetch.

  if sum(p is not None for p in (_JSON_PATH.value, _CIF_PATH.value, _INPUT_DIR.value)) != 1:
    raise ValueError(
        'Exactly one of --json_path, --cif_path or --input_dir must be specified.'
    )

  if not _RUN_INFERENCE.value and not _RUN_DATA_PIPELINE.value:
    raise ValueError(
        'At least one of --run_inference or --run_data_pipeline must be'
        ' set to true.'
    )

  if _INPUT_DIR.value is not None:
    fold_inputs = folding_input.load_fold_inputs_from_dir(_INPUT_DIR.value)
  elif _JSON_PATH.value is not None:
    fold_inputs = folding_input.load_fold_inputs_from_path(_JSON_PATH.value)
  elif _CIF_PATH.value is not None:
    from alphafold3.common.annotated_cif import annotated_cif_to_input
    fold_inputs = [annotated_cif_to_input(_CIF_PATH.value, model=_MODEL.value,
                                         max_template_date=datetime.date.fromisoformat(_MAX_TEMPLATE_DATE.value))]
  else:
    raise AssertionError(
        'Exactly one of --json_path, --cif_path or --input_dir must be specified.'
    )
  # MATERIALISED so the inputs can be inspected before the model is built:
  # AlphaFold 2 has to know whether any input carries a template, because that
  # decides the graph (template embedder on) and the parameter sets (the
  # template-trained 1 and 2 rather than 1-5). Fold inputs are JSON specs, so
  # this holds specs, not features.
  fold_inputs = list(fold_inputs)
  # crosslinks -> ligands and bonds, before anything reads the chains (the data pipeline, the checks below)
  expanded = []
  for fold_input in fold_inputs:
    if not fold_input.crosslinks:
      expanded.append(fold_input)
      continue
    variants = [fold_input]
    if _SAMPLE_CROSSLINK_COMBINATIONS.value is not None:
      if _SAMPLE_CROSSLINK_COMBINATIONS.value < 1:
        raise ValueError(
            '--sample_crosslink_combinations must be >= 1, got '
            f'{_SAMPLE_CROSSLINK_COMBINATIONS.value}'
        )
      variants = [
          dataclasses.replace(fold_input, name=f'{fold_input.name}_{tag}',
                              crosslinks=tuple(crosslinks_lib.flat(links)))
          for tag, links in crosslinks_lib.combinations(
              crosslinks_lib.regroup(fold_input.crosslinks), _SAMPLE_CROSSLINK_COMBINATIONS.value)]
      print(f'{fold_input.name}: {len(variants)} crosslink combinations of'
            f' {_SAMPLE_CROSSLINK_COMBINATIONS.value}')
    for variant in variants:
      variant, dropped = variant.expand_crosslinks(
          remove_overlapping=_REMOVE_OVERLAPPING_CROSSLINKS.value)
      for name, a, b in dropped:
        print(f'{variant.name}: dropped crosslink {name} {a[0]}{a[1]}-{b[0]}{b[1]}:'
              ' a residue already carries one')
      expanded.append(variant)
  fold_inputs = expanded
  # before any weights load: a model that cannot honour pocket/contact constraints refuses them up front
  for fold_input in fold_inputs:
    model_features.check_constraints_supported(fold_input, model_registry.get(_MODEL.value))
    model_features.check_templates_supported(fold_input, model_registry.get(_MODEL.value))

  if _OUTPUT_DIR.value is None:
    raise ValueError('Output directory must be specified with --output_dir.')

  # Make sure we can create the output directory before running anything.
  try:
    _OUTPUT_DIR.value.mkdir(parents=True, exist_ok=True)
  except OSError as e:
    print(f'Failed to create output directory {_OUTPUT_DIR.value}: {e}')
    raise

  jax_backend = _resolve_jax_backend() if _RUN_INFERENCE.value else None
  if _RUN_INFERENCE.value and _FLASH_ATTENTION_IMPLEMENTATION.value == 'auto':
    # Resolved HERE, after the backend is known and before the validation
    # below, so an auto run lands on a value those checks already accept.
    # `flags.FLAGS.<name> = v`, NOT `_HOLDER.value = v`: a FlagHolder's value
    # is a read-only property, so the assignment form raises AttributeError.
    # The CPU fallback below has always been written the second way, i.e. it
    # would have raised the moment it ran.
    if jax_backend in (JaxBackend.CPU, JaxBackend.MPS):
      flags.FLAGS.flash_attention_implementation = 'xla'
      print(f'--flash_attention_implementation=auto -> xla ({jax_backend})')
    else:
      from alphafold3.model.components import platform as _platform
      _picked = _platform.attention_config()
      flags.FLAGS.flash_attention_implementation = _picked['attention']
      print(f'--flash_attention_implementation=auto -> '
            f'{_picked["attention"]}: {_picked["reason"]}')
      # The GLU is a SEPARATE choice from the attention one (an A100 wants
      # Triton attention with a Pallas GLU), so the probe answers both. Only
      # fill it in when the user left --glu_kernel alone.
      if _GLU_KERNEL.value == 'auto' and _picked.get('glu'):
        flags.FLAGS.glu_kernel = _picked['glu']
        print(f'--glu_kernel=auto -> {_picked["glu"]}')
  if _RUN_INFERENCE.value:
    # Fail early on incompatible devices, but only if we're running inference.
    if jax_backend == JaxBackend.CPU:
      if _FLASH_ATTENTION_IMPLEMENTATION.value != 'xla':
        if _JAX_BACKEND.value == JaxBackend.AUTO:
          # The CPU was auto-detected rather than asked for, so pick the only
          # flash attention implementation that can run on it.
          print(
              'Setting --flash_attention_implementation=xla, required for'
              ' CPU-only inference.'
          )
          flags.FLAGS.flash_attention_implementation = 'xla'
        else:
          raise ValueError(
              'For CPU-only inference, the --flash_attention_implementation'
              ' must be set to "xla".'
          )
    elif jax_backend == JaxBackend.MPS:
      if _FLASH_ATTENTION_IMPLEMENTATION.value != 'xla':
        raise ValueError(
            'For MPS inference, --flash_attention_implementation must be set'
            ' to "xla".'
        )
    elif jax_backend == JaxBackend.TPU:
      # Nothing to validate: the compute-capability rules below are CUDA's, and
      # the only attention implementation with a TPU backend is XLA, which
      # --flash_attention_implementation=auto already picks.
      pass
    elif jax_backend == JaxBackend.GPU:
      gpu_devices = jax.local_devices(backend='gpu')
      if gpu_devices:
        if not 0 <= _GPU_DEVICE.value < len(gpu_devices):
          raise ValueError(
              f'--gpu_device={_GPU_DEVICE.value} is out of range for'
              f' {len(gpu_devices)} GPU device(s).'
          )
        compute_capability = gpu_devices[_GPU_DEVICE.value].compute_capability
        if compute_capability.startswith('gfx'):
          raise NotImplementedError(
              f'Detected AMD GPU {gpu_devices[_GPU_DEVICE.value].device_kind} '
              ' which is not currently supported.'
          )
        # We now assume we have an NVIDIA GPU with a numeric compute capability.
        compute_capability = float(compute_capability)
        if compute_capability < 6.0:
          raise ValueError(
              'AlphaFold 3 requires at least GPU compute capability 6.0 (see'
              ' https://developer.nvidia.com/cuda-gpus).'
          )
        elif 7.0 <= compute_capability < 8.0:
          xla_flags = os.environ.get('XLA_FLAGS')
          required_flag = (
              '--xla_disable_hlo_passes=custom-kernel-fusion-rewriter'
          )
          if not xla_flags or required_flag not in xla_flags:
            raise ValueError(
                'For devices with GPU compute capability 7.x (see'
                ' https://developer.nvidia.com/cuda-gpus) the ENV XLA_FLAGS'
                f' must include "{required_flag}".'
            )
          # 'volta' belongs here too: colabfold-legacy-kernels is the ONE
          # fused attention a 7.x card can run, and this check predates it.
          # Triton and cuDNN still cannot, so they still raise.
          if _FLASH_ATTENTION_IMPLEMENTATION.value not in ('xla', 'volta'):
            raise ValueError(
                'For devices with GPU compute capability 7.x (see'
                ' https://developer.nvidia.com/cuda-gpus) the'
                ' --flash_attention_implementation must be "xla", or "volta"'
                ' with colabfold-legacy-kernels installed.'
            )
    else:
      raise ValueError(f'Unsupported JAX backend: {jax_backend}')

  max_template_date = datetime.date.fromisoformat(_MAX_TEMPLATE_DATE.value)
  if _RUN_DATA_PIPELINE.value:
    expand_path = lambda x: replace_db_dir(x, DB_DIR.value)
    data_pipeline_config = pipeline.DataPipelineConfig(
        jackhmmer_binary_path=_JACKHMMER_BINARY_PATH.value,  # pyrefly: ignore[bad-argument-type]
        nhmmer_binary_path=_NHMMER_BINARY_PATH.value,  # pyrefly: ignore[bad-argument-type]
        hmmalign_binary_path=_HMMALIGN_BINARY_PATH.value,  # pyrefly: ignore[bad-argument-type]
        hmmsearch_binary_path=_HMMSEARCH_BINARY_PATH.value,  # pyrefly: ignore[bad-argument-type]
        hmmbuild_binary_path=_HMMBUILD_BINARY_PATH.value,  # pyrefly: ignore[bad-argument-type]
        small_bfd_database_path=expand_path(_SMALL_BFD_DATABASE_PATH.value),
        small_bfd_z_value=_SMALL_BFD_Z_VALUE.value,
        mgnify_database_path=expand_path(_MGNIFY_DATABASE_PATH.value),
        mgnify_z_value=_MGNIFY_Z_VALUE.value,
        uniprot_cluster_annot_database_path=expand_path(
            _UNIPROT_CLUSTER_ANNOT_DATABASE_PATH.value
        ),
        uniprot_cluster_annot_z_value=_UNIPROT_CLUSTER_ANNOT_Z_VALUE.value,
        uniref90_database_path=expand_path(_UNIREF90_DATABASE_PATH.value),
        uniref90_z_value=_UNIREF90_Z_VALUE.value,
        ntrna_database_path=expand_path(_NTRNA_DATABASE_PATH.value),
        ntrna_z_value=_NTRNA_Z_VALUE.value,
        rfam_database_path=expand_path(_RFAM_DATABASE_PATH.value),
        rfam_z_value=_RFAM_Z_VALUE.value,
        rna_central_database_path=expand_path(_RNA_CENTRAL_DATABASE_PATH.value),
        rna_central_z_value=_RNA_CENTRAL_Z_VALUE.value,
        pdb_database_path=expand_path(_PDB_DATABASE_PATH.value),
        seqres_database_path=expand_path(_SEQRES_DATABASE_PATH.value),
        jackhmmer_n_cpu=_JACKHMMER_N_CPU.value,
        jackhmmer_max_parallel_shards=_JACKHMMER_MAX_PARALLEL_SHARDS.value,
        nhmmer_n_cpu=_NHMMER_N_CPU.value,
        nhmmer_max_parallel_shards=_NHMMER_MAX_PARALLEL_SHARDS.value,
        hmmsearch_n_cpu=_HMMSEARCH_N_CPU.value,
        max_template_date=max_template_date,
    )
  else:
    data_pipeline_config = None

  model_name = _MODEL.value
  for flag, var in ((_BIOEMU2_MODE, 'BIOEMU2_MODE'), (_BIOEMU2_SAMPLER, 'BIOEMU2_SAMPLER'),
                    (_BIOEMU2_POTENTIALS, 'BIOEMU2_POTENTIALS'), (_BIOEMU2_CONTACTS, 'BIOEMU2_CONTACTS'),
                    (_BIOEMU2_PROPAGATE_FROM, 'BIOEMU2_X0'), (_BIOEMU2_LAG_NS, 'BIOEMU2_LAG_NS'),
                    (_BIOEMU2_PROPAGATION_STEPS, 'BIOEMU2_STEPS'),
                    (_BIOEMU2_PHYSICALITY, 'BIOEMU2_PHYSICALITY')):
    if flag.value is not None:
      if model_registry.get(model_name).name != 'bioemu2':
        raise app.UsageError(f'--{flag.name} applies to --model bioemu2 only')
      os.environ[var] = str(flag.value)
  # chain ids -> asym_ids, which are 1-based and assigned in chain order.
  cyclic = _CYCLIC.value or False
  if cyclic and [c.lower() for c in cyclic] == ['all']:
    cyclic = True
  wants_esm = model_registry.get(model_name).language_model is not None
  # unset: the model's own default, which is its language model when it has one
  use_esm = wants_esm if _USE_ESM_EMBEDDINGS.value is None else _USE_ESM_EMBEDDINGS.value
  if use_esm and not wants_esm:
    raise ValueError(
        f'--use_esm_embeddings is for chai-1 and the ESMFold2 family; '
        f'{model_name} does not read a language model')
  if not use_esm and wants_esm:
    # Only when asked for, and the cost is not subtle for either family: see
    # the flag's help.
    print('WARNING: %s is running WITHOUT its language model'
          ' (--nouse_esm_embeddings), which is part of the model rather than an'
          ' extra; see --use_esm_embeddings.' % model_name)
  if MODEL_DIR.value is not None:
    model_dir = MODEL_DIR.value
  elif model_name == 'alphafold3':
    model_dir = _DEFAULT_MODEL_DIR
  else:
    model_dir = None  # resolved by ensure_weights below

  # The terms-of-use notice is DeepMind's, about DeepMind's parameters. It does
  # not apply when running someone else's model through this graph.
  if model_name == 'alphafold3':
    notice = textwrap.wrap(
        'Running AlphaFold 3. Please note that standard AlphaFold 3 model'
        ' parameters are only available under terms of use provided at'
        ' https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md.'
        ' If you do not agree to these terms and are using AlphaFold 3 derived'
        ' model parameters, cancel execution of AlphaFold 3 inference with'
        ' CTRL-C, and do not use the model parameters.',
        break_long_words=False,
        break_on_hyphens=False,
        width=80,
    )
    print('\n' + '\n'.join(notice) + '\n')

  if _RUN_INFERENCE.value:
    devices = jax.local_devices(backend=jax_backend)
    if jax_backend in (JaxBackend.CPU, JaxBackend.MPS):
      if not 0 <= _GPU_DEVICE.value < len(devices):
        raise ValueError(
            f'--gpu_device={_GPU_DEVICE.value} is out of range for'
            f' {len(devices)} {str(jax_backend).upper()} device(s).'
        )
      # --gpu_device indexes CPU and MPS devices too, as upstream's help says.
      device = devices[_GPU_DEVICE.value]
      print(f'Found local {str(jax_backend).upper()} devices: {devices}, using'
            f' device {_GPU_DEVICE.value}: {device}')
    elif jax_backend == JaxBackend.TPU:
      device = devices[0]
      print(f'Found local TPU devices: {devices}, using device 0: {device}')
    elif jax_backend == JaxBackend.GPU:
      if not 0 <= _GPU_DEVICE.value < len(devices):
        raise ValueError(
            f'--gpu_device={_GPU_DEVICE.value} is out of range for'
            f' {len(devices)} GPU device(s).'
        )
      print(
          f'Found local GPU devices: {devices}, using device '
          f'{_GPU_DEVICE.value}: {devices[_GPU_DEVICE.value]}'
      )
      device = devices[_GPU_DEVICE.value]
    else:
      raise ValueError(f'Unsupported JAX backend: {jax_backend}')
    # Tokamax picks kernels at trace time from JAX's default device, not from
    # the jit target, so make the selected device the default.
    jax.config.update('jax_default_device', device)

    model_runner = make_model_runner(
        model_name, device=device, model_dir=model_dir,
        num_recycles=(_NUM_RECYCLES.value if _NUM_RECYCLES.present
                      or model_registry.get(model_name).engine != 'af2' else 3),
        num_sampling_steps=_NUM_SAMPLING_STEPS.value,
        num_diffusion_samples=_NUM_DIFFUSION_SAMPLES.value,
        use_templates=any(
            getattr(c, 'templates', None)
            or (
                data_pipeline_config is not None
                and isinstance(c, folding_input.ProteinChain)
                and c.templates is None
            )
            for fi in fold_inputs for c in fi.chains
        ),
        use_dropout=_DROPOUT.value,
        num_msa=_runtime_flag(_NUM_MSA), num_extra_msa=_NUM_EXTRA_MSA.value,
        flash_attention_implementation=_FLASH_ATTENTION_IMPLEMENTATION.value,
        glu_kernel=_GLU_KERNEL.value,
        download_weights=_DOWNLOAD_WEIGHTS.value,
        weights_precision=_WEIGHTS_PRECISION.value,
        return_embeddings=_SAVE_EMBEDDINGS.value,
        return_distogram=_SAVE_DISTOGRAM.value,
    )
    model_dir = model_runner.model_dir
    # Check we can load the model parameters before launching anything.
    print('Checking that model parameters can be loaded...')
    _ = model_runner.model_params
    if _PRECOMPILE.value:
      _precompile(model_runner, model_name, model_dir,
                  [int(n) for n in _PRECOMPILE.value])
      return 0
  else:
    model_runner = None

  num_fold_inputs = 0
  for fold_input in fold_inputs:
    if _NUM_SEEDS.value is not None:
      print(f'Expanding fold job {fold_input.name} to {_NUM_SEEDS.value} seeds')
      fold_input = fold_input.with_multiple_seeds(_NUM_SEEDS.value)
    if _runtime_flag(_USE_MSA_SERVER):
      from alphafold3.data import msa_server as _msa_server
      fold_input = _msa_server.fill_missing_msas(
          fold_input,
          host_url=_MSA_SERVER_URL.value,
          user_agent=_MSA_SERVER_USER_AGENT.value,
      )
    base_out = os.path.abspath(os.fspath(_OUTPUT_DIR.value))
    job_out = os.path.abspath(os.fspath(_OUTPUT_DIR.value / fold_input.sanitised_name()))
    if os.path.commonpath([base_out, job_out]) != base_out or job_out == base_out:
      raise ValueError(
          f'Job output directory escapes --output_dir for job {fold_input.name!r}'
      )
    process_fold_input(
        fold_input=fold_input,
        data_pipeline_config=data_pipeline_config,
        model_runner=model_runner,
        output_dir=_OUTPUT_DIR.value / fold_input.sanitised_name(),
        buckets=None
        if _NOJIT.value
        else tuple(int(bucket) for bucket in _BUCKETS.value),
        use_esm=use_esm,
        featurise_off=_FEATURISE_OFF.value,
        cyclic=cyclic,
        ref_max_modified_date=max_template_date,
        conformer_max_iterations=_CONFORMER_MAX_ITERATIONS.value,
        resolve_msa_overlaps=_RESOLVE_MSA_OVERLAPS.value,
        fix_standalone_glycans=_FIX_STANDALONE_GLYCANS.value,
        force_output_dir=_FORCE_OUTPUT_DIR.value,
        compress_large_output_files=_COMPRESS_LARGE_OUTPUT_FILES.value,
        save_terms_of_use=_SAVE_TERMS_OF_USE.value,
    )
    num_fold_inputs += 1

  print(f'Done running {num_fold_inputs} fold jobs.')


def run():
  flags.mark_flags_as_required(['output_dir'])
  app.run(main)


if __name__ == '__main__':
  run()
