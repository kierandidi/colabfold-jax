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

import json

from absl.testing import absltest
from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.data import featurisation
from alphafold3.model import feat_batch
from alphafold3.model import model_registry
from alphafold3.model.components import utils
from alphafold3.model.network import featurization
from alphafold3.model.pipeline import model_features
import jax
import numpy as np


class UtilsTest(absltest.TestCase):

  def test_remove_invalidly_typed_feats(self):
    batch = {
        'feat_float': np.ones(4, dtype=np.float32),
        'feat_str': np.array('Remove me!'),
        'feat_str2': np.array('Remove me too!', dtype=object),
        'feat_int': np.ones(5, dtype=np.int64),
        'feat_uint8': np.array([[0, 200]], dtype=np.uint8),
        'feat_bool': np.array(True),
    }
    new_batch_dtypes = jax.tree.map(
        lambda x: x.dtype, utils.remove_invalidly_typed_feats(batch)  # pyrefly: ignore[bad-argument-type]
    )
    expected_dtypes = {
        'feat_float': np.float32,
        'feat_int': np.int64,
        'feat_uint8': np.uint8,
        'feat_bool': bool,
    }
    self.assertDictEqual(expected_dtypes, new_batch_dtypes)

  def test_chai_msa_uint8_deletion_matrix_survives_filter(self):
    seq = 'ACDEFGHIKL'
    hit = 'A' + ('a' * 200) + 'MDEFGHIKL'
    job = dict(
        name='chai_uint8_del',
        dialect='alphafold3',
        version=3,
        modelSeeds=[1],
        sequences=[{
            'protein': dict(
                id='A',
                sequence=seq,
                unpairedMsa=f'>q\n{seq}\n>UniRef100_1\n{hit}\n',
                pairedMsa='',
                templates=[],
            )
        }],
    )
    spec = model_registry.get('chai1')
    fold_input = model_features.prepare_input(
        folding_input.Input.from_json(json.dumps(job)), spec
    )
    (batch,) = featurisation.featurise_input(
        fold_input=fold_input,
        buckets=None,
        ccd=chemical_components.Ccd(),
        **model_registry.featurise_kwargs(spec),
    )
    batch = model_features.apply(
        batch, spec, fold_input=fold_input, has_msa=True
    )
    self.assertEqual(batch['deletion_matrix'].dtype, np.uint8)
    self.assertEqual(int(batch['deletion_matrix'][1, 1]), 200)

    filtered = utils.remove_invalidly_typed_feats(batch)
    self.assertIn('deletion_matrix', filtered)
    self.assertEqual(filtered['deletion_matrix'].dtype, np.uint8)
    typed = feat_batch.Batch.from_data_dict(
        jax.tree.map(jax.numpy.asarray, filtered)
    )
    feat = featurization.create_msa_feat(typed.msa, chai1=True)
    # Chai1 stream: IsPaired(1) | Source(6) | DeletionValue(1) | HasDeletion(1) | OneHot(32)
    del_val = float(feat[1, 1, 7])
    has_del = float(feat[1, 1, 8])
    self.assertAlmostEqual(has_del, 1.0, places=5)
    self.assertAlmostEqual(
        del_val, float(np.arctan(200.0 / 3.0) * (2.0 / np.pi)), places=5
    )


if __name__ == '__main__':
  absltest.main()
