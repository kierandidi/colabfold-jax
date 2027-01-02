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

from absl.testing import absltest
from alphafold3.model import merging_features
import numpy as np


class MergingFeaturesTest(absltest.TestCase):

  def test_merge_msa_features_all_seq_with_missing_chain_feature(self):
    chain_a = {'msa_all_seq': np.array([[1, 2], [3, 4]], dtype=np.int32)}
    chain_empty = {}
    chain_b = {'msa_all_seq': np.array([[5], [6]], dtype=np.int32)}

    merged = merging_features.merge_msa_features(
        'msa_all_seq', [chain_a, chain_empty, chain_b]
    )
    self.assertEqual(merged.dtype, np.int32)
    np.testing.assert_array_equal(
        merged, np.array([[1, 2, 5], [3, 4, 6]], dtype=np.int32)
    )

    merged_leading_empty = merging_features.merge_msa_features(
        'msa_all_seq', [chain_empty, chain_a]
    )
    self.assertEqual(merged_leading_empty.dtype, np.int32)
    np.testing.assert_array_equal(
        merged_leading_empty, np.array([[1, 2], [3, 4]], dtype=np.int32)
    )

  def test_merge_msa_features_all_seq_all_missing_raises(self):
    with self.assertRaises(KeyError):
      merging_features.merge_msa_features('msa_all_seq', [{}, {}])


if __name__ == '__main__':
  absltest.main()
