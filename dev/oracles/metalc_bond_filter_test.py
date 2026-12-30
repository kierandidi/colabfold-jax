"""Regression tests for filtering bondedAtomTypes=='metalc' in vendor upstream runners."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

_ORACLES = Path(__file__).resolve().parent
_REPO = _ORACLES.parents[1]
for _p in (str(_REPO / 'src'), str(_REPO), str(_ORACLES)):
  if _p not in sys.path:
    sys.path.insert(0, _p)

import _bond_filter
import af3_upstream_runner
import bioemu2_upstream_runner
import boltz2_upstream_runner
import chai1_upstream_runner
import esmfold2_upstream_runner
import helixfold3_upstream_runner
import intellifold2_upstream_runner
import mol1_upstream_runner
import opendde_upstream_runner
import openfold3_upstream_runner
import protenix_upstream_runner
import rosettafold3_upstream_runner


_COVALENT_ONLY_RUNNERS = (
    bioemu2_upstream_runner,
    boltz2_upstream_runner,
    chai1_upstream_runner,
    esmfold2_upstream_runner,
    helixfold3_upstream_runner,
    intellifold2_upstream_runner,
    opendde_upstream_runner,
    openfold3_upstream_runner,
    protenix_upstream_runner,
)


def _case(pairs, types=None, orders=None):
  j = {
      'name': 'metal_coord_vs_covale',
      'modelSeeds': [1],
      'sequences': [
          {
              'protein': {
                  'id': 'A',
                  'sequence': 'GCHGGCGH',
                  'modifications': [],
                  'unpairedMsa': '',
                  'pairedMsa': '',
                  'templates': [],
              }
          },
          {'ligand': {'id': 'B', 'ccdCodes': ['ZN']}},
      ],
      'bondedAtomPairs': pairs,
  }
  if types is not None:
    j['bondedAtomTypes'] = types
  if orders is not None:
    j['bondedAtomOrders'] = orders
  return j


_DISULFIDE = [['A', 2, 'SG'], ['A', 6, 'SG']]
_ZN_COORD = [['A', 3, 'NE2'], ['B', 1, 'ZN']]
_COV_LIG = [['A', 2, 'SG'], ['C', 1, 'C1']]


class _FakeTensor:

  def __init__(self, arr):
    self._arr = np.asarray(arr)

  def __getitem__(self, idx):
    return _FakeTensor(self._arr[idx])

  def numpy(self):
    return self._arr


class MetalcBondFilterTest(unittest.TestCase):

  def test_covalent_bond_pairs_helper_and_strict_validation(self):
    mixed = _case([_DISULFIDE, _ZN_COORD], ['covale', 'metalc'])
    metal_only = _case([_ZN_COORD], ['metalc'])
    untyped = _case([_DISULFIDE, _ZN_COORD])
    empty_typed = _case([], [])
    malformed_cases = (
        _case([_DISULFIDE, _ZN_COORD], ['covale']),          # wrong length
        _case([_DISULFIDE], ['hydrog']),                      # unsupported kind
        _case([_DISULFIDE], 'covale'),                        # bare string
        _case([_DISULFIDE], {'covale': 1}),                   # dict
        _case([_DISULFIDE], [123]),                           # non-string element
        _case([_DISULFIDE], [['covale']]),                    # unhashable element
        _case([], ['covale']),                                # types without pairs
    )

    self.assertEqual(_bond_filter.validated_bond_types(mixed), ['covale', 'metalc'])
    self.assertIsNone(_bond_filter.validated_bond_types(untyped))
    self.assertEqual(_bond_filter.validated_bond_types(empty_typed), [])

    for mod in _COVALENT_ONLY_RUNNERS:
      with self.subTest(runner=mod.__name__):
        self.assertEqual(mod._covalent_bond_pairs(mixed), [_DISULFIDE])
        self.assertEqual(mod._covalent_bond_pairs(metal_only), [])
        self.assertEqual(mod._covalent_bond_pairs(untyped), [_DISULFIDE, _ZN_COORD])
        self.assertEqual(mod._covalent_bond_pairs(empty_typed), [])
        for bad in malformed_cases:
          with self.assertRaises(ValueError):
            mod._covalent_bond_pairs(bad)

  def test_runners_import_under_isolated_mode(self):
    # vendor_native_parity runs upstream runners with -I/-P (no CWD/PYTHONPATH).
    for name in (
        'chai1_upstream_runner.py',
        'rosettafold3_upstream_runner.py',
        'boltz2_upstream_runner.py',
        'af3_upstream_runner.py',
    ):
      script = _ORACLES / name
      code = (
          'import importlib.util, sys; '
          f'spec = importlib.util.spec_from_file_location("m", {str(script)!r}); '
          'mod = importlib.util.module_from_spec(spec); '
          'spec.loader.exec_module(mod); '
          f'is_af3 = {name == "af3_upstream_runner.py"!r}; '
          f'assert (not is_af3) or ({str(_ORACLES)!r} not in sys.path)'
      )
      proc = subprocess.run(
          [sys.executable, '-I', '-c', code],
          capture_output=True,
          text=True,
          check=False,
      )
      self.assertEqual(
          proc.returncode, 0, msg=f'{name} failed under -I: {proc.stderr}'
      )

  def test_af3_upstream_json_strips_metadata_and_drops_metalc(self):
    mixed = _case(
        [_DISULFIDE, _ZN_COORD], ['covale', 'metalc'], orders=['sing', '?']
    )
    out_mixed = af3_upstream_runner._prepare_af3_json(mixed)
    self.assertNotIn('bondedAtomTypes', out_mixed)
    self.assertNotIn('bondedAtomOrders', out_mixed)
    self.assertEqual(out_mixed['bondedAtomPairs'], [_DISULFIDE])
    # Input dict is not mutated.
    self.assertIn('bondedAtomTypes', mixed)
    self.assertIn('bondedAtomOrders', mixed)

    metal_only = _case([_ZN_COORD], ['metalc'], orders=['?'])
    out_metal = af3_upstream_runner._prepare_af3_json(metal_only)
    self.assertNotIn('bondedAtomTypes', out_metal)
    self.assertNotIn('bondedAtomOrders', out_metal)
    self.assertNotIn('bondedAtomPairs', out_metal)

    untyped_with_orders = _case([_DISULFIDE], orders=['sing'])
    out_untyped = af3_upstream_runner._prepare_af3_json(untyped_with_orders)
    self.assertNotIn('bondedAtomOrders', out_untyped)
    self.assertEqual(out_untyped['bondedAtomPairs'], [_DISULFIDE])

    for bad in (
        _case([_DISULFIDE], 'covale'),
        _case([_DISULFIDE], {'covale': 1}),
        _case([_DISULFIDE], [['covale']]),
        _case([_DISULFIDE, _ZN_COORD], ['covale']),
        _case([_DISULFIDE], ['hydrog']),
    ):
      with self.assertRaises(ValueError):
        af3_upstream_runner._prepare_af3_json(bad)

    # Exercise af3_upstream_runner.featurise end-to-end with mocked upstream af3.
    seen_json = []

    class _FakeInput:
      user_ccd = None

      @classmethod
      def from_json(cls, text):
        seen_json.append(json.loads(text))
        return cls()

    fake_fi = types.ModuleType('alphafold3.common.folding_input')
    fake_fi.Input = _FakeInput
    fake_cc = types.ModuleType('alphafold3.constants.chemical_components')
    fake_cc.Ccd = lambda user_ccd=None: object()
    fake_feat = types.ModuleType('alphafold3.data.featurisation')
    fake_feat.featurise_input = lambda **kw: [{'x': np.array([1], dtype=np.int32)}]
    fake_common = types.ModuleType('alphafold3.common')
    fake_common.folding_input = fake_fi
    fake_consts = types.ModuleType('alphafold3.constants')
    fake_consts.chemical_components = fake_cc
    fake_data = types.ModuleType('alphafold3.data')
    fake_data.featurisation = fake_feat
    fake_af3 = types.ModuleType('alphafold3')
    fake_af3.common = fake_common
    fake_af3.constants = fake_consts
    fake_af3.data = fake_data
    fake_mods = {
        'alphafold3': fake_af3,
        'alphafold3.common': fake_common,
        'alphafold3.common.folding_input': fake_fi,
        'alphafold3.constants': fake_consts,
        'alphafold3.constants.chemical_components': fake_cc,
        'alphafold3.data': fake_data,
        'alphafold3.data.featurisation': fake_feat,
    }
    with mock.patch.dict(sys.modules, fake_mods), tempfile.TemporaryDirectory() as d:
      in_path = Path(d) / 'case.json'
      out_path = Path(d) / 'out.npz'
      in_path.write_text(json.dumps(mixed))
      af3_upstream_runner.featurise(str(in_path), str(out_path))
      self.assertEqual(len(seen_json), 1)
      self.assertEqual(seen_json[0]['bondedAtomPairs'], [_DISULFIDE])
      self.assertNotIn('bondedAtomTypes', seen_json[0])
      self.assertNotIn('bondedAtomOrders', seen_json[0])
      self.assertTrue(out_path.exists())

  def test_boltz2_and_intellifold2_yaml_drop_metalc(self):
    import yaml

    mixed = _case([_DISULFIDE, _ZN_COORD], ['covale', 'metalc'])
    metal_only = _case([_ZN_COORD], ['metalc'])
    for mod in (boltz2_upstream_runner, intellifold2_upstream_runner):
      with self.subTest(runner=mod.__name__), tempfile.TemporaryDirectory() as d:
        y_mixed = yaml.safe_load(mod._yaml_from_af3(mixed, d))
        self.assertEqual(
            y_mixed.get('constraints'),
            [{'bond': {'atom1': _DISULFIDE[0], 'atom2': _DISULFIDE[1]}}],
        )
        y_metal = yaml.safe_load(mod._yaml_from_af3(metal_only, d))
        self.assertNotIn('constraints', y_metal)

  def test_protenix_mol1_and_opendde_json_drop_metalc(self):
    mixed = _case([_DISULFIDE, _ZN_COORD], ['covale', 'metalc'])
    metal_only = _case([_ZN_COORD], ['metalc'])
    for name, fn in (
        ('protenix', protenix_upstream_runner._protenix_json),
        ('mol1', mol1_upstream_runner.PX._protenix_json),
        ('opendde', opendde_upstream_runner._opendde_json),
    ):
      with self.subTest(runner=name), tempfile.TemporaryDirectory() as d:
        out_mixed, = fn(mixed, d)
        self.assertEqual(
            out_mixed.get('covalent_bonds'),
            [{
                'entity1': 1, 'position1': 2, 'atom1': 'SG',
                'entity2': 1, 'position2': 6, 'atom2': 'SG',
            }],
        )
        out_metal, = fn(metal_only, d)
        self.assertNotIn('covalent_bonds', out_metal)

  def test_openfold3_and_helixfold3_accept_metalc_only_and_reject_covale(self):
    mixed = _case([_DISULFIDE, _ZN_COORD], ['covale', 'metalc'])
    metal_only = _case([_ZN_COORD], ['metalc'])

    with tempfile.TemporaryDirectory() as d:
      q = openfold3_upstream_runner._of3_query(metal_only, d)
      self.assertIn('metal_coord_vs_covale', q['queries'])
      with self.assertRaises(SystemExit) as cm:
        openfold3_upstream_runner._of3_query(mixed, d)
      self.assertEqual(cm.exception.code, 3)

    hf3_metal, _ = helixfold3_upstream_runner._hf3_json(metal_only)
    self.assertEqual(len(hf3_metal), 1)
    with self.assertRaises(SystemExit) as cm:
      helixfold3_upstream_runner._hf3_json(mixed)
    self.assertEqual(cm.exception.code, 3)

  def test_chai1_case_inputs_drop_metalc_bonds(self):
    j = {
        'name': 'chai_metalc',
        'modelSeeds': [1],
        'sequences': [
            {
                'protein': {
                    'id': 'A',
                    'sequence': 'GCHGGCGH',
                    'modifications': [],
                    'unpairedMsa': '',
                    'pairedMsa': '',
                    'templates': [],
                }
            },
            {'ligand': {'id': 'B', 'smiles': '[Zn+2]'}},
        ],
        'bondedAtomPairs': [_DISULFIDE, _ZN_COORD],
        'bondedAtomTypes': ['covale', 'metalc'],
    }
    fake_chai = types.ModuleType('chai_lab.data.parsing.msas.aligned_pqt')
    fake_chai.expected_basename = lambda s: 'x.pqt'

    class _FakeDF:
      def __init__(self, rows):
        self.rows = rows

      def to_csv(self, path, index=False):
        import csv
        cols = list(self.rows[0].keys())
        with open(path, 'w', newline='') as f:
          w = csv.DictWriter(f, fieldnames=cols)
          w.writeheader()
          w.writerows(self.rows)

    fake_pd = types.ModuleType('pandas')
    fake_pd.DataFrame = _FakeDF
    fake_mods = {
        'pandas': fake_pd,
        'chai_lab': types.ModuleType('chai_lab'),
        'chai_lab.data': types.ModuleType('chai_lab.data'),
        'chai_lab.data.parsing': types.ModuleType('chai_lab.data.parsing'),
        'chai_lab.data.parsing.msas': types.ModuleType('chai_lab.data.parsing.msas'),
        'chai_lab.data.parsing.msas.aligned_pqt': fake_chai,
    }
    with mock.patch.dict(sys.modules, fake_mods), tempfile.TemporaryDirectory() as d:
      fasta, _, rpath = chai1_upstream_runner._case_inputs(j, d)
      self.assertIsNotNone(rpath)
      self.assertIn('>ligand|name=B', Path(fasta).read_text())
      rows = Path(rpath).read_text().strip().splitlines()
      self.assertEqual(len(rows), 2)
      self.assertIn('C2@SG', rows[1])
      self.assertIn('C6@SG', rows[1])
      self.assertNotIn('ZN', rows[1])

      j_metal_only = dict(j, bondedAtomPairs=[_ZN_COORD], bondedAtomTypes=['metalc'])
      fasta_m, _, rpath_metal = chai1_upstream_runner._case_inputs(j_metal_only, d)
      self.assertIsNone(rpath_metal)
      self.assertIn('>ligand|name=B', Path(fasta_m).read_text())

  def test_bioemu2_system_and_msa_drops_metalc_and_keeps_ligand_type(self):
    seen_bonds = []

    class _Atom:
      def __init__(self, **kw):
        self.kw = kw

    class _Bond:
      def __init__(self, atom1, atom2):
        self.atom1 = atom1
        self.atom2 = atom2
        seen_bonds.append((atom1.kw, atom2.kw))

    class _Entity:
      def __init__(self, **kw):
        self.kw = kw

    class _Protein(_Entity):
      pass

    class _Ligand(_Entity):
      pass

    class _Branched(_Entity):
      pass

    class _System:
      def __init__(self, entities, **kw):
        self.entities = entities
        self.kw = kw

    class _MSA:
      def __init__(self, **kw):
        self.kw = kw

      @staticmethod
      def from_a3m_str(s):
        return s

    fake_sh = types.ModuleType('bioemu2.data_interface.structure_hierarchy')
    for name, cls in (
        ('Atom', _Atom), ('Bond', _Bond), ('Branched', _Branched), ('DNA', _Entity),
        ('Ligand', _Ligand), ('ModifiedResidue', _Entity), ('Protein', _Protein),
        ('RNA', _Entity),
    ):
      setattr(fake_sh, name, cls)
    fake_di = types.ModuleType('bioemu2.data_interface')
    fake_di.System = _System
    fake_align = types.ModuleType('bioemu2.msa.alignment')
    fake_align.MSA = _MSA
    fake_mods = {
        'bioemu2': types.ModuleType('bioemu2'),
        'bioemu2.data_interface': fake_di,
        'bioemu2.data_interface.structure_hierarchy': fake_sh,
        'bioemu2.msa': types.ModuleType('bioemu2.msa'),
        'bioemu2.msa.alignment': fake_align,
    }
    mixed = _case([_COV_LIG, _ZN_COORD], ['covale', 'metalc'])
    mixed['sequences'].append({'ligand': {'id': 'C', 'ccdCodes': ['NAG']}})
    with mock.patch.dict(sys.modules, fake_mods):
      sys_obj, _ = bioemu2_upstream_runner.system_and_msa(mixed)
    self.assertEqual(len(seen_bonds), 1)
    self.assertEqual(seen_bonds[0][0]['name'], 'SG')
    self.assertEqual(seen_bonds[0][1]['name'], 'C1')
    self.assertEqual(len(sys_obj.kw['bonds']), 1)
    by_chain = {
        cid: ent
        for ent in sys_obj.entities
        for cid in ent.kw['asym_ids']
    }
    # Metal-coordinated ZN stays a Ligand, while covalently linked NAG is Branched.
    self.assertIsInstance(by_chain['B'], _Ligand)
    self.assertIsInstance(by_chain['C'], _Branched)

  def test_esmfold2_features_drops_metalc_for_both_metal_only_and_mixed(self):
    def _encode_names(names):
      out = np.zeros((1, len(names), 4), dtype=np.int64)
      for i, nm in enumerate(names):
        for k, ch in enumerate(nm):
          out[0, i, k] = ord(ch) - 32
      return out

    # Chain A (asym 1): res 1 (index 1, SG at atom 1), res 2 (index 2, NE2 at atom 0),
    # res 5 (index 5, SG at atom 1); Chain B (asym 2): res 0 (ZN at atom 0).
    fake_feats = {
        'ref_atom_name_chars': _FakeTensor(_encode_names(['CA', 'SG', 'NE2', 'CA', 'SG', 'ZN'])),
        'atom_to_token': _FakeTensor([[0, 0, 1, 2, 2, 3]]),
        'atom_attention_mask': _FakeTensor([[1, 1, 1, 1, 1, 1]]),
        'asym_id': _FakeTensor([[1, 1, 1, 2]]),
        'residue_index': _FakeTensor([[1, 2, 5, 0]]),
    }
    fake_chains = [
        types.SimpleNamespace(chain_id='A', asym_id=1),
        types.SimpleNamespace(chain_id='B', asym_id=2),
    ]
    prepare_calls = []

    class _FakeBuilder:
      def prepare_input(self, inp, seed=1):
        prepare_calls.append(inp)
        return fake_feats, fake_chains

    fake_types = types.SimpleNamespace(
        CovalentBond=lambda **kw: kw,
        DNAInput=lambda **kw: ('dna', kw),
        LigandInput=lambda **kw: ('ligand', kw),
        MSA=lambda **kw: ('msa', kw),
        Modification=lambda **kw: ('mod', kw),
        ProteinInput=lambda **kw: ('protein', kw),
        RNAInput=lambda **kw: ('rna', kw),
        StructurePredictionInput=lambda **kw: kw,
    )
    fake_esm_mod = types.ModuleType('esm.models.esmfold2')
    fake_esm_mod.ESMFold2InputBuilder = _FakeBuilder
    fake_mods = {
        'esm': types.ModuleType('esm'),
        'esm.models': types.ModuleType('esm.models'),
        'esm.models.esmfold2': fake_esm_mod,
    }

    metal_only = _case([_ZN_COORD], ['metalc'])
    mixed = _case([_DISULFIDE, _ZN_COORD], ['covale', 'metalc'])
    with mock.patch.dict(sys.modules, fake_mods), mock.patch.object(
        esmfold2_upstream_runner, '_types', return_value=fake_types
    ):
      esmfold2_upstream_runner._features(metal_only, model='esmfold2')
      self.assertEqual(len(prepare_calls), 1)
      self.assertIsNone(prepare_calls[0]['covalent_bonds'])

      prepare_calls.clear()
      esmfold2_upstream_runner._features(mixed, model='esmfold2')
      self.assertEqual(len(prepare_calls), 2)
      self.assertIsNone(prepare_calls[0]['covalent_bonds'])
      self.assertEqual(
          prepare_calls[1]['covalent_bonds'],
          [{
              'chain_id1': 'A', 'res_idx1': 1, 'atom_idx1': 1,
              'chain_id2': 'A', 'res_idx2': 5, 'atom_idx2': 1,
          }],
      )

  def test_rosettafold3_rejects_metalc_as_vendor_na_and_keeps_covale(self):
    covale_only = _case([_DISULFIDE], ['covale'])
    untyped = _case([_DISULFIDE])
    mixed = _case([_DISULFIDE, _ZN_COORD], ['covale', 'metalc'])
    metal_only = _case([_ZN_COORD], ['metalc'])
    bad_types = _case([_DISULFIDE], 'covale')

    with tempfile.TemporaryDirectory() as d:
      out_cov, = rosettafold3_upstream_runner._rf3_json(covale_only, d)
      self.assertEqual(out_cov['bonds'], [['A/CYS/2/SG', 'A/CYS/6/SG']])

      out_untyped, = rosettafold3_upstream_runner._rf3_json(untyped, d)
      self.assertEqual(out_untyped['bonds'], [['A/CYS/2/SG', 'A/CYS/6/SG']])

      for case in (mixed, metal_only):
        with self.assertRaises(SystemExit) as cm:
          rosettafold3_upstream_runner._rf3_json(case, d)
        self.assertEqual(cm.exception.code, 3)

      with self.assertRaises(ValueError):
        rosettafold3_upstream_runner._rf3_json(bad_types, d)


if __name__ == '__main__':
  unittest.main()
