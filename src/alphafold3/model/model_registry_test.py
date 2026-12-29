# Copyright 2024 DeepMind Technologies Limited
#
# AlphaFold 3 source code is licensed under CC BY-NC-SA 4.0. To view a copy of
# this license, visit https://creativecommons.org/licenses/by-nc-sa/4.0/

"""Tests for the per-model settings registry."""

import pathlib

from absl.testing import absltest
from absl.testing import parameterized
from alphafold3.model import model as af3_model
from alphafold3.model import model_config
from alphafold3.model import model_registry


class RegistryTest(parameterized.TestCase):

  def test_every_model_the_graph_knows_has_a_spec(self):
    # model_config.MODELS is what global_config.model may be set to; a name the
    # forward branches key on but the registry cannot configure would build a
    # graph at the wrong shapes. A variant (its own weights and widths) runs its
    # family's graph, so it adds no name of its own and must name a known one.
    families = {s.family for s in model_registry.MODEL_SPECS.values()}
    self.assertCountEqual(model_config.MODELS, families)
    for name, spec in model_registry.MODEL_SPECS.items():
      self.assertTrue(spec.family == name or spec.family in model_registry.MODEL_SPECS, name)

  def test_aliases_resolve_to_real_models(self):
    for alias, name in model_registry.ALIASES.items():
      with self.subTest(alias=alias):
        self.assertEqual(model_registry.get(alias).name, name)

  def test_unknown_model_is_rejected(self):
    with self.assertRaises(ValueError):
      model_registry.get('alphafold4')

  def test_configuring_alphafold3_changes_nothing(self):
    """Stock AF3 must be byte-identical to the config with no registry at all.

    Every ported family is a branch off this one, so the moment configuring
    'alphafold3' moves a single channel, every claim about not disturbing
    AlphaFold 3 stops being true.
    """
    untouched = af3_model.Model.Config().as_dict()
    configured = model_registry.get('alphafold3').configure(
        af3_model.Model.Config()).as_dict()
    configured['global_config'].pop('model', None)
    untouched['global_config'].pop('model', None)
    self.assertEqual(untouched, configured)

  def test_model_name_lands_in_global_config(self):
    for name in model_registry.MODEL_SPECS:
      with self.subTest(model=name):
        config = model_registry.get(name).configure(af3_model.Model.Config())
        self.assertEqual(config.global_config.model, model_registry.get(name).family)

  @parameterized.parameters(
      ('intellifold2', 512, 256),
      ('opendde', 384, 128),
      ('protenix2', 256, 128),
      ('chai1', 256, 64),
      ('boltz2', 128, 64),
      ('openfold3', 128, 64),
      ('rosettafold3', 128, 64),
      ('alphafold3', 128, 64),
  )
  def test_pair_and_msa_channels(self, name, pair_channel, msa_channel):
    config = model_registry.get(name).configure(af3_model.Model.Config())
    self.assertEqual(config.evoformer.pair_channel, pair_channel)
    self.assertEqual(config.evoformer.msa_channel, msa_channel)

  def test_opendde_v2_chunk_specs(self):
    gc = model_registry.get('opendde_v2').configure(af3_model.Model.Config()).global_config
    self.assertEqual(gc.pair_transition_shard_spec, ((1024, None), (None, 128)))
    self.assertEqual(gc.pair_attention_chunk_size, ((1536, 128), (2048, 32), (None, 8)))

  def test_only_alphafold3_uses_af3s_hardcoded_fourier_embedding(self):
    """Every ported family carries a TRAINED Fourier noise embedding.

    It is not derivable from OPENFOLD3_LINEAGE alone: chai-1 and IntelliFold-2
    both have one and neither is in that tuple, and falling back to AF3's
    hardcoded constants is silent.
    """
    trained = {n for n in model_registry.MODEL_SPECS
               if model_registry.get(n).trained_fourier}
    self.assertEqual(trained,
                     set(model_registry.MODEL_SPECS) - {'alphafold3'})

  def test_boltz2_brings_its_own_sampler_constants(self):
    # AF3's EDM constants are not universal; running boltz2's network on them is
    # silent (nothing errors, the sampler just anneals on the wrong schedule).
    # Stock boltz 2.2.1's Boltz2DiffusionParams: AF3's churn constants, but its
    # own sigma_min and schedule shape (N points then a final 0).
    import numpy as np
    from alphafold3.model.network import diffusion_head
    config = model_registry.get('boltz2').configure(af3_model.Model.Config())
    default = af3_model.Model.Config()
    ev = config.heads.diffusion.eval
    self.assertNotEqual(ev.sigma_min, default.heads.diffusion.eval.sigma_min)
    self.assertAlmostEqual(ev.sigma_min, 0.0001)
    self.assertEqual(ev.schedule_tail, 'append')
    levels = np.asarray(diffusion_head.noise_schedule_for(ev, False))
    self.assertEqual(len(levels), ev.steps + 1)
    self.assertEqual(levels[-1], 0.0)
    self.assertAlmostEqual(levels[-2], 16 * 0.0001, places=6)

  def test_protenix_variants_appear_wherever_protenix2_does(self):
    """A Protenix model type takes every forward branch protenix2 takes.

    They differ only in counts and widths -- block counts and c_z, both read off
    the checkpoint by converters/protenix2.derive_dims -- so any branch keyed on
    'protenix2' is keyed on the wrong thing unless mini and tiny are beside it.

    This is a test rather than a convention because the failure mode is bad:
    while porting mini, three separate lists were missed, and each surfaced only
    as a shape error at load or a count of uncovered parameters. Nothing said
    "you forgot a model in a tuple". Every membership list lives in model_config
    precisely so this test can see all of them.
    """
    lists = {name: value for name, value in vars(model_config).items()
             if name.isupper() and isinstance(value, tuple)
             and all(isinstance(v, str) for v in value)}
    checked = 0
    for name, members in lists.items():
      if 'protenix2' not in members:
        continue
      checked += 1
      for variant in model_config.PROTENIX_FAMILY:
        self.assertIn(
            variant, members,
            f'{name} contains protenix2 but not {variant}; every member of '
            'model_config.PROTENIX_FAMILY takes the same forward branches')
    self.assertGreater(checked, 0, 'no protenix2 membership lists found')

  def test_padded_key_windows_imply_the_or_mask(self):
    """A model that PADS its atom key window must mask keys from real queries.

    AF3's atom cross-attention biases with (mask_q - 1) * (mask_k - 1), an AND
    that penalises a pair only when both ends are invalid. That is safe only
    because AtomCrossAtt slides an out-of-bounds window back in bounds, so no key
    is ever padding. The moment a family pads instead, every padded key becomes
    fully attendable from every real query -- silently, and only in the edge
    windows, so no RMSD gate sees it. protenix2 and opendde shipped that way.

    KEY_MASKED_ATOM_ATTENTION is deliberately a SUPERSET (rosettafold3 is in it
    without the padded_keys knob, because it reaches the same place through a
    short atom count rather than through padding), so this asserts containment,
    not equality.
    """
    padded = {model_registry.get(n).family for n in model_registry.MODEL_SPECS
              if model_registry.get(n).featurise.get('padded_keys')}
    self.assertContainsSubset(padded,
                              model_config.KEY_MASKED_ATOM_ATTENTION)

  def test_readme_lists_every_model(self):
    """A port nobody can find is a port nobody uses.

    Eleven models -- the six ESMFold2 variants and five Protenix ones -- were
    registered, converted, gated and published while the README still listed
    nine. Nothing errors: `--model esmfold2_fast` worked fine, you just had to
    know it existed.

    Asserted in both directions, because each catches a different mistake: a new
    port that never reached the README, and a README row naming a model that has
    been renamed out from under it.
    """
    import re
    readme = pathlib.Path(__file__).parents[3] / 'README.md'
    if not readme.exists():          # installed without the source tree
      self.skipTest('no README beside the package')
    rows = set(re.findall(r'^\| `([\w.]+)`', readme.read_text(), re.M))
    rows.discard('--model')
    # BOTH registries. This test predates the second engine, so it read only
    # MODEL_SPECS and reported the two AlphaFold 2 rows as "named in the README
    # but not a registered model" -- they are registered, in AF2_SPECS.
    known = set(model_registry.MODEL_SPECS) | set(model_registry.AF2_SPECS)
    self.assertEmpty(sorted(known - rows),
                     'registered but absent from the README model table')
    self.assertEmpty(sorted(rows - known),
                     'named in the README but not a registered model')

  def test_no_membership_names_a_model_that_does_not_exist(self):
    """A renamed model leaving a stale entry behind is silent.

    The membership tables in model_config are how a forward branch knows which
    models take it. Rename a model -- `openbind` -> `openbind0` -- and any table
    still naming the old spelling simply stops matching: the model quietly
    misses that branch and folds a little worse, with nothing to attribute it
    to. Nothing errors, because a name that matches no model is a name that
    matches no model.

    The rule avoids an allowlist: a tuple or dict that names ANY model must name
    ONLY models. Tables keyed by something else entirely (AFFINE_LAYER_NORMS is
    keyed by the LayerNorm's name) match no model and are skipped, while their
    VALUES -- which are model tuples -- are checked.

    AF2_MODELS and ALL_MODELS are the exceptions, and they exist precisely to
    name models that do NOT ride this graph, so they are exempt from the rule
    and drive the converse check instead.
    """
    known = set(model_config.MODELS)
    af2 = set(model_config.AF2_MODELS)
    # The two tables that exist precisely to name models NOT on this graph.
    exempt = ('AF2_MODELS', 'ALL_MODELS')

    def check(where, names):
      names = [n for n in names if isinstance(n, str)]
      if not names or not any(n in known for n in names):
        return
      stale = sorted(n for n in names if n not in known)
      self.assertEmpty(stale, '%s names %s, which is not in model_config.MODELS'
                       % (where, stale))

    def check_no_af2(where, names):
      '''...and the same silent failure arriving from the other direction.

      Every other table in model_config is a forward-branch membership table
      for THIS graph. An AlphaFold 2 name in one is a name that can never
      match, so the branch is simply dead -- no error, exactly like a stale
      rename.
      '''
      leaked = sorted(set(n for n in names if isinstance(n, str)) & af2)
      self.assertEmpty(
          leaked, '%s names %s, which run on the AlphaFold 2 network and can '
          'never match a branch in this graph' % (where, leaked))

    for attr in dir(model_config):
      if attr.startswith('_') or attr in exempt:
        continue
      value = getattr(model_config, attr)
      if isinstance(value, tuple):
        check('model_config.%s' % attr, list(value))
        check_no_af2('model_config.%s' % attr, list(value))
      elif isinstance(value, dict):
        check('model_config.%s keys' % attr, list(value))
        check_no_af2('model_config.%s keys' % attr, list(value))
        for key, val in value.items():
          if isinstance(val, tuple):
            check('model_config.%s[%r]' % (attr, key), list(val))
            check_no_af2('model_config.%s[%r]' % (attr, key), list(val))

  def test_every_featurise_knob_is_actually_consumed(self):
    """A declared knob that nothing reads is a silent no-op.

    `atom_keys_subset_size` sat in the registry unread for the whole of the
    ESMFold2 port. The model was declaring a 192-key atom window and getting
    AF3's 128, so its +/-64 attention window could not fit however it was
    centred -- an interior query wanted 129 keys and saw a median of 119.
    Nothing errored: attention over a truncated key set is still well-formed
    attention, and every fold gate passed.

    A static check, deliberately: it fails for a knob that is declared and
    never read even if no model currently sets it to anything interesting.
    """
    import inspect
    import re
    from alphafold3.model.pipeline import model_features
    # Two consumers: model_features.apply edits the featurised batch, and
    # model_registry.featurise_kwargs turns the featurisation-TIME knobs into
    # featurise_input arguments (a knob there acts before any batch exists).
    source = (pathlib.Path(model_features.__file__).read_text()
              + inspect.getsource(model_registry.featurise_kwargs))
    read = {a or b for a, b in
            # `knobs.get('x')` AND `knobs.get('x', default)` -- the regex
            # once required the closing paren immediately, so a knob read WITH
            # a default (empty_template_gap_slots) read as unconsumed and this
            # test failed for a knob that was being honoured all along.
            re.findall(r"knobs\.get\('(\w+)'[^)]*\)|knobs\['(\w+)'\]", source)}
    declared = set()
    for name in model_registry.MODEL_SPECS:
      declared |= set(model_registry.get(name).featurise or {})
    unconsumed = sorted(declared - read)
    self.assertEmpty(
        unconsumed,
        'featurise knobs declared in the registry that model_features.apply '
        'never reads: %s' % unconsumed)

  def test_output_terms_never_claim_a_licence_we_have_not_established(self):
    for name in model_registry.MODEL_SPECS:
      spec = model_registry.get(name)
      with self.subTest(model=name):
        terms = spec.output_terms()
        self.assertIn('TERMS OF USE', terms)
        if name != 'alphafold3' and spec.weights_licence is None:
          self.assertIn('we have not\nestablished', terms)

  def test_featurise_dict_has_no_duplicate_keys(self):
    import ast

    tree = ast.parse(pathlib.Path(model_registry.__file__).read_text())
    found = False
    for node in tree.body:
      if (isinstance(node, ast.Assign)
          and any(isinstance(t, ast.Name) and t.id == '_FEATURISE' for t in node.targets)
          and isinstance(node.value, ast.Dict)):
        found = True
        keys = [k.value for k in node.value.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)]
        dups = sorted({k for k in keys if keys.count(k) > 1})
        self.assertEmpty(dups, f'duplicate literal keys in _FEATURISE: {dups}')
    self.assertTrue(found, '_FEATURISE dict literal not found')
    self.assertTrue(model_registry.get('intellifold2').featurise['qblock_keys'])


if __name__ == '__main__':
  absltest.main()


def test_the_lm_tier_pair_now_carry_a_trained_confidence_head():
  """Synthyra released heads for ESMFold2-300/-600 on 2026-09-25.

  Three exceptions have to move together, and they are keyed on what the
  CHECKPOINT has: the pair leave NO_CONFIDENCE_HEAD, and enter NO_PDE_HEAD,
  NO_RESOLVED_HEAD and NO_HEAD_NORM['...'] = ('pae_logits_ln',), because their
  93 confidence tensors carry pae_head and plddt_ln but no pde_head, no
  resolved_weight and no pae_ln. Getting one of those wrong builds a head from
  random init and emits a number that looks like a prediction.
  """
  from alphafold3.model import model_config

  for m in ('esmfold2_lm600m', 'esmfold2_lm300m'):
    assert m not in model_config.NO_CONFIDENCE_HEAD
    assert m in model_config.NO_PDE_HEAD
    assert m in model_config.NO_RESOLVED_HEAD
    assert model_config.NO_HEAD_NORM.get(m) == ('pae_logits_ln',)


def test_the_lm_tier_pair_are_served_from_the_repos_that_have_the_head():
  """biohub's step1500k checkpoints have no confidence head; Synthyra's do.

  The folding weights are bit-identical between them (820 tensors, verified),
  so this is the only thing that decides whether a fold reports pLDDT.
  """
  import sys
  sys.path.insert(0, '.')
  from converters import sources

  assert sources.SOURCES['esmfold2_lm600m']['repo'] == 'Synthyra/ESMFold2-600'
  assert sources.SOURCES['esmfold2_lm300m']['repo'] == 'Synthyra/ESMFold2-300'
  assert (model_registry.get('esmfold2_lm600m').weights_source
          == 'https://huggingface.co/Synthyra/ESMFold2-600')
  assert (model_registry.get('esmfold2_lm300m').weights_source
          == 'https://huggingface.co/Synthyra/ESMFold2-300')
  for m in ('esmfold2', 'esmfold2_fast', 'esmfold2_1', 'esmfold2_1_fast'):
    assert (model_registry.get(m).weights_source
            == f'https://huggingface.co/biohub/{model_registry.ESMFOLD2_HUB_IDS[m]}')


def test_esmfold2_released_and_lm_tier_defaults_match_stock():
  """Biohub ESMFold2/2.1 use 21 passes, 200 steps, protein MSA; Synthyra uses 4 passes, 15 steps, no MSA."""
  import numpy as np
  from alphafold3.model.network import diffusion_head

  for name in ('esmfold2', 'esmfold2_fast', 'esmfold2_1', 'esmfold2_1_fast'):
    spec = model_registry.get(name)
    assert spec.default_num_recycles == 20, name
    assert af3_model.num_trunk_passes(spec.default_num_recycles, spec.family) == 21, name
    assert spec.msa_chain_types == ('protein',), name
    assert model_config.LM_PAIR_DROPOUT[name] == 0.3, name
    ev = spec.configure(af3_model.Model.Config()).heads.diffusion.eval
    assert ev.steps == 200, name
    assert ev.max_sigma == 256.0, name
    assert ev.schedule_tail == 'append', name
    levels = np.asarray(diffusion_head.noise_schedule_for(ev, False))
    assert len(levels) == 135, name  # 134 denoiser steps + terminal 0.0

  for name in ('esmfold2_lm600m', 'esmfold2_lm300m'):
    spec = model_registry.get(name)
    assert spec.default_num_recycles == 3, name
    assert af3_model.num_trunk_passes(spec.default_num_recycles, spec.family) == 4, name
    assert spec.msa_chain_types == (), name
    assert model_config.LM_PAIR_DROPOUT[name] == 0.0, name
    ev = spec.configure(af3_model.Model.Config()).heads.diffusion.eval
    assert ev.steps == 15, name
