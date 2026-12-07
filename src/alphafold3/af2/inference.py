'''Running AlphaFold 2 through the same inference pipeline as everything else.

`AF2ModelRunner` presents the interface `run_alphafold.ModelRunner` presents --
`model_name`, `model_dir`, `model_params`, `run_inference`,
`extract_inference_results`, `extract_embeddings`, `extract_distogram` -- so
`predict_structure` and everything downstream of it (the mmCIF writer, the
confidence JSONs, the ranking CSV, the terms-of-use file) run unchanged. AF2 is
selected by `spec.engine`, not by a branch threaded through the pipeline.

It takes AF3's featurised batch, exactly as an AF3-family model does. There is no
second featurisation: `alphafold3.af2.features.from_af3_batch` re-reads that
batch, and `alphafold3.af2.output` puts the coordinates back into its atom
layout. So the same JSON in gives comparable artifacts out on either engine.
'''

from __future__ import annotations

import concurrent.futures
import functools
import os

import numpy as np

from . import features as af2_features
from . import output as af2_output
from .common import confidence as af2_confidence

_NAN = float('nan')


class AF2ModelRunner:
  """Runs AlphaFold 2 behind run_alphafold's ModelRunner interface."""

  def __init__(self, spec, device, model_dir, *, num_recycles=3,
               use_bfloat16=True, num_msa=512, num_extra_msa=1024,
               model_names=None, use_cluster_profile=True,
               use_templates=False, use_mlm=True, use_dropout=False):
    self._spec = spec
    self._device = device
    self._model_dir = str(model_dir)
    self._num_recycles = num_recycles
    self._use_bfloat16 = use_bfloat16
    self._num_msa = num_msa
    self._num_extra_msa = num_extra_msa
    self._model_names = model_names
    self._use_cluster_profile = use_cluster_profile
    # ON for prediction: stock AlphaFold 2 masks 15% of the MSA at inference,
    # and it is what makes two seeds give two answers. The design path (which
    # drives AF2Runner directly) leaves it off.
    self._use_mlm = use_mlm
    self._use_dropout = use_dropout
    # what a caller will read of a prediction besides the structure and its confidences (run_alphafold.py sets them
    # from --save_embeddings / --save_distogram): the fused path leaves the rest on the device
    self.keep_embeddings = True
    self.keep_distogram = True
    # TEMPLATES ARE NOT JUST A FEATURE HERE. `use_templates` picks a
    # template-enabled config (model_1_ptm rather than model_3_ptm), KEEPS the
    # template weights (they are dropped by `rm_templates` otherwise), and
    # selects the parameter sets trained with templates (1 and 2, not 1-5). With
    # it False, populated template features reach a graph that ignores them and
    # the fold is bit-for-bit the no-template fold -- which is exactly what a
    # self-template test measured before this was threaded through.
    self._use_templates = use_templates

  @property
  def model_dir(self):
    return self._model_dir

  @property
  def model_name(self) -> str:
    return self._spec.name

  @functools.cached_property
  def _runner(self):
    from .runner import AF2Runner

    return AF2Runner(
        model_type=self._spec.model_type,
        use_templates=self._use_templates,
        data_dir=self._model_dir,
        model_names=self._model_names,
        num_recycle=self._num_recycles,
        use_bfloat16=self._use_bfloat16,
        num_msa=self._num_msa,
        num_extra_msa=self._num_extra_msa,
        use_cluster_profile=self._use_cluster_profile,
        use_mlm=self._use_mlm,
        # Prediction takes no gradient, so the recycle body is not wrapped in
        # jax.checkpoint. Wrapped, the recycles and the final pass were two
        # different programs, and the first fold to reach the final pass paid a
        # second compile of the whole network: 11 s on an A100, which is what a
        # fold that stops early on convergence skipped and one that runs every
        # pass did not.
        recycle_remat=False,
    )

  @functools.cached_property
  def model_params(self):
    """The DeepMind AlphaFold 2 parameter sets found in model_dir.

    Loaded eagerly by run_alphafold before it launches anything, so a missing
    params directory is reported before a fold starts rather than after.
    """
    return self._runner.model_params

  def forward(self, batch, *, soft_seq=None, design_mask=None, key=None,
              opt=None, model_params=None, on_recycle=None):
    """batch (+ an optional soft sequence) -> AF2 outputs. DIFFERENTIABLE.

    `soft_seq` is a distribution over the 20 standard amino acids, shaped
    (num_tokens, 20) or (num_seq, num_tokens, 20) -- the same thing
    `alphafold3.model.Model.__call__` takes, so ONE design loop drives either
    engine. `design_mask` selects which tokens it replaces; the rest keep the
    batch's own aatype, which is what a binder target or a scaffolded motif
    needs.

    The relaxation stays with the CALLER, deliberately. AF2's own `soft_seq`
    turns parameters into a distribution with its own alpha/temp/soft/hard
    schedule, and AF3 has no equivalent -- so driving both engines through AF2's
    schedule would mean two different meanings for one design loop. At
    `soft=0, hard=0` that transform is `pseudo = input`, an exact identity, so
    handing it a distribution passes it through untouched. That identity is what
    makes one convention possible; it is not an approximation.

    With `soft_seq=None` this is plain prediction: the batch's own sequence as a
    one-hot. `run_inference` is exactly that call, so prediction and design are
    not two code paths here either.
    """
    import jax
    import jax.numpy as jnp

    # The template alphabet is a property of the CHECKPOINT, so it is looked up
    # per model rather than fixed here (see features.AF2_TEMPLATE_ALPHABET).
    inputs, seq = af2_features.from_af3_batch(
        batch, use_msa=True,
        template_alphabet=os.environ.get(
            'AF2_TEMPLATE_ALPHABET',
            af2_features.AF2_TEMPLATE_ALPHABET.get(self._spec.name,
                                                   'restype')))
    num_seq = self._runner.num_seq
    aatype = jnp.asarray(
        [af2_features.rc.restype_order.get(a, af2_features.rc.restype_num)
         for a in seq])
    # Clipped to the 20 standard types: an X would one-hot to index 20, which is
    # outside the alphabet AF2's sequence parameters span.
    wt = jax.nn.one_hot(jnp.clip(aatype, 0, 19), 20)

    if soft_seq is None:
      blended = wt
    else:
      soft_seq = jnp.asarray(soft_seq)
      if soft_seq.ndim == 3:
        soft_seq = soft_seq[0]
      if design_mask is None:
        blended = soft_seq
      else:
        blended = jnp.where(jnp.asarray(design_mask)[:, None], soft_seq, wt)
    params = {'seq': jnp.broadcast_to(blended, (num_seq,) + blended.shape)}

    # soft/hard 0 so AF2's transform is the identity described above; alpha and
    # temp are then irrelevant but pinned so a caller's opt cannot reintroduce a
    # schedule by accident.
    full_opt = {'alpha': 1.0, 'temp': 1.0, 'soft': 0.0, 'hard': 0.0,
                'weights': {},
                # AlphaFold 2's own dropout (the structure module's and the
                # Evoformer's), off unless asked for -- `runner.features` reads
                # it as `opt['dropout']`. The af3-family models reach the same
                # switch through Model(..., use_dropout=); --dropout drives both.
                'dropout': self._use_dropout}
    if opt:
      full_opt.update(opt)
    if key is None:
      key = jax.random.PRNGKey(0)
    from .model import fused  # pylint: disable=g-import-not-at-top
    if (fused.KERNELS is not None and soft_seq is None and on_recycle is None
        and model_params is not None):
      # Plain prediction on the fused kernels: every pass in ONE compiled call, the parameters on the device once.
      # The loop below is Python - built for a design loop to differentiate - so each pass builds its features with
      # a few hundred small dispatches and comes back to the host: ~50 ms a pass, 0.2 s of a fold that at 68
      # residues computes for 35 ms.
      cache = self.__dict__.setdefault('_compiled_passes', {})
      if 'apply' not in cache:
        # (cuBLAS for every GEMM, as ColabFold compiles AlphaFold 2 with its fast kernels: XLA's own Triton GEMM
        #  took the triangle contraction at 120 ms of a 522-residue fold where cuBLAS takes 34)
        # ...and returns only what a prediction reads: the features it was given (`inputs`, `seq`) and the
        # recycled state (`prev`) are most of the output's bytes - 0.2 s of host copies a fold at 522 residues
        # ...and of the three [N, N, bins] arrays - 200 MB at 522 residues, 0.11 s to copy out of a fold that computes
        # for 1.1 s - only what is asked for: the contact probabilities and the aligned error's two [N, N] reductions
        # are made here, and the distogram and the representations follow only when a caller keeps them
        def passes(params, inputs, key, mp, keep_embeddings, keep_distogram):
          # every float32 parameter in bfloat16 once, here: what the model asks for in bfloat16 it then takes from
          # this tree (utils.bfloat16_getter), and what it does not ask for is never computed
          fused.HALF_PARAMS = {
              f'{module}/{name}': (v.astype(jnp.bfloat16) if v.dtype == jnp.float32 else None)
              for module, leaves in mp.items() for name, v in leaves.items()}
          try:
            out = self._runner.apply(params, inputs, key, model_params=mp)
          finally:
            fused.HALF_PARAMS = None
          out = {k: v for k, v in out.items() if k not in ('inputs', 'seq', 'prev')}
          if not keep_embeddings:
            out.pop('representations', None)
          dgram = out.get('distogram')
          if dgram and 'logits' in dgram:
            out['contact_probs'] = _contact_probs_on_device(dgram['logits'], dgram['bin_edges'])
            if not keep_distogram:
              out.pop('distogram')
          pae = out.get('predicted_aligned_error')
          if pae is not None:
            out['predicted_aligned_error'] = {
                'breaks': pae['breaks'],
                'predicted_aligned_error': af2_confidence.compute_predicted_aligned_error(
                    pae['logits'], pae['breaks'], use_jnp=True)['predicted_aligned_error'],
                'tm_term': af2_confidence.predicted_tm_term(pae['logits'], pae['breaks'])}
          return out
        cache['apply'] = jax.jit(
            passes, static_argnums=(4, 5),
            compiler_options={'xla_gpu_enable_triton_gemm': False})
      mp_key = ('params', id(model_params))
      if mp_key not in cache:
        cache[mp_key] = (model_params, jax.device_put(model_params))
      return cache['apply'](params, {**inputs, 'opt': full_opt}, key, cache[mp_key][1],
                            bool(self.keep_embeddings), bool(self.keep_distogram))
    return self._runner.apply(
        params, {**inputs, 'opt': full_opt}, key, model_params=model_params,
        on_recycle=on_recycle)

  @property
  def num_param_sets(self) -> int:
    """How many of DeepMind's five parameter sets are loaded.

    AlphaFold 2 ships five, and ColabFold's habit of running several and
    ranking them is the reason anyone asks for `num_models`. They are all
    loaded already -- `default_model_names` returns model_1..5 (or 1..2 for the
    monomer template path, the only two trained with templates) -- and until
    now inference used `model_params[0]` and ignored the rest.
    """
    return len(self.model_params)

  def run_inference(self, featurised_example, rng_key, model_index: int = 0,
                    on_recycle=None):
    """One forward pass, from the SAME featurised batch an AF3 model gets.

    `model_index` picks which of the five parameter sets to use. Each set is a
    separately trained model, not a seed: two of them on one input disagree
    about as much as two different methods would, which is why running several
    and ranking is worth the time.
    """
    import jax

    from ..model import feat_batch

    batch = feat_batch.Batch.from_data_dict(featurised_example)
    mp = self.model_params[model_index % len(self.model_params)]
    # on_recycle, if given, is called with (pass_index, that pass's outputs)
    # -- AF2's answer to watching a fold, there being no diffusion to
    # animate. See AF2Runner.apply.
    outputs = self.forward(batch, key=rng_key, model_params=mp,
                           on_recycle=on_recycle)
    result = jax.tree.map(np.asarray, dict(outputs))
    names = getattr(self._runner, 'model_names', None)
    tag = (names[model_index % len(names)] if names else self.model_name)
    result['__identifier__'] = str(tag).encode()
    # The batch travels with the result: extract_inference_results is handed the
    # BatchDict, and rebuilding the Batch there would be the second place that
    # has to agree about padding.
    result['__batch__'] = batch
    return result

  def extract_inference_results(self, batch, result, target_name: str):
    """-> [InferenceResult], with AF2's own confidences in AF3's fields.

    A LIST, not the generator that builds it: run_alphafold indexes the result
    (`inference_results[0]`), and ModelRunner.extract_inference_results returns a
    list for the same reason.
    """
    return list(self._inference_results(batch, result, target_name))

  def _inference_results(self, batch, result, target_name: str):
    del target_name
    from ..model import confidences, model as af3_model

    fb = result['__batch__']
    num_tokens = af2_features.num_real_tokens(fb)
    asym_id = np.asarray(fb.token_features.asym_id)[:num_tokens]

    plddt = af2_confidence.compute_plddt(
        np.asarray(result['predicted_lddt']['logits']))
    pae_out = result.get('predicted_aligned_error')
    if pae_out is not None and 'tm_term' in pae_out:
      # the fused path's reductions, made on the device (forward)
      pae = np.asarray(pae_out['predicted_aligned_error'])
      term = np.asarray(pae_out['tm_term'])
      ptm = float(af2_confidence.tm_from_term(term))
      multi_chain = len(np.unique(asym_id)) > 1
      iptm = float(af2_confidence.tm_from_term(term, asym_id=asym_id)) if multi_chain else _NAN
    elif pae_out is not None:
      logits = np.asarray(pae_out['logits'])
      breaks = np.asarray(pae_out['breaks'])
      pae = af2_confidence.compute_predicted_aligned_error(
          logits, breaks)['predicted_aligned_error']
      ptm = float(af2_confidence.predicted_tm_score(logits, breaks))
      multi_chain = len(np.unique(asym_id)) > 1
      iptm = (float(af2_confidence.predicted_tm_score(
          logits, breaks, asym_id=asym_id)) if multi_chain else _NAN)
    else:
      pae = np.full((num_tokens, num_tokens), _NAN, np.float32)
      ptm = iptm = _NAN
      multi_chain = False

    pred_structure = af2_output.predicted_structure(result, fb)
    pred_structures = pred_structure.unstack()
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(len(pred_structures), 32)) as ex:
      has_clash = list(ex.map(confidences.has_clash, pred_structures))
      fraction_disordered = list(
          ex.map(confidences.fraction_disordered, pred_structures))

    # AlphaFold 2's own ranking: mean pLDDT for a monomer, and the multimer
    # paper's 0.8*ipTM + 0.2*pTM for a complex. Deliberately AF2's formula and
    # not AF3's, because it is AF2's confidence heads being ranked.
    ranking = (0.8 * iptm + 0.2 * ptm) if multi_chain else float(
        np.mean(plddt[:num_tokens])) / 100.0

    empty_pair = np.full((num_tokens, num_tokens), _NAN, np.float32)
    contact_probs = _contact_probs(result, num_tokens)
    chain_ids = [pred_structure.chains[a - 1] for a in asym_id]
    res_ids = np.asarray(fb.token_features.residue_index)[:num_tokens]

    for idx, one in enumerate(pred_structures):
      yield af3_model.InferenceResult(
          predicted_structure=one,
          numerical_data={
              # AF2 has no PDE head at all -- not a missing output but a part of
              # the architecture that does not exist -- so these stay NaN.
              'full_pde': empty_pair,
              'full_pae': pae[:num_tokens, :num_tokens],
              'contact_probs': contact_probs,
          },
          metadata={
              'predicted_distance_error': _NAN,
              'ranking_score': ranking,
              'fraction_disordered': fraction_disordered[idx],
              'has_clash': has_clash[idx],
              'predicted_tm_score': ptm,
              'interface_predicted_tm_score': iptm,
              'chain_pair_pde_mean': np.full((1, 1), _NAN),
              'chain_pair_pde_min': np.full((1, 1), _NAN),
              'chain_pair_pae_min': np.full((1, 1), _NAN),
              'ptm': ptm,
              'iptm': iptm,
              'ptm_iptm_average': ranking,
              'intra_chain_single_pde': _NAN,
              'cross_chain_single_pde': _NAN,
              'pae_ichain': _NAN,
              'pae_xchain': _NAN,
              'ranking_confidence': ranking,
              'ranking_confidence_pae': _NAN,
              'chain_pair_iptm': np.full((1, 1), iptm),
              'iptm_ichain': _NAN,
              'iptm_xchain': _NAN,
              'token_chain_ids': chain_ids,
              'token_res_ids': res_ids,
          },
          model_id=result['__identifier__'],
          debug_outputs={},
      )

  def extract_embeddings(self, result, num_tokens):
    reps = result.get('representations') or {}
    out = {}
    if 'single' in reps:
      out['single_embeddings'] = np.asarray(
          reps['single'])[:num_tokens].astype(np.float16)
    if 'pair' in reps:
      out['pair_embeddings'] = np.asarray(
          reps['pair'])[:num_tokens, :num_tokens].astype(np.float16)
    return out or None

  def extract_distogram(self, result, num_tokens):
    dgram = result.get('distogram')
    if not dgram or 'logits' not in dgram:
      return None
    return np.asarray(dgram['logits'])[:num_tokens, :num_tokens, :]


def _contact_probs(result, num_tokens):
  """AF2's distogram logits -> P(C-beta distance < 8 A), as AF3 reports."""
  if 'contact_probs' in result:
    return np.asarray(result['contact_probs'])[:num_tokens, :num_tokens].astype(np.float32)
  dgram = result.get('distogram')
  if not dgram or 'logits' not in dgram:
    return np.full((num_tokens, num_tokens), _NAN, np.float32)
  logits = np.asarray(dgram['logits'])[:num_tokens, :num_tokens]
  breaks = np.asarray(dgram['bin_edges'])
  probs = np.exp(logits - logits.max(-1, keepdims=True))
  probs /= probs.sum(-1, keepdims=True)
  # bin i covers [breaks[i-1], breaks[i]); the last bin is open-ended.
  return probs[..., np.concatenate([breaks, [np.inf]]) < 8.0].sum(-1).astype(
      np.float32)


def _contact_probs_on_device(logits, breaks):
  """_contact_probs above, in the compiled prediction: P(C-beta distance < 8 A) from the distogram's logits."""
  import jax
  import jax.numpy as jnp
  probs = jax.nn.softmax(logits.astype(jnp.float32), axis=-1)
  inside = jnp.concatenate([breaks, jnp.full((1,), jnp.inf, breaks.dtype)]) < 8.0
  return jnp.sum(jnp.where(inside, probs, 0.0), axis=-1)
