"""Helico (Open-Athena, Apache-2.0) -> AF3 haiku weight converter.

Helico is Protenix v1.0.0 with ONE tensor added and the alignment taken away: a bias-free 3 -> c_z
`linear_contact` reads a three-state residue-residue contact map into `z_init`, and `use_msa=False`
zeroes the MSA-derived `profile` and `deletion_mean` columns of `s_inputs`. Everything else - 48
pairformer blocks, 24 diffusion token blocks, c_z 128, c_s 384, s_inputs 449, 64 distogram bins - is
Protenix v1, which `convert_protenix1_weights` in protenix2.py already converts.

🔴 SO THIS CONVERTER WRITES ALMOST NOTHING OF ITS OWN. Helico is an independent REIMPLEMENTATION of
Protenix (its own pairformer.py, triangle.py, diffusion.py; no protenix import), so its state dict
has its own names and its own fusions:

    helico   pairformer.blocks.0.tri_mul_out.linear_p          (256,128)  fused
    vendor   pairformer_stack.blocks.0.tri_mul_out.linear_a_p  (128,128)  + linear_b_p

Reading that gap as a fresh Helico -> AF3 map would reimplement protenix2.py's 697 verified lines.
Instead this INVERTS the map the Helico authors already wrote - `helico/load_protenix.py`, 998 lines
and eight builders, which is how they initialised the model before fine-tuning - to put the
checkpoint back into vendor names, and then calls the existing converter unchanged.

🔴 AND THE INVERSION IS CHECKED AGAINST THE VENDOR WEIGHTS, NOT TRUSTED. Helico is fine-tuned from
them (lr 5e-5, 6000 steps, EMA 0.999), so a correctly paired tensor still correlates ~1 while a
wrongly paired one of the same shape correlates ~0. Three fusions have to be SPLIT on the way back
and each split point comes from the vendor tensor's own shape, never from arithmetic on the fused
one:

    linear_p  <- [linear_a_p, linear_b_p]                       dim 0
    linear_g  <- [linear_a_g, linear_b_g]                       dim 0
    qkv_proj  <- [mha.linear_q, mha.linear_k, mha.linear_v]     dim 0

🔴 AND `build_mapping` ALONE IS NOT THE MAP. It covers `diffusion_module.*` only and returns a
populated dict, so calling it by itself looks like it worked while the trunk, the pairformer, the MSA
stack, the template and the confidence head stay unmapped. All eight builders are composed here, in
load_protenix_state_dict's own order.

Usage:
    PYTHONPATH=src python -m converters.convert --model helico \\
        --checkpoint contacts-msafree-01-step6000.pt --out ~/ported/helico
"""

from pathlib import Path

import numpy as np

from . import common as C
from .protenix2 import derive_dims, map_protenix2_to_af3

# The three fusions, as `load_protenix.py` states them. Kept here so that a reader can see what the
# inversion does without a checkout of Helico; `helico_to_vendor` reads the authors' own tables and
# would disagree loudly rather than silently if these ever drifted apart.
FUSIONS = (
    ("linear_p.weight", ("linear_a_p.weight", "linear_b_p.weight"), 0),
    ("linear_g.weight", ("linear_a_g.weight", "linear_b_g.weight"), 0),
    ("qkv_proj.weight", ("mha.linear_q.weight", "mha.linear_k.weight", "mha.linear_v.weight"), 0),
)

# Protenix v1's own shape, which the rebuilt state dict must still have. Checked rather than assumed
# because `_convert_protenix`'s registry check is bypassed here (it wants python 3.12 for
# `typing.dataclass_transform`), and a mismatch is the silent kind: the blob loads and every block
# count is wrong.
PROTENIX1_DIMS = dict(n_pairformer=48, n_msa=4, n_template=2, n_confidence=4, n_diff_token=24,
                      c_z=128, c_s=384, num_bins=64)


def _corr(a, b):
    a = np.asarray(a, dtype=np.float64).ravel(); b = np.asarray(b, dtype=np.float64).ravel()
    if a.size != b.size or a.size == 0:
        return float("nan")
    a = a - a.mean(); b = b - b.mean()
    da, db = np.linalg.norm(a), np.linalg.norm(b)
    return float("nan") if da == 0 or db == 0 else float(a @ b / (da * db))


def helico_to_vendor(hel, ven, helico_src, verify=True, floor=0.5, return_adaln=False, return_used=False):
    """Helico's state dict under VENDOR Protenix v1 names, every pairing checked against `ven`.

    `ven` is the real `protenix_base_default_v1.0.0.pt` state dict: it supplies the NAMES, the split
    points, and the weights each rebuilt tensor is correlated against.
    """
    # 🔴 IMPORT THE FILE, NOT THE PACKAGE. `helico/__init__.py` pulls in the whole model, which needs
    # cuequivariance_torch and a GPU build; `load_protenix.py` imports nothing but torch and the
    # standard library and calls itself a pure data transform. Through the package, a weight rename
    # would depend on the inference stack.
    import importlib.util
    lp = Path(helico_src).expanduser() / "src" / "helico" / "load_protenix.py"
    spec = importlib.util.spec_from_file_location("helico_load_protenix", lp)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    build_mapping = m.build_mapping
    build_pairformer_mapping = m.build_pairformer_mapping
    build_msa_mapping = m.build_msa_mapping
    build_trunk_init_mapping = m.build_trunk_init_mapping
    build_input_embedder_mapping = m.build_input_embedder_mapping
    build_template_mapping = m.build_template_mapping
    build_confidence_mapping = m.build_confidence_mapping
    build_distogram_mapping = m.build_distogram_mapping
    pf_d, pf_c = build_pairformer_mapping(ven)
    msa_d, msa_c = build_msa_mapping(ven)
    tpl_d, tpl_c = build_template_mapping(ven)
    cnf_d, cnf_c = build_confidence_mapping(ven)
    direct = {**build_mapping(ven), **pf_d, **msa_d, **build_trunk_init_mapping(ven),
              **build_input_embedder_mapping(ven), **tpl_d, **cnf_d, **build_distogram_mapping(ven)}
    concat = {**pf_c, **msa_c, **tpl_c, **cnf_c}

    out, missing = {}, []
    for vk, hk in direct.items():
        if hk in hel:
            out[vk] = hel[hk]
        else:
            missing.append((vk, hk))
    for hk, (vks, dim) in concat.items():
        if hk not in hel:
            missing.append((",".join(vks), hk)); continue
        t = hel[hk]
        sizes = [ven[v].shape[dim] for v in vks if v in ven]
        if len(sizes) != len(vks) or sum(sizes) != t.shape[dim]:
            missing.append((",".join(vks), hk)); continue
        at = 0
        for v, n in zip(vks, sizes):
            out[v] = t.narrow(dim, at, n).contiguous(); at += n

    unfilled = [k for k in ven if k not in out]
    if missing or unfilled:
        raise ValueError(
            "the Helico -> vendor inversion is incomplete: %d mappings unfilled, %d vendor names not "
            "produced (first: %s). A partial rebuild still converts and still folds, so this refuses "
            "rather than returning it." % (len(missing), len(unfilled), (unfilled or [missing[0]])[:3]))

    # 🔴 THE ADALN BIAS, WHICH PROTENIX HAS NO PLACE FOR. See convert_helico_weights for the algebra.
    # The scale half is folded here, into the vendor's own `linear_s.bias`, because the slot exists and
    # the fold is exact; the shift half is returned for the caller to emit under a new scope. Both are
    # computed from the HELICO side, found through the authors' own map rather than by guessing which
    # Helico module a vendor prefix came from.
    adaln = {}
    for vk, hk in direct.items():
        if not vk.endswith(".layernorm_s.weight"):
            continue
        vpre, hpre = vk[:-len(".layernorm_s.weight")], hk[:-len(".norm_s.weight")]
        b = hel.get(hpre + ".norm_s.bias")
        if b is None:
            continue
        b = b.float()
        entry = {}
        w_sh = hel.get(hpre + ".shift_proj.weight")
        if w_sh is not None:
            entry["shift_const"] = (w_sh.float() @ b).numpy()
        w_sc = hel.get(hpre + ".scale_proj.weight")
        sc_bias_key = vpre + ".linear_s.bias"
        if w_sc is not None and sc_bias_key in out:
            out[sc_bias_key] = (out[sc_bias_key].float() + w_sc.float() @ b)
            entry["scale_folded"] = True
        adaln[vpre] = entry
    folded = sum(1 for v in adaln.values() if v.get("scale_folded"))
    if adaln and folded != len(adaln):
        raise ValueError("%d AdaLN sites carry a norm_s bias and only %d could fold their scale half "
                         "into linear_s.bias" % (len(adaln), folded))
    if adaln:
        print("  %d AdaLN sites with a norm_s bias: scale half folded exactly" % len(adaln))

    if verify:
        # 🔴 A CORRELATION AGAINST A TENSOR WITH NO VARIANCE SAYS NOTHING, and two of Protenix v1's
        # carry none: `attention_pair_bias.layernorm_z.weight` is constant (the rebuilt copy is
        # BIT-IDENTICAL and still "correlates" 0.34), and the diffusion atom encoder's
        # `linear_no_bias_ref_pos` has sd 2e-4 - near zero-init, never trained - where Helico's
        # fine-tune took it to 2e-3. Both read as a wrong pairing on correlation alone. The pairing is
        # right: Helico's INPUT-embedder ref_pos matches its vendor twin at 0.9897, so the two
        # same-shape candidates are told apart correctly. Check the DELTA, not the correlation, when
        # the vendor side is flat.
        FLAT = 1e-3      # a trained weight here has sd 1e-2 to 5e-2; below this there is no signal
        bad, flat = [], []
        for k, v in out.items():
            if ven[k].shape != v.shape:
                bad.append((k, "shape %s vs %s" % (tuple(v.shape), tuple(ven[k].shape)))); continue
            if k.endswith(".linear_s.bias") and k[:-len(".linear_s.bias")] in adaln:
                continue          # deliberately changed above; comparing it to the vendor's is wrong
            a, b = v.float().numpy(), ven[k].float().numpy()
            if not np.all(np.isfinite(a)):
                bad.append((k, "non-finite values")); continue
            if b.std() < FLAT:
                max_delta = float(np.max(np.abs(a - b)))
                if not np.isfinite(max_delta) or max_delta > 0.5:
                    bad.append((k, "flat delta %.4g" % max_delta)); continue
                flat.append(k); continue
            r = _corr(a, b)
            if not np.isfinite(r) or r < floor:
                bad.append((k, "corr %.4f (vendor sd %.4g)" % (r, b.std())))
        if flat:
            print("  %d tensors not correlated: the vendor's own is flat (sd < %g), so there is "
                  "nothing to correlate against" % (len(flat), FLAT))
        if bad:
            raise ValueError(
                "%d rebuilt tensors do not look like the vendor weights they are named for (first: "
                "%s). A fine-tune MOVES a weight, it does not decorrelate it, so this is a wrong "
                "pairing - and a wrong pairing of the right shape converts and folds."
                % (len(bad), bad[:3]))
        print("  verified %d pairings against the vendor weights" % (len(out) - len(flat)))
    used = set(direct.values()) | set(concat)    # (the Helico tensors the vendor maps consumed)
    if return_used:
        return (out, adaln, used) if return_adaln else (out, used)
    return (out, adaln) if return_adaln else out


# load_protenix.py at the Helico commit this converter was verified against (Open-Athena/helico); it imports
# nothing but torch, so it is fetched alone when no checkout is given
HELICO_COMMIT = "b2c2ba9646eb2a23f7cedaa02e1f1974f32dad31"


def _helico_src(output_dir):
    """A directory laid out as a Helico checkout holding src/helico/load_protenix.py at HELICO_COMMIT."""
    import urllib.request
    root = Path(output_dir) / ("helico-" + HELICO_COMMIT[:12])
    dst = root / "src" / "helico" / "load_protenix.py"
    if not dst.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = ("https://raw.githubusercontent.com/Open-Athena/helico/%s/src/helico/load_protenix.py" % HELICO_COMMIT)
        with urllib.request.urlopen(url) as r:
            data = r.read()
        tmp = dst.with_suffix(".part"); tmp.write_bytes(data); tmp.replace(dst)
    return str(root)


def convert_helico_weights(checkpoint, output_dir, *, vendor=None, helico_src=None):
    """Convert Helico's `contacts-msafree-01-step6000.pt` to a loadable AF3-haiku blob dir.

    `vendor` is Protenix v1.0.0's checkpoint (the names the inversion targets and the weights it is checked against)
    and `helico_src` a checkout of Open-Athena/helico (for load_protenix.py); either is fetched when not given -
    protenix1's registered download, and load_protenix.py at HELICO_COMMIT.
    """
    import torch
    if vendor is None:
        from converters.convert import fetch_checkpoint
        vendor = fetch_checkpoint("protenix1", str(output_dir))
    if helico_src is None:
        helico_src = _helico_src(output_dir)
    ck = torch.load(str(Path(checkpoint).expanduser()), map_location="cpu", weights_only=False)
    hel = ck["model_state_dict"] if "model_state_dict" in ck else ck
    vck = torch.load(str(Path(vendor).expanduser()), map_location="cpu", weights_only=False)
    ven = vck.get("model", vck)
    ven = {(k[len("module."):] if k.startswith("module.") else k): v
           for k, v in ven.items() if hasattr(v, "shape")}

    sd, adaln, used = helico_to_vendor(hel, ven, helico_src, return_adaln=True, return_used=True)
    # 🔴 THE CONFIDENCE HEAD'S TWO s_inputs PROJECTIONS ARE EACH OTHER'S. Helico builds its z_init as
    #     z + linear_s1(s_inputs).unsqueeze(2) + linear_s2(s_inputs).unsqueeze(1)      (model/heads.py)
    # - s1 along the ROW i - and load_protenix.py maps Protenix's linear_no_bias_s1 onto it by NAME, where Protenix
    # (and so protenix2.py's map into AlphaFold 3's left/right single) broadcasts its s1 along the COLUMN j. Helico was
    # trained in its own convention, so taken by name the row and column terms come out exchanged: PAE 4.8e-3 and PDE
    # 2.5e-3 from Helico's own head in float32 on its own inputs, 3.6e-7 and 4.0e-7 with the two swapped. The trunk's
    # z_init (linear_zinit1/2) is not affected: its pair is exact against Helico (1e-7).
    s1, s2 = 'confidence_head.linear_no_bias_s1.weight', 'confidence_head.linear_no_bias_s2.weight'
    sd[s1], sd[s2] = sd[s2], sd[s1]
    d = derive_dims(sd)
    wrong = {k: (d[k], w) for k, w in PROTENIX1_DIMS.items() if d.get(k) != w}
    if wrong:
        raise ValueError("the rebuilt checkpoint is not Protenix v1's shape: "
                         + ", ".join("%s is %s but v1 is %s" % (k, g, w) for k, (g, w) in wrong.items()))
    # 🔴 HELICO'S ADAPTIVE LAYERNORMS CARRY A BIAS PROTENIX'S DO NOT, AND IT IS NOT NEGLIGIBLE.
    # `AdaptiveLayerNorm` (helico/model/blocks.py) is
    #     s_norm = norm_s(s);  out = sigmoid(scale_proj(s_norm)) * norm_a(a) + shift_proj(s_norm)
    # where Helico's `norm_s` is a LayerNorm WITH a bias and Protenix's is weight-only. Training moved
    # that bias off zero at 75 sites, so dropping it is a real and silent change. With
    # norm_s(s) = w (*) s_hat + b it splits in two, and only one half has anywhere to go:
    #
    #   scale:  scale_proj(w (*) s_hat) + W_sc.b + b_sc   -> fold W_sc.b into linear_s.bias. EXACT, and
    #           the slot exists on both sides, so `helico_to_vendor` has already done it above.
    #   shift:  shift_proj(w (*) s_hat) + W_sh.b          -> `linear_nobias_s` is bias-free in Protenix
    #           AND in AlphaFold 3 (`single_cond_bias/weights`, no `/bias`), so this constant has no
    #           slot and is emitted as a NEW one for the backend to add.
    #
    # Measured here as a fraction of the typical shift: median 0.0264, max 0.1379 over the 75 sites,
    # compounding through 24 diffusion blocks.
    #
    # The name is taken by WRAPPING `_p_adaln` rather than by restating its scope naming, which is
    # spread over its callers: whatever it calls a site, the bias rides along under the same prefix.
    from . import protenix2 as _p2
    _orig = _p2._p_adaln
    emitted = []

    def _adaln_with_bias(sd_, prefix, name):
        out = _orig(sd_, prefix, name)
        shift = adaln.get(prefix, {}).get("shift_const")
        if shift is not None:
            out["%ssingle_cond_bias/bias" % name] = shift
            emitted.append(prefix)
        return out

    # 🔴 AND THE ATOM TRANSFORMERS DO NOT GO THROUGH `_p_adaln` AT ALL. `_p_atom_transformer` routes
    # the encoder, the decoder and the input embedder's through OpenDDE's per-block converter (their
    # pair LayerNorm is per block), so wrapping `_p_adaln` alone reaches 48 of the 75 sites and the
    # other 27 are dropped in silence. That is what the count check below is for: it caught exactly
    # this. Those blocks are patched per block, where the absolute prefix is still known.
    _orig_at = _p2._p_atom_transformer

    def _atom_transformer_with_bias(sd_, params_, scope, base, name, n_blocks, H, D):
        before = set()
        for pdict in (params_.get(scope) or {},):
            before |= set(pdict)
        _orig_at(sd_, params_, scope, base, name, n_blocks, H, D)
        stack_scope = "%s/__layer_stack_no_per_layer" % scope
        for site, tag in ((".attention_pair_bias.layernorm_a", "%sq" % name),
                          (".attention_pair_bias.layernorm_kv", "%sk" % name),
                          (".conditioned_transition_block.adaln", "%sffw_" % name)):
            rows = []
            for i in range(n_blocks):
                e = adaln.get("%s.blocks.%d%s" % (base, i, site), {})
                if e.get("shift_const") is None:
                    rows = []; break
                rows.append(e["shift_const"])
            if not rows:
                continue
            path = "%s/%ssingle_cond_bias" % (stack_scope, tag)
            params_.setdefault(path, {})["bias"] = np.stack(rows, 0)
            emitted.extend("%s.blocks.%d%s" % (base, i, site) for i in range(n_blocks))

    _p2._p_adaln = _adaln_with_bias
    _p2._p_atom_transformer = _atom_transformer_with_bias
    try:
        params = map_protenix2_to_af3(sd, keep_dn=False)
    finally:
        _p2._p_adaln = _orig
        _p2._p_atom_transformer = _orig_at
    want = sum(1 for v in adaln.values() if v.get("shift_const") is not None)
    if len(emitted) != want:
        raise ValueError(
            "%d AdaLN sites carry a norm_s bias but only %d reached a scope: the unfoldable half of "
            "Helico's AdaLN bias would be dropped, which is a silent 2.6%% median change to every "
            "shift it touches." % (want, len(emitted)))
    print("  %d AdaLN sites: scale half folded into linear_s.bias, shift half emitted as "
          "single_cond_bias/bias" % len(emitted))

    # 🔴 THE ONE TENSOR WITH NO AF3 SLOT. AlphaFold 3's graph has no contact input, so this cannot ride
    # an existing scope: it goes in its own, and the backend adds table[state[i][j]] into z_init -
    # three rows of c_z, indexed per pair by 0=unknown / 1=no-contact / 2=contact (helico.data
    # CONTACT_*). It is the whole model: the card measures lDDT 0.316 without contacts and 0.824 with
    # them at 60% precision and recall, so a build that silently zeroes this still folds and is worth
    # nothing.
    if "linear_contact.weight" not in hel:
        raise ValueError("no linear_contact.weight: this checkpoint was not trained with contacts, "
                         "and contact conditioning is the only reason this model differs from Protenix v1")
    params["contact_conditioning"] = {"weights": C._arr(hel["linear_contact.weight"]).T}

    # 🔴 EIGHT MORE LAYERNORM BIASES WITH NO PROTENIX SLOT. Helico's diffusion uses biased nn.LayerNorms where
    # Protenix's are weight-only, so the vendor map drops their biases - a constant W.b added after each, which
    # cost the denoiser 1.2e-2 relative at sigma 16 against Helico in float32 (the trunk, which has none, was
    # 1e-7). AlphaFold 3's graph already reads an optional offset at all eight, so each is just emitted; the
    # 833-wide single norm through the same reorder as its scale.
    from .openfold3 import _reorder_features_1d as _of3_rf1
    scope = 'diffuser/~/diffusion_head'
    offsets = {
        'diffusion.conditioning.pair_norm.bias': ('pair_cond_initial_norm', None),
        'diffusion.conditioning.single_norm.bias': ('single_cond_initial_norm', lambda a: _of3_rf1(a, pad_unk_dna=True)),
        'diffusion.conditioning.noise_norm.bias': ('noise_embedding_initial_norm', None),
        'diffusion.atom_encoder.trunk_s_norm.bias': ('diffusion_lnorm_trunk_single_cond', None),
        'diffusion.atom_encoder.trunk_z_norm.bias': ('diffusion_lnorm_trunk_pair_cond', None),
        'diffusion.atom_decoder.out_norm.bias': ('diffusion_atom_features_layer_norm', None),
        'diffusion.s_to_token_norm.bias': ('single_cond_embedding_norm', None),
        'diffusion.out_norm.bias': ('output_norm', None),
    }
    for name, (norm, reorder) in offsets.items():
        b = C._arr(hel[name])
        b = reorder(b) if reorder else b
        node = params[f'{scope}/{norm}']
        if node['scale'].shape != b.shape:
            raise ValueError(f'{name}: offset {b.shape} against {norm}/scale {node["scale"].shape}')
        node['offset'] = b
    # ...and NOTHING ELSE LEFT BEHIND: every Helico tensor is consumed by the vendor maps, emitted here (the contact
    # table, these offsets), folded (an AdaLN's norm_s bias: its scale half above, its shift half single_cond_bias),
    # or on a list of the provably inert - an attention's pair-bias LayerNorm bias (z_norm) adds one constant per head
    # to every logit of a row, which softmax cancels, and the distogram-source modes (pair_*_dist) the released
    # checkpoint does not run. Anything else is a silent change to the model, so it is refused.
    inert = ('.attention.z_norm.bias', 'conditioning.pair_norm_dist.weight', 'conditioning.pair_norm_dist.bias',
             'conditioning.pair_proj_dist.weight')
    left = [k for k in hel if k not in used and k not in offsets and k != 'linear_contact.weight'
            and not k.endswith('.norm_s.bias') and not k.endswith(inert)]
    if left:
        raise ValueError('%d Helico tensors reach no place in the blob: %s' % (len(left), ', '.join(left[:8])))

    return Path(C.write_params_blob(output_dir, "helico.bin.zst", params, add_meta=True))
