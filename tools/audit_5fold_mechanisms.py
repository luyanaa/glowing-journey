#!/usr/bin/env python3
"""5-Fold mechanistic audits (Chem vs Gap ablation, NT-class breakdown, learned weights) and zero-shot unc-31 evaluation."""
import argparse
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyro
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
import torch
from torch.utils.data import DataLoader, Subset

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import c302
import vae
from pyro_svi_c302 import (
    _prestim_baseline,
    _safe_pearson_r,
    compute_stratified_metrics,
    evaluate_predictions,
    extract_and_expand_posterior_samples,
)
from utils import RandiTrialDataset

PAIRS = (
    ("seed42_intact", 42, None),
    ("seed42_shuffle7", 42, 7),
    ("seed43_intact", 43, None),
    ("seed43_shuffle8", 43, 8),
    ("seed44_intact", 44, None),
    ("seed44_shuffle9", 44, 9),
)
INTACT_LABELS = ("seed42_intact", "seed43_intact", "seed44_intact")
SEED_PAIRS = (
    ("seed42_intact", "seed42_shuffle7"),
    ("seed43_intact", "seed43_shuffle8"),
    ("seed44_intact", "seed44_shuffle9"),
)

NT_CLASS_NAMES = {0: "ACh", 1: "Glu", 2: "GABA", 3: "Other"}
EDGE_CLASSES = ("ACh_only", "Glu_only", "GABA_only", "Gap_only", "Chem_plus_Gap", "Other_or_Mixed_Chem")

F0_S42_EXPECTED_C4_HOP1_R2 = 0.04459274843478245

TRACKED_METRICS = (
    "evoked_hop1_r2",
    "evoked_hop1_r",
    "evoked_hop1_amp_ratio",
    "kernel_hop1_observed_r2",
    "kernel_hop1_observed_r",
    "pair_evoked_hop1_r2",
    "evoked_stim_r2",
    "post_inlier_r2",
    "evoked_hop2_r2",
    "evoked_np_exclusive_r2",
    "evoked_ma_exclusive_r2",
    "evoked_unconnected_r2",
    "unconnected_r2",
)


def _mean_std(vals: List[float]) -> Dict[str, Any]:
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "std": None, "n": 0}
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {"mean": float(np.mean(arr)), "std": std, "n": int(arr.size)}


def _load_hoff_or_c4_model(
    ckpt_path: str,
    shuffle_seed: Optional[int],
    device: torch.device,
) -> Tuple[vae.VAElegans, Dict[str, Any]]:
    pyro.clear_param_store()
    snap = torch.load(ckpt_path, map_location=device, weights_only=False)
    ms = snap["MODEL_STATE"]
    observer_config = snap.get("OBSERVER_CONFIG", {})
    model_config = snap.get("MODEL_CONFIG", {})
    tau_t = ms.get("guide.tau_ca_loc", ms.get("guide.tau_ca_loc_unconstrained"))
    per_neuron_kin = bool(tau_t is not None and tau_t.ndim >= 1)
    nt_class_priors = bool(
        model_config.get("nt_class_priors", False) or any("wicks_g_max_class_z" in k for k in ms)
    )
    receptor_bipolar = bool(
        model_config.get("receptor_bipolar_priors", False) or any("wicks_E_rev_post_by_nt_z" in k for k in ms)
    )
    syn_second_order = bool(
        model_config.get("syn_second_order", False) or any("tau_syn_rise_class" in k for k in ms)
    )
    prestim_tone_bias = bool(
        model_config.get("prestim_tone_bias", False) or any("prestim_tone_alpha" in k for k in ms)
    )
    split_extra = any("extrasyn_np_gain" in k or "extrasyn_ma_gain" in k for k in ms)
    use_extra = split_extra or any("extrasyn_gain" in k for k in ms)

    step = c302.readConnectome(
        str(REPO / "data/CElegansNeuronTables.xls"),
        use_extrasynaptic=use_extra,
        per_edge_release=False,
        per_neuron_stim_gain=True,
        wide_amp_priors=True,
        evoked_syn_priors=True,
        dimensionless=True,
        leak_gauge="zero_mean_log",
        split_extrasynaptic=split_extra,
        use_syn_filter=True,
        shuffle_seed=shuffle_seed,
        shuffle_disjoint=(shuffle_seed is not None),
        nt_class_priors=nt_class_priors,
        receptor_bipolar_priors=receptor_bipolar,
        syn_second_order=syn_second_order,
    )
    if observer_config:
        step.Neuron.conductance.clamp_unit_leak = observer_config["clamp_unit_leak"]

    u_chem_t = next((ms[k] for k in ("decoder.U_chem_unconstrained", "decoder.U_chem") if k in ms), None)
    worm_b_t = next(
        (ms[k] for k in ("guide.worm_b_loc_unconstrained", "guide.worm_b_loc", "decoder.worm_b_unconstrained", "decoder.worm_b") if k in ms),
        None,
    )
    worm_dim = int(u_chem_t.shape[1]) if u_chem_t is not None else 0
    num_worms = int(worm_b_t.shape[0]) if worm_b_t is not None else 0
    use_ssm = any("decoder.latent_ssm." in k for k in ms)

    rec = c302.RecurrentNematode(
        step,
        dt_obs=0.5,
        substeps=4,
        use_prestim_encoder=False,
        pre_vols=40,
        prestim_rank=16,
        variational_prestim=False,
        per_neuron_kinetics=per_neuron_kin,
        per_edge_release=False,
        stim_actuator=True,
        stim_tau_rise=0.08,
        stim_tau_decay=0.4,
        use_latent_ssm=use_ssm,
        latent_ssm_dim=16,
        ssm_encoder="gru",
        ssm_split_latent=True,
        ssm_artifact_dim=8,
        ssm_variational_traj=True,
        ssm_smoother=True,
        ssm_state_observer=bool(any("decoder.latent_ssm.obs_local_fc1." in k for k in ms)),
        ssm_min_decay=0.90,
        worm_latent_dim=worm_dim,
        num_worms=num_worms,
        ssm_prestim_physics=observer_config.get("ssm_prestim_physics", False),
        prestim_tone_bias=prestim_tone_bias,
    )
    model = vae.VAElegans(
        rec,
        rec.model.Neuron.neuronSize,
        len(rec.model.synapse.Wicks_SRC),
        len(rec.model.synapse.Gap_Junction_SRC),
        direct_global_guide=True,
    ).to(device)
    model.load_state_dict(ms)
    pyro.get_param_store().set_state(snap["PARAM_STORE"])
    model.eval()
    return model, snap


def _build_intact_edge_class_masks() -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    intact = c302.readConnectome(
        str(REPO / "data/CElegansNeuronTables.xls"),
        use_extrasynaptic=True,
        split_extrasynaptic=True,
        nt_class_priors=True,
    )
    n = int(intact.neuronSize)
    adj = intact.synapse.adjacency_matrix(n)
    np_adj = intact.synapse.np_adjacency_matrix(n)
    ma_adj = intact.synapse.ma_adjacency_matrix(n)

    w_src = np.asarray(intact.synapse.Wicks_SRC, dtype=np.int64)
    w_dst = np.asarray(intact.synapse.Wicks_DST, dtype=np.int64)
    w_cls = intact.synapse.wicks.nt_class.detach().cpu().numpy().astype(np.int64)

    class_adjs = {cid: np.zeros((n, n), dtype=bool) for cid in range(4)}
    for s, d, c in zip(w_src.tolist(), w_dst.tolist(), w_cls.tolist()):
        if s != d:
            class_adjs[int(c)][s, d] = True

    gap_adj = np.zeros((n, n), dtype=bool)
    g_src = np.asarray(intact.synapse.Gap_Junction_SRC, dtype=np.int64)
    g_dst = np.asarray(intact.synapse.Gap_Junction_DST, dtype=np.int64)
    for s, d in zip(g_src.tolist(), g_dst.tolist()):
        if s != d:
            gap_adj[s, d] = True
            gap_adj[d, s] = True

    return adj, np_adj, ma_adj, {
        "n_neurons": n,
        "wicks_src": w_src,
        "wicks_dst": w_dst,
        "wicks_nt_class": w_cls,
        "gap_src": g_src,
        "gap_dst": g_dst,
        "class_adjs": class_adjs,
        "gap_adj": gap_adj,
    }


def _evaluate_paired_modes(
    model: vae.VAElegans,
    loader: DataLoader,
    device: torch.device,
    modes: List[str],
    adj: np.ndarray,
    np_adj: np.ndarray,
    ma_adj: np.ndarray,
    pre_vols: int = 40,
    num_samples: int = 16,
    eval_seed: int = 42,
    return_arrays_for_mode: Optional[str] = None,
) -> Tuple[Dict[str, Dict[str, float]], Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    """Evaluate 1 or more synaptic ablation modes on identical posterior guide & ssm_eps draws."""
    np.random.seed(eval_seed)
    torch.manual_seed(eval_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(eval_seed)
    pyro.set_rng_seed(eval_seed)

    dec = getattr(model, "decoder", model)
    ssm_mod = getattr(dec, "latent_ssm", None)
    has_ssm = ssm_mod is not None
    total_ssm_dim = int(getattr(ssm_mod, "total_z_dim", getattr(ssm_mod, "z_dim", 16))) if has_ssm else 0
    fwd_params = inspect.signature(model.forward).parameters
    supports_sample_obs = "sample_obs" in fwd_params
    supports_ssm_eps = "ssm_eps" in fwd_params

    y_trues, masks, stims = [], [], []
    preds_by_mode: Dict[str, List[np.ndarray]] = {m: [] for m in modes}
    cfs_by_mode: Dict[str, List[np.ndarray]] = {m: [] for m in modes}

    with torch.no_grad():
        for batch in loader:
            stim, y, mask, noise = [b.to(device, non_blocking=True) for b in batch[:4]]
            t_cut = min(int(pre_vols), y.shape[1])
            pre_obs = y[:, :t_cut, :] if has_ssm else None
            pre_mask = mask[:, :t_cut, :] if has_ssm else None
            guide_kwargs = dict(ExternalInput=stim, mask=None, y=None, noise_scale=noise)
            bsz = stim.shape[0]
            stacked_kwargs = dict(
                ExternalInput=torch.cat([stim, torch.zeros_like(stim)], dim=0),
                mask=None,
                y=None,
                noise_scale=torch.cat([noise, noise], dim=0),
            )
            if has_ssm:
                stacked_kwargs["pre_stim_obs"] = torch.cat([pre_obs, pre_obs], dim=0)
                stacked_kwargs["pre_stim_mask"] = torch.cat([pre_mask, pre_mask], dim=0)
            if supports_sample_obs:
                stacked_kwargs["sample_obs"] = False

            acc_s: Dict[str, Optional[torch.Tensor]] = {m: None for m in modes}
            acc_z: Dict[str, Optional[torch.Tensor]] = {m: None for m in modes}
            for _ in range(int(num_samples)):
                gtrace = pyro.poutine.trace(model.guide).get_trace(**guide_kwargs)
                ps = extract_and_expand_posterior_samples(gtrace, repeat_factor=2)
                eps_draw = (
                    torch.randn((bsz, stim.shape[1] + 1, total_ssm_dim), device=device, dtype=stim.dtype)
                    if (has_ssm and supports_ssm_eps)
                    else None
                )
                kw_run = dict(stacked_kwargs)
                if eps_draw is not None:
                    kw_run["ssm_eps"] = torch.cat([eps_draw, eps_draw], dim=0)

                for mode in modes:
                    if mode == "full":
                        ps_m = ps
                    else:
                        ps_m = dict(ps)
                        if mode in ("gap_only", "wired_off") and "decoder.model.synapse.wicks.g_max" in ps_m:
                            ps_m["decoder.model.synapse.wicks.g_max"] = torch.zeros_like(
                                ps_m["decoder.model.synapse.wicks.g_max"]
                            )
                        if mode in ("chem_only", "wired_off") and "decoder.model.synapse.general.g_syn" in ps_m:
                            ps_m["decoder.model.synapse.general.g_syn"] = torch.zeros_like(
                                ps_m["decoder.model.synapse.general.g_syn"]
                            )
                    both_out = pyro.condition(model, data=ps_m)(**kw_run)
                    if both_out.dim() == 4:
                        both_out = both_out.mean(dim=0)
                    s_out, z_out = both_out.chunk(2, dim=0)
                    acc_s[mode] = s_out if acc_s[mode] is None else acc_s[mode] + s_out
                    acc_z[mode] = z_out if acc_z[mode] is None else acc_z[mode] + z_out

            y_trues.append(y.cpu().numpy())
            masks.append(mask.bool().cpu().numpy())
            stims.append(stim.cpu().numpy())
            for mode in modes:
                preds_by_mode[mode].append((acc_s[mode] / float(num_samples)).cpu().numpy())
                cfs_by_mode[mode].append((acc_z[mode] / float(num_samples)).cpu().numpy())

    yt = np.concatenate(y_trues, axis=0)
    mk = np.concatenate(masks, axis=0)
    st = np.concatenate(stims, axis=0)
    dt_obs = float(getattr(dec, "dt_obs", 0.5))

    metrics_out: Dict[str, Dict[str, float]] = {}
    ret_arrs = None
    for mode in modes:
        yp = np.concatenate(preds_by_mode[mode], axis=0)
        ypc = np.concatenate(cfs_by_mode[mode], axis=0)
        metrics_out[mode] = compute_stratified_metrics(
            yt, yp, mk, stim=st, pre_vols=pre_vols, adjacency=adj,
            evoked_baseline="mean", evoked_window_vols=16,
            y_pred_counterfactual=ypc, np_adjacency=np_adj, ma_adjacency=ma_adj,
            dt_obs=dt_obs, observed_kernels=True,
        )
        if return_arrays_for_mode == mode:
            ret_arrs = (yt, yp - ypc, mk, st)
    return metrics_out, ret_arrs


def _score_edge_classes(
    yt: np.ndarray,
    yp_ev: np.ndarray,
    mask: np.ndarray,
    stim: np.ndarray,
    edge_info: Dict[str, Any],
    adj: np.ndarray,
    pre_vols: int = 40,
    evoked_window_vols: int = 16,
) -> Dict[str, Dict[str, Any]]:
    """Compute mutually-exclusive 1-hop synapse-class breakdown on evoked responses."""
    t0 = int(pre_vols)
    t1 = min(yt.shape[1], t0 + int(evoked_window_vols))
    valid = mask.astype(bool)
    base_true = _prestim_baseline(yt, valid, t0, "mean")
    yt_ev = yt - base_true

    stim_target = np.abs(stim).sum(axis=1) > 0  # (B, N)
    hop1_neu = ((stim_target.astype(np.int32) @ adj.astype(np.int32)) > 0) & (~stim_target)

    c_adjs = edge_info["class_adjs"]
    st_i = stim_target.astype(np.int32)
    has_ach = (st_i @ c_adjs[0].astype(np.int32)) > 0
    has_glu = (st_i @ c_adjs[1].astype(np.int32)) > 0
    has_gaba = (st_i @ c_adjs[2].astype(np.int32)) > 0
    has_other = (st_i @ c_adjs[3].astype(np.int32)) > 0
    has_gap = (st_i @ edge_info["gap_adj"].astype(np.int32)) > 0
    has_chem = has_ach | has_glu | has_gaba | has_other

    selectors = {
        "ACh_only": hop1_neu & has_ach & (~has_glu) & (~has_gaba) & (~has_other) & (~has_gap),
        "Glu_only": hop1_neu & has_glu & (~has_ach) & (~has_gaba) & (~has_other) & (~has_gap),
        "GABA_only": hop1_neu & has_gaba & (~has_ach) & (~has_glu) & (~has_other) & (~has_gap),
        "Gap_only": hop1_neu & has_gap & (~has_chem),
        "Chem_plus_Gap": hop1_neu & has_chem & has_gap,
        "Other_or_Mixed_Chem": hop1_neu & (~has_gap) & has_chem & (
            has_other | ((has_ach.astype(np.int32) + has_glu.astype(np.int32) + has_gaba.astype(np.int32)) >= 2)
        ),
    }

    stim_groups: Dict[Tuple[int, ...], List[int]] = {}
    for b in range(stim.shape[0]):
        sig = tuple(np.flatnonzero(stim_target[b]).tolist())
        if sig:
            stim_groups.setdefault(sig, []).append(b)

    out: Dict[str, Dict[str, Any]] = {}
    for cname, neu_sel in selectors.items():
        sub = valid[:, t0:t1, :] & neu_sel[:, None, :]
        n_obs = int(sub.sum())
        if n_obs < 10:
            out[cname] = {"n_obs": n_obs, "evoked_r2": None, "evoked_r": None}
            continue
        yt_s = yt_ev[:, t0:t1, :][sub]
        yp_s = yp_ev[:, t0:t1, :][sub]
        pt_list, pp_list = [], []
        for grp_idx in stim_groups.values():
            if len(grp_idx) < 3:
                continue
            m_g = sub[grp_idx, :, :]
            keep_n = m_g.any(axis=1).sum(axis=0) >= 3
            if not np.any(keep_n):
                continue
            mk_g = m_g[:, :, keep_n]
            den = np.maximum(mk_g.sum(axis=(0, 1)), 1)
            tm = (yt_ev[grp_idx, t0:t1, :][:, :, keep_n] * mk_g).sum(axis=(0, 1)) / den
            pm = (yp_ev[grp_idx, t0:t1, :][:, :, keep_n] * mk_g).sum(axis=(0, 1)) / den
            pt_list.append(tm)
            pp_list.append(pm)
        pair_r2 = pair_r = sign_acc = None
        n_pair_neurons = 0
        if pt_list:
            pt = np.concatenate(pt_list)
            pp = np.concatenate(pp_list)
            n_pair_neurons = int(pt.size)
            pair_r = _safe_pearson_r(pt, pp)
            pair_r2 = float(r2_score(pt, pp)) if pt.size >= 2 else None
            strong = np.abs(pt) > 0.08
            if np.any(strong):
                sign_acc = float(np.mean(np.sign(pt[strong]) == np.sign(pp[strong])))

        out[cname] = {
            "n_obs": n_obs,
            "n_trial_neurons": int(neu_sel.sum()),
            "evoked_r2": float(r2_score(yt_s, yp_s)),
            "evoked_r": _safe_pearson_r(yt_s, yp_s),
            "true_std": float(np.std(yt_s)),
            "pred_std": float(np.std(yp_s)),
            "pair_n": n_pair_neurons,
            "pair_r2": pair_r2,
            "pair_r": pair_r,
            "pair_sign_acc": sign_acc,
        }
    return out


def _extract_posterior_median_sample(model: vae.VAElegans) -> Dict[str, torch.Tensor]:
    """Deterministically extract variational posterior median parameters for every sample site in guide."""
    dev = model.decoder._dev_ref.device
    dummy_stim = torch.zeros((1, 2, model.neuron_dim), device=dev, dtype=torch.float32)
    dummy_noise = torch.full((1, model.neuron_dim), 0.15, device=dev, dtype=torch.float32)
    guide_kw: Dict[str, Any] = dict(ExternalInput=dummy_stim, mask=None, y=None, noise_scale=dummy_noise)
    if bool(getattr(model.decoder, "use_prestim_encoder", False)) or (getattr(model.decoder, "latent_ssm", None) is not None):
        pre_n = max(1, int(getattr(model.decoder, "pre_vols", 1)))
        guide_kw["pre_stim_obs"] = torch.zeros((1, pre_n, model.neuron_dim), device=dev, dtype=torch.float32)
        guide_kw["pre_stim_mask"] = torch.ones((1, pre_n, model.neuron_dim), device=dev, dtype=torch.bool)
        guide_kw["drift_gate"] = None
    with torch.no_grad():
        tr = pyro.poutine.trace(model.guide).get_trace(**guide_kw)
    med: Dict[str, torch.Tensor] = {}
    for name, node in tr.nodes.items():
        if node.get("type") != "sample" or node.get("is_observed", False):
            continue
        fn = node["fn"]
        if type(fn).__name__ == "_Subsample":
            continue
        base = fn
        while isinstance(base, torch.distributions.Independent):
            base = base.base_dist
        if isinstance(base, torch.distributions.LogNormal):
            med[name] = torch.exp(base.loc).detach().clone()
        elif isinstance(base, torch.distributions.Normal):
            med[name] = base.loc.detach().clone()
        elif hasattr(fn, "mean"):
            med[name] = fn.mean.detach().clone()
        else:
            med[name] = node["value"].detach().clone()
    return med


def _compute_settled_v_eq(model: vae.VAElegans, ps_med: Optional[Dict[str, torch.Tensor]] = None) -> np.ndarray:
    """Compute coupled resting membrane potential V_eq (N,) using posterior median physiology."""
    if ps_med is None:
        ps_med = _extract_posterior_median_sample(model)
    step = model.decoder.model
    dt_sim = float(model.decoder.dt_obs) / max(1, int(model.decoder.substeps))
    n_settle = max(16, int(model.decoder.substeps) * 8)
    with torch.no_grad(), model.decoder._pyro_context, pyro.poutine.condition(data=ps_med):
        e_rest = step.Neuron.conductance.E.unsqueeze(0)
        nc = step.Neuron.conductance.build_step_cache(dt=dt_sim)
        sc = step.synapse.build_step_cache(model.neuron_dim, e_rest.device, e_rest.dtype, dt=dt_sim)
        stim_gain_cached = step.stim_gain_vec if getattr(step, "per_neuron_stim_gain", False) else step.stim_gain
        sensory_states: Dict[str, object] = {}
        v_eq = e_rest
        syn_states = step.synapse.init_syn_states(v_eq.expand(1, model.neuron_dim), syn_cache=sc)
        for _ in range(n_settle):
            v_eq = step(
                v_eq, ExternalInput=None, dt=dt_sim, sensory_states=sensory_states,
                syn_cache=sc, neuron_cache=nc, stim_gain_cached=stim_gain_cached,
                syn_states=syn_states,
            )
    return v_eq.squeeze(0).detach().cpu().numpy().astype(np.float64)


def _extract_model_params(model: vae.VAElegans, edge_info: Dict[str, Any]) -> Dict[str, Any]:
    g = model.guide
    with torch.no_grad():
        n_loc, _, w_loc, _, g_loc, _ = g._direct_global_params()
        v_rest_pre = n_loc[3].detach().cpu().numpy()
        e_leak = n_loc[0].detach().cpu().numpy()
        log_gmax = w_loc[0].detach().cpu().numpy()
        e_rev = np.clip(w_loc[1].detach().cpu().numpy(), -0.095, 0.030)
        log_gsyn = g_loc.detach().cpu().numpy()
        w_src = edge_info["wicks_src"]
        w_dst = edge_info["wicks_dst"]
        vr_pre_edge = v_rest_pre[w_src] if v_rest_pre.ndim >= 1 and v_rest_pre.shape[0] > 1 else np.full_like(e_rev, float(v_rest_pre.mean()))
        obs_vecs = {}
        for name, param in model.named_parameters():
            if any(k in name for k in ("latent_ssm", "gcamp_gain", "gcamp_offset", "stim_gain_vec")):
                obs_vecs[name] = param.detach().cpu().numpy().ravel()

    ps_med = _extract_posterior_median_sample(model)
    v_eq = _compute_settled_v_eq(model, ps_med=ps_med)
    v_eq_dst = v_eq[w_dst]

    w_cls = edge_info["wicks_nt_class"]
    by_class: Dict[str, Dict[str, float]] = {}
    for cid, cname in NT_CLASS_NAMES.items():
        sel = w_cls == cid
        if np.any(sel):
            dv_biophys = e_rev[sel] - v_eq_dst[sel]
            dv_legacy_pre = e_rev[sel] - vr_pre_edge[sel]
            by_class[cname] = {
                "n_edges": int(sel.sum()),
                "frac_excitatory": float(np.mean(dv_biophys > 0.0)),
                "frac_excitatory_legacy_v_rest_pre_src": float(np.mean(dv_legacy_pre > 0.0)),
                "median_e_rev": float(np.median(e_rev[sel])),
                "median_e_rev_minus_v_eq_dst": float(np.median(dv_biophys)),
                "median_e_rev_minus_v_rest": float(np.median(dv_legacy_pre)),
                "median_g_max": float(np.median(np.exp(log_gmax[sel]))),
            }
    return {
        "log_gmax": log_gmax,
        "e_rev": e_rev,
        "log_gsyn": log_gsyn,
        "v_rest_mean": float(np.mean(v_rest_pre)),
        "v_eq": v_eq,
        "v_eq_mean": float(np.mean(v_eq)),
        "e_leak_mean": float(np.mean(e_leak)),
        "by_nt_class": by_class,
        "obs_vecs": obs_vecs,
    }


def run_mechanisms_mode(
    confirm_dir: Path,
    archives_dir: Path,
    cache_path: Path,
    out_path: Path,
    device: torch.device,
) -> None:
    t0 = time.time()
    dataset = RandiTrialDataset.load(str(cache_path))
    adj, np_adj, ma_adj, edge_info = _build_intact_edge_class_masks()

    fold_summaries: Dict[str, Any] = {}
    all_intact_ablations: Dict[str, List[Dict[str, float]]] = {
        m: [] for m in ("full", "chem_only", "gap_only", "wired_off")
    }
    all_edge_classes_hoff: Dict[str, List[Dict[str, Any]]] = {c: [] for c in EDGE_CLASSES}
    all_edge_classes_c4: Dict[str, List[Dict[str, Any]]] = {c: [] for c in EDGE_CLASSES}
    all_polarity_hoff: Dict[str, List[Dict[str, float]]] = {c: [] for c in NT_CLASS_NAMES.values()}
    all_polarity_c4: Dict[str, List[Dict[str, float]]] = {c: [] for c in NT_CLASS_NAMES.values()}

    c4_param_records: List[Dict[str, Any]] = []
    shift_records: List[Dict[str, float]] = []

    parity_checked = False
    for fold in range(5):
        f_json = confirm_dir / f"p9c_confirm_f{fold}" / f"p9c_confirm_f{fold}_summary.json"
        split_file = archives_dir / f"fold{fold}" / "training" / f"fold_{fold}.json"
        with f_json.open() as fh:
            fs = json.load(fh)
        with split_file.open() as fh:
            sp = json.load(fh)
        te_idx = [int(i) for i in sp["test"]]
        loader = DataLoader(Subset(dataset, te_idx), batch_size=256, shuffle=False)

        fold_rec: Dict[str, Any] = {"fold": fold, "test_trials": len(te_idx), "seeds": {}}
        for label in INTACT_LABELS:
            rec_info = fs["records"][label]
            hoff_ckpt = rec_info["locked_hoff_ckpt"]
            c4_ckpt = rec_info["c4_ckpts"]["8"]

            print(f"[Mech F{fold} {label}] Loading c4_ep8={c4_ckpt}", flush=True)
            c4_model, _ = _load_hoff_or_c4_model(c4_ckpt, shuffle_seed=None, device=device)
            abl_metrics, c4_arrs = _evaluate_paired_modes(
                c4_model, loader, device,
                modes=["full", "chem_only", "gap_only", "wired_off"],
                adj=adj, np_adj=np_adj, ma_adj=ma_adj,
                pre_vols=40, num_samples=16, eval_seed=42,
                return_arrays_for_mode="full",
            )
            if fold == 0 and label == "seed42_intact":
                diff = abs(abl_metrics["full"]["evoked_hop1_r2"] - F0_S42_EXPECTED_C4_HOP1_R2)
                print(f"[Parity Check F0 seed42_intact] full evoked_hop1_r2={abl_metrics['full']['evoked_hop1_r2']:.8f} vs expected={F0_S42_EXPECTED_C4_HOP1_R2:.8f} (diff={diff:.2e})", flush=True)
                if diff > 1e-4:
                    raise RuntimeError(f"Parity check failed: diff={diff}")
                parity_checked = True

            c4_classes = _score_edge_classes(c4_arrs[0], c4_arrs[1], c4_arrs[2], c4_arrs[3], edge_info, adj)
            c4_params = _extract_model_params(c4_model, edge_info)
            c4_param_records.append({"fold": fold, "label": label, **c4_params})
            del c4_model

            print(f"[Mech F{fold} {label}] Loading H/off={hoff_ckpt}", flush=True)
            hoff_model, _ = _load_hoff_or_c4_model(hoff_ckpt, shuffle_seed=None, device=device)
            _, hoff_arrs = _evaluate_paired_modes(
                hoff_model, loader, device,
                modes=["full"],
                adj=adj, np_adj=np_adj, ma_adj=ma_adj,
                pre_vols=40, num_samples=16, eval_seed=42,
                return_arrays_for_mode="full",
            )
            hoff_classes = _score_edge_classes(hoff_arrs[0], hoff_arrs[1], hoff_arrs[2], hoff_arrs[3], edge_info, adj)
            hoff_params = _extract_model_params(hoff_model, edge_info)
            del hoff_model

            # Compute Stage-2b parameter shift magnitude
            obs_l2 = []
            for ok, vec_c4 in c4_params["obs_vecs"].items():
                if ok in hoff_params["obs_vecs"]:
                    obs_l2.append(float(np.linalg.norm(vec_c4 - hoff_params["obs_vecs"][ok])))
            shift = {
                "chem_log_gmax_mad": float(np.mean(np.abs(c4_params["log_gmax"] - hoff_params["log_gmax"]))),
                "chem_e_rev_mad_mV": float(1000.0 * np.mean(np.abs(c4_params["e_rev"] - hoff_params["e_rev"]))),
                "gap_log_gsyn_mad": float(np.mean(np.abs(c4_params["log_gsyn"] - hoff_params["log_gsyn"]))),
                "observer_l2_sum": float(np.sum(obs_l2)),
            }
            shift_records.append(shift)

            fold_rec["seeds"][label] = {
                "ablations": {m: {k: abl_metrics[m].get(k) for k in TRACKED_METRICS} for m in abl_metrics},
                "edge_classes_hoff": hoff_classes,
                "edge_classes_c4": c4_classes,
                "polarity_hoff": hoff_params["by_nt_class"],
                "polarity_c4": c4_params["by_nt_class"],
                "stage2b_param_shift": shift,
            }
            for m in abl_metrics:
                all_intact_ablations[m].append(abl_metrics[m])
            for c in EDGE_CLASSES:
                all_edge_classes_hoff[c].append(hoff_classes[c])
                all_edge_classes_c4[c].append(c4_classes[c])
            for nc in NT_CLASS_NAMES.values():
                if nc in hoff_params["by_nt_class"]:
                    all_polarity_hoff[nc].append(hoff_params["by_nt_class"][nc])
                if nc in c4_params["by_nt_class"]:
                    all_polarity_c4[nc].append(c4_params["by_nt_class"][nc])

        fold_summaries[f"fold{fold}"] = fold_rec

    # Cross-model parameter correlation across the 15 c4_ep8 intact models
    n_m = len(c4_param_records)
    rho_gmax, rho_erev, rho_gsyn = [], [], []
    rho_gmax_cross_fold, rho_erev_cross_fold = [], []
    for i in range(n_m):
        for j in range(i + 1, n_m):
            rg = float(spearmanr(c4_param_records[i]["log_gmax"], c4_param_records[j]["log_gmax"]).statistic)
            re = float(spearmanr(c4_param_records[i]["e_rev"], c4_param_records[j]["e_rev"]).statistic)
            rj = float(spearmanr(c4_param_records[i]["log_gsyn"], c4_param_records[j]["log_gsyn"]).statistic)
            rho_gmax.append(rg)
            rho_erev.append(re)
            rho_gsyn.append(rj)
            if c4_param_records[i]["fold"] != c4_param_records[j]["fold"]:
                rho_gmax_cross_fold.append(rg)
                rho_erev_cross_fold.append(re)

    # Aggregate 5-fold macro summaries (per-fold average first, then across 5 folds)
    abl_summary = {}
    for mode in ("full", "chem_only", "gap_only", "wired_off"):
        abl_summary[mode] = {}
        for k in TRACKED_METRICS:
            per_fold = []
            for f in range(5):
                fvals = [fold_summaries[f"fold{f}"]["seeds"][lb]["ablations"][mode].get(k) for lb in INTACT_LABELS]
                fvals = [v for v in fvals if v is not None and np.isfinite(v)]
                if fvals:
                    per_fold.append(float(np.mean(fvals)))
            abl_summary[mode][k] = _mean_std(per_fold)

    edge_summary = {}
    for c in EDGE_CLASSES:
        h_r2_f, c_r2_f, d_r2_f, h_r_f, c_r_f, c_sig_f = [], [], [], [], [], []
        for f in range(5):
            hs = [fold_summaries[f"fold{f}"]["seeds"][lb]["edge_classes_hoff"][c] for lb in INTACT_LABELS]
            cs = [fold_summaries[f"fold{f}"]["seeds"][lb]["edge_classes_c4"][c] for lb in INTACT_LABELS]
            hr2 = [x["evoked_r2"] for x in hs if x["evoked_r2"] is not None]
            cr2 = [x["evoked_r2"] for x in cs if x["evoked_r2"] is not None]
            hr = [x["evoked_r"] for x in hs if x["evoked_r"] is not None]
            cr = [x["evoked_r"] for x in cs if x["evoked_r"] is not None]
            csig = [x["pair_sign_acc"] for x in cs if x.get("pair_sign_acc") is not None]
            if hr2 and cr2:
                h_r2_f.append(float(np.mean(hr2)))
                c_r2_f.append(float(np.mean(cr2)))
                d_r2_f.append(float(np.mean(cr2) - np.mean(hr2)))
            if hr and cr:
                h_r_f.append(float(np.mean(hr)))
                c_r_f.append(float(np.mean(cr)))
            if csig:
                c_sig_f.append(float(np.mean(csig)))
        edge_summary[c] = {
            "mean_n_obs_per_fold": float(np.mean([fold_summaries[f"fold{f}"]["seeds"]["seed42_intact"]["edge_classes_c4"][c]["n_obs"] for f in range(5)])),
            "hoff_evoked_r2": _mean_std(h_r2_f),
            "c4_evoked_r2": _mean_std(c_r2_f),
            "delta_c4_minus_hoff_r2": _mean_std(d_r2_f),
            "hoff_evoked_r": _mean_std(h_r_f),
            "c4_evoked_r": _mean_std(c_r_f),
            "c4_pair_sign_acc": _mean_std(c_sig_f),
        }

    polarity_summary = {}
    for nc in NT_CLASS_NAMES.values():
        polarity_summary[nc] = {
            "n_edges": all_polarity_c4[nc][0]["n_edges"] if all_polarity_c4[nc] else 0,
            "hoff_frac_excitatory": _mean_std([x["frac_excitatory"] for x in all_polarity_hoff[nc]]),
            "c4_frac_excitatory": _mean_std([x["frac_excitatory"] for x in all_polarity_c4[nc]]),
            "c4_frac_excitatory_legacy_v_rest_pre_src": _mean_std([x["frac_excitatory_legacy_v_rest_pre_src"] for x in all_polarity_c4[nc]]),
            "c4_median_e_rev": _mean_std([x["median_e_rev"] for x in all_polarity_c4[nc]]),
            "c4_median_e_rev_minus_v_eq_dst": _mean_std([x["median_e_rev_minus_v_eq_dst"] for x in all_polarity_c4[nc]]),
            "c4_median_e_rev_minus_v_rest": _mean_std([x["median_e_rev_minus_v_rest"] for x in all_polarity_c4[nc]]),
            "c4_median_g_max": _mean_std([x["median_g_max"] for x in all_polarity_c4[nc]]),
        }

    out = {
        "mode": "mechanisms",
        "parity_checked_f0_seed42_c4": parity_checked,
        "n_folds": 5,
        "n_intact_models": n_m,
        "ablation_5fold_macro": abl_summary,
        "edge_class_5fold_macro": edge_summary,
        "learned_polarity_15models": polarity_summary,
        "cross_model_spearman_15models": {
            "log_gmax_all_pairs": _mean_std(rho_gmax),
            "e_rev_all_pairs": _mean_std(rho_erev),
            "log_gsyn_all_pairs": _mean_std(rho_gsyn),
            "log_gmax_cross_fold": _mean_std(rho_gmax_cross_fold),
            "e_rev_cross_fold": _mean_std(rho_erev_cross_fold),
        },
        "stage2b_param_shift_15models": {
            k: _mean_std([r[k] for r in shift_records])
            for k in ("chem_log_gmax_mad", "chem_e_rev_mad_mV", "gap_log_gsyn_mad", "observer_l2_sum")
        },
        "folds": fold_summaries,
        "wall_s": float(time.time() - t0),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[Mechanisms] Saved {out_path} in {out['wall_s']:.1f}s", flush=True)


def run_unc31_zeroshot_mode(
    confirm_dir: Path,
    unc31_cache: Path,
    out_path: Path,
    device: torch.device,
) -> None:
    t0 = time.time()
    dataset = RandiTrialDataset.load(str(unc31_cache))
    loader = DataLoader(Subset(dataset, list(range(len(dataset)))), batch_size=256, shuffle=False)
    adj, np_adj, ma_adj, _ = _build_intact_edge_class_masks()

    folds_out: Dict[str, Any] = {}
    for fold in range(5):
        f_json = confirm_dir / f"p9c_confirm_f{fold}" / f"p9c_confirm_f{fold}_summary.json"
        with f_json.open() as fh:
            fs = json.load(fh)
        f_recs: Dict[str, Any] = {}
        for label, _seed, shuf in PAIRS:
            rec_info = fs["records"][label]
            for tag, ckpt in [("hoff", rec_info["locked_hoff_ckpt"]), ("c4_ep8", rec_info["c4_ckpts"]["8"])]:
                model, _ = _load_hoff_or_c4_model(ckpt, shuffle_seed=shuf, device=device)
                np.random.seed(42)
                torch.manual_seed(42)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(42)
                pyro.set_rng_seed(42)
                m = evaluate_predictions(
                    model, loader, device, guide=model.guide, num_samples=16, pre_vols=40,
                    adjacency=adj, np_adjacency=np_adj, ma_adjacency=ma_adj, observed_kernels=True,
                )
                f_recs.setdefault(label, {})[tag] = {k: m.get(k) for k in TRACKED_METRICS}
                del model
        folds_out[f"fold{fold}"] = f_recs
        print(
            f"[unc31 zero-shot F{fold}] "
            f"H/off intact hop1={np.mean([f_recs[lb]['hoff']['evoked_hop1_r2'] for lb, _ in SEED_PAIRS]):.5f} "
            f"-> c4 intact hop1={np.mean([f_recs[lb]['c4_ep8']['evoked_hop1_r2'] for lb, _ in SEED_PAIRS]):.5f}",
            flush=True,
        )

    # Summarize 5-fold macro intact, disjoint, paired delta, and c4 - hoff
    summary: Dict[str, Any] = {}
    for k in TRACKED_METRICS:
        h_int_f, h_dis_f, h_del_f = [], [], []
        c_int_f, c_dis_f, c_del_f = [], [], []
        diff_int_f = []
        for f in range(5):
            fr = folds_out[f"fold{f}"]
            hi = [fr[i_lb]["hoff"].get(k) for i_lb, _ in SEED_PAIRS]
            hd = [fr[d_lb]["hoff"].get(k) for _, d_lb in SEED_PAIRS]
            ci = [fr[i_lb]["c4_ep8"].get(k) for i_lb, _ in SEED_PAIRS]
            cd = [fr[d_lb]["c4_ep8"].get(k) for _, d_lb in SEED_PAIRS]
            if all(v is not None and np.isfinite(v) for v in hi + hd + ci + cd):
                h_int_f.append(float(np.mean(hi)))
                h_dis_f.append(float(np.mean(hd)))
                h_del_f.append(float(np.mean(hi) - np.mean(hd)))
                c_int_f.append(float(np.mean(ci)))
                c_dis_f.append(float(np.mean(cd)))
                c_del_f.append(float(np.mean(ci) - np.mean(cd)))
                diff_int_f.append(float(np.mean(ci) - np.mean(hi)))
        summary[k] = {
            "hoff_intact": _mean_std(h_int_f),
            "hoff_disjoint": _mean_std(h_dis_f),
            "hoff_delta": _mean_std(h_del_f),
            "c4_intact": _mean_std(c_int_f),
            "c4_disjoint": _mean_std(c_dis_f),
            "c4_delta": _mean_std(c_del_f),
            "c4_minus_hoff_intact": _mean_std(diff_int_f),
        }

    out = {
        "mode": "unc31-zeroshot",
        "unc31_cache": str(unc31_cache),
        "unc31_trials": len(dataset),
        "unc31_recordings": len({int(m["rec_id"]) for m in dataset.meta}),
        "summary_5fold_macro": summary,
        "folds": folds_out,
        "wall_s": float(time.time() - t0),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[unc31 zero-shot] Saved {out_path} in {out['wall_s']:.1f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="5-Fold mechanistic audit and unc-31 zero-shot transfer")
    p.add_argument("--mode", required=True, choices=["mechanisms", "unc31-zeroshot"])
    p.add_argument("--confirm-dir", default="/root/autodl-tmp")
    p.add_argument("--archives-dir", default="/root/autodl-tmp/archives")
    p.add_argument("--wt-cache", default="/root/autodl-tmp/caches/randi_causal_pre40.npz")
    p.add_argument("--unc31-cache", default="/root/autodl-tmp/caches/randi_unc31_causal_pre40.npz")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "mechanisms":
        run_mechanisms_mode(Path(args.confirm_dir), Path(args.archives_dir), Path(args.wt_cache), Path(args.out), device)
    else:
        run_unc31_zeroshot_mode(Path(args.confirm_dir), Path(args.unc31_cache), Path(args.out), device)


if __name__ == "__main__":
    main()
