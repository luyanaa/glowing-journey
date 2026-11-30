#!/usr/bin/env python3
"""Part 1: Zero-shot WT -> unc-31 evaluation and in-silico extrasynaptic knockout ablation."""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyro
from sklearn.model_selection import GroupKFold
import torch
from torch.utils.data import DataLoader, Subset

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import c302
import vae
from pyro_svi_c302 import (
    _prestim_baseline,
    compute_stratified_metrics,
    evaluate_predictions,
    extract_and_expand_posterior_samples,
)
from tools.eval_online_ttt import (
    _get_tier_anchor_specs,
    adapt_worm_posterior,
    restore_population_state,
    snapshot_population_state,
)
from tools.kernel_metrics import compute_matched_kernel_difference
from tools.noise_ceiling import _compute_strata_masks, _split_half_ceiling
from utils import RandiTrialDataset

RUNS_BASE = "/Users/yanlu/Documents/glowing-journey_runs/phase25_decoupled_extrasyn_fold0_2026-11-25"

PHASE8A_UNC31_REC_FOLDS = (
    (1, 7, 13, 14, 16),
    (5, 9, 12, 15, 17),
    (2, 6, 8, 10, 11),
)
PHASE8A_UNC31_RECORDING_IDS = tuple(sorted(
    recording_id
    for fold_ids in PHASE8A_UNC31_REC_FOLDS
    for recording_id in fold_ids
))
PHASE8A_ORIGINAL_CACHE_SHA256 = {
    "randi_causal_pre40.npz": "0f5a3f72f86b9b18ef0bedac8a206c609af82dc35045c430862560f3a2e71359",
    "randi_unc31_causal_pre40.npz": "94dda99dd8899bfd247135f2965f9c11cc1faf4c0330dcf8e0b446d6634f7737",
}
MATCHED_ABLATIONS = {
    "full": (False, False),
    "np_zero": (True, False),
    "ma_zero": (False, True),
    "both_zero": (True, True),
}
MATCHED_KERNEL_STRATA = (
    "all_downstream",
    "wired_hop1",
    "np_exclusive",
    "ma_exclusive",
    "np_ma_overlap",
)


def _build_ckpt_model(
    ckpt_path: str,
    substeps: int,
    use_prestim: Optional[bool] = None,
    use_extrasyn: Optional[bool] = None,
    shuffle_seed: Optional[int] = None,
    device: torch.device = torch.device("cpu"),
    pre_vols: Optional[int] = None,
    evoked_syn_priors: bool = False,
    tau_np_prior: float = 4.0,
    tau_ma_prior: float = 1.0,
    tau_mod_prior_std: float = 0.5,
):
    pyro.clear_param_store()
    snap = torch.load(ckpt_path, map_location=device, weights_only=False)
    ms_keys = set(snap["MODEL_STATE"].keys())
    per_neuron_stim_gain = any("stim_gain_vec" in k for k in ms_keys)
    per_neuron_kinetics = any("tau_ca_vec" in k or "k_off_vec" in k or (k == "guide.tau_ca_loc_unconstrained" and snap["MODEL_STATE"][k].numel() > 1) for k in ms_keys)
    per_edge_release = any("V_rest_edge" in k or "v_rest_edge_loc" in k for k in ms_keys)
    split_extrasyn = any("extrasyn_np_gain" in k or "extrasyn_ma_gain" in k for k in ms_keys)
    eff_extrasyn = bool(use_extrasyn) if use_extrasyn is not None else (split_extrasyn or any("extrasyn_gain" in k for k in ms_keys))
    eff_prestim = bool(use_prestim) if use_prestim is not None else any("decoder.prestim_encoder." in k for k in ms_keys)
    prestim_osc = any("decoder.prestim_encoder.osc_out" in k for k in ms_keys)
    use_syn_filter = any("tau_syn_loc" in k for k in ms_keys)
    use_ssm = any("decoder.latent_ssm." in k for k in ms_keys)
    direct_guide = True
    dimensionless = "guide.neuron_G_loc_unconstrained" not in ms_keys
    leak_gauge = (
        "zero_mean_log"
        if any(
            k in ms_keys
            for k in (
                "guide.neuron_log_G_raw_loc",
                "guide.neuron_log_G_raw_loc_unconstrained",
            )
        )
        else "unit"
    )
    ssm_encoder = "gru" if any("decoder.latent_ssm.pre_gru." in k for k in ms_keys) else "pooling"
    ssm_split = any("decoder.latent_ssm.art_to_obs." in k for k in ms_keys)
    art_key = next(
        (
            k
            for k in (
                "decoder.latent_ssm.A_art_decay_logit",
                "decoder.latent_ssm.A_art_decay_logit_unconstrained",
            )
            if k in ms_keys
        ),
        None,
    )
    ssm_art_dim = (
        int(snap["MODEL_STATE"][art_key].numel())
        if art_key is not None
        else 8
    )
    ssm_vtraj = any("decoder.latent_ssm.q_traj_gru." in k for k in ms_keys)
    ssm_smooth = any("decoder.latent_ssm.q_smooth_gru." in k for k in ms_keys)
    eff_pre = int(pre_vols) if pre_vols is not None else 10
    decay_key = next(
        (
            k
            for k in (
                "decoder.latent_ssm.A_decay_logit",
                "decoder.latent_ssm.A_decay_logit_unconstrained",
                "decoder.latent_ssm.A_diag_raw",
                "decoder.latent_ssm.A_diag_raw_unconstrained",
            )
            if k in ms_keys
        ),
        None,
    )
    if decay_key is not None:
        ssm_dim = int(snap["MODEL_STATE"][decay_key].numel())
    else:
        ssm_dim = 16
    ssm_state_observer = any("decoder.latent_ssm.obs_local_fc1." in k for k in ms_keys)
    u_chem_t = next((snap["MODEL_STATE"][k] for k in ("decoder.U_chem_unconstrained", "decoder.U_chem") if k in ms_keys), None)
    worm_b_t = next(
        (snap["MODEL_STATE"][k] for k in ("guide.worm_b_loc_unconstrained", "guide.worm_b_loc", "decoder.worm_b_unconstrained", "decoder.worm_b") if k in ms_keys),
        None,
    )
    worm_dim_ckpt = int(u_chem_t.shape[1]) if u_chem_t is not None else 0
    num_worms_ckpt = int(worm_b_t.shape[0]) if worm_b_t is not None else 0

    step = c302.readConnectome(
        os.path.join(REPO, "data/CElegansNeuronTables.xls"),
        use_extrasynaptic=eff_extrasyn,
        per_edge_release=per_edge_release,
        per_neuron_stim_gain=per_neuron_stim_gain,
        wide_amp_priors=True,
        evoked_syn_priors=evoked_syn_priors,
        dimensionless=dimensionless,
        leak_gauge=leak_gauge,
        split_extrasynaptic=split_extrasyn,
        use_syn_filter=use_syn_filter,
        tau_np_prior=tau_np_prior,
        tau_ma_prior=tau_ma_prior,
        tau_mod_prior_std=tau_mod_prior_std,
        shuffle_seed=shuffle_seed,
    )
    rec = c302.RecurrentNematode(
        step,
        dt_obs=0.5,
        substeps=int(substeps),
        use_prestim_encoder=eff_prestim,
        pre_vols=eff_pre,
        prestim_rank=16,
        variational_prestim=eff_prestim,
        prestim_oscillatory=prestim_osc,
        per_neuron_kinetics=per_neuron_kinetics,
        per_edge_release=per_edge_release,
        stim_actuator=True,
        stim_tau_rise=0.08,
        stim_tau_decay=0.4,
        use_latent_ssm=use_ssm,
        latent_ssm_dim=ssm_dim,
        ssm_encoder=ssm_encoder,
        ssm_split_latent=ssm_split,
        ssm_artifact_dim=ssm_art_dim,
        ssm_variational_traj=ssm_vtraj,
        ssm_smoother=ssm_smooth,
        ssm_state_observer=ssm_state_observer,
        worm_latent_dim=worm_dim_ckpt,
        num_worms=num_worms_ckpt,
    )
    model = vae.VAElegans(
        rec,
        rec.model.Neuron.neuronSize,
        len(rec.model.synapse.Wicks_SRC),
        len(rec.model.synapse.Gap_Junction_SRC),
        direct_global_guide=direct_guide,
    ).to(device)
    model.load_state_dict(snap["MODEL_STATE"])
    pyro.get_param_store().set_state(snap["PARAM_STORE"])
    model.eval()
    return model


def _eval_ckpt(
    ckpt_path: str,
    loader: DataLoader,
    adjacency: np.ndarray,
    np_adjacency: np.ndarray,
    substeps: int,
    use_prestim: bool,
    use_extrasyn: bool,
    shuffle_seed: Optional[int],
    num_samples: int = 8,
    eval_seed: int = 42,
    knockout_extrasyn: bool = False,
    device: torch.device = torch.device("cpu"),
) -> Dict:
    t0 = time.time()
    model = _build_ckpt_model(ckpt_path, substeps, use_prestim, use_extrasyn, shuffle_seed, device)
    if knockout_extrasyn:
        # Draw posterior samples from original guide with deterministic seed, zero extrasyn_gain inside posterior_samples dict
        np.random.seed(eval_seed)
        torch.manual_seed(eval_seed)
        pyro.set_rng_seed(eval_seed)
        guide = model.guide
        y_trues, y_preds, y_pred_cfs, masks, stims = [], [], [], [], []
        extra_zeros = torch.zeros(len(model.decoder.model.synapse.Generic_SRC), device=device)
        with torch.no_grad():
            for batch in loader:
                stim, y, mask, noise = [b.to(device) for b in batch[:4]]
                B = stim.shape[0]
                guide_kw = dict(ExternalInput=stim, mask=None, y=None, noise_scale=noise)
                if use_prestim:
                    guide_kw["pre_stim_obs"] = y[:, :10, :]
                    guide_kw["pre_stim_mask"] = mask[:, :10, :]
                stacked_kw = dict(
                    ExternalInput=torch.cat([stim, torch.zeros_like(stim)], dim=0),
                    mask=None, y=None,
                    noise_scale=torch.cat([noise, noise], dim=0),
                    sample_obs=False,
                )
                if use_prestim:
                    stacked_kw["pre_stim_obs"] = torch.cat([y[:, :10, :], y[:, :10, :]], dim=0)
                    stacked_kw["pre_stim_mask"] = torch.cat([mask[:, :10, :], mask[:, :10, :]], dim=0)
                ps_acc, pz_acc = None, None
                for _ in range(num_samples):
                    tr = pyro.poutine.trace(guide).get_trace(**guide_kw)
                    ps = extract_and_expand_posterior_samples(tr, repeat_factor=2)
                    ps["decoder.model.synapse.extrasyn_gain"] = extra_zeros
                    out = pyro.condition(model, data=ps)(**stacked_kw)
                    ps_s = out[:B]
                    pz_s = out[B:]
                    ps_acc = ps_s if ps_acc is None else ps_acc + ps_s
                    pz_acc = pz_s if pz_acc is None else pz_acc + pz_s
                y_trues.append(y.cpu().numpy())
                y_preds.append((ps_acc / num_samples).cpu().numpy())
                y_pred_cfs.append((pz_acc / num_samples).cpu().numpy())
                masks.append(mask.bool().cpu().numpy())
                stims.append(stim.cpu().numpy())
        m = compute_stratified_metrics(
            np.concatenate(y_trues, axis=0),
            np.concatenate(y_preds, axis=0),
            np.concatenate(masks, axis=0),
            stim=np.concatenate(stims, axis=0),
            pre_vols=10,
            adjacency=adjacency,
            evoked_baseline="mean",
            y_pred_counterfactual=np.concatenate(y_pred_cfs, axis=0),
            np_adjacency=np_adjacency,
            dt_obs=0.5,
        )
    else:
        np.random.seed(eval_seed)
        torch.manual_seed(eval_seed)
        pyro.set_rng_seed(eval_seed)
        m = evaluate_predictions(
            model, loader, device, guide=model.guide,
            num_samples=num_samples, pre_vols=10, adjacency=adjacency, np_adjacency=np_adjacency,
        )

    keep = [
        "r2", "inlier_r2", "post_r2", "post_inlier_r2", "post_inlier_r",
        "evoked_post_r2", "evoked_post_r",
        "evoked_stim_r2", "evoked_stim_r", "stim_r",
        "evoked_hop1_r2", "evoked_hop1_r", "evoked_hop1_amp_ratio",
        "evoked_hop2_r2", "evoked_hop2_r",
        "pair_evoked_hop1_count", "pair_evoked_hop1_r", "pair_evoked_hop1_r2", "pair_evoked_hop1_sign_acc",
        "kernel_hop1_n_pairs", "kernel_hop1_r", "kernel_hop1_r2", "kernel_hop1_pair_curve_r_mean",
        "kernel_hop1_auc_r", "kernel_hop1_peak_amp_r", "kernel_hop1_peak_latency_mae_s", "kernel_hop1_fft_r",
        "evoked_np_only_count", "evoked_np_only_r2", "evoked_np_only_r",
        "evoked_np_no_hop12_count", "evoked_np_no_hop12_r2", "evoked_np_no_hop12_r",
        "evoked_np_no_wired_path_count", "evoked_np_no_wired_path_r2",
    ]
    out = {k: m[k] for k in keep if k in m}
    out["eval_wall_s"] = float(time.time() - t0)
    return out


def _gate_summary(intact_vals: List[float], shuf_vals: List[float]) -> Dict[str, float]:
    ia = np.asarray(intact_vals, dtype=float)
    sa = np.asarray(shuf_vals, dtype=float)
    i_mean = float(ia.mean())
    s_mean = float(sa.mean())
    i_std = float(ia.std(ddof=1)) if ia.size > 1 else 0.0
    s_std = float(sa.std(ddof=1)) if sa.size > 1 else 0.0
    sem = float(np.sqrt((i_std ** 2) / max(ia.size, 1) + (s_std ** 2) / max(sa.size, 1)))
    delta = i_mean - s_mean
    return {
        "intact_mean": i_mean,
        "intact_std": i_std,
        "shuffle_mean": s_mean,
        "shuffle_std": s_std,
        "delta_mean": delta,
        "pooled_sem": sem,
        "snr_x_sem": float(delta / sem) if sem > 1e-12 else 0.0,
        "pass": bool(i_mean > 0 and delta > 0 and delta > sem),
    }


def _eval_split_knockout_rollout(
    model: vae.VAElegans,
    loader: DataLoader,
    adjacency: np.ndarray,
    np_adj: np.ndarray,
    ma_adj: np.ndarray,
    pre_vols: int,
    num_samples: int = 8,
    eval_seed: int = 42,
    zero_np: bool = False,
    zero_ma: bool = False,
    device: torch.device = torch.device("cpu"),
    return_arrays: bool = False,
):
    """Run paired counterfactual rollout with optional NP and/or MA gain ablation."""
    np.random.seed(eval_seed)
    torch.manual_seed(eval_seed)
    pyro.set_rng_seed(eval_seed)
    dec = model.decoder
    syn = dec.model.synapse
    has_pre = bool(getattr(dec, "use_prestim_encoder", False))
    ssm_mod = getattr(dec, "latent_ssm", None)
    has_ssm = ssm_mod is not None
    has_history = has_pre or has_ssm

    y_trues, y_preds, y_pred_cfs, masks, stims = [], [], [], [], []
    np_zeros = torch.zeros(len(getattr(syn, "NP_SRC", [])), device=device) if zero_np else None
    ma_zeros = torch.zeros(len(getattr(syn, "MA_SRC", [])), device=device) if zero_ma else None
    if has_ssm:
        total_z_dim = int(getattr(ssm_mod, "total_z_dim", ssm_mod.z_dim))
    with torch.no_grad():
        for batch in loader:
            stim, y, mask, noise = [b.to(device) for b in batch[:4]]
            B = stim.shape[0]
            t_cut = min(int(pre_vols), y.shape[1])
            guide_kw = dict(ExternalInput=stim, mask=None, y=None, noise_scale=noise)
            if has_pre:
                guide_kw["pre_stim_obs"] = y[:, :t_cut, :]
                guide_kw["pre_stim_mask"] = mask[:, :t_cut, :]
            stacked_kw = dict(
                ExternalInput=torch.cat([stim, torch.zeros_like(stim)], dim=0),
                mask=None, y=None,
                noise_scale=torch.cat([noise, noise], dim=0),
                sample_obs=False,
            )
            if has_history:
                stacked_kw["pre_stim_obs"] = torch.cat([y[:, :t_cut, :], y[:, :t_cut, :]], dim=0)
                stacked_kw["pre_stim_mask"] = torch.cat([mask[:, :t_cut, :], mask[:, :t_cut, :]], dim=0)
            ps_acc, pz_acc = None, None
            for _ in range(max(1, int(num_samples))):
                tr = pyro.poutine.trace(model.guide).get_trace(**guide_kw)
                ps = extract_and_expand_posterior_samples(tr, repeat_factor=2)
                if np_zeros is not None and len(np_zeros) > 0:
                    ps["decoder.model.synapse.extrasyn_np_gain"] = np_zeros
                if ma_zeros is not None and len(ma_zeros) > 0:
                    ps["decoder.model.synapse.extrasyn_ma_gain"] = ma_zeros
                if has_ssm:
                    eps = torch.randn((B, stim.shape[1] + 1, total_z_dim), device=device, dtype=stim.dtype)
                    out = pyro.condition(model, data=ps)(**stacked_kw, ssm_eps=torch.cat([eps, eps], dim=0))
                else:
                    out = pyro.condition(model, data=ps)(**stacked_kw)
                ps_s, pz_s = out[:B], out[B:]
                ps_acc = ps_s if ps_acc is None else ps_acc + ps_s
                pz_acc = pz_s if pz_acc is None else pz_acc + pz_s
            y_trues.append(y.cpu().numpy())
            y_preds.append((ps_acc / max(1, int(num_samples))).cpu().numpy())
            y_pred_cfs.append((pz_acc / max(1, int(num_samples))).cpu().numpy())
            masks.append(mask.bool().cpu().numpy())
            stims.append(stim.cpu().numpy())

    yt = np.concatenate(y_trues, axis=0)
    yp = np.concatenate(y_preds, axis=0)
    ypc = np.concatenate(y_pred_cfs, axis=0)
    mk = np.concatenate(masks, axis=0)
    st = np.concatenate(stims, axis=0)
    dt_obs = float(getattr(dec, "dt_obs", 0.5))

    m_np = compute_stratified_metrics(
        yt, yp, mk, stim=st, pre_vols=pre_vols, adjacency=adjacency,
        evoked_baseline="mean", y_pred_counterfactual=ypc,
        np_adjacency=np_adj, ma_adjacency=ma_adj, dt_obs=dt_obs,
    )
    m_ma = compute_stratified_metrics(
        yt, yp, mk, stim=st, pre_vols=pre_vols, adjacency=adjacency,
        evoked_baseline="mean", y_pred_counterfactual=ypc, np_adjacency=ma_adj, dt_obs=dt_obs,
    )
    out = {
        "post_inlier_r2": float(m_np.get("post_inlier_r2", float("nan"))),
        "evoked_hop1_r2": float(m_np.get("evoked_hop1_r2", float("nan"))),
        "evoked_np_stratum_r2": float(m_np.get("evoked_np_only_r2", float("nan"))),
        "evoked_np_stratum_r": float(m_np.get("evoked_np_only_r", float("nan"))),
        "evoked_np_no_hop12_r2": float(m_np.get("evoked_np_no_hop12_r2", float("nan"))),
        "evoked_np_stratum_count": int(m_np.get("evoked_np_only_count", 0)),
        "evoked_ma_stratum_r2": float(m_ma.get("evoked_np_only_r2", float("nan"))),
        "evoked_ma_stratum_r": float(m_ma.get("evoked_np_only_r", float("nan"))),
        "evoked_ma_no_hop12_r2": float(m_ma.get("evoked_np_no_hop12_r2", float("nan"))),
        "evoked_ma_stratum_count": int(m_ma.get("evoked_np_only_count", 0)),
        "evoked_np_exclusive_r2": float(m_np.get("evoked_np_exclusive_r2", float("nan"))),
        "evoked_np_exclusive_r": float(m_np.get("evoked_np_exclusive_r", float("nan"))),
        "evoked_np_exclusive_count": int(m_np.get("evoked_np_exclusive_count", 0)),
        "evoked_np_exclusive_no_hop12_r2": float(m_np.get("evoked_np_exclusive_no_hop12_r2", float("nan"))),
        "evoked_ma_exclusive_r2": float(m_np.get("evoked_ma_exclusive_r2", float("nan"))),
        "evoked_ma_exclusive_r": float(m_np.get("evoked_ma_exclusive_r", float("nan"))),
        "evoked_ma_exclusive_count": int(m_np.get("evoked_ma_exclusive_count", 0)),
        "evoked_np_ma_overlap_r2": float(m_np.get("evoked_np_ma_overlap_r2", float("nan"))),
        "evoked_np_ma_overlap_r": float(m_np.get("evoked_np_ma_overlap_r", float("nan"))),
        "evoked_np_ma_overlap_count": int(m_np.get("evoked_np_ma_overlap_count", 0)),
        "kernel_hop1_r": float(m_np.get("kernel_hop1_r", float("nan"))),
        "kernel_hop1_peak_latency_mae_s": float(m_np.get("kernel_hop1_peak_latency_mae_s", float("nan"))),
    }
    if return_arrays:
        return out, (yt, yp - ypc, mk, st)
    return out


def evaluate_np_ma_double_dissociation(
    model: vae.VAElegans,
    loader_wt: DataLoader,
    loader_u31: Optional[DataLoader],
    adjacency: np.ndarray,
    np_adj: np.ndarray,
    ma_adj: np.ndarray,
    pre_vols: int = 10,
    num_samples: int = 8,
    eval_seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> Dict:
    """Quantify NP vs. MA double dissociation (full, np_zero, ma_zero, both_zero)."""
    guide = model.guide
    timescales = {}
    if hasattr(guide, "tau_np_loc"):
        timescales["tau_np_median_s"] = float(torch.exp(guide.tau_np_loc.detach()).cpu().item())
    if hasattr(guide, "tau_ma_loc"):
        timescales["tau_ma_median_s"] = float(torch.exp(guide.tau_ma_loc.detach()).cpu().item())
    if hasattr(guide, "tau_syn_loc"):
        t_syn = torch.exp(guide.tau_syn_loc.detach()).cpu().numpy()
        timescales["tau_syn_median_s"] = float(np.median(t_syn))

    def _run_cohort(ldr: DataLoader, capture_full: bool = False):
        full_ret = _eval_split_knockout_rollout(
            model, ldr, adjacency, np_adj, ma_adj, pre_vols, num_samples, eval_seed,
            zero_np=False, zero_ma=False, device=device, return_arrays=capture_full,
        )
        if capture_full:
            full, full_arrs = full_ret
        else:
            full, full_arrs = full_ret, None
        np_z = _eval_split_knockout_rollout(
            model, ldr, adjacency, np_adj, ma_adj, pre_vols, num_samples, eval_seed,
            zero_np=True, zero_ma=False, device=device,
        )
        ma_z = _eval_split_knockout_rollout(
            model, ldr, adjacency, np_adj, ma_adj, pre_vols, num_samples, eval_seed,
            zero_np=False, zero_ma=True, device=device,
        )
        both_z = _eval_split_knockout_rollout(
            model, ldr, adjacency, np_adj, ma_adj, pre_vols, num_samples, eval_seed,
            zero_np=True, zero_ma=True, device=device,
        )
        res_c = {
            "full": full,
            "np_zero": np_z,
            "ma_zero": ma_z,
            "both_zero": both_z,
            "delta_np_knockout": {
                "evoked_np_stratum_r2": float(full["evoked_np_stratum_r2"] - np_z["evoked_np_stratum_r2"]),
                "evoked_np_no_hop12_r2": float(full["evoked_np_no_hop12_r2"] - np_z["evoked_np_no_hop12_r2"]),
                "evoked_np_stratum_r": float(full["evoked_np_stratum_r"] - np_z["evoked_np_stratum_r"]),
                "evoked_np_exclusive_r2": float(full["evoked_np_exclusive_r2"] - np_z["evoked_np_exclusive_r2"]),
            },
            "delta_ma_knockout": {
                "evoked_ma_stratum_r2": float(full["evoked_ma_stratum_r2"] - ma_z["evoked_ma_stratum_r2"]),
                "evoked_ma_no_hop12_r2": float(full["evoked_ma_no_hop12_r2"] - ma_z["evoked_ma_no_hop12_r2"]),
                "evoked_ma_stratum_r": float(full["evoked_ma_stratum_r"] - ma_z["evoked_ma_stratum_r"]),
                "evoked_ma_exclusive_r2": float(full["evoked_ma_exclusive_r2"] - ma_z["evoked_ma_exclusive_r2"]),
            },
        }
        return (res_c, full_arrs) if capture_full else res_c

    wt_res, wt_arrs = _run_cohort(loader_wt, capture_full=(loader_u31 is not None))
    res = {"timescales": timescales, "wt": wt_res}
    if loader_u31 is not None:
        u31_res, u31_arrs = _run_cohort(loader_u31, capture_full=True)
        res["unc31"] = u31_res
        res["matched_delta_kernel"] = compute_matched_kernel_difference(
            wt_arrs[0], wt_arrs[1], wt_arrs[2], wt_arrs[3],
            u31_arrs[0], u31_arrs[1], u31_arrs[2], u31_arrs[3],
            adjacency=adjacency,
            np_adjacency=np_adj,
            ma_adjacency=ma_adj,
            pre_vols=pre_vols,
            dt_obs=float(getattr(model.decoder, "dt_obs", 0.5)),
        )
    return res


def summarize_dataset_recordings(ds: RandiTrialDataset) -> Dict[str, object]:
    """Summarize trial and unique recording coverage of a cached dataset."""
    recs = sorted({int(m["rec_id"]) for m in ds.meta})
    return {
        "n_trials": int(len(ds)),
        "n_recordings": int(len(recs)),
        "rec_ids": recs,
    }


def evaluate_unc31_tier1_calib_cv(
    model: vae.VAElegans,
    ds_u31: RandiTrialDataset,
    loader_wt: DataLoader,
    adjacency: np.ndarray,
    np_adj: np.ndarray,
    ma_adj: np.ndarray,
    pre_vols: int = 10,
    n_folds: int = 3,
    ttt_steps: int = 10,
    ttt_lr: float = 0.03,
    kl_weight: float = 1.0,
    num_samples: int = 8,
    eval_seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, object]:
    """Primary WT-frozen unc-31 validation: Tier-1 observation calibration CV + double dissociation."""
    pop_snap = snapshot_population_state(model)
    groups = np.asarray([int(m["rec_id"]) for m in ds_u31.meta], dtype=np.int64)
    idx = np.arange(len(ds_u31))
    uniq = np.unique(groups)
    k = max(2, min(int(n_folds), int(uniq.size)))
    gkf = GroupKFold(n_splits=k)
    folds_out = []
    try:
        for fi, (tr_idx, te_idx) in enumerate(gkf.split(idx, groups=groups)):
            restore_population_state(model, pop_snap)
            stim_h = ds_u31.stim_inputs[tr_idx].to(device)
            y_h = ds_u31.y[tr_idx].to(device)
            mask_h = ds_u31.obs_mask[tr_idx].to(device)
            noise_h = ds_u31.noise_scale[tr_idx].to(device)
            calib_log = adapt_worm_posterior(
                model,
                stim_hist=stim_h,
                y_hist=y_h,
                mask_hist=mask_h,
                noise_hist=noise_h,
                tier="tier1",
                ttt_mode="auto",
                ttt_steps=ttt_steps,
                ttt_lr=ttt_lr,
                kl_weight=kl_weight,
                adapt_obs_sigma=True,
                pre_vols=pre_vols,
                seed=int(eval_seed) + fi,
            )
            ldr_te = DataLoader(Subset(ds_u31, te_idx.tolist()), batch_size=len(te_idx), shuffle=False)
            dd_te = evaluate_np_ma_double_dissociation(
                model, loader_wt, ldr_te, adjacency, np_adj, ma_adj,
                pre_vols=pre_vols, num_samples=num_samples, eval_seed=eval_seed + fi, device=device,
            )
            folds_out.append({
                "fold": fi,
                "n_train_trials": int(len(tr_idx)),
                "n_test_trials": int(len(te_idx)),
                "calib_log": calib_log,
                "unc31_double_dissociation": dd_te["unc31"],
            })
    finally:
        restore_population_state(model, pop_snap)

    np_deltas = [f["unc31_double_dissociation"]["delta_np_knockout"]["evoked_np_stratum_r2"] for f in folds_out]
    ma_deltas = [f["unc31_double_dissociation"]["delta_ma_knockout"]["evoked_ma_stratum_r2"] for f in folds_out]
    h1_full = [f["unc31_double_dissociation"]["full"]["evoked_hop1_r2"] for f in folds_out]
    return {
        "n_folds": len(folds_out),
        "ttt_steps": int(ttt_steps),
        "cv_summary": {
            "evoked_hop1_r2_mean": float(np.nanmean(h1_full)),
            "evoked_hop1_r2_std": float(np.nanstd(h1_full, ddof=1)) if len(h1_full) > 1 else 0.0,
            "delta_np_r2_mean": float(np.nanmean(np_deltas)),
            "delta_ma_r2_mean": float(np.nanmean(ma_deltas)),
        },
        "folds": folds_out,
    }


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_json(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _strict_json_value(value):
    if isinstance(value, dict):
        return {str(key): _strict_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _strict_json_value(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if torch.is_tensor(value):
        return _strict_json_value(value.detach().cpu().tolist())
    return value


def _trial_partition_descriptor(
    ds: RandiTrialDataset, indices: Sequence[int]
) -> Dict[str, object]:
    ordered = [int(index) for index in indices]
    rec_counts: Dict[int, int] = {}
    identities = []
    for index in ordered:
        meta = ds.meta[index]
        rec_id = int(meta["rec_id"])
        rec_counts[rec_id] = rec_counts.get(rec_id, 0) + 1
        stim = ds.stim_inputs[index].detach().cpu().numpy()
        stim_signature = np.flatnonzero(np.abs(stim).sum(axis=0) > 0).astype(int).tolist()
        identities.append({
            "trial_index": index,
            "rec_id": rec_id,
            "event_idx": int(meta.get("event_idx", -1)),
            "stim_vol": int(meta.get("stim_vol", -1)),
            "stim_neuron_idx": int(meta.get("stim_neuron_idx", -1)),
            "stim_neuron": str(meta.get("stim_neuron", "")),
            "stim_signature": stim_signature,
        })
    return {
        "n_trials": len(ordered),
        "n_recordings": len(rec_counts),
        "rec_ids": sorted(rec_counts),
        "recording_trial_counts": {
            str(rec_id): rec_counts[rec_id] for rec_id in sorted(rec_counts)
        },
        "trial_indices_sha256": _sha256_json(ordered),
        "trial_identity_sha256": _sha256_json(identities),
    }


def _manifest_expected_sha256(manifest: dict, filename: str) -> str:
    files = manifest.get("files")
    if not isinstance(files, dict) or filename not in files:
        raise ValueError(f"phase8a input_manifest.json omits {filename!r}")
    entry = files[filename]
    expected = entry.get("sha256") if isinstance(entry, dict) else entry
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError(f"phase8a input_manifest.json has an invalid SHA256 for {filename!r}")
    return expected.lower()


def validate_unc31_matched_cv_inputs(
    wt_cache: str,
    unc31_cache: str,
    split_file: str,
    split_checkpoint: str,
    phase8a_controls_dir: Optional[str],
    wt_split: dict,
    ds_wt: RandiTrialDataset,
    ds_u31: RandiTrialDataset,
    connectome_file: str,
) -> Dict[str, object]:
    """Fail closed unless inputs match the pinned Phase 8A cohort and control manifest."""
    controls_dir = phase8a_controls_dir or os.path.dirname(os.path.abspath(split_checkpoint))
    manifest_path = os.path.join(controls_dir, "input_manifest.json")
    with open(manifest_path, encoding="utf-8") as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict):
        raise ValueError("phase8a input_manifest.json must contain a JSON object")

    cache_inputs = {
        "wt_cache": (wt_cache, "randi_causal_pre40.npz"),
        "unc31_cache": (unc31_cache, "randi_unc31_causal_pre40.npz"),
    }
    input_hashes: Dict[str, object] = {}
    for label, (path, expected_name) in cache_inputs.items():
        if os.path.basename(path) != expected_name:
            raise ValueError(
                f"matched CV requires the pinned {expected_name} input, got {path!r}"
            )
        actual = _sha256_file(path)
        expected = PHASE8A_ORIGINAL_CACHE_SHA256[expected_name]
        if actual != expected:
            raise ValueError(
                f"{label} SHA256 mismatch: expected {expected}, got {actual}"
            )
        input_hashes[label] = {"path": os.path.abspath(path), "sha256": actual}

    control_files = {
        "split_file": (split_file, "fold_0.json"),
        "split_checkpoint": (split_checkpoint, "unc31_checkpoint.pt"),
    }
    for label, (path, manifest_name) in control_files.items():
        expected = _manifest_expected_sha256(manifest, manifest_name)
        actual = _sha256_file(path)
        if actual.lower() != expected:
            raise ValueError(
                f"{label} SHA256 mismatch with input_manifest.json: "
                f"expected {expected}, got {actual}"
            )
        input_hashes[label] = {
            "path": os.path.abspath(path),
            "sha256": actual,
            "manifest_key": manifest_name,
        }
    input_hashes["input_manifest"] = {
        "path": os.path.abspath(manifest_path),
        "sha256": _sha256_file(manifest_path),
    }
    input_hashes["connectome"] = {
        "path": os.path.abspath(connectome_file),
        "sha256": _sha256_file(connectome_file),
    }

    if not isinstance(wt_split, dict) or set(wt_split) != {"train", "val", "test"}:
        raise ValueError("locked WT Fold-0 split must contain exactly train, val, and test")
    wt_groups = [int(meta["rec_id"]) for meta in ds_wt.meta]
    seen = set()
    rec_membership = {}
    partitions = {}
    for name in ("train", "val", "test"):
        raw_indices = wt_split[name]
        if not isinstance(raw_indices, list) or any(type(i) is not int for i in raw_indices):
            raise ValueError(f"locked WT Fold-0 {name} indices must be integer lists")
        if len(raw_indices) != len(set(raw_indices)):
            raise ValueError(f"locked WT Fold-0 {name} indices contain duplicates")
        if any(i < 0 or i >= len(ds_wt) for i in raw_indices):
            raise ValueError(f"locked WT Fold-0 {name} indices are out of range")
        if seen.intersection(raw_indices):
            raise ValueError("locked WT Fold-0 partitions overlap")
        seen.update(raw_indices)
        partitions[name] = raw_indices
        recs = {wt_groups[i] for i in raw_indices}
        rec_membership[name] = recs
    if seen != set(range(len(ds_wt))):
        raise ValueError("locked WT Fold-0 split does not cover the full WT cache")
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = rec_membership[left] & rec_membership[right]
        if overlap:
            raise ValueError(
                f"locked WT Fold-0 split leaks recordings between {left} and {right}: "
                f"{sorted(overlap)}"
            )
    wt_test_indices = partitions["test"]
    if len(wt_test_indices) != 637:
        raise ValueError(
            f"locked WT Fold-0 test split must contain 637 trials, found {len(wt_test_indices)}"
        )
    actual_u31_recs = sorted({int(meta["rec_id"]) for meta in ds_u31.meta})
    if len(ds_u31) != 527 or actual_u31_recs != list(PHASE8A_UNC31_RECORDING_IDS):
        raise ValueError(
            "unc-31 cohort mismatch: expected the pinned 15 recordings/527 trials "
            f"{list(PHASE8A_UNC31_RECORDING_IDS)}, found "
            f"{len(actual_u31_recs)} recordings/{len(ds_u31)} trials with ids {actual_u31_recs}"
        )
    u31_descriptor = _trial_partition_descriptor(ds_u31, range(len(ds_u31)))
    return {
        "sha256": input_hashes,
        "checkpoint_origin": "controls/unc31_checkpoint.pt from pinned source p7_exp3_prior_equal/fold0/intact_seed42/vae_epoch_15.pt",
        "wt_fold0_test": _trial_partition_descriptor(ds_wt, wt_test_indices),
        "wt_fold0_test_n_trials": len(wt_test_indices),
        "wt_fold0_test_rec_ids": sorted(rec_membership["test"]),
        "unc31_cohort": {
            "n_recordings": len(actual_u31_recs),
            "n_trials": len(ds_u31),
            "rec_ids": actual_u31_recs,
            "recording_trial_counts": u31_descriptor["recording_trial_counts"],
            "trial_indices_sha256": u31_descriptor["trial_indices_sha256"],
            "trial_identity_sha256": u31_descriptor["trial_identity_sha256"],
        },
    }


def _changed_model_state_keys(before: dict, model: vae.VAElegans) -> List[str]:
    after = model.state_dict()
    changed = [
        name for name, value in before.items()
        if name not in after or not torch.equal(value, after[name])
    ]
    changed.extend(sorted(set(after) - set(before)))
    return changed


def _matched_cv_summary(folds: Sequence[dict]) -> Dict[str, object]:
    metric_names = (
        "delta_k_r",
        "delta_k_r2",
        "delta_k_rmse",
        "delta_auc_true_mean",
        "delta_auc_pred_mean",
        "delta_auc_r",
        "delta_auc_mae",
    )
    out: Dict[str, object] = {}
    for state_name in ("zero_shot", "tier1_calibrated"):
        state_summary = {}
        for ablation_name in MATCHED_ABLATIONS:
            ablation_summary = {}
            for stratum in MATCHED_KERNEL_STRATA:
                fold_metrics = [
                    fold[state_name]["wt_minus_mutant_kernel"][ablation_name][stratum]
                    for fold in folds
                ]
                supported = [
                    metrics for metrics in fold_metrics
                    if int(metrics["n_matched_pairs"]) > 0
                ]
                means = {}
                stds = {}
                for metric in metric_names:
                    values = [
                        float(metrics[metric])
                        for metrics in supported
                        if metrics.get(metric) is not None
                        and math.isfinite(float(metrics[metric]))
                    ]
                    means[metric] = float(np.mean(values)) if values else None
                    stds[metric] = (
                        float(np.std(values, ddof=1)) if len(values) > 1
                        else (0.0 if values else None)
                    )
                ablation_summary[stratum] = {
                    "n_folds": len(folds),
                    "n_supported_folds": len(supported),
                    "n_matched_pairs_total": int(sum(
                        int(metrics["n_matched_pairs"]) for metrics in fold_metrics
                    )),
                    "n_points_total": int(sum(
                        int(metrics["n_points"]) for metrics in fold_metrics
                    )),
                    "fold_macro_mean": means,
                    "fold_macro_std": stds,
                }
            state_summary[ablation_name] = ablation_summary
        out[state_name] = state_summary
    return out


def evaluate_unc31_matched_cv(
    model: vae.VAElegans,
    ds_u31: RandiTrialDataset,
    ds_wt: RandiTrialDataset,
    wt_test_indices: Sequence[int],
    adjacency: np.ndarray,
    np_adj: np.ndarray,
    ma_adj: np.ndarray,
    pre_vols: int = 40,
    evoked_window_vols: int = 16,
    num_samples: int = 8,
    ttt_steps: int = 10,
    ttt_lr: float = 0.03,
    kl_weight: float = 1.0,
    eval_seed: int = 42,
    device: torch.device = torch.device("cpu"),
    fold_rec_ids: Optional[Sequence[Sequence[int]]] = None,
    production_claims: bool = False,
) -> Dict[str, object]:
    """Cross-fitted WT-reference comparisons on pinned unc-31 recording folds.

    Set ``production_claims=False`` and provide explicit recording groups to
    exercise the same algorithm on synthetic smoke data without labeling it as
    Phase 8A evidence.
    """
    if production_claims:
        expected_folds = [tuple(group) for group in PHASE8A_UNC31_REC_FOLDS]
        if fold_rec_ids is not None and [tuple(group) for group in fold_rec_ids] != expected_folds:
            raise ValueError("production matched CV requires the three frozen Phase 8A recording folds")
        fold_ids = expected_folds
        if (
            len(ds_u31) != 527
            or int(pre_vols) != 40
            or int(evoked_window_vols) != 16
            or int(ttt_steps) != 10
        ):
            raise ValueError(
                "production matched CV requires 527 trials, pre_vols=40, "
                "a 16-frame evoked window, and 10 calibration steps"
            )
        if len(wt_test_indices) != 637:
            raise ValueError("production matched CV requires the locked WT Fold-0 test set of 637 trials")
    else:
        if fold_rec_ids is None or not fold_rec_ids:
            raise ValueError("synthetic matched CV requires explicit recording fold memberships")
        fold_ids = [tuple(int(rec_id) for rec_id in group) for group in fold_rec_ids]

    groups = np.asarray([int(meta["rec_id"]) for meta in ds_u31.meta], dtype=np.int64)
    actual_rec_ids = set(groups.tolist())
    flattened = [recording_id for group in fold_ids for recording_id in group]
    if any(not group for group in fold_ids):
        raise ValueError("matched CV recording folds must be non-empty")
    if len(flattened) != len(set(flattened)):
        raise ValueError("matched CV recording folds overlap")
    if set(flattened) != actual_rec_ids:
        raise ValueError(
            "matched CV fold memberships do not exactly cover the unc-31 recordings: "
            f"folds={sorted(flattened)}, data={sorted(actual_rec_ids)}"
        )
    if production_claims and (
        len(fold_ids) != 3
        or tuple(sorted(actual_rec_ids)) != PHASE8A_UNC31_RECORDING_IDS
    ):
        raise ValueError("production matched CV must contain all three fixed folds and all 15 recordings")
    if not ds_u31.meta or len(ds_u31.meta) != len(ds_u31):
        raise ValueError("unc-31 trial metadata does not align with dataset rows")
    if not ds_wt.meta or len(ds_wt.meta) != len(ds_wt):
        raise ValueError("WT trial metadata does not align with dataset rows")
    wt_test_idx = [int(index) for index in wt_test_indices]
    if not wt_test_idx or len(wt_test_idx) != len(set(wt_test_idx)):
        raise ValueError("WT Fold-0 test indices must be non-empty and unique")
    if any(index < 0 or index >= len(ds_wt) for index in wt_test_idx):
        raise ValueError("WT Fold-0 test index is outside the WT cache")

    wt_loader = DataLoader(
        Subset(ds_wt, wt_test_idx),
        batch_size=len(wt_test_idx),
        shuffle=False,
    )
    pop_snapshot = snapshot_population_state(model)
    original_requires_grad = {
        name: parameter.requires_grad for name, parameter in model.named_parameters()
    }
    state_param_names = {
        id(parameter): name for name, parameter in model.named_parameters()
    }
    tier1_specs = _get_tier_anchor_specs(
        model, tier="tier1", adapt_obs_sigma=True, ttt_mode="auto"
    )
    tier1_attrs = {name for name, _, _ in tier1_specs}
    required_tier1 = {"gcamp_gain_loc", "gcamp_offset_loc", "obs_sigma_loc"}
    if not required_tier1.issubset(tier1_attrs) or not (
        {"stim_gain_loc", "stim_gain_vec_loc"} & tier1_attrs
    ):
        raise RuntimeError(
            "checkpoint does not expose the expected Tier-1 gain/offset/stim/sigma parameters"
        )
    allowed_tier1_params = {
        state_param_names[id(parameter)]
        for _, parameter, _ in tier1_specs
        if id(parameter) in state_param_names
    }
    if len(allowed_tier1_params) != len(tier1_specs):
        raise RuntimeError("Tier-1 calibration parameters are not all registered model parameters")

    def _restore_base_state() -> None:
        restore_population_state(model, pop_snapshot)
        for name, parameter in model.named_parameters():
            if name in original_requires_grad:
                parameter.requires_grad_(original_requires_grad[name])
        model.eval()

    def _evaluate_ablation_state(
        loader: DataLoader,
        seed: int,
    ) -> Tuple[Dict[str, object], Dict[str, object]]:
        variant_metrics = {}
        variant_arrays = {}
        for variant, (zero_np, zero_ma) in MATCHED_ABLATIONS.items():
            metrics, arrays = _eval_split_knockout_rollout(
                model,
                loader,
                adjacency,
                np_adj,
                ma_adj,
                pre_vols,
                num_samples=num_samples,
                eval_seed=seed,
                zero_np=zero_np,
                zero_ma=zero_ma,
                device=device,
                return_arrays=True,
            )
            variant_metrics[variant] = metrics
            variant_arrays[variant] = arrays
        return variant_metrics, variant_arrays

    def _kernel_contrasts(
        wt_arrays: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        variant_arrays: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    ) -> Dict[str, object]:
        return {
            variant: compute_matched_kernel_difference(
                wt_arrays[0], wt_arrays[1], wt_arrays[2], wt_arrays[3],
                arrays[0], arrays[1], arrays[2], arrays[3],
                adjacency=adjacency,
                np_adjacency=np_adj,
                ma_adjacency=ma_adj,
                pre_vols=pre_vols,
                dt_obs=float(getattr(model.decoder, "dt_obs", 0.5)),
                evoked_window_vols=evoked_window_vols,
                min_trials=2,
                min_common_steps=4,
                require_full_window=True,
            )
            for variant, arrays in variant_arrays.items()
        }

    try:
        _restore_base_state()
        wt_metrics, wt_arrays = _eval_split_knockout_rollout(
            model,
            wt_loader,
            adjacency,
            np_adj,
            ma_adj,
            pre_vols,
            num_samples=num_samples,
            eval_seed=eval_seed,
            device=device,
            return_arrays=True,
        )
        wt_reference = {
            "evaluation_count": 1,
            "evaluation_seed": int(eval_seed),
            "batch_size": len(wt_test_idx),
            "n_batches": 1,
            "heldout_trials": _trial_partition_descriptor(ds_wt, wt_test_idx),
            "metrics": wt_metrics,
            "reused_for_every_fold_state_and_ablation": True,
        }
        folds_out = []
        for fold_index, recording_ids in enumerate(fold_ids):
            heldout_idx = np.flatnonzero(np.isin(groups, np.asarray(recording_ids, dtype=np.int64)))
            train_idx = np.flatnonzero(~np.isin(groups, np.asarray(recording_ids, dtype=np.int64)))
            if not heldout_idx.size or not train_idx.size:
                raise ValueError(f"matched CV fold {fold_index} has an empty train or held-out partition")
            if set(groups[heldout_idx]).intersection(set(groups[train_idx])):
                raise RuntimeError(f"matched CV fold {fold_index} has recording leakage")
            heldout_set = set(heldout_idx.tolist())
            train_set = set(train_idx.tolist())
            if heldout_set.intersection(train_set) or heldout_set.union(train_set) != set(range(len(ds_u31))):
                raise RuntimeError(f"matched CV fold {fold_index} does not partition all unc-31 trial rows")

            loader_heldout = DataLoader(
                Subset(ds_u31, heldout_idx.tolist()),
                batch_size=len(heldout_idx),
                shuffle=False,
            )
            fold_seed = int(eval_seed)
            calibration_seed = int(eval_seed) + fold_index
            _restore_base_state()
            zero_metrics, zero_arrays = _evaluate_ablation_state(loader_heldout, fold_seed)
            zero_contrasts = _kernel_contrasts(wt_arrays, zero_arrays)

            _restore_base_state()
            calibration_before = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
            train_rows = train_idx.tolist()
            calib_log = adapt_worm_posterior(
                model,
                stim_hist=ds_u31.stim_inputs[train_rows].to(device),
                y_hist=ds_u31.y[train_rows].to(device),
                mask_hist=ds_u31.obs_mask[train_rows].to(device),
                noise_hist=ds_u31.noise_scale[train_rows].to(device),
                tier="tier1",
                ttt_mode="auto",
                ttt_steps=ttt_steps,
                ttt_lr=ttt_lr,
                kl_weight=kl_weight,
                adapt_obs_sigma=True,
                pre_vols=pre_vols,
                seed=calibration_seed,
            )
            changed_params = _changed_model_state_keys(calibration_before, model)
            unexpected_changes = sorted(set(changed_params) - allowed_tier1_params)
            changed_requires_grad = sorted(
                name for name, parameter in model.named_parameters()
                if parameter.requires_grad != original_requires_grad.get(name, False)
            )
            if unexpected_changes:
                raise RuntimeError(
                    "Tier-1 calibration changed frozen model parameters: "
                    f"{unexpected_changes}"
                )
            if changed_requires_grad:
                raise RuntimeError(
                    "Tier-1 calibration did not restore parameter trainability: "
                    f"{changed_requires_grad}"
                )
            calibrated_metrics, calibrated_arrays = _evaluate_ablation_state(
                loader_heldout, fold_seed
            )
            calibrated_contrasts = _kernel_contrasts(wt_arrays, calibrated_arrays)

            folds_out.append({
                "fold": int(fold_index),
                "heldout_recordings": list(recording_ids),
                "training_recordings": sorted(set(groups[train_idx].tolist())),
                "heldout_trials": _trial_partition_descriptor(ds_u31, heldout_idx.tolist()),
                "calibration_training_trials": _trial_partition_descriptor(ds_u31, train_rows),
                "calibration_heldout_rows_excluded": True,
                "eval_seed": fold_seed,
                "calibration_seed": calibration_seed,
                "batch_size": int(len(heldout_idx)),
                "n_batches": 1,
                "zero_shot": {
                    "ablation_metrics": zero_metrics,
                    "wt_minus_mutant_kernel": zero_contrasts,
                },
                "tier1_calibrated": {
                    "calibration": {
                        "tier": "tier1",
                        "ttt_mode": "auto",
                        "ttt_steps": int(ttt_steps),
                        "adapt_obs_sigma": True,
                        "parameter_attributes_allowed": sorted(tier1_attrs),
                        "parameter_state_keys_allowed": sorted(allowed_tier1_params),
                        "changed_parameter_state_keys": sorted(changed_params),
                        "all_other_parameters_unchanged": not bool(unexpected_changes),
                        "parameter_trainability_unchanged": not bool(changed_requires_grad),
                        "log": calib_log,
                    },
                    "ablation_metrics": calibrated_metrics,
                    "wt_minus_mutant_kernel": calibrated_contrasts,
                },
            })
            _restore_base_state()
    finally:
        _restore_base_state()

    if production_claims and len(folds_out) != 3:
        raise RuntimeError(f"production matched CV must complete all three folds, got {len(folds_out)}")
    return {
        "claim_scope": "phase8a_production" if production_claims else "synthetic_smoke_only",
        "production_claim": bool(production_claims),
        "n_folds": len(folds_out),
        "ttt_steps": int(ttt_steps),
        "pre_vols": int(pre_vols),
        "num_samples": int(num_samples),
        "evoked_window_vols": int(evoked_window_vols),
        "ablation_conditions": list(MATCHED_ABLATIONS),
        "states": ["zero_shot", "tier1_calibrated"],
        "wt_reference": wt_reference,
        "folds": folds_out,
        "summary": _matched_cv_summary(folds_out),
    }


def _validate_matched_cv_configuration(args) -> None:
    if args.split_checkpoint is None:
        raise ValueError("--unc31-matched-cv requires --split-checkpoint")
    if (
        int(args.calib_folds) != 3
        or int(args.calib_steps) != 10
        or int(args.substeps) != 4
        or int(args.pre_vols) != 40
        or int(args.num_samples) != 8
        or not args.evoked_syn_priors
        or not math.isclose(float(args.tau_np_prior), 1.0)
        or not math.isclose(float(args.tau_ma_prior), 1.0)
        or not math.isclose(float(args.tau_mod_prior_std), 0.5)
    ):
        raise ValueError(
            "production matched CV is locked to 3 folds, 10 Tier-1 steps, substeps=4, "
            "pre_vols=40, num_samples=8, evoked-syn priors, tau_np/tau_ma=1.0, "
            "and tau_mod_prior_std=0.5"
        )


def _validate_split_extrasyn_model(model: vae.VAElegans) -> None:
    synapse = model.decoder.model.synapse
    required = ("extrasyn_np_gain", "extrasyn_ma_gain", "NP_SRC", "MA_SRC")
    missing = [name for name in required if not hasattr(synapse, name)]
    if missing:
        raise RuntimeError(
            f"matched CV checkpoint is not a split NP/MA extrasynaptic model: missing {missing}"
        )
    if len(synapse.NP_SRC) == 0 or len(synapse.MA_SRC) == 0:
        raise RuntimeError("matched CV checkpoint must contain both NP and MA edges")


def _matched_cv_execution_info(device: torch.device) -> Dict[str, object]:
    cuda_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda" and torch.cuda.is_available()
        else None
    )
    return {
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "device": str(device),
        "cuda_device_name": cuda_name,
    }


def _write_strict_json(path: str, payload: dict) -> None:
    safe_payload = _strict_json_value(payload)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(safe_payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run_unc31_matched_cv(
    args,
    ds_wt: RandiTrialDataset,
    ds_u31: RandiTrialDataset,
    wt_split: dict,
    adjacency: np.ndarray,
    np_adj: np.ndarray,
    ma_adj: np.ndarray,
    device: torch.device,
) -> Dict[str, object]:
    _validate_matched_cv_configuration(args)
    if device.type != "cuda" or "t4" not in torch.cuda.get_device_name(device).lower():
        raise RuntimeError("production matched CV must run on the pinned Kaggle NVIDIA T4 image")
    connectome_file = os.path.join(REPO, "data/CElegansNeuronTables.xls")
    input_report = validate_unc31_matched_cv_inputs(
        args.wt_cache,
        args.unc31_cache,
        args.split_file,
        args.split_checkpoint,
        args.phase8a_controls_dir,
        wt_split,
        ds_wt,
        ds_u31,
        connectome_file,
    )
    model = _build_ckpt_model(
        args.split_checkpoint,
        substeps=args.substeps,
        use_prestim=None,
        use_extrasyn=True,
        shuffle_seed=None,
        device=device,
        pre_vols=args.pre_vols,
        evoked_syn_priors=args.evoked_syn_priors,
        tau_np_prior=args.tau_np_prior,
        tau_ma_prior=args.tau_ma_prior,
        tau_mod_prior_std=args.tau_mod_prior_std,
    )
    _validate_split_extrasyn_model(model)
    result = evaluate_unc31_matched_cv(
        model,
        ds_u31,
        ds_wt,
        wt_split["test"],
        adjacency,
        np_adj,
        ma_adj,
        pre_vols=args.pre_vols,
        num_samples=args.num_samples,
        ttt_steps=args.calib_steps,
        device=device,
        fold_rec_ids=PHASE8A_UNC31_REC_FOLDS,
        production_claims=True,
    )
    return {
        "schema_version": 1,
        "protocol": {
            "unc31_recordings": list(PHASE8A_UNC31_RECORDING_IDS),
            "unc31_trials": 527,
            "unc31_fold_recordings": [list(group) for group in PHASE8A_UNC31_REC_FOLDS],
            "wt_reference": "uncalibrated WT Fold-0 full NP+MA checkpoint evaluated once",
            "wt_fold0_test_trials": 637,
            "checkpoint_origin": "phase8a controls input_manifest.json: unc31_checkpoint.pt; pinned source p7_exp3_prior_equal/fold0/intact_seed42/vae_epoch_15.pt",
            "model_configuration": {
                "substeps": 4,
                "pre_vols": 40,
                "num_samples": 8,
                "evoked_syn_priors": True,
                "tau_np_prior": 1.0,
                "tau_ma_prior": 1.0,
                "tau_mod_prior_std": 0.5,
                "ttt_lr": 0.03,
                "kl_weight": 1.0,
                "eval_seed": 42,
            },
            "calibration": {
                "tier": "tier1",
                "ttt_mode": "auto",
                "steps": 10,
                "allowed": ["stim_gain", "gcamp_gain", "gcamp_offset", "obs_sigma"],
                "heldout_recordings_used": False,
            },
            "ablation_conditions": list(MATCHED_ABLATIONS),
            "kernel": {
                "require_full_window": True,
                "evoked_window_vols": 16,
                "observed_pre_baseline": True,
                "unsupported_metrics": None,
                "strata": list(MATCHED_KERNEL_STRATA),
            },
        },
        "inputs": input_report,
        "code_sha256": {
            "eval_unc31_knockout.py": _sha256_file(__file__),
            "kernel_metrics.py": _sha256_file(os.path.join(REPO, "tools/kernel_metrics.py")),
        },
        "execution": _matched_cv_execution_info(device),
        "matched_cv": result,
    }


def _write_matched_cv_result(path: str, result: dict) -> None:
    _write_strict_json(path, result)
    print(f"Saved {path}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--unc31-cache", default="/tmp/randi_unc31_causal.npz")
    p.add_argument("--wt-cache", default="/tmp/randi_causal.npz")
    p.add_argument("--split-file", default=f"{RUNS_BASE}/p15_5f_s1/fold_0.json")
    p.add_argument("--out", default=None)
    p.add_argument("--split-checkpoint", default=None, help="Run NP/MA double dissociation on one split-extrasynaptic checkpoint")
    p.add_argument("--unc31-tier1-calib", action="store_true",
                   help="Also run the historical GroupKFold Tier-1 observation calibration on unc-31")
    p.add_argument(
        "--unc31-matched-cv",
        action="store_true",
        help="Run strict grouped Phase 8A WT-reference versus unc-31 cross-fitted validation",
    )
    p.add_argument(
        "--phase8a-controls-dir",
        default=None,
        help="Directory containing the pinned input_manifest.json (defaults to checkpoint directory)",
    )
    p.add_argument("--calib-folds", default=3, type=int)
    p.add_argument("--calib-steps", default=10, type=int)
    p.add_argument("--substeps", default=4, type=int)
    p.add_argument("--pre-vols", default=10, type=int)
    p.add_argument("--num-samples", default=8, type=int)
    p.add_argument("--evoked-syn-priors", action="store_true")
    p.add_argument("--tau-np-prior", default=4.0, type=float)
    p.add_argument("--tau-ma-prior", default=1.0, type=float)
    p.add_argument("--tau-mod-prior-std", default=0.5, type=float)
    args = p.parse_args()
    if args.out is None:
        default_name = (
            "phase8a_unc31_matched_cv.json"
            if args.unc31_matched_cv
            else "phase4_unc31_knockout_eval.json"
        )
        args.out = os.path.join(REPO, "report/data", default_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_u31 = RandiTrialDataset.load(args.unc31_cache)
    ds_wt = RandiTrialDataset.load(args.wt_cache)
    with open(args.split_file) as fh:
        wt_split = json.load(fh)
    intact = c302.readConnectome(os.path.join(REPO, "data/CElegansNeuronTables.xls"))
    synapse, n_neurons = intact.synapse, intact.neuronSize
    adj = synapse.adjacency_matrix(n_neurons)
    np_adj = synapse.np_adjacency_matrix(n_neurons)
    ma_adj = synapse.ma_adjacency_matrix(n_neurons)
    if args.unc31_matched_cv:
        out = run_unc31_matched_cv(
            args, ds_wt, ds_u31, wt_split, adj, np_adj, ma_adj, device
        )
        _write_matched_cv_result(args.out, out)
        return
    wt_test_idx = [int(i) for i in wt_split["test"]]
    loader_u31 = DataLoader(ds_u31, batch_size=len(ds_u31), shuffle=False)
    loader_wt = DataLoader(Subset(ds_wt, wt_test_idx), batch_size=len(wt_test_idx), shuffle=False)
    extra_adj = intact.synapse.extrasynaptic_adjacency_matrix(intact.neuronSize)

    if args.split_checkpoint is not None:
        model = _build_ckpt_model(
            args.split_checkpoint,
            substeps=args.substeps,
            use_prestim=None,
            use_extrasyn=True,
            shuffle_seed=None,
            device=device,
            pre_vols=args.pre_vols,
            evoked_syn_priors=args.evoked_syn_priors,
            tau_np_prior=args.tau_np_prior,
            tau_ma_prior=args.tau_ma_prior,
            tau_mod_prior_std=args.tau_mod_prior_std,
        )
        dd = evaluate_np_ma_double_dissociation(
            model, loader_wt, loader_u31, adj, np_adj, ma_adj,
            pre_vols=args.pre_vols, num_samples=args.num_samples, device=device,
        )
        out = {
            "checkpoint": args.split_checkpoint,
            "wt_cache": args.wt_cache,
            "unc31_cache": args.unc31_cache,
            "split_file": args.split_file,
            "wt_recording_counts": summarize_dataset_recordings(ds_wt),
            "unc31_recording_counts": summarize_dataset_recordings(ds_u31),
            "substeps": int(args.substeps),
            "pre_vols": int(args.pre_vols),
            "num_samples": int(args.num_samples),
            "double_dissociation": dd,
        }
        if args.unc31_tier1_calib:
            out["unc31_tier1_calib_cv"] = evaluate_unc31_tier1_calib_cv(
                model, ds_u31, loader_wt, adj, np_adj, ma_adj,
                pre_vols=args.pre_vols, n_folds=args.calib_folds,
                ttt_steps=args.calib_steps, num_samples=args.num_samples, device=device,
            )
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)
        print(json.dumps(out, indent=2))
        return

    # A. unc-31 Split-Half Noise Ceiling
    print("=== A. Computing unc-31 split-half noise ceiling ===", flush=True)
    y_u = ds_u31.y.numpy()
    m_u = ds_u31.obs_mask.numpy().astype(bool)
    st_u = ds_u31.stim_inputs.numpy()
    rec_u = np.array([int(m["rec_id"]) for m in ds_u31.meta], dtype=np.int64)
    stim_u = np.array([int(m.get("stim_neuron_idx", -1)) for m in ds_u31.meta], dtype=np.int64)
    yt_ev_u = y_u - _prestim_baseline(y_u, m_u, 10, mode="linear")
    strata_u = _compute_strata_masks(st_u, adj, extra_adj)
    nc_u31 = {
        "n_recordings": int(len(np.unique(rec_u))),
        "n_trials": int(len(ds_u31)),
        "n_unique_stim_neurons": int(len(np.unique(stim_u))),
        "within_recording": _split_half_ceiling(
            yt_ev_u, m_u, strata_u,
            group_keys=[(int(r), int(s)) for r, s in zip(rec_u, stim_u)],
            unit_ids=None, t0=10, t_ev_end=26,
        ),
        "across_recording": _split_half_ceiling(
            yt_ev_u, m_u, strata_u,
            group_keys=[(int(s),) for s in stim_u],
            unit_ids=rec_u, t0=10, t_ev_end=26,
        ),
    }

    # B. Zero-Shot WT -> unc-31 evaluation across Phase 1.5 & Phase 2.5 checkpoints
    print("=== B. Evaluating WT -> unc-31 zero-shot across substeps=[2, 4] ===", flush=True)
    u31_zeroshot: Dict[str, dict] = {}
    for sub in (2, 4):
        sub_res: Dict[str, dict] = {}
        # All 3 intact + 3 shuffle seeds on Phase 1.5 S1
        p15_intact, p15_shuf = [], []
        for s_seed in (42, 43, 44):
            ckpt = f"{RUNS_BASE}/p15_5f_s1/fold0/intact_seed{s_seed}/vae_epoch_45.pt"
            res = _eval_ckpt(ckpt, loader_u31, adj, extra_adj, sub, False, False, None, args.num_samples, device=device)
            p15_intact.append(res)
            print(f"  [sub={sub}] p15_s1 intact_s{s_seed} -> u31: hop1_r2={res.get('evoked_hop1_r2'):.5f} kernel_r={res.get('kernel_hop1_r',0):.4f}", flush=True)
        for sh_idx in (7, 8, 9):
            ep_sh = 40 if sh_idx == 9 else 45
            ckpt = f"{RUNS_BASE}/p15_5f_s1/fold0/shuffle{sh_idx}_seed42/vae_epoch_{ep_sh}.pt"
            res = _eval_ckpt(ckpt, loader_u31, adj, extra_adj, sub, False, False, sh_idx, args.num_samples, device=device)
            p15_shuf.append(res)
            print(f"  [sub={sub}] p15_s1 shuffle{sh_idx} -> u31: hop1_r2={res.get('evoked_hop1_r2'):.5f} kernel_r={res.get('kernel_hop1_r',0):.4f}", flush=True)
        sub_res["p15_f0_s1"] = {
            "intact_runs": p15_intact,
            "shuffle_runs": p15_shuf,
            "gate_evoked_hop1_r2": _gate_summary(
                [r["evoked_hop1_r2"] for r in p15_intact],
                [r["evoked_hop1_r2"] for r in p15_shuf],
            ),
        }

        for tag, rel_in, rel_sh, pre, ex in [
            ("p15_f0_s2", "p15_5f_s2/fold0/intact_seed42/vae_epoch_10.pt", "p15_5f_s2/fold0/shuffle7_seed42/vae_epoch_10.pt", True, False),
            ("p25_f0_s1b", "p25_f0_s1b/fold0/intact_seed42/vae_epoch_10.pt", "p25_f0_s1b/fold0/shuffle7_seed42/vae_epoch_15.pt", False, True),
            ("p25_f0_s2", "p25_f0_s2/fold0/intact_seed42/vae_epoch_10.pt", "p25_f0_s2/fold0/shuffle7_seed42/vae_epoch_10.pt", True, True),
        ]:
            r_in = _eval_ckpt(f"{RUNS_BASE}/{rel_in}", loader_u31, adj, extra_adj, sub, pre, ex, None, args.num_samples, device=device)
            r_sh = _eval_ckpt(f"{RUNS_BASE}/{rel_sh}", loader_u31, adj, extra_adj, sub, pre, ex, 7, args.num_samples, device=device)
            sub_res[tag] = {"intact_seed42": r_in, "shuffle7_seed42": r_sh}
            print(
                f"  [sub={sub}] {tag} -> u31: intact hop1_r2={r_in['evoked_hop1_r2']:.5f} np_only_r2={r_in.get('evoked_np_only_r2', 0):.5f} "
                f"post_inlier_r2={r_in.get('post_inlier_r2', 0):.4f} vs shuf hop1_r2={r_sh['evoked_hop1_r2']:.5f}",
                flush=True,
            )
        u31_zeroshot[f"substeps_{sub}"] = sub_res

    # C. In-silico unc-31 knockout ablation on WT vs unc-31
    print("\n=== C. In-silico unc-31 extrasynaptic knockout (extrasyn_gain -> 0) on WT vs unc-31 ===", flush=True)
    ko_ablation: Dict[str, dict] = {}
    for tag, rel_in, pre in [
        ("p25_f0_s1b", "p25_f0_s1b/fold0/intact_seed42/vae_epoch_10.pt", False),
        ("p25_f0_s2", "p25_f0_s2/fold0/intact_seed42/vae_epoch_10.pt", True),
    ]:
        ckpt = f"{RUNS_BASE}/{rel_in}"
        ko_tag = {}
        for sub in (2, 4):
            wt_full = _eval_ckpt(ckpt, loader_wt, adj, extra_adj, sub, pre, True, None, args.num_samples, knockout_extrasyn=False, device=device)
            wt_zero = _eval_ckpt(ckpt, loader_wt, adj, extra_adj, sub, pre, True, None, args.num_samples, knockout_extrasyn=True, device=device)
            u31_full = _eval_ckpt(ckpt, loader_u31, adj, extra_adj, sub, pre, True, None, args.num_samples, knockout_extrasyn=False, device=device)
            u31_zero = _eval_ckpt(ckpt, loader_u31, adj, extra_adj, sub, pre, True, None, args.num_samples, knockout_extrasyn=True, device=device)

            def _deltas(a: dict, b: dict) -> dict:
                keys = ("evoked_hop1_r2", "evoked_hop2_r", "evoked_np_only_r2", "evoked_np_only_r", "evoked_np_no_hop12_r2", "evoked_np_no_hop12_r", "kernel_hop1_r", "post_inlier_r2")
                return {k: float(a[k] - b[k]) for k in keys if k in a and k in b}

            ko_tag[f"substeps_{sub}"] = {
                "wt_full": wt_full,
                "wt_extrasyn_zero": wt_zero,
                "wt_delta_full_minus_zero": _deltas(wt_full, wt_zero),
                "unc31_full": u31_full,
                "unc31_extrasyn_zero": u31_zero,
                "unc31_delta_full_minus_zero": _deltas(u31_full, u31_zero),
            }
            print(
                f"  [sub={sub}] {tag} Δ(full-zero): WT np_only_r2={ko_tag[f'substeps_{sub}']['wt_delta_full_minus_zero'].get('evoked_np_only_r2',0):+.5f} "
                f"(np_no_h12={ko_tag[f'substeps_{sub}']['wt_delta_full_minus_zero'].get('evoked_np_no_hop12_r2',0):+.5f}) | "
                f"unc-31 np_only_r2={ko_tag[f'substeps_{sub}']['unc31_delta_full_minus_zero'].get('evoked_np_only_r2',0):+.5f} "
                f"(np_no_h12={ko_tag[f'substeps_{sub}']['unc31_delta_full_minus_zero'].get('evoked_np_no_hop12_r2',0):+.5f})",
                flush=True,
            )
        ko_ablation[tag] = ko_tag

    out = {
        "unc31_cache": args.unc31_cache,
        "wt_cache": args.wt_cache,
        "split_file": args.split_file,
        "num_samples": args.num_samples,
        "unc31_noise_ceiling": nc_u31,
        "wt_to_unc31_zeroshot": u31_zeroshot,
        "insilico_knockout_ablation": ko_ablation,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
