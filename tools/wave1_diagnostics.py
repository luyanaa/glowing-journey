#!/usr/bin/env python3
"""Wave 1 diagnostics on archived 5-fold Phase 9C models:
- Exp 1.1: 3-level polarity (L1 E_rev - V_eq[dst], L2 Jacobian at V_eq & V_high, L3 GCaMP AUC) + functional_connectome_pack.npz
- Exp 1.2: 4 Parameter identifiability controls (prior ranking, residual CV & KL, stim-shuffle training, synthetic recovery)
- Exp 1.3: Zero-train dual diagnostics (y_pre quartile stratification + 3-window component latency decomposition)
- Exp 1.4: 5-fold Task-2 causal online filtering (step1_0.5s, step5_2.5s) on H/off & c4_ep8
"""
import argparse
import json
import math
import os
import subprocess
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
from tools.audit_5fold_mechanisms import (
    EDGE_CLASSES,
    INTACT_LABELS,
    NT_CLASS_NAMES,
    _build_intact_edge_class_masks,
    _compute_settled_v_eq,
    _evaluate_paired_modes,
    _extract_posterior_median_sample,
    _load_hoff_or_c4_model,
    _mean_std,
)
from utils import RandiTrialDataset


def _gaussian_kl(mu_q: np.ndarray, sc_q: np.ndarray, mu_p: np.ndarray, sc_p: np.ndarray) -> np.ndarray:
    sq = np.clip(sc_q, 1e-6, None)
    sp = np.clip(sc_p, 1e-6, None)
    return np.log(sp / sq) + (sq ** 2 + (mu_q - mu_p) ** 2) / (2.0 * sp ** 2) - 0.5


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    if a.size < 3 or np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return None
    r = float(spearmanr(a, b).statistic)
    return r if np.isfinite(r) else None


def _compute_hop1_edge_trial_support(
    dataset: RandiTrialDataset, edge_info: Dict[str, Any], adj: np.ndarray
) -> np.ndarray:
    """Count WT trials where each chemical edge (src->dst) has src stimulated and dst observed post-stim."""
    stims = (dataset.stim_inputs.abs().sum(dim=1) > 0).cpu().numpy()  # (M, N)
    obs_post = dataset.obs_mask[:, 40:, :].any(dim=1).cpu().numpy()    # (M, N)
    n_n = stims.shape[1]
    pair_cnt = stims.astype(np.int32).T @ obs_post.astype(np.int32)    # (N, N): [src, dst]
    return pair_cnt[edge_info["wicks_src"], edge_info["wicks_dst"]]


def _compute_step_jacobian(
    model: vae.VAElegans, ps_med: Dict[str, torch.Tensor], v_base_np: np.ndarray, eps: float = 1e-4, dt: float = 1e-3
) -> np.ndarray:
    """Central-difference Jacobian J[post_i, pre_j] = d(Vdot_i)/d(V_j) around v_base_np."""
    step = model.decoder.model
    dev = model.decoder._dev_ref.device
    n_n = int(model.neuron_dim)
    v_b = torch.as_tensor(v_base_np, device=dev, dtype=torch.float32).unsqueeze(0).expand(n_n, n_n)
    eye = torch.eye(n_n, device=dev, dtype=torch.float32) * float(eps)
    v_plus = v_b + eye
    v_minus = v_b - eye
    v_both = torch.cat([v_plus, v_minus], dim=0)  # (2N, N)
    with torch.no_grad(), model.decoder._pyro_context, pyro.poutine.condition(data=ps_med):
        nc = step.Neuron.conductance.build_step_cache(dt=dt)
        sc = step.synapse.build_step_cache(n_n, dev, torch.float32, dt=dt)
        stim_gain_cached = step.stim_gain_vec if getattr(step, "per_neuron_stim_gain", False) else step.stim_gain
        sensory_states: Dict[str, object] = {}
        v_next = step(
            v_both, ExternalInput=None, dt=dt, sensory_states=sensory_states,
            syn_cache=sc, neuron_cache=nc, stim_gain_cached=stim_gain_cached, syn_states=None,
        )
        vdot = (v_next - v_both) / float(dt)
    j_pre_post = ((vdot[:n_n] - vdot[n_n:]) / (2.0 * float(eps))).detach().cpu().numpy().astype(np.float64)
    return j_pre_post.T  # J[i, j] = d(Vdot_i) / d(V_j)


def _compute_predicted_kernel_auc(model: vae.VAElegans, ps_med: Dict[str, torch.Tensor], stim_amp: float = 1.0) -> np.ndarray:
    """Simulate deterministic single-neuron optogenetic perturbation kernels for all N=300 neurons.

    Returns AUC (pre_src, post_dst) over 0-8s post-stim using GCaMP delta F/F0 response.
    """
    dev = model.decoder._dev_ref.device
    n_n = int(model.neuron_dim)
    pre_v = int(getattr(model.decoder, "pre_vols", 40))
    ev_v = 16
    n_t = pre_v + ev_v
    stim = torch.zeros((n_n + 1, n_t, n_n), device=dev, dtype=torch.float32)
    idx = torch.arange(n_n, device=dev)
    stim[idx, pre_v:min(n_t, pre_v + 2), idx] = float(stim_amp)
    ssm = getattr(model.decoder, "latent_ssm", None)
    eps0 = None
    if ssm is not None:
        z_dim = int(getattr(ssm, "total_z_dim", ssm.z_dim))
        eps0 = torch.zeros((n_n + 1, n_t + 1, z_dim), device=dev, dtype=torch.float32)

    with torch.no_grad(), model.decoder._pyro_context, pyro.poutine.condition(data=ps_med):
        out = model.decoder._rollout(
            stim, None, float(model.decoder.dt_obs),
            pre_stim_obs=None, pre_stim_mask=None,
            return_trajectories=False, ssm_eps=eps0,
            _skip_idle_pre=True,
        )[0]
    y_ev = (out[:n_n, pre_v:n_t, :] - out[n_n : n_n + 1, pre_v:n_t, :]).detach().cpu().numpy()
    auc = y_ev.mean(axis=1) * (ev_v * float(model.decoder.dt_obs))
    return auc.astype(np.float32)  # [stim_pre, target_post]


def _extract_priors_and_posteriors(model: vae.VAElegans) -> Dict[str, np.ndarray]:
    g = model.guide
    step = model.decoder.model
    with torch.no_grad():
        _, _, w_loc, w_sc, g_loc, g_sc = g._direct_global_params()
        cond_scale = 2.0 if g.dimensionless else 1.0
        gmax_p_med = (0.015 if g.evoked_syn_priors else 0.01) * cond_scale
        gmax_p_loc = np.full((g.wicks_dim,), math.log(gmax_p_med), dtype=np.float64)
        gmax_p_sc = np.full((g.wicks_dim,), 0.95 if g.evoked_syn_priors else (1.1 if g.wide_amp_priors else 0.85), dtype=np.float64)
        erev_p_loc = step.synapse.wicks.e_rev_loc_buf.detach().cpu().numpy().astype(np.float64)
        erev_p_sc = step.synapse.wicks.e_rev_scale_buf.detach().cpu().numpy().astype(np.float64)
        gsyn_p_loc = np.full((g.gap_dim,), math.log(0.015 * cond_scale), dtype=np.float64)
        gsyn_p_sc = np.full((g.gap_dim,), 0.85, dtype=np.float64)

        erev_q_loc = w_loc[1].detach().cpu().numpy().astype(np.float64)
        erev_q_sc = w_sc[1].detach().cpu().numpy().astype(np.float64)
        gmax_q_loc = w_loc[0].detach().cpu().numpy().astype(np.float64)
        gmax_q_sc = w_sc[0].detach().cpu().numpy().astype(np.float64)
        gsyn_q_loc = g_loc.detach().cpu().numpy().astype(np.float64)
        gsyn_q_sc = g_sc.detach().cpu().numpy().astype(np.float64)
    return {
        "erev_p_loc": erev_p_loc, "erev_p_sc": erev_p_sc,
        "erev_q_loc": erev_q_loc, "erev_q_sc": erev_q_sc,
        "gmax_p_loc": gmax_p_loc, "gmax_p_sc": gmax_p_sc,
        "gmax_q_loc": gmax_q_loc, "gmax_q_sc": gmax_q_sc,
        "gsyn_p_loc": gsyn_p_loc, "gsyn_p_sc": gsyn_p_sc,
        "gsyn_q_loc": gsyn_q_loc, "gsyn_q_sc": gsyn_q_sc,
    }


def _collect_observed_kernel_auc(
    dataset: RandiTrialDataset, te_idx: List[int], edge_info: Dict[str, Any]
) -> Dict[Tuple[int, int], float]:
    """Observed pair-averaged evoked GCaMP AUC (0-8s) over Randi test trials."""
    sub_y = dataset.y[te_idx].numpy()
    sub_m = dataset.obs_mask[te_idx].numpy()
    sub_s = dataset.stim_inputs[te_idx].numpy()
    base = _prestim_baseline(sub_y, sub_m, 40, mode="linear")
    y_ev = sub_y - base
    t0, t1 = 40, min(sub_y.shape[1], 56)
    st_tgt = np.abs(sub_s).sum(axis=1) > 0
    obs_pairs: Dict[Tuple[int, int], List[float]] = {}
    for b in range(sub_y.shape[0]):
        s_nodes = np.flatnonzero(st_tgt[b])
        if s_nodes.size != 1:
            continue
        src = int(s_nodes[0])
        for dst in np.flatnonzero(sub_m[b, t0:t1, :].sum(axis=0) >= 4):
            valid_t = sub_m[b, t0:t1, dst] > 0.5
            auc = float(np.mean(y_ev[b, t0:t1, dst][valid_t]) * (t1 - t0) * 0.5)
            obs_pairs.setdefault((src, int(dst)), []).append(auc)
    return {k: float(np.mean(v)) for k, v in obs_pairs.items()}


def run_exp11_and_12_models(
    confirm_dir: Path,
    archives_dir: Path,
    cache_path: Path,
    out_dir: Path,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run Exp 1.1 (3-level polarity + pack) and Exp 1.2 controls A/B across all 15 intact c4_ep8 models."""
    t0 = time.time()
    dataset = RandiTrialDataset.load(str(cache_path))
    adj, _, _, edge_info = _build_intact_edge_class_masks()
    w_src = edge_info["wicks_src"]
    w_dst = edge_info["wicks_dst"]
    w_cls = edge_info["wicks_nt_class"]
    g_src = edge_info["gap_src"]
    g_dst = edge_info["gap_dst"]
    neuron_names = np.loadtxt(str(REPO / "pumpprobe/pumpprobe/aconnectome_ids.txt"), dtype=str)[:, 1]
    edge_support = _compute_hop1_edge_trial_support(dataset, edge_info, adj)

    v_eq_list, erev_list, gmax_list, gsyn_list = [], [], [], []
    d_erev_list, d_gmax_list, d_gsyn_list = [], [], []
    cont_erev_list, cont_gmax_list, kl_erev_list, kl_gmax_list = [], [], [], []
    j_rest_list, j_high_list, auc_list = [], [], []

    l1_class_rec = {c: [] for c in NT_CLASS_NAMES.values()}
    l1_legacy_rec = {c: [] for c in NT_CLASS_NAMES.values()}
    l2_rest_class_rec = {c: [] for c in NT_CLASS_NAMES.values()}
    l2_high_class_rec = {c: [] for c in NT_CLASS_NAMES.values()}
    l3_auc_class_rec = {c: [] for c in NT_CLASS_NAMES.values()}
    concordance_recs = []
    prior_rho_recs = {"e_rev": [], "log_gmax": [], "log_gsyn": []}
    model_meta = []

    obs_pair_auc_all: Dict[Tuple[int, int], List[float]] = {}
    for fold in range(5):
        f_json = confirm_dir / f"p9c_confirm_f{fold}" / f"p9c_confirm_f{fold}_summary.json"
        split_file = archives_dir / f"fold{fold}" / "training" / f"fold_{fold}.json"
        with f_json.open() as fh:
            fs = json.load(fh)
        with split_file.open() as fh:
            sp = json.load(fh)
        te_idx = [int(i) for i in sp["test"]]
        for k_pair, v_auc in _collect_observed_kernel_auc(dataset, te_idx, edge_info).items():
            obs_pair_auc_all.setdefault(k_pair, []).append(v_auc)

        for label in INTACT_LABELS:
            c4_ckpt = fs["records"][label]["c4_ckpts"]["8"]
            print(f"[Exp1.1/1.2 F{fold} {label}] {c4_ckpt}", flush=True)
            model, _ = _load_hoff_or_c4_model(c4_ckpt, shuffle_seed=None, device=device)
            ps_med = _extract_posterior_median_sample(model)
            v_eq = _compute_settled_v_eq(model, ps_med=ps_med)
            pp = _extract_priors_and_posteriors(model)
            v_rest_pre = model.guide.wicks_V_rest_z.detach().cpu().numpy() * 0.008 + (-0.042)
            # Actual release V_rest posterior mean is neuron_loc[3]
            with torch.no_grad():
                n_loc = model.guide._direct_global_params()[0]
                v_rest_pre = n_loc[3].detach().cpu().numpy().astype(np.float64)

            j_rest = _compute_step_jacobian(model, ps_med, v_eq)
            j_high = _compute_step_jacobian(model, ps_med, v_eq + 0.015)
            pred_auc = _compute_predicted_kernel_auc(model, ps_med)

            erev = np.clip(pp["erev_q_loc"], -0.095, 0.030)
            dv_l1 = erev - v_eq[w_dst]
            dv_legacy = erev - v_rest_pre[w_src]
            j_rest_e = j_rest[w_dst, w_src]
            j_high_e = j_high[w_dst, w_src]
            auc_e = pred_auc[w_src, w_dst]

            for cid, cname in NT_CLASS_NAMES.items():
                sel = w_cls == cid
                l1_class_rec[cname].append(float(np.mean(dv_l1[sel] > 0.0)))
                l1_legacy_rec[cname].append(float(np.mean(dv_legacy[sel] > 0.0)))
                l2_rest_class_rec[cname].append(float(np.mean(j_rest_e[sel] > 0.0)))
                l2_high_class_rec[cname].append(float(np.mean(j_high_e[sel] > 0.0)))
                l3_auc_class_rec[cname].append(float(np.mean(auc_e[sel] > 0.0)))

            l1_pos = dv_l1 > 0.0
            l2r_pos = j_rest_e > 0.0
            l2h_pos = j_high_e > 0.0
            l3_pos = auc_e > 0.0
            concordance_recs.append({
                "l1_vs_l2_rest": float(np.mean(l1_pos == l2r_pos)),
                "l1_vs_l2_high": float(np.mean(l1_pos == l2h_pos)),
                "l1_vs_l3_auc": float(np.mean(l1_pos == l3_pos)),
                "l2_rest_vs_l3_auc": float(np.mean(l2r_pos == l3_pos)),
                "l2_high_vs_l3_auc": float(np.mean(l2h_pos == l3_pos)),
            })

            rho_er = _safe_spearman(pp["erev_q_loc"], pp["erev_p_loc"])
            rho_gm = _safe_spearman(pp["gmax_q_loc"], pp["gmax_p_loc"])
            rho_gs = _safe_spearman(pp["gsyn_q_loc"], pp["gsyn_p_loc"])
            if rho_er is not None:
                prior_rho_recs["e_rev"].append(rho_er)
            if rho_gm is not None:
                prior_rho_recs["log_gmax"].append(rho_gm)
            if rho_gs is not None:
                prior_rho_recs["log_gsyn"].append(rho_gs)

            d_er = pp["erev_q_loc"] - pp["erev_p_loc"]
            d_gm = pp["gmax_q_loc"] - pp["gmax_p_loc"]
            d_gs = pp["gsyn_q_loc"] - pp["gsyn_p_loc"]
            c_er = 1.0 - (pp["erev_q_sc"] / pp["erev_p_sc"]) ** 2
            c_gm = 1.0 - (pp["gmax_q_sc"] / pp["gmax_p_sc"]) ** 2
            k_er = _gaussian_kl(pp["erev_q_loc"], pp["erev_q_sc"], pp["erev_p_loc"], pp["erev_p_sc"])
            k_gm = _gaussian_kl(pp["gmax_q_loc"], pp["gmax_q_sc"], pp["gmax_p_loc"], pp["gmax_p_sc"])

            v_eq_list.append(v_eq)
            erev_list.append(erev)
            gmax_list.append(np.exp(pp["gmax_q_loc"]))
            gsyn_list.append(np.exp(pp["gsyn_q_loc"]))
            d_erev_list.append(d_er)
            d_gmax_list.append(d_gm)
            d_gsyn_list.append(d_gs)
            cont_erev_list.append(c_er)
            cont_gmax_list.append(c_gm)
            kl_erev_list.append(k_er)
            kl_gmax_list.append(k_gm)
            j_rest_list.append(j_rest)
            j_high_list.append(j_high)
            auc_list.append(pred_auc)
            model_meta.append({"fold": fold, "label": label})
            del model

    # Pack export (Exp 1.1)
    pack_path = out_dir / "functional_connectome_pack.npz"
    np.savez_compressed(
        pack_path,
        neuron_names=neuron_names,
        wicks_src=w_src.astype(np.int32),
        wicks_dst=w_dst.astype(np.int32),
        wicks_nt_class=w_cls.astype(np.int32),
        gap_src=g_src.astype(np.int32),
        gap_dst=g_dst.astype(np.int32),
        edge_hop1_support=edge_support.astype(np.int32),
        V_eq_mean=np.mean(v_eq_list, axis=0).astype(np.float32),
        E_rev_mean=np.mean(erev_list, axis=0).astype(np.float32),
        E_rev_std=np.std(erev_list, axis=0).astype(np.float32),
        g_max_mean=np.mean(gmax_list, axis=0).astype(np.float32),
        g_max_std=np.std(gmax_list, axis=0).astype(np.float32),
        gap_g_syn_mean=np.mean(gsyn_list, axis=0).astype(np.float32),
        delta_E_rev_mean=np.mean(d_erev_list, axis=0).astype(np.float32),
        delta_log_g_max_mean=np.mean(d_gmax_list, axis=0).astype(np.float32),
        contraction_E_rev_mean=np.mean(cont_erev_list, axis=0).astype(np.float32),
        contraction_g_max_mean=np.mean(cont_gmax_list, axis=0).astype(np.float32),
        kl_E_rev_mean=np.mean(kl_erev_list, axis=0).astype(np.float32),
        kl_g_max_mean=np.mean(kl_gmax_list, axis=0).astype(np.float32),
        J_rest_mean=np.mean(j_rest_list, axis=0).astype(np.float32),
        J_high_mean=np.mean(j_high_list, axis=0).astype(np.float32),
        predicted_kernel_auc_mean=np.mean(auc_list, axis=0).astype(np.float32),
    )

    # Observed kernel sign concordance on wired edges with observed test support
    pred_auc_mean = np.mean(auc_list, axis=0)
    obs_agree_l1, obs_agree_l3, obs_pairs_n = [], [], 0
    mean_erev = np.mean(erev_list, axis=0)
    mean_veq = np.mean(v_eq_list, axis=0)
    for e_idx, (s, d) in enumerate(zip(w_src.tolist(), w_dst.tolist())):
        if (s, d) in obs_pair_auc_all:
            o_auc = float(np.mean(obs_pair_auc_all[(s, d)]))
            if abs(o_auc) > 0.25:
                obs_pairs_n += 1
                obs_agree_l1.append(float((mean_erev[e_idx] - mean_veq[d] > 0.0) == (o_auc > 0.0)))
                obs_agree_l3.append(float((pred_auc_mean[s, d] > 0.0) == (o_auc > 0.0)))

    exp11 = {
        "n_models": len(model_meta),
        "v_eq_mean_V": _mean_std([float(np.mean(v)) for v in v_eq_list]),
        "v_rest_pre_mean_V": -0.042,
        "pack_file": str(pack_path.name),
        "polarity_by_nt_class": {
            cname: {
                "n_edges": int((w_cls == cid).sum()),
                "L1_biophys_Erev_minus_Veq_dst": _mean_std(l1_class_rec[cname]),
                "legacy_Erev_minus_Vrest_pre_src": _mean_std(l1_legacy_rec[cname]),
                "L2_jacobian_rest_frac_pos": _mean_std(l2_rest_class_rec[cname]),
                "L2_jacobian_high_frac_pos": _mean_std(l2_high_class_rec[cname]),
                "L3_gcamp_kernel_auc_frac_pos": _mean_std(l3_auc_class_rec[cname]),
            }
            for cid, cname in NT_CLASS_NAMES.items()
        },
        "level_concordance": {
            k: _mean_std([r[k] for r in concordance_recs])
            for k in concordance_recs[0]
        },
        "observed_kernel_sign_concordance": {
            "n_wired_edges_abs_auc_gt_0_25": obs_pairs_n,
            "L1_vs_observed_randi": float(np.mean(obs_agree_l1)) if obs_agree_l1 else None,
            "L3_pred_vs_observed_randi": float(np.mean(obs_agree_l3)) if obs_agree_l3 else None,
        },
        "elapsed_s": round(time.time() - t0, 2),
    }

    # Exp 1.2 Controls A & B
    support_bins = {
        "support_0": edge_support == 0,
        "support_1_to_4": (edge_support >= 1) & (edge_support <= 4),
        "support_ge_5": edge_support >= 5,
    }
    n_m = len(model_meta)
    cross_fold_res = {"delta_e_rev": [], "delta_log_gmax": [], "delta_log_gsyn": []}
    strat_cf = {bname: {"delta_e_rev": [], "delta_log_gmax": []} for bname in support_bins}
    for i in range(n_m):
        for j in range(i + 1, n_m):
            if model_meta[i]["fold"] == model_meta[j]["fold"]:
                continue
            cross_fold_res["delta_e_rev"].append(spearmanr(d_erev_list[i], d_erev_list[j]).statistic)
            cross_fold_res["delta_log_gmax"].append(spearmanr(d_gmax_list[i], d_gmax_list[j]).statistic)
            if d_gsyn_list[i].size > 2:
                cross_fold_res["delta_log_gsyn"].append(spearmanr(d_gsyn_list[i], d_gsyn_list[j]).statistic)
            for bname, bmask in support_bins.items():
                if int(bmask.sum()) >= 5:
                    strat_cf[bname]["delta_e_rev"].append(_safe_spearman(d_erev_list[i][bmask], d_erev_list[j][bmask]))
                    strat_cf[bname]["delta_log_gmax"].append(_safe_spearman(d_gmax_list[i][bmask], d_gmax_list[j][bmask]))

    cont_er_arr = np.mean(cont_erev_list, axis=0)
    cont_gm_arr = np.mean(cont_gmax_list, axis=0)
    kl_er_arr = np.mean(kl_erev_list, axis=0)
    kl_gm_arr = np.mean(kl_gmax_list, axis=0)

    exp12_ab = {
        "control_A_prior_only_ranking": {k: _mean_std(v) for k, v in prior_rho_recs.items()},
        "control_B_posterior_residual_cross_fold": {
            "delta_e_rev": _mean_std([float(x) for x in cross_fold_res["delta_e_rev"]]),
            "delta_log_gmax": _mean_std([float(x) for x in cross_fold_res["delta_log_gmax"]]),
            "delta_log_gsyn": _mean_std([float(x) for x in cross_fold_res["delta_log_gsyn"]]),
            "contraction_e_rev_overall": float(np.mean(cont_er_arr)),
            "contraction_log_gmax_overall": float(np.mean(cont_gm_arr)),
            "kl_e_rev_overall": float(np.mean(kl_er_arr)),
            "kl_log_gmax_overall": float(np.mean(kl_gm_arr)),
            "by_1hop_trial_support": {
                bname: {
                    "n_edges": int(bmask.sum()),
                    "cross_fold_spearman_delta_e_rev": _mean_std([x for x in strat_cf[bname]["delta_e_rev"] if x is not None]),
                    "cross_fold_spearman_delta_log_gmax": _mean_std([x for x in strat_cf[bname]["delta_log_gmax"] if x is not None]),
                    "mean_contraction_e_rev": float(np.mean(cont_er_arr[bmask])) if np.any(bmask) else None,
                    "mean_contraction_log_gmax": float(np.mean(cont_gm_arr[bmask])) if np.any(bmask) else None,
                    "mean_kl_e_rev": float(np.mean(kl_er_arr[bmask])) if np.any(bmask) else None,
                    "mean_kl_log_gmax": float(np.mean(kl_gm_arr[bmask])) if np.any(bmask) else None,
                }
                for bname, bmask in support_bins.items()
            },
        },
        "_real_d_erev_list": d_erev_list,
        "_real_d_gmax_list": d_gmax_list,
    }
    return exp11, exp12_ab


def _run_3stage_fold0(
    work_dir: Path,
    cache_path: Path,
    split_file: Path,
    extra_stage1_flags: Optional[List[str]] = None,
    extra_stage2_flags: Optional[List[str]] = None,
    extra_stage3_flags: Optional[List[str]] = None,
    seed: int = 42,
    shuffle_seed: Optional[int] = None,
) -> Path:
    """Run canonical 3-stage Phase 9C recipe (Stage1 20ep -> Stage2 H/off 15ep val-sel -> Stage2b c4 8ep)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    s1_dir = work_dir / "stage1"
    s2_dir = work_dir / "stage2_hoff"
    s3_dir = work_dir / "stage2b_c4"
    s3_ckpt = s3_dir / "vae_epoch_8.pt"
    if s3_ckpt.is_file():
        return s3_ckpt

    ds_meta = RandiTrialDataset.load(str(cache_path))
    prov = getattr(ds_meta, "provenance", {}) or {}
    eff_pre = int(prov.get("pre_vols", 40))
    eff_post = int(prov.get("post_vols", int(ds_meta.y.shape[1]) - eff_pre))
    eff_strain = str(prov.get("strain", "WT"))
    eff_norm = str(prov.get("norm_mode", "zscore"))
    del ds_meta

    common = [
        "--source", "randi", "--dataset-cache", str(cache_path), "--split-file", str(split_file),
        "--strain", eff_strain, "--norm-mode", eff_norm,
        "--pre-vols", str(eff_pre), "--post-vols", str(eff_post), "--substeps", "4",
        "--causal-preprocess", "--dimensionless-physiology", "--heterogeneous-leak-gauge",
        "--direct-global-guide", "--wide-amp-priors", "--evoked-syn-priors", "--split-extrasynaptic",
        "--syn-filter", "--stim-actuator", "--per-neuron-kinetics", "--per-neuron-stim-gain",
        "--hop1-loss-weight", "1.7", "--stim-loss-weight", "2.5",
        "--kernel-loss-weight", "0.5", "--dynamics-loss-weight", "0.25",
        "--evoked-window-vols", "16", "--evoked-baseline-mode", "linear",
        "--seed", str(seed), "--val-num-samples", "4", "--skip-test-eval",
    ]
    if shuffle_seed is not None:
        common += ["--shuffle-connectome", str(shuffle_seed), "--shuffle-disjoint"]

    s1_ckpt = s1_dir / "vae_epoch_20.pt"
    if not s1_ckpt.is_file():
        s1_dir.mkdir(parents=True, exist_ok=True)
        cmd1 = [
            sys.executable, "-u", str(REPO / "pyro_svi_vae.py"), "20", "5",
            *common, "--batch-size", "64", "--lr", "0.005",
            "--snapshot-dir", str(s1_dir), *(extra_stage1_flags or []),
        ]
        subprocess.run(cmd1, cwd=str(REPO), check=True)

    # Select best val H/off checkpoint from epochs 5, 10, 15
    s2_ckpt_best = s2_dir / "best_val_hoff.txt"
    if not s2_ckpt_best.is_file():
        s2_dir.mkdir(parents=True, exist_ok=True)
        cmd2 = [
            sys.executable, "-u", str(REPO / "pyro_svi_vae.py"), "15", "5",
            *common, "--batch-size", "32", "--init-from", str(s1_ckpt), "--freeze-non-prestim",
            "--latent-ssm", "--latent-ssm-dim", "16", "--ssm-encoder", "gru",
            "--ssm-split-latent", "--ssm-artifact-dim", "8", "--ssm-variational-traj",
            "--ssm-smoother", "--ssm-state-observer", "--no-ssm-prestim-physics",
            "--ssm-min-decay", "0.90", "--worm-latent-dim", "8",
            "--rollout-loss-weight", "0.35", "--overshoot-loss-weight", "0.25",
            "--lr", "0.004",
            "--snapshot-dir", str(s2_dir), *(extra_stage2_flags or []),
        ]
        subprocess.run(cmd2, cwd=str(REPO), check=True)
        best_ep, best_score = 15, -1e9
        for ep in (5, 10, 15):
            mp = s2_dir / f"metrics_epoch_{ep}.json"
            if mp.is_file():
                m = json.loads(mp.read_text()).get("val", {})
                sc = float(m.get("evoked_hop1_r2", -1e9))
                if sc > best_score:
                    best_score = sc
                    best_ep = ep
        s2_ckpt_best.write_text(str(s2_dir / f"vae_epoch_{best_ep}.pt"))
    hoff_ckpt = Path(s2_ckpt_best.read_text().strip())

    if not s3_ckpt.is_file():
        s3_dir.mkdir(parents=True, exist_ok=True)
        cmd3 = [
            sys.executable, "-u", str(REPO / "pyro_svi_vae.py"), "8", "4",
            *common, "--batch-size", "32", "--init-from", str(hoff_ckpt),
            "--latent-ssm", "--latent-ssm-dim", "16", "--ssm-encoder", "gru",
            "--ssm-split-latent", "--ssm-artifact-dim", "8", "--ssm-variational-traj",
            "--ssm-smoother", "--ssm-state-observer", "--no-ssm-prestim-physics",
            "--ssm-min-decay", "0.90", "--worm-latent-dim", "8",
            "--rollout-loss-weight", "0.35", "--overshoot-loss-weight", "0.25",
            "--connectome-lr-scale", "0.1", "--lr", "0.002",
            "--snapshot-dir", str(s3_dir), *(extra_stage3_flags or []),
        ]
        subprocess.run(cmd3, cwd=str(REPO), check=True)
    return s3_ckpt


def run_exp12_controls_cd(
    confirm_dir: Path,
    archives_dir: Path,
    cache_path: Path,
    out_dir: Path,
    work_root: Path,
    real_d_erev_list: List[np.ndarray],
    real_d_gmax_list: List[np.ndarray],
    device: torch.device,
) -> Dict[str, Any]:
    """Exp 1.2 Control C (stimulus-label shuffle) and Control D (synthetic parameter recovery on Fold 0)."""
    split0 = archives_dir / "fold0" / "training" / "fold_0.json"
    dataset = RandiTrialDataset.load(str(cache_path))
    adj, np_adj, ma_adj, edge_info = _build_intact_edge_class_masks()
    edge_support = _compute_hop1_edge_trial_support(dataset, edge_info, adj)
    support_bins = {
        "support_0": edge_support == 0,
        "support_1_to_4": (edge_support >= 1) & (edge_support <= 4),
        "support_ge_5": edge_support >= 5,
    }
    sp0 = json.loads(split0.read_text())
    te_idx = [int(i) for i in sp0["test"]]
    te_loader = DataLoader(Subset(dataset, te_idx), batch_size=256, shuffle=False)

    # Control C: full 3-stage with --shuffle-stim-labels
    ctrl_c_dir = work_root / "ctrl_c_stim_shuffle"
    ctrl_c_ckpt = _run_3stage_fold0(
        ctrl_c_dir, cache_path, split0,
        extra_stage1_flags=["--shuffle-stim-labels"],
        extra_stage2_flags=["--shuffle-stim-labels"],
        extra_stage3_flags=["--shuffle-stim-labels"],
        seed=42,
    )
    m_c, _ = _load_hoff_or_c4_model(str(ctrl_c_ckpt), shuffle_seed=None, device=device)
    pp_c = _extract_priors_and_posteriors(m_c)
    d_er_c = pp_c["erev_q_loc"] - pp_c["erev_p_loc"]
    d_gm_c = pp_c["gmax_q_loc"] - pp_c["gmax_p_loc"]
    eval_c = evaluate_predictions(
        m_c, te_loader, device, guide=m_c.guide, num_samples=16, pre_vols=40,
        adjacency=adj, np_adjacency=np_adj, ma_adjacency=ma_adj, observed_kernels=True,
    )
    rho_er_real = [_safe_spearman(d_er_c, r) for r in real_d_erev_list]
    rho_gm_real = [_safe_spearman(d_gm_c, r) for r in real_d_gmax_list]
    del m_c

    # Control D: Synthetic recovery (generate synthetic dataset matching Fold-0 masks/stims)
    f0_json = json.loads((confirm_dir / "p9c_confirm_f0" / "p9c_confirm_f0_summary.json").read_text())
    f0_c4_ckpt = f0_json["records"]["seed42_intact"]["c4_ckpts"]["8"]
    gt_model, _ = _load_hoff_or_c4_model(f0_c4_ckpt, shuffle_seed=None, device=device)
    ps_true = _extract_posterior_median_sample(gt_model)
    pp_gt = _extract_priors_and_posteriors(gt_model)
    rng = np.random.default_rng(2026)
    er_jitter = np.clip(rng.normal(0.0, 0.015, size=pp_gt["erev_p_loc"].shape), -0.035, 0.035)
    gm_jitter = np.clip(rng.normal(0.0, 0.30, size=pp_gt["gmax_p_loc"].shape), -0.7, 0.7)
    gs_jitter = np.clip(rng.normal(0.0, 0.25, size=pp_gt["gsyn_p_loc"].shape), -0.6, 0.6)
    er_true = np.clip(pp_gt["erev_q_loc"] + er_jitter, -0.090, 0.025)
    gm_true = np.exp(pp_gt["gmax_q_loc"] + gm_jitter)
    gs_true = np.exp(pp_gt["gsyn_q_loc"] + gs_jitter)
    d_er_true = er_true - pp_gt["erev_p_loc"]
    d_gm_true = np.log(gm_true) - pp_gt["gmax_p_loc"]
    d_gs_true = np.log(gs_true) - pp_gt["gsyn_p_loc"]
    ps_true["decoder.model.synapse.wicks.E_rev"] = torch.as_tensor(er_true, device=device, dtype=torch.float32)
    ps_true["decoder.model.synapse.wicks.g_max"] = torch.as_tensor(gm_true, device=device, dtype=torch.float32)
    ps_true["decoder.model.synapse.general.g_syn"] = torch.as_tensor(gs_true, device=device, dtype=torch.float32)

    # Simulate purely biophysical synthetic trajectories across all Fold-0 masks/stims (bypassing SSM residual)
    sim_ys = []
    n_tot = len(dataset)
    gt_model.decoder.latent_ssm = None
    with torch.no_grad(), gt_model.decoder._pyro_context, pyro.poutine.condition(data=ps_true):
        for b0 in range(0, n_tot, 128):
            st_b = dataset.stim_inputs[b0 : b0 + 128].to(device)
            y_b = gt_model.decoder._rollout(
                st_b, None, float(gt_model.decoder.dt_obs),
                pre_stim_obs=None, pre_stim_mask=None,
                return_trajectories=False, _skip_idle_pre=True,
            )[0]
            sim_ys.append(y_b.cpu())
    y_clean = torch.cat(sim_ys, dim=0)
    if (not torch.isfinite(y_clean).all()) or float(y_clean.abs().max()) > 50.0:
        raise RuntimeError(
            f"Unstable synthetic rollout in Control D: finite={bool(torch.isfinite(y_clean).all())}, max={float(y_clean.abs().max())}"
        )
    v_eq_gt = _compute_settled_v_eq(gt_model, ps_med=ps_true)
    true_sign = (er_true - v_eq_gt[edge_info["wicks_dst"]]) > 0.0
    del gt_model

    synth_results = {}
    for noise_mode, sig_mul in (("noiseless", 0.02), ("randi_noise", 1.0)):
        syn_cache = work_root / f"synth_{noise_mode}.npz"
        syn_s1 = work_root / f"ctrl_d_{noise_mode}_s1"
        syn_ckpt = syn_s1 / "vae_epoch_20.pt"
        if not syn_cache.is_file():
            torch.manual_seed(2026 + (0 if noise_mode == "noiseless" else 1))
            g_noise = torch.randn_like(y_clean)
            if noise_mode == "noiseless":
                y_obs = y_clean + 0.02 * g_noise
            else:
                sc_b = torch.sqrt((0.15 * 0.5) ** 2 + dataset.noise_scale.unsqueeze(1) ** 2)
                y_obs = y_clean + sc_b * g_noise
            syn_ds = RandiTrialDataset(
                dataset.stim_inputs.clone(), y_obs, dataset.obs_mask.clone(),
                dataset.noise_scale.clone(), dataset.dts.clone(), dataset.meta, provenance=dataset.provenance,
            )
            syn_ds.save(str(syn_cache))
        if not syn_ckpt.is_file():
            syn_s1.mkdir(parents=True, exist_ok=True)
            prov = getattr(dataset, "provenance", {}) or {}
            eff_post_s = int(prov.get("post_vols", int(dataset.y.shape[1]) - 40))
            eff_strain_s = str(prov.get("strain", "WT"))
            eff_norm_s = str(prov.get("norm_mode", "zscore"))
            cmd = [
                sys.executable, "-u", str(REPO / "pyro_svi_vae.py"), "20", "20",
                "--source", "randi", "--dataset-cache", str(syn_cache), "--split-file", str(split0),
                "--strain", eff_strain_s, "--norm-mode", eff_norm_s,
                "--pre-vols", "40", "--post-vols", str(eff_post_s), "--batch-size", "64", "--substeps", "4",
                "--causal-preprocess", "--dimensionless-physiology", "--heterogeneous-leak-gauge",
                "--direct-global-guide", "--wide-amp-priors", "--evoked-syn-priors", "--split-extrasynaptic",
                "--syn-filter", "--stim-actuator", "--per-neuron-kinetics", "--per-neuron-stim-gain",
                "--hop1-loss-weight", "1.7", "--stim-loss-weight", "2.5",
                "--kernel-loss-weight", "0.5", "--dynamics-loss-weight", "0.25",
                "--evoked-window-vols", "16", "--evoked-baseline-mode", "linear",
                "--seed", "42", "--val-num-samples", "2", "--skip-test-eval",
                "--lr", "0.005", "--snapshot-dir", str(syn_s1),
            ]
            subprocess.run(cmd, cwd=str(REPO), check=True)
        rec_m, _ = _load_hoff_or_c4_model(str(syn_ckpt), shuffle_seed=None, device=device)
        pp_rec = _extract_priors_and_posteriors(rec_m)
        v_eq_rec = _compute_settled_v_eq(rec_m)
        d_er_hat = pp_rec["erev_q_loc"] - pp_rec["erev_p_loc"]
        d_gm_hat = pp_rec["gmax_q_loc"] - pp_rec["gmax_p_loc"]
        d_gs_hat = pp_rec["gsyn_q_loc"] - pp_rec["gsyn_p_loc"]
        hat_sign = (np.clip(pp_rec["erev_q_loc"], -0.095, 0.030) - v_eq_rec[edge_info["wicks_dst"]]) > 0.0
        rec_info = {
            "rho_delta_e_rev_all": _safe_spearman(d_er_hat, d_er_true),
            "rho_delta_log_gmax_all": _safe_spearman(d_gm_hat, d_gm_true),
            "rho_delta_log_gsyn_all": _safe_spearman(d_gs_hat, d_gs_true),
            "polarity_sign_acc_all": float(np.mean(hat_sign == true_sign)),
            "by_1hop_trial_support": {
                bname: {
                    "n_edges": int(bmask.sum()),
                    "rho_delta_e_rev": _safe_spearman(d_er_hat[bmask], d_er_true[bmask]),
                    "rho_delta_log_gmax": _safe_spearman(d_gm_hat[bmask], d_gm_true[bmask]),
                    "polarity_sign_acc": float(np.mean(hat_sign[bmask] == true_sign[bmask])),
                }
                for bname, bmask in support_bins.items()
            },
        }
        synth_results[noise_mode] = rec_info
        del rec_m

    return {
        "control_C_stim_label_shuffle": {
            "fold0_test_metrics": {k: eval_c.get(k) for k in ("evoked_hop1_r2", "evoked_hop1_r", "kernel_hop1_observed_r2", "evoked_stim_r2", "post_inlier_r2")},
            "spearman_delta_erev_vs_15_real": _mean_std([x for x in rho_er_real if x is not None]),
            "spearman_delta_log_gmax_vs_15_real": _mean_std([x for x in rho_gm_real if x is not None]),
        },
        "control_D_synthetic_recovery": synth_results,
    }


def _compute_window_latency(
    y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray, stim: np.ndarray,
    pair_mask_fn, adj: np.ndarray, pre_vols: int = 40, win_vols: int = 16, dt_obs: float = 0.5,
) -> Dict[str, Any]:
    """Compute peak_latency_mae_s, signed_peak_lag_s, and xcorr_lag_s on pair-averaged evoked curves."""
    t0, t1 = pre_vols, min(y_true.shape[1], pre_vols + win_vols)
    base = _prestim_baseline(y_true, mask, pre_vols, mode="mean")
    yt_ev = y_true - base
    st_tgt = np.abs(stim).sum(axis=1) > 0
    hop1_all = (st_tgt.astype(np.float32) @ adj > 0) & (~st_tgt)

    sigs: Dict[Tuple[int, ...], List[int]] = {}
    for b in range(stim.shape[0]):
        s = tuple(np.flatnonzero(st_tgt[b]).tolist())
        if s:
            sigs.setdefault(s, []).append(b)

    maes, lags, xcorrs = [], [], []
    max_lag_idx = min(10, win_vols // 2)
    for s_tup, grp in sigs.items():
        if not grp:
            continue
        neu_sel = pair_mask_fn(np.asarray(s_tup, dtype=np.int64), st_tgt[grp[0]], hop1_all[grp[0]])
        if not np.any(neu_sel):
            continue
        m_g = mask[grp, t0:t1, :][:, :, neu_sel]
        ok_n = np.all(m_g.sum(axis=0) >= 1, axis=0)
        if not np.any(ok_n):
            continue
        cnt = np.maximum(m_g[:, :, ok_n].sum(axis=0), 1)
        kt = (yt_ev[grp, t0:t1, :][:, :, neu_sel][:, :, ok_n] * m_g[:, :, ok_n]).sum(axis=0) / cnt
        kp = (y_pred[grp, t0:t1, :][:, :, neu_sel][:, :, ok_n] * m_g[:, :, ok_n]).sum(axis=0) / cnt
        for col in range(kt.shape[1]):
            c_t, c_p = kt[:, col], kp[:, col]
            if np.max(np.abs(c_t)) < 0.05 or np.std(c_p) < 1e-6:
                continue
            it = int(np.argmax(np.abs(c_t)))
            ip = int(np.argmax(np.abs(c_p)))
            maes.append(abs(ip - it) * dt_obs)
            lags.append((ip - it) * dt_obs)
            # Xcorr lag (>0 means pred peaks later than true)
            best_lag, best_cc = 0, -1e9
            for lag in range(-max_lag_idx, max_lag_idx + 1):
                if lag == 0:
                    a, b = c_t, c_p
                elif lag > 0:
                    a, b = c_t[:-lag], c_p[lag:]
                else:
                    a, b = c_t[-lag:], c_p[:lag]
                if a.size >= 4:
                    cc = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
                    if cc > best_cc:
                        best_cc = cc
                        best_lag = lag
            xcorrs.append(best_lag * dt_obs)
    return {
        "n_curves": int(len(maes)),
        "peak_latency_mae_s": float(np.mean(maes)) if maes else None,
        "signed_peak_lag_s": float(np.mean(lags)) if lags else None,
        "xcorr_lag_s": float(np.mean(xcorrs)) if xcorrs else None,
    }


def run_exp13_dual_diagnostics(
    confirm_dir: Path,
    archives_dir: Path,
    cache_path: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Exp 1.3: (a) y_pre quartile stratification & (b) 3-window latency decomposition across 15 c4_ep8 models."""
    dataset = RandiTrialDataset.load(str(cache_path))
    adj, np_adj, ma_adj, edge_info = _build_intact_edge_class_masks()
    adj2 = ((adj @ adj) > 0) & (~adj.astype(bool))
    np.fill_diagonal(adj2, False)
    class_adjs = edge_info["class_adjs"]
    gap_adj = edge_info["gap_adj"]
    chem_any = class_adjs[0] | class_adjs[1] | class_adjs[2] | class_adjs[3]

    q_records: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        c: {f"Q{q}": [] for q in range(1, 5)}
        for c in ("ACh_only", "GABA_only", "Glu_only", "Gap_only", "Chem_plus_Gap")
    }
    win_names = {"0_4s": 8, "0_8s": 16, "0_16s": 32}
    comp_names = ("Direct_Stim", "Gap_only_1hop", "ACh_only_1hop", "Glu_only_1hop", "GABA_only_1hop", "Wired_2hop")
    lat_records: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        w: {c: [] for c in comp_names} for w in win_names
    }

    for fold in range(5):
        fs = json.loads((confirm_dir / f"p9c_confirm_f{fold}" / f"p9c_confirm_f{fold}_summary.json").read_text())
        sp = json.loads((archives_dir / f"fold{fold}" / "training" / f"fold_{fold}.json").read_text())
        te_idx = [int(i) for i in sp["test"]]
        loader = DataLoader(Subset(dataset, te_idx), batch_size=256, shuffle=False)

        for label in INTACT_LABELS:
            c4_ckpt = fs["records"][label]["c4_ckpts"]["8"]
            print(f"[Exp1.3 F{fold} {label}] {c4_ckpt}", flush=True)
            model, _ = _load_hoff_or_c4_model(c4_ckpt, shuffle_seed=None, device=device)
            _, arrs = _evaluate_paired_modes(
                model, loader, device, modes=["full"], adj=adj, np_adj=np_adj, ma_adj=ma_adj,
                pre_vols=40, num_samples=16, eval_seed=42, return_arrays_for_mode="full",
            )
            del model
            yt, yp_ev, m, st = arrs
            base_pre = _prestim_baseline(yt, m, 40, mode="mean")
            ypre_trial = base_pre[:, 0, :]  # (B, N)
            yt_ev = yt - base_pre
            st_tgt = np.abs(st).sum(axis=1) > 0  # (B, N)
            t0, t1 = 40, min(yt.shape[1], 56)

            def _bn(a_mat: np.ndarray) -> np.ndarray:
                return (st_tgt.astype(np.float32) @ a_mat.astype(np.float32)) > 0

            h_ach = _bn(class_adjs[0]) & (~_bn(class_adjs[1] | class_adjs[2] | class_adjs[3] | gap_adj)) & (~st_tgt)
            h_glu = _bn(class_adjs[1]) & (~_bn(class_adjs[0] | class_adjs[2] | class_adjs[3] | gap_adj)) & (~st_tgt)
            h_gaba = _bn(class_adjs[2]) & (~_bn(class_adjs[0] | class_adjs[1] | class_adjs[3] | gap_adj)) & (~st_tgt)
            h_gap = _bn(gap_adj) & (~_bn(chem_any)) & (~st_tgt)
            h_both = _bn(chem_any) & _bn(gap_adj) & (~st_tgt)
            cls_map = {"ACh_only": h_ach, "GABA_only": h_gaba, "Glu_only": h_glu, "Gap_only": h_gap, "Chem_plus_Gap": h_both}

            # (a) y_pre quartile stratification
            valid_post = m[:, t0:t1, :].any(axis=1)
            for cname, hmask in cls_map.items():
                sel_bn = hmask & valid_post
                if sel_bn.sum() < 16:
                    continue
                vals_ypre = ypre_trial[sel_bn]
                qs = np.quantile(vals_ypre, [0.0, 0.25, 0.50, 0.75, 1.0])
                for qi in range(4):
                    if qi < 3:
                        q_bn = sel_bn & (ypre_trial >= qs[qi]) & (ypre_trial < qs[qi + 1])
                    else:
                        q_bn = sel_bn & (ypre_trial >= qs[qi]) & (ypre_trial <= qs[qi + 1])
                    m_q = m[:, t0:t1, :] & q_bn[:, None, :]
                    if m_q.sum() < 10:
                        continue
                    yt_s, yp_s = yt_ev[:, t0:t1, :][m_q], yp_ev[:, t0:t1, :][m_q]
                    strong = np.abs(yt_s) > 0.05
                    q_records[cname][f"Q{qi+1}"].append({
                        "n_obs": int(m_q.sum()),
                        "ypre_mean": float(ypre_trial[q_bn].mean()),
                        "evoked_r2": float(r2_score(yt_s, yp_s)) if yt_s.size >= 2 else None,
                        "evoked_r": _safe_pearson_r(yt_s, yp_s),
                        "sign_acc": float(np.mean(np.sign(yt_s[strong]) == np.sign(yp_s[strong]))) if np.any(strong) else None,
                        "mean_true": float(np.mean(yt_s)),
                        "mean_pred": float(np.mean(yp_s)),
                    })

            # (b) Component latency decomposition
            def _mk_fn(kind: str):
                def _fn(s_idx: np.ndarray, st1: np.ndarray, h1: np.ndarray) -> np.ndarray:
                    if kind == "Direct_Stim":
                        return st1
                    if kind == "Gap_only_1hop":
                        return (gap_adj[s_idx].any(axis=0)) & (~chem_any[s_idx].any(axis=0)) & (~st1)
                    if kind == "ACh_only_1hop":
                        return (class_adjs[0][s_idx].any(axis=0)) & (~(class_adjs[1] | class_adjs[2] | class_adjs[3] | gap_adj)[s_idx].any(axis=0)) & (~st1)
                    if kind == "Glu_only_1hop":
                        return (class_adjs[1][s_idx].any(axis=0)) & (~(class_adjs[0] | class_adjs[2] | class_adjs[3] | gap_adj)[s_idx].any(axis=0)) & (~st1)
                    if kind == "GABA_only_1hop":
                        return (class_adjs[2][s_idx].any(axis=0)) & (~(class_adjs[0] | class_adjs[1] | class_adjs[3] | gap_adj)[s_idx].any(axis=0)) & (~st1)
                    return (adj2[s_idx].any(axis=0)) & (~h1) & (~st1)
                return _fn

            for wname, wv in win_names.items():
                for cname in comp_names:
                    lat_records[wname][cname].append(
                        _compute_window_latency(yt, yp_ev, m, st, _mk_fn(cname), adj, pre_vols=40, win_vols=wv, dt_obs=0.5)
                    )

    ypre_summary = {
        cname: {
            f"Q{qi}": {
                k: _mean_std([r[k] for r in q_records[cname][f"Q{qi}"] if r[k] is not None])
                for k in ("n_obs", "ypre_mean", "evoked_r2", "evoked_r", "sign_acc", "mean_true", "mean_pred")
            }
            for qi in range(1, 5)
        }
        for cname in q_records
    }
    latency_summary = {
        wname: {
            cname: {
                k: _mean_std([r[k] for r in lat_records[wname][cname] if r[k] is not None])
                for k in ("n_curves", "peak_latency_mae_s", "signed_peak_lag_s", "xcorr_lag_s")
            }
            for cname in comp_names
        }
        for wname in win_names
    }
    return {"y_pre_quartiles_15models": ypre_summary, "latency_decomposition_15models": latency_summary}


def _eval_online_filter_model(
    model: vae.VAElegans,
    loader: DataLoader,
    device: torch.device,
    adj: np.ndarray,
    np_adj: np.ndarray,
    ma_adj: np.ndarray,
    horizon: int,
    num_samples: int = 4,
    pre_vols: int = 40,
) -> Dict[str, float]:
    """Evaluate strictly causal k-step online filtering using averaged posterior draws."""
    yt_l, yp_l, m_l, s_l = [], [], [], []
    with torch.no_grad():
        for b_idx, batch in enumerate(loader):
            stim, y, mask, noise = [x.to(device, non_blocking=True) for x in batch]
            draws = []
            for d_i in range(int(num_samples)):
                pyro.set_rng_seed(42 + b_idx * 100 + d_i)
                g_kw = dict(ExternalInput=stim, mask=None, y=None, noise_scale=noise,
                            pre_stim_obs=y[:, :pre_vols, :], pre_stim_mask=mask[:, :pre_vols, :], drift_gate=None)
                tr = pyro.poutine.trace(model.guide).get_trace(**g_kw)
                ps = {k: nd["value"] for k, nd in tr.nodes.items() if nd.get("type") == "sample" and not nd.get("is_observed", False)}
                with model.decoder._pyro_context, pyro.poutine.condition(data=ps):
                    pred_d = model.decoder.rollout_online_filter(
                        stim, y, mask, pre_stim_obs=y[:, :pre_vols, :], pre_stim_mask=mask[:, :pre_vols, :], horizon=horizon
                    )
                draws.append(pred_d)
            yp_b = torch.stack(draws, dim=0).mean(dim=0)
            yt_l.append(y.cpu().numpy())
            yp_l.append(yp_b.cpu().numpy())
            m_l.append(mask.bool().cpu().numpy())
            s_l.append(stim.cpu().numpy())
    met = compute_stratified_metrics(
        np.concatenate(yt_l, axis=0), np.concatenate(yp_l, axis=0),
        np.concatenate(m_l, axis=0), np.concatenate(s_l, axis=0),
        pre_vols=pre_vols, adjacency=adj, np_adjacency=np_adj, ma_adjacency=ma_adj,
        evoked_baseline="linear",
    )
    keys = ("post_inlier_r2", "post_inlier_r", "evoked_stim_r2", "evoked_hop1_r2", "evoked_hop1_r", "evoked_hop2_r2", "evoked_unconnected_r2")
    return {k: float(met[k]) for k in keys if k in met}


def run_exp14_task2_5fold(
    confirm_dir: Path, archives_dir: Path, cache_path: Path, device: torch.device
) -> Dict[str, Any]:
    """Exp 1.4: 5-fold Task-2 causal online filtering (step1_0.5s & step5_2.5s) on H/off and c4_ep8."""
    dataset = RandiTrialDataset.load(str(cache_path))
    adj, np_adj, ma_adj, _ = _build_intact_edge_class_masks()
    records: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        stage: {hz: [] for hz in ("step1_0.5s", "step5_2.5s")} for stage in ("H_off", "c4_ep8")
    }
    per_fold: Dict[str, Any] = {}
    for fold in range(5):
        fs = json.loads((confirm_dir / f"p9c_confirm_f{fold}" / f"p9c_confirm_f{fold}_summary.json").read_text())
        sp = json.loads((archives_dir / f"fold{fold}" / "training" / f"fold_{fold}.json").read_text())
        te_idx = [int(i) for i in sp["test"]]
        loader = DataLoader(Subset(dataset, te_idx), batch_size=128, shuffle=False)
        fold_d: Dict[str, Any] = {}
        for label in INTACT_LABELS:
            rec_i = fs["records"][label]
            fold_d[label] = {}
            for stage, ckpt_p in (("H_off", rec_i["locked_hoff_ckpt"]), ("c4_ep8", rec_i["c4_ckpts"]["8"])):
                print(f"[Exp1.4 F{fold} {label} {stage}]", flush=True)
                model, _ = _load_hoff_or_c4_model(ckpt_p, shuffle_seed=None, device=device)
                fold_d[label][stage] = {}
                for h_name, h_steps in (("step1_0.5s", 1), ("step5_2.5s", 5)):
                    m_res = _eval_online_filter_model(
                        model, loader, device, adj, np_adj, ma_adj, horizon=h_steps, num_samples=4, pre_vols=40
                    )
                    fold_d[label][stage][h_name] = m_res
                    records[stage][h_name].append(m_res)
                del model
        per_fold[f"fold{fold}"] = fold_d

    summary = {
        stage: {
            h_name: {
                k: _mean_std([r[k] for r in records[stage][h_name]])
                for k in records[stage][h_name][0]
            }
            for h_name in ("step1_0.5s", "step5_2.5s")
        }
        for stage in ("H_off", "c4_ep8")
    }
    return {"summary_15models": summary, "per_fold": per_fold}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--exp", choices=["exp11_12", "exp12_cd", "exp13", "exp14", "all"], default="all")
    p.add_argument("--confirm-dir", default="/root/autodl-tmp")
    p.add_argument("--archives-dir", default="/root/autodl-tmp/archives")
    p.add_argument("--cache", default="/root/autodl-tmp/caches/randi_causal_pre40.npz")
    p.add_argument("--out-dir", default="/root/autodl-tmp/phase11_wave1")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c_dir, a_dir, c_path = Path(args.confirm_dir), Path(args.archives_dir), Path(args.cache)

    if args.exp in ("exp11_12", "exp12_cd", "all"):
        e11_file = out_dir / "exp11_polarity_and_pack.json"
        e12ab_file = out_dir / "exp12_identifiability.json"
        exp11, exp12_ab = run_exp11_and_12_models(c_dir, a_dir, c_path, out_dir, device)
        real_er = exp12_ab.pop("_real_d_erev_list")
        real_gm = exp12_ab.pop("_real_d_gmax_list")
        e11_file.write_text(json.dumps(exp11, indent=2))
        e12ab_file.write_text(json.dumps(exp12_ab, indent=2))
        print(f"Saved {e11_file} and {e12ab_file}", flush=True)
        if args.exp in ("exp12_cd", "all"):
            cd_res = run_exp12_controls_cd(c_dir, a_dir, c_path, out_dir, out_dir / "ctrl_runs", real_er, real_gm, device)
            exp12_ab.update(cd_res)
            e12ab_file.write_text(json.dumps(exp12_ab, indent=2))
            print(f"Updated {e12ab_file} with Controls C & D", flush=True)

    if args.exp in ("exp13", "all"):
        e13 = run_exp13_dual_diagnostics(c_dir, a_dir, c_path, device)
        (out_dir / "exp13_dual_diagnostics.json").write_text(json.dumps(e13, indent=2))
        print(f"Saved {out_dir / 'exp13_dual_diagnostics.json'}", flush=True)

    if args.exp in ("exp14", "all"):
        e14 = run_exp14_task2_5fold(c_dir, a_dir, c_path, device)
        (out_dir / "exp14_task2_5fold.json").write_text(json.dumps(e14, indent=2))
        print(f"Saved {out_dir / 'exp14_task2_5fold.json'}", flush=True)


if __name__ == "__main__":
    main()
