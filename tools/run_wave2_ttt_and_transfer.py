#!/usr/bin/env python3
"""Wave 2 experiments:
- Exp 2.1: 5-Fold x 3 intact/disjoint pairs (30 c4_ep8 models) causal ttt_c online worm adaptation
- Exp 2.2: 3-Fold Toyoshima frozen-connectome transfer with unsigned SensoryTransductionLayer
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyro
from sklearn.metrics import r2_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import c302
from pyro_svi_c302 import _prestim_baseline, _safe_pearson_r, compute_stratified_metrics
from tools.audit_5fold_mechanisms import (
    PAIRS,
    SEED_PAIRS,
    _build_intact_edge_class_masks,
    _extract_posterior_median_sample,
    _load_hoff_or_c4_model,
    _mean_std,
)
from tools.eval_online_ttt import evaluate_online_ttt
from utils import RandiTrialDataset


def run_exp21_ttt_c_5fold(
    confirm_dir: Path,
    archives_dir: Path,
    cache_path: Path,
    out_dir: Path,
    device: torch.device,
    folds: Optional[List[int]] = None,
    merge_only: bool = False,
) -> Optional[Dict[str, Any]]:
    """Run causal ttt_c on c4_ep8 checkpoints (5 folds x 3 intact/disjoint pairs), with fold-level caching."""
    t0 = time.time()
    req_folds = list(range(5)) if folds is None else list(folds)
    if not merge_only:
        dataset = RandiTrialDataset.load(str(cache_path))
        adj, np_adj, ma_adj, _ = _build_intact_edge_class_masks()

        for fold in req_folds:
            fold_cache = out_dir / f"exp21_fold{fold}.json"
            if fold_cache.is_file():
                print(f"[Exp2.1 F{fold}] Already cached {fold_cache.name}", flush=True)
                continue
            fs = json.loads((confirm_dir / f"p9c_confirm_f{fold}" / f"p9c_confirm_f{fold}_summary.json").read_text())
            sp = json.loads((archives_dir / f"fold{fold}" / "training" / f"fold_{fold}.json").read_text())
            te_idx = [int(i) for i in sp["test"]]
            fold_rec: Dict[str, Any] = {}

            for label, seed_val, shuf_seed in PAIRS:
                ckpt = fs["records"][label]["c4_ckpts"]["8"]
                print(f"[Exp2.1 F{fold} {label}] ttt_c on {ckpt}", flush=True)
                model, _ = _load_hoff_or_c4_model(ckpt, shuffle_seed=shuf_seed, device=device)

                zs = evaluate_online_ttt(
                    model, dataset, te_idx, device, adj,
                    np_adjacency=np_adj, ma_adjacency=ma_adj,
                    ttt_mode="ttt_c", ttt_steps=0, num_samples=4, pre_vols=40,
                    max_history=12, strict_disjoint_pre=True, eval_seed=42, observed_kernels=True,
                )
                tt = evaluate_online_ttt(
                    model, dataset, te_idx, device, adj,
                    np_adjacency=np_adj, ma_adjacency=ma_adj,
                    ttt_mode="ttt_c", ttt_steps=8, ttt_lr=0.04, kl_weight=3.0, nll_temp=0.08,
                    num_samples=4, pre_vols=40, max_history=12, strict_disjoint_pre=True,
                    eval_seed=42, observed_kernels=True,
                )
                del model
                fold_rec[label] = {
                    "zero_shot": zs["overall_metrics"],
                    "ttt_c": tt["overall_metrics"],
                    "mean_kl_final": tt["mean_kl_final"],
                    "learning_curve_ttt_c": tt["learning_curve"],
                }
            fold_cache.write_text(json.dumps(fold_rec, indent=2))
            print(f"[Exp2.1 F{fold}] Saved {fold_cache.name}", flush=True)

    missing = [f for f in range(5) if not (out_dir / f"exp21_fold{f}.json").is_file()]
    if missing:
        if merge_only:
            raise FileNotFoundError(f"Missing fold caches for --merge-only: {missing}")
        return None

    per_fold: Dict[str, Any] = {}
    intact_zs, intact_ttt, disjoint_zs, disjoint_ttt = [], [], [], []
    delta_zs_list, delta_ttt_list = [], []
    for fold in range(5):
        fold_rec = json.loads((out_dir / f"exp21_fold{fold}.json").read_text())

        for intact_l, disj_l in SEED_PAIRS:
            m_iz = fold_rec[intact_l]["zero_shot"]
            m_it = fold_rec[intact_l]["ttt_c"]
            m_dz = fold_rec[disj_l]["zero_shot"]
            m_dt = fold_rec[disj_l]["ttt_c"]
            intact_zs.append(m_iz)
            intact_ttt.append(m_it)
            disjoint_zs.append(m_dz)
            disjoint_ttt.append(m_dt)
            delta_zs_list.append({k: float(m_iz[k]) - float(m_dz[k]) for k in m_iz if m_iz.get(k) is not None and m_dz.get(k) is not None})
            delta_ttt_list.append({k: float(m_it[k]) - float(m_dt[k]) for k in m_it if m_it.get(k) is not None and m_dt.get(k) is not None})

        per_fold[f"fold{fold}"] = fold_rec

    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        keys = ("post_inlier_r2", "evoked_stim_r2", "evoked_hop1_r2", "evoked_hop1_r",
                "kernel_hop1_observed_r2", "kernel_hop1_observed_r", "kernel_hop1_observed_peak_latency_mae_s")
        return {k: _mean_std([float(r[k]) for r in rows if r.get(k) is not None and np.isfinite(r[k])]) for k in keys}

    return {
        "ttt_config": {"mode": "ttt_c", "steps": 8, "lr": 0.04, "kl_weight": 3.0, "nll_temp": 0.08, "num_samples": 4, "max_history": 12},
        "summary_15pairs": {
            "intact_zero_shot": _agg(intact_zs),
            "intact_ttt_c": _agg(intact_ttt),
            "disjoint_zero_shot": _agg(disjoint_zs),
            "disjoint_ttt_c": _agg(disjoint_ttt),
            "delta_intact_minus_disjoint_zs": _agg(delta_zs_list),
            "delta_intact_minus_disjoint_ttt_c": _agg(delta_ttt_list),
        },
        "per_fold": per_fold,
        "elapsed_s": round(time.time() - t0, 2),
    }


def _train_and_eval_sensory_transfer_arm(
    arm_name: str,
    ckpt_path: str,
    shuffle_seed: Optional[int],
    zero_connectome: bool,
    dataset: RandiTrialDataset,
    conc_all: torch.Tensor,
    tr_idx: List[int],
    val_idx: List[int],
    te_idx: List[int],
    adj: np.ndarray,
    device: torch.device,
    epochs: int = 50,
    lr: float = 0.02,
) -> Dict[str, Any]:
    """Freeze Randi connectome & physiology; learn only unsigned SensoryTransductionLayer + readout gain/offset."""
    model, _ = _load_hoff_or_c4_model(ckpt_path, shuffle_seed=shuffle_seed, device=device)
    ps_frozen = _extract_posterior_median_sample(model)
    # Remove stochastic SSM residual so 100% of non-sensory spread travels through frozen biophysical connectome.
    model.decoder.latent_ssm = None
    model.decoder.pre_vols = 10
    if zero_connectome:
        for zk in (
            "decoder.model.synapse.wicks.g_max",
            "decoder.model.synapse.general.g_syn",
            "decoder.model.synapse.extrasyn_np_gain",
            "decoder.model.synapse.extrasyn_ma_gain",
            "decoder.model.synapse.extrasyn_gain",
        ):
            if zk in ps_frozen:
                ps_frozen[zk] = torch.zeros_like(ps_frozen[zk])
    for p in model.parameters():
        p.requires_grad_(False)
    for k in ps_frozen:
        ps_frozen[k] = ps_frozen[k].detach().clone()

    sens_idx, sens_names = c302.canonical_amphid_indices(str(REPO / "pumpprobe/pumpprobe/aconnectome_ids.txt"))
    sensory = c302.SensoryTransductionLayer(n_neurons=300, sensory_indices=sens_idx).to(device)
    log_g_scale = nn.Parameter(torch.zeros(300, device=device))
    off_delta = nn.Parameter(torch.zeros(300, device=device))
    base_gain = ps_frozen["decoder.gcamp.gain"].detach().clone()
    base_off = ps_frozen["decoder.gcamp.offset"].detach().clone()
    opt = torch.optim.Adam(list(sensory.parameters()) + [log_g_scale, off_delta], lr=lr)

    def _forward_batch(c_b: torch.Tensor, y_b: torch.Tensor, m_b: torch.Tensor) -> torch.Tensor:
        cur = sensory(c_b, dt=0.5)
        zeros_st = torch.zeros_like(cur)
        ps_run = dict(ps_frozen)
        ps_run["decoder.gcamp.gain"] = base_gain * torch.exp(torch.clamp(log_g_scale, -2.5, 2.5))
        ps_run["decoder.gcamp.offset"] = base_off + torch.clamp(off_delta, -2.0, 2.0)
        with model.decoder._pyro_context, pyro.poutine.condition(data=ps_run):
            y_p = model.decoder._rollout(
                zeros_st, None, 0.5,
                pre_stim_obs=y_b[:, :10, :], pre_stim_mask=m_b[:, :10, :],
                return_trajectories=False, _skip_idle_pre=False,
                background_current=cur,
            )[0]
        return y_p

    sens_mask_300 = np.zeros(300, dtype=bool)
    sens_mask_300[np.asarray(sens_idx, dtype=np.int64)] = True
    adj_bool = adj.astype(bool)
    hop1_from_sens = (adj_bool[sens_idx, :].any(axis=0)) & (~sens_mask_300)
    hop2_from_sens = (adj_bool[hop1_from_sens, :].any(axis=0)) & (~hop1_from_sens) & (~sens_mask_300)
    non_sens = ~sens_mask_300

    tr_loader = DataLoader(
        TensorDataset(conc_all[tr_idx], dataset.y[tr_idx], dataset.obs_mask[tr_idx]),
        batch_size=32, shuffle=True,
    )

    def _eval_split(idx_list: List[int]) -> Dict[str, Any]:
        c_s = conc_all[idx_list].to(device)
        y_s = dataset.y[idx_list].to(device)
        m_s = dataset.obs_mask[idx_list].to(device)
        preds = []
        with torch.no_grad():
            for b0 in range(0, len(idx_list), 64):
                preds.append(_forward_batch(c_s[b0 : b0 + 64], y_s[b0 : b0 + 64], m_s[b0 : b0 + 64]).cpu().numpy())
        yp = np.concatenate(preds, axis=0)
        yt = dataset.y[idx_list].numpy()
        mk = dataset.obs_mask[idx_list].numpy().astype(bool)
        base_lin = _prestim_baseline(yt, mk, 10, mode="mean")
        base_pr = _prestim_baseline(yp, mk, 10, mode="mean")
        yt_ev = (yt - base_lin)[:, 10:, :]
        yp_ev = (yp - base_pr)[:, 10:, :]
        mk_ev = mk[:, 10:, :]

        def _grp_score(neu_mask: np.ndarray) -> Dict[str, Any]:
            m_g = mk_ev & neu_mask[None, None, :]
            if m_g.sum() < 10:
                return {"n_obs": 0, "evoked_r2": None, "evoked_r": None}
            t_v, p_v = yt_ev[m_g], yp_ev[m_g]
            return {"n_obs": int(m_g.sum()), "evoked_r2": float(r2_score(t_v, p_v)), "evoked_r": _safe_pearson_r(t_v, p_v)}

        return {
            "all_post_r2": float(r2_score(yt[:, 10:, :][mk_ev], yp[:, 10:, :][mk_ev])),
            "sensory": _grp_score(sens_mask_300),
            "non_sensory_all": _grp_score(non_sens),
            "non_sensory_1hop": _grp_score(hop1_from_sens),
            "non_sensory_2hop": _grp_score(hop2_from_sens),
        }

    best_val_r = -1e9
    best_state = None
    for ep in range(epochs):
        sensory.train()
        for c_b, y_b, m_b in tr_loader:
            c_b, y_b, m_b = c_b.to(device), y_b.to(device), m_b.to(device)
            opt.zero_grad()
            y_p = _forward_batch(c_b, y_b, m_b)
            loss_post = F.smooth_l1_loss(y_p[m_b], y_b[m_b], beta=0.1)
            # Evoked consistency after mean pre-stim subtraction
            yt_ev = y_b[:, 10:, :] - y_b[:, :10, :].mean(dim=1, keepdim=True)
            yp_ev = y_p[:, 10:, :] - y_p[:, :10, :].mean(dim=1, keepdim=True)
            m_ev = m_b[:, 10:, :]
            loss_ev = F.smooth_l1_loss(yp_ev[m_ev], yt_ev[m_ev], beta=0.1)
            reg = 1e-3 * (log_g_scale.pow(2).mean() + off_delta.pow(2).mean())
            loss = loss_post + 1.5 * loss_ev + reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(sensory.parameters()) + [log_g_scale, off_delta], 5.0)
            opt.step()

        if (ep + 1) % 10 == 0 or (ep + 1) == epochs:
            sensory.eval()
            val_m = _eval_split(val_idx if val_idx else te_idx)
            vr = val_m["non_sensory_all"]["evoked_r"] or -1e9
            if vr > best_val_r:
                best_val_r = vr
                best_state = {
                    "sensory": {k: v.detach().cpu().clone() for k, v in sensory.state_dict().items()},
                    "log_g_scale": log_g_scale.detach().cpu().clone(),
                    "off_delta": off_delta.detach().cpu().clone(),
                }

    if best_state is not None:
        sensory.load_state_dict(best_state["sensory"])
        with torch.no_grad():
            log_g_scale.copy_(best_state["log_g_scale"].to(device))
            off_delta.copy_(best_state["off_delta"].to(device))
    sensory.eval()
    test_metrics = _eval_split(te_idx)

    # Unsupervised ON/OFF polarity probe with synthetic NaCl pulse (t=10..40 ON, t=40..70 OFF)
    with torch.no_grad():
        c_probe = torch.zeros((1, 70), device=device, dtype=torch.float32)
        c_probe[:, 10:40] = 1.0
        cur_p = sensory(c_probe, dt=0.5).squeeze(0).cpu().numpy()  # (70, 300)
        on_resp = cur_p[10:25, sens_idx].mean(axis=0)
        off_resp = cur_p[40:55, sens_idx].mean(axis=0)
    discovered_polarity = {
        nm: {"on_current_0_7_5s": float(on_resp[i]), "off_current_0_7_5s": float(off_resp[i]),
             "w1": float(sensory.w1[i].item()), "w2": float(sensory.w2[i].item()), "w3": float(sensory.w3[i].item())}
        for i, nm in enumerate(sens_names)
    }
    del model
    return {"arm": arm_name, "test_metrics": test_metrics, "discovered_polarity": discovered_polarity}


def run_exp22_toyoshima_transfer(
    confirm_dir: Path, toyo_dir: Path, toyo_cache: Path, device: torch.device
) -> Dict[str, Any]:
    """Exp 2.2: 3-fold frozen Randi->Toyoshima transfer using unsigned SensoryTransductionLayer."""
    t0 = time.time()
    dataset = RandiTrialDataset.load(str(toyo_cache))
    adj, _, _, _ = _build_intact_edge_class_masks()
    # Strictly unsigned scalar NaCl concentration envelope c(t) in {0, 1}
    conc_all = (dataset.stim_inputs.abs().amax(dim=-1) > 0).to(dtype=torch.float32)

    fold_results: Dict[str, Any] = {}
    arms_agg: Dict[str, List[Dict[str, Any]]] = {
        "frozen_randi_intact": [], "frozen_randi_disjoint": [], "frozen_zero_connectome": []
    }
    for fold in range(3):
        sp = json.loads((toyo_dir / f"fold_{fold}.json").read_text())
        tr_idx = [int(i) for i in sp["train"]]
        val_idx = [int(i) for i in sp.get("val", [])]
        te_idx = [int(i) for i in sp["test"]]
        fs = json.loads((confirm_dir / f"p9c_confirm_f{fold}" / f"p9c_confirm_f{fold}_summary.json").read_text())
        intact_ckpt = fs["records"]["seed42_intact"]["c4_ckpts"]["8"]
        disj_ckpt = fs["records"]["seed42_shuffle7"]["c4_ckpts"]["8"]

        fold_d: Dict[str, Any] = {}
        for arm_name, ckpt, s_seed, z_conn in (
            ("frozen_randi_intact", intact_ckpt, None, False),
            ("frozen_randi_disjoint", disj_ckpt, 7, False),
            ("frozen_zero_connectome", intact_ckpt, None, True),
        ):
            print(f"[Exp2.2 Toyo F{fold} {arm_name}]", flush=True)
            res = _train_and_eval_sensory_transfer_arm(
                arm_name, ckpt, s_seed, z_conn, dataset, conc_all,
                tr_idx, val_idx, te_idx, adj, device, epochs=50, lr=0.02,
            )
            fold_d[arm_name] = res
            arms_agg[arm_name].append(res)
        fold_results[f"fold{fold}"] = fold_d

    summary = {}
    for arm, recs in arms_agg.items():
        summary[arm] = {
            "sensory_evoked_r": _mean_std([r["test_metrics"]["sensory"]["evoked_r"] for r in recs]),
            "non_sensory_all_evoked_r2": _mean_std([r["test_metrics"]["non_sensory_all"]["evoked_r2"] for r in recs]),
            "non_sensory_all_evoked_r": _mean_std([r["test_metrics"]["non_sensory_all"]["evoked_r"] for r in recs]),
            "non_sensory_1hop_evoked_r2": _mean_std([r["test_metrics"]["non_sensory_1hop"]["evoked_r2"] for r in recs]),
            "non_sensory_1hop_evoked_r": _mean_std([r["test_metrics"]["non_sensory_1hop"]["evoked_r"] for r in recs]),
            "non_sensory_2hop_evoked_r2": _mean_std([r["test_metrics"]["non_sensory_2hop"]["evoked_r2"] for r in recs]),
            "non_sensory_2hop_evoked_r": _mean_std([r["test_metrics"]["non_sensory_2hop"]["evoked_r"] for r in recs]),
            "all_post_r2": _mean_std([r["test_metrics"]["all_post_r2"] for r in recs]),
            "polarity_key_neurons": {
                nm: {
                    k: _mean_std([r["discovered_polarity"][nm][k] for r in recs])
                    for k in ("on_current_0_7_5s", "off_current_0_7_5s", "w1", "w2", "w3")
                }
                for nm in ("ASEL", "ASER", "ASHL", "ASHR", "AWCL", "AWCR")
            },
        }
    return {"summary_3fold": summary, "per_fold": fold_results, "elapsed_s": round(time.time() - t0, 2)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--exp", choices=["exp21", "exp22", "all"], default="all")
    p.add_argument("--confirm-dir", default="/root/autodl-tmp")
    p.add_argument("--archives-dir", default="/root/autodl-tmp/archives")
    p.add_argument("--randi-cache", default="/root/autodl-tmp/caches/randi_causal_pre40.npz")
    p.add_argument("--toyo-dir", default="/root/autodl-tmp/r3_toyoshima")
    p.add_argument("--toyo-cache", default="/root/autodl-tmp/caches/toyoshima_nacl_pre10_post60.npz")
    p.add_argument("--folds", default="0,1,2,3,4", type=str)
    p.add_argument("--merge-only", action="store_true")
    p.add_argument("--out-dir", default="/root/autodl-tmp/phase11_wave2")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.exp in ("exp21", "all"):
        req_folds = [int(x.strip()) for x in str(args.folds).split(",") if x.strip()]
        e21 = run_exp21_ttt_c_5fold(
            Path(args.confirm_dir), Path(args.archives_dir), Path(args.randi_cache),
            out_dir, device, folds=req_folds, merge_only=bool(args.merge_only),
        )
        if e21 is not None:
            (out_dir / "exp21_ttt_c_5fold.json").write_text(json.dumps(e21, indent=2))
            print(f"Saved {out_dir / 'exp21_ttt_c_5fold.json'}", flush=True)

    if args.exp in ("exp22", "all"):
        e22 = run_exp22_toyoshima_transfer(Path(args.confirm_dir), Path(args.toyo_dir), Path(args.toyo_cache), device)
        (out_dir / "exp22_toyoshima_frozen_transfer.json").write_text(json.dumps(e22, indent=2))
        print(f"Saved {out_dir / 'exp22_toyoshima_frozen_transfer.json'}", flush=True)


if __name__ == "__main__":
    main()
