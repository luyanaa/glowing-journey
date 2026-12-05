#!/usr/bin/env python3
"""Wave 3: Biophysical v2 Fold-0 screening -> Fold-0 3+3 Gate -> conditional 5-fold expansion."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pyro_svi_c302 import evaluate_predictions
from tools.audit_5fold_mechanisms import (
    PAIRS,
    SEED_PAIRS,
    _build_intact_edge_class_masks,
    _evaluate_paired_modes,
    _load_hoff_or_c4_model,
    _mean_std,
    _score_edge_classes,
)
from tools.wave1_diagnostics import _run_3stage_fold0
from utils import RandiTrialDataset


F0_ARCHIVE_3PAIR_HOP1 = 0.04226
F0_ARCHIVE_3PAIR_OBS_K = 0.09938
F0_ARCHIVE_3PAIR_DELTA = 0.03560


def _evaluate_arm_on_fold(
    ckpt_path: str,
    shuffle_seed: Optional[int],
    cache_path: Path,
    split_file: Path,
    adj: np.ndarray,
    np_adj: np.ndarray,
    ma_adj: np.ndarray,
    edge_info: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate a checkpoint on held-out fold test set including ACh/GABA breakdown and latency."""
    dataset = RandiTrialDataset.load(str(cache_path))
    sp = json.loads(split_file.read_text())
    te_idx = [int(i) for i in sp["test"]]
    loader = DataLoader(Subset(dataset, te_idx), batch_size=256, shuffle=False)

    model, _ = _load_hoff_or_c4_model(ckpt_path, shuffle_seed=shuffle_seed, device=device)
    metrics, arrs = _evaluate_paired_modes(
        model, loader, device, modes=["full"], adj=adj, np_adj=np_adj, ma_adj=ma_adj,
        pre_vols=40, num_samples=16, eval_seed=42, return_arrays_for_mode="full",
    )
    del model
    m_full = metrics["full"]
    ec = _score_edge_classes(arrs[0], arrs[1], arrs[2], arrs[3], edge_info, adj)
    return {
        "evoked_hop1_r2": float(m_full.get("evoked_hop1_r2", float("nan"))),
        "evoked_hop1_r": float(m_full.get("evoked_hop1_r", float("nan"))),
        "kernel_hop1_observed_r2": float(m_full.get("kernel_hop1_observed_r2", float("nan"))),
        "kernel_hop1_observed_r": float(m_full.get("kernel_hop1_observed_r", float("nan"))),
        "kernel_hop1_observed_peak_latency_mae_s": float(m_full.get("kernel_hop1_observed_peak_latency_mae_s", float("nan"))),
        "evoked_stim_r2": float(m_full.get("evoked_stim_r2", float("nan"))),
        "post_inlier_r2": float(m_full.get("post_inlier_r2", float("nan"))),
        "ACh_only_evoked_r2": float(ec["ACh_only"]["evoked_r2"]),
        "ACh_only_evoked_r": float(ec["ACh_only"]["evoked_r"]),
        "GABA_only_evoked_r2": float(ec["GABA_only"]["evoked_r2"]),
        "GABA_only_evoked_r": float(ec["GABA_only"]["evoked_r"]),
        "Glu_only_evoked_r2": float(ec["Glu_only"]["evoked_r2"]),
        "Gap_only_evoked_r2": float(ec["Gap_only"]["evoked_r2"]),
    }


def _arm_flags(arm_flags: List[str]) -> Tuple[List[str], List[str], List[str]]:
    """Return (stage1_flags, stage2_flags, stage3_flags); aux loss shape flag applies identically across stages."""
    return list(arm_flags), list(arm_flags), list(arm_flags)


def run_wave3(
    confirm_dir: Path,
    archives_dir: Path,
    cache_path: Path,
    out_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    adj, np_adj, ma_adj, edge_info = _build_intact_edge_class_masks()
    split0 = archives_dir / "fold0" / "training" / "fold_0.json"
    fs0 = json.loads((confirm_dir / "p9c_confirm_f0" / "p9c_confirm_f0_summary.json").read_text())

    # 0. Archived Fold-0 baselines (seed42 + all 3+3 pairs)
    base_s42 = _evaluate_arm_on_fold(
        fs0["records"]["seed42_intact"]["c4_ckpts"]["8"], None, cache_path, split0, adj, np_adj, ma_adj, edge_info, device
    )
    base_f0_pairs = {}
    for label, _, shuf in PAIRS:
        base_f0_pairs[label] = _evaluate_arm_on_fold(
            fs0["records"][label]["c4_ckpts"]["8"], shuf, cache_path, split0, adj, np_adj, ma_adj, edge_info, device
        )
    base_3p_intact = {
        k: _mean_std([base_f0_pairs[l][k] for l, _, sh in PAIRS if sh is None])
        for k in base_s42
    }
    base_3p_delta_hop1 = float(np.mean([
        base_f0_pairs[il]["evoked_hop1_r2"] - base_f0_pairs[dl]["evoked_hop1_r2"]
        for il, dl in SEED_PAIRS
    ]))

    # 1. Screen single arms on Fold-0 seed42 in parallel across isolated subprocesses
    screen_arms = {
        "w3_31a_receptor": ["--receptor-bipolar-priors"],
        "w3_31b_tone": ["--prestim-tone-bias"],
        "w3_32_delay_shape": ["--syn-second-order", "--kernel-shape-loss-weight", "0.25"],
    }
    print(f"[Wave3 Screen F0 seed42] Running 3 arms sequentially (max_workers=1): {list(screen_arms.keys())}", flush=True)
    screen_ckpts: Dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut_map = {
            arm_name: pool.submit(
                _run_3stage_fold0,
                out_dir / "screen_f0" / arm_name, cache_path, split0,
                extra_stage1_flags=list(flags), extra_stage2_flags=list(flags), extra_stage3_flags=list(flags), seed=42,
            )
            for arm_name, flags in screen_arms.items()
        }
        for arm_name, fut in fut_map.items():
            screen_ckpts[arm_name] = fut.result()

    screen_results: Dict[str, Any] = {}
    helpful_flags: List[str] = []
    for arm_name, flags in screen_arms.items():
        ckpt = screen_ckpts[arm_name]
        res = _evaluate_arm_on_fold(str(ckpt), None, cache_path, split0, adj, np_adj, ma_adj, edge_info, device)
        helped = (
            res["evoked_hop1_r2"] > base_s42["evoked_hop1_r2"] + 0.0005
            or res["kernel_hop1_observed_r2"] > base_s42["kernel_hop1_observed_r2"] + 0.002
            or res["ACh_only_evoked_r2"] > base_s42["ACh_only_evoked_r2"] + 0.003
            or res["GABA_only_evoked_r2"] > base_s42["GABA_only_evoked_r2"] + 0.003
            or (
                np.isfinite(res["kernel_hop1_observed_peak_latency_mae_s"])
                and np.isfinite(base_s42["kernel_hop1_observed_peak_latency_mae_s"])
                and res["kernel_hop1_observed_peak_latency_mae_s"] < base_s42["kernel_hop1_observed_peak_latency_mae_s"] - 0.15
            )
        )
        res["helped_target_metric"] = bool(helped)
        screen_results[arm_name] = res
        if helped:
            helpful_flags.extend(flags)
        print(f"  -> {arm_name}: hop1={res['evoked_hop1_r2']:.5f}, obs_k={res['kernel_hop1_observed_r2']:.5f}, "
              f"ACh={res['ACh_only_evoked_r2']:.5f}, GABA={res['GABA_only_evoked_r2']:.5f}, "
              f"lat_mae={res['kernel_hop1_observed_peak_latency_mae_s']:.3f}, helped={helped}", flush=True)

    # Combined arm
    if len(helpful_flags) >= 2:
        comb_flags = helpful_flags
    else:
        # Test full 3-way physics v2 combination to evaluate additive / synergistic effects explicitly
        comb_flags = [
            "--receptor-bipolar-priors", "--prestim-tone-bias",
            "--syn-second-order", "--kernel-shape-loss-weight", "0.25",
        ]
    print(f"[Wave3 Screen F0 seed42] w3_combined: {comb_flags}", flush=True)
    s1_c, s2_c, s3_c = _arm_flags(comb_flags)
    comb_ckpt = _run_3stage_fold0(
        out_dir / "screen_f0" / "w3_combined", cache_path, split0,
        extra_stage1_flags=s1_c, extra_stage2_flags=s2_c, extra_stage3_flags=s3_c, seed=42,
    )
    screen_results["w3_combined"] = _evaluate_arm_on_fold(
        str(comb_ckpt), None, cache_path, split0, adj, np_adj, ma_adj, edge_info, device
    )
    screen_arms["w3_combined"] = comb_flags

    # Select best screened candidate by composite improvement over baseline
    def _rank_key(item: Tuple[str, Dict[str, Any]]) -> float:
        r = item[1]
        return float(
            (r["evoked_hop1_r2"] - base_s42["evoked_hop1_r2"]) * 20.0
            + (r["kernel_hop1_observed_r2"] - base_s42["kernel_hop1_observed_r2"]) * 5.0
            + (r["ACh_only_evoked_r2"] - base_s42["ACh_only_evoked_r2"]) * 5.0
            + (r["GABA_only_evoked_r2"] - base_s42["GABA_only_evoked_r2"]) * 2.0
        )

    best_arm, best_res = max(screen_results.items(), key=_rank_key)
    best_flags = screen_arms[best_arm]
    print(f"[Wave3 Gate Candidate] {best_arm} ({best_flags})", flush=True)

    # 2. Fold-0 3+3 Gate on best candidate (up to 3 concurrent pairs)
    f0_gate_ckpts: Dict[str, Tuple[Path, Optional[int]]] = {
        "seed42_intact": (out_dir / "screen_f0" / best_arm / "stage2b_c4" / "vae_epoch_8.pt", None)
    }
    with ThreadPoolExecutor(max_workers=1) as pool:
        s1_b, s2_b, s3_b = _arm_flags(best_flags)
        gate_futs = {
            label: (
                pool.submit(
                    _run_3stage_fold0,
                    out_dir / "gate_f0" / label, cache_path, split0,
                    extra_stage1_flags=s1_b, extra_stage2_flags=s2_b, extra_stage3_flags=s3_b,
                    seed=s_seed, shuffle_seed=sh_seed,
                ),
                sh_seed,
            )
            for label, s_seed, sh_seed in PAIRS if label != "seed42_intact"
        }
        for label, (fut, sh_seed) in gate_futs.items():
            f0_gate_ckpts[label] = (fut.result(), sh_seed)

    f0_gate_pairs: Dict[str, Any] = {}
    for label, _, sh_seed in PAIRS:
        ckpt_p, _ = f0_gate_ckpts[label]
        f0_gate_pairs[label] = _evaluate_arm_on_fold(
            str(ckpt_p), sh_seed, cache_path, split0, adj, np_adj, ma_adj, edge_info, device
        )

    gate_intact = {
        k: _mean_std([f0_gate_pairs[l][k] for l, _, sh in PAIRS if sh is None])
        for k in base_s42
    }
    gate_delta_hop1 = float(np.mean([
        f0_gate_pairs[il]["evoked_hop1_r2"] - f0_gate_pairs[dl]["evoked_hop1_r2"]
        for il, dl in SEED_PAIRS
    ]))

    base_lat = base_3p_intact["kernel_hop1_observed_peak_latency_mae_s"]["mean"]
    gate_lat = gate_intact["kernel_hop1_observed_peak_latency_mae_s"]["mean"]
    lat_drop = (float(base_lat) - float(gate_lat)) if (base_lat is not None and gate_lat is not None) else 0.0
    ach_gain = float(gate_intact["ACh_only_evoked_r2"]["mean"]) - float(base_3p_intact["ACh_only_evoked_r2"]["mean"])
    gaba_gain = float(gate_intact["GABA_only_evoked_r2"]["mean"]) - float(base_3p_intact["GABA_only_evoked_r2"]["mean"])

    no_reg = (
        float(gate_intact["evoked_hop1_r2"]["mean"]) >= 0.0420
        and gate_delta_hop1 >= 0.0345
    )
    breakthrough = (
        float(gate_intact["evoked_hop1_r2"]["mean"]) > 0.0430
        or float(gate_intact["kernel_hop1_observed_r2"]["mean"]) > 0.103
        or ach_gain >= 0.005
        or gaba_gain >= 0.005
        or lat_drop >= 0.35
    )
    gate_passed = bool(no_reg and breakthrough)
    print(
        f"[Wave3 Gate Verdict] hop1={gate_intact['evoked_hop1_r2']['mean']:.5f}, "
        f"obs_k={gate_intact['kernel_hop1_observed_r2']['mean']:.5f}, "
        f"delta={gate_delta_hop1:.5f}, ach_gain={ach_gain:+.5f}, "
        f"gaba_gain={gaba_gain:+.5f}, lat_drop={lat_drop:+.3f}s -> passed={gate_passed}",
        flush=True,
    )

    expansion: Dict[str, Any] = {"expanded_5fold": False}
    if gate_passed:
        all_fold_pairs = {0: f0_gate_pairs}
        for fold in range(1, 5):
            sp_f = archives_dir / f"fold{fold}" / "training" / f"fold_{fold}.json"
            fold_ckpts: Dict[str, Tuple[Path, Optional[int]]] = {}
            with ThreadPoolExecutor(max_workers=1) as pool:
                s1_b, s2_b, s3_b = _arm_flags(best_flags)
                f_futs = {
                    label: (
                        pool.submit(
                            _run_3stage_fold0,
                            out_dir / f"expand_f{fold}" / label, cache_path, sp_f,
                            extra_stage1_flags=s1_b, extra_stage2_flags=s2_b, extra_stage3_flags=s3_b,
                            seed=s_seed, shuffle_seed=sh_seed,
                        ),
                        sh_seed,
                    )
                    for label, s_seed, sh_seed in PAIRS
                }
                for label, (fut, sh_seed) in f_futs.items():
                    fold_ckpts[label] = (fut.result(), sh_seed)
            fp_res: Dict[str, Any] = {}
            for label, _, sh_seed in PAIRS:
                ckpt_p, _ = fold_ckpts[label]
                fp_res[label] = _evaluate_arm_on_fold(
                    str(ckpt_p), sh_seed, cache_path, sp_f, adj, np_adj, ma_adj, edge_info, device
                )
            all_fold_pairs[fold] = fp_res
        fold_means_intact = {
            k: _mean_std([
                float(np.mean([all_fold_pairs[f][l][k] for l, _, sh in PAIRS if sh is None]))
                for f in range(5)
            ])
            for k in base_s42
        }
        fold_deltas = _mean_std([
            float(np.mean([all_fold_pairs[f][il]["evoked_hop1_r2"] - all_fold_pairs[f][dl]["evoked_hop1_r2"] for il, dl in SEED_PAIRS]))
            for f in range(5)
        ])
        expansion = {
            "expanded_5fold": True,
            "intact_5fold_macro": fold_means_intact,
            "delta_hop1_5fold_macro": fold_deltas,
            "per_fold": {f"fold{f}": all_fold_pairs[f] for f in range(5)},
        }

    summary = {
        "fold0_seed42_baseline": base_s42,
        "fold0_3pair_baseline": {"intact": base_3p_intact, "delta_hop1": base_3p_delta_hop1, "per_pair": base_f0_pairs},
        "fold0_screening": screen_results,
        "selected_candidate": {"arm": best_arm, "flags": best_flags},
        "fold0_3pair_gate": {
            "passed": gate_passed,
            "no_regression": no_reg,
            "breakthrough_hit": breakthrough,
            "intact": gate_intact,
            "delta_hop1": gate_delta_hop1,
            "ach_gain": ach_gain,
            "gaba_gain": gaba_gain,
            "latency_drop_s": lat_drop,
            "per_pair": f0_gate_pairs,
        },
        "expansion": expansion,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out_dir / "wave3_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--confirm-dir", default="/root/autodl-tmp")
    p.add_argument("--archives-dir", default="/root/autodl-tmp/archives")
    p.add_argument("--cache", default="/root/autodl-tmp/caches/randi_causal_pre40.npz")
    p.add_argument("--out-dir", default="/root/autodl-tmp/phase11_wave3")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_wave3(Path(args.confirm_dir), Path(args.archives_dir), Path(args.cache), Path(args.out_dir), device)


if __name__ == "__main__":
    main()
