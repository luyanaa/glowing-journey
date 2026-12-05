#!/usr/bin/env python3
"""Generate publication-quality Phase 9-C and Phase 10 summary figures directly from archived JSONs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA_9C = REPO / "report/data/phase9c_5fold"
DATA_10 = REPO / "report/data/phase10_validation"
FIG_DIR = REPO / "report/figures"

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_C4 = "#0072B2"
C_HOFF = "#56B4E9"
C_DISJ = "#D55E00"
C_BASE = "#999999"
C_GREEN = "#009E73"
C_GOLD = "#E69F00"
C_PURPLE = "#CC79A7"


def make_fig1_overview() -> None:
    p9c = json.loads((DATA_9C / "p9c_5fold_summary.json").read_text())
    bl = json.loads((DATA_9C / "p9c_5fold_baselines.json").read_text())
    per_fold = [json.loads((DATA_9C / f"p9c_confirm_f{f}_summary.json").read_text()) for f in range(5)]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    fig.subplots_adjust(wspace=0.28)

    # Panel (a): 5-Fold Hop-1 & Observed Kernel R2 across biophysical vs baselines
    ax = axes[0]
    arms5 = p9c["macro_all_5_folds"]["arms"]
    bsum = bl["summary_5fold"]
    entries = [
        ("c4_ep8 (Intact)", arms5["c4_ep8"]["intact"]["evoked_hop1_r2"], arms5["c4_ep8"]["intact"]["kernel_hop1_observed_r2"], C_C4),
        ("H/off (Intact)", arms5["hoff_baseline"]["intact"]["evoked_hop1_r2"], arms5["hoff_baseline"]["intact"]["kernel_hop1_observed_r2"], C_HOFF),
        ("c4_ep8 (Disjoint)", arms5["c4_ep8"]["disjoint"]["evoked_hop1_r2"], arms5["c4_ep8"]["disjoint"]["kernel_hop1_observed_r2"], C_DISJ),
        ("Connectome LDS", bsum["connectome_lds_intact"]["intervention"]["evoked_hop1_r2"], bsum["connectome_lds_intact"]["intervention"]["kernel_hop1_observed_r2"], C_BASE),
        ("Graph VAR", bsum["graph_var_intact"]["intervention"]["evoked_hop1_r2"], bsum["graph_var_intact"]["intervention"]["kernel_hop1_observed_r2"], "#B0B0B0"),
        ("Causal GRU", bsum["causal_gru"]["intervention"]["evoked_hop1_r2"], bsum["causal_gru"]["intervention"]["kernel_hop1_observed_r2"], "#C8C8C8"),
        ("Dense LowRank LDS", bsum["dense_lowrank_lds"]["intervention"]["evoked_hop1_r2"], bsum["dense_lowrank_lds"]["intervention"]["kernel_hop1_observed_r2"], "#DCDCDC"),
    ]
    y_pos = np.arange(len(entries))
    h = 0.36
    h1_m = [e[1]["mean"] for e in entries]
    h1_s = [e[1].get("sd", e[1].get("std", 0.0)) for e in entries]
    ok_m = [e[2]["mean"] for e in entries]
    ok_s = [e[2].get("sd", e[2].get("std", 0.0)) for e in entries]
    cols = [e[3] for e in entries]

    ax.barh(y_pos - h / 2, h1_m, height=h, xerr=h1_s, color=cols, alpha=0.95, capsize=2, label="Evoked 1-hop R²")
    ax.barh(y_pos + h / 2, ok_m, height=h, xerr=ok_s, color=cols, alpha=0.45, hatch="//", edgecolor="#333333", linewidth=0.5, capsize=2, label="Obs. 1-hop kernel R²")
    ax.axvline(0.0, color="#333333", linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([e[0] for e in entries])
    ax.invert_yaxis()
    ax.set_xlabel("5-Fold Macro R² (± SD across F0–F4)")
    ax.set_title("(a) 5-Fold WT Causal 1-Hop vs. Baselines")
    ax.set_xlim(-0.045, 0.145)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", frameon=True)

    # Panel (b): Fold-by-fold intact vs disjoint trajectories (F0..F4)
    ax = axes[1]
    folds = np.arange(5)
    h_int = [fs["summary_stats"]["hoff_baseline"]["intact"]["evoked_hop1_r2"]["mean"] for fs in per_fold]
    c_int = [fs["summary_stats"]["c4_ep8"]["intact"]["evoked_hop1_r2"]["mean"] for fs in per_fold]
    h_disj = [fs["summary_stats"]["hoff_baseline"]["disjoint"]["evoked_hop1_r2"]["mean"] for fs in per_fold]
    c_disj = [fs["summary_stats"]["c4_ep8"]["disjoint"]["evoked_hop1_r2"]["mean"] for fs in per_fold]

    ax.plot(folds, c_int, "o-", color=C_C4, lw=2.0, ms=6, label="c4_ep8 Intact")
    ax.plot(folds, h_int, "s--", color=C_HOFF, lw=1.6, ms=5.5, label="H/off Intact")
    ax.plot(folds, c_disj, "o:", color=C_DISJ, lw=1.5, ms=5, label="c4_ep8 Disjoint")
    ax.plot(folds, h_disj, "s:", color="#E69F00", lw=1.3, ms=4.5, label="H/off Disjoint")
    ax.fill_between(folds, c_disj, c_int, color=C_C4, alpha=0.08)
    ax.set_xticks(folds)
    ax.set_xticklabels([f"Fold {f}\n({'T4' if f < 2 else 'S4000'})" for f in folds])
    ax.set_ylabel("Evoked 1-Hop R² (3-pair fold mean)")
    ax.set_title("(b) Fold-by-Fold Topology Gap (5/5 Folds)")
    ax.set_ylim(0.0, 0.048)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="upper right", ncol=2, frameon=True)

    # Panel (c): Stage-2b c4_ep8 gains over H/off (multi-metric & background control)
    ax = axes[2]
    g_items = [
        ("1-Hop\nR²", 1000.0 * arms5["c4_ep8"]["gain_intact_vs_hoff"]["evoked_hop1_r2"]["mean"],
         1000.0 * arms5["c4_ep8"]["gain_intact_vs_hoff"]["evoked_hop1_r2"]["sd"], "13/15\n(5/5)", C_C4),
        ("Obs.\nKernel", 1000.0 * arms5["c4_ep8"]["gain_intact_vs_hoff"]["kernel_hop1_observed_r2"]["mean"],
         1000.0 * arms5["c4_ep8"]["gain_intact_vs_hoff"]["kernel_hop1_observed_r2"]["sd"], "13/15\n(4/5)", C_GREEN),
        ("2-Hop\nR²", 1000.0 * arms5["c4_ep8"]["gain_intact_vs_hoff"]["evoked_hop2_r2"]["mean"],
         1000.0 * arms5["c4_ep8"]["gain_intact_vs_hoff"]["evoked_hop2_r2"]["sd"], "15/15\n(5/5)", C_GOLD),
        ("NP-Excl\nR²", 1000.0 * arms5["c4_ep8"]["gain_intact_vs_hoff"]["evoked_np_exclusive_r2"]["mean"],
         1000.0 * arms5["c4_ep8"]["gain_intact_vs_hoff"]["evoked_np_exclusive_r2"]["sd"], "15/15\n(5/5)", C_PURPLE),
        ("ΔUnconn\nShift", 1000.0 * (arms5["c4_ep8"]["delta_intact_minus_disjoint"]["unconnected_r2"]["mean"] - arms5["hoff_baseline"]["delta_intact_minus_disjoint"]["unconnected_r2"]["mean"]),
         0.0, "-55.6%\nbias", "#666666"),
    ]
    xp = np.arange(len(g_items))
    vals = [x[1] for x in g_items]
    errs = [x[2] for x in g_items]
    bars = ax.bar(xp, vals, yerr=errs, width=0.58, color=[x[4] for x in g_items], capsize=3, alpha=0.9)
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    for bar, (_, v, err, note, _) in zip(bars, g_items):
        if v >= 0:
            ax.text(bar.get_x() + bar.get_width() / 2, v + err + 0.18, note, ha="center", va="bottom", fontsize=7.5)
        else:
            ax.text(bar.get_x() + bar.get_width() / 2, v - err - 0.18, note, ha="center", va="top", fontsize=7.5)
    ax.set_xticks(xp)
    ax.set_xticklabels([x[0] for x in g_items])
    ax.set_ylabel("5-Fold Shift vs. H/off (×10⁻³ R²)")
    ax.set_title("(c) Stage-2b c4_ep8 Gain & Specificity")
    ax.set_ylim(-4.6, 6.8)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    fig.savefig(FIG_DIR / "fig_p9c_5fold_overview.png")
    plt.close(fig)


def make_fig2_mechanisms() -> None:
    mc = json.loads((DATA_9C / "p9c_5fold_mechanisms.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    fig.subplots_adjust(wspace=0.30)

    # Panel (a): Chem vs Gap in-silico ablation
    ax = axes[0]
    abl = mc["ablation_5fold_macro"]
    modes = [("full", "Full\nc4_ep8", C_C4), ("gap_only", "Gap Only\n(Chem=0)", C_GREEN), ("chem_only", "Chem Only\n(Gap=0)", C_GOLD), ("wired_off", "Wired Off\n(Both=0)", C_DISJ)]
    x = np.arange(len(modes))
    w = 0.36
    h1_m = [abl[m]["evoked_hop1_r2"]["mean"] for m, _, _ in modes]
    h1_s = [abl[m]["evoked_hop1_r2"]["std"] for m, _, _ in modes]
    ok_m = [abl[m]["kernel_hop1_observed_r2"]["mean"] for m, _, _ in modes]
    ok_s = [abl[m]["kernel_hop1_observed_r2"]["std"] for m, _, _ in modes]
    cols = [c for _, _, c in modes]

    ax.bar(x - w / 2, h1_m, width=w, yerr=h1_s, color=cols, alpha=0.95, capsize=3, label="Evoked 1-hop R²")
    ax.bar(x + w / 2, ok_m, width=w, yerr=ok_s, color=cols, alpha=0.45, hatch="//", edgecolor="#333333", linewidth=0.5, capsize=3, label="Obs. 1-hop kernel R²")
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([lb for _, lb, _ in modes])
    ax.set_ylabel("5-Fold Macro R² (± SD across F0–F4)")
    ax.set_title("(a) Chemical vs. Gap In-Silico Ablation")
    ax.set_ylim(-0.045, 0.138)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper right", frameon=True)

    # Panel (b): Per-Synapse-Class 1-hop breakdown (H/off vs c4_ep8)
    ax = axes[1]
    ec = mc["edge_class_5fold_macro"]
    classes = [
        ("Chem_plus_Gap", "Chem+Gap"),
        ("Glu_only", "Glu only"),
        ("Other_or_Mixed_Chem", "Mixed/Other"),
        ("Gap_only", "Gap only"),
        ("ACh_only", "ACh only"),
        ("GABA_only", "GABA only"),
    ]
    yp = np.arange(len(classes))
    h = 0.36
    h_vals = [ec[k]["hoff_evoked_r2"]["mean"] for k, _ in classes]
    h_errs = [ec[k]["hoff_evoked_r2"]["std"] for k, _ in classes]
    c_vals = [ec[k]["c4_evoked_r2"]["mean"] for k, _ in classes]
    c_errs = [ec[k]["c4_evoked_r2"]["std"] for k, _ in classes]

    ax.barh(yp - h / 2, h_vals, height=h, xerr=h_errs, color=C_HOFF, capsize=2, label="H/off")
    ax.barh(yp + h / 2, c_vals, height=h, xerr=c_errs, color=C_C4, capsize=2, label="c4_ep8")
    ax.axvline(0.0, color="#333333", linewidth=0.8)
    ax.set_yticks(yp)
    ax.set_yticklabels([lb for _, lb in classes])
    ax.invert_yaxis()
    ax.set_xlabel("5-Fold Macro Evoked R² (± SD)")
    ax.set_title("(b) 1-Hop Performance by Synapse Class")
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", frameon=True)

    # Panel (c): Historical release-midpoint proxy and posterior rank agreement (not E/I labels)
    ax = axes[2]
    pol = mc["learned_polarity_15models"]
    sp = mc["cross_model_spearman_15models"]
    nt_keys = [("ACh", 1026), ("Glu", 1450), ("Other", 863), ("GABA", 299)]
    xp = np.arange(len(nt_keys))
    frac_m = [100.0 * pol[k]["c4_frac_excitatory"]["mean"] for k, _ in nt_keys]
    frac_s = [100.0 * pol[k]["c4_frac_excitatory"]["std"] for k, _ in nt_keys]
    bars = ax.bar(xp, frac_m, yerr=frac_s, color=[C_C4, C_GOLD, C_BASE, C_DISJ], alpha=0.9, capsize=3)
    ax.axhline(50.0, color="#555555", linestyle="--", linewidth=0.9, label="50% reference")
    for bar, v, err in zip(bars, frac_m, frac_s):
        ax.text(bar.get_x() + bar.get_width() / 2, v + err + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xp)
    ax.set_xticklabels([f"{k}\n(n={n})" for k, n in nt_keys])
    ax.set_ylabel("Positive proxy (%)\nE_rev > presynaptic release midpoint")
    ax.set_ylim(0, 118)
    ax.set_title("(c) Historical proxy (not E/I classification)")
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    txt = (
        f"Rank agreement (Spearman ρ):\n"
        f"• E_rev: {sp['e_rev_cross_fold']['mean']:.3f}\n"
        f"• log(g_syn), all pairs: {sp['log_gsyn_all_pairs']['mean']:.3f}\n"
        f"• log(g_max): {sp['log_gmax_cross_fold']['mean']:.3f}"
    )
    ax.text(0.97, 0.96, txt, transform=ax.transAxes, ha="right", va="top",
            fontsize=8, bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#CCCCCC"))

    fig.savefig(FIG_DIR / "fig_p9c_5fold_mechanisms_labeled.svg")
    plt.close(fig)


def make_fig3_generalization() -> None:
    uz = json.loads((DATA_10 / "unc31_zeroshot_5fold_c4.json").read_text())
    uj = json.loads((DATA_10 / "unc31_joint_3fold.json").read_text())
    toyo = json.loads((DATA_10 / "toyoshima_3fold_hoff_c4.json").read_text())
    toyo_bl = json.loads((DATA_10 / "toyoshima_3fold_baselines.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    fig.subplots_adjust(wspace=0.30)

    # Panel (a): 5-Fold zero-shot transfer to unc-31
    ax = axes[0]
    us = uz["summary_5fold_macro"]
    cats = [
        ("H/off\nIntact", us["evoked_hop1_r2"]["hoff_intact"], us["kernel_hop1_observed_r2"]["hoff_intact"], C_HOFF),
        ("c4_ep8\nIntact", us["evoked_hop1_r2"]["c4_intact"], us["kernel_hop1_observed_r2"]["c4_intact"], C_C4),
        ("c4_ep8\nDisjoint", us["evoked_hop1_r2"]["c4_disjoint"], us["kernel_hop1_observed_r2"]["c4_disjoint"], C_DISJ),
    ]
    x = np.arange(len(cats))
    w = 0.35
    ax.bar(x - w / 2, [c[1]["mean"] for c in cats], width=w, yerr=[c[1]["std"] for c in cats], color=[c[3] for c in cats], capsize=3, label="Evoked 1-hop R²")
    ax.bar(x + w / 2, [c[2]["mean"] for c in cats], width=w, yerr=[c[2]["std"] for c in cats], color=[c[3] for c in cats], alpha=0.45, hatch="//", edgecolor="#333333", linewidth=0.5, capsize=3, label="Obs. 1-hop kernel R²")
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cats])
    ax.set_ylabel("5-Fold Mean R² on unc-31 (± SD)")
    ax.set_title("(a) Zero-Shot WT→unc-31 Transfer (527 trials)")
    ax.set_ylim(0.0, 0.148)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper right", frameon=True)

    # Panel (b): Explicit WT + unc-31 Joint Bayesian Posterior Multipliers
    ax = axes[1]
    arm_b = uj["arm_base"]["cv_summary"]
    arm_c = uj["arm_strain_calib"]["cv_summary"]
    bx = np.arange(2)
    bw = 0.32
    np_m = [arm_b["gamma_np_mut_mean"], arm_c["gamma_np_mut_mean"]]
    np_s = [arm_b["gamma_np_mut_std"], arm_c["gamma_np_mut_std"]]
    ma_m = [arm_b["gamma_ma_mut_mean"], arm_c["gamma_ma_mut_mean"]]
    ma_s = [arm_b["gamma_ma_mut_std"], arm_c["gamma_ma_mut_std"]]
    ax.bar(bx - bw / 2, np_m, width=bw, yerr=np_s, color=C_C4, capsize=3, label="γ_NP (neuropeptide)")
    ax.bar(bx + bw / 2, ma_m, width=bw, yerr=ma_s, color=C_GOLD, capsize=3, label="γ_MA (monoamine)")
    ax.axhline(1.0, color=C_DISJ, linestyle="--", lw=1.2, label="WT reference (γ = 1.0)")
    for i in range(2):
        p_val = [arm_b["prob_gamma_np_lt_gamma_ma_mean"], arm_c["prob_gamma_np_lt_gamma_ma_mean"]][i]
        ax.text(bx[i], ma_m[i] + ma_s[i] + 0.12, f"P(γ_NP<γ_MA)={p_val:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(bx)
    ax.set_xticklabels(["Joint Base\n(3-fold unc-31 CV)", "Joint + Strain Calib\n(3-fold unc-31 CV)"])
    ax.set_ylabel("Posterior Multiplier Median (± Fold SD)")
    ax.set_title("(b) Explicit WT+unc-31 Posterior Scales")
    ax.set_ylim(0, 3.85)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper center", ncol=2, frameon=True, fontsize=7.6)

    # Panel (c): Toyoshima NaCl 3-Fold ON/OFF Chemosensory Polarity (c4_ep8 intact)
    ax = axes[2]
    pol = toyo["polarity_c4_intact_3fold"]
    neurs = ["ASER", "ASEL", "ASHL", "ASHR"]
    px = np.arange(len(neurs))
    pw = 0.28
    down_obs = [pol["down"][n]["true_mean"]["mean"] for n in neurs]
    down_pred = [pol["down"][n]["evoked_pred_mean"]["mean"] for n in neurs]
    up_obs = [pol["up"][n]["true_mean"]["mean"] for n in neurs]
    up_pred = [pol["up"][n]["evoked_pred_mean"]["mean"] for n in neurs]

    ax.plot(px - pw / 2, down_obs, "o", color=C_C4, ms=7, label="Obs 50→25 mM (down)")
    ax.bar(px - pw / 2, down_pred, width=pw, color=C_C4, alpha=0.45, label="c4 Pred (down)")
    ax.plot(px + pw / 2, up_obs, "s", color=C_DISJ, ms=6.5, label="Obs 25→50 mM (up)")
    ax.bar(px + pw / 2, up_pred, width=pw, color=C_DISJ, alpha=0.45, label="c4 Pred (up)")
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(px)
    ax.set_xticklabels(neurs)
    ax.set_ylabel("Post-Onset ΔF/F0 Proxy Mean (3-Fold)")
    ax.set_title("(c) Toyoshima NaCl ON/OFF Polarity (c4 Intact)")
    ax.set_ylim(-0.21, 0.24)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)

    fig.savefig(FIG_DIR / "fig_p10_unc31_toyoshima.png")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1_overview()
    make_fig2_mechanisms()
    make_fig3_generalization()
    print("Generated 3 figures in", FIG_DIR)


if __name__ == "__main__":
    main()
