#!/usr/bin/env python3
"""Phase 11 follow-up: held-out, recording-level Randi 1-hop repeatability."""

import argparse
import itertools
from pathlib import Path

import numpy as np

from run_randi_recovery_grid import (
    CACHE_SHA256, DT, MIN_PRE_FRAMES, PRE, TEST_WORMS, TRAIN_WORMS, WINDOW,
    digest, eligible_trials, inputs, load_model_tree, publish, recording_support,
)

SIGN_FLOOR, PEAK_FLOOR = 0.02, 0.05


def kernel(y, mask, event):
    baseline = y[:, event - WINDOW:event]
    baseline_mask = mask[:, event - WINDOW:event]
    baseline_sum = np.where(baseline_mask, baseline, 0.).sum(axis=1, dtype=np.float64)
    return y[:, event:event + WINDOW] - baseline_sum[:, None, :] / np.maximum(1, baseline_mask.sum(axis=1, keepdims=True))


def compare_recordings(a, b):
    """Metrics across unique pairs of recordings, after averaging trials within each recording."""
    ac, bc = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    den = np.linalg.norm(ac, axis=1) * np.linalg.norm(bc, axis=1)
    r = np.divide((ac * bc).sum(1), den, out=np.full(len(a), np.nan), where=den > 1e-12)
    rmse = np.sqrt(np.square(a - b).mean(1))
    am, bm = a.mean(1), b.mean(1)
    sign_valid = (np.abs(am) >= SIGN_FLOOR) & (np.abs(bm) >= SIGN_FLOOR)
    sign = np.where(sign_valid, np.sign(am) == np.sign(bm), np.nan)

    def interior_peak(v):
        v = np.abs(v)
        ix = np.argmax(v, axis=1)
        mag = v.max(axis=1)
        unique = np.isclose(v, mag[:, None], rtol=0, atol=1e-7).sum(1) == 1
        return ix, unique & (mag >= PEAK_FLOOR) & (ix > 0) & (ix < WINDOW - 1)

    ai, av = interior_peak(a)
    bi, bv = interior_peak(b)
    peak = np.where(av & bv, DT * np.abs(ai - bi), np.nan)
    return {"kernel_r": r, "kernel_rmse": rmse, "sign_agreement": sign, "peak_mae_s": peak}


def reduce_metrics(metrics):
    return {key: (float(v[good].mean()) if (good := np.isfinite(v)).any() else None, int(good.sum()))
            for key, v in metrics.items()}


def evaluate(y, mask, stim, worms, test, high, eligibility, is_matched):
    # Dict keys are biological stimulus–target identities, not trials. Each key is scored once.
    trials_by_pair = {}
    for worm in np.unique(worms[test]):
        rows = test[worms[test] == worm]
        active = kernel(y[rows], mask[rows], PRE)
        pseudo = kernel(y[rows], mask[rows], PRE - WINDOW) if is_matched else None
        for src in np.unique(stim[rows]):
            source_rows = stim[rows] == src
            valid = eligibility[rows[source_rows]] & high[src]
            targets = np.flatnonzero(valid.any(0))
            for dst in targets:
                sel = np.flatnonzero(source_rows)[valid[:, dst]]
                a = active[sel, :, dst].mean(axis=0)
                p = pseudo[sel, :, dst].mean(axis=0) if is_matched else None
                trials_by_pair.setdefault((int(src), int(dst)), []).append((a, p))
    result = {}
    for pair, recordings in trials_by_pair.items():
        m = len(recordings)
        if m < TEST_WORMS:
            continue
        ai, bi = np.triu_indices(m, k=1)
        a = np.stack([v[0] for v in recordings])
        real = compare_recordings(a[ai], a[bi])
        entry = {"recording_comparisons": int(len(ai)), "real": reduce_metrics(real)}
        if is_matched:
            p = np.stack([v[1] for v in recordings])
            control = compare_recordings(p[ai], p[bi])
            joint = {}
            for name, x in real.items():
                common = np.isfinite(x) & np.isfinite(control[name])
                joint[name] = np.where(common, x - control[name], np.nan)
            entry["pseudo"] = reduce_metrics(control)
            entry["real_minus_pseudo_jointly_callable"] = reduce_metrics(joint)
        result[pair] = entry
    return result


def summarize(entries):
    entries = list(entries)
    comparisons = sum(e["recording_comparisons"] for e in entries)
    out = {"pairs": len(entries), "recording_comparisons": comparisons}
    if not entries:
        return out
    for name, metric_set in entries[0].items():
        if name == "recording_comparisons":
            continue
        out[name] = {}
        for metric in metric_set:
            observed = [e[name][metric] for e in entries if e[name][metric][0] is not None]
            n = sum(v[1] for v in observed)
            out[name][metric] = {"pair_macro_mean": float(np.mean([v[0] for v in observed])) if observed else None,
                                 "pairs_with_metric": len(observed), "recording_comparisons_with_metric": n,
                                 "recording_comparison_coverage": n / comparisons}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-root", type=Path, default=Path("/root/autodl-tmp"))
    p.add_argument("--model-repo", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out, repo, root = args.out.resolve(), args.model_repo.resolve(), args.archive_root.resolve()
    values, _, stim, worms, splits, split_hashes, source = inputs(root, repo)
    load_model_tree(repo)
    from tools.audit_5fold_mechanisms import _build_intact_edge_class_masks

    adj, _, _, edges = _build_intact_edge_class_masks()
    adj = adj.astype(bool)
    np.fill_diagonal(adj, False)
    ach, glu, gaba, other = (edges["class_adjs"][i] for i in range(4))
    gap = edges["gap_adj"]
    num_chem = ach.astype(np.uint8) + glu + gaba + other
    classes = {
        "ACh_only": ach & (num_chem == 1) & ~gap,
        "Glu_only": glu & (num_chem == 1) & ~gap,
        "GABA_only": gaba & (num_chem == 1) & ~gap,
        "Gap_only": gap & (num_chem == 0),
        "Chem_plus_Gap": gap & (num_chem > 0),
        "Other_or_Mixed_Chem": ~gap & ((num_chem > 1) | other),
    }
    if not np.array_equal(sum(k.astype(np.uint8) for k in classes.values()), adj):
        raise ValueError("edge classes do not partition the intact graph")
    y, mask = values["y"], values["obs_mask"]
    if not np.isfinite(y[mask]).all():
        raise ValueError("non-finite observed fluorescence")
    eligible = eligible_trials(mask)
    matched = eligible & (mask[:, PRE - 2 * WINDOW:PRE - WINDOW].sum(axis=1) >= MIN_PRE_FRAMES) & mask[:, PRE - WINDOW:PRE].all(axis=1)
    folds, all_real, all_matched = [], [], []
    per_pair = []
    for f, split in enumerate(splits):
        train = recording_support(stim, worms, eligible, split["train"])
        high = adj & (train >= TRAIN_WORMS)
        real = evaluate(y, mask, stim, worms, split["test"], high, eligible, is_matched=False)
        pre = evaluate(y, mask, stim, worms, split["test"], high, matched, is_matched=True)
        if not set(pre) <= set(real):
            raise ValueError("matched pseudo comparison must be a subset of real pairs")
        all_real.append(real)
        all_matched.append(pre)
        folds.append({"fold": f, "recordings": {k: int(np.unique(worms[v]).size) for k, v in split.items()},
                      "eligible_train_pairs": int(high.sum()), "all_real": summarize(real.values()),
                      "matched_pseudo_control": summarize(pre.values())})
        per_pair.extend({"fold": f, "source": s, "target": d, "train_recording_support": int(train[s, d]),
                         "held_out": v, "matched_pseudo_control": pre.get((s, d))} for (s, d), v in sorted(real.items()))
        print(f"REPEATABILITY_FOLD_SAVED {f}: train={high.sum()} held_out={len(real)} matched={len(pre)}", flush=True)
    class_counts = {}
    for k, cn in classes.items():
        class_counts[k] = {"graph_pairs": int(cn.sum()), "held_out_pair_folds": int(sum(cn[p] for f in all_real for p in f)),
                           "matched_pair_folds": int(sum(cn[p] for f in all_matched for p in f)),
                           "unique_held_out_pairs": int(sum(cn[p] for p in set.union(*(set(f) for f in all_real))))}
    fold_frequency = lambda sets: {str(n): sum(sum(p in s for s in sets) == n for p in set.union(*(set(s) for s in sets)))
                                     for n in range(1, len(sets) + 1)}
    out.parent.mkdir(parents=True, exist_ok=True)
    detail = out.with_name("repeatability_pairs.json")
    publish(detail, per_pair)
    publish(out, {"cache_sha256": CACHE_SHA256, "split_sha256": split_hashes, "source_sha256": source,
                  "runner_sha256": {n: digest(Path(__file__).with_name(n)) for n in (Path(__file__).name, "run_randi_recovery_grid.py")},
                  "pair_details_sha256": digest(detail), "recordings": int(np.unique(worms).size),
                  "trials": int(stim.size), "unit": "distinct atlas rec_id (recording, worm proxy)",
                  "windows": {"real_onset_frame": PRE, "pseudo_onset_frame": PRE - WINDOW, "n_frames": WINDOW,
                              "frame_seconds": DT, "min_valid_pre_frames": MIN_PRE_FRAMES, "post": "all frames observed",
                              "real_pseudo_matching": "same trial/target/recording; no encoded pulse in pseudo window"},
                  "gates": {"train_recordings": TRAIN_WORMS, "held_out_recordings": TEST_WORMS,
                            "absolute_mean_sign_floor": SIGN_FLOOR, "absolute_peak_floor": PEAK_FLOOR,
                            "peak": "unique largest absolute departure, excluding first/last bins"},
                  "aggregation": "trial average in a recording; unordered distinct recordings within a pair; equal pair weights per fold",
                  "folds": folds, "synapse_class_pair_counts": class_counts,
                  "held_out_pair_test_fold_frequency": fold_frequency(all_real),
                  "matched_pair_test_fold_frequency": fold_frequency(all_matched)})
    print("R repeatability complete", flush=True)


if __name__ == "__main__":
    main()
