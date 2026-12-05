#!/usr/bin/env python3
"""Phase 11 follow-up: separate masking, noise, and residual fitting error on one Randi truth."""

import argparse
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE_SHA256 = "0f5a3f72f86b9b18ef0bedac8a206c609af82dc35045c430862560f3a2e71359"
PRE, POST, WINDOW, DT = 40, 50, 16, 0.5
MIN_PRE_FRAMES = 12
TRAIN_WORMS = 8
TEST_WORMS = 4
EPOCHS, FIT_SEED, TRUTH_SEED, NOISE_SEED = 20, 42, 2026, 20261205
LOW_NOISE, RANDI_FLOOR = 0.02, 0.075
CELLS = tuple(f"{mask}_{noise}" for mask, noise in itertools.product(("full", "actual"), ("low", "randi")))
ROLE_NAMES = ("train", "val", "test")
SITES = {
    "e_rev": "decoder.model.synapse.wicks.E_rev",
    "log_gmax": "decoder.model.synapse.wicks.g_max",
    "log_gsyn": "decoder.model.synapse.general.g_syn",
}
FIT_FLAGS = (
    "--batch-size", "64", "--substeps", "4", "--strain", "wild-type", "--norm-mode", "dff_safe",
    "--causal-preprocess", "--dimensionless-physiology", "--heterogeneous-leak-gauge", "--direct-global-guide",
    "--wide-amp-priors", "--evoked-syn-priors", "--split-extrasynaptic", "--syn-filter", "--stim-actuator",
    "--per-neuron-kinetics", "--per-neuron-stim-gain", "--hop1-loss-weight", "1.7", "--stim-loss-weight", "2.5",
    "--kernel-loss-weight", "0.5", "--dynamics-loss-weight", "0.25", "--evoked-window-vols", "16",
    "--evoked-baseline-mode", "linear", "--val-num-samples", "2", "--skip-test-eval", "--lr", "0.005",
)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def publish(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def recording_support(stim, worms, eligible, indices):
    """Number of distinct recordings covering each source→target; no signal values enter."""
    n = eligible.shape[1]
    result = np.zeros((n, n), dtype=np.int16)
    for worm in np.unique(worms[indices]):
        rows = indices[worms[indices] == worm]
        covered = np.zeros((n, n), dtype=bool)
        np.logical_or.at(covered, stim[rows], eligible[rows])
        result += covered
    return result


def eligible_trials(mask):
    return (mask[:, PRE - WINDOW:PRE].sum(axis=1) >= MIN_PRE_FRAMES) & mask[:, PRE:PRE + WINDOW].all(axis=1)


def inputs(archive_root, model_repo):
    """Check the Phase 11 model and data before permitting read-only use."""
    spec = read_json(ROOT / "report/data/phase11/execution_provenance.json")
    required = ("c302.py", "vae.py", "utils.py", "pyro_svi_vae.py", "pyro_svi_c302.py", "tools/audit_5fold_mechanisms.py")
    source = {name: digest(model_repo / name) for name in required}
    if any(sha != spec["runner_and_source_sha256"][name] for name, sha in source.items()):
        raise ValueError("model tree differs from the Phase 11 execution manifest")
    cache = archive_root / "caches/randi_causal_pre40.npz"
    if digest(cache) != CACHE_SHA256:
        raise ValueError("Randi cache does not match the locked pre40 archive")
    with np.load(cache, allow_pickle=False) as archive:
        payload = {k: archive[k] for k in archive.files}
    meta = json.loads(str(payload["meta_json"][0]))
    stim = np.array([row["stim_neuron_idx"] for row in meta])
    worms = np.array([row["rec_id"] for row in meta])
    nz = payload["stim_nz"]
    shape = (len(meta), PRE + POST, 300)
    if (tuple(payload["stim_shape"]) != shape or payload["y"].shape != shape or nz.shape != (len(meta), 3)
            or not np.array_equal(nz, np.column_stack((np.arange(len(meta)), np.full(len(meta), PRE), stim)))
            or not np.all(payload["stim_vals"] == 1) or not np.all(payload["dts"] == DT)):
        raise ValueError("expected one equal-duration pulse at frame 40 and a 0.5 s time grid")
    splits, split_hashes = [], []
    for fold in range(5):
        name = f"archives/fold{fold}/training/fold_{fold}.json"
        sha = digest(archive_root / name)
        if sha != spec["locked_split_sha256"][name]:
            raise ValueError(f"locked split changed: {name}")
        split = read_json(archive_root / name)
        parts = {role: np.array(split[role], dtype=np.int64) for role in ROLE_NAMES}
        ids = [set(worms[parts[role]]) for role in ROLE_NAMES]
        if sum(map(len, ids)) != len(set.union(*ids)) or not np.array_equal(np.sort(np.concatenate(list(parts.values()))), np.arange(len(meta))):
            raise ValueError(f"invalid recording isolation in fold {fold}")
        splits.append(parts)
        split_hashes.append(sha)
    if not np.array_equal(np.sort(np.concatenate([s["test"] for s in splits])), np.arange(len(meta))):
        raise ValueError("test folds do not partition the Randi cache")
    return payload, meta, stim, worms, splits, split_hashes, source


def load_model_tree(model_repo):
    os.chdir(model_repo)  # Historical connectome readers use model-repo-relative anatomy paths.
    sys.path.insert(0, str(model_repo))


def reference_model(device):
    import c302
    import vae

    step = c302.readConnectome(use_extrasynaptic=True, split_extrasynaptic=True, wide_amp_priors=True,
                                evoked_syn_priors=True, dimensionless=True, leak_gauge="zero_mean_log",
                                use_syn_filter=True, per_neuron_stim_gain=True)
    decoder = c302.RecurrentNematode(step, dt_obs=DT, substeps=4, pre_vols=PRE, per_neuron_kinetics=True,
                                      stim_actuator=True, stim_tau_rise=0.08, stim_tau_decay=0.4)
    return vae.VAElegans(decoder, step.neuronSize, len(step.synapse.Wicks_SRC), len(step.synapse.Gap_Junction_SRC),
                         direct_global_guide=True).to(device).eval()


def prior_parameters(model, device):
    import pyro
    import torch
    from pyro.infer.autoguide.initialization import InitMessenger
    from pyro_svi_c302 import init_to_prior_median

    with torch.no_grad(), InitMessenger(init_to_prior_median):
        drive = torch.zeros(1, PRE + POST, model.neuron_dim, device=device)
        drive[0, PRE, 0] = 1.
        trace = pyro.poutine.trace(model).get_trace(ExternalInput=drive, sample_obs=False)
    return {name: node["value"].detach() for name, node in trace.nodes.items()
            if node["type"] == "sample" and type(node["fn"]).__name__ != "_Subsample" and not node["is_observed"]}


def rollout(model, params, stims, device):
    """Deterministic mean GCaMP with no conditioning on observed fluorescence."""
    import pyro
    import torch

    n = model.neuron_dim
    predictions = []
    with torch.no_grad(), pyro.poutine.condition(data=params):
        for chunk in np.array_split(stims, math.ceil(len(stims) / 96)):
            drive = torch.zeros((len(chunk), PRE + POST, n), device=device)
            rows = np.flatnonzero(chunk >= 0)
            drive[rows.tolist(), PRE, chunk[rows].tolist()] = 1.
            trace = pyro.poutine.trace(model).get_trace(ExternalInput=drive, sample_obs=False)
            if any(node["type"] == "sample" and type(node["fn"]).__name__ != "_Subsample" and not node["is_observed"]
                   for node in trace.nodes.values()):
                raise ValueError("open-loop decoder drew an unconditioned parameter")
            predictions.append(trace.nodes["_RETURN"]["value"].cpu().numpy())
    result = np.concatenate(predictions)
    if not np.isfinite(result).all() or np.abs(result).max() > 50:
        raise ValueError("invalid deterministic GCaMP rollout")
    return result


def parameter_arrays(params):
    values = {k: params[site].detach().cpu().numpy().astype(np.float64) for k, site in SITES.items()}
    for k in ("log_gmax", "log_gsyn"):
        np.log(values[k], out=values[k])
    return values


def fit_noise(raw, mask, worms, train):
    """Fill unknown channel sigmas before either mask is applied; never take the sentinel 1.0 as data."""
    measured = mask.any(axis=1)
    train_units = []
    for rec in np.unique(worms[train]):
        rows = train[worms[train] == rec]
        train_units.extend(raw[rows[0], measured[rows].any(axis=0)])
    median = float(np.median(train_units))
    noise = np.empty_like(raw)
    count = 0
    for rec in np.unique(worms):
        rows = np.flatnonzero(worms == rec)
        if not np.all(raw[rows] == raw[rows[0]]):
            raise ValueError("per-recording noise estimates differ across its trials")
        known = measured[rows].any(axis=0)
        noise[rows] = np.where(known, raw[rows[0]], median)
        count += int((~known).sum()) * len(rows)
    if not np.all(np.isfinite(noise) & (noise > 0)):
        raise ValueError("invalid noise calibration")
    return noise, median, count


def polarity(model, params):
    from tools.audit_5fold_mechanisms import _compute_settled_v_eq

    dst = model.decoder.model.synapse.wicks.synapseOutput.cpu().numpy()
    v = _compute_settled_v_eq(model, ps_med=params)
    e = params[SITES["e_rev"]].detach().cpu().numpy()
    return np.clip(e, -0.095, 0.030) > v[dst]


def prepare(out, archive_root, model_repo):
    import pyro
    import torch
    from tools.audit_5fold_mechanisms import _build_intact_edge_class_masks, _extract_posterior_median_sample, _load_hoff_or_c4_model

    if (out / "plan.json").exists():
        raise FileExistsError("plan already sealed; use its exact inputs or a new output directory")
    data, _, stim, worms, splits, split_hashes, source = inputs(archive_root, model_repo)
    split = splits[0]
    teacher_record = read_json(archive_root / "p9c_confirm_f0/p9c_confirm_f0_summary.json")["records"]["seed42_intact"]
    ckpt = Path(teacher_record["c4_ckpts"]["8"])
    device = torch.device("cuda")
    pyro.set_rng_seed(TRUTH_SEED)
    teacher, _ = _load_hoff_or_c4_model(str(ckpt), shuffle_seed=None, device=device)
    med = _extract_posterior_median_sample(teacher)
    del teacher
    pyro.clear_param_store()
    model = reference_model(device)
    prior = prior_parameters(model, device)
    absent = sorted(prior.keys() - med.keys())
    # The archived C4 teacher has no split NP/MA terms. Its missing gains are exactly zero
    # (the Stage-1 prior medians); their time constants then have no effect on the truth.
    optional = {f"decoder.model.synapse.{name}" for name in ("extrasyn_np_gain", "extrasyn_ma_gain", "tau_np", "tau_ma")}
    if not set(absent) <= optional or any(prior[k].count_nonzero() for k in absent if "gain" in k):
        raise ValueError(f"unexpected missing C4 teacher parameters: {absent}")
    truth = {name: med.get(name, v) for name, v in prior.items()}
    broadcast = []
    for name, v in prior.items():
        if v.shape == truth[name].shape:
            continue
        if name not in {"decoder.gcamp.k_off", "decoder.gcamp.tau_ca"} or truth[name].ndim != 0:
            raise ValueError(f"incompatible C4/Stage-1 physiological site: {name}")
        truth[name] = truth[name].expand_as(v).contiguous()
        broadcast.append(name)
    rng = np.random.default_rng(TRUTH_SEED)
    for name, sigma, cap in (("e_rev", 0.015, 0.035), ("log_gmax", 0.30, 0.70), ("log_gsyn", 0.25, 0.60)):
        site = SITES[name]
        delta = torch.as_tensor(rng.normal(0, sigma, prior[site].shape).clip(-cap, cap), dtype=truth[site].dtype, device=device)
        truth[site] = ((truth[site] + delta).clamp(-0.090, 0.025) if name == "e_rev" else truth[site] * delta.exp())
    n = model.neuron_dim
    sources = np.r_[-1, np.arange(n)]
    clean = rollout(model, truth, sources, device)
    prior_y = rollout(model, prior, sources, device)
    stim_kernel = lambda y: y[1:, PRE:PRE + WINDOW] - y[:1, PRE:PRE + WINDOW]
    eligible = eligible_trials(data["obs_mask"])
    training = recording_support(stim, worms, eligible, split["train"])
    testing = recording_support(stim, worms, eligible, split["test"])
    syn = model.decoder.model.synapse
    adj = syn.adjacency_matrix(n).astype(bool)
    np.fill_diagonal(adj, False)
    _, _, _, classes = _build_intact_edge_class_masks()
    if not np.array_equal(syn.Wicks_SRC, classes["wicks_src"]) or not np.array_equal(syn.Wicks_DST, classes["wicks_dst"]):
        raise ValueError("anatomical NT classes have different chemical edge ordering")
    gt = {f"truth_{k}": v for k, v in parameter_arrays(truth).items()}
    base = {f"prior_{k}": v for k, v in parameter_arrays(prior).items()}
    out.mkdir(parents=True, exist_ok=True)
    truth_path = out / "truth.npz"
    np.savez_compressed(truth_path, **gt, **base, truth_positive=polarity(model, truth),
                        prior_positive=polarity(model, prior), clean=clean, clean_kernel=stim_kernel(clean),
                        prior_kernel=stim_kernel(prior_y), train_support=training, test_support=testing, adjacency=adj,
                        chem_src=np.asarray(syn.Wicks_SRC), chem_dst=np.asarray(syn.Wicks_DST),
                        chem_class=classes["wicks_nt_class"],
                        gap_src=np.asarray(syn.Gap_Junction_SRC), gap_dst=np.asarray(syn.Gap_Junction_DST))
    del model
    real_mask = data.pop("obs_mask")
    del data["y"]
    full_mask = np.ones_like(real_mask)
    weights, filled, n_filled = fit_noise(data["noise_scale"], real_mask, worms, split["train"])
    data["noise_scale"] = weights
    data["provenance_json"] = np.array([json.dumps({**json.loads(str(data["provenance_json"][0])),
                                                   "diagnostic": "randi_observation_limit_same_truth"})])
    noise = np.random.default_rng(NOISE_SEED).standard_normal(real_mask.shape, dtype=np.float32)
    recipe = {"low": np.float32(LOW_NOISE), "randi": np.hypot(weights, np.float32(RANDI_FLOOR))[:, None, :]}
    hashes = {}
    paired_hashes = {}
    for level, sigma in recipe.items():
        generated = np.multiply(noise, sigma)
        for i in range(0, len(stim), 128):
            sl = slice(i, i + 128)
            generated[sl] += clean[stim[sl] + 1]
        paired_hashes[level] = hashlib.sha256(generated[real_mask].tobytes()).hexdigest()
        for mask_type, mask in (("full", full_mask), ("actual", real_mask)):
            if mask_type == "actual":
                np.copyto(generated, 0., where=~mask)
                if hashlib.sha256(generated[real_mask].tobytes()).hexdigest() != paired_hashes[level]:
                    raise ValueError("masking changed the observed synthetic data")
            name = f"{mask_type}_{level}"
            path = out / f"{name}.npz"
            np.savez(path, **data, y=generated, obs_mask=mask)
            hashes[name] = digest(path)
            print(f"RECOVERY_INPUT_READY {name}", flush=True)
    anatomy = {name: digest(model_repo / name) for name in (
        "data/CElegansNeuronTables.xls", "data/herm_full_edgelist.csv", "data/edgelist_NP.csv",
        "data/edgelist_MA.csv", "pumpprobe/pumpprobe/aconnectome_ids.txt",
    )}
    path = out / "plan.json"
    publish(path, {"runner_sha256": digest(Path(__file__).resolve()), "cache_sha256": CACHE_SHA256,
                   "source_sha256": source, "anatomy_sha256": anatomy, "split_sha256": split_hashes,
                   "teacher_sha256": digest(ckpt), "truth_sha256": digest(truth_path), "data_sha256": hashes,
                   "teacher_absent_sites_set_to_prior": absent, "teacher_scalar_sites_broadcast": broadcast,
                   "common_actual_entries_sha256": paired_hashes, "cells": CELLS, "fold": 0, "epochs": EPOCHS,
                   "weights": "same imputed Randi likelihood noise scale in all cells; global obs_sigma still learned",
                   "noise": {"low_sigma": LOW_NOISE, "randi_floor": RANDI_FLOOR, "imputed_sigma": filled,
                             "imputed_trial_neuron_fraction": n_filled / weights.size,
                             "distribution": "independent Gaussian multipliers shared across all four cells"},
                   "coverage": {"full": 1., "actual": float(real_mask.mean())}, "fit_flags": FIT_FLAGS,
                   "seeds": {"fit": FIT_SEED, "truth_jitter": TRUTH_SEED, "noise": NOISE_SEED},
                   "metrics": "1-MSE(fit,truth)/MSE(prior,truth); clean common test kernels and synthetic parameters",
                   "accelerator": torch.cuda.get_device_name(0), "torch": str(torch.__version__)})
    print(f"RECOVERY_PLAN_SEALED {digest(path)}", flush=True)


def skill(pred, true, prior):
    if pred.shape != true.shape or prior.shape != true.shape or not true.size or not np.isfinite(pred).all():
        raise ValueError("invalid comparison against synthetic truth")
    e = float(np.mean(np.square(pred - true, dtype=np.float64)))
    pe = float(np.mean(np.square(prior - true, dtype=np.float64)))
    return {"fit_rmse": math.sqrt(e), "prior_rmse": math.sqrt(pe),
            "skill_vs_prior": 1. - e / pe if pe > 1e-24 else None, "n": int(true.size)}


def sign_score(pred, true):
    pos, neg = int(true.sum()), int((~true).sum())
    balanced = (float(pred[true].mean()) + float((~pred[~true]).mean())) / 2 if pos and neg else None
    return {"accuracy": float(np.mean(pred == true)), "balanced_accuracy": balanced, "positive": pos, "negative": neg}


def scored_fit(ckpt, truth_path, device):
    from scipy.stats import spearmanr
    from tools.audit_5fold_mechanisms import _extract_posterior_median_sample, _load_hoff_or_c4_model

    model, _ = _load_hoff_or_c4_model(str(ckpt), shuffle_seed=None, device=device)
    if model.decoder.latent_ssm is not None:
        raise ValueError("stage-one recovery must not use an observer")
    params = _extract_posterior_median_sample(model)
    estimates = parameter_arrays(params)
    prediction = rollout(model, params, np.r_[-1, np.arange(model.neuron_dim)], device)
    pred_kernel = (prediction[1:, PRE:PRE + WINDOW] - prediction[:1, PRE:PRE + WINDOW]).transpose(0, 2, 1)
    fitted_sign = polarity(model, params)
    with np.load(truth_path, allow_pickle=False) as truth:
        n = model.neuron_dim
        targets = truth["clean_kernel"].transpose(0, 2, 1)
        prior = truth["prior_kernel"].transpose(0, 2, 1)
        support = truth["train_support"]
        adj = truth["adjacency"]
        observed = adj & (truth["test_support"] > 0)
        subsets = {"observed_1hop": observed, "high_train_support_1hop": observed & (support >= TRAIN_WORMS)}
        kernels = {name: {**skill(pred_kernel[sel], targets[sel], prior[sel]), "pairs": int(sel.sum())} for name, sel in subsets.items()}
        metrics = {}
        for key, pred in estimates.items():
            sr, ds = (truth[f"gap_{d}"] for d in ("src", "dst")) if key == "log_gsyn" else (truth[f"chem_{d}"] for d in ("src", "dst"))
            syn = model.decoder.model.synapse
            order = (syn.Gap_Junction_SRC, syn.Gap_Junction_DST) if key == "log_gsyn" else (syn.Wicks_SRC, syn.Wicks_DST)
            if not np.array_equal(sr, order[0]) or not np.array_equal(ds, order[1]) or adj.shape != (n, n):
                raise ValueError(f"checkpoint edge ordering changed: {key}")
            x, ref = truth[f"truth_{key}"], truth[f"prior_{key}"]
            count = np.maximum(support[sr, ds], support[ds, sr]) if key == "log_gsyn" else support[sr, ds]
            classes = {"all": np.ones_like(count, dtype=bool), "no_direct_support": count == 0,
                       "low_support": (count > 0) & (count < TRAIN_WORMS), "high_support": count >= TRAIN_WORMS}
            if key == "e_rev":
                for cid, nt in enumerate(("ACh", "Glu", "GABA", "other")):
                    category = truth["chem_class"] == cid
                    classes[f"nt_{nt}"] = category
                    classes[f"nt_{nt}_high_support"] = category & (count >= TRAIN_WORMS)
            metrics[key] = {}
            for group, sel in classes.items():
                if not np.any(sel):
                    metrics[key][group] = {"n": 0}
                    continue
                a, b, c = pred[sel], x[sel], ref[sel]
                r = float(spearmanr(a - c, b - c).statistic) if np.ptp(a - c) > 0 and np.ptp(b - c) > 0 and len(a) > 2 else None
                metrics[key][group] = {**skill(a, b, c), "spearman_prior_residual": r}
                if key == "e_rev":
                    ts = truth["truth_positive"][sel]
                    metrics[key][group]["polarity"] = {"fit": sign_score(fitted_sign[sel], ts),
                                                        "prior": sign_score(truth["prior_positive"][sel], ts)}
    return {"common_clean_test_kernels": kernels, "synthetic_parameters": metrics}


def train(out, archive_root, model_repo, cell):
    import torch

    plan_path = out / "plan.json"
    plan = read_json(plan_path)
    dig = digest(plan_path)
    data = out / f"{cell}.npz"
    truth = out / "truth.npz"
    split = archive_root / "archives/fold0/training/fold_0.json"
    if (plan["runner_sha256"] != digest(Path(__file__).resolve()) or plan["data_sha256"][cell] != digest(data)
            or plan["truth_sha256"] != digest(truth) or plan["split_sha256"][0] != digest(split)
            or any(digest(model_repo / n) != sha for n, sha in (plan["source_sha256"] | plan["anatomy_sha256"]).items())):
        raise ValueError("recovery fit inputs differ from sealed plan")
    fitted = out / f"fit_{cell}"
    if fitted.exists():
        raise FileExistsError(f"{fitted}: refuse to overwrite prior fit evidence")
    print(f"RECOVERY_FIT_START {cell}", flush=True)
    start = time.monotonic()
    cmd = [sys.executable, "-u", str(model_repo / "pyro_svi_vae.py"), str(EPOCHS), str(EPOCHS),
           "--source", "randi", "--dataset-cache", str(data), "--split-file", str(split),
           "--pre-vols", str(PRE), "--post-vols", str(POST), "--dt-obs", str(DT), "--seed", str(FIT_SEED),
           "--snapshot-dir", str(fitted), *FIT_FLAGS]
    subprocess.run(cmd, cwd=model_repo, check=True)
    ckpt = fitted / f"vae_epoch_{EPOCHS}.pt"
    result = scored_fit(ckpt, truth, torch.device("cuda"))
    publish(out / f"{cell}.json", {"cell": cell, "plan_sha256": dig, "checkpoint_sha256": digest(ckpt),
                                  "seconds": round(time.monotonic() - start, 2), **result})
    print(f"RECOVERY_FIT_SAVED {cell}", flush=True)


def merge(out):
    plan_path = out / "plan.json"
    plan = read_json(plan_path)
    sha = digest(plan_path)
    results = {cell: read_json(out / f"{cell}.json") for cell in CELLS}
    if plan["cells"] != list(CELLS) or any(r["cell"] != cell or r["plan_sha256"] != sha for cell, r in results.items()):
        raise ValueError("incomplete or mismatched four-cell grid")

    def compare(path):
        metrics = {}
        for cell, row in results.items():
            for key in path:
                row = row[key]
            metrics[cell] = row["skill_vs_prior"]
        f, g, a, b = (metrics[k] for k in CELLS)
        return {"skills": metrics, "mask_penalty_low": f - a, "mask_penalty_randi": g - b,
                "noise_penalty_full": f - g, "noise_penalty_actual": a - b,
                "mask_by_noise_interaction": (f - a) - (g - b),
                "full_low_to_actual_randi_loss": f - b, "remaining_full_low_error_vs_prior": 1 - f}

    contrasts = {key: compare(("common_clean_test_kernels", key))
                 for key in ("observed_1hop", "high_train_support_1hop")}
    contrasts.update({key: {g: compare(("synthetic_parameters", key, g)) for g in ("all", "high_support")}
                      for key in SITES})
    publish(out / "recovery_summary.json", {"plan_sha256": sha, "plan": plan, "fits": results, "contrasts": contrasts})
    print("RECOVERY_GRID_COMPLETE", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-root", type=Path, default=Path("/root/autodl-tmp"))
    p.add_argument("--model-repo", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--fit", choices=CELLS)
    group.add_argument("--merge", action="store_true")
    args = p.parse_args()
    out, repo, root = args.out_dir.resolve(), args.model_repo.resolve(), args.archive_root.resolve()
    if args.merge:
        merge(out)
        return
    import torch
    if not torch.cuda.is_available():
        p.error("a working accelerator is required for the matched Stage-1 fit")
    load_model_tree(repo)
    if args.prepare:
        prepare(out, root, repo)
    else:
        train(out, root, repo, args.fit)


if __name__ == "__main__":
    main()
