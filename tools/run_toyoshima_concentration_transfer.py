#!/usr/bin/env python3
"""Rerun Exp 2.2 with direction-preserving NaCl input and the frozen Phase 11 models."""

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ENCODINGS = ("envelope", "concentration")
# Checkpoint label, graph seed, and whether to ablate all coupling.
TOPOLOGIES = {
    "intact": ("seed42_intact", None, False),
    "disjoint": ("seed42_shuffle7", 7, False),
    "zero": ("seed42_intact", None, True),
}
FOLDS = range(3)
EPOCHS, LR, BATCH = 50, 0.02, 32
PRE, POST, DT = 10, 60, 0.5
SENSORY_WINDOW = 20  # 0–10 s; fixed before test scoring.
PROBE_NEURONS = ("ASEL", "ASER", "ASHL", "ASHR", "AWCL", "AWCR")
PLATEAUS = {"down": (50., 25.), "up": (25., 50.)}
WIRED = ("decoder.model.synapse.wicks.g_max", "decoder.model.synapse.general.g_syn")
MODULATED = tuple(f"decoder.model.synapse.{name}" for name in ("extrasyn_np_gain", "extrasyn_ma_gain", "extrasyn_gain"))


def physical_nacl(meta, pre: int, post: int, dt: float) -> torch.Tensor:
    """Build measured plateaus in mM, with no neuron-specific stimulus features."""
    levels = []
    for row in meta:
        direction = row["polarity"]
        if direction != ("down" if int(row["event_idx"]) % 2 == 0 else "up"):
            raise ValueError("NaCl direction conflicts with the recorded event index")
        duration = float(row["step_duration_s"])
        if not math.isfinite(duration) or round(duration / dt) < post:
            raise ValueError("a subsequent NaCl switch falls within the prediction window")
        levels.append(PLATEAUS[direction])
    before, after = torch.tensor(levels, dtype=torch.float32).unbind(1)
    return torch.cat((before[:, None].expand(-1, pre), after[:, None].expand(-1, post)), dim=1)


def relative_nacl(concentration: torch.Tensor) -> torch.Tensor:
    # The frozen decoder receives evoked current. In the original zero-initialized
    # filter this coordinate is equivalent to an adaptation state at c(0) and a
    # low-pass state at its tonic equilibrium, with the tonic current subtracted.
    return (concentration - concentration[:, :1]) / 25.


def masked_mean(values, mask, axis):
    return np.where(mask, values, 0.).sum(axis=axis, dtype=np.float64) / mask.sum(axis=axis).clip(min=1)


def recording_contrasts(observed, predicted, mask, rec_ids, directions, probes):
    """Compare up-minus-down GCaMP, with independent recordings as the scoring units."""
    obs_ev = observed[:, PRE:PRE + SENSORY_WINDOW] - masked_mean(observed[:, :PRE], mask[:, :PRE], 1)[:, None]
    pred_ev = predicted[:, PRE:PRE + SENSORY_WINDOW] - masked_mean(predicted[:, :PRE], mask[:, :PRE], 1)[:, None]
    post_mask = mask[:, PRE:PRE + SENSORY_WINDOW]
    supported = (mask[:, :PRE].sum(axis=1) >= 3) & (post_mask.sum(axis=1) >= SENSORY_WINDOW // 2)
    obs_means, pred_means = (masked_mean(x, post_mask, 1) for x in (obs_ev, pred_ev))
    rows = []
    for rec in np.unique(rec_ids):
        rec_mask = rec_ids == rec
        for neuron, idx in probes.items():
            down = rec_mask & (directions == "down") & supported[:, idx]
            up = rec_mask & (directions == "up") & supported[:, idx]
            if min(down.sum(), up.sum()) < 2:
                continue
            rows.append({"recording": int(rec), "neuron": neuron, "down_trials": int(down.sum()),
                         "up_trials": int(up.sum()), "observed_down": float(obs_means[down, idx].mean()),
                         "observed_up": float(obs_means[up, idx].mean()), "predicted_down": float(pred_means[down, idx].mean()),
                         "predicted_up": float(pred_means[up, idx].mean())})
    return rows


def score_contrasts(rows):
    by_rec = {}
    for row in rows:
        obs = row["observed_up"] - row["observed_down"]
        pred = row["predicted_up"] - row["predicted_down"]
        signs = None if abs(obs) < 1e-7 else 0.5 if abs(pred) < 1e-7 else float(obs * pred > 0)
        by_rec.setdefault(row["recording"], []).append(((pred - obs) ** 2, signs))
    if not by_rec:
        raise ValueError("no supported held-out up/down sensory contrasts")
    errors = [statistics.mean(err for err, _ in values) for values in by_rec.values()]
    signs = [statistics.mean(s for _, s in values if s is not None)
             for values in by_rec.values() if any(s is not None for _, s in values)]
    if not signs:
        raise ValueError("all measured sensory direction contrasts are zero")
    return {"contrast_rmse": math.sqrt(statistics.mean(errors)), "sign_agreement": statistics.mean(signs),
            "recordings_with_support": len(by_rec), "recording_neuron_pairs": len(rows)}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, record) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def prepare(archive_root: Path, model_repo: Path):
    lock = ROOT / "report/data/phase11"
    reference = read_json(lock / "execution_provenance.json")
    audited = read_json(lock / "toyoshima_input_audit.json")
    files = ("c302.py", "vae.py", "utils.py", "pyro_svi_c302.py", "tools/audit_5fold_mechanisms.py")
    source = {name: digest(model_repo / name) for name in files}
    for name, sha256 in source.items():
        if sha256 != reference["runner_and_source_sha256"][name]:
            raise ValueError(f"Phase 11 source mismatch: {name}")
    anatomy = {name: digest(model_repo / name) for name in (
        "data/CElegansNeuronTables.xls", "data/herm_full_edgelist.csv", "data/edgelist_NP.csv",
        "data/edgelist_MA.csv", "pumpprobe/pumpprobe/aconnectome_ids.txt",
    )}
    sys.path.insert(0, str(model_repo))
    from utils import RandiTrialDataset

    cache = archive_root / "caches" / audited["cache"]["name"]
    cache_sha = digest(cache)
    if cache_sha != audited["cache"]["sha256"]:
        raise ValueError("Toyoshima cache does not match Phase 11")
    ds = RandiTrialDataset.load(str(cache))
    if len(ds) != 582 or ds.y.shape[1] != PRE + POST or not torch.allclose(ds.dts, torch.full_like(ds.dts, DT)):
        raise ValueError("Toyoshima dataset does not match the locked time grid")
    legacy = (ds.stim_inputs.abs().amax(dim=-1) > 0).float()
    conc = physical_nacl(ds.meta, PRE, POST, DT)
    dirs = np.array([row["polarity"] for row in ds.meta])
    recs = np.array([row["rec_id"] for row in ds.meta])
    commands = {"envelope": legacy, "concentration": relative_nacl(conc)}
    for name, command in commands.items():
        if torch.count_nonzero(command[:, :PRE]) or command.unique(dim=0).shape[0] != (1 if name == "envelope" else 2):
            raise ValueError(f"unexpected pre-stimulus state or input waveforms: {name}")
    splits, checkpoints, entries = [], [], []
    for fold in FOLDS:
        path = archive_root / "r3_toyoshima" / f"fold_{fold}.json"
        sha256 = digest(path)
        if sha256 != reference["locked_split_sha256"][f"r3_toyoshima/{path.name}"]:
            raise ValueError(f"Toyoshima Fold {fold} differs from Phase 11")
        split = read_json(path)
        groups = [set(recs[split[role]]) for role in ("train", "val", "test")]
        if sum(map(len, groups)) != len(set.union(*groups)) or any(set(dirs[idx]) != set(PLATEAUS) for idx in split.values()):
            raise ValueError(f"overlapping recordings or missing stimulus direction in Fold {fold}")
        r = read_json(archive_root / f"p9c_confirm_f{fold}/p9c_confirm_f{fold}_summary.json")["records"]
        cells = {label: Path(r[label]["c4_ckpts"]["8"]) for label in ("seed42_intact", "seed42_shuffle7")}
        splits.append(split)
        checkpoints.append(cells)
        entries.append({"fold": fold, "split_sha256": sha256, "test_recordings": len(groups[-1]),
                        "test_trials": len(split["test"]), "seed": 42 + fold,
                        "checkpoints": {label: {"path": str(p), "sha256": digest(p)} for label, p in cells.items()}})
    test_indices = sorted(i for split in splits for i in split["test"])
    if test_indices != list(range(len(ds))):
        raise ValueError("held-out trial sets must partition the cache")
    plan = {"experiment": "exp22_concentration_transfer", "runner_sha256": digest(Path(__file__)),
            "source_sha256": source, "anatomy_sha256": anatomy, "cache_sha256": cache_sha, "folds": entries,
            "epochs": EPOCHS, "lr": LR, "batch_size": BATCH, "dt_s": DT, "pre_vols": PRE, "post_vols": POST,
            "input": {"physical_plateaus_mm": PLATEAUS, "transduction_units_mm": 25.,
                      "waveforms": {name: cmd.unique(dim=0).shape[0] for name, cmd in commands.items()},
                      "trials_by_direction": {d: int((dirs == d).sum()) for d in PLATEAUS}},
            "sensory_check": {"neurons": PROBE_NEURONS, "window_s": [0, SENSORY_WINDOW * DT],
                              "rule": "Intact concentration contrast RMSE smaller than intact envelope in >=2 folds and mean sign agreement >0.5"},
            "downstream_check": "Intact concentration 1-hop R² >0 and greater than both controls on fold macro; greater than both in >=2 folds",
            "torch": str(torch.__version__), "accelerator": torch.cuda.get_device_name(0)}
    # Normalize tuples before equality comparisons with the frozen manifest.
    return json.loads(json.dumps(plan)), ds, commands, splits, checkpoints


def fit_cell(ds, command, split, checkpoint, topology, adj, sens_idx, probes, device, seed, epochs=EPOCHS):
    import c302
    import pyro
    from sklearn.metrics import r2_score
    from tools.audit_5fold_mechanisms import _extract_posterior_median_sample, _load_hoff_or_c4_model
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, TensorDataset

    _, shuffle, zero = TOPOLOGIES[topology]
    pyro.set_rng_seed(seed)
    model, _ = _load_hoff_or_c4_model(str(checkpoint), shuffle_seed=shuffle, device=device)
    decoder = model.decoder
    graph = decoder.model.synapse.adjacency_matrix(model.neuron_dim).astype(bool)
    if (shuffle is None and not np.array_equal(graph, adj)) or (shuffle is not None and np.any(graph & adj)):
        raise ValueError(f"checkpoint graph does not match {topology}")
    frozen = _extract_posterior_median_sample(model)
    decoder.latent_ssm = None
    decoder.pre_vols = PRE
    for key in (*WIRED, *MODULATED):
        if key in WIRED and key not in frozen:
            raise ValueError(f"missing frozen conductance: {key}")
        if zero and key in frozen:
            frozen[key] = torch.zeros_like(frozen[key])
    model.requires_grad_(False)
    n = model.neuron_dim
    sensory = c302.SensoryTransductionLayer(n_neurons=n, sensory_indices=sens_idx).to(device)
    log_gain, offset = (nn.Parameter(torch.zeros(n, device=device)) for _ in range(2))
    gain_key, offset_key = "decoder.gcamp.gain", "decoder.gcamp.offset"
    params = [*sensory.parameters(), log_gain, offset]
    opt = torch.optim.Adam(params, lr=LR)

    def predict(c, y, m):
        current = sensory(c, dt=DT)
        conditioned = dict(frozen)
        conditioned[gain_key] = frozen[gain_key] * log_gain.clamp(-2.5, 2.5).exp()
        conditioned[offset_key] = frozen[offset_key] + offset.clamp(-2., 2.)
        with decoder._pyro_context, pyro.poutine.condition(data=conditioned):
            return decoder._rollout(torch.zeros_like(current), None, DT, pre_stim_obs=y[:, :PRE],
                                    pre_stim_mask=m[:, :PRE], return_trajectories=False,
                                    _skip_idle_pre=False, background_current=current)[0]

    sens = np.zeros(n, dtype=bool)
    sens[sens_idx] = True
    hop1 = adj[sens].any(axis=0) & ~sens
    if not np.any(hop1):
        raise ValueError("no non-sensory one-hop targets in the intact scoring graph")
    train = split["train"]
    loader = DataLoader(TensorDataset(command[train], ds.y[train], ds.obs_mask[train]), batch_size=BATCH,
                        shuffle=True, generator=torch.Generator().manual_seed(seed))

    def evaluate(indices, test=False):
        y, m = ds.y[indices], ds.obs_mask[indices]
        with torch.no_grad():
            fitted = torch.cat([predict(x.to(device), yy.to(device), mm.to(device)).cpu()
                                for x, yy, mm in zip(command[indices].split(64), y.split(64), m.split(64))]).numpy()
        observed, mask = y.numpy(), m.numpy()
        y_ev, p_ev = (x[:, PRE:] - masked_mean(x[:, :PRE], mask[:, :PRE], 1)[:, None] for x in (observed, fitted))
        post_mask = mask[:, PRE:]

        def score(stratum):
            valid = post_mask & stratum[None, None, :]
            yt, yp = y_ev[valid], p_ev[valid]
            if yt.size < 10 or not np.isfinite(yp).all():
                raise ValueError("invalid held-out stratum")
            r = float(np.corrcoef(yt, yp)[0, 1]) if min(yt.std(), yp.std()) > 1e-8 else 0.
            return {"r2": float(r2_score(yt, yp)), "r": r, "n_obs": int(yt.size)}

        if not test:
            return score(~sens)["r"]
        rows = recording_contrasts(observed, fitted, mask, np.array([ds.meta[i]["rec_id"] for i in indices]),
                                   np.array([ds.meta[i]["polarity"] for i in indices]), probes)
        return {"sensory_directions": score_contrasts(rows), "sensory_direction_rows": rows,
                "sensory": score(sens), "non_sensory_1hop": score(hop1), "non_sensory_all": score(~sens)}

    validation = {}
    best = -math.inf
    for epoch in range(1, epochs + 1):
        for c, y, m in loader:
            c, y, m = c.to(device), y.to(device), m.to(device)
            opt.zero_grad(set_to_none=True)
            pred = predict(c, y, m)
            loss = F.smooth_l1_loss(pred[m], y[m], beta=0.1)
            p_ev = pred[:, PRE:] - pred[:, :PRE].mean(dim=1, keepdim=True)
            y_ev = y[:, PRE:] - y[:, :PRE].mean(dim=1, keepdim=True)
            post_mask = m[:, PRE:]
            loss = loss + 1.5 * F.smooth_l1_loss(p_ev[post_mask], y_ev[post_mask], beta=0.1)
            loss = loss + 1e-3 * (log_gain.square().mean() + offset.square().mean())
            loss.backward()
            nn.utils.clip_grad_norm_(params, 5., error_if_nonfinite=True)
            opt.step()
        if epoch % 10 == 0 or epoch == epochs:
            val = evaluate(split["val"])
            validation[str(epoch)] = val
            print(f"VALIDATION epoch={epoch} non_sensory_r={val:.7f}", flush=True)
            if val > best:
                best = val
                selected = epoch
                best_params = [p.detach().clone() for p in params]
    with torch.no_grad():
        for value, saved in zip(params, best_params):
            value.copy_(saved)
    if any(p.grad is not None for p in model.parameters()):
        raise RuntimeError("a frozen Randi parameter received a gradient")
    return {"selected_epoch": selected, "validation_non_sensory_r": validation,
            "held_out": evaluate(split["test"], test=True)}


def cells_for(fold):
    return [(encoding, topology, f"fold{fold}_{encoding}_{topology}.json")
            for encoding in ENCODINGS for topology in TOPOLOGIES]


def merge(out: Path):
    plan = read_json(out / "plan.json")
    run_id = digest(out / "plan.json")
    folds = {}
    for fold in FOLDS:
        results = {}
        for encoding, topology, file in cells_for(fold):
            cell = read_json(out / file)
            if (cell["fold"], cell["encoding"], cell["topology"], cell["plan_sha256"]) != (fold, encoding, topology, run_id):
                raise ValueError(f"mismatched result: {file}")
            results.setdefault(encoding, {})[topology] = cell
        folds[f"fold{fold}"] = results

    def held_out(encoding, topology):
        return [fold[encoding][topology]["held_out"] for fold in folds.values()]

    macro = {}
    r2 = {}
    for encoding in ENCODINGS:
        macro[encoding] = {}
        r2[encoding] = {}
        for topology in TOPOLOGIES:
            records = held_out(encoding, topology)
            r2[encoding][topology] = [r["non_sensory_1hop"]["r2"] for r in records]
            macro[encoding][topology] = {
                "sensory_evoked_r": statistics.mean(r["sensory"]["r"] for r in records),
                "sensory_contrast_rmse": statistics.mean(r["sensory_directions"]["contrast_rmse"] for r in records),
                "sensory_contrast_sign_agreement": statistics.mean(r["sensory_directions"]["sign_agreement"] for r in records),
                "non_sensory_1hop_r2": statistics.mean(r2[encoding][topology]),
            }
    candidate = macro["concentration"]["intact"]
    wins_sensory = sum(a["sensory_directions"]["contrast_rmse"] < b["sensory_directions"]["contrast_rmse"]
                       for a, b in zip(held_out("concentration", "intact"), held_out("envelope", "intact")))
    sensory_pass = wins_sensory >= 2 and candidate["sensory_contrast_sign_agreement"] > 0.5
    comparisons = r2["concentration"]
    wins_topology = sum(i > max(d, z) for i, d, z in zip(comparisons["intact"], comparisons["disjoint"], comparisons["zero"]))
    downstream_pass = wins_topology >= 2 and candidate["non_sensory_1hop_r2"] > max(
        0., *(macro["concentration"][t]["non_sensory_1hop_r2"] for t in ("disjoint", "zero")))
    write_json(out / "summary.json", {"plan": plan, "plan_sha256": run_id, "fits": 18, "per_fold": folds, "macro": macro,
                                     "sensory_check": {"passed": sensory_pass, "folds_with_lower_contrast_rmse": wins_sensory},
                                     "downstream_check": {"passed": downstream_pass, "folds_beating_both_controls": wins_topology},
                                     "advance": sensory_pass and downstream_pass})
    print(f"TRANSFER_COMPLETE sensory_pass={sensory_pass} downstream_pass={downstream_pass}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, default=Path("/root/autodl-tmp"))
    parser.add_argument("--model-repo", type=Path, required=True, help="Source tree matching the Phase 11 execution manifest")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--fold", choices=FOLDS, type=int)
    group.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    out = args.out_dir.resolve()
    if args.merge:
        merge(out)
        return
    if not torch.cuda.is_available():
        parser.error("a working accelerator is required for the matched Phase 11 run")
    model_repo, archive_root = args.model_repo.resolve(), args.archive_root.resolve()
    os.chdir(model_repo)  # The archived connectome loader uses repo-relative anatomy paths.
    plan, ds, inputs, splits, checkpoints = prepare(archive_root, model_repo)
    if args.preflight:
        out.mkdir(parents=True, exist_ok=True)
        if (out / "plan.json").is_file() and read_json(out / "plan.json") != plan:
            raise ValueError("output directory contains a different experiment plan")
        write_json(out / "plan.json", plan)
        print("TRANSFER_PREFLIGHT " + json.dumps(plan["input"]), flush=True)
        return
    if plan != read_json(out / "plan.json"):
        raise ValueError("runtime inputs no longer match the frozen experiment plan")
    from c302 import canonical_amphid_indices
    from tools.audit_5fold_mechanisms import _build_intact_edge_class_masks

    adj = _build_intact_edge_class_masks()[0].astype(bool)
    sensory_idx, names = canonical_amphid_indices(str(model_repo / "pumpprobe/pumpprobe/aconnectome_ids.txt"))
    neuron_ids = dict(zip(names, sensory_idx))
    probes = {name: neuron_ids[name] for name in PROBE_NEURONS}
    fold = args.fold
    run_id = digest(out / "plan.json")
    for encoding, topology, file in cells_for(fold):
        target = out / file
        if target.exists():
            saved = read_json(target)
            if (saved["fold"], saved["encoding"], saved["topology"], saved["plan_sha256"]) != (fold, encoding, topology, run_id):
                raise ValueError(f"existing file does not match the experiment: {file}")
            continue
        tag = f"fold={fold} encoding={encoding} topology={topology}"
        print(f"TRANSFER_START {tag}", flush=True)
        tic = time.monotonic()
        result = fit_cell(ds, inputs[encoding], splits[fold], checkpoints[fold][TOPOLOGIES[topology][0]],
                          topology, adj, sensory_idx, probes, torch.device("cuda"), seed=plan["folds"][fold]["seed"])
        write_json(target, {"fold": fold, "encoding": encoding, "topology": topology, "plan_sha256": run_id,
                            "wall_s": round(time.monotonic() - tic, 2), **result})
        print(f"TRANSFER_SAVED {tag}", flush=True)


if __name__ == "__main__":
    main()
