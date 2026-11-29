#!/usr/bin/env python3
"""Retrain the four intact Phase 8A observer arms on the locked WT Fold 0."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SPLIT_SHA = "3de4283c6a4a13a7bdce10b5d8babd5a8af5ca03f18c8850d1bbf20dcb9f34c0"
CACHE_SHA = "0f5a3f72f86b9b18ef0bedac8a206c609af82dc35045c430862560f3a2e71359"
IDS_SHA = "bfcde4c0ccaadce2f69f44c858caddd7c6f5b27aaac878975042b19fa3f7442d"
STAGE1_SHA = {
    42: "4fdfc032623dc02c16a33e66f8936806ed99f523178323a6a0bba7b9790d461d",
    43: "d6dea3cee5e41b59c93d575cf04cb0a406dd0bf7da05c7d0889ac01286f86a31",
    44: "9f0bc10229f30fcdd461faa2aaec672f64be9bfd5d2bb23215fd3eb8a9eccf6b",
}
ARMS = {
    "unit_on": (True, True), "unit_off": (True, False),
    "heterogeneous_on": (False, True), "heterogeneous_off": (False, False),
}
EPOCHS = (5, 10, 15)
DRAWS = 16
MODEL_FLAGS = (
    "--substeps", "4", "--pre-vols", "40", "--per-neuron-stim-gain", "--wide-amp-priors",
    "--evoked-syn-priors", "--direct-global-guide", "--dimensionless-physiology",
    "--heterogeneous-leak-gauge", "--syn-filter", "--stim-actuator", "--latent-ssm",
    "--latent-ssm-dim", "16", "--ssm-encoder", "gru", "--ssm-split-latent",
    "--ssm-artifact-dim", "8", "--ssm-variational-traj", "--ssm-smoother",
    "--ssm-state-observer", "--ssm-min-decay", "0.90", "--worm-latent-dim", "8",
)
TRAIN_FLAGS = (
    "--source", "randi", "--post-vols", "50", "--batch-size", "32", "--lr", "0.004",
    "--freeze-non-prestim", "--causal-preprocess", "--skip-test-eval",
    "--val-num-samples", str(DRAWS), "--rollout-loss-weight", "0.35",
    "--overshoot-loss-weight", "0.25", "--kernel-loss-weight", "0.5",
    "--hop1-loss-weight", "1.7", "--stim-loss-weight", "2.5",
)
PRIMARY_METRICS = (
    "evoked_hop1_r2", "evoked_hop1_amp_ratio", "evoked_hop1_r", "post_inlier_r2",
)
SECONDARY_METRICS = (
    "evoked_stim_r2", "unconnected_r2", "kernel_hop1_observed_n_pairs",
    "kernel_hop1_observed_n_latency_pairs", "kernel_hop1_observed_peak_latency_mae_s",
    "kernel_hop1_observed_auc_mae",
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: object) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def config(arm: str) -> dict[str, bool]:
    clamp, physics = ARMS[arm]
    return {"heterogeneous_leak_gauge": True, "clamp_unit_leak": clamp,
            "ssm_prestim_physics": physics}


def verify_inputs(cache: Path, split_file: Path, stage1: dict[int, Path]) -> dict:
    import numpy as np

    sources = {"cache": (cache, CACHE_SHA), "split": (split_file, SPLIT_SHA),
               "neuron_ids": (REPO / "pumpprobe/pumpprobe/aconnectome_ids.txt", IDS_SHA)}
    sources.update({f"stage1_seed{seed}": (p, STAGE1_SHA[seed]) for seed, p in stage1.items()})
    for name, (path, expected) in sources.items():
        if sha256(path) != expected:
            raise ValueError(f"{name} does not match the archived input: {path}")

    with np.load(cache, allow_pickle=False) as raw:
        meta = json.loads(str(raw["meta_json"][0]))
        if tuple(raw["stim_shape"]) != (3184, 90, 300):
            raise ValueError("unexpected WT cache dimensions")
    split = json.loads(split_file.read_text())
    if {k: len(v) for k, v in split.items()} != {"train": 2031, "val": 516, "test": 637}:
        raise ValueError("unexpected Fold-0 trial counts")
    if sorted(i for indices in split.values() for i in indices) != list(range(len(meta))):
        raise ValueError("Fold-0 trials are not a complete, disjoint partition")
    groups = {k: {int(meta[i]["rec_id"]) for i in v} for k, v in split.items()}
    if sum(map(len, groups.values())) != len(set.union(*groups.values())):
        raise ValueError("Fold-0 recording leakage across partitions")
    return {
        "sha256": {name: expected for name, (_, expected) in sources.items()},
        "trial_counts": {k: len(v) for k, v in split.items()},
        "recording_counts": {k: len(v) for k, v in groups.items()},
    }


def run_logged(command: list[str], log_path: Path, label: str) -> None:
    prefixes = ("Dataset ready", "Warm start", "Stage-2", "Epoch ", "  Val  |")
    with log_path.open("w", encoding="utf-8", buffering=1) as log:
        with subprocess.Popen(command, cwd=REPO, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as proc:
            for line in proc.stdout:
                log.write(line)
                if line.startswith(prefixes):
                    print(f"[{label}] {line.rstrip()}", flush=True)
            code = proc.wait()
    if code:
        print("\n".join(log_path.read_text().splitlines()[-45:]), file=sys.stderr, flush=True)
        raise RuntimeError(f"{label} failed (exit {code}): {log_path}")


def select_checkpoint(directory: Path) -> dict:
    rows = []
    for epoch in EPOCHS:
        record = json.loads((directory / f"metrics_epoch_{epoch}.json").read_text())
        if record["epoch"] != epoch or record["test"] != {}:
            raise ValueError(f"invalid validation-only record in {directory}, epoch {epoch}")
        row = {key: float(record["val"][key]) for key in PRIMARY_METRICS}
        if not all(map(math.isfinite, row.values())):
            raise ValueError(f"nonfinite validation metrics in {directory}, epoch {epoch}")
        rows.append({"epoch": epoch, **row})
    best_post = max(row["post_inlier_r2"] for row in rows)
    floor = best_post - 0.05 * abs(best_post)
    selected = max((row for row in rows if row["post_inlier_r2"] >= floor),
                   key=lambda row: (row["evoked_hop1_r2"], row["post_inlier_r2"], row["epoch"]))
    return {"selected_epoch": selected["epoch"], "validation_background_floor": floor,
            "validation_candidates": rows}


def verify_checkpoint(path: Path, source: Path, expected_config: dict, epoch: int) -> str:
    import torch

    start = torch.load(source, map_location="cpu", weights_only=False)["MODEL_STATE"]
    trained = torch.load(path, map_location="cpu", weights_only=False)
    if trained.get("OBSERVER_CONFIG") != expected_config or trained["EPOCHS_RUN"] != epoch:
        raise ValueError(f"unexpected observer settings or epoch in {path}")
    state = trained["MODEL_STATE"]
    changed = [key for key, value in start.items() if "obs_sigma" not in key
               and (key not in state or not torch.equal(value, state[key]))]
    if changed:
        raise ValueError(f"frozen Stage-1 state changed in {path}: {changed}")
    return sha256(path)


def summarize(results: list[dict]) -> dict:
    by_cell = {(row["seed"], row["arm"]): row["metrics"] for row in results}
    if len(results) != len(STAGE1_SHA) * len(ARMS) or set(by_cell) != {
        (seed, arm) for seed in STAGE1_SHA for arm in ARMS
    }:
        raise ValueError("factorial summary requires all twelve distinct results")

    def stats(values: dict[int, float]) -> dict:
        return {"by_seed": values, "mean": statistics.mean(values.values()),
                "sample_sd": statistics.stdev(values.values())}

    summary = {}
    for metric in PRIMARY_METRICS + SECONDARY_METRICS:
        if any(cell[metric] is None for cell in by_cell.values()):
            continue
        arm_scores = {arm: {seed: by_cell[seed, arm][metric] for seed in STAGE1_SHA} for arm in ARMS}
        u_on, u_off, h_on, h_off = (arm_scores[arm] for arm in ARMS)
        leak = {seed: ((h_on[seed] - u_on[seed]) + (h_off[seed] - u_off[seed])) / 2 for seed in STAGE1_SHA}
        phys = {seed: ((h_on[seed] - h_off[seed]) + (u_on[seed] - u_off[seed])) / 2 for seed in STAGE1_SHA}
        interaction = {seed: (h_on[seed] - u_on[seed]) - (h_off[seed] - u_off[seed]) for seed in STAGE1_SHA}
        summary[metric] = {"arms": {arm: stats(values) for arm, values in arm_scores.items()},
                           "heterogeneous_minus_unit": stats(leak), "physics_on_minus_off": stats(phys),
                           "leak_by_physics_difference_in_differences": stats(interaction)}
    return summary


def main() -> None:
    import platform

    import numpy as np
    import pyro
    import sklearn
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--split-file", required=True, type=Path)
    parser.add_argument("--stage1-dir", required=True, type=Path, help="Archived p7_s1_wired/fold0 directory")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        parser.error("one visible CUDA device is required; no CPU training fallback")
    cache, split, out = (p.resolve() for p in (args.cache, args.split_file, args.out))
    stage1 = {seed: args.stage1_dir.resolve() / f"intact_seed{seed}/vae_epoch_20.pt" for seed in STAGE1_SHA}
    data = verify_inputs(cache, split, stage1)
    source_files = ("c302.py", "pyro_svi_vae.py", "pyro_svi_c302.py", "vae.py", "tcn.py", "utils.py",
                    "tools/eval_checkpoint.py", "tools/kernel_metrics.py", "tools/run_phase8a_factorial.py",
                    "data/CElegansNeuronTables.xls", "data/herm_full_edgelist.csv",
                    "data/edgelist_NP.csv", "data/edgelist_MA.csv")
    rng = random.Random(42)
    runs = []
    for seed in STAGE1_SHA:
        arms = list(ARMS)
        rng.shuffle(arms)
        for arm in arms:
            directory = out / f"seed{seed}_{arm}"
            switches = config(arm)
            command = [sys.executable, "-u", "pyro_svi_vae.py", str(EPOCHS[-1]), str(EPOCHS[0]),
                       "--dataset-cache", str(cache), "--split-file", str(split), "--init-from", str(stage1[seed]),
                       "--snapshot-dir", str(directory), "--seed", str(seed), *MODEL_FLAGS, *TRAIN_FLAGS]
            if switches["clamp_unit_leak"]:
                command.append("--clamp-unit-leak")
            if not switches["ssm_prestim_physics"]:
                command.append("--no-ssm-prestim-physics")
            runs.append({"seed": seed, "arm": arm, "observer_config": switches,
                         "directory": directory.name, "train_command": command})

    out.mkdir(parents=True, exist_ok=False)
    start = time.time()
    plan = {"fold": 0, "inputs": data, "runs": runs, "posterior_draws": DRAWS, "eval_seed": 42,
            "source_sha256": {name: sha256(REPO / name) for name in source_files},
            "runtime": {"gpu": torch.cuda.get_device_name(0), "python": platform.python_version(),
                        "torch": torch.__version__, "cuda": torch.version.cuda,
                        "pyro": pyro.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__},
            "selection_rule": "Among epochs 5/10/15 within 5% (relative to magnitude) of that arm/seed's best validation post_inlier_r2, maximize validation evoked_hop1_r2. Tie: higher validation post_inlier_r2, then later epoch. All selections fixed before scoring test.",
            "inference": "Fold-0 descriptive; contrasts paired by training seed, not independent recordings or a topology gate."}
    write_json(out / "protocol.json", plan)
    print(f"[preflight] Fold 0 only; {len(runs)} jobs; {plan['runtime']['gpu']}; {data['trial_counts']}", flush=True)

    selections = []
    for run in runs:
        directory = out / run["directory"]
        directory.mkdir()
        print(f"[train] {directory.name}", flush=True)
        run_logged(run["train_command"], directory / "train.log", directory.name)
        selection = select_checkpoint(directory)
        epoch = selection["selected_epoch"]
        checkpoint = directory / f"vae_epoch_{epoch}.pt"
        digest = verify_checkpoint(checkpoint, stage1[run["seed"]], run["observer_config"], epoch)
        selections.append({"seed": run["seed"], "arm": run["arm"], "observer_config": run["observer_config"],
                           "checkpoint": str(checkpoint.relative_to(out)), "checkpoint_sha256": digest, **selection})
        print(f"[selected] {directory.name} epoch={epoch}", flush=True)
    write_json(out / "locked_selections.json", selections)
    print("[selection-locked] all 12 checkpoints selected without test scoring", flush=True)

    results = []
    for row in selections:
        checkpoint = out / row["checkpoint"]
        directory = checkpoint.parent
        evaluation = directory / "eval16.json"
        if sha256(checkpoint) != row["checkpoint_sha256"]:
            raise ValueError(f"selected checkpoint changed after lock: {checkpoint}")
        command = [sys.executable, "-u", "tools/eval_checkpoint.py", "--cache", str(cache),
                   "--split-file", str(split), "--checkpoint", str(checkpoint), "--out", str(evaluation),
                   "--no-prestim-encoder", "--num-samples", str(DRAWS), "--eval-seed", "42",
                   "--observed-kernels", *MODEL_FLAGS]
        run_logged(command, directory / "eval.log", f"eval/{directory.name}")
        record = json.loads(evaluation.read_text())
        if (record["observer_config"] != row["observer_config"] or record["test_trials"] != 637
                or record["num_samples"] != DRAWS or record["eval_seed"] != 42
                or record["checkpoint"] != str(checkpoint) or record["split_file"] != str(split)):
            raise ValueError(f"evaluation does not match the locked protocol: {evaluation}")
        metrics = {key: record["metrics"].get(key) for key in PRIMARY_METRICS + SECONDARY_METRICS}
        if (any(metrics[key] is None for key in PRIMARY_METRICS)
                or any(not math.isfinite(value) for value in metrics.values() if value is not None)):
            raise ValueError(f"missing primary metric or nonfinite reported score: {evaluation}")
        results.append({**row, "metrics": metrics, "eval16_sha256": sha256(evaluation)})
        print(f"[evaluated] {directory.name}", flush=True)
    write_json(out / "summary.json", {"status": "complete", "fold": 0, "runs": results,
                                      "contrasts": summarize(results), "wall_seconds": time.time() - start})
    print("[complete] all four Fold-0 arms scored at all three seeds", flush=True)


if __name__ == "__main__":
    main()
