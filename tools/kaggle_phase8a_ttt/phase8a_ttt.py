#!/usr/bin/env python3
"""Run missing Phase 8A TTT modes and build the final summary."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORK = Path("/kaggle/working")
REPO = WORK / "repo"
OUT = WORK / "phase8a_ttt"
SCRIPT = Path(__file__).resolve()


def find_input_dir() -> Path:
    candidates = [
        Path("/kaggle/input/glowing-journey-phase8a-ttt-inputs"),
        Path("/kaggle/input/datasets/robinlu2001/glowing-journey-phase8a-ttt-inputs"),
    ]
    for candidate in candidates:
        if (candidate / "intact_seed44_observer.pt").is_file():
            return candidate
    matches = list(Path("/kaggle/input").rglob("intact_seed44_observer.pt"))
    if matches:
        return matches[0].parent
    raise FileNotFoundError("TTT input dataset not found under /kaggle/input")


def setup_repo(inp: Path) -> None:
    if REPO.exists():
        shutil.rmtree(REPO, ignore_errors=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/luyanaa/glowing-journey.git", str(REPO)],
        check=True,
    )
    (REPO / "pumpprobe/pumpprobe").mkdir(parents=True, exist_ok=True)
    shutil.copy2(inp / "aconnectome_ids.txt", REPO / "pumpprobe/pumpprobe/aconnectome_ids.txt")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "pyro-ppl", "xlrd", "openpyxl", "torchinfo"],
        check=True,
    )
    OUT.mkdir(parents=True, exist_ok=True)


def ttt_command(inp: Path, mode: str, out: Path) -> list[str]:
    cmd = [
        sys.executable,
        "tools/eval_online_ttt.py",
        "--cache", inp / "randi_causal_pre40.npz",
        "--split-file", inp / "fold_0.json",
        "--checkpoint", inp / "intact_seed44_observer.pt",
        "--shuffle-checkpoint", inp / "shuffle7_observer.pt",
        "--shuffle-seed", "7",
        "--out", out,
        "--tier", "tier1",
        "--ttt-mode", mode,
        "--worm-latent-dim", "8",
        "--ttt-steps", "12",
        "--ttt-lr", "0.03",
        "--kl-weight", "3.0",
        "--nll-temp", "0.08",
        "--max-history", "12",
        "--substeps", "4",
        "--pre-vols", "40",
        "--num-samples", "8",
        "--no-prestim-encoder",
        "--evoked-syn-priors",
        "--direct-global-guide",
        "--dimensionless-physiology",
        "--syn-filter",
        "--per-neuron-stim-gain",
        "--latent-ssm",
        "--ssm-state-observer",
        "--ssm-min-decay", "0.90",
        "--shuffle-disjoint",
    ]
    if mode == "progressive":
        cmd[cmd.index("--ttt-mode") + 1] = "auto"
        cmd.extend(["--k-tier-schedule", "ttt_c_then_d", "--min-history", "4"])
    return [str(x) for x in cmd]


def run_ttt_worker(inp: Path, mode: str, gpu: str) -> None:
    out = OUT / f"ttt_{mode}.json"
    log_path = OUT / f"ttt_{mode}.log"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONUNBUFFERED"] = "1"
    cmd = ttt_command(inp, mode, out)
    with log_path.open("w") as log:
        log.write(">>> " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.run(
            cmd,
            cwd=str(REPO),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"TTT mode {mode} failed with rc={proc.returncode}")


def metrics_from_eval(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text())
    metrics = data["metrics"]
    keys = (
        "post_inlier_r2", "evoked_stim_r2", "evoked_hop1_r2", "evoked_hop1_r",
        "evoked_hop1_amp_ratio", "kernel_hop1_r2", "kernel_hop1_r",
        "evoked_hop2_r2", "evoked_np_only_r2",
    )
    return {key: float(metrics[key]) for key in keys}


def build_summary(inp: Path) -> None:
    observer_paths = {
        "seed42": inp / "seed42_eval16.json",
        "seed43": inp / "seed43_eval16.json",
        "seed44": inp / "seed44_eval16.json",
    }
    observer = {seed: metrics_from_eval(path) for seed, path in observer_paths.items()}
    shuffle = metrics_from_eval(inp / "shuffle_eval16.json")
    keys = list(next(iter(observer.values())))
    intact_mean = {key: statistics.mean(observer[seed][key] for seed in observer) for key in keys}
    intact_std = {key: statistics.stdev(observer[seed][key] for seed in observer) for key in keys}
    topology_delta = {key: intact_mean[key] - shuffle[key] for key in keys}

    summary = {
        "protocol": {
            "dataset": "Randi causal pre40",
            "fold": 0,
            "test_trials": 637,
            "pre_vols": 40,
            "substeps": 4,
            "observer_seeds": [42, 43, 44],
            "shuffle_seed": 7,
            "ttt_modes": ["ttt_c", "ttt_d", "progressive_ttt_c_then_d"],
        },
        "observer": {
            "intact_by_seed": observer,
            "intact_mean": intact_mean,
            "intact_std": intact_std,
            "shuffle7": shuffle,
            "intact_mean_minus_shuffle7": topology_delta,
        },
        "stability_audit": json.loads((inp / "observer_stability_filter_audit.json").read_text()),
        "ttt": {
            "phase8a_seed42_ttt_c": json.loads((inp / "p8a_ttt_c.json").read_text()),
            "phase8a_seed44_ttt_d": json.loads((OUT / "ttt_ttt_d.json").read_text()),
            "phase8a_seed44_progressive": json.loads((OUT / "ttt_progressive.json").read_text()),
        },
        "provenance": {
            "observer_seed42_eval": "seed42_eval16.json",
            "observer_seed43_eval": "seed43_eval16.json",
            "observer_seed44_eval": "seed44_eval16.json",
            "observer_shuffle_eval": "shuffle_eval16.json",
            "stability_audit": "observer_stability_filter_audit.json",
            "phase8a_ttt_c": "p8a_ttt_c.json",
        },
    }
    (OUT / "phase8a_final_summary.json").write_text(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("ttt_d", "progressive"))
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()
    inp = find_input_dir()
    if args.worker:
        run_ttt_worker(inp, args.worker, args.gpu)
        return

    print(f"Resolved input: {inp}", flush=True)
    setup_repo(inp)
    t0 = time.time()
    workers = [
        ("ttt_d", subprocess.Popen([sys.executable, str(SCRIPT), "--worker", "ttt_d", "--gpu", "0"])),
        ("progressive", subprocess.Popen([sys.executable, str(SCRIPT), "--worker", "progressive", "--gpu", "1"])),
    ]
    while any(proc.poll() is None for _, proc in workers):
        print(
            f"[t={time.time() - t0:.0f}s] "
            + " ".join(f"{name}={proc.poll()}" for name, proc in workers),
            flush=True,
        )
        time.sleep(60)
    codes = {name: proc.returncode for name, proc in workers}
    if any(code != 0 for code in codes.values()):
        raise RuntimeError(f"TTT workers failed: {codes}")

    for name in ("ttt_d", "progressive"):
        shutil.copy2(OUT / f"ttt_{name}.json", WORK / f"phase8a_{name}.json")
    build_summary(inp)
    shutil.copy2(OUT / "phase8a_final_summary.json", WORK / "phase8a_final_summary.json")
    with tarfile.open(WORK / "phase8a_final_results_light.tgz", "w:gz") as archive:
        for path in OUT.rglob("*"):
            if path.is_file():
                archive.add(path, arcname=path.relative_to(OUT))
    with tarfile.open(WORK / "phase8a_final_results_full.tgz", "w:gz") as archive:
        archive.add(OUT, arcname=OUT.name)
    (WORK / "PHASE8A_FINAL_SUMMARY_DONE").write_text(
        f"wall_s={time.time() - t0:.1f}\nttt_d=complete\nprogressive=complete\n"
    )
    print(f"=== PHASE 8A FINAL TTT SUMMARY COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
