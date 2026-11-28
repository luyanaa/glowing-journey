#!/usr/bin/env python3
"""Phase 8A continuation: finish observer seed 44 and its disjoint shuffle control."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORK = Path("/kaggle/working")
REPO = WORK / "repo"
P7 = WORK / "p7"
OUT = WORK / "phase8a_followup"
SCRIPT = Path(__file__).resolve()


def find_input_dir() -> Path:
    candidates = [
        Path("/kaggle/input/glowing-journey-phase8a-inputs"),
        Path("/kaggle/input/datasets/robinlu2001/glowing-journey-phase8a-inputs"),
    ]
    for candidate in candidates:
        if (candidate / "randi_causal_pre40.npz").is_file():
            return candidate
    matches = list(Path("/kaggle/input").rglob("randi_causal_pre40.npz"))
    if matches:
        return matches[0].parent
    raise FileNotFoundError("randi_causal_pre40.npz not found under /kaggle/input")


OBSERVER_FLAGS = [
    "--folds", "5", "--fold-indices", "0", "--epochs", "15", "--save-every", "5",
    "--batch-size", "32", "--substeps", "4", "--lr", "0.004",
    "--pre-vols", "40", "--post-vols", "50", "--no-prestim-encoder",
    "--freeze-non-prestim", "--val-metric", "post_inlier_r2", "--causal-preprocess",
    "--per-neuron-stim-gain", "--wide-amp-priors", "--evoked-syn-priors",
    "--direct-global-guide", "--dimensionless-physiology", "--syn-filter",
    "--stim-actuator", "--latent-ssm", "--latent-ssm-dim", "16",
    "--ssm-encoder", "gru", "--ssm-split-latent", "--ssm-artifact-dim", "8",
    "--ssm-variational-traj", "--ssm-smoother", "--ssm-state-observer",
    "--ssm-min-decay", "0.90", "--rollout-loss-weight", "0.35",
    "--overshoot-loss-weight", "0.25", "--worm-latent-dim", "8",
    "--kernel-loss-weight", "0.5", "--hop1-loss-weight", "1.7",
    "--stim-loss-weight", "2.5",
]


EXP_A_FLAGS = [
    "--folds", "5", "--fold-indices", "0", "--epochs", "25", "--save-every", "5",
    "--batch-size", "64", "--substeps", "4", "--lr", "0.004",
    "--pre-vols", "40", "--post-vols", "50", "--no-prestim-encoder",
    "--val-metric", "evoked_hop1_r2", "--causal-preprocess", "--per-neuron-stim-gain",
    "--wide-amp-priors", "--evoked-syn-priors", "--direct-global-guide",
    "--dimensionless-physiology", "--syn-filter", "--kernel-loss-weight", "0.5",
    "--hop1-loss-weight", "1.7", "--stim-loss-weight", "2.5", "--stim-actuator",
    "--shuffle-disjoint",
]


def run_protocol(
    inp: Path,
    out: Path,
    init_from: Path | None,
    seeds: str,
    shuffle_seeds: str,
    flags: list[str],
    gpu_id: str,
) -> None:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    env["PYTHONUNBUFFERED"] = "1"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "tools/run_nested_protocol.py",
        "--cache", inp / "randi_causal_pre40.npz", "--out", out,
        "--seeds", seeds, "--shuffle-seeds", shuffle_seeds,
    ]
    if init_from is not None:
        cmd.extend(["--init-from-dir", init_from])
    cmd.extend(flags)
    with (out / "launcher.log").open("w") as log:
        log.write(">>> " + " ".join(str(x) for x in cmd) + "\n")
        log.flush()
        proc = subprocess.run(
            [str(x) for x in cmd], cwd=str(REPO), env=env,
            stdout=log, stderr=subprocess.STDOUT, text=True,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"protocol failed rc={proc.returncode}: {out}")


def setup(inp: Path) -> None:
    if REPO.exists():
        shutil.rmtree(REPO, ignore_errors=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/luyanaa/glowing-journey.git", str(REPO)],
        check=True,
    )
    (REPO / "pumpprobe/pumpprobe").mkdir(parents=True, exist_ok=True)
    shutil.copy2(inp / "aconnectome_ids.txt", REPO / "pumpprobe/pumpprobe/aconnectome_ids.txt")
    if P7.exists():
        shutil.rmtree(P7, ignore_errors=True)
    P7.mkdir(parents=True, exist_ok=True)
    with tarfile.open(inp / "p7_upload.tgz.bin", "r:gz") as archive:
        archive.extractall(P7)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "pyro-ppl", "xlrd", "openpyxl", "torchinfo"],
        check=True,
    )
    OUT.mkdir(parents=True, exist_ok=True)


def run_seed44(inp: Path, gpu_id: str) -> None:
    run_protocol(
        inp, OUT / "observer_seed44", P7 / "p7_s1_wired", "44", "", OBSERVER_FLAGS, gpu_id
    )


def run_shuffle7(inp: Path, gpu_id: str) -> None:
    exp_a = OUT / "expA_shuffle7"
    run_protocol(inp, exp_a, None, "", "7", EXP_A_FLAGS, gpu_id)
    run_protocol(
        inp, OUT / "observer_shuffle7", exp_a, "", "7", OBSERVER_FLAGS, gpu_id
    )


def worker(inp: Path, name: str, gpu_id: str) -> None:
    if name == "seed44":
        run_seed44(inp, gpu_id)
    elif name == "shuffle7":
        run_shuffle7(inp, gpu_id)
    else:
        raise ValueError(name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("seed44", "shuffle7"))
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()
    inp = find_input_dir()
    if args.worker:
        worker(inp, args.worker, args.gpu)
        return

    print(f"Resolved input: {inp}", flush=True)
    setup(inp)
    t0 = time.time()
    workers = [
        ("seed44", subprocess.Popen([sys.executable, str(SCRIPT), "--worker", "seed44", "--gpu", "0"])),
        ("shuffle7", subprocess.Popen([sys.executable, str(SCRIPT), "--worker", "shuffle7", "--gpu", "1"])),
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
        raise RuntimeError(f"workers failed: {codes}")

    results = WORK / "results_json"
    results.mkdir(parents=True, exist_ok=True)
    for path in OUT.rglob("*.json"):
        shutil.copy2(path, results / path.name)
    with tarfile.open(WORK / "phase8a_observer_followup_light.tgz", "w:gz") as archive:
        for path in OUT.rglob("*"):
            if path.is_file() and path.suffix != ".pt":
                archive.add(path, arcname=path.relative_to(OUT))
    with tarfile.open(WORK / "phase8a_observer_followup_full.tgz", "w:gz") as archive:
        archive.add(OUT, arcname=OUT.name)
    (WORK / "PHASE8A_OBSERVER_FOLLOWUP_DONE").write_text(
        f"wall_s={time.time() - t0:.1f}\nseed44=complete\nshuffle7_observer=complete\n"
    )
    print(f"=== PHASE 8A OBSERVER FOLLOWUP COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
