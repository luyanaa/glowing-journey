#!/usr/bin/env python3
"""Retain Colab seed 42; train seeds 43/44 and score all arms on Kaggle T4s."""
from __future__ import annotations

import concurrent.futures
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path, PurePosixPath

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
OUT = WORK / "phase8a_factorial"
ARCHIVE = WORK / "phase8a_factorial_results.tgz"
HANDOFF = "phase8a_factorial_handoff.tgz.bin"
HANDOFF_SHA = "79b8774e12d013fad37b267eee9d8a1e220b0aa14eeab8c3ccd1d4d51de31f61"
CACHE = "randi_causal_pre40.npz"
PATH_FLAGS = ("--dataset-cache", "--split-file", "--init-from", "--snapshot-dir")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_json(path: Path):
    return json.loads(path.read_bytes())


def mounted_file(filename: str) -> Path:
    matches = sorted(path for path in INPUT.rglob(filename) if path.is_file())
    if len(matches) != 1:
        raise RuntimeError(f"Expected one mounted {filename}, found {matches}")
    return matches[0].resolve()


def load_handoff(bundle: Path, directory: Path):
    if digest(bundle) != HANDOFF_SHA:
        raise ValueError("Handoff bundle does not match the verified Colab deposit")
    with tarfile.open(bundle, "r:gz") as archive:
        members = archive.getmembers()
        names = {m.name for m in members}
        if len(names) != len(members) or any(
            not m.isfile() or PurePosixPath(m.name).is_absolute()
            or ".." in PurePosixPath(m.name).parts
            or m.name != PurePosixPath(m.name).as_posix()
            for m in members
        ):
            raise ValueError("Unexpected tar member in handoff")
        archive.extractall(directory, members=members, filter="data")
    expected = load_json(directory / "handoff_manifest.json")
    if names != set(expected) | {"handoff_manifest.json"} or any(
        digest(directory / name) != sha for name, sha in expected.items()
    ):
        raise ValueError("Handoff member hashes do not match")
    colab = load_json(directory / "colab_protocol.json")
    if (colab["fold"], colab["posterior_draws"], colab["eval_seed"]) != (0, 16, 42):
        raise ValueError("Not the locked Colab Fold-0 protocol")
    for name, sha in colab["source_sha256"].items():
        if expected.get(f"repo/{name}") != sha:
            raise ValueError(f"Frozen source drift: {name}")
    spec = importlib.util.spec_from_file_location(
        "frozen_factorial", directory / "repo/tools/run_phase8a_factorial.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    if set(colab["source_sha256"]) != {name[5:] for name in expected if name.startswith("repo/")} - {
        "pumpprobe/pumpprobe/aconnectome_ids.txt"
    }:
        raise ValueError("Colab protocol does not cover the transferred source")
    return runner, colab


def verify_plan(runner, colab: dict, cache: Path, split: Path, stage1: dict, out: Path):
    data = runner.verify_inputs(cache, split, stage1)
    if data != colab["inputs"]:
        raise ValueError("Input fingerprints or split differ from Colab")
    cells = {(row["seed"], row["arm"]) for row in colab["runs"]}
    if len(colab["runs"]) != 12 or cells != {(s, a) for s in runner.STAGE1_SHA for a in runner.ARMS}:
        raise ValueError("Expected exactly three complete four-arm seed blocks")
    plans = []
    for row in colab["runs"]:
        seed, arm = row["seed"], row["arm"]
        name = f"seed{seed}_{arm}"
        settings = runner.config(arm)
        template = ["-u", "pyro_svi_vae.py", "15", "5", "--dataset-cache", "{cache}",
                    "--split-file", "{split}", "--init-from", "{stage1}", "--snapshot-dir", "{out}",
                    "--seed", str(seed), *runner.MODEL_FLAGS, *runner.TRAIN_FLAGS]
        if settings["clamp_unit_leak"]:
            template.append("--clamp-unit-leak")
        if not settings["ssm_prestim_physics"]:
            template.append("--no-ssm-prestim-physics")
        original = row["train_command"][1:]
        for flag, target in zip(PATH_FLAGS, ("{cache}", "{split}", "{stage1}", "{out}"), strict=True):
            original[original.index(flag) + 1] = target
        if original != template or row["directory"] != name or row["observer_config"] != settings:
            raise ValueError(f"Training protocol differs for {name}")
        command = [sys.executable, *(part.format(cache=cache, split=split, stage1=stage1[seed],
                                                out=out/name) for part in template)]
        plans.append({**row, "train_command": row["train_command"] if seed == 42 else command,
                      "training_platform": "colab" if seed == 42 else "kaggle"})
    return data, plans


def select(runner, out: Path, path: Path, plan: dict) -> dict:
    epoch_record = runner.select_checkpoint(out / plan["directory"])
    epoch = epoch_record["selected_epoch"]
    checkpoint = f"{plan['directory']}/vae_epoch_{epoch}.pt"
    config = plan["observer_config"]
    return {"seed": plan["seed"], "arm": plan["arm"], "observer_config": config,
            "checkpoint": checkpoint, "checkpoint_sha256": runner.verify_checkpoint(out/checkpoint, path, config, epoch),
            **epoch_record}


def retained_selections(runner, inputs: Path, plans: list[dict], stage1: dict) -> list[dict]:
    out = inputs / "results"
    recorded = load_json(inputs / "colab_seed42_selections.json")
    if len(recorded) != 4 or set(r["arm"] for r in recorded) != set(runner.ARMS):
        raise ValueError("Incomplete retained Colab seed block")
    by_arm = {r["arm"]: r for r in recorded}
    retained = []
    for plan in plans:
        if plan["seed"] != 42:
            continue
        if (out / plan["directory"] / "eval16.json").exists():
            raise ValueError("Unexpected early test evaluation in retained block")
        row = select(runner, out, stage1[42], plan)
        if row != by_arm[row["arm"]]:
            raise ValueError(f"Retained selection does not match {plan['directory']}")
        retained.append(row)
    return retained


def gpu_envs(torch):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("This handoff requires two visible T4 devices; refusing CPU fallback")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    selectors = visible.split(",") if visible and visible != "all" else ["0", "1"]
    if len(selectors) != 2 or any(not s.strip() for s in selectors):
        raise RuntimeError("CUDA visibility does not identify two devices")
    probe = ("import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 1; "
             "print(torch.cuda.get_device_name(0))")
    envs = [{**os.environ, "CUDA_VISIBLE_DEVICES": s.strip()} for s in selectors]
    names = [subprocess.check_output([sys.executable, "-c", probe], env=env, text=True).strip() for env in envs]
    if any("T4" not in name for name in names):
        raise RuntimeError(f"Expected T4 devices, found {names}")
    return envs, names


def run_command(command: list[str], repo: Path, env: dict, log_path: Path, name: str, *, train: bool):
    prefixes = ("Dataset ready", "Warm start", "Stage-2", "Epoch ", "  Val  |")
    with log_path.open("w", encoding="utf-8", buffering=1) as log:
        with subprocess.Popen(command, cwd=repo, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as proc:
            for line in proc.stdout:
                log.write(line)
                if train and line.startswith(prefixes):
                    print(f"[{name}] {line.rstrip()}", flush=True)
            status = proc.wait()
    if status:
        print("\n".join(log_path.read_text().splitlines()[-30:]), file=sys.stderr, flush=True)
        raise RuntimeError(f"{name} failed with exit {status}; see {log_path}")


def train_block(seed: int, plans: list[dict], runner, source: Path, env: dict) -> list[dict]:
    selections = []
    for plan in plans:
        if plan["seed"] != seed:
            continue
        name = plan["directory"]
        directory = OUT / name
        directory.mkdir()
        print(f"[train] {name}", flush=True)
        run_command(plan["train_command"], runner.REPO, env, directory/"train.log", name, train=True)
        row = select(runner, OUT, source, plan)
        selections.append(row)
        print(f"[selected] {name} epoch={row['selected_epoch']}", flush=True)
    if len(selections) != 4:
        raise ValueError(f"Seed {seed} did not train all four arms")
    runner.write_json(OUT / f"selections_seed{seed}.json", selections)
    return selections


def evaluate(row: dict, runner, cache: Path, split: Path, env: dict) -> dict:
    checkpoint = OUT / row["checkpoint"]
    evaluation = checkpoint.with_name("eval16.json")
    if digest(checkpoint) != row["checkpoint_sha256"] or evaluation.exists():
        raise ValueError(f"Selected checkpoint changed or was already scored: {checkpoint}")
    command = [sys.executable, "-u", "tools/eval_checkpoint.py", "--cache", str(cache),
               "--split-file", str(split), "--checkpoint", str(checkpoint), "--out", str(evaluation),
               "--no-prestim-encoder", "--num-samples", "16", "--eval-seed", "42",
               "--observed-kernels", *runner.MODEL_FLAGS]
    run_command(command, runner.REPO, env, checkpoint.with_name("eval.log"), checkpoint.parent.name, train=False)
    record = load_json(evaluation)
    if (record["observer_config"] != row["observer_config"] or record["test_trials"] != 637
            or record["num_samples"] != 16 or record["eval_seed"] != 42 or record["substeps"] != 4
            or record["checkpoint"] != str(checkpoint) or record["split_file"] != str(split)
            or record["shuffle_seed"] is not None):
        raise ValueError(f"Evaluation does not match the locked protocol: {evaluation}")
    metrics = {key: record["metrics"].get(key) for key in runner.PRIMARY_METRICS + runner.SECONDARY_METRICS}
    if (any(metrics[key] is None for key in runner.PRIMARY_METRICS)
            or any(not math.isfinite(value) for value in metrics.values() if value is not None)):
        raise ValueError(f"Missing primary metric or nonfinite result: {evaluation}")
    print(f"[evaluated] {checkpoint.parent.name}", flush=True)
    return {**row, "metrics": metrics, "eval16_sha256": digest(evaluation)}


def main():
    os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    if OUT.exists() or ARCHIVE.exists():
        raise RuntimeError("Refusing to overwrite a previous factorial run")
    cache = mounted_file(CACHE)
    bundle = mounted_file(HANDOFF)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
                    "pyro-ppl==1.9.2", "xlrd", "torchinfo"], check=True)
    import numpy as np
    import pyro
    import sklearn
    import torch

    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="phase8a-handoff-") as temporary:
        inputs = Path(temporary)
        runner, colab = load_handoff(bundle, inputs)
        split = inputs / "inputs/fold_0.json"
        stage1 = {seed: inputs / f"inputs/stage1/fold0/intact_seed{seed}/vae_epoch_20.pt" for seed in runner.STAGE1_SHA}
        data, plans = verify_plan(runner, colab, cache, split, stage1, OUT)
        reused = retained_selections(runner, inputs, plans, stage1)
        envs, names = gpu_envs(torch)
        runtime = {"gpus": names, "python": platform.python_version(), "torch": torch.__version__,
                   "cuda": torch.version.cuda, "pyro": pyro.__version__, "numpy": np.__version__,
                   "sklearn": sklearn.__version__}
        provenance = {"fold": 0, "inputs": data, "source_sha256": colab["source_sha256"], "runs": plans,
                      "posterior_draws": 16, "eval_seed": 42, "selection_rule": colab["selection_rule"],
                      "handoff_sha256": HANDOFF_SHA, "launcher_sha256": digest(Path(__file__)),
                      "colab_protocol_sha256": digest(inputs / "colab_protocol.json"),
                      "runtime": runtime, "training_platform_by_seed": {42: "Colab L4", 43: "Kaggle T4", 44: "Kaggle T4"},
                      "colab_runtime": colab["runtime"], "inference": "Descriptive Fold-0 contrasts paired within seed; training environment changed between seed blocks and scoring is shared."}
        shutil.move(str(inputs / "results"), str(OUT))
        try:
            runner.write_json(OUT / "protocol.json", provenance)
            shutil.copy2(inputs / "colab_protocol.json", OUT / "colab_protocol.json")
            shutil.copy2(split, OUT / "fold_0.json")
            runner.write_json(OUT / "selections_seed42.json", reused)
            print(f"[preflight] Fold 0 only; retained=4, pending=8; {names}; {data['trial_counts']}", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                jobs = {seed: pool.submit(train_block, seed, plans, runner, stage1[seed], env)
                        for seed, env in zip((43, 44), envs, strict=True)}
                selections = reused + [row for seed in (43, 44) for row in jobs[seed].result()]
            runner.write_json(OUT / "locked_selections.json", selections)
            print("[selection-locked] all 12 checkpoints selected without test scoring", flush=True)
            results = [evaluate(row, runner, cache, split, envs[0]) for row in selections]
            runner.write_json(OUT / "summary.json", {"status": "complete", "fold": 0, "runs": results,
                              "contrasts": runner.summarize(results), "wall_seconds": time.monotonic() - start})
            print("[complete] all four Fold-0 arms scored at all three seeds", flush=True)
        finally:
            pending = ARCHIVE.with_suffix(".partial")
            with tarfile.open(pending, "w:gz", compresslevel=3) as pack:
                pack.add(OUT, arcname="results")
            pending.replace(ARCHIVE)
            print(f"[archive-ready] {digest(ARCHIVE)} {ARCHIVE.name}", flush=True)


if __name__ == "__main__":
    main()
