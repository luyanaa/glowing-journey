#!/usr/bin/env python3
"""Kaggle entry for Phase 8A matched topology and zero-shot continuation."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
SOURCE_BUNDLE = "phase8a_topology_source.tgz.bin"
CV_SOURCE_BUNDLE = "phase8a_topology_cv_source.tgz.bin"
UNC31_SOURCE_BUNDLE = "phase8a_unc31_source.tgz.bin"
UNC31_CACHE = "randi_unc31_causal_pre40.npz"
CONTROLS_MANIFEST_SHA256 = "5119e1da37f477070393e18f7a639b1d64cfd2fc61df856db6f27729e3ab2431"
CACHE = "randi_causal_pre40.npz"
TRAIN_BUNDLE = "phase8a_topology_train.tgz"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mounted_file(name: str) -> Path:
    matches = sorted(path for path in INPUT.rglob(name) if path.is_file())
    if len(matches) != 1:
        raise RuntimeError(f"Expected one mounted {name}, found {len(matches)}")
    return matches[0].resolve()


def unpack(path: Path, expected: str, dest: Path, roots: set[str]) -> None:
    if sha256(path) != expected:
        raise ValueError(f"Mismatched SHA-256 for {path.name}")
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        if len({m.name for m in members}) != len(members):
            raise ValueError(f"Duplicate entries in {path.name}")
        for member in members:
            name = PurePosixPath(member.name)
            if (name.is_absolute() or not name.parts or name.parts[0] not in roots or ".." in name.parts
                    or name.as_posix() != member.name or not (member.isfile() or member.isdir())):
                raise ValueError(f"Invalid archive entry: {member.name}")
        archive.extractall(dest, members=members, filter="data")


def run(mode: str, source_sha256: str, training_sha256: str | None = None, *, fold: int = 0) -> None:
    if mode not in ("train", "score", "unc31", "zero_shot_cv") or (mode == "score") != (training_sha256 is not None):
        raise ValueError("Only the original Fold-0 scoring stage takes a separate training archive")
    cv = mode == "zero_shot_cv"
    if (cv and fold not in range(1, 5)) or (not cv and fold != 0):
        raise ValueError("The zero-shot continuation takes one of folds 1–4; other modes require Fold 0")
    bundle = WORK / (f"phase8a_topology_cv_f{fold}.tgz" if cv else f"phase8a_topology_{mode}.tgz")
    if bundle.exists():
        raise FileExistsError(bundle)
    os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONUNBUFFERED="1")
    cache = mounted_file(CACHE)
    source = mounted_file({"unc31": UNC31_SOURCE_BUNDLE, "zero_shot_cv": CV_SOURCE_BUNDLE}.get(mode, SOURCE_BUNDLE))
    with tempfile.TemporaryDirectory(prefix="phase8a-topology-") as temporary:
        scratch = Path(temporary)
        roots = {"repo", "fold_0.json"}
        if cv:
            roots.update({"cv_plan.json", *(f"fold_{i}.json" for i in range(1, 5))})
        unpack(source, source_sha256, scratch, roots)
        repo, split = scratch / "repo", scratch / f"fold_{fold}.json"
        if cv:
            entry = json.loads((scratch / "cv_plan.json").read_bytes())["folds"][fold]
            if entry["fold"] != fold or sha256(split) != entry["split_sha256"]:
                raise ValueError("Split differs from the locked zero-shot plan")
            fold_args = ["--fold", str(fold), "--split-sha256", entry["split_sha256"]]
        scoring = scratch / "scoring"
        train = scratch / "training"
        if training_sha256 is not None:
            upstream = scratch / "upstream"
            unpack(mounted_file(TRAIN_BUNDLE), training_sha256, upstream, {"training", "launch.json"})
            metadata = json.loads((upstream / "launch.json").read_text())
            if metadata["status"] != "complete" or metadata["mode"] != "train" or metadata["source_sha256"] != source_sha256:
                raise ValueError("Training artifact is incomplete or source differs from scoring")
            train = upstream / "training"
        if mode == "unc31":
            checkpoint = mounted_file("unc31_checkpoint.pt")
            controls = checkpoint.parent
            if sha256(controls / "input_manifest.json") != CONTROLS_MANIFEST_SHA256:
                raise ValueError("WT NP/MA checkpoint manifest does not match the archived controls")
            out = scratch / "unc31"
            out.mkdir()
            command = [sys.executable, "-u", "tools/eval_unc31_knockout.py", "--unc31-matched-cv",
                       "--wt-cache", str(cache), "--unc31-cache", str(mounted_file(UNC31_CACHE)),
                       "--split-file", str(controls / "fold_0.json"), "--split-checkpoint", str(checkpoint),
                       "--phase8a-controls-dir", str(controls), "--out", str(out / "matched_cv.json"),
                       "--calib-folds", "3", "--calib-steps", "10", "--substeps", "4", "--pre-vols", "40",
                       "--num-samples", "8", "--evoked-syn-priors", "--tau-np-prior", "1.0", "--tau-ma-prior", "1.0"]
        else:
            out = scoring if mode == "score" else train
            command = [sys.executable, "-u", str(repo / "tools" / (
                "run_phase8a_topology_ttt.py" if mode == "score" else "run_phase8a_topology.py"
            )), "--cache", str(cache), "--split-file", str(split), "--out", str(out)]
            if mode == "score":
                command.extend(["--train-dir", str(train)])
            if cv:
                command.extend(fold_args)
        metadata = {
            "mode": mode, "fold": fold, "source_sha256": source_sha256,
            "training_archive_sha256": training_sha256,
            "launcher_sha256": sha256(Path(__file__)), "status": "incomplete",
        }
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
                            "pyro-ppl==1.9.2", "xlrd", "torchinfo"], check=True)
            subprocess.run(command, cwd=repo, check=True)
            if cv:
                subprocess.run(
                    [sys.executable, "-u", "tools/run_phase8a_topology_ttt.py",
                     "--cache", str(cache), "--split-file", str(split),
                     "--train-dir", str(train), "--out", str(scoring), *fold_args],
                    cwd=repo, check=True,
                )
            if mode == "unc31":
                if not (out / "matched_cv.json").is_file():
                    raise FileNotFoundError("Matched unc-31 result was not written")
                print("[complete] all three frozen unc-31 folds evaluated", flush=True)
            metadata["status"] = "complete"
        finally:
            state = scratch / "launch.json"
            state.write_text(json.dumps(metadata, indent=2) + "\n")
            pending = bundle.with_suffix(".partial")
            with tarfile.open(pending, "w:gz", compresslevel=3) as archive:
                archive.add(state, arcname=state.name)
                for result in (out, scoring) if cv else (out,):
                    if result.exists():
                        archive.add(result, arcname=result.name)
            pending.replace(bundle)
            print(f"[archive-ready] {sha256(bundle)} {bundle.name}", flush=True)
