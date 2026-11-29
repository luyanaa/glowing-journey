#!/usr/bin/env python3
"""Run Phase 8A disjoint-shuffle controls and WT-frozen unc-31 calibration."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORK = Path("/kaggle/working")
REPO = WORK / "repo"
OUT = WORK / "phase8a_controls"
STAGE1 = WORK / "phase8a_controls_stage1"
ARCHIVE = WORK / "phase8a_controls_results.tgz"
SCRIPT = Path(__file__).resolve()
REPO_URL = "https://github.com/luyanaa/glowing-journey.git"
PINNED_COMMIT = "ab2605d9182c8ba4dfc8b5e676902e06dc7b05f2"
CONTROL_SLUG = "glowing-journey-phase8a-controls-inputs"
ORIGINAL_SLUG = "glowing-journey-phase8a-inputs"
OWNER = "robinlu2001"
CONTROL_FILES = (
    "fold_0.json",
    "stage1_summary.json",
    "shuffle8_stage1.pt",
    "shuffle9_stage1.pt",
    "unc31_checkpoint.pt",
    "observer_summary.json",
    "observer_disjoint_shuffle7_eval16.json",
    "input_manifest.json",
)
ORIGINAL_SHA256 = {
    "randi_causal_pre40.npz": "0f5a3f72f86b9b18ef0bedac8a206c609af82dc35045c430862560f3a2e71359",
    "randi_unc31_causal_pre40.npz": "94dda99dd8899bfd247135f2965f9c11cc1faf4c0330dcf8e0b446d6634f7737",
    "aconnectome_ids.txt": "bfcde4c0ccaadce2f69f44c858caddd7c6f5b27aaac878975042b19fa3f7442d",
}
OBSERVER_EPOCHS = 15
STAGE1_EPOCHS = {20, 25}
DISJOINT_SHUFFLE7_EVAL_SHA256 = "2e0b0b079a6b37320634c87835f64c5a404bf9e41e7f574fcf6c68a27dfefcf0"
TOPOLOGY_COMPARISON_SCOPE = (
    "Mixed training revisions: at least intact seeds 42/43 used separate auxiliary updates; "
    "shuffle8/9 used the fused update. The disjoint null also does not preserve per-neuron "
    "wired degrees or union density. Descriptive only; not a topology gate."
)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_dataset_dir(slug: str, required: tuple[str, ...]) -> Path:
    input_root = Path("/kaggle/input")
    candidates = [
        input_root / slug,
        input_root / f"{OWNER}-{slug}",
        input_root / "datasets" / OWNER / slug,
        input_root / OWNER / slug,
    ]
    for candidate in candidates:
        if candidate.is_dir() and all((candidate / name).is_file() for name in required):
            return candidate.resolve()

    if input_root.is_dir():
        first_name = required[0]
        matches = {
            path.parent.resolve()
            for path in input_root.rglob(first_name)
            if all((path.parent / name).is_file() for name in required)
        }
        if len(matches) == 1:
            return next(iter(matches))
        if len(matches) > 1:
            raise RuntimeError(f"multiple Kaggle input directories match {slug}: {sorted(map(str, matches))}")
    raise FileNotFoundError(f"Kaggle input dataset {slug!r} missing required files {required}")


def find_inputs() -> dict[str, Path]:
    return {
        "controls": resolve_dataset_dir(CONTROL_SLUG, CONTROL_FILES),
        "original": resolve_dataset_dir(ORIGINAL_SLUG, tuple(ORIGINAL_SHA256)),
    }


def worker_inputs() -> dict[str, Path]:
    controls = os.environ.get("PHASE8A_CONTROLS_INPUT_DIR")
    original = os.environ.get("PHASE8A_ORIGINAL_INPUT_DIR")
    if controls and original:
        return {"controls": Path(controls), "original": Path(original)}
    return find_inputs()


def verify_input_manifest(inputs: dict[str, Path]) -> dict[str, str]:
    control_dir = inputs["controls"]
    manifest_path = control_dir / "input_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("input_manifest.json must contain a non-empty 'files' SHA256 mapping")
    missing = sorted(set(CONTROL_FILES[:-1]) - set(files))
    if missing:
        raise ValueError(f"input manifest omits required controls files: {missing}")

    hashes: dict[str, str] = {}
    for filename, expected in files.items():
        relative = Path(filename)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"unsafe manifest filename: {filename!r}")
        if isinstance(expected, dict):
            expected = expected.get("sha256")
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
            raise ValueError(f"invalid SHA256 value for manifest file {filename!r}")
        matches = [root / relative for root in (inputs["controls"], inputs["original"]) if (root / relative).is_file()]
        if len(matches) != 1:
            raise FileNotFoundError(f"manifest file {filename!r} resolved to {len(matches)} source files")
        actual = sha256_file(matches[0])
        if actual.lower() != expected.lower():
            raise ValueError(f"SHA256 mismatch for {filename}: expected {expected}, got {actual}")
        hashes[filename] = actual

    for filename, expected in ORIGINAL_SHA256.items():
        actual = sha256_file(inputs["original"] / filename)
        if actual != expected:
            raise ValueError(f"archived {filename} SHA256 mismatch: expected {expected}, got {actual}")
        hashes[f"original/{filename}"] = actual
    hashes["controls/input_manifest.json"] = sha256_file(manifest_path)
    return hashes


def run_checked(command: list[str], *, cwd: Path | None = None) -> str:
    proc = subprocess.run(command, cwd=str(cwd) if cwd else None, check=True, text=True, capture_output=True)
    return proc.stdout.strip()


def setup_repo(inputs: dict[str, Path]) -> dict[str, str]:
    if REPO.exists():
        if not (REPO / ".git").is_dir():
            raise RuntimeError(f"refusing to replace non-repository path {REPO}")
        current = run_checked(["git", "rev-parse", "HEAD"], cwd=REPO)
        if current != PINNED_COMMIT:
            raise RuntimeError(f"repository at {REPO} is {current}, expected pinned commit {PINNED_COMMIT}")
    else:
        REPO.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", str(REPO)], check=True, capture_output=True, text=True)
        run_checked(["git", "remote", "add", "origin", REPO_URL], cwd=REPO)
        subprocess.run(
            ["git", "fetch", "--depth=1", "origin", PINNED_COMMIT],
            cwd=str(REPO),
            check=True,
        )
        run_checked(["git", "checkout", "--detach", PINNED_COMMIT], cwd=REPO)

    ids_path = REPO / "pumpprobe" / "pumpprobe" / "aconnectome_ids.txt"
    ids_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(inputs["original"] / "aconnectome_ids.txt", ids_path)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "pyro-ppl", "xlrd", "openpyxl", "torchinfo"],
        check=True,
    )
    files = (
        "c302.py",
        "utils.py",
        "pyro_svi_vae.py",
        "tools/eval_checkpoint.py",
        "tools/eval_unc31_knockout.py",
    )
    return {
        "commit": run_checked(["git", "rev-parse", "HEAD"], cwd=REPO),
        "files": {name: sha256_file(REPO / name) for name in files},
        "aconnectome_ids_sha256": sha256_file(ids_path),
    }


def cuda_inventory() -> tuple[list[str], list[dict[str, object]]]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to run training or unc-31 evaluation on CPU")
    count = int(torch.cuda.device_count())
    if count < 1:
        raise RuntimeError("no visible CUDA devices; refusing CPU fallback")
    names = [torch.cuda.get_device_name(i) for i in range(count)]
    if any("T4" not in name.upper() for name in names):
        raise RuntimeError(f"expected Kaggle T4 GPU(s), found {names}")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible and visible not in ("-1", "all"):
        selectors = [item.strip() for item in visible.split(",") if item.strip()]
    else:
        selectors = [str(i) for i in range(count)]
    if len(selectors) < count:
        selectors = [str(i) for i in range(count)]
    devices = [{"logical_index": i, "selector": selectors[i], "name": names[i]} for i in range(count)]
    return selectors, devices


def assert_worker_gpu(selector: str) -> None:
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError(f"CUDA device {selector!r} is unavailable; refusing CPU fallback")
    name = torch.cuda.get_device_name(0)
    if "T4" not in name.upper():
        raise RuntimeError(f"worker expected a T4 on selector {selector!r}, found {name!r}")
    print(f"[gpu] selector={selector} visible_as=cuda:0 name={name}", flush=True)


def stage_stage1(inputs: dict[str, Path]) -> dict[int, dict[str, object]]:
    control_dir = inputs["controls"]
    summary = json.loads((control_dir / "stage1_summary.json").read_text())
    runs = summary.get("runs")
    if not isinstance(runs, list):
        raise ValueError("stage1_summary.json must contain a 'runs' list")

    STAGE1.mkdir(parents=True, exist_ok=True)
    staged: dict[int, dict[str, object]] = {}
    selected_epochs: set[int] = set()
    for shuffle_seed in (8, 9):
        tag = f"shuffle{shuffle_seed}"
        same_pair = [
            run for run in runs
            if run.get("tag") == tag and int(run.get("train_seed", -1)) == 42
        ]
        fold_matches = [
            run for run in same_pair
            if run.get("fold") == 0
            or Path(str(run.get("split_file", ""))).name == "fold_0.json"
            or "/fold0/" in str(run.get("checkpoint", "")).replace("\\", "/")
        ]
        if len(fold_matches) == 1:
            record = fold_matches[0]
        elif not fold_matches and len(same_pair) == 1:
            record = same_pair[0]
        else:
            raise ValueError(
                f"expected one Stage-1 summary record for fold0/{tag}_seed42; "
                f"found {len(fold_matches) or len(same_pair)}"
            )
        checkpoint = record.get("checkpoint")
        if not isinstance(checkpoint, str) or not checkpoint:
            raise ValueError(f"Stage-1 summary record for {tag} has no checkpoint path")
        basename = Path(checkpoint).name
        epoch_match = re.fullmatch(r"vae_epoch_(\d+)\.pt", basename)
        if not epoch_match:
            raise ValueError(f"unexpected Stage-1 checkpoint name for {tag}: {basename!r}")
        checkpoint_epoch = int(epoch_match.group(1))
        selected_epoch = record.get("selected_epoch")
        if selected_epoch is not None and int(selected_epoch) != checkpoint_epoch:
            raise ValueError(
                f"{tag} summary selected_epoch={selected_epoch} disagrees with {basename}"
            )
        if checkpoint_epoch not in STAGE1_EPOCHS:
            raise ValueError(
                f"{tag} Stage-1 checkpoint epoch must be 20 or 25, found {checkpoint_epoch}"
            )
        selected_epochs.add(checkpoint_epoch)

        source = control_dir / f"{tag}_stage1.pt"
        if not source.is_file():
            raise FileNotFoundError(source)
        destination = STAGE1 / "fold0" / f"{tag}_seed42" / basename
        destination.parent.mkdir(parents=True, exist_ok=True)
        source_hash = sha256_file(source)
        if destination.exists():
            if sha256_file(destination) != source_hash:
                raise RuntimeError(f"staged checkpoint exists with different contents: {destination}")
        else:
            shutil.copy2(source, destination)
        staged[shuffle_seed] = {
            "tag": tag,
            "selected_epoch": checkpoint_epoch,
            "summary_checkpoint": checkpoint,
            "staged_checkpoint": str(destination),
            "sha256": source_hash,
        }

    if selected_epochs != STAGE1_EPOCHS:
        raise ValueError(f"Stage-1 checkpoints must be epochs 20 and 25, found {sorted(selected_epochs)}")

    summary_path = STAGE1 / "summary.json"
    source_summary = control_dir / "stage1_summary.json"
    summary_hash = sha256_file(source_summary)
    if summary_path.exists() and sha256_file(summary_path) != summary_hash:
        raise RuntimeError(f"staged Stage-1 summary exists with different contents: {summary_path}")
    if not summary_path.exists():
        shutil.copy2(source_summary, summary_path)
    return staged


def validate_locked_split(dataset: object, split: object) -> dict[str, object]:
    if not isinstance(split, dict) or set(split) != {"train", "val", "test"}:
        raise ValueError("locked fold_0.json must contain exactly train, val, and test")
    n_trials = len(dataset)
    groups = [int(meta["rec_id"]) for meta in dataset.meta]
    partitions: dict[str, list[int]] = {}
    report: dict[str, object] = {"n_trials": n_trials, "partitions": {}}
    seen: set[int] = set()
    rec_sets: dict[str, set[int]] = {}
    for name in ("train", "val", "test"):
        indices = split[name]
        if not isinstance(indices, list) or any(type(index) is not int for index in indices):
            raise ValueError(f"locked split {name} indices must be a JSON integer list")
        if len(indices) != len(set(indices)):
            raise ValueError(f"locked split {name} contains duplicate trial indices")
        if any(index < 0 or index >= n_trials for index in indices):
            raise ValueError(f"locked split {name} contains an out-of-range trial index")
        if seen.intersection(indices):
            raise ValueError(f"locked split {name} overlaps an earlier partition")
        seen.update(indices)
        partitions[name] = indices
        rec_ids = {groups[index] for index in indices}
        rec_sets[name] = rec_ids
        report["partitions"][name] = {
            "n_trials": len(indices),
            "n_recordings": len(rec_ids),
            "rec_ids": sorted(rec_ids),
        }
    if seen != set(range(n_trials)):
        raise ValueError(
            f"locked split does not cover the full WT cache: {len(seen)} of {n_trials} trials"
        )
    overlaps = {
        f"{left}_{right}": sorted(rec_sets[left] & rec_sets[right])
        for left, right in (("train", "val"), ("train", "test"), ("val", "test"))
    }
    if any(overlaps.values()):
        raise ValueError(f"locked split has recording leakage: {overlaps}")
    report["trial_coverage_exact"] = True
    report["recording_partition_disjoint"] = True
    report["recording_overlaps"] = overlaps
    return report


def preflight_splits_and_cohort(
    inputs: dict[str, Path], input_hashes: dict[str, str]
) -> dict[str, object]:
    sys.path.insert(0, str(REPO))
    from utils import RandiTrialDataset

    wt_cache = inputs["original"] / "randi_causal_pre40.npz"
    unc31_cache = inputs["original"] / "randi_unc31_causal_pre40.npz"
    wt = RandiTrialDataset.load(str(wt_cache))
    source_path = inputs["controls"] / "fold_0.json"
    source_split = json.loads(source_path.read_text())
    split_report = validate_locked_split(wt, source_split)
    report: dict[str, object] = {
        "source_file": str(source_path),
        "source_sha256": input_hashes.get("fold_0.json"),
        "wt_cache_sha256": input_hashes["original/randi_causal_pre40.npz"],
        "locked_split": split_report,
        "training_split_source": "historical locked fold_0.json",
    }
    unc31 = RandiTrialDataset.load(str(unc31_cache))
    rec_ids = sorted({int(meta["rec_id"]) for meta in unc31.meta})
    cohort = {"n_trials": len(unc31), "n_recordings": len(rec_ids), "rec_ids": rec_ids}
    if cohort["n_trials"] != 527 or cohort["n_recordings"] != 15:
        raise RuntimeError(f"unc-31 cohort mismatch: expected 15 recordings/527 trials, found {cohort}")
    report["unc31_cache_sha256"] = input_hashes["original/randi_unc31_causal_pre40.npz"]
    report["unc31_cohort"] = cohort
    write_json(OUT / "split_preflight.json", report)
    print(
        f"[preflight] locked split has {split_report['partitions']['train']['n_trials']}/"
        f"{split_report['partitions']['val']['n_trials']}/"
        f"{split_report['partitions']['test']['n_trials']} train/val/test trials; "
        f"unc-31 cohort={cohort['n_recordings']} recordings/{cohort['n_trials']} trials",
        flush=True,
    )
    return report


def _edge_map(src: object, dst: object, neuron_count: int, undirected: bool = False):
    import numpy as np

    src_arr = np.asarray(src, dtype=np.int64)
    dst_arr = np.asarray(dst, dtype=np.int64)
    if src_arr.shape != dst_arr.shape:
        raise ValueError("connectome source/destination arrays have different lengths")
    adjacency = np.zeros((neuron_count, neuron_count), dtype=bool)
    if src_arr.size:
        adjacency[src_arr, dst_arr] = True
        if undirected:
            adjacency[dst_arr, src_arr] = True
    np.fill_diagonal(adjacency, False)
    return src_arr, dst_arr, adjacency


def _histogram(degrees: object) -> dict[str, int]:
    import numpy as np

    counts = np.bincount(np.asarray(degrees, dtype=np.int64))
    return {str(degree): int(count) for degree, count in enumerate(counts) if count}


def _degree_report(src: object, dst: object, original_src: object, original_dst: object,
                   n: int, undirected: bool = False) -> dict[str, object]:
    import numpy as np

    src_arr, dst_arr, adjacency = _edge_map(src, dst, n, undirected)
    original_src_arr, original_dst_arr, original_adjacency = _edge_map(
        original_src, original_dst, n, undirected
    )
    if undirected:
        degrees = adjacency.sum(axis=0)
        original_degrees = original_adjacency.sum(axis=0)
        in_equal = out_equal = bool(np.array_equal(degrees, original_degrees))
        in_hist = out_hist = _histogram(degrees)
        original_in_hist = original_out_hist = _histogram(original_degrees)
    else:
        out_degrees = np.bincount(src_arr, minlength=n)
        in_degrees = np.bincount(dst_arr, minlength=n)
        original_out_degrees = np.bincount(original_src_arr, minlength=n)
        original_in_degrees = np.bincount(original_dst_arr, minlength=n)
        out_equal = bool(np.array_equal(out_degrees, original_out_degrees))
        in_equal = bool(np.array_equal(in_degrees, original_in_degrees))
        in_hist = _histogram(in_degrees)
        out_hist = _histogram(out_degrees)
        original_in_hist = _histogram(original_in_degrees)
        original_out_hist = _histogram(original_out_degrees)
    return {
        "input_entries": int(len(original_src_arr)),
        "shuffle_entries": int(len(src_arr)),
        "entry_count_preserved": bool(len(src_arr) == len(original_src_arr)),
        "input_adjacency_edges": int(original_adjacency.sum()),
        "shuffle_adjacency_edges": int(adjacency.sum()),
        "in_degree_preserved_by_neuron": in_equal,
        "out_degree_preserved_by_neuron": out_equal,
        "degree_preserved_by_neuron": bool(in_equal and out_equal),
        "in_degree_histogram_preserved": in_hist == original_in_hist,
        "out_degree_histogram_preserved": out_hist == original_out_hist,
        "input_in_degree_histogram": original_in_hist,
        "shuffle_in_degree_histogram": in_hist,
        "input_out_degree_histogram": original_out_hist,
        "shuffle_out_degree_histogram": out_hist,
        "overlap_with_original_map": int(np.logical_and(adjacency, original_adjacency).sum()),
        "adjacency": adjacency,
    }

def validate_shuffle_graphs() -> dict[str, object]:
    import numpy as np
    import c302

    connectome_path = str(REPO / "data/CElegansNeuronTables.xls")
    kwargs = {
        "per_neuron_stim_gain": True,
        "wide_amp_priors": True,
        "evoked_syn_priors": True,
        "dimensionless": True,
        "use_syn_filter": True,
        "aconnectome_ids_path": str(REPO / "pumpprobe/pumpprobe/aconnectome_ids.txt"),
        "edgelist_path": str(REPO / "data/herm_full_edgelist.csv"),
        "np_path": str(REPO / "data/edgelist_NP.csv"),
        "ma_path": str(REPO / "data/edgelist_MA.csv"),
    }
    intact = c302.readConnectome(connectome_path, **kwargs)
    n = int(intact.neuronSize)
    base_syn = intact.synapse
    baseline_specs = {
        "chemical": (base_syn.Wicks_SRC, base_syn.Wicks_DST, False, "Wicks_SRC", "Wicks_DST"),
        "gap": (base_syn.Gap_Junction_SRC, base_syn.Gap_Junction_DST, True, "Gap_Junction_SRC", "Gap_Junction_DST"),
        "np": (base_syn.NP_SRC, base_syn.NP_DST, False, "NP_SRC", "NP_DST"),
        "ma": (base_syn.MA_SRC, base_syn.MA_DST, False, "MA_SRC", "MA_DST"),
        "extrasynaptic_union": (base_syn.Generic_SRC, base_syn.Generic_DST, False, "Generic_SRC", "Generic_DST"),
    }
    reports: dict[str, object] = {
        "pinned_commit": PINNED_COMMIT,
        "neuron_count": n,
        "validation": "actual c302.readConnectome maps; degree exactness is reported, not assumed",
        "shuffle_disjoint": {},
    }
    for seed in (8, 9):
        shuffled = c302.readConnectome(
            connectome_path,
            shuffle_seed=seed,
            shuffle_disjoint=True,
            **kwargs,
        )
        maps: dict[str, dict[str, object]] = {}
        matrices: dict[str, object] = {}
        for name, (base_src, base_dst, undirected, src_name, dst_name) in baseline_specs.items():
            report = _degree_report(
                getattr(shuffled.synapse, src_name),
                getattr(shuffled.synapse, dst_name),
                base_src,
                base_dst,
                n,
                undirected,
            )
            matrices[name] = report.pop("adjacency")
            maps[name] = report

        original_wired = intact.synapse.adjacency_matrix(n)
        shuffled_wired = shuffled.synapse.adjacency_matrix(n)
        wired_overlap = int(np.logical_and(original_wired, shuffled_wired).sum())
        original_in_hist = _histogram(original_wired.sum(axis=0))
        shuffled_in_hist = _histogram(shuffled_wired.sum(axis=0))
        original_out_hist = _histogram(original_wired.sum(axis=1))
        shuffled_out_hist = _histogram(shuffled_wired.sum(axis=1))
        wired = {
            "input_adjacency_edges": int(original_wired.sum()),
            "shuffle_adjacency_edges": int(shuffled_wired.sum()),
            "edge_count_preserved": bool(original_wired.sum() == shuffled_wired.sum()),
            "zero_overlap_with_intact": wired_overlap == 0,
            "overlap_edges": wired_overlap,
            "in_degree_preserved_by_neuron": bool(
                np.array_equal(original_wired.sum(axis=0), shuffled_wired.sum(axis=0))
            ),
            "out_degree_preserved_by_neuron": bool(
                np.array_equal(original_wired.sum(axis=1), shuffled_wired.sum(axis=1))
            ),
            "in_degree_histogram_preserved": original_in_hist == shuffled_in_hist,
            "out_degree_histogram_preserved": original_out_hist == shuffled_out_hist,
            "input_in_degree_histogram": original_in_hist,
            "shuffle_in_degree_histogram": shuffled_in_hist,
            "input_out_degree_histogram": original_out_hist,
            "shuffle_out_degree_histogram": shuffled_out_hist,
        }
        disjoint_checks = [wired["zero_overlap_with_intact"]]
        for name, values in maps.items():
            reference_overlap = (
                int(np.logical_and(matrices[name], original_wired).sum())
                if name in ("chemical", "gap")
                else values["overlap_with_original_map"]
            )
            values["overlap_with_reference"] = reference_overlap
            values["zero_overlap_with_reference"] = reference_overlap == 0
            disjoint_checks.extend((
                values["entry_count_preserved"],
                values["zero_overlap_with_reference"],
            ))
        map_degrees = {
            name: {
                "per_neuron_exact": values["degree_preserved_by_neuron"],
                "degree_histograms_exact": (
                    values["in_degree_histogram_preserved"]
                    and values["out_degree_histogram_preserved"]
                ),
            }
            for name, values in maps.items()
        }
        result = {
            "wired_combined_adjacency": wired,
            "maps": maps,
            "degree_preservation": {
                "per_layer": map_degrees,
                "combined_wired_per_neuron_exact": bool(
                    wired["in_degree_preserved_by_neuron"] and wired["out_degree_preserved_by_neuron"]
                ),
                "combined_wired_histograms_exact": bool(
                    wired["in_degree_histogram_preserved"] and wired["out_degree_histogram_preserved"]
                ),
                "combined_wired_edge_count_exact": wired["edge_count_preserved"],
            },
            "disjointness_and_entry_counts_passed": bool(all(disjoint_checks)),
        }
        reports["shuffle_disjoint"][str(seed)] = result
        write_json(OUT / "shuffle_graph_diagnostics.json", reports)
        if not result["disjointness_and_entry_counts_passed"]:
            raise RuntimeError(
                f"actual c302.readConnectome disjointness/entry-count check failed for seed {seed}; "
                "see shuffle_graph_diagnostics.json"
            )
    print(
        "[graph] actual c302 maps pass zero-overlap/entry checks; per-node degree caveats recorded",
        flush=True,
    )
    return reports


OBSERVER_MODEL_FLAGS = [
    "--per-neuron-stim-gain",
    "--wide-amp-priors",
    "--evoked-syn-priors",
    "--direct-global-guide",
    "--dimensionless-physiology",
    "--syn-filter",
    "--stim-actuator",
    "--stim-tau-rise", "0.08",
    "--stim-tau-decay", "0.4",
    "--latent-ssm",
    "--latent-ssm-dim", "16",
    "--ssm-encoder", "gru",
    "--ssm-split-latent",
    "--ssm-artifact-dim", "8",
    "--ssm-variational-traj",
    "--ssm-smoother",
    "--ssm-state-observer",
    "--ssm-min-decay", "0.90",
    "--worm-latent-dim", "8",
    "--tau-np-prior", "4.0",
    "--tau-ma-prior", "1.0",
    "--tau-mod-prior-std", "0.5",
    "--shuffle-disjoint",
]
OBSERVER_TRAIN_FLAGS = [
    "--freeze-non-prestim",
    "--causal-preprocess",
    "--rollout-loss-weight", "0.35",
    "--overshoot-loss-weight", "0.25",
    "--kernel-loss-weight", "0.5",
    "--hop1-loss-weight", "1.7",
    "--stim-loss-weight", "2.5",
]
OBSERVER_EVAL_FLAGS = ["--no-prestim-encoder"]


def tail_log(path: Path, offset: int, prefix: str) -> int:
    if not path.is_file():
        return offset
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        stream.seek(offset)
        lines = stream.readlines()
        offset = stream.tell()
    for line in lines:
        print(f"{prefix}{line.rstrip()}", flush=True)
    return offset


def run_observer_shuffle(inputs: dict[str, Path], shuffle_seed: int, gpu: str) -> None:
    assert_worker_gpu(gpu)
    tag = f"shuffle{shuffle_seed}"
    run_out = OUT / f"observer_{tag}"
    run_dir = run_out / "fold0" / f"{tag}_seed42"
    run_dir.mkdir(parents=True, exist_ok=True)
    locked_split = inputs["controls"] / "fold_0.json"
    output_split = run_out / "fold_0.json"
    shutil.copy2(locked_split, output_split)

    stage1_dir = STAGE1 / "fold0" / f"{tag}_seed42"
    stage1_checkpoints = list(stage1_dir.glob("vae_epoch_*.pt"))
    if len(stage1_checkpoints) != 1:
        raise RuntimeError(f"expected one staged Stage-1 checkpoint in {stage1_dir}, got {stage1_checkpoints}")
    stage1_checkpoint = stage1_checkpoints[0]
    train_log = run_dir / "train.log"
    launcher = run_out / "launcher.log"
    cache = inputs["original"] / "randi_causal_pre40.npz"
    train_cmd = [
        sys.executable, "pyro_svi_vae.py",
        str(OBSERVER_EPOCHS), "5",
        "--source", "randi",
        "--dataset-cache", str(cache),
        "--split-file", str(locked_split),
        "--seed", "42",
        "--batch-size", "32",
        "--substeps", "4",
        "--pre-vols", "40",
        "--post-vols", "50",
        "--lr", "0.004",
        "--snapshot-dir", str(run_dir),
        "--init-from", str(stage1_checkpoint),
    ] + OBSERVER_MODEL_FLAGS + [
        "--shuffle-connectome", str(shuffle_seed),
    ] + OBSERVER_TRAIN_FLAGS
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONUNBUFFERED"] = "1"
    offset = 0
    with launcher.open("w", encoding="utf-8") as log:
        log.write(">>> train " + " ".join(train_cmd) + "\n")
        log.flush()
        with train_log.open("w", encoding="utf-8") as training_stream:
            proc = subprocess.Popen(
                train_cmd, cwd=str(REPO), env=env, stdout=training_stream,
                stderr=subprocess.STDOUT, text=True,
            )
            while proc.poll() is None:
                offset = tail_log(train_log, offset, f"[{tag}/epoch] ")
                time.sleep(5)
            return_code = proc.wait()
    offset = tail_log(train_log, offset, f"[{tag}/epoch] ")
    if return_code != 0:
        raise RuntimeError(f"observer {tag} training failed rc={return_code}; see {train_log}")
    candidates = []
    for metric_path in run_dir.glob("metrics_epoch_*.json"):
        metric_record = json.loads(metric_path.read_text())
        epoch = int(metric_record.get("epoch", 0))
        score = (metric_record.get("val", {}) or {}).get("post_inlier_r2")
        if score is not None and float(score) == float(score) and abs(float(score)) != float("inf"):
            candidates.append((float(score), epoch, metric_path))
    if not candidates:
        raise RuntimeError(f"no finite post_inlier_r2 validation metrics found in {run_dir}")
    _, best_epoch, _ = max(candidates, key=lambda item: (item[0], item[1]))
    checkpoint = run_dir / f"vae_epoch_{best_epoch}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"selected Stage-2 checkpoint missing: {checkpoint}")

    eval_path = run_dir / "eval16.json"
    eval_log = run_dir / "eval.log"
    eval_cmd = [
        sys.executable, "tools/eval_checkpoint.py",
        "--cache", str(cache),
        "--split-file", str(locked_split),
        "--checkpoint", str(checkpoint),
        "--out", str(eval_path),
        "--shuffle-seed", str(shuffle_seed),
        "--substeps", "4",
        "--pre-vols", "40",
        "--num-samples", "16",
    ] + OBSERVER_MODEL_FLAGS + OBSERVER_EVAL_FLAGS
    with launcher.open("a", encoding="utf-8") as log:
        log.write(">>> eval " + " ".join(eval_cmd) + "\n")
        log.flush()
    with eval_log.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            eval_cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            log.flush()
            print(f"[{tag}/eval] {line.rstrip()}", flush=True)
        return_code = proc.wait()
    if return_code != 0:
        raise RuntimeError(f"observer {tag} evaluation failed rc={return_code}; see {eval_log}")
    evaluation = json.loads(eval_path.read_text())

    generated_split = json.loads(output_split.read_text())
    locked_json = json.loads(locked_split.read_text())
    split_check = {
        "shuffle_seed": shuffle_seed,
        "locked_source_sha256": sha256_file(locked_split),
        "generated_sha256": sha256_file(output_split),
        "exact_json_equal": generated_split == locked_json,
        "byte_identical": output_split.read_bytes() == locked_split.read_bytes(),
    }
    write_json(OUT / f"observer_shuffle{shuffle_seed}_split_check.json", split_check)
    if not split_check["exact_json_equal"] or not split_check["byte_identical"]:
        raise RuntimeError(f"{tag} result split does not exactly preserve locked fold_0.json")

    evaluation.update({
        "fold": 0,
        "tag": tag,
        "train_seed": 42,
        "selected_epoch": best_epoch,
        "selected_val_metric": "post_inlier_r2",
    })
    write_json(run_out / "summary.json", {
        "gate": {
            "metric": "evoked_hop1_r2",
            "pass": False,
            "reason": "single shuffled run; matched 3-vs-3 gate is computed from actual result JSONs",
        },
        "runs": [evaluation],
    })

def run_unc31(inputs: dict[str, Path], gpu: str) -> None:
    assert_worker_gpu(gpu)
    out = OUT / "unc31_wt_frozen_tier1_calib.json"
    cmd = [
        sys.executable, "tools/eval_unc31_knockout.py",
        "--unc31-cache", str(inputs["original"] / "randi_unc31_causal_pre40.npz"),
        "--wt-cache", str(inputs["original"] / "randi_causal_pre40.npz"),
        "--split-file", str(inputs["controls"] / "fold_0.json"),
        "--split-checkpoint", str(inputs["controls"] / "unc31_checkpoint.pt"),
        "--out", str(out),
        "--unc31-tier1-calib",
        "--calib-folds", "3",
        "--calib-steps", "10",
        "--substeps", "4",
        "--pre-vols", "40",
        "--num-samples", "8",
        "--evoked-syn-priors",
        "--tau-np-prior", "1.0",
        "--tau-ma-prior", "1.0",
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONUNBUFFERED"] = "1"
    log_path = OUT / "unc31_launcher.log"
    with log_path.open("w", encoding="utf-8") as log:
        log.write(">>> " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.Popen(
            cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            log.flush()
            print(f"[unc31] {line.rstrip()}", flush=True)
        return_code = proc.wait()
    if return_code != 0:
        raise RuntimeError(f"unc31 evaluation failed rc={return_code}; see {log_path}")


def wait_workers(workers: list[tuple[str, subprocess.Popen]]) -> None:
    while any(proc.poll() is None for _, proc in workers):
        print("[workers] " + " ".join(f"{name}={proc.poll()}" for name, proc in workers), flush=True)
        time.sleep(60)
    codes = {name: proc.returncode for name, proc in workers}
    if any(code != 0 for code in codes.values()):
        raise RuntimeError(f"worker failure(s): {codes}")




def run_worker(name: str, gpu: str) -> None:
    # Apply the same visibility mask before the worker's first Torch import.
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    inputs = worker_inputs()
    if name in ("shuffle8", "shuffle9"):
        run_observer_shuffle(inputs, int(name.removeprefix("shuffle")), gpu)
    elif name == "unc31":
        run_unc31(inputs, gpu)
    else:
        raise ValueError(f"unknown worker {name!r}")


def _record_metric(record: object, metric: str) -> float | None:
    if not isinstance(record, dict):
        return None
    metrics = record.get("metrics")
    if not isinstance(metrics, dict):
        metrics = record
    value = metrics.get(metric)
    if value is None:
        return None
    return float(value)


def observer_baseline(summary_path: Path, disjoint_shuffle7_path: Path) -> dict[str, object]:
    import math

    source = json.loads(summary_path.read_text())
    observer = source.get("observer")
    if not isinstance(observer, dict):
        raise ValueError("observer_summary.json is missing its 'observer' object")
    expected_seeds = (42, 43, 44)
    by_seed = observer.get("intact_by_seed")
    if not isinstance(by_seed, dict):
        raise ValueError("observer_summary.json is missing observer.intact_by_seed")
    intact_values = {}
    for seed in expected_seeds:
        value = _record_metric(by_seed.get(f"seed{seed}"), "evoked_hop1_r2")
        if value is None:
            raise ValueError(f"observer summary lacks seed{seed} evoked_hop1_r2")
        intact_values[str(seed)] = value
    shuffle7_hash = sha256_file(disjoint_shuffle7_path)
    if shuffle7_hash != DISJOINT_SHUFFLE7_EVAL_SHA256:
        raise ValueError("shuffle7 eval16 is not the recovered, verified disjoint result")
    shuffle7 = _record_metric(json.loads(disjoint_shuffle7_path.read_text()), "evoked_hop1_r2")
    if shuffle7 is None:
        raise ValueError("recovered disjoint shuffle7 eval16 lacks evoked_hop1_r2")
    protocol_seeds = source.get("protocol", {}).get("observer_seeds")
    if protocol_seeds is None or tuple(map(int, protocol_seeds)) != expected_seeds:
        raise ValueError(f"observer summary seeds differ from 42/43/44: {protocol_seeds}")
    if any(not math.isfinite(value) for value in (*intact_values.values(), shuffle7)):
        raise ValueError("observer baseline contains non-finite metrics")
    return {
        "intact_by_seed": intact_values,
        "shuffle7_evoked_hop1_r2": shuffle7,
        "shuffle7_eval16_sha256": shuffle7_hash,
        "summary_sha256": sha256_file(summary_path),
    }


def validate_generated_shuffles(inputs: dict[str, Path]) -> dict[int, dict[str, object]]:
    source_path = inputs["controls"] / "fold_0.json"
    source_bytes = source_path.read_bytes()
    source_split = json.loads(source_bytes)
    split_checks: list[dict[str, object]] = []
    results: dict[int, dict[str, object]] = {}
    for seed in (8, 9):
        run_out = OUT / f"observer_shuffle{seed}"
        generated_path = run_out / "fold_0.json"
        summary_path = run_out / "summary.json"
        if not generated_path.is_file() or not summary_path.is_file():
            raise FileNotFoundError(f"shuffle{seed} did not produce fold_0.json and summary.json")
        generated_split = json.loads(generated_path.read_text())
        equal = generated_split == source_split
        byte_equal = generated_path.read_bytes() == source_bytes
        split_checks.append({
            "shuffle_seed": seed,
            "generated_file": str(generated_path),
            "exact_json_split_equal": equal,
            "byte_identical": byte_equal,
            "generated_sha256": sha256_file(generated_path),
        })
        if not equal or not byte_equal:
            write_json(OUT / "generated_split_validation.json", {
                "source_file": str(source_path),
                "source_sha256": sha256_file(source_path),
                "checks": split_checks,
            })
            raise RuntimeError(f"shuffle{seed} result split differs from locked fold_0.json")

        summary = json.loads(summary_path.read_text())
        runs = summary.get("runs", [])
        matches = [
            record for record in runs
            if record.get("tag") == f"shuffle{seed}"
            and int(record.get("fold", -1)) == 0
            and int(record.get("train_seed", -1)) == 42
        ]
        if len(matches) != 1 or len(runs) != 1:
            raise RuntimeError(f"shuffle{seed} summary must contain exactly its fold0 train_seed42 run")
        run = matches[0]
        if run.get("selected_val_metric") != "post_inlier_r2":
            raise RuntimeError(f"shuffle{seed} did not use post_inlier_r2 validation")
        eval_path = run_out / "fold0" / f"shuffle{seed}_seed42" / "eval16.json"
        if not eval_path.is_file():
            raise FileNotFoundError(eval_path)
        evaluation = json.loads(eval_path.read_text())
        metric = _record_metric(evaluation, "evoked_hop1_r2")
        post_metric = _record_metric(evaluation, "post_inlier_r2")
        if metric is None or post_metric is None:
            raise ValueError(f"shuffle{seed} eval16.json lacks required metrics")
        if not all(map(lambda value: value == value and abs(value) != float("inf"), (metric, post_metric))):
            raise ValueError(f"shuffle{seed} eval16.json has non-finite metrics")
        checkpoint = Path(str(evaluation.get("checkpoint", "")))
        if not checkpoint.is_file():
            raise FileNotFoundError(f"selected checkpoint missing: {checkpoint}")
        results[seed] = {
            "evoked_hop1_r2": metric,
            "post_inlier_r2": post_metric,
            "selected_epoch": int(run["selected_epoch"]),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
        }
    write_json(OUT / "generated_split_validation.json", {
        "source_file": str(source_path),
        "source_sha256": sha256_file(source_path),
        "checks": split_checks,
    })
    return results


def summarize_controls(baseline: dict[str, object],
                       shuffles: dict[int, dict[str, object]]) -> dict[str, object]:
    from math import isfinite, sqrt
    from statistics import mean, stdev

    metric = "evoked_hop1_r2"
    intact_values = baseline["intact_by_seed"]
    if set(intact_values) != {"42", "43", "44"}:
        raise ValueError("comparison requires observer metrics for intact seeds 42/43/44")
    shuffle_values = {
        7: float(baseline["shuffle7_evoked_hop1_r2"]),
        8: float(shuffles[8][metric]),
        9: float(shuffles[9][metric]),
    }
    intact = [float(intact_values[str(seed)]) for seed in (42, 43, 44)]
    shuffled = [shuffle_values[seed] for seed in (7, 8, 9)]
    if not all(isfinite(value) for value in (*intact, *shuffled)):
        raise ValueError("topology comparison contains non-finite metrics")
    intact_mean, intact_std = mean(intact), stdev(intact)
    shuffle_mean, shuffle_std = mean(shuffled), stdev(shuffled)
    delta = intact_mean - shuffle_mean
    se = sqrt(intact_std**2 / 3.0 + shuffle_std**2 / 3.0)
    return {
        "metric": metric,
        "intact_by_seed": intact_values,
        "shuffle_by_seed": {str(seed): value for seed, value in shuffle_values.items()},
        "intact_mean": intact_mean,
        "intact_sample_std": intact_std,
        "shuffle_mean": shuffle_mean,
        "shuffle_sample_std": shuffle_std,
        "delta": delta,
        "se": se,
        "delta_over_se": delta / se if se > 0 else None,
        "se_formula": "sqrt(s_intact^2/3 + s_shuffle^2/3)",
        "meets_numeric_rule": intact_mean > 0.0 and delta > se,
        "numeric_rule": "intact_mean > 0 and delta > SE",
        "comparison_scope": TOPOLOGY_COMPARISON_SCOPE,
        "eligible_as_matched_gate": False,
        "observer_summary": "observer_summary.json",
        "observer_summary_sha256": baseline["summary_sha256"],
        "disjoint_shuffle7_eval16_sha256": baseline["shuffle7_eval16_sha256"],
        "new_shuffle_results": {str(seed): shuffles[seed] for seed in (8, 9)},
    }


def validate_unc31_result(path: Path) -> dict[str, object]:
    result = json.loads(path.read_text())
    coverage = result.get("unc31_recording_counts", {})
    if coverage.get("n_recordings") != 15 or coverage.get("n_trials") != 527:
        raise RuntimeError(f"unc-31 result reports unexpected cohort coverage: {coverage}")
    cv = result.get("unc31_tier1_calib_cv", {})
    if cv.get("n_folds") != 3 or len(cv.get("folds", [])) != 3 or cv.get("ttt_steps") != 10:
        raise RuntimeError("unc-31 result does not contain the requested 3-fold, 10-step Tier-1 calibration")
    return {
        "result_file": str(path),
        "result_sha256": sha256_file(path),
        "unc31_recording_counts": coverage,
        "calibration_folds": cv["n_folds"],
        "calibration_steps": cv["ttt_steps"],
    }


def archive_results() -> None:
    with tarfile.open(ARCHIVE, "w:gz") as archive:
        for path in sorted(OUT.rglob("*")):
            if path.is_file():
                archive.add(path, arcname=path.relative_to(OUT))


def update_output_hashes(provenance: dict[str, object]) -> None:
    files: dict[str, str] = {}
    if OUT.exists():
        for path in sorted(OUT.rglob("*")):
            if path.is_file() and path.name != "provenance.json" and path.suffix != ".pt":
                files[str(path.relative_to(OUT))] = sha256_file(path)
    provenance["output_sha256"] = files
    write_json(OUT / "provenance.json", provenance)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("shuffle8", "shuffle9", "unc31"))
    parser.add_argument("--gpu")
    args = parser.parse_args()
    if args.worker:
        if not args.gpu:
            raise ValueError("--gpu is required for workers")
        run_worker(args.worker, args.gpu)
        return

    inputs = find_inputs()
    input_hashes = verify_input_manifest(inputs)
    baseline = observer_baseline(
        inputs["controls"] / "observer_summary.json",
        inputs["controls"] / "observer_disjoint_shuffle7_eval16.json",
    )
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError(f"refusing to overwrite existing results in {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    provenance: dict[str, object] = {
        "status": "running",
        "phase": "setup",
        "started_unix": time.time(),
        "pinned_repo_commit": PINNED_COMMIT,
        "kernel_script_sha256": sha256_file(SCRIPT),
        "inputs": {
            "controls_dir": str(inputs["controls"]),
            "original_dir": str(inputs["original"]),
            "sha256": input_hashes,
            "stage1_epoch_map": {},
            "unc31_checkpoint_expected_origin": "p7_exp3_prior_equal/fold0/intact_seed42/vae_epoch_15.pt",
        },
        "configuration": {
            "folds": 5,
            "fold_indices": [0],
            "split_source": "hash-verified historical controls/fold_0.json",
            "observer_runner": "direct pyro_svi_vae.py + eval_checkpoint.py with locked split_file",
            "observer_train_seed": 42,
            "shuffle_seeds": [8, 9],
            "observer_epochs": OBSERVER_EPOCHS,
            "validation_metric": "post_inlier_r2",
            "pre_vols": 40,
            "post_vols": 50,
            "shuffle_disjoint": True,
            "extrasynaptic_model_flags": False,
            "unc31": {
                "tier": "tier1",
                "calibration_folds": 3,
                "calibration_steps": 10,
                "pre_vols": 40,
                "substeps": 4,
                "num_samples": 8,
                "tau_np_prior": 1.0,
                "tau_ma_prior": 1.0,
            },
        },
    }
    update_output_hashes(provenance)
    try:
        provenance["phase"] = "pinned-repository"
        provenance["code"] = setup_repo(inputs)
        selectors, devices = cuda_inventory()
        provenance["gpu"] = devices
        provenance["gpu_assignments"] = {
            "shuffle8_selector": selectors[0],
            "shuffle9_selector": selectors[1] if len(devices) >= 2 else selectors[0],
            "unc31_selector": selectors[0],
            "shuffle_mode": "parallel" if len(devices) >= 2 else "sequential_single_gpu",
        }
        write_json(OUT / "provenance.json", provenance)
        print(f"[setup] pinned commit {PINNED_COMMIT}; GPU(s)={devices}", flush=True)

        provenance["phase"] = "preflight"
        stage1 = stage_stage1(inputs)
        provenance["inputs"]["stage1_epoch_map"] = {
            str(seed): record["selected_epoch"] for seed, record in stage1.items()
        }
        provenance["inputs"]["weights_sha256"] = {
            "shuffle8_stage1.pt": input_hashes["shuffle8_stage1.pt"],
            "shuffle9_stage1.pt": input_hashes["shuffle9_stage1.pt"],
            "unc31_checkpoint.pt": input_hashes["unc31_checkpoint.pt"],
        }
        write_json(OUT / "staged_inputs.json", {
            "stage1": stage1,
            "unc31_checkpoint": str(inputs["controls"] / "unc31_checkpoint.pt"),
            "unc31_checkpoint_sha256": provenance["inputs"]["weights_sha256"]["unc31_checkpoint.pt"],
        })
        preflight = preflight_splits_and_cohort(inputs, input_hashes)
        validate_shuffle_graphs()
        provenance["preflight"] = preflight
        provenance["graph_diagnostics"] = str(OUT / "shuffle_graph_diagnostics.json")
        write_json(OUT / "provenance.json", provenance)

        worker_env = os.environ.copy()
        worker_env["PHASE8A_CONTROLS_INPUT_DIR"] = str(inputs["controls"])
        worker_env["PHASE8A_ORIGINAL_INPUT_DIR"] = str(inputs["original"])
        provenance["phase"] = "shuffle-training"
        if len(devices) >= 2:
            workers = [
                ("shuffle8", subprocess.Popen(
                    [sys.executable, str(SCRIPT), "--worker", "shuffle8", "--gpu", selectors[0]],
                    env=worker_env,
                )),
                ("shuffle9", subprocess.Popen(
                    [sys.executable, str(SCRIPT), "--worker", "shuffle9", "--gpu", selectors[1]],
                    env=worker_env,
                )),
            ]
            wait_workers(workers)
        else:
            print("[gpu] one T4 visible; running shuffle8 then shuffle9 sequentially", flush=True)
            for worker_name in ("shuffle8", "shuffle9"):
                wait_workers([(
                    worker_name,
                    subprocess.Popen(
                        [sys.executable, str(SCRIPT), "--worker", worker_name, "--gpu", selectors[0]],
                        env=worker_env,
                    ),
                )])

        provenance["phase"] = "split-and-result-validation"
        shuffle_results = validate_generated_shuffles(inputs)
        provenance["weights_output_sha256"] = {
            f"shuffle{seed}_selected.pt": record["checkpoint_sha256"]
            for seed, record in shuffle_results.items()
        }
        topology = summarize_controls(baseline, shuffle_results)
        write_json(OUT / "observer_disjoint_shuffle_descriptive.json", topology)
        provenance["topology_result"] = topology
        print(f"[topology] descriptive delta={topology['delta']:.6g} SE={topology['se']:.6g}", flush=True)
        write_json(OUT / "provenance.json", provenance)

        provenance["phase"] = "unc31-calibration"
        write_json(OUT / "provenance.json", provenance)
        unc_worker = subprocess.Popen(
            [sys.executable, str(SCRIPT), "--worker", "unc31", "--gpu", selectors[0]],
            env=worker_env,
        )
        wait_workers([("unc31", unc_worker)])
        provenance["unc31_result"] = validate_unc31_result(OUT / "unc31_wt_frozen_tier1_calib.json")

        provenance["status"] = "complete"
        provenance["phase"] = "complete"
        provenance["finished_unix"] = time.time()
        print("[complete] topology comparison and unc-31 calibration recorded", flush=True)
    except BaseException as exc:
        provenance["status"] = "failed"
        provenance["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        provenance["finished_unix"] = time.time()
        raise
    finally:
        update_output_hashes(provenance)
        archive_results()
        print(f"[archive] {ARCHIVE}", flush=True)


if __name__ == "__main__":
    main()
