#!/usr/bin/env python3
"""Train and lock matched intact/disjoint Phase 8A topology runs."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "tools") not in sys.path:
    sys.path.insert(0, str(REPO / "tools"))
import run_phase8a_factorial as factorial

PAIRS = ((42, 7), (43, 8), (44, 9))
SEEDS = tuple(seed for seed, _ in PAIRS)
SHUFFLE_BY_SEED = dict(PAIRS)
LANE_BY_SEED = {42: 0, 43: 1, 44: 0}
LANE_SEEDS = {0: (42, 44), 1: (43,)}
DRAWS = 16
STAGE1_EPOCH = 20
STAGE1_MODEL_FLAGS = (
    "--substeps", "4", "--pre-vols", "40", "--per-neuron-stim-gain",
    "--wide-amp-priors", "--evoked-syn-priors", "--direct-global-guide",
    "--dimensionless-physiology", "--heterogeneous-leak-gauge", "--syn-filter",
    "--stim-actuator",
)
THREAD_ENV = {
    "OMP_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
}
RELEASE_RULES = {
    "scope": "Fold 0 descriptive screening only; not a significance or noninferiority test",
    "zero_shot_and_ttt_d": {
        "mean_intact_evoked_hop1_r2": "strictly greater than 0",
        "paired_delta": "mean(intact - disjoint) strictly greater than sample SD of paired deltas / sqrt(3)",
        "all_three_intact_evoked_stim_r2": "strictly greater than 0",
    },
    "paired_delta_change": "delta_ttt_d - delta_zero_shot greater than or equal to 0, without rounding",
    "missing_duplicate_incomplete_or_nonfinite_input": "fail closed",
}
ZERO_SHOT_RULES = {
    "scope": "descriptive zero-shot fold diagnostics; no stopping rule",
    "zero_shot": RELEASE_RULES["zero_shot_and_ttt_d"],
    "missing_duplicate_incomplete_or_nonfinite_input": "fail closed",
}
SOURCE_FILES = (
    "c302.py", "pyro_svi_vae.py", "pyro_svi_c302.py", "vae.py", "tcn.py", "utils.py",
    "tools/eval_checkpoint.py", "tools/kernel_metrics.py", "tools/run_phase8a_factorial.py",
    "tools/run_phase8a_topology.py", "data/CElegansNeuronTables.xls",
    "data/herm_full_edgelist.csv", "data/edgelist_NP.csv", "data/edgelist_MA.csv",
    "pumpprobe/pumpprobe/aconnectome_ids.txt",
)
GRAPH_BUFFERS = {
    "chemical": (
        "decoder.model.synapse.wicks.synapseInput",
        "decoder.model.synapse.wicks.synapseOutput",
        "decoder.model.synapse.wicks.synapseWeight",
    ),
    "gap": (
        "decoder.model.synapse.general.synapseInput",
        "decoder.model.synapse.general.synapseOutput",
        "decoder.model.synapse.general.synapseWeight",
    ),
}
NEURON_COUNT_KEY = "decoder.model.Neuron.conductance.G"
PRIMARY_GRAPH_FIELDS = ("evoked_hop1_r2", "evoked_stim_r2")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: object) -> None:
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def verify_inputs(cache: Path, split_file: Path, *, fold: int = 0,
                  split_sha256: str | None = None) -> dict[str, object]:
    import numpy as np

    if fold == 0 and split_sha256 in (None, factorial.SPLIT_SHA):
        split_sha256 = factorial.SPLIT_SHA
    elif fold not in range(1, 5) or not split_sha256:
        raise ValueError("Use the original Fold-0 split or supply a locked digest for Fold 1–4")

    ids_file = REPO / "pumpprobe/pumpprobe/aconnectome_ids.txt"
    sources = {
        "cache": (cache, factorial.CACHE_SHA),
        "split": (split_file, split_sha256),
        "neuron_ids": (ids_file, factorial.IDS_SHA),
    }
    for name, (path, expected) in sources.items():
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"{name} does not match the locked Phase-8A input: {path}")

    with np.load(cache, allow_pickle=False) as raw:
        meta = json.loads(str(raw["meta_json"][0]))
        if tuple(int(value) for value in raw["stim_shape"]) != (3184, 90, 300):
            raise ValueError("unexpected WT cache dimensions")
    if len(meta) != 3184:
        raise ValueError("WT cache metadata does not contain the locked 3184 trials")

    split = json.loads(split_file.read_text(encoding="utf-8"))
    if not isinstance(split, dict) or set(split) != {"train", "val", "test"}:
        raise ValueError("split must contain exactly train, val, and test")
    if any(not isinstance(values, list) or not values for values in split.values()):
        raise ValueError("split partitions must be nonempty lists")
    trial_counts = {key: len(value) for key, value in split.items()}
    if fold == 0 and trial_counts != {"train": 2031, "val": 516, "test": 637}:
        raise ValueError("unexpected locked Fold-0 trial counts")
    if any(type(index) is not int for values in split.values() for index in values):
        raise ValueError("split indices must be integers")
    all_indices = [index for values in split.values() for index in values]
    if sorted(all_indices) != list(range(len(meta))):
        raise ValueError("trials are not a complete, disjoint partition")
    groups = {
        key: {int(meta[index]["rec_id"]) for index in values}
        for key, values in split.items()
    }
    if sum(len(group) for group in groups.values()) != len(set.union(*groups.values())):
        raise ValueError("recording leakage across partitions")
    recording_counts = {key: len(value) for key, value in groups.items()}
    if recording_counts != {"train": 70, "val": 18, "test": 22}:
        raise ValueError(f"unexpected recording counts for Fold {fold}: {recording_counts}")
    return {
        "sha256": {name: expected for name, (_, expected) in sources.items()},
        "cache_filename": cache.name,
        "split_source_filename": split_file.name,
        "split_archive_path": f"fold_{fold}.json",
        "trial_counts": trial_counts,
        "recording_counts": recording_counts,
        "split_sha256": split_sha256,
        "cache_sha256": factorial.CACHE_SHA,
    }


def gpu_lanes(torch) -> tuple[list[dict[str, str]], list[str]]:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("exactly two visible CUDA devices are required; refusing CPU or non-paired execution")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    selectors = visible.split(",") if visible and visible.strip().lower() != "all" else ["0", "1"]
    selectors = [selector.strip() for selector in selectors]
    if len(selectors) != 2 or any(not selector for selector in selectors) or len(set(selectors)) != 2:
        raise RuntimeError("CUDA visibility does not identify exactly two distinct device lanes")
    names = [str(torch.cuda.get_device_name(index)) for index in range(2)]
    if any("T4" not in name.upper() for name in names):
        raise RuntimeError(f"expected exactly two T4 devices, found {names}")
    envs = [
        {**os.environ, **THREAD_ENV, "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": selector}
        for selector in selectors
    ]
    lanes = [
        {"lane": str(index), "visible_selector": selectors[index], "gpu_name": names[index]}
        for index in range(2)
    ]
    return envs, lanes


def run_logged(command: list[str], env: dict[str, str], log_path: Path, label: str) -> None:
    prefixes = ("Dataset ready", "Warm start", "Stage-2", "Epoch ", "  Val  |")
    with log_path.open("w", encoding="utf-8", buffering=1) as log:
        with subprocess.Popen(
            command, cwd=REPO, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True,
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                if line.startswith(prefixes):
                    print(f"[{label}] {line.rstrip()}", flush=True)
            status = process.wait()
    if status:
        print("\n".join(log_path.read_text(encoding="utf-8").splitlines()[-45:]), file=sys.stderr, flush=True)
        raise RuntimeError(f"{label} failed with exit {status}; see {log_path}")


def _case_name(seed: int, shuffle_seed: int | None) -> str:
    return f"seed{seed}_intact" if shuffle_seed is None else f"seed{seed}_shuffle{shuffle_seed}"


def _case_key(seed: int, shuffle_seed: int | None) -> tuple[int, int | None]:
    return seed, shuffle_seed


def _arm_order(stage: str, seed: int) -> tuple[str, str]:
    stage1 = {
        42: ("intact", "disjoint"),
        43: ("disjoint", "intact"),
        44: ("intact", "disjoint"),
    }
    if stage == "stage1":
        return stage1[seed]
    if stage == "stage2":
        return tuple(reversed(stage1[seed]))
    raise ValueError(f"unknown stage {stage!r}")


def _stage1_command(cache: Path, split: Path, directory: Path, seed: int,
                    shuffle_seed: int | None) -> list[str]:
    command = [
        sys.executable, "-u", "pyro_svi_vae.py", "20", "20",
        "--source", "randi", "--dataset-cache", str(cache), "--split-file", str(split),
        "--snapshot-dir", str(directory), "--seed", str(seed), "--batch-size", "64",
        "--lr", "0.004", "--post-vols", "50", "--causal-preprocess",
        "--val-num-samples", str(DRAWS), "--skip-test-eval",
        *STAGE1_MODEL_FLAGS,
        "--kernel-loss-weight", "0.5", "--hop1-loss-weight", "1.7", "--stim-loss-weight", "2.5",
    ]
    if shuffle_seed is not None:
        command.extend(("--shuffle-connectome", str(shuffle_seed), "--shuffle-disjoint"))
    return command


def _stage2_command(cache: Path, split: Path, directory: Path, source: Path,
                    seed: int, shuffle_seed: int | None) -> list[str]:
    command = [
        sys.executable, "-u", "pyro_svi_vae.py", "15", "5",
        "--dataset-cache", str(cache), "--split-file", str(split), "--init-from", str(source),
        "--snapshot-dir", str(directory), "--seed", str(seed),
        *factorial.MODEL_FLAGS, *factorial.TRAIN_FLAGS,
    ]
    switches = factorial.config("heterogeneous_off")
    if switches["clamp_unit_leak"]:
        command.append("--clamp-unit-leak")
    if not switches["ssm_prestim_physics"]:
        command.append("--no-ssm-prestim-physics")
    if shuffle_seed is not None:
        command.extend(("--shuffle-connectome", str(shuffle_seed), "--shuffle-disjoint"))
    return command


def _metric_values(record: dict[str, object], *, label: str) -> dict[str, float]:
    value = record.get("val")
    if not isinstance(value, dict):
        raise ValueError(f"missing validation metrics in {label}")
    scores = {metric: value.get(metric) for metric in factorial.PRIMARY_METRICS}
    if any(not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(float(score))
           for score in scores.values()):
        raise ValueError(f"missing or nonfinite primary validation metric in {label}")
    return {metric: float(score) for metric, score in scores.items()}


def _validate_stage1(directory: Path) -> dict[str, object]:
    metrics_path = directory / f"metrics_epoch_{STAGE1_EPOCH}.json"
    checkpoint = directory / f"vae_epoch_{STAGE1_EPOCH}.pt"
    record = json.loads(metrics_path.read_text(encoding="utf-8"))
    if record.get("epoch") != STAGE1_EPOCH or record.get("test") != {}:
        raise ValueError(f"Stage-1 was not validation-only through epoch {STAGE1_EPOCH}: {metrics_path}")
    values = _metric_values(record, label=str(metrics_path))
    import torch

    snapshot = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if snapshot.get("EPOCHS_RUN") != STAGE1_EPOCH:
        raise ValueError(f"Stage-1 checkpoint has an unexpected epoch: {checkpoint}")
    return {
        "checkpoint_sha256": sha256(checkpoint),
        "validation": {"epoch": STAGE1_EPOCH, "primary_metrics": values},
    }


def _numpy_buffer(state: Mapping[str, Any], name: str):
    import numpy as np

    value = state.get(name)
    if value is None or not hasattr(value, "detach"):
        raise ValueError(f"checkpoint lacks graph buffer {name}")
    result = np.ascontiguousarray(value.detach().cpu().numpy())
    if result.ndim != 1:
        raise ValueError(f"graph buffer must be one-dimensional: {name}")
    return result


def _graph_arrays(state: Mapping[str, Any]) -> tuple[int, dict[str, dict[str, Any]]]:
    import numpy as np

    size_buffer = state.get(NEURON_COUNT_KEY)
    if size_buffer is None or not hasattr(size_buffer, "numel"):
        raise ValueError(f"checkpoint lacks neuron-count buffer {NEURON_COUNT_KEY}")
    neuron_count = int(size_buffer.numel())
    if neuron_count < 1:
        raise ValueError("checkpoint has an empty neuron population")
    layers: dict[str, dict[str, Any]] = {}
    for layer, names in GRAPH_BUFFERS.items():
        src, dst, weight = (_numpy_buffer(state, name) for name in names)
        if not (len(src) == len(dst) == len(weight)):
            raise ValueError(f"graph source/destination/weight lengths differ for {layer}")
        if src.dtype.kind not in "iu" or dst.dtype.kind not in "iu":
            raise ValueError(f"graph source/destination indices must be integers for {layer}")
        if weight.dtype.kind not in "fiu" or not np.isfinite(weight).all():
            raise ValueError(f"graph weights must be finite numeric values for {layer}")
        if (len(src) and (src.min() < 0 or dst.min() < 0 or src.max() >= neuron_count or dst.max() >= neuron_count)):
            raise ValueError(f"graph indices are outside the checkpoint neuron range for {layer}")
        digest = hashlib.sha256()
        for field, array in (("source", src), ("destination", dst), ("weight", weight)):
            digest.update(field.encode("ascii") + b"\0")
            digest.update(array.dtype.str.encode("ascii") + b"\0")
            digest.update(json.dumps(list(array.shape)).encode("ascii") + b"\0")
            digest.update(array.tobytes(order="C"))
        layers[layer] = {
            "source": src,
            "destination": dst,
            "weight": weight,
            "entry_count": int(len(src)),
            "buffer_sha256": digest.hexdigest(),
        }
    return neuron_count, layers


def _graph_fingerprint_from_state(state: Mapping[str, Any]) -> str:
    neuron_count, layers = _graph_arrays(state)
    digest = hashlib.sha256()
    digest.update(f"neurons:{neuron_count}\n".encode("ascii"))
    for name in GRAPH_BUFFERS:
        digest.update(f"{name}:{layers[name]['buffer_sha256']}\n".encode("ascii"))
    return digest.hexdigest()


def _load_state(path: Path) -> Mapping[str, Any]:
    import torch

    snapshot = torch.load(path, map_location="cpu", weights_only=False)
    state = snapshot.get("MODEL_STATE")
    if not isinstance(state, Mapping):
        raise ValueError(f"checkpoint has no MODEL_STATE mapping: {path}")
    return state


def _degree_histogram(values) -> dict[str, int]:
    import numpy as np

    degrees, counts = np.unique(values, return_counts=True)
    return {str(int(degree)): int(count) for degree, count in zip(degrees, counts, strict=True)}


def _layer_adjacency(layer: Mapping[str, Any], neuron_count: int, *, undirected: bool):
    import numpy as np

    adjacency = np.zeros((neuron_count, neuron_count), dtype=bool)
    src = layer["source"].astype(np.int64, copy=False)
    dst = layer["destination"].astype(np.int64, copy=False)
    adjacency[src, dst] = True
    if undirected:
        adjacency[dst, src] = True
    np.fill_diagonal(adjacency, False)
    return adjacency


def _degree_report(adjacency) -> dict[str, object]:
    in_degree = adjacency.sum(axis=0).astype(int)
    out_degree = adjacency.sum(axis=1).astype(int)
    return {
        "edge_count": int(adjacency.sum()),
        "in_degree_by_neuron": in_degree.tolist(),
        "out_degree_by_neuron": out_degree.tolist(),
        "in_degree_histogram": _degree_histogram(in_degree),
        "out_degree_histogram": _degree_histogram(out_degree),
    }


def graph_evidence(checkpoints: Mapping[str, Path]) -> dict[str, object]:
    """Audit ordered chemical/gap buffers and disjointness from each intact checkpoint.

    ``checkpoints`` maps ``seed{seed}_intact`` and ``seed{seed}_shuffle{shuffle}``
    labels to Stage-1 checkpoint paths. Full ordered source/destination/weight
    arrays are retained in the returned evidence for independent review.
    """
    import numpy as np

    expected_cases = {
        _case_name(seed, None) for seed, _ in PAIRS
    } | {
        _case_name(seed, shuffle_seed) for seed, shuffle_seed in PAIRS
    }
    if set(checkpoints) != expected_cases:
        raise ValueError(f"graph audit requires exactly these six cases: {sorted(expected_cases)}")

    arrays_by_case: dict[str, dict[str, Any]] = {}
    case_evidence: dict[str, dict[str, object]] = {}
    fingerprints: dict[str, str] = {}
    layer_counts: dict[str, list[int]] = {name: [] for name in GRAPH_BUFFERS}
    neuron_count: int | None = None
    for case in sorted(expected_cases):
        state = _load_state(Path(checkpoints[case]))
        count, layers = _graph_arrays(state)
        if neuron_count is None:
            neuron_count = count
        elif neuron_count != count:
            raise ValueError("checkpoint graph buffers use inconsistent neuron counts")
        arrays_by_case[case] = layers
        fingerprints[case] = _graph_fingerprint_from_state(state)
        layer_json: dict[str, object] = {}
        adjacency: dict[str, Any] = {}
        for name, layer in layers.items():
            layer_counts[name].append(int(layer["entry_count"]))
            layer_json[name] = {
                "entry_count": layer["entry_count"],
                "buffer_sha256": layer["buffer_sha256"],
                "source": layer["source"].tolist(),
                "destination": layer["destination"].tolist(),
                "weight": layer["weight"].tolist(),
            }
            adjacency[name] = _layer_adjacency(layer, count, undirected=(name == "gap"))
        combined = adjacency["chemical"] | adjacency["gap"]
        case_evidence[case] = {
            "checkpoint": Path(checkpoints[case]).name,
            "graph_fingerprint_sha256": fingerprints[case],
            "layers": layer_json,
            "layer_adjacency": {name: _degree_report(value) for name, value in adjacency.items()},
            "wired_union": _degree_report(combined),
        }

    errors: list[str] = []
    identical_nonzero_counts: dict[str, bool] = {}
    for name, counts in layer_counts.items():
        passed = bool(counts) and counts[0] > 0 and len(set(counts)) == 1
        identical_nonzero_counts[name] = passed
        if not passed:
            errors.append(f"{name} layer entry counts are not identical and nonzero: {counts}")

    paired_checks: dict[str, dict[str, object]] = {}
    for seed, shuffle_seed in PAIRS:
        intact_name = _case_name(seed, None)
        shuffle_name = _case_name(seed, shuffle_seed)
        intact_layers = arrays_by_case[intact_name]
        shuffled_layers = arrays_by_case[shuffle_name]
        layer_checks: dict[str, dict[str, object]] = {}
        for name in GRAPH_BUFFERS:
            intact_adj = _layer_adjacency(intact_layers[name], neuron_count, undirected=(name == "gap"))
            shuffle_adj = _layer_adjacency(shuffled_layers[name], neuron_count, undirected=(name == "gap"))
            overlap = int(np.logical_and(intact_adj, shuffle_adj).sum())
            intact_degree = _degree_report(intact_adj)
            shuffle_degree = _degree_report(shuffle_adj)
            entry_counts_equal = intact_layers[name]["entry_count"] == shuffled_layers[name]["entry_count"]
            layer_checks[name] = {
                "intact_entry_count": intact_layers[name]["entry_count"],
                "shuffle_entry_count": shuffled_layers[name]["entry_count"],
                "entry_counts_equal": bool(entry_counts_equal),
                "overlap_edges": overlap,
                "zero_overlap_with_intact": overlap == 0,
                "in_degree_by_neuron_exact": intact_degree["in_degree_by_neuron"] == shuffle_degree["in_degree_by_neuron"],
                "out_degree_by_neuron_exact": intact_degree["out_degree_by_neuron"] == shuffle_degree["out_degree_by_neuron"],
                "in_degree_histogram_exact": intact_degree["in_degree_histogram"] == shuffle_degree["in_degree_histogram"],
                "out_degree_histogram_exact": intact_degree["out_degree_histogram"] == shuffle_degree["out_degree_histogram"],
            }
            if not entry_counts_equal:
                errors.append(f"seed {seed} {name} layer entry counts differ")
            if overlap:
                errors.append(f"seed {seed} {name} layer overlaps intact by {overlap} edges")

        intact_union = _layer_adjacency(intact_layers["chemical"], neuron_count, undirected=False) | _layer_adjacency(
            intact_layers["gap"], neuron_count, undirected=True
        )
        shuffle_union = _layer_adjacency(shuffled_layers["chemical"], neuron_count, undirected=False) | _layer_adjacency(
            shuffled_layers["gap"], neuron_count, undirected=True
        )
        union_overlap = int(np.logical_and(intact_union, shuffle_union).sum())
        intact_union_degrees = _degree_report(intact_union)
        shuffle_union_degrees = _degree_report(shuffle_union)
        union_counts_equal = intact_union_degrees["edge_count"] == shuffle_union_degrees["edge_count"]
        union_check = {
            "intact_directed_edge_count": intact_union_degrees["edge_count"],
            "shuffle_directed_edge_count": shuffle_union_degrees["edge_count"],
            "counts_equal": bool(union_counts_equal),
            "overlap_edges": union_overlap,
            "zero_overlap_with_intact": union_overlap == 0,
            "in_degree_by_neuron_exact": intact_union_degrees["in_degree_by_neuron"] == shuffle_union_degrees["in_degree_by_neuron"],
            "out_degree_by_neuron_exact": intact_union_degrees["out_degree_by_neuron"] == shuffle_union_degrees["out_degree_by_neuron"],
            "in_degree_histogram_exact": intact_union_degrees["in_degree_histogram"] == shuffle_union_degrees["in_degree_histogram"],
            "out_degree_histogram_exact": intact_union_degrees["out_degree_histogram"] == shuffle_union_degrees["out_degree_histogram"],
        }
        if union_overlap:
            errors.append(f"seed {seed} combined wired union overlaps intact by {union_overlap} edges")
        paired_checks[str(seed)] = {
            "shuffle_seed": shuffle_seed,
            "layers": layer_checks,
            "wired_union": union_check,
        }

    global_fingerprint = hashlib.sha256(
        json.dumps(fingerprints, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "neuron_count": neuron_count,
        "source": "ordered MODEL_STATE graph buffers in the six trained Stage-1 checkpoints",
        "wired_layers": ["chemical", "gap"],
        "case_graphs": case_evidence,
        "paired_disjointness": paired_checks,
        "layer_entry_counts_identical_nonzero": identical_nonzero_counts,
        "graph_fingerprints_sha256": fingerprints,
        "combined_graph_fingerprint_sha256": global_fingerprint,
        "scoring_mask": "intact chemical+gap adjacency; shuffle runs omit --use-model-adj-for-supervision",
        "per_neuron_and_union_caveat": (
            "The disjoint shuffle is not assumed to preserve each neuron's combined wired degrees or the "
            "combined wired-union size. Per-neuron degree vectors, histograms, layer entry counts, union sizes, "
            "and overlaps are recorded above for the actual checkpoint buffers."
        ),
        "passed": not errors,
        "errors": errors,
    }


def verify_locked_checkpoint(path: Path, source: Path, expected_config: dict[str, bool],
                             epoch: int, expected_sha256: str | None = None) -> str:
    """Verify a selected checkpoint's lock, frozen Stage-1 state, and graph identity."""
    import torch

    actual_sha256 = sha256(path)
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(f"locked checkpoint SHA-256 mismatch: {path}")
    source_snapshot = torch.load(source, map_location="cpu", weights_only=False)
    selected_snapshot = torch.load(path, map_location="cpu", weights_only=False)
    if selected_snapshot.get("OBSERVER_CONFIG") != expected_config:
        raise ValueError(f"unexpected observer settings in {path}")
    if selected_snapshot.get("EPOCHS_RUN") != epoch:
        raise ValueError(f"selected checkpoint has an unexpected epoch in {path}")
    start_state = source_snapshot.get("MODEL_STATE")
    selected_state = selected_snapshot.get("MODEL_STATE")
    if not isinstance(start_state, Mapping) or not isinstance(selected_state, Mapping):
        raise ValueError(f"checkpoint has no MODEL_STATE mapping: {path}")
    changed = [
        key for key, value in start_state.items()
        if "obs_sigma" not in key and (key not in selected_state or not torch.equal(value, selected_state[key]))
    ]
    if changed:
        raise ValueError(f"frozen Stage-1 state changed in {path}: {changed}")
    source_fingerprint = _graph_fingerprint_from_state(start_state)
    selected_fingerprint = _graph_fingerprint_from_state(selected_state)
    if source_fingerprint != selected_fingerprint:
        raise ValueError(f"selected checkpoint graph differs from its Stage-1 graph: {path}")
    return actual_sha256


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_safe(item) for item in value]
    return repr(value)


def _score_value(score: object, metric: str) -> float:
    if not isinstance(score, Mapping) or metric not in score:
        raise ValueError(f"missing score mapping field {metric}")
    value = score[metric]
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError(f"score {metric} must be a finite number")
    return float(value)


def _score_stats(values: Mapping[int, float]) -> dict[str, object]:
    numbers = [values[seed] for seed in SEEDS]
    return {
        "by_seed": {str(seed): values[seed] for seed in SEEDS},
        "mean": statistics.mean(numbers),
        "sample_sd": statistics.stdev(numbers),
        "n": len(numbers),
    }


def _summarize_modes(rows: Sequence[Mapping[str, Any]], score_modes: tuple[str, ...]):
    errors: list[str] = []
    expected = { (seed, None) for seed, _ in PAIRS } | { (seed, shuffle) for seed, shuffle in PAIRS }
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
        errors.append("rows must be a six-row sequence")
        row_list: list[Any] = []
    else:
        row_list = list(rows)
        if len(row_list) != 6:
            errors.append(f"expected six rows, received {len(row_list)}")

    keyed: dict[tuple[int, int | None], Mapping[str, Any]] = {}
    parsed_scores: dict[tuple[int, int | None], dict[str, dict[str, float]]] = {}
    for index, row in enumerate(row_list):
        if not isinstance(row, Mapping):
            errors.append(f"row {index} is not a mapping")
            continue
        seed_value = row.get("seed")
        shuffle_value = row.get("shuffle_seed")
        if not isinstance(seed_value, int) or isinstance(seed_value, bool):
            errors.append(f"row {index} has an invalid seed")
            continue
        if shuffle_value is not None and (not isinstance(shuffle_value, int) or isinstance(shuffle_value, bool)):
            errors.append(f"row {index} has an invalid shuffle_seed")
            continue
        key = (seed_value, shuffle_value)
        if key not in expected:
            errors.append(f"row {index} has an unexpected seed/shuffle pair {key}")
            continue
        if key in keyed:
            errors.append(f"duplicate seed/shuffle row {key}")
            continue
        keyed[key] = row
        parsed_scores[key] = {}
        for mode in score_modes:
            scores: dict[str, float] = {}
            for metric in PRIMARY_GRAPH_FIELDS:
                try:
                    scores[metric] = _score_value(row.get(mode), metric)
                except ValueError as error:
                    errors.append(f"row {index} {mode}: {error}")
            if len(scores) == len(PRIMARY_GRAPH_FIELDS):
                parsed_scores[key][mode] = scores
    missing = sorted(expected - set(keyed), key=lambda item: (item[0], -1 if item[1] is None else item[1]))
    if missing:
        errors.append(f"missing seed/shuffle rows: {missing}")
    if len(parsed_scores) != 6 or any(len(scores) != len(score_modes) for scores in parsed_scores.values()):
        if not errors:
            errors.append("incomplete score rows")

    flags = {
        mode: {
            "mean_intact_hop1_positive": False,
            "paired_delta_exceeds_sem": False,
            "all_intact_stim_positive": False,
        }
        for mode in score_modes
    }
    modes: dict[str, dict[str, object]] = {}
    if not errors:
        for mode in score_modes:
            intact_scores = {seed: parsed_scores[(seed, None)][mode] for seed in SEEDS}
            disjoint_scores = {seed: parsed_scores[(seed, SHUFFLE_BY_SEED[seed])][mode] for seed in SEEDS}
            group_scores = {
                f"intact_{metric}": _score_stats({seed: intact_scores[seed][metric] for seed in SEEDS})
                for metric in PRIMARY_GRAPH_FIELDS
            }
            group_scores.update({
                f"disjoint_{metric}": _score_stats({seed: disjoint_scores[seed][metric] for seed in SEEDS})
                for metric in PRIMARY_GRAPH_FIELDS
            })
            paired_deltas: dict[str, object] = {}
            for metric in PRIMARY_GRAPH_FIELDS:
                by_seed = {
                    seed: intact_scores[seed][metric] - disjoint_scores[seed][metric]
                    for seed in SEEDS
                }
                stats = _score_stats(by_seed)
                sem = float(stats["sample_sd"]) / math.sqrt(3.0)
                paired_deltas[metric] = {**stats, "sem": sem}
            hop1_delta = paired_deltas["evoked_hop1_r2"]
            intact_hop1_mean = float(group_scores["intact_evoked_hop1_r2"]["mean"])
            intact_stim = [intact_scores[seed]["evoked_stim_r2"] for seed in SEEDS]
            flags[mode] = {
                "mean_intact_hop1_positive": intact_hop1_mean > 0.0,
                "paired_delta_exceeds_sem": float(hop1_delta["mean"]) > float(hop1_delta["sem"]),
                "all_intact_stim_positive": all(value > 0.0 for value in intact_stim),
            }
            modes[mode] = {
                "group_scores": group_scores,
                "paired_deltas": paired_deltas,
                "flags": flags[mode],
            }
    return modes, flags, errors


def summarize_zero_shot(rows: Sequence[Mapping[str, Any]]) -> dict[str, object]:
    """Return descriptive paired statistics without an online-adaptation gate."""
    modes, _, errors = _summarize_modes(rows, ("zero_shot",))
    if errors:
        raise ValueError("; ".join(errors))
    return modes["zero_shot"]


def summarize_gate(rows: Sequence[Mapping[str, Any]]) -> dict[str, object]:
    """Compute the original Fold-0 joint gate; malformed data fails closed."""
    modes, flags, errors = _summarize_modes(rows, ("zero_shot", "ttt_d"))
    delta_change: dict[str, object] = {
        "zero_shot_delta": None,
        "ttt_d_delta": None,
        "ttt_d_minus_zero_shot": None,
        "nonnegative": False,
    }
    if not errors:
        zero_delta = float(modes["zero_shot"]["paired_deltas"]["evoked_hop1_r2"]["mean"])
        ttt_delta = float(modes["ttt_d"]["paired_deltas"]["evoked_hop1_r2"]["mean"])
        delta_change = {
            "zero_shot_delta": zero_delta,
            "ttt_d_delta": ttt_delta,
            "ttt_d_minus_zero_shot": ttt_delta - zero_delta,
            "nonnegative": ttt_delta - zero_delta >= 0.0,
        }
    delta_change_flag = bool(delta_change["nonnegative"])

    passed = bool(
        not errors
        and all(all(mode_flags.values()) for mode_flags in flags.values())
        and delta_change_flag
    )
    return {
        "pass": passed,
        "flags": {**flags, "delta_change_nonnegative": delta_change_flag},
        "modes": modes,
        "delta_change": delta_change,
        "raw_stats": {"rows": _json_safe(rows), "valid": not errors, "errors": errors},
        "errors": errors,
    }


def _stage1_validation(directory: Path) -> dict[str, object]:
    record = json.loads((directory / f"metrics_epoch_{STAGE1_EPOCH}.json").read_text(encoding="utf-8"))
    return {"epoch": STAGE1_EPOCH, "primary_metrics": _metric_values(record, label=str(directory))}


def _run_stage_pair(stage: str, seed: int, lane_index: int, env: dict[str, str],
                    plans: Mapping[tuple[int, int | None], dict[str, Any]],
                    out: Path) -> list[dict[str, object]]:
    case_results = []
    for arm in _arm_order(stage, seed):
        shuffle_seed = None if arm == "intact" else SHUFFLE_BY_SEED[seed]
        key = _case_key(seed, shuffle_seed)
        plan = plans[key]
        stage_plan = plan[stage]
        directory = out / stage_plan["directory"]
        directory.mkdir()
        label = directory.name
        print(f"[{stage}] lane={lane_index} {label}", flush=True)
        run_logged(stage_plan["train_command"], env, out / stage_plan["train_log"], label)
        if stage == "stage1":
            checked = _validate_stage1(directory)
            result = {"case_key": key, **checked, "validation": _stage1_validation(directory)}
        else:
            selected = factorial.select_checkpoint(directory)
            selected_epoch = int(selected["selected_epoch"])
            source = out / plan["stage1"]["checkpoint"]
            checkpoint = directory / f"vae_epoch_{selected_epoch}.pt"
            digest = verify_locked_checkpoint(
                checkpoint, source, factorial.config("heterogeneous_off"), selected_epoch
            )
            result = {
                "case_key": key,
                "checkpoint": str(checkpoint.relative_to(out)),
                "checkpoint_sha256": digest,
                "selected_epoch": selected_epoch,
                "observer_config": factorial.config("heterogeneous_off"),
                **selected,
            }
            print(f"[selected] {label} epoch={selected_epoch}", flush=True)
        case_results.append(result)
    return case_results


def _run_scheduled_stage(stage: str, plans: Mapping[tuple[int, int | None], dict[str, Any]],
                         envs: list[dict[str, str]], out: Path) -> dict[tuple[int, int | None], dict[str, object]]:
    completed: dict[tuple[int, int | None], dict[str, object]] = {}

    def lane_worker(lane_index: int) -> list[dict[str, object]]:
        lane_results = []
        for seed in LANE_SEEDS[lane_index]:
            lane_results.extend(_run_stage_pair(stage, seed, lane_index, envs[lane_index], plans, out))
        return lane_results

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(lane_worker, lane_index) for lane_index in range(2)]
        for future in futures:
            for result in future.result():
                key = result.pop("case_key")
                completed[key] = result
    if len(completed) != 6:
        raise RuntimeError(f"{stage} completed {len(completed)} rather than six paired runs")
    return completed


def _runtime(torch, pyro, np, sklearn, lanes: list[dict[str, str]]) -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "pyro": str(pyro.__version__),
        "numpy": str(np.__version__),
        "sklearn": str(sklearn.__version__),
        "gpus": lanes,
        "cpu_thread_environment": THREAD_ENV,
    }


def main() -> None:
    os.environ.update(THREAD_ENV)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--split-file", required=True, type=Path)
    parser.add_argument("--fold", default=0, type=int, choices=range(5))
    parser.add_argument("--split-sha256", help="Required digest for a locked Fold 1–4 split")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    import numpy as np
    import pyro
    import sklearn
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        parser.error("exactly two visible CUDA devices are required; no CPU training fallback")
    envs, lanes = gpu_lanes(torch)
    cache, split_source, out = (path.resolve() for path in (args.cache, args.split_file, args.out))
    if out.exists():
        parser.error(f"--out must be a new directory: {out}")
    inputs = verify_inputs(cache, split_source, fold=args.fold, split_sha256=args.split_sha256)
    out.mkdir(parents=True, exist_ok=False)
    split_archive = out / inputs["split_archive_path"]
    split_archive.write_bytes(split_source.read_bytes())
    if sha256(split_archive) != inputs["split_sha256"]:
        raise ValueError("archived split differs from the locked source")

    observer_config = factorial.config("heterogeneous_off")
    plans: dict[tuple[int, int | None], dict[str, Any]] = {}
    for seed, shuffle_seed in PAIRS:
        for shuffled in (False, True):
            case_shuffle = shuffle_seed if shuffled else None
            name = _case_name(seed, case_shuffle)
            stage1_dir = f"{name}_stage1"
            stage2_dir = f"{name}_heterogeneous_off"
            stage1_checkpoint = f"{stage1_dir}/vae_epoch_{STAGE1_EPOCH}.pt"
            stage1_path = out / stage1_checkpoint
            stage2_path = out / stage2_dir
            stage1_log = f"{stage1_dir}/train.log"
            stage2_log = f"{stage2_dir}/train.log"
            lane_index = LANE_BY_SEED[seed]
            plans[_case_key(seed, case_shuffle)] = {
                "seed": seed,
                "shuffle_seed": case_shuffle,
                "graph": "intact" if case_shuffle is None else "disjoint",
                "lane": lanes[lane_index],
                "stage1": {
                    "directory": stage1_dir,
                    "train_log": stage1_log,
                    "checkpoint": stage1_checkpoint,
                    "train_command": _stage1_command(cache, split_archive, out / stage1_dir, seed, case_shuffle),
                    "order_position": _arm_order("stage1", seed).index("intact" if case_shuffle is None else "disjoint"),
                },
                "stage2": {
                    "directory": stage2_dir,
                    "train_log": stage2_log,
                    "train_command": _stage2_command(
                        cache, split_archive, stage2_path, stage1_path, seed, case_shuffle
                    ),
                    "order_position": _arm_order("stage2", seed).index("intact" if case_shuffle is None else "disjoint"),
                },
                "observer_config": observer_config,
            }

    sources = {name: sha256(REPO / name) for name in SOURCE_FILES}
    protocol: dict[str, object] = {
        "fold": args.fold,
        "inputs": inputs,
        "runtime": _runtime(torch, pyro, np, sklearn, lanes),
        "runs": [plans[_case_key(seed, shuffle_seed)] for seed, shuffle_seed in PAIRS for shuffle_seed in (None, shuffle_seed)],
        "source_sha256": sources,
        "stage1_protocol": {
            "epochs": STAGE1_EPOCH,
            "save_every": STAGE1_EPOCH,
            "batch_size": 64,
            "learning_rate": 0.004,
            "model_flags": list(STAGE1_MODEL_FLAGS),
            "auxiliary_weights": {"kernel_loss": 0.5, "hop1": 1.7, "stim": 2.5},
            "leak": "heterogeneous zero-mean-log gauge, dimensionless physiology",
            "skip_test_eval": True,
        },
        "stage2_protocol": {
            "epochs": 15,
            "save_every": 5,
            "model_flags": list(factorial.MODEL_FLAGS),
            "train_flags": list(factorial.TRAIN_FLAGS),
            "observer_config": observer_config,
            "selection_rule": (
                "Among epochs 5/10/15 within 5% (relative to magnitude) of that run's best validation "
                "post_inlier_r2, maximize validation evoked_hop1_r2. Tie: higher validation post_inlier_r2, "
                "then later epoch. Test evaluation is disabled."
            ),
            "skip_test_eval": True,
        },
        "paired_schedule": {
            "pairs": [list(pair) for pair in PAIRS],
            "lane_by_seed": {str(seed): LANE_BY_SEED[seed] for seed in SEEDS},
            "lane_seed_order": {str(lane): list(seeds) for lane, seeds in LANE_SEEDS.items()},
            "arm_order_stage1": {str(seed): list(_arm_order("stage1", seed)) for seed in SEEDS},
            "arm_order_stage2": {str(seed): list(_arm_order("stage2", seed)) for seed in SEEDS},
            "pairing_rule": "Each intact/disjoint pair uses the same visible physical T4 lane in both stages.",
        },
        "scoring_mask": (
            "Stage-1/Stage-2 validation supervision uses the intact chemical+gap adjacency. "
            "Shuffled runs do not pass --use-model-adj-for-supervision."
        ),
        "release_rules": ZERO_SHOT_RULES if args.fold else RELEASE_RULES,
        "test_scoring": "prohibited in this runner; every training command includes --skip-test-eval",
        "completed_without_test_scoring": False,
    }
    write_json(out / "protocol.json", protocol)
    start = time.monotonic()
    print(f"[preflight] Fold {args.fold}; 3 intact/disjoint pairs; GPUs={lanes}; {inputs['trial_counts']}", flush=True)

    stage1_results = _run_scheduled_stage("stage1", plans, envs, out)
    for key, result in stage1_results.items():
        plans[key]["stage1"].update(result)
    graph_checkpoints = {
        _case_name(seed, shuffle_seed): out / plans[_case_key(seed, shuffle_seed)]["stage1"]["checkpoint"]
        for seed, shuffle_seed in PAIRS for shuffle_seed in (None, shuffle_seed)
    }
    graph_report = graph_evidence(graph_checkpoints)
    write_json(out / "graph_evidence.json", graph_report)
    if not graph_report["passed"]:
        protocol["graph_evidence"] = {
            "path": "graph_evidence.json",
            "sha256": sha256(out / "graph_evidence.json"),
            "combined_graph_fingerprint_sha256": graph_report["combined_graph_fingerprint_sha256"],
            "passed": False,
        }
        protocol["runs"] = [plans[_case_key(seed, shuffle_seed)] for seed, shuffle_seed in PAIRS
                            for shuffle_seed in (None, shuffle_seed)]
        write_json(out / "protocol.json", protocol)
        raise RuntimeError(f"actual ordered wired checkpoint graph audit failed: {graph_report['errors']}")
    protocol["graph_evidence"] = {
        "path": "graph_evidence.json",
        "sha256": sha256(out / "graph_evidence.json"),
        "combined_graph_fingerprint_sha256": graph_report["combined_graph_fingerprint_sha256"],
        "passed": True,
    }
    protocol["runs"] = [plans[_case_key(seed, shuffle_seed)] for seed, shuffle_seed in PAIRS
                        for shuffle_seed in (None, shuffle_seed)]
    write_json(out / "protocol.json", protocol)
    print("[graph] actual Stage-1 graph buffers have matched nonzero layer counts and zero intact overlap", flush=True)

    stage2_results = _run_scheduled_stage("stage2", plans, envs, out)
    locked_selections: list[dict[str, object]] = []
    for seed, shuffle_seed in PAIRS:
        for case_shuffle in (None, shuffle_seed):
            key = _case_key(seed, case_shuffle)
            plan = plans[key]
            result = stage2_results[key]
            stage1 = plan["stage1"]
            stage2 = plan["stage2"]
            stage2.update(result)
            row = {
                "seed": seed,
                "shuffle_seed": case_shuffle,
                "graph": plan["graph"],
                "observer_config": observer_config,
                "stage1_checkpoint": stage1["checkpoint"],
                "stage1_checkpoint_sha256": stage1["checkpoint_sha256"],
                "checkpoint": result["checkpoint"],
                "checkpoint_sha256": result["checkpoint_sha256"],
                "selected_epoch": result["selected_epoch"],
                "validation_background_floor": result["validation_background_floor"],
                "validation_candidates": result["validation_candidates"],
                "graph_fingerprint_sha256": graph_report["graph_fingerprints_sha256"][_case_name(seed, case_shuffle)],
            }
            locked_selections.append(row)
    write_json(out / "locked_selections.json", locked_selections)
    protocol["runs"] = [plans[_case_key(seed, shuffle_seed)] for seed, shuffle_seed in PAIRS
                        for shuffle_seed in (None, shuffle_seed)]
    protocol["wall_seconds"] = time.monotonic() - start
    protocol["completed_without_test_scoring"] = True
    protocol["locked_selections"] = "locked_selections.json"
    write_json(out / "protocol.json", protocol)
    print("[selection-locked] all six checkpoints selected from validation only; test scoring not run", flush=True)


if __name__ == "__main__":
    main()
