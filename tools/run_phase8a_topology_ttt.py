#!/usr/bin/env python3
"""Score the matched H/off checkpoints; only the original Fold 0 runs TTT."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from math import isclose
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.kaggle_phase8a_factorial.phase8a_factorial_handoff import gpu_envs
from tools.run_phase8a_factorial import CACHE_SHA, config, sha256, write_json
from tools.run_phase8a_topology import PAIRS, summarize_gate, summarize_zero_shot, verify_inputs

CELLS = tuple(cell for seed, shuffle in PAIRS for cell in ((seed, None), (seed, shuffle)))
# Keep two pairs on the same device and balance the last pair across identical T4s.
LANES = ((CELLS[0], CELLS[1], CELLS[5]), (CELLS[2], CELLS[3], CELLS[4]))
PREDICTION_OPTIONS = {
    "max_history": 12, "pre_vols": 40, "post_vols": 50, "num_samples": 8,
    "eval_seed": 42, "paired_zero_shot": True,
}
EVAL_OPTIONS = {
    **PREDICTION_OPTIONS, "tier": "tier1", "ttt_mode": "ttt_d", "worm_latent_dim": 8,
    "ttt_lr": 0.03, "kl_weight": 3.0, "nll_temp": 0.08,
}
ZERO_SHOT_OPTIONS = {**PREDICTION_OPTIONS, "history_bins": []}


def scoring_config(fold: int) -> tuple[dict, dict[str, int]]:
    if fold:
        return ZERO_SHOT_OPTIONS, {"zero_shot": 0}
    return EVAL_OPTIONS, {"zero_shot": 0, "ttt_d": 12}


def load_json(path: Path):
    return json.loads(path.read_bytes())


def cell_name(seed: int, shuffle: int | None) -> str:
    return f"seed{seed}_{'intact' if shuffle is None else f'shuffle{shuffle}'}"


def checked_checkpoint(train: Path, row: dict) -> Path:
    rel = Path(row["checkpoint"])
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Not a relative checkpoint path: {rel}")
    path = train / rel
    if row["observer_config"] != config("heterogeneous_off") or sha256(path) != row["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint differs from the locked H/off selection: {rel}")
    return path


def score_cell(cache: Path, split: Path, train: Path, row: dict, *, device, fold: int = 0) -> dict:
    import c302
    from tools.eval_online_ttt import _load_checkpoint_model, evaluate_online_ttt
    from utils import RandiTrialDataset

    name = cell_name(row["seed"], row["shuffle_seed"])
    path = checked_checkpoint(train, row)
    args = argparse.Namespace(
        no_prestim_encoder=True, per_neuron_kinetics=False, per_edge_release=False,
        per_neuron_stim_gain=True, evoked_syn_priors=True, direct_global_guide=True,
        dimensionless_physiology=True, use_extrasynaptic=False, split_extrasynaptic=False,
        syn_filter=True, prestim_oscillatory=False, latent_ssm=True, latent_ssm_dim=16,
        ssm_state_observer=True, ssm_min_decay=0.90, stim_actuator=True,
        stim_tau_rise=0.08, stim_tau_decay=0.4, substeps=4, pre_vols=40,
        shuffle_disjoint=row["shuffle_seed"] is not None,
    )
    model = _load_checkpoint_model(str(path), args, shuffle_seed=row["shuffle_seed"], device=device)
    if (model.decoder.ssm_prestim_physics or model.decoder.worm_latent_dim != 8
            or model.decoder.model.Neuron.conductance.clamp_unit_leak):
        raise ValueError(f"Loaded model does not implement H/off with the expected worm latent: {name}")
    dataset = RandiTrialDataset.load(str(cache))
    test = load_json(split)["test"]
    if any(dataset.meta[i].get("stim_vol") is None for i in test):
        raise ValueError("Missing trial onset: cannot reproduce target ordering")
    intact = c302.readConnectome(str(REPO / "data/CElegansNeuronTables.xls"))
    syn, n = intact.synapse, intact.neuronSize
    adj = (syn.adjacency_matrix(n), syn.np_adjacency_matrix(n), syn.ma_adjacency_matrix(n))
    coverage = (len(test), len({int(dataset.meta[i]["rec_id"]) for i in test}))
    options, steps_by_mode = scoring_config(fold)
    results = {}
    for mode, steps in steps_by_mode.items():
        print(f"[score] {name} {mode}", flush=True)
        scored = evaluate_online_ttt(model, dataset, test, device, *adj, ttt_steps=steps, **options)
        if (scored["n_trials"], scored["n_worms"], scored["n_adapted_trials"]) != (*coverage, 615 if steps else 0):
            raise ValueError(f"Unexpected holdout/history coverage for {name} {mode}")
        results[mode] = scored
        print(f"[scored] {name} {mode}", flush=True)
    if not fold:
        zero = results["zero_shot"]["learning_curve"]["k=0"]
        online = results["ttt_d"]["learning_curve"]["k=0"]
        if (zero["n_trials"] != 22 or online["n_trials"] != 22
                or zero["metrics"].keys() != online["metrics"].keys()
                or not all(isclose(value, online["metrics"][metric], rel_tol=1e-5, abs_tol=1e-6)
                           for metric, value in zero["metrics"].items())):
            raise ValueError(f"Unadapted targets changed between matched scoring passes: {name}")
    checked_checkpoint(train, row)
    return {"locked_selection": row, "settings": options, "scored": results}


def score_lanes(cache: Path, split: Path, train: Path, out: Path, rows: dict, *,
                fold: int, split_sha256: str) -> None:
    import torch

    envs, devices = gpu_envs(torch)
    options, steps_by_mode = scoring_config(fold)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "scoring_protocol.json", {
        "fold": fold, "inputs": {"cache": CACHE_SHA, "split": split_sha256},
        "locked_selections_sha256": sha256(train / "locked_selections.json"),
        "training_protocol_sha256": sha256(train / "protocol.json"),
        "devices": devices, "torch": torch.__version__, "cuda": torch.version.cuda,
        "lanes": [[cell_name(*cell) for cell in cells] for cells in LANES],
        "settings": options, "steps": steps_by_mode,
    })

    def run_lane(cells: tuple, env: dict) -> None:
        for seed, shuffle in cells:
            name = cell_name(seed, shuffle)
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "--cache", str(cache),
                       "--split-file", str(split), "--train-dir", str(train), "--out", str(out),
                       "--cell", name]
            command.extend(["--fold", str(fold), "--split-sha256", split_sha256])
            with (out / f"{name}.log").open("w", buffering=1) as log:
                with subprocess.Popen(command, cwd=REPO, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True) as proc:
                    for line in proc.stdout:
                        log.write(line)
                        if line.startswith(("[score]", "[scored]", "Traceback")):
                            print(line, end="", flush=True)
                    code = proc.wait()
            if code:
                print("\n".join((out / f"{name}.log").read_text().splitlines()[-35:]), file=sys.stderr, flush=True)
                raise RuntimeError(f"Scoring failed for {name}; see {name}.log")

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run_lane, cells, env) for cells, env in zip(LANES, envs, strict=True)]
        for job in jobs:
            job.result()
    scores = []
    for seed, shuffle in CELLS:
        name = cell_name(seed, shuffle)
        artifact = out / f"{name}.json"
        record = load_json(artifact)
        if (record["locked_selection"] != rows[name] or record["settings"] != options
                or set(record["scored"]) != set(steps_by_mode)):
            raise ValueError(f"Scoring provenance mismatch in {artifact}")
        scores.append({"seed": seed, "shuffle_seed": shuffle, "score_sha256": sha256(artifact),
                       **{mode: scored["overall_metrics"] for mode, scored in record["scored"].items()}})
    summary = {"status": "complete", "fold": fold, "runs": scores}
    if fold:
        summary["zero_shot_diagnostics"] = summarize_zero_shot(scores)
        message = f"Fold {fold}: all six locked checkpoints scored zero-shot only"
    else:
        summary["gate"] = summarize_gate(scores)
        message = "all six locked checkpoints scored in both modes"
    write_json(out / "summary.json", summary)
    print(f"[complete] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("cache", "split-file", "train-dir", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--fold", default=0, type=int, choices=range(5))
    parser.add_argument("--split-sha256", help="Required digest for a locked Fold 1–4 split")
    parser.add_argument("--cell", choices=[cell_name(*cell) for cell in CELLS], help=argparse.SUPPRESS)
    args = parser.parse_args()
    cache, split, train, out = (p.resolve() for p in (args.cache, args.split_file, args.train_dir, args.out))
    inputs = verify_inputs(cache, split, fold=args.fold, split_sha256=args.split_sha256)
    protocol = load_json(train / "protocol.json")
    if (protocol["fold"] != args.fold or protocol["completed_without_test_scoring"] is not True
            or any(protocol["inputs"][key] != inputs[key] for key in ("split_sha256", "cache_sha256"))):
        raise ValueError("Scoring requires training completed without test scoring on the same locked fold")
    cmd_rows = load_json(train / "locked_selections.json")
    rows = {cell_name(r["seed"], r["shuffle_seed"]): r for r in cmd_rows}
    if len(cmd_rows) != len(CELLS) or set(rows) != {cell_name(*cell) for cell in CELLS}:
        raise ValueError("Expected all six locked checkpoints matching the declared seed/shuffle pairs")
    if args.cell:
        import torch

        if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name(0):
            raise RuntimeError("A scoring worker must see exactly one Tesla T4")
        destination = out / f"{args.cell}.json"
        if destination.exists():
            raise ValueError(f"Refusing to overwrite an existing score: {destination}")
        write_json(destination, score_cell(cache, split, train, rows[args.cell],
                                          device=torch.device("cuda"), fold=args.fold))
    else:
        for row in rows.values():
            checked_checkpoint(train, row)
        score_lanes(cache, split, train, out, rows, fold=args.fold, split_sha256=inputs["split_sha256"])


if __name__ == "__main__":
    main()
