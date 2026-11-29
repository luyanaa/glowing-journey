#!/usr/bin/env python3
"""Paired Phase 7 / Phase 8A Observer feedback diagnostic.

The probe uses the locked WT pre40 cache and Fold-0 test split, conditions on
one guide draw per pass, duplicates that draw and the SSM noise for every
stimulus/zero pair, and captures the decoder rollout without changing core
model code. It uses the current solver and a separate draw schedule; it is
not a numerical reproduction of the archived evaluator. It does not train
or tune either model.

Example (full Fold 0; paths are supplied by the caller):
  python tools/probe_phase8a_feedback.py \\
    --phase7-checkpoint /path/phase7_s2_seed42_epoch10.pt \\
    --observer-checkpoint /path/phase8a_observer_seed42_epoch10.pt \\
    --cache /path/randi_causal_pre40.npz --split-file /path/fold_0.json \\
    --batch-size 64 --threads 2 --out /path/phase8a_feedback_probe.json

Use --smoke for 2 posterior draws on at most 8 test trials.  The default run
uses all Fold-0 test trials and 16 draws.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pyro
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import c302  # noqa: E402
import tools.eval_online_ttt as eval_online_ttt  # noqa: E402
from pyro_svi_c302 import (  # noqa: E402
    compute_stratified_metrics,
    extract_and_expand_posterior_samples,
    is_local_sample_site,
)
from utils import RandiTrialDataset  # noqa: E402

PRE_VOLS = 40
EVOKED_VOLS = 16
DT_OBS = 0.5
LOCKED_INPUT_SHA256 = {
    "cache": "0f5a3f72f86b9b18ef0bedac8a206c609af82dc35045c430862560f3a2e71359",
    "split": "3de4283c6a4a13a7bdce10b5d8babd5a8af5ca03f18c8850d1bbf20dcb9f34c0",
    "phase7_s2_seed42": "aa4a89012a89709ef4122276e82620c079984ef1a86549a41bb63e98adfa3251",
    "phase8a_observer_seed42": "e495096577a1fef656f59b447d81e7553b6b5485540b2c38941709ed80e4ba67",
}
POST_WINDOWS = (("early_0_4", 0, 4), ("middle_4_10", 4, 10), ("late_10_16", 10, 16), ("all_0_16", 0, 16))

POST_CONDITIONS: Tuple[Dict[str, Any], ...] = (
    {"name": "full", "v_to_z_alpha": 1.0, "latent_current_alpha": 1.0},
    {"name": "v_feedback_alpha_0", "v_to_z_alpha": 0.0, "latent_current_alpha": 1.0},
    {"name": "v_feedback_alpha_0_5", "v_to_z_alpha": 0.5, "latent_current_alpha": 1.0},
    {"name": "current_differential_off", "v_to_z_alpha": 1.0, "latent_current_alpha": 0.0},
)

METRIC_KEYS = (
    "post_inlier_r2", "post_inlier_r", "evoked_post_r2", "evoked_post_r",
    "evoked_stim_r2", "evoked_stim_r", "evoked_hop1_r2", "evoked_hop1_r",
    "evoked_hop1_amp_ratio", "evoked_hop2_r2", "evoked_hop2_r",
    "pair_evoked_hop1_count", "pair_evoked_hop1_r", "pair_evoked_hop1_r2",
    "pair_evoked_hop1_amp_ratio", "pair_evoked_hop1_sign_acc",
    "kernel_hop1_n_pairs", "kernel_hop1_r", "kernel_hop1_r2", "kernel_hop1_rmse",
    "kernel_hop1_auc_r", "kernel_hop1_auc_mae", "kernel_hop1_peak_amp_r",
    "kernel_hop1_peak_amp_mae", "kernel_hop1_amp_ratio", "kernel_hop1_sign_acc",
    "kernel_hop1_peak_latency_mae_s", "kernel_hop1_peak_latency_r", "kernel_hop1_fft_r",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tensor_sha256(values: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(values.items()):
        digest.update(name.encode("utf-8"))
        value = tensor.detach().cpu().contiguous().numpy()
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    a = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(a.dtype).encode("ascii"))
    digest.update(np.asarray(a.shape, dtype=np.int64).tobytes())
    digest.update(a.tobytes())
    return digest.hexdigest()


def _checkpoint_epoch(path: Path) -> int:
    snapshot = torch.load(path, map_location="cpu", weights_only=False)
    epoch = snapshot.get("EPOCHS_RUN", snapshot.get("epoch"))
    if epoch is None:
        raise ValueError(f"{path}: checkpoint has no EPOCHS_RUN/epoch metadata; cannot verify epoch 10")
    epoch = int(epoch)
    del snapshot
    if epoch != 10:
        raise ValueError(f"{path}: expected eval-selected epoch 10, found epoch {epoch}")
    return epoch


def _loader_args(observer: bool) -> SimpleNamespace:
    """Phase-matched default evaluation configuration for these two checkpoints."""
    return SimpleNamespace(
        per_neuron_stim_gain=True,
        per_neuron_kinetics=False,
        per_edge_release=False,
        split_extrasynaptic=False,
        syn_filter=True,
        use_extrasynaptic=False,
        no_prestim_encoder=True,
        prestim_oscillatory=False,
        evoked_syn_priors=True,
        direct_global_guide=True,
        dimensionless_physiology=True,
        latent_ssm=True,
        latent_ssm_dim=16,
        substeps=4,
        pre_vols=PRE_VOLS,
        stim_actuator=True,
        stim_tau_rise=0.08,
        stim_tau_decay=0.4,
        ssm_state_observer=observer,
        ssm_min_decay=0.90 if observer else 0.0,
        shuffle_disjoint=False,
    )


class InvariantLog:
    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self.examples: Dict[str, List[str]] = defaultdict(list)

    def fail(self, code: str, detail: str) -> None:
        self.counts[code] += 1
        if len(self.examples[code]) < 5:
            self.examples[code].append(detail)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "violation_count": int(sum(self.counts.values())),
            "counts": dict(sorted(self.counts.items())),
            "examples": dict(self.examples),
        }


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.shape != b.shape:
        return float("inf")
    if a.numel() == 0:
        return 0.0
    return float((a.detach() - b.detach()).abs().max().item())


def _check_exact(
    invariants: InvariantLog,
    code: str,
    label: str,
    a: torch.Tensor,
    b: torch.Tensor,
) -> None:
    if a.shape != b.shape or not torch.equal(a, b):
        invariants.fail(code, f"{label}: shape {tuple(a.shape)} vs {tuple(b.shape)}, max_abs_diff={_max_abs_diff(a, b):.9g}")


def _finite_check(invariants: InvariantLog, label: str, tensor: torch.Tensor) -> None:
    if not bool(torch.isfinite(tensor).all().item()):
        invariants.fail("nonfinite_tensor", label)


class RolloutProbe:
    """Temporary hooks that attenuate only paired post-pre stimulus differences."""

    def __init__(self, model: torch.nn.Module, invariants: InvariantLog, model_label: str):
        self.model = model
        self.decoder = model.decoder
        self.ssm = self.decoder.latent_ssm
        if self.ssm is None:
            raise ValueError(f"{model_label}: expected an SSM checkpoint")
        self.invariants = invariants
        self.model_label = model_label
        self.conditions: Sequence[Mapping[str, Any]] = ()
        self.batch_size = 0
        self.check_cross_condition = True
        self.active_context: Dict[str, Any] = {}
        self.last_capture: Optional[Dict[str, Any]] = None
        self._original = {
            "step_latent": self.ssm.step_latent,
            "latent_current": self.ssm.latent_current,
            "obs_residual": self.ssm.obs_residual,
            "ar_residual": self.ssm.ar_residual,
            "rollout": self.decoder._rollout,
        }
        self._install()

    def _install(self) -> None:
        probe = self

        def step_latent(module, z, v, v_rest, A_mat=None, eps=None, sigma=None):
            return probe._step_latent(module, z, v, v_rest, A_mat, eps, sigma)

        def latent_current(module, z):
            return probe._latent_current(module, z)

        def obs_residual(module, z):
            return probe._obs_residual(module, z)

        def ar_residual(module, ar_state):
            return probe._ar_residual(module, ar_state)

        def rollout(decoder, *args, **kwargs):
            return probe._rollout(decoder, *args, **kwargs)

        self.ssm.step_latent = types.MethodType(step_latent, self.ssm)
        self.ssm.latent_current = types.MethodType(latent_current, self.ssm)
        self.ssm.obs_residual = types.MethodType(obs_residual, self.ssm)
        self.ssm.ar_residual = types.MethodType(ar_residual, self.ssm)
        self.decoder._rollout = types.MethodType(rollout, self.decoder)

    def restore(self) -> None:
        for module, name in (
            (self.ssm, "step_latent"),
            (self.ssm, "latent_current"),
            (self.ssm, "obs_residual"),
            (self.ssm, "ar_residual"),
            (self.decoder, "_rollout"),
        ):
            if name in module.__dict__:
                delattr(module, name)

    def begin(self, conditions: Sequence[Mapping[str, Any]], batch_size: int, check_cross_condition: bool = True) -> None:
        self.conditions = conditions
        self.batch_size = int(batch_size)
        self.check_cross_condition = bool(check_cross_condition)
        self.last_capture = None

    def _rows(self, tensor: torch.Tensor, condition_index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        pair_width = 2 * self.batch_size
        start = condition_index * pair_width
        return tensor[start : start + self.batch_size], tensor[start + self.batch_size : start + pair_width]

    def _step_latent(self, module, z, v, v_rest, A_mat, eps, sigma):
        ctx = self.active_context
        call_idx = int(ctx.get("step_calls", 0))
        pre_vols = int(ctx["pre_vols"])
        t = call_idx if bool(self.ssm.state_observer) else pre_vols + call_idx
        ctx["current_t"] = t
        ctx["step_calls"] = call_idx + 1
        if v.shape[0] != 2 * self.batch_size * len(self.conditions):
            self.invariants.fail("rollout_batch_shape", f"{self.model_label} t={t}: step_latent rows={v.shape[0]}")
            return self._original["step_latent"](z, v, v_rest, A_mat=A_mat, eps=eps, sigma=sigma)

        v_used = v
        if t >= pre_vols and any(float(c["v_to_z_alpha"]) != 1.0 for c in self.conditions):
            v_used = v.clone()
        d_v_by_condition: List[torch.Tensor] = []
        for c_idx, condition in enumerate(self.conditions):
            v_stim, v_zero = self._rows(v, c_idx)
            z_stim, z_zero = self._rows(z, c_idx)
            if t < pre_vols:
                _check_exact(self.invariants, "pre_pair_v_unequal", f"{self.model_label}/{condition['name']} pre V-in t={t}", v_stim, v_zero)
                _check_exact(self.invariants, "pre_pair_z_unequal", f"{self.model_label}/{condition['name']} pre z-in t={t}", z_stim, z_zero)
            if self.check_cross_condition and c_idx > 0:
                v_full_stim, v_full_zero = self._rows(v, 0)
                z_full_stim, z_full_zero = self._rows(z, 0)
                _check_exact(self.invariants, "post_zero_v_input_changed", f"{self.model_label}/{condition['name']} V-zero input t={t}", v_zero, v_full_zero)
                _check_exact(self.invariants, "post_zero_z_input_changed", f"{self.model_label}/{condition['name']} z-zero input t={t}", z_zero, z_full_zero)
            d_v_by_condition.append(v_stim - v_zero)
            alpha = float(condition["v_to_z_alpha"])
            if t >= pre_vols and alpha != 1.0:
                start = c_idx * 2 * self.batch_size
                v_used[start : start + self.batch_size] = v_zero + alpha * (v_stim - v_zero)

        z_next = self._original["step_latent"](z, v_used, v_rest, A_mat=A_mat, eps=eps, sigma=sigma)
        for c_idx, condition in enumerate(self.conditions):
            z_stim, z_zero = self._rows(z_next, c_idx)
            if t < pre_vols:
                _check_exact(self.invariants, "pre_pair_z_next_unequal", f"{self.model_label}/{condition['name']} pre z-next t={t}", z_stim, z_zero)
            if self.check_cross_condition and c_idx > 0:
                _, z_full_zero = self._rows(z_next, 0)
                _check_exact(self.invariants, "post_zero_z_next_changed", f"{self.model_label}/{condition['name']} z-zero next t={t}", z_zero, z_full_zero)
        if pre_vols <= t < pre_vols + EVOKED_VOLS:
            ctx["v_start_deltas"][t] = torch.stack(d_v_by_condition, dim=0).detach()
        _finite_check(self.invariants, f"{self.model_label} step_latent t={t}", z_next)
        return z_next

    def _latent_current(self, module, z):
        ctx = self.active_context
        t = int(ctx.get("current_t", -1))
        raw = self._original["latent_current"](z)
        effective = raw
        if t >= int(ctx["pre_vols"]) and any(float(c["latent_current_alpha"]) != 1.0 for c in self.conditions):
            effective = raw.clone()
        raw_deltas: List[torch.Tensor] = []
        effective_deltas: List[torch.Tensor] = []
        for c_idx, condition in enumerate(self.conditions):
            i_stim, i_zero = self._rows(raw, c_idx)
            if t < int(ctx["pre_vols"]):
                _check_exact(self.invariants, "pre_pair_current_unequal", f"{self.model_label}/{condition['name']} pre I t={t}", i_stim, i_zero)
            if self.check_cross_condition and c_idx > 0:
                _, i_full_zero = self._rows(raw, 0)
                _check_exact(self.invariants, "post_zero_current_changed", f"{self.model_label}/{condition['name']} raw I-zero t={t}", i_zero, i_full_zero)
            alpha = float(condition["latent_current_alpha"])
            if t >= int(ctx["pre_vols"]) and alpha != 1.0:
                start = c_idx * 2 * self.batch_size
                effective[start : start + self.batch_size] = i_zero + alpha * (i_stim - i_zero)
            e_stim, e_zero = self._rows(effective, c_idx)
            if t < int(ctx["pre_vols"]):
                _check_exact(self.invariants, "pre_pair_effective_current_unequal", f"{self.model_label}/{condition['name']} pre I-effective t={t}", e_stim, e_zero)
            if self.check_cross_condition and c_idx > 0:
                _, e_full_zero = self._rows(effective, 0)
                _check_exact(self.invariants, "post_zero_effective_current_changed", f"{self.model_label}/{condition['name']} I-effective-zero t={t}", e_zero, e_full_zero)
            raw_deltas.append(i_stim - i_zero)
            effective_deltas.append(e_stim - e_zero)
        if int(ctx["pre_vols"]) <= t < int(ctx["pre_vols"]) + EVOKED_VOLS:
            ctx["i_raw_deltas"][t] = torch.stack(raw_deltas, dim=0).detach()
            ctx["i_effective_deltas"][t] = torch.stack(effective_deltas, dim=0).detach()
        _finite_check(self.invariants, f"{self.model_label} latent_current t={t}", effective)
        return effective

    def _capture_residual(self, name: str, value: torch.Tensor) -> torch.Tensor:
        ctx = self.active_context
        t = int(ctx.get("current_t", -1))
        if int(ctx["pre_vols"]) <= t < int(ctx["pre_vols"]) + EVOKED_VOLS:
            ctx[name][t] = value.detach()
        for c_idx, condition in enumerate(self.conditions):
            stim, zero = self._rows(value, c_idx)
            if t < int(ctx["pre_vols"]):
                _check_exact(self.invariants, f"pre_pair_{name}_unequal", f"{self.model_label}/{condition['name']} pre {name} t={t}", stim, zero)
            if self.check_cross_condition and c_idx > 0:
                _, full_zero = self._rows(value, 0)
                _check_exact(self.invariants, f"post_zero_{name}_changed", f"{self.model_label}/{condition['name']} {name}-zero t={t}", zero, full_zero)
        _finite_check(self.invariants, f"{self.model_label} {name} t={t}", value)
        return value

    def _obs_residual(self, module, z):
        return self._capture_residual("obs_residual", self._original["obs_residual"](z))

    def _ar_residual(self, module, ar_state):
        return self._capture_residual("ar_residual", self._original["ar_residual"](ar_state))

    def _rollout(self, decoder, *args, **kwargs):
        stim_input = args[0] if args else kwargs["stim_input"]
        batch_rows, n_t, _ = stim_input.shape
        self.active_context = {
            "pre_vols": PRE_VOLS,
            "step_calls": 0,
            "current_t": -1,
            "v_start_deltas": {},
            "i_raw_deltas": {},
            "i_effective_deltas": {},
            "obs_residual": {},
            "ar_residual": {},
        }
        kwargs["return_trajectories"] = True
        kwargs["return_latent_traj"] = True
        # Preserve the current-solver protocol of the completed paired diagnostic.
        kwargs["_skip_idle_pre"] = True
        result = self._original["rollout"](*args, **kwargs)
        if not isinstance(result, tuple) or len(result) != 4:
            raise RuntimeError(f"{self.model_label}: decoder._rollout return contract changed; expected (y,V,Ca,z)")
        y_pred, v_traj, ca_traj, z_traj = result
        expected_steps = n_t if bool(self.ssm.state_observer) else max(0, n_t - min(PRE_VOLS, n_t))
        if int(self.active_context["step_calls"]) != expected_steps:
            self.invariants.fail(
                "step_counter_mismatch",
                f"{self.model_label}: observer={self.ssm.state_observer}, calls={self.active_context['step_calls']}, expected={expected_steps}",
            )
        expected_rows = 2 * self.batch_size * len(self.conditions)
        if batch_rows != expected_rows:
            self.invariants.fail("rollout_batch_shape", f"{self.model_label}: rollout rows={batch_rows}, expected={expected_rows}")
        if v_traj is None or ca_traj is None or z_traj is None:
            raise RuntimeError(f"{self.model_label}: requested rollout trajectories were not returned")
        _finite_check(self.invariants, f"{self.model_label} y trajectory", y_pred)
        _finite_check(self.invariants, f"{self.model_label} V trajectory", v_traj)
        _finite_check(self.invariants, f"{self.model_label} Ca trajectory", ca_traj)
        _finite_check(self.invariants, f"{self.model_label} z trajectory", z_traj)

        y_pair = y_pred.reshape(len(self.conditions), 2, self.batch_size, n_t, y_pred.shape[-1])
        v_pair = v_traj.reshape(len(self.conditions), 2, self.batch_size, n_t, v_traj.shape[-1])
        ca_pair = ca_traj.reshape(len(self.conditions), 2, self.batch_size, n_t, ca_traj.shape[-1])
        z_pair = z_traj.reshape(len(self.conditions), 2, self.batch_size, z_traj.shape[1], z_traj.shape[-1])
        for c_idx, condition in enumerate(self.conditions):
            _check_exact(self.invariants, "pre_pair_y_unequal", f"{self.model_label}/{condition['name']} pre y", y_pair[c_idx, 0, :, :PRE_VOLS], y_pair[c_idx, 1, :, :PRE_VOLS])
            _check_exact(self.invariants, "pre_pair_v_unequal", f"{self.model_label}/{condition['name']} pre V-trajectory", v_pair[c_idx, 0, :, :PRE_VOLS], v_pair[c_idx, 1, :, :PRE_VOLS])
            _check_exact(self.invariants, "pre_pair_ca_unequal", f"{self.model_label}/{condition['name']} pre Ca-trajectory", ca_pair[c_idx, 0, :, :PRE_VOLS], ca_pair[c_idx, 1, :, :PRE_VOLS])
            if self.check_cross_condition and c_idx > 0:
                for label, values in (("y", y_pair), ("V", v_pair), ("Ca", ca_pair), ("z", z_pair)):
                    _check_exact(self.invariants, "post_zero_branch_changed", f"{self.model_label}/{condition['name']} zero-branch {label}", values[c_idx, 1], values[0, 1])
                for label, values in (("y", y_pair), ("V", v_pair), ("Ca", ca_pair)):
                    for branch in (0, 1):
                        _check_exact(self.invariants, "pre_control_changed", f"{self.model_label}/{condition['name']} pre {label} branch={branch}", values[c_idx, branch, :, :PRE_VOLS], values[0, branch, :, :PRE_VOLS])

        self.last_capture = {
            "y": y_pred,
            "v": v_traj,
            "ca": ca_traj,
            "z": z_traj,
            "y_pair": y_pair,
            "v_pair": v_pair,
            "ca_pair": ca_pair,
            "z_pair": z_pair,
            "diag": self.active_context,
        }
        return y_pred, v_traj, ca_traj


def _assert_paired_local_samples(
    guide_trace: Any,
    posterior: Mapping[str, torch.Tensor],
    base_batch: int,
    condition_count: int,
    invariants: InvariantLog,
    label: str,
) -> None:
    for name, site in guide_trace.nodes.items():
        if site.get("type") != "sample" or not is_local_sample_site(name, site):
            continue
        value = posterior.get(name)
        if not torch.is_tensor(value) or value.dim() == 0 or value.shape[0] != 2 * condition_count * base_batch:
            invariants.fail("paired_posterior_shape", f"{label} local site {name}: unexpected shape")
            continue
        for c_idx in range(condition_count):
            start = c_idx * 2 * base_batch
            _check_exact(
                invariants,
                "paired_posterior_unequal",
                f"{label} local site {name} condition={c_idx}",
                value[start : start + base_batch],
                value[start + base_batch : start + 2 * base_batch],
            )
            if c_idx > 0:
                _check_exact(
                    invariants,
                    "condition_posterior_changed",
                    f"{label} local site {name} condition={c_idx}",
                    value[start : start + base_batch],
                    value[:base_batch],
                )


def _assert_paired_ssm_noise(
    eps: torch.Tensor,
    repeated_eps: torch.Tensor,
    base_batch: int,
    condition_count: int,
    invariants: InvariantLog,
    label: str,
) -> None:
    for c_idx in range(condition_count):
        start = c_idx * 2 * base_batch
        _check_exact(invariants, "paired_ssm_noise_unequal", f"{label} condition={c_idx}", repeated_eps[start : start + base_batch], eps)
        _check_exact(invariants, "paired_ssm_noise_unequal", f"{label} zero condition={c_idx}", repeated_eps[start + base_batch : start + 2 * base_batch], eps)


class RNGAudit:
    def __init__(self, invariants: InvariantLog):
        self.invariants = invariants
        self.reference: Dict[str, Dict[Tuple[int, int], Tuple[str, str]]] = defaultdict(dict)
        self.compared: Counter[str] = Counter()

    def observe(self, group: str, batch_start: int, draw: int, posterior_hash: str, eps_hash: str, label: str) -> None:
        key = (int(batch_start), int(draw))
        value = (posterior_hash, eps_hash)
        if key not in self.reference[group]:
            self.reference[group][key] = value
        else:
            self.compared[group] += 1
            if self.reference[group][key] != value:
                self.invariants.fail("condition_rng_changed", f"{label} batch={batch_start} draw={draw}")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "paired_posterior_and_ssm_noise": "one guide trace and one SSM epsilon draw are repeated across the stimulus/zero pair and all post-only conditions",
            "identical_replay_comparisons": dict(self.compared),
            "reference_draws": {key: len(value) for key, value in self.reference.items()},
        }


class WindowAccumulator:
    VARIABLE_NAMES = (
        "delta_v_start_mV", "delta_v_end_mV", "delta_ca_end", "delta_z",
        "delta_i_raw", "delta_i_effective", "delta_obs_total", "delta_obs_residual",
        "delta_ar_residual", "delta_gcamp_component",
    )

    def __init__(self) -> None:
        self.data: Dict[str, Dict[str, Any]] = {
            window: {
                name: {"sum": 0.0, "abs_sum": 0.0, "sq_sum": 0.0, "count": 0}
                for name in self.VARIABLE_NAMES
            }
            for window, _, _ in POST_WINDOWS
        }
        self.coupling: Dict[str, Dict[str, float]] = {
            window: {"dot_sum": 0.0, "dot_count": 0, "cos_sum": 0.0, "cos_count": 0, "antiparallel": 0}
            for window, _, _ in POST_WINDOWS
        }

    def add(self, window: str, name: str, tensor: torch.Tensor) -> None:
        values = tensor.detach().cpu().numpy().astype(np.float64, copy=False)
        if not np.all(np.isfinite(values)):
            raise FloatingPointError(f"nonfinite state diagnostic {window}/{name}")
        target = self.data[window][name]
        target["sum"] += float(values.sum(dtype=np.float64))
        target["abs_sum"] += float(np.abs(values).sum(dtype=np.float64))
        target["sq_sum"] += float(np.square(values).sum(dtype=np.float64))
        target["count"] += int(values.size)

    def add_coupling(self, window: str, delta_v_mV: torch.Tensor, delta_i: torch.Tensor) -> None:
        v = delta_v_mV.detach().cpu().numpy().astype(np.float64, copy=False)
        i = delta_i.detach().cpu().numpy().astype(np.float64, copy=False)
        if not np.all(np.isfinite(v)) or not np.all(np.isfinite(i)):
            raise FloatingPointError(f"nonfinite ΔV·ΔI diagnostic {window}")
        dot = np.sum(v * i, axis=-1)
        denom = np.sqrt(np.sum(v * v, axis=-1) * np.sum(i * i, axis=-1))
        good = denom > 1e-12
        cosine = dot[good] / denom[good]
        target = self.coupling[window]
        target["dot_sum"] += float(dot.sum(dtype=np.float64))
        target["dot_count"] += int(dot.size)
        target["cos_sum"] += float(cosine.sum(dtype=np.float64)) if cosine.size else 0.0
        target["cos_count"] += int(cosine.size)
        target["antiparallel"] += int(np.count_nonzero(cosine < 0.0))

    def as_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for window, start, end in POST_WINDOWS:
            variables: Dict[str, Any] = {}
            for name, accum in self.data[window].items():
                count = int(accum["count"])
                variables[name] = {
                    "mean": accum["sum"] / count if count else None,
                    "mean_abs": accum["abs_sum"] / count if count else None,
                    "rms": math.sqrt(accum["sq_sum"] / count) if count else None,
                    "n_values": count,
                }
            coupling = self.coupling[window]
            out[window] = {
                "frame_offsets": [start, end],
                "elapsed_s": [start * DT_OBS, end * DT_OBS],
                "state_deltas": variables,
                "delta_v_start_mV_dot_delta_i_effective": {
                    "signed_dot_mean": coupling["dot_sum"] / coupling["dot_count"] if coupling["dot_count"] else None,
                    "mean_cosine": coupling["cos_sum"] / coupling["cos_count"] if coupling["cos_count"] else None,
                    "antiparallel_fraction": coupling["antiparallel"] / coupling["cos_count"] if coupling["cos_count"] else None,
                    "n_nonzero_vectors": int(coupling["cos_count"]),
                    "timing": "ΔV is the voltage entering step_latent at frame t; ΔI is latent_current after the SSM update and applied during the same observation interval. This is a step-aligned coupling diagnostic, not a simultaneous instantaneous measurement.",
                },
            }
        return out


def _capture_pre_sums(n_trials: int, n_neurons: int) -> Dict[str, np.ndarray]:
    return {
        name: np.zeros((n_trials, PRE_VOLS, n_neurons), dtype=np.float32)
        for name in ("y", "v", "ca")
    }


def _store_condition_pre(
    sums: Dict[str, np.ndarray],
    capture: Mapping[str, Any],
    condition_index: int,
    trial_slice: slice,
) -> None:
    for name, key in (("y", "y_pair"), ("v", "v_pair"), ("ca", "ca_pair")):
        pair = capture[key]
        values = pair[condition_index, 0, :, :PRE_VOLS]
        sums[name][trial_slice] += values.detach().cpu().numpy()


def _pre_diff_summary(left: Mapping[str, np.ndarray], right: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for name, scale in (("y", 1.0), ("v", 1000.0), ("ca", 1.0)):
        delta = (left[name].astype(np.float64) - right[name].astype(np.float64)) * scale
        result[name] = {
            "mean_signed": float(delta.mean()),
            "mean_abs": float(np.abs(delta).mean()),
            "rms": float(np.sqrt(np.square(delta).mean())),
            "units": "mV" if name == "v" else ("dataset fluorescence units" if name == "y" else "internal calcium units"),
        }
    return result


def _pre_level_summary(values: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    return {
        "mean_y": float(values["y"].mean()),
        "mean_v_mV": float(values["v"].mean() * 1000.0),
        "mean_ca": float(values["ca"].mean()),
        "interpretation": "Mean of the captured pre-stimulus rollout; V and Ca trajectories are end-of-observation-step states.",
    }


def _state_diagnostics_for_condition(
    capture: Mapping[str, Any],
    condition_index: int,
    accumulator: WindowAccumulator,
) -> None:
    diag = capture["diag"]
    pair_batch = capture["y_pair"].shape[2]
    n_t = capture["y_pair"].shape[3]
    z_pair = capture["z_pair"]
    for window, lo, hi in POST_WINDOWS:
        lo = min(lo, max(0, n_t - PRE_VOLS))
        hi = min(hi, max(0, n_t - PRE_VOLS))
        if hi <= lo:
            continue
        t_indices = list(range(PRE_VOLS + lo, PRE_VOLS + hi))
        if any(t not in diag["v_start_deltas"] or t not in diag["i_raw_deltas"] for t in t_indices):
            raise RuntimeError(f"missing per-step feedback capture for {window}")
        d_v_start = torch.stack([diag["v_start_deltas"][t][condition_index] for t in t_indices], dim=1)
        d_i_raw = torch.stack([diag["i_raw_deltas"][t][condition_index] for t in t_indices], dim=1)
        d_i_effective = torch.stack([diag["i_effective_deltas"][t][condition_index] for t in t_indices], dim=1)
        d_v_end = capture["v_pair"][condition_index, 0, :, PRE_VOLS + lo : PRE_VOLS + hi] - capture["v_pair"][condition_index, 1, :, PRE_VOLS + lo : PRE_VOLS + hi]
        d_ca_end = capture["ca_pair"][condition_index, 0, :, PRE_VOLS + lo : PRE_VOLS + hi] - capture["ca_pair"][condition_index, 1, :, PRE_VOLS + lo : PRE_VOLS + hi]
        z_lo, z_hi = lo, min(hi, z_pair.shape[3])
        d_z = z_pair[condition_index, 0, :, z_lo:z_hi] - z_pair[condition_index, 1, :, z_lo:z_hi]
        y_delta = capture["y_pair"][condition_index, 0, :, PRE_VOLS + lo : PRE_VOLS + hi] - capture["y_pair"][condition_index, 1, :, PRE_VOLS + lo : PRE_VOLS + hi]
        obs_rows = [diag["obs_residual"].get(t) for t in t_indices]
        ar_rows = [diag["ar_residual"].get(t) for t in t_indices]
        if all(row is None for row in obs_rows):
            d_obs = torch.zeros_like(y_delta)
        else:
            d_obs = torch.stack([
                (row[condition_index * 2 * pair_batch : condition_index * 2 * pair_batch + pair_batch]
                 - row[condition_index * 2 * pair_batch + pair_batch : (condition_index + 1) * 2 * pair_batch])
                if row is not None else torch.zeros_like(y_delta[:, time_idx])
                for time_idx, row in enumerate(obs_rows)
            ], dim=1)
        if all(row is None for row in ar_rows):
            d_ar = torch.zeros_like(y_delta)
        else:
            d_ar = torch.stack([
                (row[condition_index * 2 * pair_batch : condition_index * 2 * pair_batch + pair_batch]
                 - row[condition_index * 2 * pair_batch + pair_batch : (condition_index + 1) * 2 * pair_batch])
                if row is not None else torch.zeros_like(y_delta[:, time_idx])
                for time_idx, row in enumerate(ar_rows)
            ], dim=1)
        d_gcamp = y_delta - d_obs - d_ar
        accumulator.add(window, "delta_v_start_mV", d_v_start * 1000.0)
        accumulator.add(window, "delta_v_end_mV", d_v_end * 1000.0)
        accumulator.add(window, "delta_ca_end", d_ca_end)
        accumulator.add(window, "delta_z", d_z)
        accumulator.add(window, "delta_i_raw", d_i_raw)
        accumulator.add(window, "delta_i_effective", d_i_effective)
        accumulator.add(window, "delta_obs_total", y_delta)
        accumulator.add(window, "delta_obs_residual", d_obs)
        accumulator.add(window, "delta_ar_residual", d_ar)
        accumulator.add(window, "delta_gcamp_component", d_gcamp)
        accumulator.add_coupling(window, d_v_start * 1000.0, d_i_effective)


def _metric_summary(raw: Mapping[str, Any], invariants: InvariantLog, label: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in METRIC_KEYS:
        if key not in raw:
            continue
        value = raw[key]
        if isinstance(value, (np.generic,)):
            value = value.item()
        if isinstance(value, (float, int)) and not math.isfinite(float(value)):
            invariants.fail("nonfinite_metric", f"{label}/{key}={value}")
            out[key] = None
        else:
            out[key] = value
    return out


def _metric_deltas(metrics: Mapping[str, Any], reference: Mapping[str, Any]) -> Dict[str, float]:
    deltas: Dict[str, float] = {}
    for key, value in metrics.items():
        ref = reference.get(key)
        if isinstance(value, (int, float)) and isinstance(ref, (int, float)):
            deltas[key] = float(value) - float(ref)
    return deltas


def _register_rng(
    audit: RNGAudit,
    group: str,
    batch_start: int,
    draw_idx: int,
    posterior: Mapping[str, torch.Tensor],
    eps: torch.Tensor,
    label: str,
) -> None:
    audit.observe(group, batch_start, draw_idx, _tensor_sha256(posterior), _tensor_sha256({"ssm_eps": eps}), label)


def _run_variant(
    model: torch.nn.Module,
    probe: RolloutProbe,
    dataset: RandiTrialDataset,
    test_indices: Sequence[int],
    device: torch.device,
    adjacency: np.ndarray,
    np_adjacency: np.ndarray,
    ma_adjacency: np.ndarray,
    conditions: Sequence[Mapping[str, Any]],
    num_samples: int,
    batch_size: int,
    eval_seed: int,
    rng_group: str,
    rng_audit: RNGAudit,
    invariants: InvariantLog,
    label: str,
    capture_pre_for: Optional[str] = None,
    check_cross_condition: bool = True,
) -> Dict[str, Any]:
    n_trials = len(test_indices)
    n_t = int(dataset.y.shape[1])
    n_neurons = int(dataset.y.shape[2])
    condition_names = [str(c["name"]) for c in conditions]
    prediction_sums = {
        name: [np.zeros((n_trials, n_t, n_neurons), dtype=np.float32), np.zeros((n_trials, n_t, n_neurons), dtype=np.float32)]
        for name in condition_names
    }
    state_accumulators = {name: WindowAccumulator() for name in condition_names}
    pre_sums = _capture_pre_sums(n_trials, n_neurons) if capture_pre_for is not None else None

    for batch_start in range(0, n_trials, batch_size):
        batch_indices = list(test_indices[batch_start : batch_start + batch_size])
        trial_slice = slice(batch_start, batch_start + len(batch_indices))
        idx = torch.as_tensor(batch_indices, dtype=torch.long)
        stim = dataset.stim_inputs[idx].to(device)
        y = dataset.y[idx].to(device)
        mask = dataset.obs_mask[idx].to(device)
        noise = dataset.noise_scale[idx].to(device)
        base_batch = int(stim.shape[0])
        if torch.count_nonzero(stim[:, :PRE_VOLS, :]).item():
            invariants.fail("pre_stimulus_input_nonzero", f"{label} batch_start={batch_start}")
        if not torch.any(stim[:, PRE_VOLS, :] != 0, dim=1).all().item():
            invariants.fail("stimulus_missing_at_onset", f"{label} batch_start={batch_start}")
        has_prestim = bool(getattr(model.decoder, "use_prestim_encoder", False))
        has_ssm = getattr(model.decoder, "latent_ssm", None) is not None
        if not has_ssm:
            raise RuntimeError(f"{label}: SSM disappeared after loading")
        has_history = has_prestim or has_ssm
        pre_obs = y[:, :PRE_VOLS, :] if has_history else None
        pre_mask = mask[:, :PRE_VOLS, :] if has_history else None
        guide_kwargs = {"ExternalInput": stim, "mask": None, "y": None, "noise_scale": noise}
        if has_prestim:
            guide_kwargs["pre_stim_obs"] = pre_obs
            guide_kwargs["pre_stim_mask"] = pre_mask

        pair_inputs = torch.cat((stim, torch.zeros_like(stim)), dim=0)
        stacked_input = torch.cat([pair_inputs] * len(conditions), dim=0)
        stacked_noise = torch.cat([noise] * (2 * len(conditions)), dim=0)
        model_kwargs: Dict[str, Any] = {
            "ExternalInput": stacked_input,
            "mask": None,
            "y": None,
            "noise_scale": stacked_noise,
            "sample_obs": False,
        }
        if has_history:
            model_kwargs["pre_stim_obs"] = torch.cat([pre_obs] * (2 * len(conditions)), dim=0)
            model_kwargs["pre_stim_mask"] = torch.cat([pre_mask] * (2 * len(conditions)), dim=0)

        probe.begin(conditions, base_batch, check_cross_condition=check_cross_condition)
        sample_count = max(1, int(num_samples))
        seed = int(eval_seed) + int(batch_start)
        torch.manual_seed(seed)
        pyro.set_rng_seed(seed)
        with torch.no_grad():
            for draw_idx in range(sample_count):
                guide_trace = pyro.poutine.trace(model.guide).get_trace(**guide_kwargs)
                base_posterior = extract_and_expand_posterior_samples(guide_trace, repeat_factor=1)
                posterior = extract_and_expand_posterior_samples(
                    guide_trace,
                    repeat_factor=2 * len(conditions),
                )
                for site_name, site_value in base_posterior.items():
                    _finite_check(invariants, f"{label} posterior {site_name}", site_value)
                _assert_paired_local_samples(guide_trace, posterior, base_batch, len(conditions), invariants, f"{label} batch={batch_start} draw={draw_idx}")
                total_z_dim = int(getattr(model.decoder.latent_ssm, "total_z_dim", model.decoder.latent_ssm.z_dim))
                eps = torch.randn(
                    (base_batch, n_t + 1, total_z_dim),
                    device=device,
                    dtype=stim.dtype,
                )
                _finite_check(invariants, f"{label} SSM epsilon", eps)
                repeated_eps = torch.cat([eps] * (2 * len(conditions)), dim=0)
                _assert_paired_ssm_noise(eps, repeated_eps, base_batch, len(conditions), invariants, f"{label} batch={batch_start} draw={draw_idx}")
                _register_rng(rng_audit, rng_group, batch_start, draw_idx, base_posterior, eps, label)
                model_kwargs["ssm_eps"] = repeated_eps
                prediction = pyro.condition(model, data=posterior)(**model_kwargs)
                capture = probe.last_capture
                if capture is None:
                    raise RuntimeError(f"{label}: _rollout trajectory hook did not capture a rollout")
                _finite_check(invariants, f"{label} model prediction", prediction)
                if prediction.shape != capture["y"].shape:
                    raise RuntimeError(f"{label}: model output and captured rollout shape disagree")
                _check_exact(invariants, "forward_rollout_y_changed", f"{label} forward vs wrapped rollout", prediction, capture["y"])

                for c_idx, name in enumerate(condition_names):
                    pair_y = capture["y_pair"][c_idx]
                    for branch in (0, 1):
                        prediction_sums[name][branch][trial_slice] += pair_y[branch].detach().cpu().numpy()
                    try:
                        _state_diagnostics_for_condition(capture, c_idx, state_accumulators[name])
                    except FloatingPointError as error:
                        invariants.fail("nonfinite_state_diagnostic", f"{label}/{name}: {error}")
                    if pre_sums is not None and name == capture_pre_for:
                        _store_condition_pre(pre_sums, capture, c_idx, trial_slice)
        if batch_start == 0 or batch_start + len(batch_indices) == n_trials:
            print(f"  {label}: trials {batch_start + 1}-{batch_start + len(batch_indices)} / {n_trials}", flush=True)

    true = dataset.y[list(test_indices)].cpu().numpy()
    valid = dataset.obs_mask[list(test_indices)].cpu().numpy().astype(bool)
    stim_all = dataset.stim_inputs[list(test_indices)].cpu().numpy()
    result_conditions: Dict[str, Any] = {}
    full_metrics: Optional[Mapping[str, Any]] = None
    for name in condition_names:
        pred = prediction_sums[name][0] / float(max(1, int(num_samples)))
        pred_cf = prediction_sums[name][1] / float(max(1, int(num_samples)))
        prediction_finite = bool(np.isfinite(pred).all() and np.isfinite(pred_cf).all())
        truth_finite = bool(np.isfinite(true[valid]).all())
        if not prediction_finite:
            invariants.fail("nonfinite_prediction_mean", f"{label}/{name}")
        if not truth_finite:
            invariants.fail("nonfinite_valid_truth", f"{label}/{name}")
        if prediction_finite and truth_finite:
            raw_metrics = compute_stratified_metrics(
                true,
                pred,
                valid,
                stim=stim_all,
                pre_vols=PRE_VOLS,
                adjacency=adjacency,
                evoked_baseline="mean",
                y_pred_counterfactual=pred_cf,
                np_adjacency=np_adjacency,
                ma_adjacency=ma_adjacency,
                dt_obs=DT_OBS,
            )
            metrics = _metric_summary(raw_metrics, invariants, f"{label}/{name}")
        else:
            metrics = {key: None for key in METRIC_KEYS}
        if name == "full":
            full_metrics = metrics
        result_conditions[name] = {
            "settings": {
                "v_to_z_alpha": float(next(c["v_to_z_alpha"] for c in conditions if c["name"] == name)),
                "latent_current_alpha": float(next(c["latent_current_alpha"] for c in conditions if c["name"] == name)),
                "pre_physics_assimilation": "unchanged",
            },
            "metrics": metrics,
            "state_diagnostics": state_accumulators[name].as_dict(),
        }
        del pred, pred_cf
    if full_metrics is not None:
        for name, record in result_conditions.items():
            if name != "full":
                record["metric_delta_from_full"] = _metric_deltas(record["metrics"], full_metrics)

    if pre_sums is not None:
        for key in pre_sums:
            pre_sums[key] /= float(max(1, int(num_samples)))
    return {
        "conditions": result_conditions,
        "pre_reference": pre_sums,
        "n_trials": int(n_trials),
        "num_samples": int(num_samples),
        "batch_size": int(batch_size),
    }


def _run_pre_physics_off(
    model: torch.nn.Module,
    probe: RolloutProbe,
    dataset: RandiTrialDataset,
    test_indices: Sequence[int],
    device: torch.device,
    adjacency: np.ndarray,
    np_adjacency: np.ndarray,
    ma_adjacency: np.ndarray,
    num_samples: int,
    batch_size: int,
    eval_seed: int,
    rng_audit: RNGAudit,
    invariants: InvariantLog,
    label: str,
) -> Dict[str, Any]:
    original_assimilation = probe.ssm.assimilate_full_state

    def no_physics(module, *args, **kwargs):
        kwargs["update_physics"] = False
        return original_assimilation(*args, **kwargs)

    probe.ssm.assimilate_full_state = __import__("types").MethodType(no_physics, probe.ssm)
    condition = ({"name": "pre_physics_off", "v_to_z_alpha": 1.0, "latent_current_alpha": 1.0},)
    try:
        result = _run_variant(
            model, probe, dataset, test_indices, device, adjacency, np_adjacency, ma_adjacency,
            condition, num_samples, batch_size, eval_seed, "phase8a_observer_seed42", rng_audit,
            invariants, label, capture_pre_for="pre_physics_off", check_cross_condition=False,
        )
    finally:
        delattr(probe.ssm, "assimilate_full_state")
    result["conditions"]["pre_physics_off"]["settings"]["pre_physics_assimilation"] = "disabled in Phase 8A pre-vol observer only; expected to change operating point"
    return result


def _validate_loaded_model(model: torch.nn.Module, expected_observer: bool, expected_floor: float, label: str, invariants: InvariantLog) -> Dict[str, Any]:
    ssm = model.decoder.latent_ssm
    if ssm is None:
        raise ValueError(f"{label}: checkpoint did not load a latent SSM")
    if bool(ssm.state_observer) != bool(expected_observer):
        invariants.fail("checkpoint_observer_mode_mismatch", f"{label}: state_observer={ssm.state_observer}")
    if abs(float(ssm.min_decay) - float(expected_floor)) > 1e-8:
        invariants.fail("checkpoint_ssm_floor_mismatch", f"{label}: min_decay={ssm.min_decay}, expected={expected_floor}")
    conductance = model.decoder.model.Neuron.conductance
    leak_gauge = str(conductance.leak_gauge)
    g_summary: Dict[str, Any]
    if leak_gauge == "zero_mean_log" and hasattr(model.guide, "neuron_log_G_raw_loc"):
        loc = model.guide.neuron_log_G_raw_loc.detach()
        median = torch.exp(loc - loc.mean()).cpu().numpy()
        g_summary = {
            "posterior_median_across_neurons": {
                "p05": float(np.quantile(median, 0.05)),
                "p50": float(np.quantile(median, 0.50)),
                "p95": float(np.quantile(median, 0.95)),
            },
            "posterior_median_vector_sha256": _array_sha256(median),
            "definition": "exp(guide.neuron_log_G_raw_loc - mean(loc)); effective dimensionless G median under the native zero-mean-log gauge",
        }
    elif leak_gauge == "unit":
        g_summary = {
            "effective_G": 1.0,
            "definition": "native unit leak gauge; no per-neuron log-G posterior site",
        }
    else:
        g_summary = {"definition": "no supported posterior-median G summary for this checkpoint"}
    return {
        "state_observer": bool(ssm.state_observer),
        "ssm_min_decay": float(ssm.min_decay),
        "leak_gauge": leak_gauge,
        "effective_G_summary": g_summary,
        "use_prestim_encoder": bool(getattr(model.decoder, "use_prestim_encoder", False)),
        "substeps": int(model.decoder.substeps),
        "stim_actuator": bool(model.decoder.stim_actuator),
        "ssm_total_z_dim": int(ssm.total_z_dim),
        "ssm_z_dim": int(ssm.z_dim),
        "ssm_artifact_dim": int(ssm.artifact_dim),
    }


def _unit_g_override(model: torch.nn.Module, enabled: bool):
    conductance = model.decoder.model.Neuron.conductance
    if not enabled:
        return lambda: None

    def effective_unit_g(module):
        return torch.ones_like(module.G)

    conductance.effective_G = types.MethodType(effective_unit_g, conductance)

    def restore():
        delattr(conductance, "effective_G")

    return restore


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paired Phase 7 / Phase 8A Observer feedback diagnostic")
    parser.add_argument("--phase7-checkpoint", required=True, help="Phase 7 S2 seed42 eval-selected epoch-10 checkpoint")
    parser.add_argument("--observer-checkpoint", required=True, help="Phase 8A Observer seed42 epoch-10 checkpoint")
    parser.add_argument("--cache", required=True, help="Locked WT randi_causal_pre40.npz cache")
    parser.add_argument("--split-file", required=True, help="Fold-0 split JSON containing test indices")
    parser.add_argument("--out", required=True, help="Output diagnostic JSON")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="CPU by default; CUDA is optional")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-trials", type=int, default=None, help="Optional bounded run; default is all Fold-0 test trials")
    parser.add_argument("--smoke", action="store_true", help="Run 2 draws on at most 8 Fold-0 test trials")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.batch_size < 1 or args.num_samples < 1 or args.threads < 1:
        raise ValueError("batch-size, num-samples, and threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda requested but CUDA is unavailable")
    torch.set_num_threads(int(args.threads))
    torch.manual_seed(int(args.seed))
    pyro.set_rng_seed(int(args.seed))
    np.random.seed(int(args.seed))
    random.seed(int(args.seed))

    cache_path = Path(args.cache).expanduser().resolve()
    split_path = Path(args.split_file).expanduser().resolve()
    p7_path = Path(args.phase7_checkpoint).expanduser().resolve()
    observer_path = Path(args.observer_checkpoint).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()
    input_paths = {
        "cache": cache_path, "split": split_path,
        "phase7_s2_seed42": p7_path, "phase8a_observer_seed42": observer_path,
    }
    input_hashes = {}
    for label, path in input_paths.items():
        digest = _sha256_file(path)
        if digest != LOCKED_INPUT_SHA256[label]:
            raise ValueError(f"{label}: {path} does not match the locked Fold-0 input (SHA256 {digest})")
        input_hashes[label] = digest
    p7_epoch = _checkpoint_epoch(p7_path)
    observer_epoch = _checkpoint_epoch(observer_path)

    dataset = RandiTrialDataset.load(str(cache_path))
    split = json.loads(split_path.read_text())
    if "test" not in split:
        raise ValueError(f"{split_path}: expected a 'test' index array")
    test_indices = [int(i) for i in split["test"]]
    if not test_indices or len(set(test_indices)) != len(test_indices):
        raise ValueError("Fold-0 test indices are empty or contain duplicates")
    if min(test_indices) < 0 or max(test_indices) >= len(dataset):
        raise ValueError("Fold-0 test indices are outside the WT cache")
    if int(dataset.y.shape[1]) < PRE_VOLS + EVOKED_VOLS:
        raise ValueError(f"WT cache has only {dataset.y.shape[1]} frames; need pre40 plus a 16-frame evoked window")
    if int(dataset.y.shape[2]) != 300:
        raise ValueError(f"expected the canonical 300-neuron WT cache, found {dataset.y.shape[2]}")
    run_samples = min(int(args.num_samples), 2) if args.smoke else int(args.num_samples)
    run_trials = min(len(test_indices), 8) if args.smoke else len(test_indices)
    if args.max_trials is not None:
        if args.max_trials < 1:
            raise ValueError("--max-trials must be positive")
        run_trials = min(run_trials, int(args.max_trials))
    test_indices = test_indices[:run_trials]

    invariants = InvariantLog()
    rng_audit = RNGAudit(invariants)
    device = torch.device(args.device)
    conn = c302.readConnectome(
        str(REPO / "data/CElegansNeuronTables.xls"),
        use_extrasynaptic=True,
        split_extrasynaptic=True,
    )
    adjacency = conn.synapse.adjacency_matrix(conn.neuronSize)
    np_adjacency = conn.synapse.np_adjacency_matrix(conn.neuronSize)
    ma_adjacency = conn.synapse.ma_adjacency_matrix(conn.neuronSize)

    provenance: Dict[str, Any] = {
        "cache": {
            "path": str(cache_path),
            "sha256": input_hashes["cache"],
            "provenance": dataset.provenance,
            "shape": [int(x) for x in dataset.y.shape],
        },
        "split": {
            "path": str(split_path),
            "sha256": input_hashes["split"],
            "fold_label": "Fold 0",
            "test_index_key": "test",
            "n_test_in_split": int(len(split["test"])),
            "n_test_evaluated": int(len(test_indices)),
            "evaluated_test_indices": test_indices,
        },
        "connectome": {
            "path": str(REPO / "data/CElegansNeuronTables.xls"),
            "sha256": _sha256_file(REPO / "data/CElegansNeuronTables.xls"),
            "adjacency_sha256": _array_sha256(adjacency),
            "np_adjacency_sha256": _array_sha256(np_adjacency),
            "ma_adjacency_sha256": _array_sha256(ma_adjacency),
        },
        "checkpoints": {
            "phase7_s2_seed42": {"path": str(p7_path), "sha256": input_hashes["phase7_s2_seed42"], "epoch": p7_epoch},
            "phase8a_observer_seed42": {"path": str(observer_path), "sha256": input_hashes["phase8a_observer_seed42"], "epoch": observer_epoch},
        },
        "evaluation": {
            "seed": int(args.seed),
            "num_samples": int(run_samples),
            "batch_size": int(args.batch_size),
            "threads": int(args.threads),
            "device": str(device),
            "smoke": bool(args.smoke),
            "pre_vols": PRE_VOLS,
            "post_vols": int(dataset.y.shape[1]) - PRE_VOLS,
            "evoked_window_vols": EVOKED_VOLS,
            "dt_obs_s": DT_OBS,
            "substeps": 4,
            "priors": {"evoked_syn_priors": True, "wide_amp_priors": True},
            "syn_filter": True,
            "stim_actuator": True,
            "pre_stim_encoder": False,
            "observation_mode": "paired forward: y=None, sample_obs=False",
            "solver_protocol": "current decoder with idle-pre shortcut when eligible (non-observer)",
            "draw_schedule": "seed + batch offset; shared within each checkpoint, not an archive RNG replay",
            "evoked_baseline": "mean of observed pre40 truth; prediction is stimulus minus paired zero counterfactual",
        },
    }

    scenarios: Dict[str, Any] = {}
    pre_references: Dict[str, Dict[str, np.ndarray]] = {}
    model_specs = (
        ("phase7_s2_seed42", p7_path, False, 0.0),
        ("phase8a_observer_seed42", observer_path, True, 0.90),
    )
    for model_label, checkpoint_path, is_observer, ssm_floor in model_specs:
        print(f"Loading {model_label}: {checkpoint_path}", flush=True)
        pyro.clear_param_store()
        model = eval_online_ttt._load_checkpoint_model(
            str(checkpoint_path), _loader_args(is_observer), shuffle_seed=None, device=device
        )
        model.eval()
        model_info = _validate_loaded_model(model, is_observer, ssm_floor, model_label, invariants)
        expected_gauge = "unit" if is_observer else "zero_mean_log"
        if model_info["leak_gauge"] != expected_gauge:
            invariants.fail("checkpoint_leak_gauge_mismatch", f"{model_label}: leak_gauge={model_info['leak_gauge']}, expected={expected_gauge}")
        if int(model_info["substeps"]) != 4 or not model_info["stim_actuator"] or model_info["use_prestim_encoder"]:
            invariants.fail("evaluation_config_mismatch", f"{model_label}: loaded architecture differs from requested evaluator config")
        probe = RolloutProbe(model, invariants, model_label)
        scenario_labels = ("native", "unit_G1_clamp") if not is_observer else ("native",)
        for scenario_label in scenario_labels:
            g_clamped = scenario_label == "unit_G1_clamp"
            restore_g = _unit_g_override(model, g_clamped)
            scenario_key = model_label if scenario_label == "native" else f"{model_label}_{scenario_label}"
            rng_group = "phase7_seed42" if not is_observer else "phase8a_observer_seed42"
            print(f"Running {scenario_key} ({run_trials} trials, {run_samples} draws)", flush=True)
            try:
                primary = _run_variant(
                    model,
                    probe,
                    dataset,
                    test_indices,
                    device,
                    adjacency,
                    np_adjacency,
                    ma_adjacency,
                    POST_CONDITIONS,
                    run_samples,
                    int(args.batch_size),
                    int(args.seed),
                    rng_group,
                    rng_audit,
                    invariants,
                    scenario_key,
                    capture_pre_for="full",
                    check_cross_condition=True,
                )
                if primary["pre_reference"] is not None:
                    pre_references[scenario_key] = primary.pop("pre_reference")
                scenarios[scenario_key] = {
                    "checkpoint_role": model_label,
                    "leak_gauge_scenario": scenario_label,
                    "unit_G1_override": bool(g_clamped),
                    "model_configuration": model_info,
                    "conditions": primary["conditions"],
                    "n_trials": primary["n_trials"],
                    "num_samples": primary["num_samples"],
                    "batch_size": primary["batch_size"],
                }
                if is_observer:
                    pre_off = _run_pre_physics_off(
                        model,
                        probe,
                        dataset,
                        test_indices,
                        device,
                        adjacency,
                        np_adjacency,
                        ma_adjacency,
                        run_samples,
                        int(args.batch_size),
                        int(args.seed),
                        rng_audit,
                        invariants,
                        f"{scenario_key}/pre_physics_off",
                    )
                    pre_references[f"{scenario_key}_pre_physics_off"] = pre_off.pop("pre_reference")
                    scenarios[scenario_key]["conditions"]["pre_physics_off"] = pre_off["conditions"]["pre_physics_off"]
                    scenarios[scenario_key]["conditions"]["pre_physics_off"]["metric_delta_from_full"] = _metric_deltas(
                        scenarios[scenario_key]["conditions"]["pre_physics_off"]["metrics"],
                        scenarios[scenario_key]["conditions"]["full"]["metrics"],
                    )
            finally:
                restore_g()
        probe.restore()
        del model
        pyro.clear_param_store()

    comparisons: Dict[str, Any] = {}
    p7_native_key = "phase7_s2_seed42"
    p7_g1_key = "phase7_s2_seed42_unit_G1_clamp"
    if p7_native_key in pre_references and p7_g1_key in pre_references:
        comparisons["phase7_unit_G1_clamp_vs_native_pre_window"] = _pre_diff_summary(
            pre_references[p7_g1_key], pre_references[p7_native_key]
        )
    observer_key = "phase8a_observer_seed42"
    observer_off_key = f"{observer_key}_pre_physics_off"
    if observer_key in pre_references and observer_off_key in pre_references:
        comparisons["phase8a_pre_physics_off_vs_full_pre_window"] = _pre_diff_summary(
            pre_references[observer_off_key], pre_references[observer_key]
        )
        comparisons["phase8a_pre_physics_off_vs_full_pre_change_expected"] = True

    if p7_native_key in scenarios and observer_key in scenarios:
        comparisons["phase8a_observer_full_minus_phase7_native"] = _metric_deltas(
            scenarios[observer_key]["conditions"]["full"]["metrics"],
            scenarios[p7_native_key]["conditions"]["full"]["metrics"],
        )
    if p7_native_key in scenarios and p7_g1_key in scenarios:
        comparisons["phase7_unit_G1_full_minus_native_full"] = _metric_deltas(
            scenarios[p7_g1_key]["conditions"]["full"]["metrics"],
            scenarios[p7_native_key]["conditions"]["full"]["metrics"],
        )
    if observer_off_key in pre_references:
        comparisons["phase8a_pre_physics_off_minus_full_metrics"] = _metric_deltas(
            scenarios[observer_key]["conditions"]["pre_physics_off"]["metrics"],
            scenarios[observer_key]["conditions"]["full"]["metrics"],
        )

    result = {
        "status": "failed" if sum(invariants.counts.values()) else "complete",
        "provenance": provenance,
        "model_scenarios": scenarios,
        "comparisons": comparisons,
        "rng_audit": rng_audit.as_dict(),
        "invariants": invariants.as_dict(),
        "interpretation_notes": {
            "stimulus_zero_pair": "Each pair is stacked stimulus then zero; the zero branch is unchanged in V-to-z and latent-current controls.",
            "post_only_controls": "Controls start at frame 40. Pre-window y/V/Ca and selected latent states and full zero-branch trajectories are compared; the complete frame-40 handoff state is not independently captured.",
            "unit_G1_clamp": "Phase 7-only exploratory physics clamp; guide draws are not altered, and all feedback controls within that scenario share the same clamped no-stimulus baseline.",
            "pre_physics_off": "Observer-only exploratory condition; disables update_physics during pre-vol observer assimilation and is expected to change the operating point. Kept separate from post-only controls.",
            "obs_difference": "Δobs_total is the complete paired model output difference, so any artifact/AR cancellation is included; component readouts are separately summarized when present.",
            "kernel_metrics": "Legacy evaluator scores use the window, not the observation mask, for kernel aggregation. Trial-level evoked hop1 R2 uses the observation mask. Kernel latency is in seconds at 0.5 s/frame.",
            "voltage_current_alignment": "delta_v_start_mV is measured before V-to-z attenuation; alignment with effective current is directional, not physical work.",
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {out_path} ({result['status']})", flush=True)
    if result["status"] != "complete":
        raise SystemExit(f"diagnostic invariants failed: {invariants.as_dict()}")


if __name__ == "__main__":
    main()
