"""Time-resolved stimulus-pair response kernel metrics K_ij(t)."""

import hashlib
import json
from typing import Dict, List, Tuple
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _safe_pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a_f = np.asarray(a, dtype=np.float64).ravel()
    b_f = np.asarray(b, dtype=np.float64).ravel()
    if a_f.size < 2 or b_f.size < 2:
        return 0.0
    da = a_f - a_f.mean()
    db = b_f - b_f.mean()
    denom = float(np.sqrt(np.sum(da * da) * np.sum(db * db)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(da * db) / denom)


def _trapz(y: np.ndarray, dx: float) -> float:
    if y.size < 2:
        return float(y.sum() * dx)
    return float(0.5 * dx * np.sum(y[:-1] + y[1:]))


def compute_pair_kernel_metrics(
    yt_ev: np.ndarray,
    yp_ev: np.ndarray,
    stim_target: np.ndarray,
    neu_sel: np.ndarray,
    valid_ev: np.ndarray,
    t0: int,
    t_ev_end: int,
    dt_obs: float = 0.5,
    min_trials: int = 3,
    min_common_steps: int = 4,
    strong_thresh: float = 0.08,
    prefix: str = "kernel_hop1",
    require_full_window: bool = False,
) -> Dict[str, float]:
    """Evaluate trial-averaged time-resolved response kernels K_ij(t).

    For each stimulus signature i observed across >= min_trials trials and each
    selected target neuron j observed in >= min_trials trials within [t0:t_ev_end],
    builds K_ij^true(t) and K_ij^pred(t) over valid time steps and evaluates
    curve correlation/RMSE/R2, AUC, peak amplitude/sign, peak latency, and
    spectral power correlation.

    With require_full_window, omit pairs without support at every frame so
    latency, AUC and spectra use the same physical time grid for every pair.
    """
    n_trials = yt_ev.shape[0]
    t0 = int(t0)
    t_ev_end = int(t_ev_end)
    if t_ev_end <= t0:
        return {}

    stim_groups: Dict[Tuple[int, ...], List[int]] = {}
    for b in range(n_trials):
        sig = tuple(np.flatnonzero(stim_target[b]).tolist())
        if sig:
            stim_groups.setdefault(sig, []).append(b)

    true_curves: List[np.ndarray] = []
    pred_curves: List[np.ndarray] = []
    pair_curve_rs: List[float] = []
    aucs_t: List[float] = []
    aucs_p: List[float] = []
    peaks_t: List[float] = []
    peaks_p: List[float] = []
    lat_t: List[float] = []
    lat_p: List[float] = []
    fft_t: List[np.ndarray] = []
    fft_p: List[np.ndarray] = []

    for grp_idx in stim_groups.values():
        if len(grp_idx) < int(min_trials):
            continue
        m_grp = valid_ev[grp_idx, t0:t_ev_end, :] & neu_sel[grp_idx, None, :]
        obs_trials = m_grp.any(axis=1).sum(axis=0)
        keep_cols = np.flatnonzero(obs_trials >= int(min_trials))
        if keep_cols.size == 0:
            continue

        yt_sub = yt_ev[grp_idx, t0:t_ev_end, :][:, :, keep_cols]
        yp_sub = yp_ev[grp_idx, t0:t_ev_end, :][:, :, keep_cols]
        m_sub = m_grp[:, :, keep_cols]
        cnt_t = m_sub.sum(axis=0)  # (T_ev, K)

        for k_idx in range(keep_cols.size):
            step_ok = cnt_t[:, k_idx] >= 1
            if require_full_window and not step_ok.all():
                continue
            if int(step_ok.sum()) < int(min_common_steps):
                continue
            denom = np.maximum(cnt_t[step_ok, k_idx], 1).astype(np.float64)
            k_true = (yt_sub[:, step_ok, k_idx] * m_sub[:, step_ok, k_idx]).sum(axis=0) / denom
            k_pred = (yp_sub[:, step_ok, k_idx] * m_sub[:, step_ok, k_idx]).sum(axis=0) / denom

            true_curves.append(k_true)
            pred_curves.append(k_pred)
            if np.std(k_true) > 1e-12 and np.std(k_pred) > 1e-12:
                pair_curve_rs.append(_safe_pearson_r(k_true, k_pred))

            aucs_t.append(_trapz(k_true, float(dt_obs)))
            aucs_p.append(_trapz(k_pred, float(dt_obs)))

            pk_idx_t = int(np.argmax(np.abs(k_true)))
            pk_idx_p = int(np.argmax(np.abs(k_pred)))
            pk_t = float(k_true[pk_idx_t])
            pk_p = float(k_pred[pk_idx_p])
            peaks_t.append(pk_t)
            peaks_p.append(pk_p)

            if abs(pk_t) > float(strong_thresh):
                lat_t.append(float(pk_idx_t) * float(dt_obs))
                lat_p.append(float(pk_idx_p) * float(dt_obs))

            if k_true.size >= 4:
                spec_t = np.abs(np.fft.rfft(k_true - k_true.mean()))[1:]
                spec_p = np.abs(np.fft.rfft(k_pred - k_pred.mean()))[1:]
                if spec_t.size >= 1:
                    fft_t.append(spec_t)
                    fft_p.append(spec_p)

    if not true_curves:
        return {}

    cat_t = np.concatenate(true_curves)
    cat_p = np.concatenate(pred_curves)
    pk_t_arr = np.asarray(peaks_t, dtype=np.float64)
    pk_p_arr = np.asarray(peaks_p, dtype=np.float64)
    auc_t_arr = np.asarray(aucs_t, dtype=np.float64)
    auc_p_arr = np.asarray(aucs_p, dtype=np.float64)

    out: Dict[str, float] = {
        f"{prefix}_n_pairs": int(len(true_curves)),
        f"{prefix}_n_points": int(cat_t.size),
        f"{prefix}_r": _safe_pearson_r(cat_t, cat_p),
        f"{prefix}_r2": float(r2_score(cat_t, cat_p)) if cat_t.size >= 2 else float("nan"),
        f"{prefix}_rmse": float(np.sqrt(mean_squared_error(cat_t, cat_p))),
        f"{prefix}_pair_curve_r_mean": float(np.mean(pair_curve_rs)) if pair_curve_rs else 0.0,
        f"{prefix}_auc_r": _safe_pearson_r(auc_t_arr, auc_p_arr),
        f"{prefix}_auc_mae": float(mean_absolute_error(auc_t_arr, auc_p_arr)),
        f"{prefix}_peak_amp_r": _safe_pearson_r(pk_t_arr, pk_p_arr),
        f"{prefix}_peak_amp_mae": float(mean_absolute_error(pk_t_arr, pk_p_arr)),
    }
    pt_std = float(np.std(pk_t_arr))
    out[f"{prefix}_amp_ratio"] = float(np.std(pk_p_arr) / pt_std) if pt_std > 1e-12 else 0.0

    strong = np.abs(pk_t_arr) > float(strong_thresh)
    if np.any(strong):
        out[f"{prefix}_sign_acc"] = float(np.mean(np.sign(pk_t_arr[strong]) == np.sign(pk_p_arr[strong])))
    if lat_t:
        if require_full_window:
            out[f"{prefix}_n_latency_pairs"] = len(lat_t)
        lat_t_arr = np.asarray(lat_t, dtype=np.float64)
        lat_p_arr = np.asarray(lat_p, dtype=np.float64)
        out[f"{prefix}_peak_latency_mae_s"] = float(mean_absolute_error(lat_t_arr, lat_p_arr))
        out[f"{prefix}_peak_latency_r"] = _safe_pearson_r(lat_t_arr, lat_p_arr)
    if fft_t:
        fft_t_arr = np.concatenate(fft_t)
        fft_p_arr = np.concatenate(fft_p)
        out[f"{prefix}_fft_r"] = _safe_pearson_r(fft_t_arr, fft_p_arr)
    return out


def compute_matched_kernel_difference(
    wt_true: np.ndarray,
    wt_pred: np.ndarray,
    wt_mask: np.ndarray,
    wt_stim: np.ndarray,
    mut_true: np.ndarray,
    mut_pred: np.ndarray,
    mut_mask: np.ndarray,
    mut_stim: np.ndarray,
    adjacency: np.ndarray,
    np_adjacency: np.ndarray = None,
    ma_adjacency: np.ndarray = None,
    pre_vols: int = 10,
    evoked_window_vols: int = 16,
    dt_obs: float = 0.5,
    min_trials: int = 2,
    min_common_steps: int = 4,
    require_full_window: bool = False,
) -> Dict[str, Dict[str, object]]:
    """Compute matched pair-level kernel contrasts, Delta K_ij(t) = K_WT(t) - K_mut(t).

    Matches identical (stim_signature, response_neuron) pairs present in both cohorts
    and stratifies across all_downstream, wired_hop1, np_exclusive, ma_exclusive, and
    np_ma_overlap. ``require_full_window=True`` is a strict path: each matched pair
    must have observed pre-baseline support and observation at every evoked frame.
    """
    if require_full_window:
        return _compute_matched_kernel_difference_full_window(
            wt_true, wt_pred, wt_mask, wt_stim,
            mut_true, mut_pred, mut_mask, mut_stim,
            adjacency=adjacency,
            np_adjacency=np_adjacency,
            ma_adjacency=ma_adjacency,
            pre_vols=pre_vols,
            evoked_window_vols=evoked_window_vols,
            dt_obs=dt_obs,
            min_trials=min_trials,
            min_common_steps=min_common_steps,
        )
    t0 = int(pre_vols)
    t_end = min(int(wt_true.shape[1]), int(mut_true.shape[1]), t0 + int(evoked_window_vols))
    if t_end <= t0:
        return {}

    def _evoked_true(y_arr: np.ndarray, m_arr: np.ndarray) -> np.ndarray:
        w = m_arr[:, :t0, :].astype(np.float64)
        denom = np.maximum(w.sum(axis=1), 1.0)
        base = (y_arr[:, :t0, :] * w).sum(axis=1) / denom
        return np.asarray(y_arr, dtype=np.float64) - base[:, None, :]

    def _group_kernels(yt_ev, yp_ev, m_arr, st_arr):
        st_tgt = np.abs(st_arr).sum(axis=1) > 0
        groups: Dict[Tuple[int, ...], List[int]] = {}
        for b in range(st_arr.shape[0]):
            sig = tuple(np.flatnonzero(st_tgt[b]).tolist())
            if sig:
                groups.setdefault(sig, []).append(b)
        out: Dict[Tuple[Tuple[int, ...], int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        n_neu = st_arr.shape[2]
        for sig, idxs in groups.items():
            if len(idxs) < int(min_trials):
                continue
            m_g = m_arr[idxs, t0:t_end, :].astype(bool)
            cnt_n = m_g.any(axis=1).sum(axis=0)
            for j in np.flatnonzero(cnt_n >= int(min_trials)).tolist():
                if j in sig:
                    continue
                mj = m_g[:, :, j]
                cnt_t = mj.sum(axis=0)
                ok = cnt_t >= 1
                if int(ok.sum()) < int(min_common_steps):
                    continue
                den = np.maximum(cnt_t, 1).astype(np.float64)
                kt = (yt_ev[idxs, t0:t_end, j] * mj).sum(axis=0) / den
                kp = (yp_ev[idxs, t0:t_end, j] * mj).sum(axis=0) / den
                out[(sig, int(j))] = (kt, kp, ok)
        return out

    wt_yt_ev = _evoked_true(wt_true, wt_mask)
    mut_yt_ev = _evoked_true(mut_true, mut_mask)
    wt_k = _group_kernels(wt_yt_ev, np.asarray(wt_pred, dtype=np.float64), wt_mask, wt_stim)
    mut_k = _group_kernels(mut_yt_ev, np.asarray(mut_pred, dtype=np.float64), mut_mask, mut_stim)

    matched_keys = sorted(set(wt_k.keys()) & set(mut_k.keys()))
    if not matched_keys:
        return {}

    n_neurons = wt_true.shape[2]
    adj_b = np.asarray(adjacency, dtype=bool)
    np_b = np.asarray(np_adjacency, dtype=bool) if np_adjacency is not None else np.zeros((n_neurons, n_neurons), dtype=bool)
    ma_b = np.asarray(ma_adjacency, dtype=bool) if ma_adjacency is not None else np.zeros((n_neurons, n_neurons), dtype=bool)

    strata_pairs: Dict[str, List[Tuple[Tuple[int, ...], int]]] = {
        "all_downstream": [],
        "wired_hop1": [],
        "np_exclusive": [],
        "ma_exclusive": [],
        "np_ma_overlap": [],
    }
    for key in matched_keys:
        sig, j = key
        sig_idx = list(sig)
        is_w1 = bool(adj_b[sig_idx, j].any())
        is_np = bool(np_b[sig_idx, j].any())
        is_ma = bool(ma_b[sig_idx, j].any())
        strata_pairs["all_downstream"].append(key)
        if is_w1:
            strata_pairs["wired_hop1"].append(key)
        if is_np and not is_ma and not is_w1:
            strata_pairs["np_exclusive"].append(key)
        elif is_ma and not is_np and not is_w1:
            strata_pairs["ma_exclusive"].append(key)
        elif is_np and is_ma and not is_w1:
            strata_pairs["np_ma_overlap"].append(key)

    res: Dict[str, Dict[str, float]] = {}
    for s_name, keys in strata_pairs.items():
        if not keys:
            continue
        dk_t_list, dk_p_list = [], []
        wt_auc_t, mut_auc_t, d_auc_t, d_auc_p = [], [], [], []
        for key in keys:
            kt_w, kp_w, ok_w = wt_k[key]
            kt_m, kp_m, ok_m = mut_k[key]
            ok = ok_w & ok_m
            if int(ok.sum()) < int(min_common_steps):
                continue
            dkt = kt_w[ok] - kt_m[ok]
            dkp = kp_w[ok] - kp_m[ok]
            dk_t_list.append(dkt)
            dk_p_list.append(dkp)
            aw_t = _trapz(kt_w[ok], float(dt_obs))
            am_t = _trapz(kt_m[ok], float(dt_obs))
            aw_p = _trapz(kp_w[ok], float(dt_obs))
            am_p = _trapz(kp_m[ok], float(dt_obs))
            wt_auc_t.append(aw_t)
            mut_auc_t.append(am_t)
            d_auc_t.append(aw_t - am_t)
            d_auc_p.append(aw_p - am_p)
        if not dk_t_list:
            continue
        cat_t = np.concatenate(dk_t_list)
        cat_p = np.concatenate(dk_p_list)
        res[s_name] = {
            "n_matched_pairs": int(len(dk_t_list)),
            "n_points": int(cat_t.size),
            "delta_k_r": _safe_pearson_r(cat_t, cat_p),
            "delta_k_rmse": float(np.sqrt(mean_squared_error(cat_t, cat_p))),
            "wt_auc_true_mean": float(np.mean(wt_auc_t)),
            "mut_auc_true_mean": float(np.mean(mut_auc_t)),
            "delta_auc_true_mean": float(np.mean(d_auc_t)),
            "delta_auc_pred_mean": float(np.mean(d_auc_p)),
            "delta_auc_r": _safe_pearson_r(np.asarray(d_auc_t), np.asarray(d_auc_p)),
        }
    return res
def _pearson_or_none(a: np.ndarray, b: np.ndarray) -> object:
    """Return a correlation only when both vectors provide supported variation."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 2 or b.size < 2:
        return None
    da = a - a.mean()
    db = b - b.mean()
    denom = float(np.sqrt(np.sum(da * da) * np.sum(db * db)))
    if denom <= 1e-12:
        return None
    return float(np.sum(da * db) / denom)


def _r2_or_none(observed: np.ndarray, predicted: np.ndarray) -> object:
    observed = np.asarray(observed, dtype=np.float64).ravel()
    predicted = np.asarray(predicted, dtype=np.float64).ravel()
    if observed.size < 2:
        return None
    ss_tot = float(np.sum((observed - observed.mean()) ** 2))
    if ss_tot <= 1e-12:
        return None
    return float(1.0 - np.sum((observed - predicted) ** 2) / ss_tot)


def _compute_matched_kernel_difference_full_window(
    wt_true: np.ndarray,
    wt_pred: np.ndarray,
    wt_mask: np.ndarray,
    wt_stim: np.ndarray,
    mut_true: np.ndarray,
    mut_pred: np.ndarray,
    mut_mask: np.ndarray,
    mut_stim: np.ndarray,
    adjacency: np.ndarray,
    np_adjacency: np.ndarray,
    ma_adjacency: np.ndarray,
    pre_vols: int,
    evoked_window_vols: int,
    dt_obs: float,
    min_trials: int,
    min_common_steps: int,
) -> Dict[str, Dict[str, object]]:
    """Strict matched contrasts on one complete, observed frame grid."""
    wt_true = np.asarray(wt_true, dtype=np.float64)
    wt_pred = np.asarray(wt_pred, dtype=np.float64)
    wt_mask = np.asarray(wt_mask, dtype=bool)
    wt_stim = np.asarray(wt_stim)
    mut_true = np.asarray(mut_true, dtype=np.float64)
    mut_pred = np.asarray(mut_pred, dtype=np.float64)
    mut_mask = np.asarray(mut_mask, dtype=bool)
    mut_stim = np.asarray(mut_stim)
    arrays = (
        (wt_true, wt_pred, wt_mask, wt_stim),
        (mut_true, mut_pred, mut_mask, mut_stim),
    )
    for y_true, y_pred, mask, stim in arrays:
        if y_true.ndim != 3 or y_pred.shape != y_true.shape or mask.shape != y_true.shape:
            raise ValueError("strict matched-kernel inputs require aligned (trials, frames, neurons) arrays")
        if stim.shape != y_true.shape:
            raise ValueError("strict matched-kernel stimulus shape must match response arrays")
        if np.any(~np.isfinite(y_true[mask])) or np.any(~np.isfinite(y_pred[mask])):
            raise ValueError("strict matched-kernel observed entries must be finite")
    if wt_true.shape[2] != mut_true.shape[2]:
        raise ValueError("strict matched-kernel cohorts have different neuron counts")
    t0 = int(pre_vols)
    n_frames = int(evoked_window_vols)
    t_end = t0 + n_frames
    strata_names = (
        "all_downstream",
        "wired_hop1",
        "np_exclusive",
        "ma_exclusive",
        "np_ma_overlap",
    )

    def _empty_support() -> Dict[str, object]:
        return {
            "n_matched_pairs": 0,
            "n_points": 0,
            "matched_pair_keys": [],
            "matched_pair_keys_sha256": hashlib.sha256(b"[]").hexdigest(),
            "paired_effects": [],
            "matched_pair_support_sha256": hashlib.sha256(b"[]").hexdigest(),
            "wt_n_trials_min": None,
            "mut_n_trials_min": None,
            "delta_k_r": None,
            "delta_k_r2": None,
            "delta_k_rmse": None,
            "wt_auc_true_mean": None,
            "mut_auc_true_mean": None,
            "delta_auc_true_mean": None,
            "delta_auc_pred_mean": None,
            "delta_auc_r": None,
            "delta_auc_mae": None,
        }

    res = {name: _empty_support() for name in strata_names}
    if (
        t0 <= 0
        or n_frames < int(min_common_steps)
        or wt_true.shape[1] < t_end
        or mut_true.shape[1] < t_end
    ):
        return res

    def _cohort_kernels(y_true, y_pred, mask, stim):
        pre_mask = mask[:, :t0, :]
        pre_count = pre_mask.sum(axis=1)
        pre_sum = np.where(pre_mask, y_true[:, :t0, :], 0.0).sum(axis=1)
        baseline = np.divide(
            pre_sum,
            pre_count,
            out=np.zeros_like(pre_sum, dtype=np.float64),
            where=pre_count > 0,
        )
        y_ev = y_true - baseline[:, None, :]
        stim_target = np.abs(stim).sum(axis=1) > 0
        groups: Dict[Tuple[int, ...], List[int]] = {}
        for trial in range(stim.shape[0]):
            signature = tuple(np.flatnonzero(stim_target[trial]).tolist())
            if signature:
                groups.setdefault(signature, []).append(trial)

        kernels: Dict[
            Tuple[Tuple[int, ...], int],
            Tuple[np.ndarray, np.ndarray, int, np.ndarray],
        ] = {}
        for signature, trial_indices in groups.items():
            if len(trial_indices) < int(min_trials):
                continue
            mask_group = mask[trial_indices, t0:t_end, :]
            for neuron in range(y_true.shape[2]):
                if neuron in signature:
                    continue
                baseline_ok = pre_count[trial_indices, neuron] > 0
                valid_trials = mask_group[:, :, neuron].any(axis=1) & baseline_ok
                if int(valid_trials.sum()) < int(min_trials):
                    continue
                response_mask = mask_group[:, :, neuron] & baseline_ok[:, None]
                frame_counts = response_mask.sum(axis=0)
                if frame_counts.size != n_frames or np.any(frame_counts == 0):
                    continue
                response_trials = int(valid_trials.sum())
                true_values = y_ev[trial_indices, t0:t_end, neuron]
                pred_values = y_pred[trial_indices, t0:t_end, neuron]
                counts = frame_counts.astype(np.float64)
                kernel_true = np.where(response_mask, true_values, 0.0).sum(axis=0) / counts
                kernel_pred = np.where(response_mask, pred_values, 0.0).sum(axis=0) / counts
                kernels[(signature, int(neuron))] = (
                    kernel_true,
                    kernel_pred,
                    response_trials,
                    frame_counts.astype(np.int64),
                )
        return kernels

    wt_kernels = _cohort_kernels(wt_true, wt_pred, wt_mask, wt_stim)
    mut_kernels = _cohort_kernels(mut_true, mut_pred, mut_mask, mut_stim)
    matched_keys = sorted(set(wt_kernels) & set(mut_kernels))
    n_neurons = wt_true.shape[2]
    adj = np.asarray(adjacency, dtype=bool)
    np_adj = (
        np.asarray(np_adjacency, dtype=bool)
        if np_adjacency is not None
        else np.zeros((n_neurons, n_neurons), dtype=bool)
    )
    ma_adj = (
        np.asarray(ma_adjacency, dtype=bool)
        if ma_adjacency is not None
        else np.zeros((n_neurons, n_neurons), dtype=bool)
    )
    if adj.shape != (n_neurons, n_neurons) or np_adj.shape != adj.shape or ma_adj.shape != adj.shape:
        raise ValueError("strict matched-kernel adjacency shapes must match the neuron count")

    strata: Dict[str, List[Tuple[Tuple[int, ...], int]]] = {
        name: [] for name in strata_names
    }
    for key in matched_keys:
        signature, neuron = key
        sig_idx = list(signature)
        is_wired = bool(adj[sig_idx, neuron].any())
        is_np = bool(np_adj[sig_idx, neuron].any())
        is_ma = bool(ma_adj[sig_idx, neuron].any())
        strata["all_downstream"].append(key)
        if is_wired:
            strata["wired_hop1"].append(key)
        if is_np and not is_ma and not is_wired:
            strata["np_exclusive"].append(key)
        elif is_ma and not is_np and not is_wired:
            strata["ma_exclusive"].append(key)
        elif is_np and is_ma and not is_wired:
            strata["np_ma_overlap"].append(key)

    for name, keys in strata.items():
        observed_curves: List[np.ndarray] = []
        predicted_curves: List[np.ndarray] = []
        wt_aucs: List[float] = []
        mut_aucs: List[float] = []
        true_delta_aucs: List[float] = []
        pred_delta_aucs: List[float] = []
        support: List[Dict[str, object]] = []
        wt_counts: List[int] = []
        mut_counts: List[int] = []
        for key in keys:
            wt_true_kernel, wt_pred_kernel, wt_n, wt_frame_counts = wt_kernels[key]
            mut_true_kernel, mut_pred_kernel, mut_n, mut_frame_counts = mut_kernels[key]
            delta_true = wt_true_kernel - mut_true_kernel
            delta_pred = wt_pred_kernel - mut_pred_kernel
            observed_curves.append(delta_true)
            predicted_curves.append(delta_pred)
            wt_auc_true = _trapz(wt_true_kernel, float(dt_obs))
            mut_auc_true = _trapz(mut_true_kernel, float(dt_obs))
            wt_auc_pred = _trapz(wt_pred_kernel, float(dt_obs))
            mut_auc_pred = _trapz(mut_pred_kernel, float(dt_obs))
            wt_aucs.append(wt_auc_true)
            mut_aucs.append(mut_auc_true)
            true_delta_aucs.append(wt_auc_true - mut_auc_true)
            pred_delta_aucs.append(wt_auc_pred - mut_auc_pred)
            wt_counts.append(wt_n)
            mut_counts.append(mut_n)
            support.append({
                "stim_signature": list(key[0]),
                "response_neuron": int(key[1]),
                "wt_n_trials": int(wt_n),
                "mut_n_trials": int(mut_n),
                "wt_frame_trial_counts": wt_frame_counts.astype(int).tolist(),
                "mut_frame_trial_counts": mut_frame_counts.astype(int).tolist(),
                "delta_k_true_mean": float(np.mean(delta_true)),
                "delta_k_pred_mean": float(np.mean(delta_pred)),
                "delta_auc_true": float(wt_auc_true - mut_auc_true),
                "delta_auc_pred": float(wt_auc_pred - mut_auc_pred),
                "n_frames": int(n_frames),
            })
        if not observed_curves:
            continue
        cat_true = np.concatenate(observed_curves)
        cat_pred = np.concatenate(predicted_curves)
        pair_keys = [
            {"stim_signature": item["stim_signature"], "response_neuron": item["response_neuron"]}
            for item in support
        ]
        keys_bytes = json.dumps(
            pair_keys, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        support_bytes = json.dumps(
            support, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        out = res[name]
        out.update({
            "n_matched_pairs": int(len(observed_curves)),
            "n_points": int(cat_true.size),
            "matched_pair_keys": pair_keys,
            "matched_pair_keys_sha256": hashlib.sha256(keys_bytes).hexdigest(),
            "paired_effects": support,
            "matched_pair_support_sha256": hashlib.sha256(support_bytes).hexdigest(),
            "wt_n_trials_min": int(min(wt_counts)),
            "mut_n_trials_min": int(min(mut_counts)),
            "delta_k_r": _pearson_or_none(cat_true, cat_pred),
            "delta_k_r2": _r2_or_none(cat_true, cat_pred),
            "delta_k_rmse": float(np.sqrt(np.mean((cat_true - cat_pred) ** 2))),
            "wt_auc_true_mean": float(np.mean(wt_aucs)),
            "mut_auc_true_mean": float(np.mean(mut_aucs)),
            "delta_auc_true_mean": float(np.mean(true_delta_aucs)),
            "delta_auc_pred_mean": float(np.mean(pred_delta_aucs)),
            "delta_auc_r": _pearson_or_none(
                np.asarray(true_delta_aucs), np.asarray(pred_delta_aucs)
            ),
            "delta_auc_mae": float(np.mean(np.abs(
                np.asarray(true_delta_aucs) - np.asarray(pred_delta_aucs)
            ))),
        })
    return res

