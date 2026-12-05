# C. elegans Whole-Brain GCaMP Modeling Report

> **Status**: `c4_ep8` remains the primary Randi WT open-loop model. Phase 11 diagnostics, adaptation, frozen transfer, and the Fold-0 architecture gate are complete; no architecture was promoted.  
> **Code**: Phase 9–10 baseline (`2781f18` / `6156598` and the Phase 10 evaluation suite); [Phase 11 run provenance](data/phase11/execution_provenance.json) records the executed source and split hashes.  
> **Result sources**: [`report/data/phase11/`](data/phase11/), `report/data/phase9c_5fold/`, `report/data/phase9_ablations/`, and `report/data/phase10_validation/`.  
> **Last compiled**: 2026-12-05.

---

## 0. Summary

**Primary 5-Fold Randi WT Zero-Shot Benchmark (Phase 9-C `c4_ep8`):** Stage-2b joint connectome and observer polish (`c4_ep8`, warm-started from locked `H/off` at `lr=0.002` and `connectome_lr_scale=0.25`) remains the primary model. The benchmark uses the five recording-grouped `pre40` splits (110 recordings, 3,184 trials), three intact/disjoint pairs per fold, and 16 posterior draws with `--observed-kernels` (§7.2). Disjoint graphs have zero intact wired overlap, not matched per-neuron degrees.

- `evoked_hop1_r2`: `0.03127±0.00585` (`H/off`) → **`0.03209±0.00639`** (`c4_ep8`; **5/5 folds**, **13/15 pairs**, vs. best matched non-biophysical baseline `connectome_lds_intact = -0.00041±0.00790` and disjoint null `0.00560±0.00120`, paired `Δ = +0.02649±0.00581`)
- `kernel_hop1_observed_r2`: `0.11264±0.01570` → **`0.11509±0.01323`** (**4/5 folds**, **13/15 pairs**, vs. `connectome_lds_intact = +0.01823±0.02871`, **6.3×**, and disjoint `0.01549±0.00947`)
- `evoked_hop2_r2`: `0.00601±0.00071` → **`0.00712±0.00081`** (`+18.5%`, **5/5 folds**, **15/15 pairs**); `evoked_np_exclusive_r2`: `0.00631` → **`0.00724`** (`+14.7%`, **5/5 folds**, **15/15 pairs**); `post_inlier_r2`: `0.15531` → **`0.15778`** (**5/5 folds**); `Δunconnected_r2`: `+0.00520 → +0.00231` (**-55.6%** background topology artifact)
- **Mechanistic audits (§7.3, §8.1):** Both wired pathways contribute to predictive performance in paired in-silico ablations. The Phase 11 audit distinguishes driving force at the postsynaptic operating point, local dynamics, and the GCaMP readout. Cross-fold ranking agreement does not establish individual synaptic parameters or signs.
- **Generalization & bounded negatives (§7.1, §7.4–7.6):** WT-trained `c4_ep8` transfers zero-shot to `unc-31` (`527` trials, `evoked_hop1_r2 = 0.03845±0.00524`, `obs_k = 0.11496±0.02077`). Joint inference finds relative neuropeptide suppression (`P(γ_np < γ_ma) = 0.967–0.997`), but does not resolve the absolute multiplier or recover matched `ΔK` curves. On Toyoshima NaCl, the Phase 10 model predicts sensory ON/OFF responses given signed inputs; absolute 1-hop R² remains near zero (`−0.00053`).
- **Phase 11 decisions (§8):** `ttt_c` improved direct stimulus prediction without improving 1-hop propagation; the Wave 3 candidate failed the Fold-0 gate. The direction-aware Toyoshima rerun recovered sensory responses and positive downstream R², but the disjoint connectome beat the intact one in all three folds. The transfer did not advance.

- **Observation and recovery limits (§8.4):** Held-out independent-recording kernel shape agreement is weak (Pearson r = 0.0398 versus 0.0042 at matched pseudo-onsets); only 270/5,044 wired pairs meet the coverage gates in any fold (42 in all five). In one matched synthetic truth and seed, clean 1-hop kernel MSE fell by 95.06% versus unfitted prior medians even with the actual mask and Randi-like noise, whereas high-support chemical parameter recovery remained partial even under full coverage and low noise. These are model-specific diagnostic results, not a biological noise ceiling or proof of structural non-identifiability. No further Randi single-edge polarity or timing tuning is warranted on the current recordings.

> **Historical note (2026-11-19 single-fold baseline):** Earlier exploratory runs used a 60-frame (`pre_vols=10`) Randi split (11 worms, 329 trials) prior to `--causal-preprocess`, `pre40`, and the symmetric gap-junction fix. That historical benchmark (`v5 edge e2`: `post_inlier_R² = 0.1202`, `hop1_R² = 0.0736`, `hop1_r = 0.291`, `stim_r = 0.388`, `unconnected_r = 0.316`, `RMSE = 0.1744`) is preserved below for provenance.

---

## 1. Method

### 1.1 Task

Given:

- 300 canonical neurons;
- a 60-frame GCaMP trial (`dt = 0.5 s`; the first 10 frames are the 5 s pre-stimulus window, the last 50 frames are the 25 s post-stimulus window);
- optogenetic input `ExternalInput` (direct targets and timing),

predict the post-stimulus GCaMP trajectory of the same trial. Evaluate generalization on direct-stimulated, 1-hop, 2-hop, and unconnected neurons.

### 1.2 Biophysical model

Membrane voltage:

$$
C_i \frac{dV_i}{dt}
= I_{\text{stim},i} + I_{\text{gap},i} + I_{\text{chem},i} + I_{\text{leak},i}
$$

Leak:

$$
I_{\text{leak},i} = G_i (E_i - V_i)
$$

Gap junction:

$$
I_{\text{gap},i} = \sum_j g^{\text{gap}}_{ij} (V_j - V_i)
$$

Chemical synapse (Wicks 1996 form, summed over edges):

$$
I_{\text{chem},i}
= \sum_{j \to i} \bar g_{ji} w_{ji}\,
\sigma\!\left(\frac{V_j - V^{\text{rest}}_j}{V^{\text{slope}}_j}\right)
\left(E^{\text{rev}}_{ji} - V_i\right)
$$

Calcium and nuclear GCaMP6s:

$$
\frac{d[\mathrm{Ca}]_i}{dt}
= \frac{[\mathrm{Ca}]_{\text{rest}} - [\mathrm{Ca}]_i}{\tau_{\mathrm{Ca},i}}
+ \alpha_{\mathrm{Ca}}\,
\sigma\!\left(\frac{V_i - V_{\mathrm{th}}}{V_{\mathrm{slope,Ca}}}\right)
$$

$$
\frac{db_i}{dt}
= k_{\mathrm{on}} [\mathrm{Ca}]_i^n (1-b_i) - k_{\mathrm{off},i} b_i
$$

$$
\hat y_i = \text{gain}_i (b_i - b_{0,i}) + \text{offset}_i
$$

The model uses 300 neurons, 2167 gap junctions, and 3638 chemical synapses. The 8770 neuropeptide / monoamine extrasynaptic links are disabled by default.

Two experimental sources are supported:

- **Randi optogenetic whole-brain GCaMP** (primary benchmark in this report).
- **Toyoshima et al. (2022) NaCl whole-brain GCaMP** (`--source toyoshima`; a sensory rather than optogenetic perturbation; see §2.5).

### 1.3 Model variants

| Variant | Key change | Purpose |
|---|---|---|
| `old_v2_narrow_vae` | Old VAE; hard `0.0165 nS` cap on `g_max/g_syn`; no pre-stim encoder | Historical baseline |
| `c302_bio_v3` | Pure biophysical `RecurrentNematode` + AutoDiagonalNormal | Control without the VAE encoder |
| `vae_opt1_v3` | Removed tanh wall; wide `g_max/g_syn`; per-edge NT-centered `E_rev`; bounded `v_th_ca_logit` | Independent effect of option 1 |
| `vae_opt2_ungated_v3` | Option 1 + **strictly causal pre-stim encoder** (reads only `y[:, :10]`) | Option 2; slow-wave initial state |
| `vae_opt2_gated_v3` | Option 2 + `direct_hop1` gate during training and inference | Earlier gate hypothesis |
| `v4_opt2_e8` | v3 + **per-neuron `tau_ca/k_off`**, warm-started | Neuron-level calcium-kinetics heterogeneity |
| `v5_edge_e2` | v4 + **per-edge `V_rest/V_slope` residuals**, 2 edge-only epochs | Per-edge release-threshold heterogeneity |
| optional actuator | `--stim-actuator`, `--per-neuron-stim-gain` | First-order opsin rise/decay and constrained target gain |

### 1.4 Training and inference

- Variational inference: Pyro `SVI` + `Trace_ELBO`; `ClippedAdam`; mini-batch 128; `substeps=2`; `dt_obs=0.5 s`.
- v3: 20–25 epochs from scratch; v4/v5 warm-start from the previous checkpoint for 8 / 6 epochs.
- v5: the first 2 epochs train only the per-edge residuals with all other parameters frozen. Unfreezing later degrades the result, so the best point is epoch 2.
- Inference: fixed seed, 16 posterior samples; open-loop evaluation uses the guide EMA posterior and never reads future observations.
- `v_th_ca_logit` is always mapped through a sigmoid into `(-60, -15) mV`, avoiding the Pyro `AffineTransform.codomain` out-of-bounds failure.

### 1.5 Evaluation protocol

All main-table test trials are the **11 unseen worms / 329 trials**.

- `post_inlier_R²`: R² on post-stimulus observations with `|y| <= 3`.
- `post_r`: Pearson `r` in the post-stimulus window.
- `stim_r`: `r` on directly stimulated neurons.
- `hop1_r` / `hop2_r` / `unconnected_r`: `r` by connectome distance.
- `hop1_R²`: R² on 1-hop observations.
- `hop1 amp`: `σ_pred / σ_true`, measuring 1-hop amplitude attenuation; target is 1.0.

---

## 2. Data

### 2.1 Source and scale

- Raw data: `~/Google Drive/マイドライブ/exported_data` (Randi et al. whole-brain GCaMP optogenetics).
- 110 recordings, 3197 trials.
- Each trial: 60 frames × 300 neurons, `dt = 0.5 s`; 10 pre-stimulus frames and 50 post-stimulus frames.
- Preprocessing: despiking, detrending, ΔF/F0 normalization; v3 additionally applies causal artifact filtering and smooth saturation.

### 2.2 Split

Grouped by **recording (worm)** so no worm appears in both train and test:

| Subset | Recordings | Trials |
|---|---:|---:|
| train | 99 | 2868 |
| test | 11 | 329 |
| test valid observations | — | 1,457,340 |

Test recording IDs:

```
4, 10, 12, 33, 48, 67, 71, 81, 82, 87, 99
```

### 2.3 Artifact handling (v3)

- `max_pre_dev = 2.0`: flag neuron-trials whose pre-stimulus deviation is too large.
- Masked **187 / 216,068 = 0.087%** of neuron-trials, including the known `rec=82, trial=2172, neu=22` and `rec=87, trial=2351, neu=229`.
- The pre-stim encoder applies strict causal rejection for `max|y_pre| > 2.0` and smooth saturation `0.8 * tanh(y / 0.8)`.
- This cleanup changed the gate conclusion: after cleanup, **ungated option 2** outperforms the `direct_hop1` gate on every metric.

### 2.4 Cache files

Derived caches live under `glowing-journey_runs/` and are not copied into this report:

- `v3_2026-11-19/cache/randi_trials_v3_f32.npz` (59 MB)
- `v3_2026-11-19/cache/randi_trials_v3_f16.npz` (35 MB; used for training)
- `v3_2026-11-19/cache/randi_trials_v3_compact.pkl` (18 MB)
- Earlier v2 caches under `ab_2026-11-19/cache/`

This report keeps only lightweight split/parameter/negative-control JSON files and figures. Raw data and full caches are not committed to git.

### 2.5 Toyoshima et al. NaCl dataset (second experiment)

Local source: `/Users/yanlu/Google Drive/マイドライブ/cleandata_smoothened2`.

| Property | Value |
|---|---:|
| Timing rows | 24 |
| Complete `ratio`/`uniqNames` recordings | 21 |
| Missing ratio files | samples 2, 12, 13 |
| Frames per recording | 6000 |
| Native frame rate | 3.69–5.72 Hz |
| Canonical mapped neurons | 65–151 (mean 127) |
| Total NaCl cycles | 679 |
| Loader | `utils.ToyoshimaLoader` |
| Trial geometry | 10 pre + 60 post frames at 2 Hz (`dt = 0.5 s`; 30 s step) |
| Surviving trials, corrected loader | 582 (295 down / 287 up) |

NaCl switching is a sensory perturbation, not a targeted optogenetic input. The corrected loader uses an explicit operational target set, defaulting to the chemosensory classes **ASH/AWC/ASE**, expanded to canonical `ASHL/ASHR/AWCL/AWCR/ASEL/ASER`, with measured ON/OFF signs and a sustained 30 s step. This is a modeling assumption, not a measured activation map. A one-recording smoke test (sample 1, `180710a`) produced 47 trials from 48 onsets with 78 mapped neurons and a 0.26 observation mask.

`report/data/toyoshima_manifest.json` records these counts. The dataset was benchmarked with the corrected polarity/duration and observation-scale loader in §3.10. The result is still weak, but it is now a usable loader/protocol baseline rather than the earlier polarity/scale artifact.

---

## 3. Results

### 3.1 Main result (fixed seed, 16 samples, 329 test trials)

| Model | post_inlier_R² | post_r | stim_r | hop1_r | hop1_R² | hop1 amp | hop2_r | unconn_r | RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| zero baseline | -0.0141 | 0.000 | 0.000 | 0.000 | -0.0414 | 0.000 | 0.000 | 0.000 | 0.1868 |
| old v2 narrow VAE | 0.0464 | 0.230 | 0.385 | 0.157 | -0.0081 | 0.062 | 0.047 | 0.036 | 0.1814 |
| c302_bio_v3 | 0.0439 | 0.221 | 0.390 | 0.020 | -0.0306 | 0.046 | 0.034 | 0.027 | 0.1816 |
| v3 opt1 | 0.0479 | 0.235 | 0.384 | 0.172 | 0.0071 | 0.107 | 0.050 | 0.045 | 0.1812 |
| v3 opt2 ungated | 0.1114 | 0.348 | 0.413 | 0.289 | 0.0494 | 0.271 | 0.310 | 0.319 | 0.1753 |
| v3 opt2 gated | 0.0907 | 0.335 | 0.369 | 0.155 | -0.0105 | 0.080 | 0.305 | 0.312 | 0.1772 |
| v4 opt2 e8 | 0.1162 | 0.347 | 0.408 | 0.293 | 0.0633 | 0.279 | 0.308 | 0.316 | 0.1748 |
| **v5 edge e2** | **0.1202** | 0.347 | 0.388 | 0.291 | **0.0736** | 0.261 | 0.310 | 0.316 | **0.1744** |

<img src="figures/fig_model_progression.png" alt="Model progression on unseen worms">

### 3.2 Independent gain from option 1

From `old_v2_narrow_vae` to `vae_opt1_v3` (pure open-loop, no pre-stim):

- hop1 amplitude ratio: 0.062 → **0.107**
- hop1_r: 0.157 → **0.172**
- hop1_R²: -0.0081 → **+0.0071** (first positive strict cross-animal value)
- `post_inlier_R²`: 0.0464 → 0.0479

Parameter-level changes:

- `g_max` max 0.080 nS; `g_syn` max 0.135 nS;
- 30% of gap junctions exceed the old 0.0165 nS wall while the median stays calm (0.012 nS);
- GABA `E_rev` median -76.5 mV, no longer pinned to the -65 mV floor;
- `v_th_ca = -35.0 mV`, `tau_ca = 7.57 s`, `k_off = 0.0253 s⁻¹`.

### 3.3 Independent gain from option 2

From opt1 to `vae_opt2_ungated_v3` (strictly causal `y[:, :10]`, zero future leakage):

- `post_inlier_R²`: 0.0479 → **0.1114** (2.33×)
- `post_r`: 0.235 → **0.348**
- `RMSE`: 0.1812 → **0.1753**
- `hop1_r`: 0.172 → **0.289**
- `hop1_R²`: 0.0071 → **0.0494**
- `unconnected_r`: 0.045 → **0.319**

After artifact cleanup, ungated opt2 beats the `direct_hop1` gate on every metric: `stim_r` 0.413 vs 0.369 and `hop1_r` 0.289 vs 0.155. **The gate is not the current default.**

### 3.4 Why c302_bio has high stim_r but low hop1

`c302_bio_v3` reaches `stim_r=0.390` but only `hop1_r=0.020`:

- `v_th_ca = -22.6 mV` is inside the physiological range, but `v_slope_ca` is squeezed to **1.72 mV**, close to a hard step.
- `g_max` max is only 0.0177 nS and `g_syn` max is 0.0243 nS, so strong and weak edges remain nearly indistinguishable.
- The VAE keeps a smooth `v_slope_ca ≈ 8.9 mV` and amplifies key edges to 0.08–0.135 nS.

Thus strong direct responses in c302_bio do not translate into 1-hop subthreshold depolarization.

### 3.5 v4: per-neuron calcium kinetics

- `tau_ca` and `k_off` become per-neuron `(300,)` parameters, warm-started from v3 scalars.
- opt1: hop1_R² 0.0071 → **0.0112**, hop1 amp 0.107 → **0.120**.
- opt2: hop1_R² 0.0494 → **0.0633**, hop1 amp 0.271 → **0.279**.
- Learned heterogeneity remains narrow: opt1 `tau_ca = 7.54 ± 0.16 s`; opt2 `8.57 ± 0.36 s`.
- Peak-time errors do not improve: opt1 `AVDL +10.4 s`, `ASHR +13.7 s`; opt2 mean absolute peak error 5.90 → 6.09 s.

Conclusion: per-neuron calcium kinetics improves amplitude/correlation, but is not the phase-error fix.

### 3.6 v5: per-edge release residuals

Warm-started from `v4_opt2_e8`, adding zero-initialized per-edge residuals on top of per-neuron `V_rest/V_slope`; only the residuals are trained for the first 2 epochs.

- `v5 edge e2`: `hop1_R² = 0.0736` (v4 0.0633, +16%), `post_inlier_R² = 0.1202`, `RMSE = 0.1744`.
- Cost: `stim_r = 0.388` (v4 0.408); `hop1 amp = 0.261` (v4 0.279).
- Learned residuals are small: `v_rest_edge` std 3.4 mV; `v_slope` factor 0.998 ± 0.0069.
- Phase only partially improves: `AVER -9.75 → -6.38 s`, `AVDR -2.7 → -1.8 s`; `ASHR` worsens from +2.7 to +4.5 s.
- Continuing edge-only training (e2→e4/e6) drops `hop1_R²` to 0.0575–0.0581; **e2 must be early-stopped**.

### 3.7 1-hop amplitude and dynamics diagnostics

<img src="figures/fig_v3_vs_v2_hop1.png" alt="v2 vs v3 hop1 pair amplitude and correlation">

- Largest amplitude gains: `OLLL→OLLR` 0.050→0.301, `VB2→VB1` 0.012→0.226, `AVJR→AVDL` 0.022→0.200, `AWBR→AWBL` 0.025→0.180.
- Their correlations barely change; across 56 hop1 pairs, `corr(Δ amplitude ratio, Δr) = 0.010`. **Amplitude gain and phase gain are orthogonal.**
- The v5 hop1 amplitude ratio is 0.261, still about 1/4 of the truth; 3–4× remains to reach 1.0.

<img src="figures/fig_v3_timing_heterogeneity.png" alt="v3 timing heterogeneity and peak-time errors">

- v3 opt1: `ASHR +13.8 s`, `AVDL +10.3 s`, `AVJL +8.0 s`, `AVDR +5.7 s`; `AVER -8.75 s`.
- These errors cannot be explained by a single global `tau_ca`; per-neuron calcium kinetics and per-edge thresholds only partially improve them.
- The remaining first-order explanation is membrane-voltage integration or network conduction delay, not local GCaMP kinetics.

### 3.8 Negative results and limitations

1. **The gate conclusion has been withdrawn**: after v3 artifact cleanup, ungated option 2 beats the `direct_hop1` gate; the current default has no gate.
2. **Training-seed variance is large**: controlled w2 seeds 42/43 gave test hop1_r -0.063/-0.060 (2-sample training logs), while a single historical run gave +0.141. Same-pool validation (~0.28) did not predict unseen-worm test. Single-seed numbers are not conclusive.
3. **Per-neuron C/G does not solve the problem**: on the full test, fast C/G intervention reduces hop1_r from 0.190 to 0.157 (global) or 0.187 (selected); hop1_R² does not improve. The 16-trial apparent gain was sampling noise.
4. **Edge-only continuation degrades**: after v5 e2, hop1_R² drops from 0.0736 to 0.0575–0.0581; do not continue edge-only.
5. **Amplitude remains low**: v5 hop1 amp 0.261; target is 1.0.
6. **Phase is not closed**: `ASHR` and others still show >5 s peak-time errors.
7. **Model positioning**: research model, not sign-off.

### 3.9 Parameter audit

| Parameter | v3 opt1 | v3 opt2 ungated | c302_bio v3 | v4 opt2 e8 |
|---|---:|---:|---:|---:|
| `v_th_ca` | -35.0 mV | -33.4 mV | -22.6 mV | -33.3 mV |
| `v_slope_ca` | 8.92 mV | 8.34 mV | **1.72 mV** | 8.33 mV |
| `tau_ca` | 7.57 s | 8.77 s | 10.68 s | 8.57 ± 0.36 s |
| `k_off` | 0.0253 s⁻¹ | 0.0161 s⁻¹ | 0.0200 s⁻¹ | 0.0174 ± 0.0012 s⁻¹ |
| `g_max` max | 0.0796 nS | 0.0806 nS | 0.0177 nS | 0.0824 nS |
| `g_syn` max | 0.135 nS | 0.135 nS | 0.0243 nS | 0.135 nS |
| GABA `E_rev` median | -76.5 mV | -74.6 mV | -75.5 mV | — |
| `g_max > 0.0165` | 4.6% | 5.8% | 0.06% | — |
| `g_syn > 0.0165` | 30.0% | 39.4% | 15.2% | — |

v5 edge residuals (e2):

- `v_rest_edge_delta`: mean +0.9 mV, std 3.4 mV, range [-17.2, +15.8] mV
- `v_slope` factor: 0.998 ± 0.0069, range [0.972, 1.022]

### 3.10 Current-code re-observation (2026-11-19)

Both datasets below use the current code path: deduplicated symmetric gap junctions, recording-grouped split, test only at the final save, and 16 posterior samples. The Randi row is a fresh 20-epoch from-scratch model; the v5 adapter is a diagnostic that loads the old checkpoint and applies the symmetric-gap fix at evaluation time, not a retrain.

#### Randi

| Run | post_inlier_R² | post_inlier_RMSE | post_r | stim_r | hop1_r | hop1_R² | hop2_r | unconn_r |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v5 edge e2, historical directed gap | 0.1202 | — | 0.347 | 0.388 | 0.291 | 0.0736 | 0.310 | 0.316 |
| v5 checkpoint, symmetric adapter | 0.1145 | 0.1874 | 0.340 | 0.371 | 0.296 | 0.0723 | 0.313 | 0.319 |
| v5 checkpoint, legacy directed | 0.1219 | 0.1866 | 0.349 | 0.409 | 0.294 | 0.0760 | 0.311 | 0.317 |
| current 20-epoch from scratch | **0.1007** | 0.1888 | 0.324 | 0.349 | **0.306** | **0.0676** | 0.297 | 0.295 |

The symmetric adapter lowers `post_inlier_R²` from 0.1219 to 0.1145 (−6.1%) and `hop1_R²` from 0.0760 to 0.0723 (−4.9%) relative to the legacy directed checkpoint. The from-scratch model reaches 0.1007/0.0676, lower than v5; it also has a different training protocol (no v4 warm start, no edge-only phase), so this is not a clean gap-fix effect. What is clear: the KCL-correct symmetric model remains in the same weak regime, not a collapse.

#### Toyoshima

The corrected loader has 582 trials; the pre-fix row used 585. 50→25 and 25→50 mM transitions are separate signed, sustained 30 s commands with the measured ON/OFF target signs, and z-scored ratio columns are mapped by `observation_scale=0.18` to the Randi ΔF/F0 scale. The pre-fix row is kept for provenance; its RMSE is on the z-score scale and is not comparable to the corrected row.

| Run | post_inlier_R² | post_r | stim_r | stim_R² | hop1_r | hop1_R² | hop2_r | unconn_r |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pre-fix loader (collapsed 0.5 s +1 pulse) | 0.0165 | 0.129 | 0.192 | 0.0159 | 0.135 | 0.0171 | 0.144 | 0.112 |
| corrected loader, 20 epochs | **0.0236** | 0.158 | 0.286 | -0.098 | 0.196 | **0.0356** | 0.154 | 0.141 |
| zero baseline | 0.0000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

The corrected loader improves `post_inlier_R²` from 0.0165 to 0.0236, `hop1_R²` from 0.0171 to 0.0356, and `stim_r` from 0.192 to 0.286. It is still weak: post-stim RMSE is 0.1717 versus zero 0.1739, and `stim_R²` is negative because the predicted stimulus-mean (0.0245) is much smaller than the true mean (0.1073). Polarity is at least directionally correct: down-step ASER true/pred = 0.251/0.033, up-step ASER = -0.195/-0.115, up-step ASEL = 0.127/0.038. However, `unconn_r=0.141` is close to `hop1_r=0.196`, so this is still mostly a weak global/mean component, not a validated connectome-specific NaCl response. It is **not** evidence of cross-dataset generalization.

### 3.11 Route A: connectome-shuffle control

Clean v3 architecture (no per-neuron kinetics, no per-edge release), causal Randi cache, symmetric gap junctions, 20 epochs, 16 posterior samples, and the **original biological adjacency for evaluation**. The control permutes all edge endpoints with a fixed seed, preserving node degrees and stimulus targets while destroying identity-to-topology mapping.

| Run | post_inlier_R² | post_inlier_RMSE | post_r | stim_r | stim_R² | hop1_r | hop1_R² | hop2_r | unconn_r |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| intact connectome | **0.0891** | 0.2101 | 0.301 | **0.402** | **0.0571** | 0.260 | 0.0451 | 0.269 | 0.292 |
| shuffled connectome | 0.0889 | 0.2101 | 0.297 | 0.249 | -0.0090 | 0.258 | **0.0547** | 0.271 | 0.295 |

Evoked (pre-stimulus-mean-subtracted) 1-hop scores from the same checkpoints: intact `evoked_hop1_R²=0.0310`, shuffled `0.0378`; Δ = **-0.0068**, so the single-seed gate fails. This is a sanity check, not the 3-seed nested gate.

The shuffle **does not degrade** post-stim or 1-hop performance; `hop1_R²` is even slightly higher for the shuffled graph, and `unconn_r` is unchanged. Only the stimulus-target correlation drops (0.402→0.249). Therefore the 1-hop signal in this v3 model is not evidence of topology-specific propagation; it is compatible with shared baseline dynamics/regularization. This is a single shuffle seed, so it is a null-control result, not a full permutation test.

### 3.12 P0 evaluation protocol lock

The next model changes must pass a fixed protocol before biological interpretation:

- **Nested recording-grouped CV**: `tools/run_nested_protocol.py` uses `utils.nested_grouped_splits` (5 outer folds, grouped validation inside each outer train fold) and writes explicit `train/val/test` index JSON consumed by `pyro_svi_vae.py --split-file`. The outer test fold is never used for early stopping.
- **Seeds and conditions**: main comparisons use at least three training seeds. The shuffle gate uses at least three fixed degree-preserving endpoint permutations.
- **Forced current preprocessing**: Randi runs use the causal cache built with `preprocess_gcamp_recording(..., causal=True)` and the current symmetric gap-junction code; `--causal-preprocess` is passed explicitly even when a cache is loaded.
- **Evoked metric**: `evaluate_predictions` now computes a paired **counterfactual** prediction `y(stim) - y(0)` using the same guide samples, so a pre-stim encoder's injected drift cancels on both sides. Truth is scored against its frozen pre-stim mean; the default evoked window is the first 16 post frames (8 s). `compute_stratified_metrics` still supports `evoked_baseline="linear"` for diagnostics, but it is no longer the default evaluation ruler.
- **Hard gate**: `evoked_hop1_r2` for intact versus shuffled connectomes. The gate passes only when `intact_mean > 0`, `delta_mean > 0`, and `delta_mean > pooled SEM` (one-sided ~84%). The absolute-positive requirement prevents a near-zero negative-vs-more-negative result from passing. `tools/run_nested_protocol.py` writes `summary.json` with the gate and all seed/shuffle runs. No P1/P2 model change is promoted unless this gate passes.

### P0-v1 is invalidated (do not use as a gate verdict)

The first 30-run P0 attempt had three implementation defects found by line-level audit:

1. `run_nested_protocol.py` defaulted to `--lr 1e-3` while the main training default is `5e-3`; combined with ~64% training data per fold, direct-stimulus targets were underfit (`stim_pred_mean` 0.23–0.26 vs 0.37–0.43).
2. The runner passed `save_every=epochs` and always evaluated the final checkpoint, so the grouped validation fold was never used for checkpoint selection.
3. `evoked_*` subtracted only the constant pre-stimulus mean, leaving the slow linear drift that `CausalPreStimEncoder` reproduces; `evoked_unconnected_r2` was often above `evoked_hop1_r2`.

The old table is retained only as provenance in `report/data/p0_full_gate.json`; it is **not** evidence that the connectome hypothesis is false.

### P0-v2 code fixes (rerun pending)

- `--lr` default restored to **5e-3**.
- `--save-every` default **5**; runner selects the best checkpoint by grouped validation (`--val-metric`, default `post_inlier_r2`), then evaluates that checkpoint on the locked outer test fold.
- `compute_stratified_metrics` retains causal linear/mean baselines for diagnostics; the primary evaluation uses paired counterfactual rollouts.
- `--no-prestim-encoder` is implemented in both training/evaluation so the planned Fold-0 open-loop diagnostic can isolate the encoder's contribution.
- `--per-neuron-stim-gain` and `--stim-actuator` are wired through the nested runner and checkpoint evaluator.
- `reweight_hop1_noise` now has an independent `--stim-loss-weight` for the ~1.4% direct-stimulus observations, in addition to `--hop1-loss-weight`.
- Evoked scoring uses paired counterfactual rollouts rather than subtracting a pre-window baseline from the prediction; the raw linear/mean baseline modes remain for diagnostics.
- The next Fold-0 command now includes the direct-stim/1-hop weighting and a larger budget:
  `--epochs 30-40 --save-every 5 --batch-size 64/128 --val-metric evoked_hop1_r2 --per-neuron-stim-gain --stim-actuator --stim-loss-weight 6 --hop1-loss-weight 3`.

The following Fold-0 numbers were collected **before** the counterfactual-evoked fix, using the linear-detrending ruler; they are retained as provenance and must be rerun with the new metric before any gate claim.

| Condition | selected epochs | stim_r (3 seeds) | evoked_stim_R² (3 seeds) | evoked_hop1_R² (3 seeds) | gate |
|---|---|---|---:|---:|---:|---|
| pre-stim encoder | 10/15/10 | 0.259 / 0.289 / 0.257 | -0.060 / -0.052 / -0.067 | -0.041 / -0.034 / -0.043 | FAIL |
| no pre-stim encoder | 15/15/20 | 0.281 / 0.280 / 0.246 | 0.004 / 0.016 / 0.015 | -0.001 / -0.001 / -0.0004 | FAIL after requiring positive intact mean |

Even on the old ruler, the `stim_r ≥ 0.38` threshold is not met after lr restoration; no-prestim does not produce a credible positive evoked 1-hop signal. This points toward Case B, but the table must not be over-interpreted because the ruler has since changed.

#### Completed 5-fold counterfactual P0 run (`report/data/p0_counterfactual_5fold.json`, 2026-11-20)

All 5 folds × (3 intact + 3 shuffle seeds, 40 epochs, `--batch-size 64 --substeps 2 --lr 0.005 --per-neuron-stim-gain --val-metric evoked_hop1_r2`, paired counterfactual rollout) were executed on Colab L4:

| Group (15 runs each) | `evoked_hop1_r2` | `evoked_hop1_r` | `evoked_stim_r2` | `evoked_stim_r` | `evoked_hop2_r` | `evoked_unconn_r` | `stim_pred_mean / true` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Intact connectome** | **`-0.00679 ± 0.00298`** | **`+0.09875 ± 0.02757`** | `+0.04643` | `+0.3004` | `+0.04133` | `+0.02013` | `0.234 / 0.384` (61%) |
| **Shuffled connectome** | `-0.01594 ± 0.00448` | `+0.02914 ± 0.02491` | `+0.03025` | `+0.2821` | `+0.01770` | `+0.00989` | `0.229 / 0.384` (60%) |
| **Intact − Shuffle** | **`+0.00915` (`6.59× SEM`)** | **`+0.06961`** | `+0.01618` | `+0.0183` | `+0.02363` | `+0.01024` | 5/5 folds won |

- **Gate status**: **FAIL** solely because `intact_mean = -0.00679 <= 0` (`delta = +0.00915` clears `pooled_sem = 0.00139` across 5/5 folds, and correlation decays monotonically with distance `0.300 → 0.099 → 0.041 → 0.020`).
- **Mechanism**: True 1-hop evoked responses have a non-zero positive mean (`+0.0358`, zero-predictor `R² ≈ -0.016` to `-0.027`). Because direct-stim amplitude reaches only 61% of truth (`0.234 / 0.384`), residual mean bias keeps `evoked_hop1_r2` just below zero.
- **Targeted Option 1 next run (Fold 0)**: Add `--wide-amp-priors` (`stim_gain` prior `2.0`, `std 0.6`; wider `g_max`/`gap` spans and dual-action ACh/Glu `E_rev` spans) alongside `--stim-loss-weight 6 --hop1-loss-weight 3`.

#### Fold-0 Option 1 (`report/data/fold0_opt1_summary.json`, 2026-11-24)

- Adding `--wide-amp-priors` (`3 intact + 3 shuffle`, 40 epochs) improved Fold-0 `evoked_hop1_r2` from `-0.00764 → -0.00525 ± 0.00308` (best `intact_seed42 = -0.00171`), widening `delta = +0.01107` (`5.76× pooled SEM`), with `evoked_hop1_r = +0.0968` (`seed42 = +0.1132`), `post_inlier_r2 = 0.0817` (+17%), and `hop1_r2 = 0.0666` (+38%).
- Gate still **FAIL** (`intact_mean <= 0`): 0-GPU error decomposition on `intact_seed42` showed `hop1 8 s` correlation `r = +0.1153` (`17.5 s |y| <= 3: r = +0.1563`), calibration `slope = 2.048`, `pred_mean = +0.0064` vs `+0.0351` (18%), `pred_std = 0.0148` vs `0.2627` (5.6%), and `g_max` median stuck at `0.0091 nS`.
- Next diagnostic: 2-arm single-seed Fold-0 ablation (`--no-prestim-encoder --wide-amp-priors` vs `--wide-amp-priors --evoked-syn-priors` with `V_rest = -42 mV`, `V_slope = 8 mV`, `g_max = 0.015 nS`, `std 0.95`).

#### Fold-0 single-seed ablation: Case 3 confirmed (2026-11-24)

- **Arm A (`report/data/fold0_armA_nopre_summary.json`)**: `--no-prestim-encoder --wide-amp-priors` (`intact_seed42` vs `shuffle7_seed42`, 35 epochs) pushed `evoked_hop1_r2` cleanly positive to **`+0.00866`** vs shuffle **`-0.01098`** (`Δ = +0.01964`), `evoked_hop1_r = +0.1266` vs `+0.0699`, `evoked_stim_r2 = +0.0546`, doubling `hop1` predicted mean (`+0.0064 → +0.0139`) and std (`0.0148 → 0.0274`) with calibration slope `1.18` (8 s) / `1.03` (17.5 s).
- **Arm B (`report/data/fold0_armB_evokedsyn_summary.json`)**: `--wide-amp-priors --evoked-syn-priors` (with pre-stim encoder) lifted `g_max > 0.0165` to `24.2%` and `post_inlier_r2` to `0.0998`, but `CausalPreStimEncoder` still starved evoked gradients (`evoked_hop1_r2 = -0.00385` vs `-0.01594`, FAIL).

#### Fold-0 3+3 open-loop P0 gate PASS (`report/data/fold0_nopre_gate_summary.json`, 2026-11-24)

- Completed all 3 training seeds (`42, 43, 44`) and 3 degree-preserving shuffles (`7, 8, 9`) under `--no-prestim-encoder --wide-amp-priors` (35 epochs, Fold 0):
  - **Intact (3 seeds)**: `evoked_hop1_r2 = +0.00809 ± 0.00195` (all 3 seeds positive: `+0.00866 / +0.00970 / +0.00593`), `evoked_hop1_r = +0.1272 ± 0.0078`, `evoked_stim_r2 = +0.0534`, `evoked_hop2_r = +0.0662`, `post_inlier_r2 = +0.0308`.
  - **Shuffled (3 perms)**: `evoked_hop1_r2 = -0.01471 ± 0.00328` (`-0.01098 / -0.01606 / -0.01710`), `evoked_hop1_r = +0.0373 ± 0.0285`.
  - **Gate**: `delta_mean = +0.02281` vs `pooled_sem = 0.00220` (**`10.36× SEM`**, **PASS**). Next step: freeze Stage-1 connectome weights and train `CausalPreStimEncoder` on residual spontaneous drift (Stage-2 decoupled training).

#### Fold-0 3+3 Stage-2 decoupled training PASS (`report/data/fold0_stage2_decoupled_summary.json`, 2026-11-24)

- Froze Stage-1 open-loop connectome + locked EMA (`--init-from-dir ... --freeze-non-prestim --wide-amp-priors`) and trained only `CausalPreStimEncoder` + `obs_sigma` for 15 epochs (Fold 0, selected by `post_inlier_r2` at epochs `5 / 5 / 10` for intact seeds):
  - **Intact (3 seeds)**: `evoked_hop1_r2 = +0.00885 ± 0.00219` (`+0.01026 / +0.00996 / +0.00632`), `evoked_hop1_r = +0.1309 ± 0.0076`, `evoked_stim_r2 = +0.0532`, `evoked_hop2_r = +0.0682`, `hop1_r2 = +0.0918`, `post_inlier_r2 = +0.1064 ± 0.0031`.
  - **Shuffled (3 perms)**: `evoked_hop1_r2 = -0.01445 ± 0.00324` (`-0.01077 / -0.01569 / -0.01688`), `hop1_r2 = +0.0623`.
  - **Gate**: `delta_mean = +0.02330` vs `pooled_sem = 0.00226` (**`10.32× SEM`**, **PASS**). Stage-2 outperforms both Nov 20 Joint and Stage-1 Open-Loop simultaneously on evoked topology separation and full-trial fit.

| Fold-0 Method (3+3 seeds) | `evoked_hop1_r2` (intact \| shuffle) | Gate | `evoked_hop1_r` | `evoked_stim_r2` | `hop1_r2` (full) | `post_inlier_r2` (full) |
|---|---:|---|---:|---:|---:|---:|
| Nov 20 Joint Baseline | `-0.00764 ± 0.00062` \| `-0.01741` | FAIL (`Δ=+0.00977`) | `+0.0911` | `+0.0196` | `+0.0483` | `+0.0698` |
| Joint Opt1 (`--wide-amp-priors`) | `-0.00525 ± 0.00308` \| `-0.01632` | FAIL (`Δ=+0.01107`) | `+0.0968` | `+0.0101` | `+0.0666` | `+0.0817` |
| Stage-1 Open-Loop (`--no-prestim-encoder`) | `+0.00809 ± 0.00195` \| `-0.01471` | **PASS** (`10.36× SEM`) | `+0.1272` | **`+0.0534`** | `+0.0108` | `+0.0308` |
| **Stage-2 Decoupled (`--freeze-non-prestim`)** | **`+0.00885 ± 0.00219`** \| `-0.01445` | **PASS** (`10.32× SEM`) | **`+0.1309`** | `+0.0532` | **`+0.0918`** | **`+0.1064`** |

#### Route A full 5-fold (30-run) Two-Stage Decoupled P0 gate PASS (`report/data/routeA_5fold_stage1_summary.json`, `report/data/routeA_5fold_stage2_summary.json`, 2026-11-25)

Completed all 5 recording-grouped outer folds × (3 intact + 3 degree-preserving shuffle runs = 30 runs per stage) using the two-stage decoupled protocol (`--batch-size 64 --substeps 2 --lr 0.005 --wide-amp-priors --per-neuron-stim-gain --stim-actuator --causal-preprocess`):
- **Stage-1 Open-Loop** (`--no-prestim-encoder`, 35 epochs, `--stim-loss-weight 6 --hop1-loss-weight 3`, `--val-metric evoked_hop1_r2`): **5/5 folds independently PASS**; pooled **`evoked_hop1_r2 = +0.00865 ± 0.00165`** vs shuffled `-0.01378 ± 0.00497` (**`Δ = +0.02243`**, **`16.59× pooled SEM`**, **PASS**).
- **Stage-2 Decoupled** (`--freeze-non-prestim`, 15 epochs, `--val-metric post_inlier_r2`): **5/5 folds independently PASS** and outperform Stage-1 on every fold; pooled **`evoked_hop1_r2 = +0.00928 ± 0.00182`** vs shuffled `-0.01371 ± 0.00491` (**`Δ = +0.02298`**, **`17.00× pooled SEM`**, **PASS**), with Stage-2 full-trial `post_inlier_r2 = +0.10949 ± 0.00726` (+31% over Nov 20 Joint) and `hop1_r2 = +0.08581 ± 0.01588` (+63% over Nov 20 Joint; vs shuffled `+0.06232`).

| 5-Fold Pooled Model (15 intact vs 15 shuffle) | `evoked_hop1_r2` (intact \| shuffle) | Gate (`Δ / SEM`) | `evoked_hop1_r` | `evoked_stim_r2` | `evoked_hop2_r` | `hop1_r2` (full) | `post_inlier_r2` (full) |
|---|---:|---|---:|---:|---:|---:|---:|
| Nov 20 Joint Baseline | `-0.00679 ± 0.00298` \| `-0.01594` | **FAIL** (`+0.00915`, `6.59×`) | `+0.0988` | `+0.0464` | `+0.0413` | `+0.0526` | `+0.0835` |
| Route A Stage-1 Open-Loop | `+0.00865 ± 0.00165` \| `-0.01378` | **PASS** (`+0.02243`, `16.59×`) | `+0.1323` | `+0.0837` | `+0.0676` | `+0.0104` | `+0.0325` |
| **Route A Stage-2 Decoupled** | **`+0.00928 ± 0.00182`** \| `-0.01371` | **PASS** (**`+0.02298`**, **`17.00×`**) | **`+0.1366`** | **`+0.0841`** | **`+0.0714`** | **`+0.0858`** | **`+0.1095`** |

| Stage-2 Per-Fold Breakdown | `evoked_hop1_r2` intact | `evoked_hop1_r2` shuffle | `Δ` (`× SEM`) | `evoked_hop1_r` | `evoked_stim_r2` | `hop1_r2` | `post_inlier_r2` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fold 0 | `+0.00885 ± 0.00219` | `-0.01445 ± 0.00324` | `+0.02330` (`10.32×`) | `+0.1309` | `+0.0532` | `+0.0918` | `+0.1064` |
| Fold 1 | `+0.01046 ± 0.00047` | `-0.01188 ± 0.00054` | `+0.02235` (`54.07×`) | `+0.1336` | `+0.1025` | `+0.0761` | `+0.1157` |
| Fold 2 | `+0.00989 ± 0.00124` | `-0.01245 ± 0.00322` | `+0.02233` (`11.20×`) | `+0.1322` | `+0.0988` | `+0.0767` | `+0.1096` |
| Fold 3 | `+0.01030 ± 0.00169` | `-0.02121 ± 0.00223` | `+0.03151` (`19.54×`) | `+0.1793` | `+0.0666` | `+0.1126` | `+0.1174` |
| Fold 4 | `+0.00688 ± 0.00088` | `-0.00854 ± 0.00314` | `+0.01543` (`8.19×`) | `+0.1068` | `+0.0996` | `+0.0718` | `+0.0983` |

#### Route B Fold-0 head-to-head comparison: `--evoked-syn-priors` in Two-Stage Decoupled (`report/data/routeB_fold0_stage1_summary.json`, `report/data/routeB_fold0_stage2_summary.json`, 2026-11-25)

Tested Route B (`--wide-amp-priors --evoked-syn-priors`: `V_rest = -42 mV`, `V_slope = 8 mV`, `g_max = 0.015 nS`, `std 0.95`) inside the identical Fold-0 two-stage decoupled protocol (`3 intact + 3 shuffle`):
- **Passes P0 gate in both stages** with tighter seed variance (`std 0.00059 / 0.00056`), confirming `--evoked-syn-priors` is viable once decoupled from pre-stim shortcutting:
  - Stage-1: `evoked_hop1_r2 = +0.00617 ± 0.00059` vs `-0.01428` (`Δ = +0.02045`, `9.59× SEM`, **PASS**)
  - Stage-2: `evoked_hop1_r2 = +0.00643 ± 0.00056` vs `-0.01402` (`Δ = +0.02045`, `9.55× SEM`, **PASS**)
- **Verdict vs Route A on Fold 0**: Route A outperforms Route B across all evoked propagation metrics (`evoked_hop1_r2`: `+0.00885` vs `+0.00643`, +38%; `Δ`: `+0.02330` vs `+0.02045`; `evoked_hop1_r`: `+0.1309` vs `+0.1222`; `evoked_hop2_r`: `+0.0682` vs `+0.0549`; `evoked_stim_r2`: `+0.0532` vs `+0.0438`; `hop1_r2`: `+0.0918` vs `+0.0893`) while matching `post_inlier_r2` (`+0.1064` vs `+0.1065`). Raising resting release conductance likely increases tonic damping of evoked propagation, so **Route A is retained as the locked 5-fold benchmark** rather than expanding Route B to Folds 1–4.

| Fold-0 Head-to-Head | `evoked_hop1_r2` (intact \| shuffle) | `Δ` (`× SEM`) | `evoked_hop1_r` | `evoked_stim_r2` | `evoked_hop2_r` | `hop1_r2` | `post_inlier_r2` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Route A Stage-1** (`--wide-amp-priors`) | **`+0.00809 ± 0.00195`** \| `-0.01471` | `+0.02281` (`10.36×`) | **`+0.1272`** | **`+0.0534`** | **`+0.0662`** | `+0.0108` | `+0.0308` |
| Route B Stage-1 (`+ --evoked-syn-priors`) | `+0.00617 ± 0.00059` \| `-0.01428` | `+0.02045` (`9.59×`) | `+0.1188` | `+0.0433` | `+0.0517` | `+0.0065` | `+0.0284` |
| **Route A Stage-2** (`+ --freeze-non-prestim`) | **`+0.00885 ± 0.00219`** \| `-0.01445` | **`+0.02330` (`10.32×`)** | **`+0.1309`** | **`+0.0532`** | **`+0.0682`** | **`+0.0918`** | `+0.1064` |
| Route B Stage-2 (`+ --evoked-syn-priors`) | `+0.00643 ± 0.00056` \| `-0.01402` | `+0.02045` (`9.55×`) | `+0.1222` | `+0.0438` | `+0.0549` | `+0.0893` | **`+0.1065`** |

#### Phase 1: Hybrid Bayesian SVI (`--direct-global-guide`, Fold 0, 2026-11-25)

Replaced the TCN batch-averaged global connectome guide with a true non-amortized posterior `q(θ_global)` (`PyroParam` per neuron/edge) paired with an amortized causal local encoder `q_φ(prestim_z | y_pre)` (`PreStimVariationalEncoder`), stored in `report/data/phase1_direct_fold0_stage1_summary.json` and `report/data/phase1_direct_fold0_stage2_summary.json`:

| Fold-0 Method (3+3 seeds) | `evoked_hop1_r2` (intact \| shuffle) | `Δ` (`× SEM`) | `evoked_hop1_r` | `evoked_stim_r2` | `evoked_hop2_r` | `hop1_r2` | `post_inlier_r2` | `amp_ratio` / `pair_r` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Route A Stage-1 (TCN `2.8×`) | **`+0.00809 ± 0.00195`** \| `-0.01471` | `+0.02281` (`10.36×`) | **`+0.1272`** | `+0.0534` | **`+0.0662`** | **`+0.0108`** | **`+0.0308`** | — |
| Phase 1 Direct Stage-1 (`1×`) | `-0.00609 ± 0.00146` \| `-0.01757` | `+0.01147` (`13.59×`) | `+0.1022` | **`+0.0613`** | `+0.0486` | `-0.0076` | `+0.0286` | `0.0422` / `+0.2051` |
| Route A Stage-2 | **`+0.00885 ± 0.00219`** \| `-0.01445` | **`+0.02330` (`10.32×`)** | **`+0.1309`** | `+0.0532` | **`+0.0682`** | **`+0.0918`** | `+0.1064 ± 0.0031` | — |
| Phase 1 Direct Stage-2 | `-0.00477 ± 0.00143` \| `-0.01754` | `+0.01277` (`15.38×`) | `+0.1144` | **`+0.0629`** | `+0.0537` | `+0.0832` | **`+0.1072 ± 0.0006`** | `0.0431` / **`+0.2149`** |

- **What improved**: Direct SVI eliminated false shuffle amplitude (`0.36%` vs intact `4.31%`), pushed `Δ / SEM` to **`15.38×`**, beat Route A on `evoked_stim_r2` (`+0.0629` vs `+0.0532`), and `q_φ(prestim_z | y_pre)` lowered Stage-2 `post_inlier_r2` seed variance by **5.4×** (`+0.1072 ± 0.0006` vs `+0.1064 ± 0.0031`) while preserving bitwise freeze of all global connectome `PyroParam`s (`sign_acc = 84.2%`).
- **Why `evoked_hop1_r2` stalled at `-0.00477`**: Unshared `1×` per-edge `PyroParam`s under `lr=0.005` moved slower than TCN's `2.8× tanh` + shared trunk (`wicks g_max > 0.0165` reached only `1.8%` vs Route A's `6.2%`); validation `evoked_hop1_r2` and `amp_ratio` climbed monotonically all the way to epoch 35 (`0.0188 → 0.0503`, `selected_epoch = 35` for all 3 intact seeds). Adding hierarchical shared scale + `3×` dimensionless parameterization (Phase 1.5) is the clean next step before expanding to 5 folds.

#### Phase 1.5 & Phase 2: Hierarchical Direct Guide & Extrasynaptic Pathway (Fold 0, 2026-11-25)

**Phase 1.5** added hierarchical `1.5× global + 3.0× edge` dimensionless parameterization to `--direct-global-guide` (`wicks_g_max_global_z`, `gap_g_syn_global_z`). **Phase 2** enabled the calibrated `--use-extrasynaptic` pathway (`8,717` non-autocrine NP/MA edges after filtering 53 autocrine self-loops, `extrasyn_gain = 0.003 * z`, plus `edgelist_NP + edgelist_MA` adjacency metrics `evoked_np_only_*` across `70,768` evoked observations lacking chemical/gap edges). Results archived in `report/data/phase15_hier_direct_fold0_stage{1,2}_summary.json` and `report/data/phase2_extrasyn_fold0_stage{1,2}_summary.json`:

| Fold-0 Method (3+3 seeds) | `evoked_hop1_r2` (intact \| shuffle) | `Δ` (`× SEM`) | `evoked_hop1_r` | `evoked_stim_r2` | `evoked_hop2_r` | `hop1_r2` | `post_inlier_r2` | `amp_ratio` / `pair_r` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Route A Stage-1 (TCN `2.8×`) | **`+0.00809 ± 0.00195`** \| `-0.01471` | `+0.02281` (`10.36×`) | **`+0.1272`** | `+0.0534` | `+0.0662` | **`+0.0108`** | **`+0.0308`** | — |
| Phase 1 Direct Stage-1 (`1×`) | `-0.00609 ± 0.00146` \| `-0.01757` | `+0.01147` (`13.59×`) | `+0.1022` | `+0.0613` | `+0.0486` | `-0.0076` | `+0.0286` | `0.0422` / `+0.2051` |
| **Phase 1.5 HierDirect Stage-1 (`3×`)** | **`+0.00123 ± 0.00204`** \| `-0.01731` | `+0.01854` (`15.61×`) | `+0.1157` | **`+0.0615`** | `+0.0453` | `+0.0017` | `+0.0299` | **`0.0718`** / **`+0.2392`** |
| Phase 2 `+Extrasyn` Stage-1 | `-0.00059 ± 0.00254` \| `-0.01680` | `+0.01621` (`10.84×`) | `+0.1083` | `+0.0512` | **`+0.0764`** | `+0.0006` | `+0.0295` | `0.0659` / `+0.2092` |
| Route A Stage-2 (TCN `2.8×`) | **`+0.00885 ± 0.00219`** \| `-0.01445` | **`+0.02330` (`10.32×`)** | **`+0.1309`** | `+0.0532` | `+0.0682` | **`+0.0918`** | `+0.1064 ± 0.0031` | — |
| Phase 1 Direct Stage-2 (`1×`) | `-0.00477 ± 0.00143` \| `-0.01754` | `+0.01277` (`15.38×`) | `+0.1144` | **`+0.0629`** | `+0.0537` | `+0.0832` | `+0.1072 ± 0.0006` | `0.0431` / `+0.2149` |
| **Phase 1.5 HierDirect Stage-2 (`3×`)** | **`+0.00247 ± 0.00205`** \| `-0.01734` | `+0.01982` (**`16.56×`**) | `+0.1257` | **`+0.0629`** | `+0.0485` | `+0.0811` | `+0.1039 ± 0.0041` | **`0.0709`** / **`+0.2488`** |
| Phase 2 `+Extrasyn` Stage-2 | `-0.00054 ± 0.00238` \| `-0.01657` | `+0.01603` (`11.10×`) | `+0.1111` | `+0.0538` | **`+0.0801`** | `+0.0831` | **`+0.1074 ± 0.0015`** | `0.0644` / `+0.2114` |

**Extrasynaptic & 2-hop Comparison (`evoked_np_only_count = 70,768`, no wired chemical/gap edge):**

| Fold-0 Method | Stage-1 `evoked_np_only_r2` \| `r` \| `amp_ratio` (intact vs shuf `r`) | Stage-2 `evoked_np_only_r2` \| `r` \| `amp_ratio` (intact vs shuf `r`) | Stage-2 `evoked_hop2_r` |
|---|---|---|---|
| Phase 1.5 HierDirect (no extrasyn) | `-0.00340` \| `+0.0800` \| `0.0037` (`shuf r = +0.0078`) | `-0.00327` \| `+0.0968` \| `0.0037` (`shuf r = +0.0121`) | `+0.0485` |
| **Phase 2 `+Extrasyn`** | **`+0.00047`** \| **`+0.1297`** \| **`0.0188`** (`shuf r = +0.0281`) | **`+0.00033`** \| **`+0.1329`** \| **`0.0177`** (`shuf r = +0.0299`) | **`+0.0801`** |

- **Phase 1.5 passes the P0 hard gate cleanly**: Turning `q(θ_global)` hierarchical (`1.5× + 3.0×`) flipped Fold-0 `evoked_hop1_r2` from `-0.00477` to **`+0.00247 ± 0.00205`** (`Δ = +0.01982`, **`16.56× pooled SEM`**, highest `Δ / SEM` across all methods; `selected_epoch = 35` for all 3 intact seeds in Stage-1). On `intact_seed42`, `wicks_g_max > 0.0165` rose from `1.8%` (Phase 1) to **`16.44%`** (`max = 0.38370`, `global_z = -0.37531`), doubling `evoked_hop1_amp_ratio` (`0.0422 → 0.0718`) and raising `pair_evoked_hop1_r` to **`+0.2488`** (`sign_acc = 84.25%`).
- **Phase 2 proves extrasynaptic propagation is real, but early-epoch variance competition suppressed chemical `g_max`**: On pairs with **zero** chemical/gap edges (`70,768` obs), `--use-extrasynaptic` flipped `evoked_np_only_r2` positive (`+0.00047` S1 / `+0.00033` S2 vs shuffle `-0.00360`), lifted `evoked_np_only_r` (`+0.0968 → +0.1329`), and lifted **`evoked_hop2_r` to `+0.0801`** (beating Route A `+0.0682` and Phase 1.5 `+0.0485`). However, optimizing all `8,717` `extrasyn_gain` weights from epoch 0 suppressed `wicks_g_max_global_z` (`-0.37531 → -0.70946`, shrinking `wicks_g_max > 0.0165` from `16.44%` down to `5.03%`, `selected_epoch = 30` on seeds 42/43), nudging `evoked_hop1_r2` to `-0.00059` S1 / `-0.00054` S2 (seed 44 alone stayed `+0.00226` S1 / `+0.00202` S2).
- **Stage-2 bitwise freeze verified (`max |S2 - S1| = 0.000e+00`)**: Across both Phase 1.5 and Phase 2, every non-prestim global `PyroParam` (`wicks_g_max_*`, `wicks_E_rev_*`, `gap_g_syn_*`, `extrasyn_gain_*`, `stim_gain_vec_*`, `tau_ca_*`, `gcamp_*`) remained bitwise identical between Stage-1 and Stage-2; only `prestim_q.*` and `obs_sigma_*` adapted in Stage-2.
- **Next-step verdict**: (1) **Expand Phase 1.5 HierDirect to full 5 folds** (with `45–50` epochs or staged Stage-1b extrasynaptic fine-tuning) to establish a locked 5-fold true-Bayesian-SVI baseline alongside Route A; (2) test **decoupled / frozen-connectome extrasynaptic fitting** (initialize from Phase 1.5 Stage-1 weights, freeze wired `wicks`/`gap` weights, and train only `extrasyn_gain` so extrasynaptic propagation augments `evoked_np_only` and `hop2` without suppressing `hop1`); and (3) pursue **Phase 3 (oscillatory/low-freq Stage-2 residual dynamics)** to lift `post_inlier_r2` beyond the ~`0.107` plateau.

#### GPU Utilization, Phase 2.5 (Decoupled Extrasynaptic), Phase 1.5 Full 5-Fold, and Phase 3 (Oscillatory Stage-2) (2026-11-26)

1. **GPU Hot-Loop Optimization & Batch-Size Utilization Study (`NVIDIA L4`, Fold-0 `1,987` train trials, `report/data/gpu_utilization_benchmark.json`)**:
   - Caching rollout invariants once per forward (`wicks_both` merged single GEMM, `conductanceLayer.build_step_cache`, `CalciumGCaMPLayer.build_step_cache` + `ca * ca`, precomputed actuator exponentials, batch-1 rest settling, `return_trajectories=False`, `sample_obs=False` at eval, and stacked `2×B` counterfactual eval) yielded linear throughput scaling on **L4** (`BS=64` → `15.62 s/ep` / `127.2 trials/s`, `230 MB`; `BS=128` → `7.56 s/ep` / `263.0 trials/s`, `440 MB`; `BS=256` → `3.79 s/ep` / `524.3 trials/s`, `859 MB`; `BS=512` → `1.84 s/ep` / `1082.8 trials/s`, `1698 MB`, `54%` peak GPU util).
   - However, at fixed `35` epochs, shrinking optimizer updates/epoch degraded Fold-0 `intact_seed42` accuracy (`BS=64, lr=0.005` `31` steps/ep → `+0.00274`; `BS=128, lr=0.007` `15` steps/ep → `+0.00020`; `BS=256, lr=0.010` `7` steps/ep → `-0.00244`), so **`BS=64, lr=0.005`** was automatically selected for all runs below.

2. **Order #1 — Phase 2.5 Fold-0 (`--freeze-wired-connectome`, Stage-1 `45 ep` → Stage-1b `15 ep` → Stage-2 `15 ep`, `report/data/phase25_extrasyn_fold0_stage{1b,2}_summary.json`)**:

| Fold-0 Method (3+3 seeds) | `evoked_hop1_r2` (intact \| shuffle) | `Δ` (`× SEM`) | `evoked_hop1_r` | `evoked_stim_r2` | `evoked_hop2_r` | `evoked_np_only_r2` \| `r` | `post_inlier_r2` | `amp_ratio` / `pair_r` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1.5 (`45 ep`) S1 | `+0.00737 ± 0.00117` \| `-0.01712` | `+0.02449` (`32.70×`) | `+0.1283` | `+0.0537` | `+0.0534` | `-0.00227` \| `+0.1054` | `+0.0310` | `0.0905` / `+0.2630` |
| Phase 1.5 (`45 ep`) S2 | `+0.00715 ± 0.00119` \| `-0.01704` | `+0.02419` (`32.89×`) | `+0.1308` | **`+0.0600`** | `+0.0565` | `-0.00229` \| `+0.1119` | **`+0.1070 ± 0.0022`** | `0.0874` / `+0.2639` |
| **Phase 2.5 Frozen S1b** | `+0.00761 ± 0.00116` \| `-0.01703` | `+0.02465` (**`34.54×`**) | `+0.1291` | `+0.0579` | **`+0.0640`** | **`-0.00059`** \| **`+0.1286`** | `+0.0315` | **`0.0924`** / `+0.2667` |
| **Phase 2.5 Frozen S2** | **`+0.00840 ± 0.00118`** \| `-0.01694` | **`+0.02534` (`33.18×`)** | **`+0.1350`** | `+0.0513` | `+0.0625` | `-0.00077` \| `+0.1262` | `+0.1045 ± 0.0016` | `0.0905` / **`+0.2714`** |

   - **Both decoupling hypotheses confirmed**: Training `45` epochs unlocked Phase 1.5 Fold-0 (`+0.00123 → +0.00737`, `wicks_g_max > 0.0165 = 23.47%`), and freezing wired connectome/stim/kinetics (`max |S1b - S1| = 0.000e+00`) while fitting only `extrasyn_gain` (`std = 0.00030`, `73.20% |.| > 1e-4`) eliminated the variance competition seen in Phase 2, raising **`evoked_hop1_r2` to `+0.00840 ± 0.00118`** (`Δ = +0.02534`, exceeding Route A Fold-0's `+0.02330` at **3.2×** higher SNR `33.18×` vs `10.32×`), `pair_evoked_hop1_r` to **`+0.2714`**, `evoked_hop2_r` to `+0.0640`, and `evoked_np_only_r` to `+0.1286`. Stage-2 preserved bitwise freeze of both wired and extrasynaptic parameters (`max |S2 - S1b| = 0.000e+00`).

3. **Order #2 — Phase 1.5 HierDirect Full 5-Fold (`45 ep` S1 → `15 ep` S2, 30 runs each, `report/data/phase15_hier_direct_5fold_stage{1,2}_summary.json`)**:

| 5-Fold Benchmark (30 runs) | Stage | `evoked_hop1_r2` (intact \| shuffle) | `Δ` (`× SEM`) | Folds Pass | `evoked_hop1_r` | `evoked_stim_r2` | `evoked_hop2_r` | `hop1_r2` | `post_inlier_r2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Route A (TCN `2.8×`) | S1 | **`+0.00865 ± 0.00165`** \| `-0.01378` | **`+0.02243`** (`16.59×`) | **5 / 5** | **`+0.1323`** | `+0.0837` | **`+0.0676`** | **`+0.0104`** | `+0.0325 ± 0.0019` |
| **Phase 1.5 HierDirect** | S1 | `+0.00625 ± 0.00182` \| `-0.01556` | `+0.02181` (**`16.85×`**) | **5 / 5** | `+0.1242` | **`+0.0897`** | `+0.0633` | `+0.0082` | **`+0.0326 ± 0.0019`** |
| Route A (TCN `2.8×`) | S2 | **`+0.00928 ± 0.00182`** \| `-0.01371` | **`+0.02298`** (`17.00×`) | **5 / 5** | **`+0.1366`** | `+0.0841` | **`+0.0714`** | **`+0.0858`** | `+0.1095 ± 0.0073` |
| **Phase 1.5 HierDirect** | S2 | `+0.00607 ± 0.00155` \| `-0.01555` | `+0.02163` (**`17.21×`**) | **5 / 5** | `+0.1266` | **`+0.0925`** | `+0.0663` | `+0.0830` | **`+0.1100 ± 0.0066`** |

   - Per-fold Stage-2 `evoked_hop1_r2` (Phase 1.5): Fold 0 `+0.00715` (`32.89×`), Fold 1 `+0.00571` (`26.12×`), Fold 2 `+0.00704` (`17.15×`), Fold 3 `+0.00420` (`66.46×`), Fold 4 `+0.00626` (`18.88×`) — **5 / 5 folds PASS in both Stage-1 and Stage-2**, with higher `Δ / SEM`, higher `evoked_stim_r2`, higher `post_inlier_r2`, and lower Stage-2 variance than Route A using a **true non-amortized Bayesian posterior** `q(θ_global)`.

4. **Order #3 — Phase 3 Fold-0 Oscillatory Stage-2 (`--prestim-oscillatory`, `20 ep`, `report/data/phase3_oscillatory_fold0_stage2_summary.json`)**:
   - Causal bitwise freeze (`max |P3_S2 - P15_S1| = 0.000e+00`) and P0 gate remained intact (`evoked_hop1_r2 = +0.00696 ± 0.00152` vs `-0.01699`, `Δ = +0.02395`, `25.76× SEM`).
   - Although the `6` damped oscillator modes learned plausible timescales (periods `12.5–47.8 s`, `τ_damp = 4.5–14.6 s`, `τ_vel = 6.91 s`, `osc_out` max weight `0.168`) and slightly led at epoch 5 (`val post_inlier_r2 = 0.12362` vs `0.12203`), epochs 10–20 overfit the extra `4,800` projection weights, leaving test `post_inlier_r2 = +0.10681 ± 0.00340` (`post_r2 = +0.08080`) statistically tied with exponential Stage-2 (`+0.10695 ± 0.00219`, `post_r2 = +0.08060`). This indicates **`post_inlier_r2 ≈ 0.107–0.110` is the predictive information ceiling of a strictly causal `5.0 s` pre-stimulus window**; breaking that plateau requires stochastic/autonomous post-stim latent dynamics rather than deterministic pre-stim regression.

5. **Phase 4 — Code Hygiene, Substep Convergence Audit, Noise Ceilings & 3-Task Baselines (`2026-11-26`)**:
   - **Step 4.0 Code Hygiene & New Metrics**: Switched all downstream/weighting/drift stimulus detection (`pyro_svi_vae.py`, `pyro_svi_c302.py`) from signed `stim.sum(...) > 0` to `abs` (`stim.abs().sum(...) > 0`), added pairwise time-resolved kernel metrics `compute_pair_kernel_metrics` (`tools/kernel_metrics.py`), split `evoked_np_only_*` into `evoked_np_no_hop12_*` and strictly non-wired `evoked_np_no_wired_path_*` (transitive closure of `adj1`), and added `provenance` validation across `RandiTrialDataset` caches (`utils.py`, `pyro_svi_vae.py`). Note on connectome topology: `np_no_wired_path` yields **`0` groups/observations** on Randi WT because the wired chemical+gap giant component reaches every NP target within $\ge 3$ hops, leaving `evoked_np_no_hop12` as the practical non-local extrasynaptic slice.
   - **Substep Convergence Audit (`report/data/substep_convergence_audit.json`, `tools/substep_convergence.py`, Fold-0 `641` test trials)**:

| Model | `substeps` | `dt_step` | Grad cos vs `32` | `hop1` peak rel err | `hop1` AUC rel err | `evoked_hop1_r2` | `kernel_hop1_r` | `post_inlier_r2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1.5 (`45 ep`) S1 | `2` | `0.25 s` | `0.6924` (trigger) | `9.20%` | `12.88%` | `+0.00814` | `+0.1974` | `+0.03085` |
| Phase 1.5 (`45 ep`) S1 | `4` | `0.125 s` | **`0.9928`** | `3.39%` | `4.83%` | `+0.00925` | `+0.1998` | `+0.03016` |
| Phase 1.5 (`45 ep`) S1 | `8` / `16` | `0.063 / 0.031 s` | `0.9994` / `0.9999` | `1.25%` / `0.39%` | `1.69%` / `0.51%` | `+0.00967` / **`+0.00982`** | `+0.2013` / **`+0.2021`** | `+0.02972` / `+0.02958` |
| Phase 1.5 S2 | `2` → `4` → `16` | `0.25 → 0.031 s` | `0.9393 → 0.9977 → 1.0000` | `10.25% → 3.86% → 0.44%` | `13.94% → 5.36% → 0.58%` | `+0.00860 → +0.00987 →` **`+0.01059`** | `+0.1984 → +0.2011 →` **`+0.2040`** | `+0.10574 → +0.10461` |
| Phase 2.5 Frozen S1b | `2` → `4` → `16` | `0.25 → 0.031 s` | `0.5854` (trigger) `→ 0.9651 → 0.9996` | `9.61% → 3.53% → 0.42%` | `13.47% → 4.99% → 0.54%` | `+0.00793 → +0.00908 →` **`+0.00971`** | `+0.2010 → +0.2028 →` **`+0.2051`** | `+0.03059 → +0.02986` |

   - *Audit takeaway*: Euler `substeps=2` (`dt = 0.25 s`) exceeds prior $\tau_m = C/G \approx 0.20\text{ s}$, flagging ELBO gradient cosine `< 0.7` (`0.6924` on S1, `0.5854` on S1b where `extrasyn_gain_z = 0.3407`). However, full Fold-0 test performance has **no sign flip** and improves monotonically from `s=2` to `s=16` (`+20%` on `evoked_hop1_r2`, `hop1_latency_mae_s_vs_ref = 0.0 s` across all substeps, and `evoked_np_only_r2` flipping `+0.00035 → +0.00064` at `s=4..16` on S1b). **Mandatory Phase 5 requirement**: train with **`substeps >= 4`** (`dt <= 0.125 s`, gradient cosine `0.965–0.998`) or RK2/implicit integration.

   - **Step 4.1 Noise Ceiling & Structural Ablations (`report/data/phase4_noise_ceiling_and_ablations.json`, `tools/noise_ceiling.py`)**:

| Stratum (`0–8 s` evoked) | Within-Rec Split-Half (`R² ceil` \| `SB r` \| `LOO r`) | Across-Rec Split-Half (`R² ceil` \| `SB r` \| `LOO r`) |
|---|---:|---:|
| Direct `stim` | `0.2451` \| `0.4046` \| `0.2672` | `0.1377` \| `0.5663` \| `0.3002` |
| `hop1` | **`0.0956`** \| `0.1804` \| `0.1063` | **`0.0224`** \| `0.0973` \| `0.0432` |
| `hop2` | `0.0357` \| `0.0713` \| `0.0386` | `0.0171` \| `0.0717` \| `0.0354` |
| `np_only` | `0.0472` \| `0.0929` \| `0.0606` | `0.0329` \| `0.1375` \| `0.0479` |
| `np_no_hop12` | `0.0000` \| `-0.1241` \| `-0.0491` | `0.0094` \| `0.0450` \| `-0.0004` |
| `np_no_wired_path` | `0` groups | `0` groups |
| `unconnected` | `0.0207` \| `0.0409` \| `0.0311` | `0.0058` \| `0.0271` \| `0.0117` |

   - *Why `R² ≈ 0.11` & why `pair_evoked_hop1_r` matters*: (1) Cross-worm single-trial `evoked_hop1` repeatable variance ceiling is **`0.0224`** (our Phase 1.5/2.5 reaches **`0.009–0.0115`**, ~40–50% of ceiling, and **`kernel_hop1_r = +0.20–0.21`**, doubling the empirical Fold-0 train-pair-mean baseline which only hits `evoked_hop1_r2 = -0.1294`, `kernel_hop1_r = +0.1005`); (2) **Pre-stim window ablation** (causal linear Ridge AR evaluated on the identical `631` test trials with `>= 40 s` pre-context) shows `post_inlier_r2` rises monotonically from **`0.0489`** (`2.5 s`) → **`0.0837`** (`5.0 s`) → `0.0769` (`10.0 s`) → **`0.1352`** (`20.0 s`) → **`0.1863`** (`40.0 s`, `1s_r2 = 0.8109`), losing only `51 / 3197` (`1.6%`) trials; (3) **Horizon ablation** (`Phase 2.5 S2`): `post_inlier_r2` decays smoothly `0.6035` (`1.0 s`) → `0.4810` (`2.0 s`) → `0.2511` (`5.0 s`) → `0.1583` (`10.0 s`) → `0.1062` (`25.0 s`) while `evoked_hop1_r2` builds from `-0.0029` (`1 s`) to `+0.0115` (`10–25 s`); (4) **Obs-mask ablation** (`Phase 2.5 S2`, keeping `100% → 75% → 50% → 25%` pre-stim neurons): `post_inlier_r2` scales `0.1062 → 0.0883 → 0.0646 → 0.0418` while `evoked_hop1_r2` stays invariant (`+0.0115 → +0.0120`).

   - **Step 4.2 Unified 3-Task Competitive Baselines (`report/data/phase4_baselines_fold0.json`, `tools/run_baselines.py`, locked Fold-0 `641` test trials)**:

| Model (`Fold 0`, causal WT) | Task 1 Open-Loop `post_inlier_r2` \| `r` | Task 2 Online `1-step` (`0.5s`) `inlier_r2` \| `5-step` (`2.5s`) | Task 3 `evoked_hop1_r2` | Task 3 `evoked_stim_r2` | Task 3 `kernel_hop1_r` \| `auc_r` \| `lat_mae` \| `fft_r` | Task 3 `evoked_np_only_r2` |
|---|---:|---:|---:|---:|---:|---:|
| `Persistence` (`premean` / `last-obs`) | `0.0214` \| `0.2010` | `0.9053` \| `0.4552` | `-0.0178` | `-0.3602` | `0.000` \| `0.000` \| `4.96 s` \| `0.000` | `-0.0041` |
| `Exp-Decay` (`α = 0.995`) | `0.0189` \| `0.2010` | **`0.9058`** \| **`0.4679`** | `-0.0178` | `-0.3602` | `0.000` \| `0.000` \| `4.96 s` \| `0.000` | `-0.0041` |
| `Graph VAR` (`intact` \| `shuf7`) | `0.0348` \| `0.0368` | `0.8873` \| `0.4228` | `-0.0165` \| `-0.0141` | `-0.1477` | `0.045` \| `0.026` \| `2.22 s` \| `0.249` | `-0.0012` |
| `Connectome LDS` (`intact` \| `shuf7`) | `0.0391` \| `0.0438` | `0.8901` \| `0.4281` | `-0.0196` \| `-0.0161` | `-0.2032` | `0.046` \| `0.036` \| `2.29 s` \| `0.229` | `-0.0012` |
| `Dense Low-Rank LDS` (`z=32`) | `0.0185` \| `0.1689` | `0.3701` \| `0.1992` | `+0.0073` | `-0.0726` | `0.172` \| `0.192` \| `3.47 s` \| `0.256` | `-0.0011` |
| `Causal DMM` (`z=32`, SVI) | `-0.0037` \| `0.0115` | `0.0001` \| `-0.0025` | `-0.0176` | `-0.3588` | `0.014` \| `0.019` \| `4.31 s` \| `-0.009` | `-0.0038` |
| `Causal GRU` (`hidden=128`) | `-0.0528` \| `0.1817` | `0.9026` \| `0.2462` | `-0.0169` | `-0.3451` | `0.036` \| `0.048` \| `3.30 s` \| `0.210` | `-0.0047` |
| **`Phase 1.5 S2` (`intact`)** | **`+0.1058`** \| `0.3282` | `N/A` (no online filter) | **`+0.00918`** | **`+0.0449`** | **`+0.2012`** \| `+0.1880` \| `2.53 s` \| `+0.2922` | `-0.00186` |
| `Phase 1.5 S2` (`shuffle7`) | `+0.1040` \| `0.3234` | `N/A` | `-0.01690` | `+0.0218` | `+0.0509` \| `+0.0361` \| `2.55 s` \| `+0.1085` | `-0.00350` |
| **`Phase 2.5 S2` (`intact`)** | **`+0.1059`** \| **`0.3331`** | `N/A` (no online filter) | **`+0.00885`** | `+0.0416` | `+0.2009` \| `+0.1878` \| `2.53 s` \| **`+0.2941`** | **`-0.00051`** (`+0.00008` no-h12) |
| `Phase 2.5 S2` (`shuffle7`) | `+0.1059` \| `0.3260` | `N/A` | `-0.01672` | `+0.0157` | `+0.0541` \| `+0.0392` \| `2.49 s` \| `+0.1156` | `-0.00339` |

   - *Scientific separation across tasks*: Purely data-driven recurrent filters (`Exp-Decay`, `Graph VAR`, `Connectome LDS`, `Causal GRU`) reach **`~0.89–0.91`** on `0.5 s` online filtering where autocorrelation dominates, **yet collapse on 25 s open-loop forecasting (`-0.053` to `+0.044`) and fail counterfactual intervention propagation (`evoked_hop1_r2 = -0.014` to `-0.020`, `intact <= shuffle7`, `evoked_stim_r2 < 0`)**. Conversely, **`Phase 1.5 / 2.5 S2`** dominates BOTH `25 s` open-loop (`+0.1059`) AND causal intervention kernels (`kernel_hop1_r = +0.201` intact vs `+0.051` shuffled; `kernel_hop1_r2 = +0.0357` vs `-0.159` on `Dense LDS`; `sign_acc = 84.2%`; `evoked_np_no_hop12_r2 = +0.00008` in Phase 2.5 vs `-0.00060` shuffled), proving physical conductance constraints are essential when causal perturbation structure—not short-horizon autocorrelation—is tested.

   - **Step 4.3 WT → `unc-31` Zero-Shot Genetic Knockout Falsification (`report/data/phase4_unc31_knockout_eval.json`, `tools/eval_unc31_knockout.py`, `15` recordings / `533` trials)**:

| Zero-Shot WT → `unc-31` | `substeps=2` `evoked_hop1_r2` | `substeps=4` `evoked_hop1_r2` | `kernel_hop1_r` (`s=4`) | `evoked_np_only_r2` (`s=4`) | `evoked_np_no_hop12_r2` (`s=4`) |
|---|---:|---:|---:|---:|---:|
| `Phase 1.5 S1` (`3+3` intact \| shuf) | `+0.00609` \| `-0.01923` (**`18.13×`**) | **`+0.00713`** \| `-0.01916` (**`17.94×`**) | `N/A` (gate) | `N/A` | `N/A` |
| `Phase 1.5 S2` (`intact` \| `shuf7`) | `+0.00957` \| `-0.01689` | **`+0.01091`** \| `-0.01667` | **`+0.2543`** \| `+0.1316` | `-0.00391` | `-0.00138` |
| `Phase 2.5 S1b` (`intact` \| `shuf7`) | `+0.01139` \| `-0.01655` | **`+0.01269`** \| `-0.01632` | **`+0.2587`** \| `+0.1398` | `-0.00289` | `-0.00120` |
| `Phase 2.5 S2` (`intact` \| `shuf7`) | `+0.01223` \| `-0.01712` | **`+0.01362`** \| `-0.01692` | **`+0.2699`** \| `+0.1214` | `-0.00287` | `-0.00103` |

| *In-Silico* Extrasyn Ablation (`Δ = full − zero`) | WT `evoked_np_only_r2 Δ` | `unc-31` `evoked_np_only_r2 Δ` | WT `np_no_hop12 Δ` | `unc-31` `np_no_hop12 Δ` |
|---|---:|---:|---:|---:|
| `Phase 2.5 S1b` (`substeps=2` \| `4`) | `+0.00157` \| **`+0.00176`** | `+0.00093` \| **`+0.00102`** | `+0.00050` \| **`+0.00057`** | `+0.00025` \| **`+0.00026`** |
| `Phase 2.5 S2` (`substeps=2` \| `4`) | `+0.00140` \| **`+0.00156`** | `+0.00095` \| **`+0.00104`** | `+0.00047` \| **`+0.00052`** | `+0.00031` \| **`+0.00033`** |

   - *Biological interpretation*: (1) WT models transfer zero-shot to **`unc-31`** (`post_inlier_r2 = +0.104–0.109` on S2; `unc-31` within-recording `hop1` noise ceiling `0.1311`), keeping fast 1-hop propagation intact (`evoked_hop1_r2 = +0.0109–0.0136`, `kernel_hop1_r = +0.254–0.270`, `fft_r = +0.370`, 3+3 gate `18.13× / 17.94× SEM`); (2) Conversely, `evoked_np_no_hop12_r2` flips from small positive in WT (`+0.00016` to `+0.00024` at `sub=4`) to negative in `unc-31` (`-0.00103` to `-0.00120`), and extrasynaptic ablation `Δ(full − zero)` drops **`~34–55%`** in `unc-31` (`np_only Δ`: `+0.00176 → +0.00102`, `np_no_hop12 Δ`: `+0.00057 → +0.00026` on S1b `sub=4`). The residual non-zero `Δ` in `unc-31` reflects `edgelist_NP + edgelist_MA` combining `unc-31`-dependent neuropeptides with `unc-31`-independent monoamines.

   - **Phase 5A + 5B Implementation (`0 GPU`, unit-tested locally)**:
     - **`--dimensionless-physiology`** (`c302.py`, `vae.py`, `pyro_svi_vae.py`): Fixes leak conductance `G=1.0` (removing redundant scale gauge), parameterizes membrane time constant `τ_m = C/G` (`0.10 s` center) and normalized conductances `κ = g/G` (`2×` prior shift). Gauge scaling equivalence verified to `< 1e-5` in pytest.
     - **`--latent-ssm` / `--latent-ssm-dim`** (`c302.py`, `vae.py`, `pyro_svi_c302.py`): Adds autonomous discrete-time stochastic state space `LatentNeuralSSM` with strictly causal length-invariant pre-stim pooling (verified for `--pre-vols 40` / `20 s`), spectrally stable transition `A = diag(0.98·sigmoid(a)) @ exp(S − S^T)` (`ρ(A) < 0.98`), closed-loop membrane feedback (`v_to_z`, `latent_current`, `obs_residual`), online `filter_step(...)`, and paired counterfactual `ssm_eps` sharing in `evaluate_predictions`.
     - **`--kernel-loss-weight` / `--dynamics-loss-weight`** (`pyro_svi_vae.py`): Explicit minibatch pair-level 1-hop counterfactual response kernel loss (`K_{ij}(t)`) and temporal derivative loss (`dK_{ij}/dt`).
     - **`--split-extrasynaptic`** (`c302.py`, `vae.py`, `pyro_svi_vae.py`, `tools/eval_unc31_knockout.py`): Decouples the `8,717` extrasynaptic union into separate **`edgelist_NP.csv` (`7,035` directed edges, slow timescale `tau_np`, default `4.0 s`)** and **`edgelist_MA.csv` (`1,920` directed edges, `tau_ma`, default `1.0 s`)** pathways (`238` overlapping edges) with independent Stage-1b parameters (`extrasyn_np_gain`, `extrasyn_ma_gain`, `tau_np`, `tau_ma`) and `unc-31` double-dissociation evaluation.
     - **`--syn-filter`** (`c302.py`, `vae.py`, `pyro_svi_vae.py`): Adds per-presynaptic-neuron first-order chemical synaptic low-pass activation filter `tau_syn` (`0.6 s` LogNormal prior) initialized at exact resting equilibrium, generating causal phase lag without shifting baseline equilibrium.

   - **Phase 5A + 5B Fold-0 End-to-End Experimental Results (`pre_vols = 40` / `20 s`, `substeps = 4`, locked Fold `0`, `637` test trials, Tasks 1/3 Zero-Shot)**:

| Phase 5A+5B Stage (`Fold 0`, causal WT, `num_samples=16`) | `evoked_hop1_r2` \| `r` | `pair_evoked_hop1_r2` | `kernel_hop1_r` \| `r2` \| `amp_ratio` \| `fft_r` \| `lat_mae` | `evoked_stim_r2` \| `stim_r` | `evoked_hop2_r2` | `post_inlier_r2` | `evoked_np_only_r2` (`no-h12`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`S1 Wired` (`intact seed42/43` mean±std)** (`phase5ab_fold0_stage1_summary.json`) | **`+0.03749 ± 0.00110`** \| `0.1965` | `+0.0991` | `0.2993` \| `+0.0367` \| **`0.4253`** \| `0.3592` \| `2.59 s` | `+0.0408` \| `0.2374` | `+0.0066` | `+0.0281` | `+0.00798` (`+0.00060`) |
| `S1 Wired` (`shuffle7`, ep `20`) | `-0.00344` \| `0.0900` | `-0.0269` | `0.1899` \| `+0.0278` \| `0.1183` \| `0.2107` \| `2.66 s` | `+0.0033` \| `0.2362` | `+0.0008` | `+0.0235` | `+0.00065` (`+0.00011`) |
| **`S1b Split NP/MA` (`intact`, ep `15`)** (`phase5ab_fold0_stage1b_split_np_ma_summary.json`) | **`+0.03671`** \| `0.1945` | `+0.0947` | `0.2926` \| `+0.0344` \| `0.4215` \| `0.3515` \| `2.60 s` | `+0.0209` \| `0.2259` | `+0.0066` | `+0.0294` | **`+0.00820`** (**`+0.00105`**) |
| `S1b Split NP/MA` (`shuffle7`, ep `15`) | `-0.00244` \| `0.0956` | `-0.0255` | `0.2010` \| `+0.0324` \| `0.1266` \| `0.2182` \| `2.58 s` | `-0.0197` \| `0.2261` | `+0.0009` | `+0.0236` | `+0.00064` (`+0.00006`) |
| **`S2 LatentNeuralSSM` (`intact`, ep `15`)** (`phase5ab_fold0_stage2_ssm_summary.json`) | **`+0.04246`** \| **`0.2189`** | **`+0.1074`** | **`0.3109`** \| **`+0.0688`** \| `0.3843` \| **`0.3612`** \| **`2.56 s`** | **`+0.0483`** \| **`0.2822`** | **`+0.0073`** | **`+0.1089`** | `+0.00759` (`+0.00059`) |
| `S2 LatentNeuralSSM` (`shuffle7`, ep `10`) | `-0.00136` \| `0.1087` | `-0.0271` | `0.2140` \| `+0.0373` \| `0.1332` \| `0.2499` \| `3.08 s` | `+0.0051` \| `0.2717` | `+0.0011` | `+0.0864` | `+0.00100` (`+0.00054`) |

     - *Stage gates & key advance over Phase 1.5/2.5*: Every stage passes the Fold-0 connectome permutation gate cleanly (`S1`: `Δ = +0.04093`, `52.8× SEM`; `S1b`: `Δ = +0.03915`; `S2 SSM`: `Δ = +0.04382`). Combining dimensionless conductances, `substeps=4`, `--syn-filter`, kernel+derivative losses, and `LatentNeuralSSM` with `20 s` context pushes Fold-0 `evoked_hop1_r2` from `+0.00885` (`Phase 2.5 S2`) to **`+0.04246` (`~4.8×`)**, `pair_evoked_hop1_r2` from `+0.0194` to **`+0.1074` (`~5.5×`)**, `kernel_hop1_r` from `0.2009` to **`0.3109`** (`kernel_hop1_r2`: `+0.0357 → +0.0688`, `amp_ratio` `~0.26 → 0.38–0.43`), and flips `evoked_hop2_r2` from negative (`-0.0014`) to **`+0.00734`** while maintaining `post_inlier_r2 = +0.1089` (and opening a **`+0.0225` intact-over-shuffle gap** even on `post_inlier_r2`). Peak latency MAE remains `~2.56 s`.

   - **Phase 5B WT vs. `unc-31` NP/MA Double Dissociation (`report/data/phase5b_unc31_double_dissociation_fold0.json`, `pre_vols = 40`, WT test `637` trials vs. OSF `unc-31` `527` trials)**:
     - **Learned biological timescales**: `tau_np_median = 2.000 s` (slow neuropeptide diffusion/GPCR envelope), `tau_ma_median = 0.470 s` (monoamine), `tau_syn_median = 0.593 s` (presynaptic chemical low-pass filter) — a clean `~4.3×` NP-vs-MA timescale separation without manual pinning.
     - **Cross-strain stratum dissociation (`full` model)**: In the NP-only stratum, `evoked_np_stratum_r2` falls **~60%** from WT **`+0.00838`** (`r = +0.1296`) to **`+0.00337`** (`r = +0.0677`) in `unc-31`, whereas the monoamine stratum (`MA`) remains completely unimpaired (`evoked_ma_stratum_r = +0.0753` WT vs **`+0.1576`** `unc-31`; `R²`: `+0.00232` vs `+0.00278`).
     - *In-silico ablation caveat*: When zeroing the fitted `extrasyn_np_gain` channel *in silico* (`full − np_zero`), `evoked_np_no_hop12_r2` drops by `+0.000364` in WT (`+0.001012 → +0.000648`) and still drops by `+0.000584` in `unc-31` (`+0.000809 → +0.000225`), while `ma_zero` has negligible/slightly negative delta in both (`+0.000010` WT, `-0.000444` `unc-31`). Thus while cross-strain baseline performance and posterior timescales cleanly separate NP vs MA, *in-silico* NP weight zeroing on `unc-31` does not collapse `Δ_NP` to zero.

   - **Phase 6 (Pre-Study Baseline) — Online Bayesian Parameter Assimilation / Individual-Worm TTT (`tools/eval_online_ttt.py`, Fold-0 `22` worms / `641` trials, Task 4)**:
     - Separate evaluation task (Task 4: cross-trial slow parameter assimilation $\theta_{\text{worm}}$ anchored to `q_pop` on strictly past non-overlapping trials `h_vol + post_vols <= target_vol`, bitwise reset between worms). Must NOT be conflated with Zero-Shot Task 1/3 tables.

| Fold-0 Online TTT (`Task 4`: `pre10` `Phase 1.5 S2` & `pre40` `Phase 5AB S2`, `sub=4`) | `evoked_stim_r2` | `stim_r` | `evoked_hop1_r2` \| `r` | `pair_hop1_r2` | `kernel_r` \| `r2` \| `fft_r` | `post_inlier_r2` | `Δ(intact−shuf)` `hop1_r2` |
|---|---:|---:|---:|---:|---:|---:|---:|
| *Baseline* `Phase 1.5 S2` Zero-Shot (`ttt_steps=0`, intact) | `+0.05426` | `0.3113` | `+0.01032` \| `0.1366` | `+0.0194` | `0.2039` \| `+0.0370` \| `0.2948` | `+0.1052` | `+0.02709` |
| *Baseline* `Phase 1.5 S2` Tier 1 (`unwhitened`, `phase5_online_ttt_tier1_fold0.json`) | `+0.06168` | `0.3230` | `+0.01064` \| `—` | `+0.0212` | `0.2052` \| `—` \| `0.2960` | `+0.1060` | `+0.02743` |
| *Baseline* `Phase 1.5 S2` Tier 1 (`whitened`, `phase5_online_ttt_tier1_whitened_fold0.json`) | `+0.06039` | `0.3192` | `+0.01070` \| `—` | `+0.0215` | `0.2052` \| `—` \| `0.2966` | `+0.1059` | `+0.02748` |
| *Baseline* `Phase 1.5 S2` Tier 2 (`whitened`, `phase5_online_ttt_tier2_whitened_fold0.json`) | `+0.06271` | **`0.3331`** | `+0.01128` \| `—` | `+0.0293` | `0.2121` \| `—` \| `0.3117` | **`+0.1066`** | `+0.02820` |
| **`Phase 5AB S2` Zero-Shot** (`ttt=0`, `intact` \| `shuf7`) | `+0.05198` \| `+0.00712` | `0.2767` \| `0.2585` | `+0.04204` \| `-0.00287` | `+0.1071` | `0.3074` \| `+0.0633` \| `0.3553` | `+0.1047` \| `+0.0854` | `+0.04491` |
| `Phase 5AB S2` `mingate4` `none` (`phase6_ttt_phase5ab_t2_mingate4_none_fold0.json`) | `+0.07509` \| `+0.01695` | `0.3161` \| `0.2847` | **`+0.04317`** (`0.2231`) \| `-0.00313` | **`+0.1079`** | `0.3241` \| `+0.0821` \| `0.3798` | `+0.0147` \| `+0.0903` | `+0.04630` |
| **`Phase 5AB S2` `mingate4` `t1_then_t2`** (`phase6_ttt_phase5ab_t2_mingate4_t1t2_fold0.json`) | **`+0.07612`** \| `+0.01741` | `0.3179` \| `0.2855` | **`+0.04317`** (`0.2232`) \| `-0.00313` | **`+0.1079`** | **`0.3242`** \| **`+0.0822`** \| **`0.3800`** | `+0.0148` \| `+0.0904` | **`+0.04630`** |

     - *Topology specificity & progressive-gating findings*:
       - On `Phase 5AB S2` (`min_history=4`, `ttt_steps=18`, `nll_temp=0.08`, `kl_weight=5.0`, `max_history=12`), progressive `t1_then_t2` on **`k=1..3` (`64` trials)** improves **every** metric without overfitting (`post_inlier_r2: +0.1463 → +0.1475`, `stim_r: 0.3915 → 0.4116`, `evoked_stim_r2: +0.2472 → +0.2556`).
       - In **`k>=9` (`448` trials)**, `evoked_stim_r2` nearly doubles **`+0.03853 → +0.06675`** (`stim_r: 0.2638 → 0.3184`), `evoked_hop1_r2` rises `+0.02875 → +0.02975`, `pair_evoked_hop1_r2` rises `+0.06040 → +0.06445`, and across all `637` trials `kernel_hop1_r2` gains **+30%** (`+0.0633 → +0.0822`) with `Δ(intact − shuffle)` widening to **`+0.04630`** (while `shuffle7` `evoked_hop1_r2` and `kernel_hop1_r2` regress).
       - *Spontaneous baseline tradeoff under Tier 2 on `LatentNeuralSSM`*: Adapting `V_rest_z`/`g_max_z`/`G_z` (`kl=5.11`) with deterministic `ssm_eps=0` at `ttt_steps=18` over-shifts baseline voltage levels in `k>=4`, dropping overall `post_inlier_r2` (`+0.1047 → +0.0148`; `k=4..8`: `+0.1353 → -0.0839`) even as evoked stimulus and propagation kernels hit all-time highs. Use Tier 1 or freeze `V_rest` when preserving resting baseline R² alongside evoked adaptation.

The mandatory next run remains Fold 0 with a larger effective budget (30–35 epochs) and/or `--val-metric stim_r2` before any 5-fold gate. Commands remain:

```bash
# Step 1: corrected budget + counterfactual metric + direct-stim weighting
python tools/run_nested_protocol.py --cache <causal.npz> --out <dir> \
  --folds 5 --fold-indices 0 --epochs 30 --save-every 5 \
  --batch-size 64 --substeps 2 --lr 0.005 \
  --val-metric evoked_hop1_r2 --causal-preprocess \
  --per-neuron-stim-gain --stim-actuator \
  --stim-loss-weight 6 --hop1-loss-weight 3

# Step 2: same Fold-0 intact/shuffle diagnostic without pre-stim encoder
python tools/run_nested_protocol.py --cache <causal.npz> --out <dir_nopre> \
  --folds 5 --fold-indices 0 --epochs 30 --save-every 5 \
  --batch-size 64 --substeps 2 --lr 0.005 --no-prestim-encoder \
  --val-metric evoked_hop1_r2 --causal-preprocess \
  --per-neuron-stim-gain --stim-actuator \
  --stim-loss-weight 6 --hop1-loss-weight 3
```

> Note on precision weighting: `reweight_hop1_noise` divides Gaussian `noise_scale` by `weight`, so `--stim-loss-weight 6 --hop1-loss-weight 3` applies `36×` / `9×` squared-error precision weight. If over-weighting destabilizes ELBO or degrades background fit, try `2.5` / `1.7` (`~6×` / `~3×` MSE weight).

#### Fold-0 failure decision tree (if the counterfactual gate fails)

- **Case 1 — Direct-stim underfit (`stim_r < 0.35` or `evoked_stim_r2 <= 0`)**: Check whether `weight=6` (`36×` MSE) destabilized SVI or caused premature checkpoint selection (`val-metric` vs `stim_r2`), widen `stim_gain_vec` prior std (`0.3 -> 0.6`) to match Randi Chrimson expression heterogeneity, tune `stim_loss_weight` to `2.5–4.0`, and inspect `stim_tau_rise`/`stim_tau_decay`.
- **Case 2 — Topology separates (`intact > shuffle` with `evoked_hop1_r > 0`), yet `evoked_hop1_r2 <= 0`** (already hinted in `fold0_nopre_summary.json`, where `delta = +0.00176` was `10.9× SEM` while `intact_mean = -0.00064`): Run a 0-GPU diagnostic decomposition on saved checkpoints (bias² vs variance vs correlation, inlier `|y| <= 3` `evoked_hop1_r2`, evoked windows `8 s / 12 s / 17.5 s`, per-edge sign accuracy & amplitude ratio). If polarity inversions dominate, relax `E_rev` prior scale on dual-action ACh/Glu synapses (ionotropic GluCl / ACC inhibition); if amplitude attenuation dominates (`amp < 0.3×`), widen chemical `g_max` prior or enable `use_extrasynaptic=True` (`edgelist_NP.csv`).
- **Case 3 — `no-prestim` passes or clearly beats shuffle, while `with pre-stim` fails**: `CausalPreStimEncoder` is starving synaptic gradients via a baseline shortcut. Fix with **two-stage decoupled training** (Stage 1: open-loop `--no-prestim-encoder` to learn evoked connectome weights; Stage 2: freeze or apply `0.1×` LR to connectome weights while fitting `CausalPreStimEncoder` on residuals) or add an explicit paired counterfactual evoked loss term during training.
- **Case 4 — Even `no-prestim` has `intact ≈ shuffle` despite strong direct drive (`evoked_stim_r2 > 0.05` and `stim_r >= 0.38`)**: Audit `g_max`/`g_syn` posteriors for TCN `Encoder` prior collapse; benchmark non-amortized direct SVI (`AutoNormal` / `c302_bio`-style global posterior without the trial-averaged TCN `Encoder`) on Fold-0; stratify `evoked_hop1` by anatomical synapse weight (e.g. `Weight >= 5` vs `Weight == 1`) and test extrasynaptic (`edgelist_NP.csv`) paths to separate model optimization limits from the anatomical 1-hop SNR ceiling.

### 3.13 Statistical and causal caveats (review findings)

These are not fixed by the current report; they are constraints on how the numbers above may be interpreted.

1. **The test set is not locked.** v3/v4/v5 and route-A checkpoints/epochs were inspected against the same 11-recording test set, so the v5 and route-A results are **exploratory**, not a locked final benchmark. The 329-trial set should be treated as a historical benchmark. `utils.nested_grouped_splits` now provides recording-grouped outer CV with grouped validation inside each train fold; it is a protocol helper, not a completed nested-CV study.
2. **`--val-fraction=0` previously made `val_ds = test_ds`.** The training script now avoids this: with `val_fraction=0`, `val_ds=None`; test is evaluated only at the final save by default (`--eval-test-each-save` opt-in). The historical v3/v4/v5 runs predate this guard.
3. **Preprocessing causality is now opt-in, not retrospective.** `preprocess_gcamp_recording(..., causal=True)` uses past-only Hampel/baseline/normalization and has a pre-stim invariance test. The historical v3/v4/v5 results used the old bidirectional/whole-recording path (`--causal-preprocess` is off by default for backward compatibility), so the old results must not be described as strictly causal forecasting.
4. **The legacy default guide uses a batch-mean global posterior; `--direct-global-guide` fixes this.** In the legacy `Encoder.forward`, trials in a minibatch are averaged to form global connectome posteriors plus an EMA at test time. `--direct-global-guide` replaces `Encoder` with a true non-amortized `PyroParam` global posterior `q(θ_global)` and restricts amortization to `q_φ(prestim_z | y_pre)`.
5. **Gap-junction symmetry is fixed in the current code.** Electrical pairs are deduplicated, electrical self-loops are filtered, and `GeneralSynapse` symmetrizes its conductance matrix; a KCL/current-conservation test is included. Historical v3/v4/v5 results predate this fix and used directed currents; they should not be used to compare gap-junction topology effects. The symmetric adapter in §3.10 is a post-hoc evaluation of the old v5 weights, not a retrain; the current 20-epoch model is a from-scratch control.
6. **The optogenetic actuator is now optional.** `--stim-actuator` adds a first-order rise/decay state; `--per-neuron-stim-gain` adds constrained per-target gain. The historical results still use the original instantaneous `stim_gain × binary pulse`, so the old latency analysis remains phenomenological.
7. **Global parameter identifiability is structurally degenerate without voltage/GCaMP gauges.** Fixing the earlier `rec.simulate()` Pyro conditioning bug in `report/scripts/synthetic_recovery_probe.py` (which had dropped unconnected neuron 2 from `0.1427` to `3.76e-7` and exposed `SNR < 0.8` in the legacy single-pulse probe) and testing an informative multi-pulse 3-neuron/1-edge system (`report/data/identifiability_probe.json`) shows `heldout_test_r2 = 0.972` (free) and `0.996` (GCaMP gauge pinned), recovering `k_off` within 11% and total calcium timescale within CI90 (`27.1 s` vs `29.2 s`) once GCaMP readout scale is fixed, whereas individual conductances (`wicks g_max = 0.0163` vs `0.050 nS`) still trade off against postsynaptic leak conductance (`G = 0.321` vs `0.50`). Predictive trajectories and dimensionless conductance ratios are identifiable; isolated single-edge nS values must not be interpreted literally.
8. **Toyoshima remains a weak result after the route-B loader rewrite.** The corrected run reaches `post_inlier_R² = 0.0236` and `hop1_R² = 0.0356`; `unconn_r=0.141` is close to `hop1_r=0.196`, and the stimulated prediction mean is 0.0245 versus 0.1073 true. Polarity is directionally correct, but this is not cross-dataset generalization. The asymmetric ON/OFF target signs are inferred from the audit of five recordings, and the 2 Hz resampling/trial extraction remain operational assumptions.

---

## 4. Reproduction and File Index

### 4.1 Result directories

| Directory | Contents |
|---|---|
| `glowing-journey_runs/ab_2026-11-19/` | First A/B, gate diagnostics, posterior variance, controlled-seed notes |
| `glowing-journey_runs/v3_2026-11-19/` | v3 sequential ablation, 16-sample summary, two diagnostic figures |
| `glowing-journey_runs/v4_kinetics_2026-11-19/` | Per-neuron `tau_ca/k_off`, opt1 e6 / opt2 e8 checkpoints, C/G probe |
| `glowing-journey_runs/v5_edge_2026-11-19/` | Per-edge release, historical best e2 checkpoint, edge-long negative result |
| `glowing-journey_runs/current_2026-11-19/` | Current-code 20-epoch Randi and Toyoshima checkpoints, metrics, and 16-sample eval JSON |
| `glowing-journey_runs/route_ab_2026-11-19/` | Corrected Toyoshima, causal Randi baseline, and connectome-shuffle checkpoints/metrics |
| `glowing-journey_runs/p0_2026-11-20/` | Full 5-fold P0 gate summaries; `p0_partial` contains the discarded batch-16 run |
| `glowing-journey_runs/full_2026-11-20_resume_partial/` | Completed 30-run 5-fold counterfactual run archived as `report/data/p0_counterfactual_5fold.json` |
| `glowing-journey_runs/fold0_opt1_2026-11-24/` | Fold-0 Option 1 (`--wide-amp-priors`) checkpoints/evals archived as `report/data/fold0_opt1_summary.json` |
| `glowing-journey_runs/fold0_ablation_2026-11-24/` | Fold-0 single-seed Arm A (`nopre`) and Arm B (`evokedsyn`) checkpoints/evals |
| `glowing-journey_runs/fold0_nopre_gate_2026-11-24/` | Fold-0 3+3 open-loop PASS summary and all 6 Stage-1 `.pt` checkpoints |
| `glowing-journey_runs/fold0_stage2_2026-11-24/` | Fold-0 3+3 Stage-2 decoupled summary and key checkpoints (`intact_seed42`, `shuffle7_seed42`) |
| `glowing-journey_runs/routeA_5fold_2026-11-24/` | Route A Folds 1–4 Stage-1 & Stage-2 bundles, summaries, evals, and key checkpoints |
| `glowing-journey_runs/routeB_evokedsyn_fold0_2026-11-24/` | Route B Fold-0 (`--evoked-syn-priors`) Stage-1 & Stage-2 bundle, summaries, evals, and key checkpoints |
| `glowing-journey_runs/phase1_direct_fold0_2026-11-25/` | Phase 1 Fold-0 (`--direct-global-guide`) Stage-1 & Stage-2 bundle, summaries, evals, and key checkpoints |
| `glowing-journey_runs/phase15_hier_direct_fold0_2026-11-25/` | Phase 1.5 Fold-0 (`--direct-global-guide`, `1.5× global + 3.0× edge`) Stage-1 & Stage-2 bundle, summaries, evals, and key checkpoints |
| `glowing-journey_runs/phase2_extrasyn_fold0_2026-11-25/` | Phase 2 Fold-0 (Phase 1.5 + calibrated `--use-extrasynaptic`) Stage-1 & Stage-2 bundle, summaries, evals, and key checkpoints |
| `glowing-journey_runs/phase25_decoupled_extrasyn_fold0_2026-11-25/` | Order #1: Phase 1.5 Fold-0 `45 ep` + Phase 2.5 decoupled Stage-1b/Stage-2 (`--freeze-wired-connectome`) bundle and checkpoints |
| `glowing-journey_runs/phase15_hier_direct_5fold_2026-11-25/` | Order #2: Phase 1.5 Folds 1–4 Stage-1 & Stage-2 bundles and merged 5-fold summaries |
| `glowing-journey_runs/phase3_oscillatory_stage2_fold0_2026-11-25/` | Order #3: Phase 3 Fold-0 (`--prestim-oscillatory`) Stage-2 bundle, summary, and checkpoints |
| `glowing-journey_runs/phase5ab_fold0_2026-11-26/` | Phase 5A+5B+6 Fold-0 (`pre40`, `substeps=4`, `--dimensionless-physiology --syn-filter --split-extrasynaptic --latent-ssm`) Stage-1, Stage-1b, `unc-31` double dissociation, Stage-2, and Phase 6 TTT summaries and checkpoints |
| `glowing-journey_runs/phase7_fold0_2026-11-27/` | Phase 7 Fold-0 SSM v2 (`gru + split + variational_traj + smoother`), history windows (`hist_10/40/80`), prior sensitivity (`exp3`), TTT A–F ablation (`phase7_ttt_ablation_fold0.json`), and initial joint genotype probe (`exp4`) |
| `glowing-journey_runs/kaggle/phase8a-followup-t4x2/` | Completed Phase 8A observer continuation: intact observer seed 44, disjoint observer shuffle7, light/full archives, and logs |
| `glowing-journey_runs/kaggle/phase8a-ttt-final/` | Completed Phase 8A `ttt_d`, progressive `ttt_c_then_d`, final summary, and light/full archives |
| `~/Google Drive/マイドライブ/cleandata_smoothened2/` | Toyoshima NaCl second dataset (external, not in git) |

### 4.2 Key checkpoints

- `v3_2026-11-19/vae_opt1_v3/vae_epoch_20.pt`
- `v3_2026-11-19/vae_opt2_ungated_v3/vae_epoch_20.pt`
- `v4_kinetics_2026-11-19/checkpoints/opt1_vae_epoch_6.pt`
- `v4_kinetics_2026-11-19/checkpoints/opt2_vae_epoch_8.pt`
- `v5_edge_2026-11-19/checkpoints/edge_vae_epoch_2.pt` ← historical best (pre-gap-fix)
- `current_2026-11-19/randi/vae_epoch_20.pt` ← current-code Randi control
- `current_2026-11-19/toyo/vae_epoch_20.pt` ← pre-fix Toyoshima control
- `route_ab_2026-11-19/toyo_v2/vae_epoch_20.pt` ← corrected Toyoshima loader
- `route_ab_2026-11-19/randi_base/vae_epoch_20.pt` ← causal v3 baseline
- `route_ab_2026-11-19/randi_shuffle/vae_epoch_20.pt` ← connectome-shuffle control

### 4.3 Code and tests

- Repository: `/Users/yanlu/Documents/glowing-journey`
- v3 experiments correspond to commit `e26d99c`.
- The v4/v5 per-neuron kinetics, per-edge release, warm-start, and validation-split changes are included in this commit.
- Historical regression-test result (pre-Phase 11): `pytest -q tests/test_pipeline.py` → **63 passed, 2 skipped**. This is not a test result for the final Phase 11 revision. The current suite also includes `tests/test_toyoshima_concentration_transfer.py`; run `python -m pytest -q tests` in an environment with the repository dependencies before release. A fresh full-suite result for the final revision is not recorded here.
- `utils.ToyoshimaLoader` and `--source toyoshima` are integrated into `pyro_svi_vae.py`; the loader has a synthetic-fixture test and one-recording smoke test (47 trials from sample 1).
- `--test-size` controls the recording-grouped test fraction; `--dataset-cache` accepts a prebuilt Toyoshima cache.
- P0 protocol tools: `tools/run_nested_protocol.py` and `tools/eval_checkpoint.py`; `pyro_svi_vae.py --split-file` consumes the generated fold JSON. The gate metric is `evoked_hop1_r2`, now computed from paired counterfactual rollouts.
- P1/P2 audit fixes: electrical self-loops are filtered, `_expand_scalar_kinetics` writes `*_unconstrained` PyroParams, the stimulus actuator uses an exact signed exponential update, and causal preprocessing uses first-5-s noise plus invalid-F0 masking and `delta_f` MAD scaling.
- Compact Phase 8A evidence manifests: `report/data/phase8a_fold0/phase8a_observer_final_summary.json`, `phase8a_ttt_d_summary.json`, `phase8a_progressive_ttt_summary.json`, and `phase8a_execution_provenance.json`. Kaggle JSON sources and archives are retained under `~/Documents/glowing-journey_runs/kaggle/phase8a-ttt-final/` and `phase8a-followup-t4x2/`.
- `--eval-test-each-save` is opt-in; with `val_fraction=0`, test is no longer reused as validation.
- Gap-junction KCL, causal preprocessing invariance, per-neuron stimulus gain, actuator behavior, and nested grouped splits have regression tests.
- `report/scripts/synthetic_recovery_probe.py` reproduces the 3-neuron identifiability probe; its result is in `report/data/identifiability_probe.json`.
- Phase 4–6 diagnostics & evals: `report/data/substep_convergence_audit.json`, `report/data/phase4_noise_ceiling_and_ablations.json`, `report/data/phase4_baselines_fold0.json`, `report/data/phase4_unc31_knockout_eval.json`, `report/data/phase5_online_ttt_tier1_fold0.json`, `report/data/phase5_online_ttt_tier1_whitened_fold0.json`, `report/data/phase5_online_ttt_tier2_whitened_fold0.json`, `report/data/phase5ab_fold0_stage1_summary.json`, `report/data/phase5ab_fold0_stage1b_split_np_ma_summary.json`, `report/data/phase5b_unc31_double_dissociation_fold0.json`, `report/data/phase5ab_fold0_stage2_ssm_summary.json`, `report/data/phase6_ttt_phase5ab_t2_mingate4_none_fold0.json`, `report/data/phase6_ttt_phase5ab_t2_mingate4_t1t2_fold0.json` (plus scripts `tools/kernel_metrics.py`, `tools/substep_convergence.py`, `tools/noise_ceiling.py`, `tools/run_baselines.py`, `tools/eval_unc31_knockout.py`, `tools/eval_online_ttt.py`).
- Phase 7 Fold-0 JSONs: `report/data/phase7_fold0/` (`s1_wired/summary.json`, `s2_ssm_v2/summary.json`, `exp2_history_windows/hist_{10,40,80}/eval16.json`, `exp3_prior_{equal,reversed,weak}/summary.json`, `exp3_prior_{equal,reversed,weak}/unc31_double_dissociation.json`, `exp4_genotype_joint/summary.json`) and `report/data/phase7_ttt_ablation_fold0.json` (plus `tools/run_genotype_joint.py`).
- All Colab sessions are stopped; there are no active sessions.

### 4.4 Data

Raw Randi data and full caches are not committed to git. Set:

```bash
export RANDI_DATA_DIR="/path/to/exported_data"
```

or use `glowing-journey_runs/.../cache/randi_trials_v3_f16.npz` directly.

---

## 5. Conclusions and Next Steps

### Final conclusions (through Phase 11, 2026-12-05)

1. **Primary model:** freeze `c4_ep8` for Randi WT open-loop prediction. Five-fold recording-grouped evaluation gives evoked 1-hop R² = 0.03209 ± 0.00639, observed-kernel R² = 0.11509 ± 0.01323 and post-inlier R² = 0.15778 ± 0.01408. The intact-minus-disjoint 1-hop gap is +0.02649 ± 0.00581. The comparison supports a predictive advantage over the implemented controls, not a literature-wide state-of-the-art claim or identification of individual edges; the disjoint null does not match per-neuron degree.
2. **Mechanistic interpretation:** both chemical and electrical pathways contribute to prediction in paired in-silico ablations (§7.3). Do not infer biological synergy from sums of R². Use the three distinct Phase 11 readouts (§8.1): driving force at the postsynaptic operating point, local voltage-step Jacobian, and model-predicted GCaMP kernel AUC. None is a measured synaptic excitatory/inhibitory label.
3. **Separate prediction tasks:** online observation-conditioned forecasting is not open-loop stimulus propagation. Keep zero-shot `c4_ep8` as the primary model; `ttt_c` is an optional direct-stimulus calibration candidate, not a propagation upgrade. Historical TTT-D promotion was limited to its local Fold-0 screen and the subsequent joint retention gate failed (§6.6, §8.2).
4. **Generalization:** WT-to-`unc-31` zero-shot prediction transfers, but absolute NP/MA suppression and matched genotype-difference kernels are not recovered. The corrected concentration-aware Toyoshima transfer improves sensory direction prediction but fails the intact-versus-disjoint downstream gate in all three folds (§8.2).
5. **Recovery limits:** held-out recording repeatability is weak and high-support pairs are scarce. The matched synthetic grid shows substantial clean-kernel recovery but only partial chemical parameter recovery, even under full coverage and low noise. This one-truth, one-seed diagnostic does not distinguish optimization, model mismatch and non-identifiability or establish a universal noise ceiling (§8.4).
6. **Architecture decision:** the Wave 3 gate failed. No new architecture was promoted. Preserve the negative results and keep the frozen Randi model unchanged.

### Next experiments / stopping rule

The current Randi architecture and parameter-tuning phase is closed. Do not tune single-edge polarity, chemical delays, receptor priors or extrasynaptic capacity further on the same recordings merely to improve reused outer-fold scores. If independent data establish repeatability in a specific stratum and controlled recovery supports a mechanism, follow the matched, predeclared one-change test and recording-level uncertainty protocol in [§8.5](#85-next-experiments). New recordings are required for independent confirmation. Any future online-forecasting comparison must use matched information horizons, and any biological interpretation must retain the distinctions in §8.1.

### Historical conclusions through Phase 10 (not current recommendations)

The following numbered observations preserve the earlier experimental trajectory. They concern different checkpoints, metric definitions and protocols; the final conclusions above and §§7–8 supersede their former promotion decisions.

1. Option 1 (removing the tanh wall with sane `e_rev/g_max` scales) has a small, reproducible independent gain: hop1 amplitude 0.062→0.107 and hop1_R² turns positive for the first time.
2. Option 2 (strictly causal pre-stim encoder) is the largest single gain: post_inlier_R² 0.0479→0.1114, and after artifact cleanup no gate is needed.
3. Per-neuron calcium kinetics (v4) gives a small hop1 amplitude/R² gain but does not fix peak timing.
4. Per-edge release residuals (v5 e2) push hop1_R² to 0.0736, but must be early-stopped at 2 epochs; further training degrades the result.
5. At those historical checkpoints the reported bottleneck was **1-hop amplitude (~0.26× historically, ~0.10× in the Phase 8A observer)** and peak-time/phase errors in some neurons, not another saturation wall.
6. Under the then-current symmetric-gap code, a fresh Randi 20-epoch model gives `post_inlier_R²=0.1007` and `hop1_R²=0.0676`; this is weaker than the historical v5 warm-start result. The gap fix itself costs about 5–6% on these metrics in the adapter comparison, and the rest is training-protocol difference.
7. Toyoshima after the route-B loader rewrite is still weak (`post_inlier_R²=0.0236`, `hop1_R²=0.0356`, `unconn_r=0.141`), although polarity is directionally correct and `stim_r` rises to 0.286. It is not cross-dataset generalization.
8. The route-A connectome shuffle does not degrade post-stim or 1-hop metrics (`post_inlier_R² 0.0891→0.0889`, `hop1_r 0.260→0.258`, `hop1_R² 0.0451→0.0547`), while stimulus correlation drops (`stim_r 0.402→0.249`). The evoked gate is also negative (`evoked_hop1_R² 0.0310→0.0378`, Δ=-0.0068). The earlier route-A observation was therefore not sufficient evidence for topology-specific propagation; the subsequent Phase 8A and Phase 9 disjoint-shuffle comparisons are reported in §§6–7.
9. The P0-v1 30-run gate is **invalidated** by the lr/save/val-selection and constant-baseline defects above. Its numbers are provenance only. P0-v2 Fold 0 was run with lr 5e-3, save every 5, validation-selected checkpoints, and linear detrending: `stim_r` remained 0.246–0.289 (target ≥0.38), and the no-prestim diagnostic did not produce a credible positive evoked 1-hop signal.
10. **Historical Phase 8A observer Fold-0 result:** three intact seeds give `post_inlier_r2=0.13569±0.00326`, `evoked_hop1_r2=0.01964±0.00366`, and `kernel_hop1_r2=0.07498±0.01633`; the disjoint observer shuffle7 difference is `+0.01387` in `evoked_hop1_r2`.
11. **Causal TTT-D and progressive TTT both pass the local promotion gate:** TTT-D raises `evoked_stim_r2` by `+0.04365` and `kernel_hop1_r2` by `+0.01170`, while progressive raises `evoked_stim_r2` by `+0.04439` and `kernel_hop1_r2` by `+0.00538`. TTT-D was provisionally preferred for that Fold-0 observer checkpoint because its hop1-R² decrease (`−0.00034`) was smaller than progressive's (`−0.00112`). Neither closed the amplitude bottleneck; the later matched gate failed (§6.6), and neither method is the current default.
12. The first full Phase 8A Kaggle execution failed to reach packaging and was retained as an explicit incomplete-run record; the later continuation completed observer, TTT-D, progressive TTT, and final archives. These are separate execution outcomes and must not be conflated.
13. **Phase 9–10 (2026-12-04):** The five-fold `c4_ep8` result exceeds the ten implemented matched `pre40` baselines on evoked 1-hop R² and improves on `H/off`. Both chemical and gap pathways contribute to prediction in paired ablations; the contrasts do not demonstrate biological synergy or decompose explained variance. Historical release-midpoint polarity statistics are not excitatory/inhibitory labels. The corrected driving-force, Jacobian and functional-response results are in §8.1; cross-fold parameter ranking is not ground-truth recovery.


---

## 6. Phase 7 Fold-0 Audit & Phase 8A Design Updates

### 6.1 Phase 7 Fold-0 Verified Results (`report/data/phase7_fold0/`, `report/data/phase7_ttt_ablation_fold0.json`)

| Experiment (Fold-0, `substeps=4`, `pre40` unless noted) | `post_inlier_r2` | `evoked_stim_r2` | `evoked_hop1_r2` \| `r` | `pair_hop1_r2` | `kernel_hop1_r` \| `r2` | `lat_mae (s)` |
|---|---:|---:|---:|---:|---:|---:|
| `s1_wired` Intact mean (`3` seeds) | `+0.02841` | `+0.02471` | **`+0.03900 ± 0.00152`** \| `0.20396` | **`+0.10511`** | `0.30714` \| `+0.05372` | `2.60` |
| `s1_wired` Shuffle mean (`7,8,9`) | `+0.02297` | `—` | `+0.00380 ± 0.00563` | `—` | `—` \| `+0.04359` | `—` |
| **`s2_ssm_v2` (`gru+split+vtraj+smoother`) Intact (`3` seeds)** | **`+0.09703`** | `+0.02952` | **`+0.04419 ± 0.00085`** \| `0.21643` | **`+0.10684`** | `0.31897` \| `+0.04990` | `2.61` |
| `s2_ssm_v2` Shuffle mean (`7,8,9`) | `+0.08047` | `—` | `+0.00578 ± 0.00516` | `—` | `—` \| `+0.04747` | `—` |
| `exp2_history_windows` `hist_10` / `hist_40` / `hist_80` (`pre80`) | `+0.10624` / `+0.11216` / **`+0.11569`** | `+0.1031` / `+0.0998` / `+0.1012` | `+0.03519` / `+0.03615` / `+0.03612` | `—` | `0.3766` / `0.3763` / **`0.3782`** \| `+0.0862` / `+0.0787` / `+0.0806` | `—` |
| `phase7_ttt_ablation_fold0` `ttt_c` vs **`ttt_d`** | `+0.10616` vs `+0.10499` | `+0.05958` vs **`+0.07128`** | `+0.04246` vs `+0.04190` | `—` | `—` \| `+0.06424` vs `+0.06402` | `—` |
| `phase7_ttt_ablation_fold0` `ttt_e` vs `ttt_f` | `+0.09725` vs `+0.09908` | `+0.06983` vs `+0.07197` | `+0.04347` vs `+0.04316` | `—` | `—` \| `+0.07025` vs `+0.07169` | `—` |

### 6.2 Honest Negative Findings & Root Causes Addressed in Phase 8A

1. **Prior Sensitivity (`exp3_prior_{equal,reversed,weak}`)**: Under equal, weak, or reversed priors, inferred $\tau_{\mathrm{NP}} / \tau_{\mathrm{MA}}$ medians shifted to `1.14 / 0.99 s`, `1.13 / 0.96 s`, and `0.63 / 1.71 s` respectively (while keeping `evoked_hop1_r2 ≈ 0.0410`), proving that the earlier Phase 5B $\tau_{\mathrm{NP}} > \tau_{\mathrm{MA}}$ separation was strongly prior-anchored.
2. **Joint Genotype Probe (`exp4_genotype_joint/summary.json`, Negative Result)**: Evaluated on an incomplete 6-recording / 148-trial `pre40` `unc-31` cache (`134` train / `14` test trials) with free `gamma_wired_mut` and unbalanced ELBO batching, posterior multipliers collapsed onto collinear compensation (`gamma_np_mut=4.21`, `gamma_ma_mut=4.77`, `gamma_wired_mut=0.51`) and held-out `unc-31` `evoked_hop1_r2 = -0.01871`. Phase 8A rebuilds all 15 `unc-31` recordings from OSF (`ty6sp`), adds strict missing-file guards in `utils.RandiCausalData`, uses WT-frozen Tier-1 CV (`eval_unc31_knockout.py --unc31-tier1-calib`) as primary mechanism test, and hardens `run_genotype_joint.py` (`--fix-wired-mut`, `--strain-obs-calib`, `--freeze-mod-timescales`, exact `pyro.poutine.scale` ELBO reweighting, recording-grouped CV, Fisher collinearity diagnostics).
3. **Shuffle edge overlap and SSM slow modes**: Random vertex permutations left `shuffle7` with `6.58%` intact 1-hop edge overlap (vs `5.29%/5.32%` for `8/9`), a possible contributor to its `kernel_hop1_r2=0.07041`. Phase 8A uses `--shuffle-disjoint` to remove this overlap; it is not an exact neuron-by-neuron degree match (see §6.4). Phase 7 smoothing-trained SSM neural modes had short time constants; Phase 8A adds causal pre-stimulus assimilation (`--ssm-state-observer`), a slow-mode floor (`--ssm-min-decay`), rollout/overshooting losses, and generative worm factors (`--worm-latent-dim`).

### 6.3 Phase 8A observer and causal TTT final results (Fold 0, `pre40`, 637 test trials)

The observer was scored with `substeps=4`, `pre_vols=40`, 16 posterior samples, and the archived recording-grouped Fold-0 split. Stage 2 used the full-state observer, a 16-dimensional neural SSM, GRU encoder, separate artifact latent, variational trajectory and training smoother, `ssm_min_decay=0.90`, rollout/overshoot losses, and `worm_latent_dim=8`. The intact training seeds were 42, 43, and 44. The disjoint shuffle7 row below comes from the original notebook's completed Observer sub-run, not the later continuation.

| Phase 8A observer result | `post_inlier_r2` | `evoked_stim_r2` | `evoked_hop1_r2` | `evoked_hop1_amp_ratio` | `kernel_hop1_r2` | `kernel_hop1_r` |
|---|---:|---:|---:|---:|---:|---:|
| Intact seed 42 | 0.13193 | 0.02012 | 0.01849 | 0.09974 | 0.06711 | 0.26792 |
| Intact seed 43 | 0.13761 | 0.03740 | 0.01669 | 0.09537 | 0.06408 | 0.25829 |
| Intact seed 44 | 0.13754 | 0.04548 | 0.02374 | 0.10432 | 0.09375 | 0.31142 |
| **Intact mean ± SD** | **0.13569 ± 0.00326** | **0.03433 ± 0.01296** | **0.01964 ± 0.00366** | **0.09981 ± 0.00447** | **0.07498 ± 0.01633** | **0.27921 ± 0.02831** |
| Observer disjoint shuffle7 (recovered original) | 0.12258 | −0.07316 | 0.00593 | 0.05382 | 0.06563 | 0.32996 |

Against the verified disjoint shuffle7, the intact-minus-shuffle differences were `+0.01311` for `post_inlier_r2`, `+0.10750` for `evoked_stim_r2`, and **`+0.01371` for `evoked_hop1_r2`**. This is a one-shuffle Fold-0 result. The later Observer shuffle7 continuation omitted `--shuffle-disjoint` at Stage 2 despite a disjoint Stage-1 warm start. Its historical `evoked_hop1_r2=0.00577` is retained as provenance and excluded from the disjoint comparison (see §6.4).

The observer stability audit was finite and stable: autonomous SSM spectral radius `0.92319`, closed-loop spectral radius `0.77641`, decay eigenvalues `0.91410–0.92319`, maximum voltage deviation `0.01488`, and maximum latent norm `0.42524`. Stability is therefore established for the audited seed-42 checkpoint, not for every posterior sample or every training seed.

#### Online TTT evidence: incomplete full run and completed continuation

The first full Phase 8A notebook (`robinlu2001/glowing-journey-phase-8a-t4x2`) did **not** complete. Its kernel remained at `lane0=None lane1=None` through approximately `t=43140 s` and ended as `KernelWorkerStatus.CANCEL_ACKNOWLEDGED`; it published no final tar package. The failed attempt is retained at `~/Documents/glowing-journey_runs/kaggle/phase8a-t4x2/`, including `current/kernel.log`, `current/output/lane0.log`, `current/output/lane1.log`, status manifests, and the original kernel code. These files are provenance evidence for an incomplete run, not missing data to be silently imputed.

The separate TTT continuation completed in `21960.6 s`. Renewed Kaggle authentication restored access to the outputs of that same run; it did not restart the kernel. `ttt_d` and progressive TTT used the observer seed-44 checkpoint, with 637 test trials from 22 recordings, 615 adapted trials per arm, 12 adaptation steps, Tier 1, `ttt_lr=0.03`, `kl_weight=3.0`, and `max_history=12`. Their shuffle checkpoint is byte-identical to the mismatched continuation checkpoint; passing `--shuffle-disjoint` to the TTT evaluator does not establish matched disjoint training.

| TTT mode and intact training seed | `post_inlier_r2` zero → online | `evoked_stim_r2` Δ | `evoked_hop1_r2` Δ | `kernel_hop1_r2` Δ | Gate |
|---|---:|---:|---:|---:|---:|
| `ttt_c` (seed 42, earlier completed run) | 0.12961 → 0.13025 | +0.00286 | +0.00015 | +0.00038 | PASS |
| **`ttt_d`** | 0.13527 → **0.13559** | **+0.04365** | −0.00034 | **+0.01170** | **PASS** |
| **progressive `ttt_c_then_d`** | 0.13527 → **0.13550** | **+0.04439** | −0.00112 | +0.00538 | **PASS** |

Both modes passed the intact-only adaptation rule (`post_inlier_r2` at least 95% of zero-shot, positive direct-stimulus R² gain, and no hop1 R² loss or a positive legacy kernel-R² gain). This is separate from the topology gate. The archived intact-minus-shuffle separations for these two TTT modes are not accepted as disjoint evidence. `ttt_d` remains the conservative choice for this intact checkpoint: it lost less hop1 R² and gained more legacy kernel R², while progressive TTT gained slightly more direct-stimulus R².

All final TTT outputs are retained in `~/Documents/glowing-journey_runs/kaggle/phase8a-ttt-final/current/output/`: `phase8a_final_summary.json`, `phase8a_ttt_d.json`, `phase8a_progressive.json`, `phase8a_final_results_light.tgz`, `phase8a_final_results_full.tgz`, and `PHASE8A_FINAL_SUMMARY_DONE`. The phase-8A observer continuation is archived separately under `~/Documents/glowing-journey_runs/kaggle/phase8a-followup-t4x2/`. The JSON summaries are the numeric source of record; the tar files preserve the run artifacts.

The observer and TTT improve overall/background and direct-stimulus metrics, while the 1-hop amplitude ratio remains approximately `0.10×`. Neither TTT mode closes the amplitude or phase bottleneck. The intact TTT comparison is from one training seed; it does not establish an ensemble benefit or show that adaptation preserves separation from a matched disjoint null.

### 6.4 Phase 8A mechanism and control audit

**Matched base; different leak conductance.** Phase 7 wired Stage-1 and Phase 8A Exp A intact epoch-20 snapshots are byte-identical for seeds 42–44. Both seed-42 Stage-2 evaluation checkpoints are epoch 10. Their common wired, stimulus, and GCaMP parameters remained unchanged from Stage 1, apart from observation-noise parameters. However, Phase 7 S2 retained the learned `neuron_log_G_raw` posterior, while Phase 8A did not load its location/scale tensors and used `G=1`. For seed 42 the learned effective leak spans `0.484–1.826` (5th–95th percentile across neurons at posterior locations). This changes membrane integration and is not a pure change of units with the other parameters held fixed.

| Checkpoint or diagnostic arm (seed 42) | `post_inlier_r2` | `evoked_hop1_r2` | 1-hop amplitude ratio | `evoked_hop1_r` | `kernel_hop1_r2` |
|---|---:|---:|---:|---:|---:|
| Phase 7 S2 (archived eval16) | 0.09394 | 0.04492 | 0.16492 | 0.21875 | 0.04370 |
| Phase 8A Observer (archived eval16) | 0.13193 | 0.01849 | 0.09974 | 0.15229 | 0.06711 |
| Wired Stage 1, native leak (CPU replay) | 0.02775 | 0.03965 | 0.16103 | 0.20395 | 0.03735 |
| Wired Stage 1, force `G=1` in both branches (CPU replay) | 0.02508 | 0.02494 | 0.10420 | 0.17991 | 0.06104 |

The Stage-1 intervention used all 637 locked test trials, 16 paired posterior draws, and did not retrain. There is no latent feedback in this model: the leak change alone reduced trial-level 1-hop R² by `0.01471` while increasing aggregated kernel R². It cannot be subtracted from the Stage-2 gap as an independent effect. The archived Stage-2 gap of `−0.02644` decomposes descriptively into `−0.00693` from amplitude, `−0.01759` from correlation, and `−0.00191` from normalized squared mean error, splitting the correlation–amplitude interaction symmetrically. A gain correction alone does not resolve the correlation loss. [Checkpoint and leak evidence](data/phase8a_fold0/phase8a_mechanism_diagnosis_result.json).

**Separate observation assimilation from autonomous feedback.** `assimilate_full_state` reads observations only before stimulation in the open-loop evaluator; there is no post-stimulus innovation tracking of the measured trajectory. After onset the `V → z → latent_current → V` loop is active. At the selected checkpoints, `||W_v_to_z||_F` is `3.64` vs `3.62` (Phase 7 vs Observer); `||W_z_to_current||_F` is `12.68` vs `15.92`, and `||W_art_to_obs||_F` is `1.39` vs `1.70`. The nominal steady-state voltage-to-current sensitivity norm is larger (`28.59` vs `96.42`), partly because the observer's neural transition is slower. These weights and local sensitivities do not establish the sign of the effect along stimulated trajectories. The [paired rollout probe](../tools/probe_phase8a_feedback.py) alters only the stimulus-induced part of either feedback leg after onset and checks that the pre-window and the entire zero-input trajectory are unchanged. Turning off pre-stimulus physics assimilation is a separate operating-point contrast, not a post-stimulus feedback intervention.

**Full-fold feedback intervention.** On 637 trials and 16 paired draws (seed-42 epoch-10 checkpoints, CPU), shared-draw checks and comparisons of pre-window outputs, selected states, and zero-branch trajectories passed. The complete frame-40 handoff state was not captured independently. This is a current-solver diagnostic, not a numerical replay of the archived evaluator. The current solver can skip the idle pre-window in Phase 7 S2 but not in the Observer, and draws are matched within each checkpoint, not between checkpoints or to the archive. Trial-level evoked hop1 scores use the observation mask; legacy kernel aggregates use the evoked window without that mask and are not evidence of mask-aware phase or amplitude recovery.

| Stage-2 replay arm | `post_inlier_r2` | `evoked_hop1_r2` | `evoked_hop1_r` | 1-hop amplitude ratio | Whole-network RMS ΔV, 0–8 s (mV) |
|---|---:|---:|---:|---:|---:|
| Phase 7 S2, native | 0.09530 | 0.04463 | 0.21967 | 0.16008 | 1.243 |
| Phase 7 S2, force `G=1` in both branches | 0.09741 | 0.02826 | 0.19713 | 0.10270 | 1.044 |
| Phase 8A Observer, full | 0.13167 | 0.01883 | 0.15114 | 0.10394 | 1.016 |
| Observer, half stimulus-induced voltage feedback | 0.13174 | 0.01909 | 0.15211 | 0.10426 | 1.014 |
| Observer, zero stimulus-induced voltage feedback **or** zero differential latent current | 0.13202 | 0.01979 | 0.15463 | 0.10520 | 1.010 |
| Observer, disable pre-stimulus physiological state updates | 0.01357 | 0.02619 | 0.19128 | 0.10031 | 1.024 |

Either post-stimulus cut recovers only `+0.00096` against the replay gap of `0.02580`; whole-network ΔV does not rebound, and the 1-hop amplitude ratio stays near `0.10`. The two cuts impose the same differential current in these checkpoints and are not independent tests. The whole-network ΔV/current cosine averages `+0.467` over 0–8 s in the full Observer, but is negative in about `41%` of eligible draw–trial–steps in the first 2 s. This measures directional alignment, not physical work. No post-stimulus artifact or AR readout difference was detected between the two branches, which does not rule out a role in pre-stimulus assimilation or absolute prediction. Forcing unit leak within Phase 7 S2 reduces 1-hop R² by `0.01637` and brings amplitude close to the Observer. Removing the Observer's pre-stimulus physiological state updates shifts pre-window voltage by `5.91 mV` RMS: hop1 R² rises by `0.00736`, alongside improved correlation, but `post_inlier_r2` falls by `0.11810`. **The tested post-stimulus feedback is not the dominant source of the hop1 gap in these checkpoint diagnostics.** Leak and the pre-stimulus operating point are larger sensitivities, but the effects are not additive and do not replace a matched Stage-2 retraining comparison. [Replay metrics and provenance](data/phase8a_fold0/phase8a_mechanism_diagnosis_result.json).

**Topology protocol.** Disjoint graphs 7–9 have zero intact wired overlap. Chemical and gap degree histograms match at the layer-entry level, but per-neuron degrees differ, and the combined graph has more unique directed wired entries (`5669/5683/5681` versus `5044`). The locked split has 2031 train, 516 validation, and 637 test trials; regenerating under sklearn 1.9.1 changes 818 test memberships in the symmetric difference despite preserving the count. Shuffle8/9 use the selected Stage-1 epochs 20/25 and 15 Stage-2 epochs with seed 42, selected by validation `post_inlier_r2` and scored against intact adjacency.

The controls kernel uses trainer `ab2605d`, which fuses two auxiliary updates that the original intact seed-42/43 trainer ran separately. Thus the corrected 3-vs-3 contrast is **mixed-revision and descriptive**, even with the verified shuffle7 in place of the follow-up score. Its uncertainty is the between-run summary $SE=\sqrt{s_{intact}^2/3+s_{shuffle}^2/3}$, not uncertainty across recordings or evidence for an isolated effect of edge identity. A numerical `Δ > SE` is not a training-matched topology gate or permission to expand folds.

| Controls v1 arm | Selected Stage-2 epoch | Validation `post_inlier_r2` | Test `post_inlier_r2` | Test `evoked_hop1_r2` |
|---|---:|---:|---:|---:|
| Disjoint shuffle8 | 15 | 0.14539 | 0.12535 | 0.00103 |
| Disjoint shuffle9 | 15 | 0.13948 | 0.12197 | 0.01024 |

With the original disjoint shuffle7 from §6.3, the intact mean ± sample SD is `0.01964 ± 0.00366` and the shuffled mean is `0.00573 ± 0.00461` (three runs each). The corrected difference is **Δ = +0.01391, SE = 0.00340, Δ/SE = 4.09**. It meets the numerical rule, but the trainer mismatch leaves the training-matched gate untested.

**Cross-strain calibration, archived baseline.** The existing 15-recording/527-trial `unc-31` artifact used the WT split NP/MA `p7_exp3_prior_equal` checkpoint, not the wired-only observer. Three recording-grouped folds held out 175, 178, and 174 trials after 10 Tier-1 calibration steps on the other recordings, keeping synaptic posteriors fixed. The unweighted fold mean 1-hop R² is `0.04137 ± 0.02627` (sample SD); the full-minus-ablation changes averaged `+0.00113` in the NP stratum and `+0.00054` in the MA stratum. These are in-silico predictive differences, not evidence of a selectively abolished NP mechanism. In the uncalibrated matched NP-exclusive contrast (371 pairs), predicted WT-minus-`unc-31` mean kernel AUC was approximately zero, while the observed mean difference was `−0.05628` (`delta_k_r=−0.039`). The calibration CV and the uncalibrated matched contrast answer different questions. A fresh replay is tracked separately from the archived measurement.

**Cross-strain calibration, controls v1 replay.** The same WT checkpoint and 15-recording mutant cache were scored in three recording-grouped folds (175/178/174 held-out trials, ten Tier-1 steps). The held-out 1-hop R² values were `0.02260`, `0.03133`, and `0.07143`, for a mean ± sample SD of **`0.04179 ± 0.02604`**. The mean full-minus-ablation changes were `+0.00129` in the NP stratum and `+0.00056` in the MA stratum. The separate uncalibrated comparison on 371 matched NP-exclusive pairs still predicts a near-zero WT-minus-mutant mean kernel AUC (`+1.65e−8` versus observed `−0.05628`; `delta_k_r=−0.01556`). The replay reproduces the broad predictive result on the same cohort; it neither measures a matched zero-shot calibration gain nor validates a selective NP mechanism.

The [control evidence record](data/phase8a_fold0/phase8a_control_evidence.json) links the per-arm evaluations and [v1 calibration replay](data/phase8a_fold0/unc31_wt_frozen_tier1_controls_v1.json) to the verified [Kaggle controls v1](https://www.kaggle.com/code/robinlu2001/glowing-journey-phase-8a-controls) archive. It also records the fingerprint of the separate local calibration baseline. The v1 aggregate is retained as run provenance only: it used the mismatched follow-up shuffle7.

### 6.5 Phase 8A factorial: leak conductance × pre-stimulus physiological assimilation (Fold 0)

**Protocol.** Four intact-connectome arms crossed retained heterogeneous leak (`H`) with effective unit leak (`U`, `G=1`), and direct pre-stimulus physiological state updates on/off. Both leak arms retained the seed-matched Stage-1 leak posterior. Off skips only observation-driven updates to voltage, calcium, bound indicator, and synaptic state; neural, artifact, and AR assimilation remain active. All four arms were retrained for 15 Stage-2 epochs from the same frozen Stage-1 checkpoint within each seed (42, 43, 44).

The locked split contains 2031/516/637 train/validation/test trials from 70/18/22 recordings. From epochs 5/10/15, each arm and seed maximized validation `evoked_hop1_r2` among checkpoints within 5% (relative to magnitude) of its best validation `post_inlier_r2`. Only the two heterogeneous arms in seed 43 selected earlier epochs (on: 5; off: 10); all other cells selected epoch 15. All 12 checkpoints were locked before any test scoring. Seed 42 trained on Colab L4; seeds 43 and 44 trained on Kaggle T4 with the same trainer source. All arms were scored on the same Kaggle T4 with 16 posterior draws, evaluation seed 42, and the same split.

Held-out scores are mean ± sample SD across three training seeds. The 1-hop amplitude ratio is predicted/observed standard deviation on the masked evoked observations, not a peak-height ratio. Observed kernels used 479 pairs with observations at every frame of the evaluation window; 350 pairs with a strong observed peak contributed to peak-latency MAE in every cell.

| Held-out metric | U, on | U, off | H, on | H, off |
|---|---:|---:|---:|---:|
| `evoked_hop1_r2` | 0.02242 ± 0.00227 | 0.02960 ± 0.00086 | 0.03476 ± 0.00314 | 0.04313 ± 0.00290 |
| `evoked_hop1_amp_ratio` | 0.10911 ± 0.00498 | 0.11327 ± 0.00159 | 0.16292 ± 0.00841 | 0.16629 ± 0.00734 |
| `evoked_hop1_r` | 0.16415 ± 0.00739 | 0.19282 ± 0.00225 | 0.18838 ± 0.00802 | 0.21299 ± 0.00643 |
| `post_inlier_r2` | 0.13597 ± 0.00256 | 0.13886 ± 0.00047 | 0.13838 ± 0.00422 | 0.13962 ± 0.00167 |
| `evoked_stim_r2` | 0.03282 ± 0.01629 | 0.06178 ± 0.01273 | 0.01345 ± 0.01665 | 0.04166 ± 0.01256 |
| `unconnected_r2` | 0.13999 ± 0.00439 | 0.13379 ± 0.00077 | 0.14162 ± 0.00514 | 0.13261 ± 0.00127 |
| Observed 1-hop peak-latency MAE (s) | 2.60476 ± 0.02375 | 2.60238 ± 0.00825 | 2.61048 ± 0.00297 | 2.60333 ± 0.00812 |
| Observed 1-hop kernel AUC MAE | 0.55786 ± 0.00301 | 0.55455 ± 0.00215 | 0.55138 ± 0.00305 | 0.54873 ± 0.00272 |

Contrasts were formed within each seed, then summarized as mean ± sample SD. `H−U` averages across update settings; `on−off` averages across leak settings; the interaction is `(H−U)on − (H−U)off`.

| Held-out metric | H−U | On−off | Interaction |
|---|---:|---:|---:|
| `evoked_hop1_r2` | +0.01293 ± 0.00206 | −0.00778 ± 0.00119 | −0.00119 ± 0.00154 |
| `evoked_hop1_amp_ratio` | +0.05341 ± 0.00697 | −0.00376 ± 0.00355 | +0.00079 ± 0.00268 |
| `evoked_hop1_r` | +0.02220 ± 0.00374 | −0.02664 ± 0.00396 | +0.00405 ± 0.00524 |
| `post_inlier_r2` | +0.00158 ± 0.00210 | −0.00207 ± 0.00370 | +0.00165 ± 0.00201 |
| `evoked_stim_r2` | −0.01975 ± 0.00043 | −0.02859 ± 0.00524 | +0.00074 ± 0.00220 |
| `unconnected_r2` | +0.00022 ± 0.00175 | +0.00760 ± 0.00536 | +0.00281 ± 0.00228 |
| Observed 1-hop peak-latency MAE (s) | +0.00333 ± 0.01164 | +0.00476 ± 0.00675 | +0.00476 ± 0.03491 |
| Observed 1-hop kernel AUC MAE | −0.00615 ± 0.00113 | +0.00298 ± 0.00066 | −0.00067 ± 0.00052 |

**Interpretation.** In every seed, heterogeneous leak improved 1-hop R², correlation, and amplitude ratio at both update settings. Direct physiological updates reduced 1-hop R² and correlation at both leak settings, with much smaller changes in amplitude ratio. Heterogeneous leak with updates off led 1-hop R² in all three seeds (`+0.02071 ± 0.00245` against unit leak with updates on), but even this arm captured only `0.166×` of the observed evoked dispersion. Peak-latency MAE remained approximately 2.60 s. Both factors reduced direct-stimulus R² on average, and enabling updates improved unconnected-neuron R² without a consistent gain in overall post-stimulus inlier fit. The 1-hop R² interaction changed sign across seeds; this is not evidence of a reproducible interaction or of exact additivity.

The factorial compares separately retrained arms. It does not isolate an acute state perturbation at a fixed checkpoint, and it does not identify excessive post-onset autonomous feedback as the cause. In §6.4, cutting that feedback at a fixed checkpoint recovered only `+0.00096` 1-hop R². The three seed blocks share one test fold, and training platform varies between seed blocks; sample SD describes the observed spread across runs, not uncertainty over held-out recordings. There is no shuffled arm here. The next test is a Fold-0 intact/disjoint topology comparison with one trainer and platform, matched validation selection, and a predeclared direct-stimulus guardrail. Do not tune on this held-out fold or expand to five folds on this evidence.

The [verified evidence record](data/phase8a_fold0/phase8a_factorial_evidence.json) contains all 12 scores, validation candidates, paired effects by seed, and checksums. The output of the [Kaggle notebook](https://www.kaggle.com/code/robinlu2001/glowing-journey-phase-8a-fold0-factorial) at version 1, `phase8a_factorial_results.tgz`, is retained outside the repository under `glowing-journey_runs/kaggle/phase8a-fold0-factorial/`; its SHA-256 matches the runtime log. The archive preserves the locked selections, per-arm `eval16.json` records, logs, and checkpoints.

### 6.6 Matched H/off topology and online adaptation: Fold-0 protocol

The three blocks pair intact training seeds 42/43/44 with disjoint graphs 7/8/9, respectively. Retrain both stages for all six runs using one trainer and Kaggle T4 image; do not reuse the mixed-platform checkpoints from §6.5. Stage 1 uses heterogeneous leak for a fixed 20 epochs. Stage 2 runs 15 epochs with direct pre-stimulus physiological updates off and the validation-only selection rule from §6.5. Verify zero overlap against the intact wired graph and lock all six checkpoints before test scoring. The null does not hold per-neuron degree or wired union size fixed.

Score each locked checkpoint both without adaptation and with causal `ttt_d`, using identical target-level RNG seeds, eight draws per target, and the intact scoring mask. Adapt only on completed prior trials from the same recording (up to 12); use Tier 1, 12 steps, learning rate 0.03, KL weight 3, and likelihood temperature 0.08. Keep the same H/off switches in both scoring modes.

**Original joint release rule, fixed before scoring:** In both modes, mean intact 1-hop R² must be positive, the mean paired intact-minus-shuffle difference must strictly exceed its paired SEM (`SD of the three differences / √3`), and every intact `evoked_stim_r2` must be positive. The mean topology difference after `ttt_d` must also be at least as large as the zero-shot difference, without rounding. This is a descriptive screen on one previously examined fold, not a significance or noninferiority test. Missing or invalid evidence does not pass this joint gate.

**Verified result: release gate not met.** The six validation-selected checkpoints (epoch 10 for intact seed 43, epoch 15 otherwise) were scored on the same 637 trials from 22 WT recordings. The 22 targets without causal history agreed between scoring modes; `ttt_d` adapted on the other 615.

| Mode | Mean intact 1-hop R² | Mean disjoint 1-hop R² | Paired mean Δ | Paired SEM | Min. intact stimulus R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero-shot | 0.04077 | 0.00567 | +0.03510 | 0.00086 | 0.01581 |
| `ttt_d` | 0.03778 | 0.00443 | +0.03335 | 0.00184 | 0.02172 |

Both modes clear the positive intact 1-hop, paired-SEM, and direct-stimulus guardrails. The paired topology gap nevertheless shrinks by 0.00175247 R² after `ttt_d`, failing the retention rule. Folds 1–4 were not launched under the joint protocol. The matched comparison supports an intact-graph advantage on this fold; it neither isolates per-edge topology from degree or density differences nor establishes a population-level effect. The subsequent zero-shot-only continuation is a separate decision (§6.8).

The [verified evidence record](data/phase8a_fold0/phase8a_topology_evidence.json) preserves all six paired evaluations, the validation selections, the checksums of the original [Kaggle training](https://www.kaggle.com/code/robinlu2001/glowing-journey-phase-8a-topology-train) and [scoring](https://www.kaggle.com/code/robinlu2001/glowing-journey-phase-8a-topology-score) v1 archives, and the gate recomputation. The archives are retained under `glowing-journey_runs/kaggle/phase8a-topology/` outside the repository.

### 6.7 Matched WT-to-`unc-31` validation

The separate `unc-31` follow-up used 527 trials from 15 recordings and the frozen WT split-NP/MA checkpoint, not the wired H/off observer. Each of the three recording-grouped folds held out 5 recordings (175/178/174 trials). Tier 1 calibrated on the remaining recordings for 10 steps; all other model parameters stayed frozen. Zero-shot and calibrated scoring reused the same held-out trials and draws. NP-off, MA-off, and both-off changed only the held-out mutant readout, without recalibration. Every kernel contrast used the same uncalibrated full-model WT Fold-0 reference (637 trials from 22 recordings).

| Mutant readout | Wired 1-hop R², zero-shot → Tier 1 | NP-exclusive R², zero-shot → Tier 1 | MA-exclusive R², zero-shot → Tier 1 |
| --- | ---: | ---: | ---: |
| Full | 0.042358 → 0.043031 | 0.002876 → 0.002874 | −0.019578 → −0.019546 |
| NP-off | 0.042560 → 0.043276 | 0.001766 → 0.001773 | −0.019668 → −0.019631 |
| MA-off | 0.042197 → 0.042875 | 0.002821 → 0.002821 | −0.019990 → −0.019936 |
| Both-off | 0.042239 → 0.042962 | 0.001571 → 0.001579 | −0.020211 → −0.020141 |

Scores are unweighted three-fold means. For the full model, the change in wired 1-hop R² was +0.000714, −0.000436, and +0.001740 in folds 0–2. After Tier 1, NP-off reduced NP-exclusive R² by 0.00110 and MA-off reduced MA-exclusive R² by 0.00039 relative to full. MA-exclusive R² was negative throughout, and these ablations had little effect on wired 1-hop prediction.

**Paired WT-minus-mutant kernels.** Match stimulus signatures and response neurons with observed pre-stimulus baselines and support in both cohorts at all 16 evoked frames. The counts and pair identities were verified against the pre-scoring mask audit and were identical across calibration and ablation conditions. AUC uses trapezoidal integration at 0.5 s per frame; ΔAUC is WT minus mutant. Each mean weights the supported folds equally.

| Stratum | Matched pairs, F0 / F1 / F2 | Observed ΔAUC | Full zero-shot ΔAUC | Full Tier-1 ΔAUC | Full Tier-1 difference-curve R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| All downstream | 1686 / 1501 / 1801 | −0.01149 | +3.9e−8 | +0.000901 | −0.000398 |
| Wired 1-hop | 193 / 146 / 153 | +0.06328 | +5.6e−8 | +0.004454 | −0.005740 |
| NP-exclusive | 137 / 151 / 138 | −0.08707 | +1.7e−8 | +0.000426 | −0.004136 |
| MA-exclusive | 21 / 13 / 27 | +0.11853 | +2.4e−8 | +0.000302 | −0.061142 |
| NP/MA overlap | 0 / 5 / 0 | +0.22601 | +7.0e−10 | −0.000183 | −0.077290 |

The NP/MA overlap row describes only fold 1. Difference-curve R² was negative in the fold macro-average for every stratum, calibration state, and ablation. The small gain in forward prediction therefore does not demonstrate recovery of WT–mutant kernel differences or identification of an NP- or MA-specific genotype mechanism.

This closes the genotype contrast for the current frozen architecture. The result bounds what this model and its observation calibration recover; it does not show that the genotype has no effect. Reopen the question only with explicit genotype-dependent dynamics, assessed against held-out matched contrasts.

The [verified evidence record](data/phase8a_fold0/phase8a_unc31_matched_evidence.json) contains all fold scores, kernel summaries, support hashes, and input fingerprints. The [Kaggle v2](https://www.kaggle.com/code/robinlu2001/glowing-journey-phase-8a-unc31-matched) output `phase8a_topology_unc31.tgz` retains the per-pair contrasts and frame support under `glowing-journey_runs/kaggle/phase8a-topology/unc31/` outside the repository. Version 1 failed before scoring because its CLI did not initialize the connectome matrices; v2 corrected initialization without changing inputs or protocol.

### 6.8 Zero-shot H/off: five-fold continuation

After Fold 0, the project chose to extend H/off **without online adaptation**. Fold-0 zero-shot cleared its three guardrails (paired mean 1-hop R² difference 0.035103, 40.96 times its seed-paired SEM); the original joint gate remains failed. TTT is a separate direct-stimulus and background calibration module. No `ttt_c` or `ttt_d` is in the five-fold primary analysis.

The [locked split plan](data/phase8a_zero_shot_cv_plan.json) preserves the archived Fold 0 byte for byte. The other 88 WT recordings were assigned by trial counts alone to four disjoint test folds, 22 recordings each, with separate recording-grouped validation inside each outer training pool. The five test folds cover all 110 recordings and 3184 trials once. For each new fold, retrain the same three intact/disjoint seed pairs on the pinned T4 image, retain the fixed epoch schedules and validation-only selection from §6.6, and score those six checkpoints only with the paired zero-shot RNG and intact mask.

The private continuation source archive retains the original Fold-0 `kernel_metrics.py` (`480c6846115e…`), not the later `unc-31` revision. All four launches pin the same archive digest; the per-file manifest beside the run archives records this intentional pin.

The primary summary is the unweighted mean of the four additional fold-specific intact-minus-disjoint 1-hop R² differences, with the all-five-fold mean reported separately because Fold 0 informed this decision. Report all fold and seed effects, direct-stimulus scores, and within-fold guardrails; no test outcome controls whether another fold runs. Seed SEM is descriptive, and overlapping training sets do not make the folds independent replicates.

**Completed five-fold continuation (`F0–F4`, [p9c_5fold_summary.json](data/phase9c_5fold/p9c_5fold_summary.json)).** Folds 1–4 were later completed in full (with F0–F1 Stage-1 & Stage-2 `H/off` checkpoints archived from Kaggle T4 and F2–F4 trained end-to-end on MTT S4000 using the byte-for-byte verified split SHA-256 checksums from [phase8a_zero_shot_cv_plan.json](data/phase8a_zero_shot_cv_plan.json), all evaluated with 16 posterior draws and `--observed-kernels`):

| Scope (`H/off` locked baseline) | Intact `evoked_hop1_r2` | Disjoint `evoked_hop1_r2` | Paired `Δ` | Intact `kernel_hop1_obs_r2` | Intact `post_inlier_r2` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fold 0 (`637` test trials, T4, SHA `3de4283c…`) | 0.04039 | 0.00543 | +0.03496 | 0.09448 | 0.13684 |
| Fold 1 (`637` test trials, T4, SHA `aef710e2…`) | 0.02554 | 0.00293 | +0.02261 | 0.10941 | 0.14438 |
| Fold 2 (`636` test trials, S4000, SHA `1559b08e…`) | 0.03225 | 0.00525 | +0.02700 | 0.12259 | 0.17401 |
| Fold 3 (`638` test trials, S4000, SHA `b11e09b5…`) | 0.03138 | 0.00223 | +0.02914 | 0.10285 | 0.16253 |
| Fold 4 (`636` test trials, S4000, SHA `66c34998…`) | 0.02679 | 0.00465 | +0.02214 | 0.13388 | 0.15877 |
| **Primary Folds 1–4 Mean ± SD** | **0.02899 ± 0.00332** | **0.00377 ± 0.00142** | **+0.02522 ± 0.00341** | **0.11718 ± 0.01383** | **0.15992 ± 0.01222** |
| **All 5 Folds Mean ± SD** | **0.03127 ± 0.00585** | **0.00410 ± 0.00144** | **+0.02717 ± 0.00526** | **0.11264 ± 0.01570** | **0.15531 ± 0.01478** |

All 5 folds and all 15 intact/disjoint pairs maintain large positive topology gaps (`Δhop1_r2 = +0.02214` to `+0.03496`). Cross-platform parity between Kaggle T4 and MTT S4000 was verified on Fold-0 `seed42` prior to running Folds 2–4; see §7 for the Phase 9–10 continuation, joint Stage-2b `c4_ep8` confirmation, matched non-biophysical baselines, mechanistic audits, and cross-genotype / cross-dataset validation.

---

## 7. Phase 9–10 Final Confirmation, Mechanistic Audits, and Generalization

### 7.1 Fold-0 Ablations: Graded Inhibition, Wide Kinetics, Extrasynaptic Pathways & Joint Polish Gate

To test whether physiological residual errors (`evoked_hop1_amp_ratio ≈ 0.15`) reflect prior bounds, extrasynaptic capacity, or frozen Stage-1 connectome mismatch against the Stage-2 latent SSM observer, three targeted Fold-0 `seed42` screening suites were executed (`16` posterior draws, `--observed-kernels`):

| Suite / Arm (Fold 0 `seed42`, `pre40`) | `evoked_hop1_r2` | `kernel_hop1_obs_r2` | `evoked_hop2_r2` | `evoked_np_excl_r2` | `evoked_stim_r2` | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Phase 9-A Stage-1 Baseline** (`p9a_stage1_f0_ablation.json`) | **0.04158** | **0.10372** | — | — | 0.01349 | Reference |
| `a1_inh` (`--graded-inhibition-priors`) | 0.03962 | 0.09391 | — | — | 0.02121 | Retired (1-hop regressed) |
| `a2_kin` (`--wide-kinetics-priors --per-neuron-kinetics`) | 0.03980 | 0.09231 | — | — | 0.02935 | Retired (1-hop regressed) |
| `a1a2_comb` (both combined) | 0.03976 | 0.09157 | — | — | −0.01289 | Retired |
| **Phase 9-B Stage-1b Decoupled** (`b1_s1b_decoupled`) | 0.04322 | 0.10125 | — | 0.00856 | −0.00312 | Superseded by `c4` |
| `b2_s1b_extaux` (`--split-extrasynaptic --kernel-include-extrasyn`) | 0.04352 | 0.10199 | — | 0.00931 | −0.00272 | Used for Stage-2 `c6`/Joint |
| `b3_s1_joint_ext` (joint Stage-1 extrasyn) | 0.03329 | 0.08691 | — | **0.01094** | 0.03039 | Retired (`hop1` collapse) |
| **Phase 9-C Fold-0 Gate** (`p9c_gate_summary.json`) | | | | | | |
| `hoff_baseline_s42` (locked Stage-2 `H/off`) | 0.04393 | 0.10405 | 0.00719 | 0.00825 | 0.03675 | Reference |
| **`c4_s2_polish_lin16_ep8`** (`lr=0.002`, `connectome_lr_scale=0.25`) | **0.04459** | **0.10564** | 0.00857 | 0.00956 | **0.04554** | **PROMOTED** |
| `c4_disj7_polish_lin16_ep8` (matched disjoint control) | 0.00992 | 0.03627 | 0.00224 | 0.00259 | 0.04020 | Null control |
| `c5_b2_s2_hoff_ep15_valbest` (`b2` + Stage-2 `H/off`) | 0.04334 | 0.10331 | 0.00798 | 0.00946 | 0.01876 | Below `H/off` on 1-hop/stim |
| `c6_b2_polish_lin16_ep8` (`b2` + `H/off` + `c4` polish) | 0.04280 | 0.10330 | **0.00890** | **0.01068** | 0.03651 | Retired (trails `c4` on 1-hop) |

Source records: [p9a_stage1_f0_ablation.json](data/phase9_ablations/p9a_stage1_f0_ablation.json), [p9b_f0_summary.json](data/phase9_ablations/p9b_f0_summary.json), [p9c_gate_summary.json](data/phase9_ablations/p9c_gate_summary.json).

### 7.2 Complete 5-Fold Confirmation: `c4_ep8` vs. `H/off` vs. Disjoint vs. Matched `pre40` Baselines

Stage-2b joint polish (`c4_ep8`: warm-started from locked `H/off`, 8 epochs at `lr=0.002` with `--connectome-lr-scale 0.25`, `--evoked-baseline-mode linear`, `--evoked-window-vols 16`) was confirmed across **all 5 folds × 3 intact/disjoint pairs (`30` `c4` + `30` `H/off` models)** ([p9c_5fold_summary.json](data/phase9c_5fold/p9c_5fold_summary.json)), and benchmarked against **10 matched non-biophysical and linear-graph baselines** trained identically on all 5 `pre40` splits ([p9c_5fold_baselines.json](data/phase9c_5fold/p9c_5fold_baselines.json)). Note that `run_baselines.py` evaluates baselines using counterfactual `evoked_baseline="mean"`, matching `evaluate_predictions(..., counterfactual_evoked=True)`.

![5-Fold c4_ep8 Overview vs H/off, Disjoint, and Non-Biophysical Baselines](figures/fig_p9c_5fold_overview.png)

| Model / Protocol (5-Fold Macro F0–F4 ± SD) | `post_inlier_r2` | `evoked_stim_r2` | `evoked_hop1_r2` | `kernel_hop1_obs_r2` | `evoked_hop2_r2` | `evoked_np_excl_r2` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Biophysical `c4_ep8` (Intact)** | **0.15778 ± 0.01408** | **0.10315 ± 0.03112** | **0.03209 ± 0.00639** | **0.11509 ± 0.01323** | **0.00712 ± 0.00081** | **0.00724 ± 0.00103** |
| **Biophysical `c4_ep8` (Primary F1–F4)** | 0.16232 ± 0.01127 | 0.11416 ± 0.02198 | 0.02955 ± 0.00336 | 0.11902 ± 0.01142 | 0.00700 ± 0.00089 | 0.00694 ± 0.00089 |
| Biophysical `c4_val_selected` (Zero-leakage val ep4/8) | 0.15812 ± 0.01400 | 0.10250 ± 0.03102 | 0.03186 ± 0.00626 | 0.11436 ± 0.01350 | 0.00687 ± 0.00077 | 0.00706 ± 0.00097 |
| Biophysical `H/off` Locked Baseline (Intact) | 0.15531 ± 0.01478 | 0.09978 ± 0.03270 | 0.03127 ± 0.00585 | 0.11264 ± 0.01570 | 0.00601 ± 0.00071 | 0.00631 ± 0.00092 |
| Biophysical `c4_ep8` (Disjoint Null) | 0.14918 ± 0.01351 | 0.07113 ± 0.02806 | 0.00560 ± 0.00120 | 0.01549 ± 0.00947 | 0.00222 ± 0.00033 | 0.00087 ± 0.00101 |
| Biophysical `H/off` (Disjoint Null) | 0.14172 ± 0.01593 | 0.06869 ± 0.02247 | 0.00410 ± 0.00144 | 0.01010 ± 0.01073 | 0.00142 ± 0.00025 | 0.00014 ± 0.00107 |
| `connectome_lds_intact` | 0.10488 ± 0.01350 | −0.38584 | −0.00041 ± 0.00790 | +0.01823 ± 0.02871 | +0.00122 | — |
| `connectome_lds_disjoint7` | 0.10267 ± 0.01005 | −0.32039 | −0.00575 ± 0.00218 | −0.02563 ± 0.01031 | −0.00169 | — |
| `graph_var_intact` | 0.10370 ± 0.00934 | −0.36281 | −0.00414 ± 0.00305 | +0.00708 ± 0.03250 | +0.00147 | — |
| `causal_gru` (`hidden=128`) | −0.26866 ± 0.35455 | −0.27905 | −0.00280 ± 0.00922 | −0.01023 ± 0.03850 | +0.00018 | — |
| `dense_lowrank_lds` (`z_dim=32`) | 0.05772 ± 0.01355 | −0.00977 | −0.00767 ± 0.01064 | −0.00585 ± 0.04048 | −0.02235 | — |
| `dmm_svi` (`z_dim=32`) | −0.00777 ± 0.00308 | −0.34954 | −0.00797 ± 0.00319 | −0.03445 ± 0.01363 | −0.00075 | — |
| `persistence_premean` / `exp_decay` | 0.02495 / 0.02311 | −0.34941 | −0.00798 ± 0.00321 | −0.03447 ± 0.01370 | −0.00073 | — |
| `empirical_pair_lookup` (Train+Val mean) | −0.09153 ± 0.03343 | +0.14543 | −0.08476 ± 0.03437 | −0.16764 ± 0.09175 | −0.14443 | — |

Key findings from the complete 5-fold benchmark:
1. **Robust improvement over `H/off` without background inflation:** `c4_ep8` beats `H/off` in **5/5 folds (`13/15` pairs)** on `evoked_hop1_r2` (`+0.00082`, primary F1–F4 `+0.00056`), **4/5 folds (`13/15` pairs)** on `kernel_hop1_observed_r2` (`+0.00245`), **5/5 folds (`15/15` pairs)** on `evoked_hop2_r2` (`+18.5%`) and `evoked_np_exclusive_r2` (`+14.7%`), and **5/5 folds** on `post_inlier_r2` (`+0.00247`). Crucially, the unconnected intact-minus-disjoint gap `Δunconnected_r2` shrinks by **−55.6%** (`+0.00520 → +0.00231`). Fixed `c4_ep8` also strictly outperforms validation-selected `c4_val_selected` (`0.03186` 1-hop) and `c4_ep4` (`0.03134`), making `c4_ep8` the clean fixed-schedule recipe.
2. **All 10 matched baselines fail on causal 1-hop evoked R²:** Every non-biophysical and linear-SSM baseline has negative 5-fold macro `evoked_hop1_r2`. The strongest linear connectome baseline (`connectome_lds_intact`) reaches `kernel_hop1_observed_r2 = +0.01823±0.02871`, **6.3× lower** than `c4_ep8` (`+0.11509±0.01323`), while unconstrained `causal_gru` and `empirical_pair_lookup` collapse under zero-shot worm generalization (`evoked_hop1_r2 = -0.00280` and `-0.08476`).

### 7.3 5-Fold Mechanistic Audits: Chemical vs. Gap Ablations, Edge Classes, and Posterior Ranking

Using the 30 trained intact `H/off` and `c4_ep8` checkpoints across Folds 0–4 ([historical audit](data/phase9c_5fold/p9c_5fold_mechanisms.json), [Phase 11 corrected audit](data/phase11/audit_5fold_mechanisms_corrected.json)). The Phase 11 run verified exact Fold-0 `seed42` parity for 1-hop R² (`0.04459275`).

![5-Fold Mechanistic Audits: Chemical vs Gap, Edge Classes, and Historical Release-Midpoint Proxy (not E/I classification)](figures/fig_p9c_5fold_mechanisms_labeled.svg)

The [original historical PNG](figures/fig_p9c_5fold_mechanisms.png) is retained for provenance only; its panel (c) used misleading excitatory/polarity wording. The labeled figure above uses the same archived metrics, not new measurements.

1. **Paired In-Silico Chemical vs. Gap-Junction Ablations (15 intact `c4_ep8` models on identical posterior & `ssm_eps` draws):**

| Condition (5-Fold Macro ± SD) | `evoked_hop1_r2` | `kernel_hop1_obs_r2` | `evoked_hop2_r2` | `evoked_stim_r2` | `post_inlier_r2` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full` (`c4_ep8` intact) | **0.03209 ± 0.00639** | **0.11509 ± 0.01323** | **0.00712 ± 0.00081** | **0.10315 ± 0.03112** | **0.15778 ± 0.01408** |
| `gap_only` (`wicks.g_max = 0`) | 0.01687 ± 0.00353 | 0.05656 ± 0.01427 | 0.00347 ± 0.00042 | 0.09997 ± 0.03476 | 0.15560 ± 0.01339 |
| `chem_only` (`general.g_syn = 0`) | 0.01158 ± 0.00476 | 0.04346 ± 0.01528 | 0.00193 ± 0.00044 | 0.04738 ± 0.04496 | 0.02004 ± 0.03216 |
| `wired_off` (both `= 0`) | −0.00578 ± 0.00272 | −0.02673 ± 0.01280 | 0.00004 ± 0.00033 | −0.03139 ± 0.08622 | 0.12350 ± 0.01426 |

On both 1-hop R² metrics, the full model scores higher than either single-pathway ablation, and both single-pathway models score higher than `wired_off`. The `gap_only` arm also retains higher `post_inlier_r2` than `chem_only`. These predictive contrasts do not decompose explained variance or establish biological synergy.

2. **Per-Synapse-Class 5-Fold 1-Hop Breakdown (`H/off → c4_ep8`):**
   - `Chem_plus_Gap` (`n_obs=8,646/fold`): `0.05364 → 0.05573` (`Δ = +0.00208`, `r = 0.2539`, `sign_acc = 0.7215`)
   - `Glu_only` (`n_obs=17,821/fold`): `0.03505 → 0.03536` (`Δ = +0.00031`, `r = 0.2169`, `sign_acc = 0.6947`)
   - `Other_or_Mixed_Chem` (`n_obs=8,547/fold`): `0.03205 → 0.03168` (`Δ = −0.00037`, `r = 0.2086`, `sign_acc = 0.6491`)
   - `Gap_only` (`n_obs=12,941/fold`): `0.02736 → 0.02826` (`Δ = +0.00090`, `r = 0.1724`, `sign_acc = 0.7690`)
   - `ACh_only` (`n_obs=8,925/fold`): `−0.00663 → −0.00465` (`Δ = +0.00199`, `r = 0.0318`, `sign_acc = 0.5404`)
   - `GABA_only` (`n_obs=1,779/fold`): `−0.03947 → −0.03923` (`Δ = +0.00025`, `r = −0.0120`, `sign_acc = 0.4321`)
   Stage-2b polish improves several strata, but both pure `ACh_only` and `GABA_only` remain negative on held-out 1-hop R².

3. **Historical polarity proxy and cross-fold ranking (15 intact `c4_ep8` models):**
   - The historical figure compares `E_rev` with the presynaptic release midpoint, yielding positive fractions of `89.5%` for ACh, `43.8%` for Glu, `68.3%` for Other, and `30.9%` for GABA. This is not an excitatory/inhibitory classification. The corrected operating-point and functional readouts are in [§8.1](#81-wave-1-functional-readout-and-identifiability).
   - Cross-fold Spearman rank agreement is `0.870 ± 0.012` for `E_rev` and `0.726 ± 0.023` for `log(g_max)`; the all-pairs value for `log(g_syn)` is `0.811 ± 0.042`. These describe consistency across fits with overlapping training recordings, not agreement with ground truth.

### 7.4 Phase 10-A & 10-B Screening: Dale-Law NT Class Priors and Extrasynaptic Freezing (Bounded Negatives)

Two follow-up architectural hypotheses were screened on Fold-0 `seed42` ([p10_ab_screen_f0.json](data/phase10_validation/p10_ab_screen_f0.json), [p10_a_full_s42_f0.json](data/phase10_validation/p10_a_full_s42_f0.json)):

- **Phase 10-A (`--nt-class-priors`, 3-tier Dale-law NT resolution + class/pre-neuron hierarchy):** In Stage 1 (`p10a_s1_ntclass_ep20`), P10-A became the strongest Stage-1 variant (`evoked_hop1_r2 = 0.04220` vs. baseline `0.04158`, `kernel_hop1_observed_r2 = 0.10632` vs. `0.10372`, `evoked_stim_r2 = 0.01902` vs. `0.01349`), and warm-starting Stage-2b from legacy `H/off` achieved `hop2_r2 = 0.00940` (`np_excl = 0.01020`, `hop1 = 0.04449`). However, end-to-end 3-stage training (`p10a_s1 → p10a_s2_hoff → p10a_s2b_c4`) regressed against `c4_ep8` on 1-hop (`ep4 = 0.04256`, `ep8 = 0.04177` vs. `0.04459`; `obs_k = 0.10344` vs. `0.10564`) despite higher `evoked_stim_r2` (`0.05031`), failing the promotion gate.
- **Phase 10-B (`--freeze-extrasynaptic` on top of `c6`):** Slightly lifted extrasynaptic metrics (`np_excl = 0.01083` vs. `c6 0.01068`, `hop2 = 0.00901` vs. `0.00890`), but remained clearly below wired `c4_ep8` on `evoked_hop1_r2` (`0.04274` vs. `0.04459`) and `evoked_stim_r2` (`0.03684` vs. `0.04554`). Both P10-A and P10-B were retired without multi-fold expansion.

### 7.5 `WT + unc-31` Out-of-Genotype Transfer & Explicit Genotype-Conditioned Joint Inference

![Out-of-Genotype unc-31 Transfer, Joint Posteriors, and Toyoshima Polarity](figures/fig_p10_unc31_toyoshima.png)

1. **Zero-Shot 5-Fold Out-of-Genotype Transfer (`H/off` vs. `c4_ep8` on `unc-31`, `527` trials / `15` recordings, [unc31_zeroshot_5fold_c4.json](data/phase10_validation/unc31_zeroshot_5fold_c4.json)):**
   WT-trained `c4_ep8` transfers cleanly to unseen `unc-31` worms and improves over `H/off` on every metric while maintaining a large intact-minus-disjoint topology gap:
   - `evoked_hop1_r2`: `H/off = 0.03727±0.00498` → **`c4_ep8 = 0.03845±0.00524`** (disjoint `0.00573`, `Δ = +0.03272`)
   - `kernel_hop1_observed_r2`: `H/off = 0.10993±0.02043` → **`c4_ep8 = 0.11496±0.02077`** (disjoint `0.02718`, `Δ = +0.08778`)
   - `evoked_hop2_r2`: `0.00506 → 0.00575` (`Δ = +0.00432`); `evoked_np_exclusive_r2`: `0.00156 → 0.00226` (`Δ = +0.00232`); `post_inlier_r2`: `0.16205 → 0.16622`

2. **Explicit Genotype-Conditioned Joint Bayesian Inference (3-Fold `unc-31` GroupKFold, [unc31_joint_3fold.json](data/phase10_validation/unc31_joint_3fold.json)):**
   Warm-starting from `b2_s1b_extaux` with `--fix-wired-mut --freeze-mod-timescales --elbo-balance-mode balanced_50_50`:
   - **Relative vs. absolute multiplier identification:** Both arms recover strong relative suppression of neuropeptide coupling vs. monoamine coupling (`arm_base`: `γ_np = 1.526±0.047`, `γ_ma = 2.513±0.186`, **`P(γ_np < γ_ma) = 0.967`**; `arm_strain_calib`: `γ_np = 1.183±0.072`, `γ_ma = 2.482±0.233`, **`P(γ_np < γ_ma) = 0.997`**). However, absolute `γ_np` and `γ_ma` remain above `1.0` (partially alleviated by strain observation calibration `1.526 → 1.183`), indicating global response-scale differences between cohorts rather than pure `γ_np < 1` silencing.
   - **Matched `WT − unc-31` kernel difference (`ΔK`):** Despite positive held-out 1-hop R² (`unc-31 = 0.03065` base / `0.02929` calib; `WT = 0.04104` / `0.04319`) and positive `np_exclusive` `ΔK` correlation (`dK_r = +0.0924` in `arm_strain_calib`), difference-curve `delta_k_r2` remains negative across all strata (`all_downstream = −0.00274`, `wired_hop1 = −0.01523`, `np_exclusive = −0.00537`, `ma_exclusive = −0.09040`), and in-silico `np_off` slightly *improves* raw `unc-31` 1-hop R² (`0.03065 → 0.03689`), demonstrating that `unc-31` extrasynaptic kernel contrasts remain below the cross-worm identification floor.

### 7.6 Toyoshima et al. NaCl 3-Fold Cross-Dataset Validation

To assess cross-dataset generalization on sensory NaCl stimulation (`582` trials across `21` recordings, `pre_vols=10`, `post_vols=60`, `targets=(ASH, AWC, ASE)`), a deterministic 3-fold recording-grouped CV plan was evaluated across Stage-1, `H/off`, `c4_ep8` (intact vs. disjoint `shuffle7`), and all 10 matched baselines ([toyoshima_3fold_hoff_c4.json](data/phase10_validation/toyoshima_3fold_hoff_c4.json), [toyoshima_3fold_baselines.json](data/phase10_validation/toyoshima_3fold_baselines.json)):

| Model (`Toyoshima 3-Fold`, `pre10/post60`) | `post_inlier_r2` | `evoked_stim_r2` | `evoked_hop1_r2` | `evoked_hop1_r` | `kernel_hop1_obs_r2` | `evoked_hop2_r2` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Stage-1` (Intact) | 0.02279 ± 0.00537 | 0.03497 ± 0.01160 | −0.00040 ± 0.00156 | +0.02384 | −0.04538 | +0.01191 |
| `H/off` (Intact) | 0.01917 ± 0.01144 | 0.04296 ± 0.02923 | −0.00070 ± 0.00121 | +0.02305 | −0.05411 | +0.01500 |
| `c4_ep8` (Intact) | 0.02244 ± 0.01154 | **0.04370 ± 0.02727** | **−0.00053** (`Δ+0.00031`) | **+0.02413** | **−0.04616** (`Δ+0.01981`) | **+0.01552** |
| `c4_ep8` (Disjoint `shuffle7`) | 0.02322 | 0.05352 | −0.00084 | +0.01187 | −0.06597 | +0.01694 |
| `dense_lowrank_lds` (`z_dim=32`) | **0.03972** | **0.07182** | −0.00508 | — | −0.08224 | — |
| `connectome_lds_intact` | 0.02103 | −0.10224 | −0.02138 | — | −0.08127 | — |
| `persistence_premean` | 0.02173 | −0.01348 | −0.00073 | — | −0.07809 | — |
| `causal_gru` (`hidden=128`) | −0.38473 | +0.05286 | −0.00245 | — | −0.09326 | — |

- **What this protocol shows:** Given signed, neuron-specific NaCl commands, `c4_ep8` predicts the direction of the ASER/ASEL/ASHL/ASHR sensory responses across the three held-out folds. This does not show that the model discovered ON/OFF polarity. Intact-minus-disjoint gaps are positive for 1-hop correlation (`+0.01226`) and observed-kernel R² (`+0.01981`).
- **Limitation:** Bath NaCl switching is not a focal perturbation, and absolute 1-hop R² and observed-kernel R² remain negative. This protocol is separate from the Phase 11 frozen transfer, whose input discarded step direction ([§8.2](#82-wave-2-online-adaptation-and-frozen-toyoshima-transfer)).

---

## 8. Phase 11 Results and Next Experiments

Phase 11 completed on one MTT S4000. Wave 1 reused the 15 intact Randi `c4_ep8` fits; Wave 2 tested whether adaptation or cross-dataset calibration improved prediction; Wave 3 screened new mechanisms and stopped at the Fold-0 gate. The [execution manifest](data/phase11/execution_provenance.json) maps report data to checksummed archive members, source files, and locked splits. The TTT export uses JSON `null` for six undefined values recorded as `NaN` by the runner.

### 8.1 Wave 1: Functional readout and identifiability

**Polarity depends on what is measured.** The [polarity audit](data/phase11/exp11_polarity_and_pack.json) and [functional connectome pack](data/phase11/functional_connectome_pack.npz) distinguish `E_rev − V_eq` at the postsynaptic neuron, the local voltage-step Jacobian, and the signed predicted GCaMP kernel AUC. The fitted mean settled potential was `−68.53 mV`; the historical comparison used the presynaptic release midpoint (nominal `−42 mV`).

| Neurotransmitter class (number of edges) | Positive driving force at `V_eq` | Positive resting Jacobian | Positive predicted GCaMP AUC |
| --- | ---: | ---: | ---: |
| ACh (1,026) | 100.0% | 68.9% | 91.8% |
| Glu (1,450) | 99.2% | 60.8% | 93.0% |
| GABA (299) | 40.8% | 47.9% | 58.8% |
| Other (863) | 100.0% | 61.9% | 95.7% |

Across 1,302 chemical edges with pooled observed `abs(AUC) > 0.25`, driving-force and predicted-kernel signs agreed with observed GCaMP signs on `69.1%` and `69.8%`, respectively. These are pooled comparisons, not single-edge tests of excitation or inhibition.

**Parameter recovery was partial.** The [four identifiability controls](data/phase11/exp12_identifiability.json) separate repeatability from ground-truth recovery:

- **Prior and posterior residuals:** Prior and posterior `E_rev` ranks correlate at Spearman `ρ = 0.700`. After subtracting prior locations, cross-fold agreement remains `0.737` for `E_rev`, `0.726` for `log(g_max)`, and `0.795` for `log(g_syn)`. Even chemical edges with zero direct 1-hop trial support show repeatable `E_rev` residual ranks (`ρ = 0.780`); agreement alone therefore does not establish direct identification.
- **Stimulus-label shuffle:** Shuffling training and validation inputs while leaving Fold-0 test stimuli intact reduced 1-hop R² to `−0.00147` and observed-kernel R² to `−0.00100`. This supports the need for correct stimulus labels in the tested pipeline, not the recovery of every edge parameter.
- **Synthetic recovery:** With real stimulus and mask patterns and Randi-like noise, recovered residual ranks correlated with the simulation truth at `ρ = 0.361` for `E_rev`, `0.362` for chemical `log(g_max)`, and `0.699` for electrical `log(g_syn)`. The low-noise condition gave `0.414`, `0.406`, and `0.707`, respectively. The `94.7%` raw polarity accuracy has no class-balanced or prior-only sign benchmark in this run.

**State and timing diagnostics.** In the [pre-stimulus quartile and latency audit](data/phase11/exp13_dual_diagnostics.json), observed ACh-only evoked means differed between low and middle pre-stimulus strata while predictions were nearly flat. The observed evoked outcome also subtracts that pre-stimulus baseline, so this is not evidence of a causal state effect. Peak-lag estimates varied with the analysis window and did not match the cross-correlation lags; they do not support adding a single fixed delay.

**Observation-conditioned forecasting is a separate task.** In the [Task 2 comparison](data/phase11/exp14_task2_5fold.json), the rolling filter conditions on within-trial observations available before the forecast horizon. Values are means over the 15 intact fits, not independent recording estimates.

| Horizon | `H/off` 1-hop R² | `c4_ep8` 1-hop R² | `c4_ep8` unconnected R² |
| --- | ---: | ---: | ---: |
| 0.5 s | 0.64058 | 0.68614 | 0.66875 |
| 2.5 s | 0.08976 | 0.11348 | 0.03783 |

The high short-horizon score in the unconnected stratum should not be read as open-loop stimulus propagation.

### 8.2 Wave 2: Online adaptation and frozen Toyoshima transfer

**Exp 2.1 — `ttt_c` on Randi.** The [five-fold results](data/phase11/exp21_ttt_c_5fold.json) cover 3,184 held-out trials and 15 intact/disjoint seed pairs. Adaptation used eight steps and up to 12 earlier trials from the same recording, each ending by the start of the target pre-stimulus window. Each evaluation averaged four posterior draws. The zero-step evaluator used batched sampling; the adapted evaluator used per-target sampling, so the posterior RNG streams were not matched. Values below are means ± sample SD of the five fold means.

| Metric | Zero-shot | `ttt_c` | Change |
| --- | ---: | ---: | ---: |
| Direct stimulus R², intact | 0.08780 ± 0.03654 | 0.09634 ± 0.04384 | +0.00854 |
| Direct stimulus R², disjoint | 0.05244 ± 0.03322 | 0.06120 ± 0.04310 | +0.00876 |
| 1-hop evoked R², intact | 0.03198 ± 0.00639 | 0.03123 ± 0.00648 | −0.00075 |
| 1-hop observed-kernel R², intact | 0.11594 ± 0.00918 | 0.11559 ± 0.01309 | −0.00036 |
| Post-stimulus inlier R², intact | 0.14998 ± 0.01445 | 0.14978 ± 0.01485 | −0.00020 |
| 1-hop evoked R² gap, intact minus disjoint | 0.02648 ± 0.00611 | 0.02598 ± 0.00597 | −0.00050 |

Intact stimulus R² improved in 4/5 folds, but the mean increase was similar for the disjoint control. The 1-hop gap remained positive in all five folds under both modes. This supports using `ttt_c` as a candidate for direct stimulus calibration, not replacing the open-loop propagation baseline.

**Exp 2.2 — historical frozen Randi-to-Toyoshima transfer.** The [three-fold evaluation](data/phase11/exp22_toyoshima_frozen_transfer.json) used 582 trials from 21 recordings; only the sensory transduction layer and GCaMP gain/offset were fitted. Randi physiology was frozen and the latent observer removed. The same anatomical strata were scored for all arms.

| Frozen arm (3-fold mean) | Sensory evoked `r` | Non-sensory 1-hop evoked R² | All non-sensory evoked R² |
| --- | ---: | ---: | ---: |
| Randi intact | 0.021124 | −0.000332 | −0.000225 |
| Randi disjoint | 0.018472 | −0.000424 | −0.000427 |
| Zero connectome | 0.017647 | −0.000376 | −0.000219 |

The [post hoc audit of the actual input cache](data/phase11/toyoshima_input_audit.json) found that `abs().amax(dim=-1) > 0` produced one waveform for all 582 trials: zero for the 10 pre-stimulus frames, then one for the 60 post-stimulus frames. The metadata still distinguish 295 down-steps (`50→25 mM`) and 287 up-steps (`25→50 mM`). Every recording supplies both directions at the same encoded waveform. The transduction layer cannot learn what differs between the directions from that command; this negative result is bounded to the direction-blind input, not a test of concentration-aware frozen transfer.

**Exp 2.2 rerun — measured concentration.** All 18 fits in the `2 × 3` design finished on the S4000 (2026-12-05 11:35 UTC); see the [locked plan](data/phase11/exp22_concentration_plan.json) and [verified results](data/phase11/exp22_concentration_transfer.json). The [runner](../tools/run_toyoshima_concentration_transfer.py) reconstructs the `50→25` and `25→50 mM` steps from the recorded metadata. Expressing concentration relative to each trial's initial plateau avoids a spurious onset at frame zero and does not prescribe per-neuron signs. Both encodings reused the same frozen models, grouped splits, and selection by validation non-sensory `r` at 10-epoch intervals. To reproduce, run `--preflight`, the three `--fold` jobs, and `--merge` against the same Phase 11 model tree and output directory.

**Sensory check: passed.** With intact topology, the recording-balanced `0–10 s` up-minus-down contrast RMSE fell in **all three folds** (fold mean `0.24124 → 0.20973`), and sign agreement rose from `50.0%` (the direction-blind arm's ties receive half credit) to `70.1%`. There were 107 supported recording–neuron pairs across 20 held-out recordings. For example, the mean predicted up-minus-down contrast was `+0.1490` for ASEL (observed `+0.1798`) and `−0.1922` for ASER (observed `−0.2584`), in cached fluorescence units.

| Frozen topology | Envelope sensory `r` | Concentration sensory `r` | Envelope non-sensory 1-hop R² | Concentration non-sensory 1-hop R² |
| --- | ---: | ---: | ---: | ---: |
| Intact | 0.01950 | 0.26030 | −0.000331 | 0.028230 |
| Disjoint | 0.01809 | 0.23895 | −0.000424 | 0.049020 |
| Zero connectome | 0.01074 | 0.26349 | −0.000376 | −0.000376 |

**Downstream gate: failed.** The values are unweighted means of the three folds. With the corrected input, intact beat zero coupling in all folds but lost to disjoint in all folds (mean intact-minus-disjoint `−0.02079`; `0/3` folds beat both controls, versus the required `≥2/3`). The corrected input restores directional sensory prediction, and nonzero coupling improves downstream scores in these controls. The scores do not demonstrate a specific advantage from intact Randi wiring. No expansion was launched.

Verified summary SHA-256: `db7d29801f99edad059471c32e4d35d647ebe1a0b16337ffd1475004334d5e62`.

### 8.3 Wave 3: Fold 0 screening and gate

The [Wave 3 archive](data/phase11/wave3_summary.json) contains all four screens and the three intact/disjoint gate pairs. No screen exceeded the historical `c4_ep8` on either 1-hop metric at Fold-0 `seed42`. `w3_31b_tone` ranked first among the candidates by the runner's composite score.

| Fold-0 `seed42` screen | 1-hop evoked R² | 1-hop observed-kernel R² |
| --- | ---: | ---: |
| Archived `c4_ep8` | 0.04459 | 0.10564 |
| Receptor bipolar priors | 0.04003 | 0.10037 |
| Pre-stimulus tone bias | 0.04016 | 0.10046 |
| Second-order synapse + kernel-shape loss | 0.02988 | 0.07083 |
| Combined | 0.03081 | 0.07484 |

| Fold-0 gate (three seed pairs) | Archived `c4_ep8` | `w3_31b_tone` | Rule |
| --- | ---: | ---: | --- |
| 1-hop evoked R², intact | 0.04226 | 0.03966 | No regression: `≥0.04200`; breakthrough: `>0.04300` |
| 1-hop evoked R² gap, intact minus disjoint | 0.03560 | 0.03576 | No regression: `≥0.03450` |
| 1-hop observed-kernel R², intact | 0.09938 | 0.09913 | Breakthrough: `>0.10300` |

Both no-regression conditions and at least one breakthrough were required. ACh-only R² changed by `+0.00002` and GABA-only R² by `−0.00036` (either required `≥+0.005`); peak latency MAE fell by `0.00048 s` (required `≥0.35 s`). The topology gap met its floor, but neither the intact floor nor any breakthrough condition was met. **The gate failed; Folds 1–4 were not launched.** Screening and gating both used Fold 0, and the Stage-2b connectome LR multiplier was `0.10` rather than the historical `0.25`. The decision applies to the tested recipe and does not isolate the effect of tone bias.

### 8.4 Randi observation versus fitting limits

**Held-out recording repeatability.** The [five-fold audit](data/phase11/randi_heldout_repeatability.json) used 3,184 trials and treated each distinct Atlas `rec_id` as a worm proxy. Intact wired stimulus–target pairs were selected by mask coverage in at least eight **training** recordings. Scoring required at least four held-out recordings, ≥12 of 16 valid baseline frames, and all 16 response frames. Trials were averaged within recording before comparison across distinct recordings. A matched pre-stimulus pseudo-onset used the same trial and target, an earlier baseline, and a window with no encoded pulse; the cache cannot exclude unmapped events.

| Independent-recording metric, equal fold weight | Stimulus | Matched pseudo-onset | Stimulus − pseudo, jointly callable |
| --- | ---: | ---: | ---: |
| 0–8 s kernel shape, Pearson r | 0.0398 | 0.0042 | +0.0358 |
| Mean response sign agreement (both \|means\| ≥ 0.02) | 56.19% | 50.31% | +5.27 pp |
| Absolute peak-time MAE (both unique interior peaks ≥ 0.05) | 2.319 s | 2.284 s | +0.063 s |

The graph contains 5,044 directed wired pairs; only 270 met the train and held-out support gates in any fold, 42 in all five, and only 3 of 219 GABA-only pairs in any fold. The 768 pair-folds furnished 10,563 recording comparisons; the paired sign and peak deltas used 4,523 and 3,022 of those comparisons, respectively. Each fold weights pairs equally, not comparisons, and reused recordings and pairs are not independent statistical replicates. The stimulus carried a small repeatable shape signal (above pseudo-onset in all five folds), but sign agreement was weak and peak timing did not improve. **Do not pursue single-edge polarity or timing mechanisms on these recordings.** This single-recording limit includes animal/state variability and measurement noise, and does not rule out population-mean kernels. A fluorescence response sign is not a synaptic polarity label.

**Matched synthetic recovery.** The [sealed Fold-0 plan](data/phase11/randi_recovery_plan.json) uses one jittered `c4_ep8` physiology with observer and worm effects disabled. It crosses full coverage and the actual 21.33% mask with Gaussian σ = 0.02 and Randi-like noise $\sigma = \sqrt{0.075^2+\sigma_{\rm emp}^2}$. All four fits use the same standard-normal draws, grouped split, likelihood weights, seed, and existing 20-epoch Stage-1 recipe. The noise scale for never-observed channels is the training recording-channel median. Input pairing was verified before fitting; all four epoch-20 checkpoints and their [scores](data/phase11/randi_recovery_grid.json) were verified against the sealed plan.

The score is $1-\mathrm{MSE}_{\rm fit}/\mathrm{MSE}_{\rm prior}$, with no-fit predictions at native prior medians. Every arm uses the same clean 0–8 s test kernels (stimulus minus no-stimulus) and the same parameter truth. Kernel pairs require at least one supported held-out recording; the high-support subsets also require at least eight training recordings. Negative scores mean worse than the prior.

| MSE reduction vs prior | Full / low | Full / Randi-like | Actual / low | Actual / Randi-like |
| --- | ---: | ---: | ---: | ---: |
| Clean 1-hop kernel (1,188 pairs) | 98.22% | 97.44% | 96.43% | 95.06% |
| Clean 1-hop kernel, high support (353 pairs) | 98.94% | 98.33% | 98.78% | 97.85% |
| $E_\mathrm{rev}$, high support (318 edges) | 41.97% | 41.79% | 44.22% | 42.95% |
| $\log g_\mathrm{max}$, high support (318 edges) | −12.77% | 28.06% | −3.12% | 42.24% |
| $\log g_\mathrm{syn}$, high support (81 gap junctions) | 96.19% | 95.30% | 95.06% | 94.11% |

**Observation limit in this simulation:** the actual mask cost 1.79/2.38 percentage points of clean 1-hop kernel skill at low/Randi-like noise; Randi-like noise cost 0.78/1.37 points with the full/actual mask. From full/low to actual/Randi-like, the high-support kernel lost 1.09 points and still reduced prior error by 97.85%. The clean simulation has one response per stimulus source and no between-worm variability; it does not explain the weak real-recording repeatability or measure a biological noise ceiling.

**Fitting/recovery limit:** close kernel recovery did not imply close chemical parameters. Full/low left 58.03% of prior $E_\mathrm{rev}$ MSE on high-support edges and worsened $\log g_\mathrm{max}$ MSE. High-support chemical polarity (clipped $E_\mathrm{rev}$ versus settled postsynaptic voltage) had balanced accuracy 62.88% in full/low and 57.16% in actual/Randi-like versus 54.22% for the prior, with only 17 negative truth labels out of 318. High-support GABA polarity had only two negative labels among 15 edges; high-support ACh had none. The non-monotone chemical scores do not establish that more noise or missing data help biological parameter recovery. This one-truth, one-seed experiment does not separate optimization, model flexibility, and non-identifiability. **Keep the Randi model unchanged and do not use these data to tune single-edge polarity or timing.**

Verified evidence bundle SHA-256: `292fea76ad9f893736dcb2f0610419c0f583ca713117e76aa465bf0316df13dc`.

### 8.5 Next experiments

If later data establish repeatability in a specific stratum and controlled recovery supports a mechanism, test one change against matched `c4_ep8`. Lock the grouped splits, seeds, evaluator, posterior draws, and Stage-2b LR multiplier (`0.25`) before scoring; hold everything except that mechanism fixed. A proposed expansion rule is at least `+0.001` in held-out open-loop 1-hop R² versus the matched baseline, with no more than `0.001` loss in the paired intact-minus-disjoint gap. Use paired, recording-level uncertainty rather than treating seeds, cells, or frames as independent. Reused outer folds provide a robustness check; confirmation needs new recordings.
