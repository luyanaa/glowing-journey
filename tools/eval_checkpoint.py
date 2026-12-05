#!/usr/bin/env python3
"""Evaluate a trained VAE checkpoint on a fixed split file with 16 posterior samples."""
import argparse
import json
import os
import sys

import numpy as np
import pyro
import torch
from torch.utils.data import DataLoader, Subset

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import c302
import vae
from pyro_svi_vae import evaluate_predictions
from utils import RandiTrialDataset


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--split-file", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--shuffle-seed", default=None, type=int)
    p.add_argument("--no-prestim-encoder", action="store_true")
    p.add_argument("--per-neuron-kinetics", action="store_true")
    p.add_argument("--wide-kinetics-priors", action="store_true")
    p.add_argument("--graded-inhibition-priors", action="store_true")
    p.add_argument("--nt-class-priors", action="store_true")
    p.add_argument("--receptor-bipolar-priors", action="store_true")
    p.add_argument("--syn-second-order", action="store_true")
    p.add_argument("--prestim-tone-bias", action="store_true")
    p.add_argument("--per-edge-release", action="store_true")
    p.add_argument("--per-neuron-stim-gain", action="store_true")
    p.add_argument("--wide-amp-priors", action="store_true")
    p.add_argument("--evoked-syn-priors", action="store_true")
    p.add_argument("--direct-global-guide", action="store_true")
    p.add_argument("--use-extrasynaptic", action="store_true")
    p.add_argument("--split-extrasynaptic", action="store_true")
    p.add_argument("--syn-filter", action="store_true")
    p.add_argument("--prestim-oscillatory", action="store_true")
    p.add_argument("--dimensionless-physiology", action="store_true")
    p.add_argument("--heterogeneous-leak-gauge", action="store_true")
    p.add_argument("--latent-ssm", action="store_true")
    p.add_argument("--latent-ssm-dim", default=16, type=int)
    p.add_argument("--ssm-encoder", choices=["pooling", "gru"], default="pooling")
    p.add_argument("--ssm-split-latent", action="store_true")
    p.add_argument("--ssm-artifact-dim", default=8, type=int)
    p.add_argument("--ssm-variational-traj", action="store_true")
    p.add_argument("--ssm-smoother", action="store_true")
    p.add_argument("--ssm-state-observer", action="store_true")
    p.add_argument("--ssm-min-decay", default=0.0, type=float)
    p.add_argument("--worm-latent-dim", default=0, type=int)
    p.add_argument("--shuffle-disjoint", action="store_true")
    p.add_argument("--history-vols", default=0, type=int)
    p.add_argument("--tau-np-prior", default=4.0, type=float)
    p.add_argument("--tau-ma-prior", default=1.0, type=float)
    p.add_argument("--tau-mod-prior-std", default=0.5, type=float)
    p.add_argument("--stim-actuator", action="store_true")
    p.add_argument("--stim-tau-rise", default=0.08, type=float)
    p.add_argument("--stim-tau-decay", default=0.4, type=float)
    p.add_argument("--substeps", default=2, type=int)
    p.add_argument("--batch-size", default=256, type=int)
    p.add_argument("--eval-seed", default=42, type=int,
                   help="RNG seed for deterministic posterior predictive draws")
    p.add_argument("--num-samples", default=16, type=int)
    p.add_argument("--pre-vols", default=10, type=int)
    p.add_argument("--observed-kernels", action="store_true",
                   help="Score hop1 kernels using observed samples and require full-window aggregate support")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = RandiTrialDataset.load(args.cache)
    with open(args.split_file) as fh:
        split = json.load(fh)
    test_idx = [int(i) for i in split["test"]]
    loader = DataLoader(Subset(dataset, test_idx), batch_size=max(1, int(args.batch_size)), shuffle=False)

    snap = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_config = snap.get("MODEL_CONFIG", {})
    observer_config = snap.get("OBSERVER_CONFIG", {})
    ms = snap["MODEL_STATE"]
    tau_t = ms.get("guide.tau_ca_loc", ms.get("guide.tau_ca_loc_unconstrained"))
    eff_per_neuron_kin = bool(args.per_neuron_kinetics or (tau_t is not None and tau_t.ndim >= 1))
    eff_wide_kin = bool(args.wide_kinetics_priors or model_config.get("wide_kinetics_priors", False))
    eff_graded_inh = bool(args.graded_inhibition_priors or model_config.get("graded_inhibition_priors", False))
    eff_nt_class = bool(
        args.nt_class_priors
        or model_config.get("nt_class_priors", False)
        or any("wicks_g_max_class_z" in k for k in ms)
    )
    eff_receptor_bipolar = bool(
        args.receptor_bipolar_priors
        or model_config.get("receptor_bipolar_priors", False)
        or any("wicks_E_rev_post_by_nt_z" in k for k in ms)
    )
    eff_syn_second_order = bool(
        args.syn_second_order
        or model_config.get("syn_second_order", False)
        or any("tau_syn_rise_class" in k for k in ms)
    )
    eff_prestim_tone = bool(
        args.prestim_tone_bias
        or model_config.get("prestim_tone_bias", False)
        or any("prestim_tone_alpha" in k for k in ms)
    )
    eff_split_extra = bool(
        args.split_extrasynaptic or any("extrasyn_np_gain" in k or "extrasyn_ma_gain" in k for k in ms)
    )
    eff_use_extra = bool(
        args.use_extrasynaptic or eff_split_extra or any("extrasyn_gain" in k for k in ms)
    )

    step = c302.readConnectome(
        os.path.join(REPO, "data/CElegansNeuronTables.xls"),
        use_extrasynaptic=eff_use_extra,
        per_edge_release=args.per_edge_release,
        per_neuron_stim_gain=args.per_neuron_stim_gain,
        wide_amp_priors=args.wide_amp_priors,
        evoked_syn_priors=args.evoked_syn_priors,
        dimensionless=args.dimensionless_physiology,
        leak_gauge=("zero_mean_log" if args.heterogeneous_leak_gauge else "unit"),
        split_extrasynaptic=eff_split_extra,
        use_syn_filter=args.syn_filter,
        tau_np_prior=args.tau_np_prior,
        tau_ma_prior=args.tau_ma_prior,
        tau_mod_prior_std=args.tau_mod_prior_std,
        shuffle_seed=args.shuffle_seed,
        shuffle_disjoint=args.shuffle_disjoint,
        graded_inhibition_priors=eff_graded_inh,
        nt_class_priors=eff_nt_class,
        receptor_bipolar_priors=eff_receptor_bipolar,
        syn_second_order=eff_syn_second_order,
    )
    use_prestim = not args.no_prestim_encoder
    if observer_config:
        if not (args.latent_ssm and observer_config["heterogeneous_leak_gauge"] == args.heterogeneous_leak_gauge):
            p.error("latent SSM and leak gauge must match the saved observer configuration")
        step.Neuron.conductance.clamp_unit_leak = observer_config["clamp_unit_leak"]
    u_chem_t = next((ms[k] for k in ("decoder.U_chem_unconstrained", "decoder.U_chem") if k in ms), None)
    worm_b_t = next(
        (ms[k] for k in ("guide.worm_b_loc_unconstrained", "guide.worm_b_loc", "decoder.worm_b_unconstrained", "decoder.worm_b") if k in ms),
        None,
    )
    worm_dim_ckpt = int(u_chem_t.shape[1]) if u_chem_t is not None else int(args.worm_latent_dim)
    num_worms_ckpt = int(worm_b_t.shape[0]) if worm_b_t is not None else 0
    rec = c302.RecurrentNematode(
        step,
        dt_obs=0.5,
        substeps=args.substeps,
        use_prestim_encoder=use_prestim,
        pre_vols=args.pre_vols,
        prestim_rank=16,
        variational_prestim=bool(args.direct_global_guide and use_prestim),
        prestim_oscillatory=args.prestim_oscillatory,
        per_neuron_kinetics=eff_per_neuron_kin,
        per_edge_release=args.per_edge_release,
        stim_actuator=args.stim_actuator,
        stim_tau_rise=args.stim_tau_rise,
        stim_tau_decay=args.stim_tau_decay,
        use_latent_ssm=args.latent_ssm,
        latent_ssm_dim=args.latent_ssm_dim,
        ssm_encoder=args.ssm_encoder,
        ssm_split_latent=args.ssm_split_latent,
        ssm_artifact_dim=args.ssm_artifact_dim,
        ssm_variational_traj=args.ssm_variational_traj,
        ssm_smoother=args.ssm_smoother,
        history_vols=args.history_vols,
        ssm_state_observer=bool(args.ssm_state_observer or any("decoder.latent_ssm.obs_local_fc1." in k for k in ms)),
        ssm_min_decay=float(args.ssm_min_decay),
        worm_latent_dim=worm_dim_ckpt,
        num_worms=num_worms_ckpt,
        ssm_prestim_physics=observer_config.get("ssm_prestim_physics", True),
        wide_kinetics_priors=eff_wide_kin,
        prestim_tone_bias=eff_prestim_tone,
    )
    model = vae.VAElegans(
        rec,
        rec.model.Neuron.neuronSize,
        len(rec.model.synapse.Wicks_SRC),
        len(rec.model.synapse.Gap_Junction_SRC),
        direct_global_guide=args.direct_global_guide,
    ).to(device)
    model.load_state_dict(snap["MODEL_STATE"])
    pyro.get_param_store().set_state(snap["PARAM_STORE"])
    model.eval()

    # Always score against the intact biological adjacency; a shuffled model is a
    # control, not a new connectome definition.
    intact = c302.readConnectome(
        os.path.join(REPO, "data/CElegansNeuronTables.xls"),
        use_extrasynaptic=True,
        split_extrasynaptic=True,
    )
    adjacency = intact.synapse.adjacency_matrix(intact.neuronSize)
    np_adjacency = intact.synapse.np_adjacency_matrix(intact.neuronSize)
    ma_adjacency = intact.synapse.ma_adjacency_matrix(intact.neuronSize)
    np.random.seed(args.eval_seed)
    torch.manual_seed(args.eval_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.eval_seed)
    pyro.set_rng_seed(args.eval_seed)
    metrics = evaluate_predictions(
        model,
        loader,
        device,
        guide=model.guide,
        num_samples=args.num_samples,
        pre_vols=args.pre_vols,
        adjacency=adjacency,
        np_adjacency=np_adjacency,
        ma_adjacency=ma_adjacency,
        observed_kernels=args.observed_kernels,
    )
    result = {
        "metrics": metrics,
        "checkpoint": args.checkpoint,
        "split_file": args.split_file,
        "shuffle_seed": args.shuffle_seed,
        "wide_amp_priors": bool(args.wide_amp_priors),
        "evoked_syn_priors": bool(args.evoked_syn_priors),
        "direct_global_guide": bool(args.direct_global_guide),
        "use_extrasynaptic": eff_use_extra,
        "split_extrasynaptic": eff_split_extra,
        "syn_filter": bool(args.syn_filter),
        "receptor_bipolar_priors": eff_receptor_bipolar,
        "syn_second_order": eff_syn_second_order,
        "prestim_tone_bias": eff_prestim_tone,
        "prestim_oscillatory": bool(args.prestim_oscillatory),
        "dimensionless_physiology": bool(args.dimensionless_physiology),
        "per_neuron_kinetics": eff_per_neuron_kin,
        "wide_kinetics_priors": eff_wide_kin,
        "graded_inhibition_priors": eff_graded_inh,
        "nt_class_priors": eff_nt_class,
        "latent_ssm": bool(args.latent_ssm),
        "substeps": args.substeps,
        "eval_seed": args.eval_seed,
        "num_samples": args.num_samples,
        "test_trials": len(test_idx),
    }
    if observer_config:
        result["observer_config"] = observer_config
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
