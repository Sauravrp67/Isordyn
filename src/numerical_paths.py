"""Reference-path flow geometry and fixed-width local-error diagnostics."""


import time
from pathlib import Path

import numpy as np
import torch
from policy import grid_nodes, integrate, predict_custom
from common import case_id, save_arrays, write_json
from setup_assets import load_observation
from collection import case_noise, numpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def reconstruct_path(velocity, initial):
    """Reuse first stages at actual reference states, never RK4 endpoint stages."""
    stages = []
    endpoint = integrate(
        velocity, initial, 1024, "rk4", nodes=grid_nodes(1024, "rk4"), trace=stages.append
    )
    stages = [stage for stage in stages if stage["stage"] == 0]
    states = [stage["state"] for stage in stages]
    velocities = [-stage["velocity"] for stage in stages]  # u(s)=-v(t), s=1-t
    times = [float(stage["time"][0]) for stage in stages]
    if len(states) != 256 or times != grid_nodes(1024, "rk4")[:-1]:
        raise ValueError("Unexpected RK4 path times")
    return endpoint, torch.stack(states + [endpoint.clone()]), torch.stack(velocities)


def diagnostics(states, velocities):
    """RMS over 50 x 7; differences formed in FP64 from recorded FP32 path."""
    x = np.asarray(states, dtype=np.float64)
    u = np.asarray(velocities, dtype=np.float64)
    if x.shape != (257, 1, 50, 32) or u.shape != (256, 1, 50, 32):
        raise ValueError(
            "Expected full 32-channel internal path and first-stage velocities"
        )
    if not np.isfinite(x).all() or not np.isfinite(u).all():
        raise ValueError("Nonfinite path")
    x = x[:, 0, :, :7]
    u = u[:, 0, :, :7]
    rms = lambda value: np.sqrt(np.mean(value**2, axis=(1, 2)))
    s = np.arange(249, dtype=np.float64) / 256
    return dict(
        progress=s,
        variation=rms(u[1:250] - u[:249]) * 256,
        local_defect=rms(x[8:257] - x[:249] - u[:249] / 32),
    )


class ReferencePathSolver:
    def __init__(self):
        self.path = None

    def __call__(self, velocity, initial):
        endpoint, states, velocities = reconstruct_path(velocity, initial)
        self.path = states, velocities
        return endpoint





def collect_flow_case(adapter, cfg, case, directory):
    source = Path(cfg["parent_run"]) / "cases" / case_id(case)
    if case_id(case) not in cfg["parent_case_ids"]:
        raise ValueError("Case was not selected from the bound parent run")
    observation, _ = load_observation(case["observation"])
    if observation["task"] != case["task_language"]:
        raise ValueError("Language mismatch")
    noise, noise_record = case_noise(adapter, cfg, case)
    with np.load(source / "predictions.npz", allow_pickle=False) as raw:
        np.testing.assert_array_equal(numpy(noise), raw["noise"])
        names = ["noise", "rk4_1024_latent", "rk4_1024_normalized", "rk4_1024_actions"]
        names += [p["name"] + "_normalized" for p in cfg["policies"]]
        parent = {n: raw[n].copy() for n in names}
    save_arrays(directory / "parent_outputs.npz", **parent)
    solve = ReferencePathSolver()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    a, z, endpoint, nfe = predict_custom(adapter, observation, noise, solve)
    torch.cuda.synchronize()
    solve_seconds = time.perf_counter() - begin
    if nfe != 1024:
        raise ValueError("Unexpected reference NFE")
    for name, value in [("latent", endpoint), ("normalized", z), ("actions", a)]:
        np.testing.assert_array_equal(
            numpy(value),
            parent["rk4_1024_" + name],
            err_msg="Reconstructed endpoint differs from Numerical fidelity",
        )
    states, velocities = map(numpy, solve.path)
    np.testing.assert_array_equal(states[0], parent["noise"])
    np.testing.assert_array_equal(states[-1, :, :, :7], numpy(z))
    values = diagnostics(states, velocities)
    save_arrays(
        directory / "trajectory.npz",
        states=states,
        velocities=velocities,
        progress_nodes=np.arange(257) / 256,
        **values,
    )
    write_json(
        directory / "record.json",
        dict(
            case=case,
            noise=noise_record,
            nfe=nfe,
            reference_endpoint_exact=True,
            parent_identity=cfg["parent_identity"],
            parent_case_id=case_id(case),
            solve_seconds=solve_seconds,
            interpretation="Diagnostics of the RK4-1024 approximate path; this is a numerical comparator, not ground truth",
        ),
    )
    print(
        f"  Flow-geometry case {case['suite']}/{case['task']}: 1024 NFE, endpoint exact, {solve_seconds:.2f}s solve",
        flush=True,
    )


def bootstrap_profiles(profiles, suites, seed=20261105, draws=2000):
    """Resample tasks within each suite, using identical draws for all metrics/time."""
    suites = np.asarray(suites)
    rng = np.random.default_rng(seed)
    indices = [np.flatnonzero(suites == s) for s in sorted(set(suites))]
    weights = np.zeros((draws, len(suites)))
    for group in indices:
        sampled = rng.choice(group, size=(draws, len(group)), replace=True)
        for i in range(draws):
            weights[i] += (
                np.bincount(sampled[i], minlength=len(suites))
                / len(group)
                / len(indices)
            )
    estimates = weights @ profiles
    mean = np.mean([np.mean(profiles[g], axis=0) for g in indices], axis=0)
    return mean, *np.quantile(estimates, [0.025, 0.975], axis=0)


def analyze_flow(path, cfg, cases):
    rows = []
    profiles = []
    suites = []
    contrasts = []
    endpoint_rows = []
    for directory, record in cases:
        if (
            record["nfe"] != 1024
            or not record["reference_endpoint_exact"]
            or record["parent_identity"] != cfg["parent_identity"]
        ):
            raise ValueError("Invalid path reconstruction record")
        c = record["case"]
        key = directory.name
        if record.get("parent_case_id") != key:
            raise ValueError("Parent case does not match the enrolled case")
        with (
            np.load(directory / "trajectory.npz", allow_pickle=False) as raw,
            np.load(directory / "parent_outputs.npz", allow_pickle=False) as parent,
        ):
            np.testing.assert_array_equal(raw["progress_nodes"], np.arange(257) / 256)
            np.testing.assert_array_equal(raw["states"][0], parent["noise"])
            np.testing.assert_array_equal(raw["states"][-1], parent["rk4_1024_latent"])
            np.testing.assert_array_equal(
                raw["states"][-1, :, :, :7], parent["rk4_1024_normalized"]
            )
            values = diagnostics(raw["states"], raw["velocities"])
            for name, value in values.items():
                np.testing.assert_array_equal(value, raw[name])
            for p in cfg["policies"]:
                delta = parent[p["name"] + "_normalized"].astype(float) - parent[
                    "rk4_1024_normalized"
                ].astype(float)
                endpoint_rows.append(
                    dict(
                        case=key,
                        suite=c["suite"],
                        task=c["task"],
                        policy=p["name"],
                        nfe=p["nfe"],
                        chunk_normalized_rmse=float(np.sqrt(np.mean(delta**2))),
                    )
                )
        s = values["progress"]
        profiles.append(np.stack([values["variation"], values["local_defect"]]))
        suites.append(c["suite"])
        for i, progress in enumerate(s):
            rows.append(
                dict(
                    case=key,
                    suite=c["suite"],
                    task=c["task"],
                    progress=float(progress),
                    variation=float(values["variation"][i]),
                    local_defect=float(values["local_defect"][i]),
                )
            )
        for metric in ["variation", "local_defect"]:
            early = float(values[metric][s < 0.25].mean())
            late = float(values[metric][s >= 0.75].mean())
            contrasts.append(
                dict(
                    case=key,
                    suite=c["suite"],
                    task=c["task"],
                    metric=metric,
                    early_mean=early,
                    late_mean=late,
                    late_minus_early=late - early,
                )
            )
    profiles = np.stack(profiles)
    mean, low, high = bootstrap_profiles(
        profiles.reshape(len(cases), -1), suites, cfg["seed"]
    )
    mean, low, high = [a.reshape(2, 249) for a in [mean, low, high]]
    summary_rows = []
    for k, metric in enumerate(["variation", "local_defect"]):
        for i, progress in enumerate(s):
            summary_rows.append(
                dict(
                    metric=metric,
                    progress=float(progress),
                    mean=float(mean[k, i]),
                    ci95_low=float(low[k, i]),
                    ci95_high=float(high[k, i]),
                )
            )
    contrast_summary = []
    for metric in ["variation", "local_defect"]:
        selected = [r for r in contrasts if r["metric"] == metric]
        m, l, h = bootstrap_profiles(
            np.array([[r["late_minus_early"]] for r in selected]), suites, cfg["seed"]
        )
        contrast_summary.append(
            dict(
                metric=metric,
                late_minus_early=float(m[0]),
                ci95_low=float(l[0]),
                ci95_high=float(h[0]),
                tasks_late_higher=sum(r["late_minus_early"] > 0 for r in selected),
                tasks=len(selected),
            )
        )
    schedule = []
    for p in cfg["policies"]:
        progress = 1 - np.array(p["nodes"])
        if p["nodes"] != grid_nodes(p["nfe"], p["solver"]):
            raise ValueError("Grid drift")
        for i, (a, b) in enumerate(zip(progress, progress[1:])):
            schedule.append(
                dict(
                    policy=p["name"],
                    solver=p["solver"],
                    nfe=p["nfe"],
                    interval=i,
                    progress_start=float(a),
                    progress_end=float(b),
                    width=float(b - a),
                )
            )
    endpoint_contrasts = []
    for budget in [2, 4]:
        base = {r["case"]: r for r in endpoint_rows if r["policy"] == f"euler_{budget}"}
        selected = [r for r in endpoint_rows if r["policy"] == f"power_two_{budget}"]
        delta = np.array(
            [
                [r["chunk_normalized_rmse"] - base[r["case"]]["chunk_normalized_rmse"]]
                for r in selected
            ]
        )
        m, l, h = bootstrap_profiles(delta, [r["suite"] for r in selected], cfg["seed"])
        endpoint_contrasts.append(
            dict(
                nfe=budget,
                mean_power_two_minus_euler=float(m[0]),
                ci95_low=float(l[0]),
                ci95_high=float(h[0]),
                tasks_power_two_lower=int((delta < 0).sum()),
                pairs=len(selected),
            )
        )
    return dict(
        pairs=len(cases),
        nfe=sum(r["nfe"] for _, r in cases),
        endpoint_exact_pairs=len(cases),
        region_contrasts=contrast_summary,
        endpoint_contrasts=endpoint_contrasts,
        flow_profiles=dict(progress=s, mean=mean, low=low, high=high),
        schedules=schedule,
        solve_seconds=sum(r["solve_seconds"] for _, r in cases),
        study="numerical_flow",
        interpretation="Exploratory allocation hypothesis; approximate RK4-1024 paths, no causal or robot-success claim",
        reference_gate="Original Numerical fidelity 0/40 strict reference checks passed; endpoint replay is a separate reproducibility check",
        confidence_intervals="Pointwise 95% task bootstrap within suites, 2000 whole-curve resamples; not simultaneous",
        region_definition="Early starts 0 <= s < .25; late starts .75 <= s <= 1-h; descriptive follow-up contrast frozen before collection",
    )


def plot_flow(path, summary):

    path = Path(path)
    profiles = summary["flow_profiles"]
    s, mean, low, high = [profiles[name] for name in ("progress", "mean", "low", "high")]
    schedule = summary["schedules"]
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
    fig.subplots_adjust(
        left=0.17, right=0.97, top=0.88, bottom=0.14, hspace=0.48, wspace=0.3
    )
    axes = [fig.add_subplot(gs[0, i]) for i in range(2)]
    for k, (ax, title, ylabel, color) in enumerate(
        zip(
            axes,
            ["(a) Along-path velocity variation", "(b) Local Euler defect (h = 1/32)"],
            [
                "RMS velocity change per unit progress",
                "RMS local defect (normalized actions)",
            ],
            ["#b94a64", "#168e83"],
        )
    ):
        ax.plot(s, mean[k], color=color, lw=1.8)
        ax.fill_between(s, low[k], high[k], color=color, alpha=0.18)
        ax.set(
            title=title,
            xlabel="Flow progress: noise to action",
            ylabel=ylabel,
            xlim=(0, 1),
        )
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
        ax.grid(alpha=0.2)
    ax = fig.add_subplot(gs[1, :])
    labels = []
    colors = {"euler": "#2779ad", "power_half": "#9774b7", "power_two": "#168e83"}
    for j, (budget, method, label) in enumerate(
        (b, m, l)
        for b in [2, 4]
        for m, l in [
            ("euler", "Uniform"),
            ("power_half", "Power-half"),
            ("power_two", "Power-two"),
        ]
    ):
        selected = [r for r in schedule if r["policy"] == f"{method}_{budget}"]
        labels.append(f"{label} / NFE {budget}")
        color = colors[method]
        for r in selected:
            a, b, w = [float(r[n]) for n in ["progress_start", "progress_end", "width"]]
            ax.broken_barh(
                [(a, w)],
                (j - 0.24, 0.48),
                facecolors=color,
                alpha=0.23,
                edgecolors="white",
            )
            ax.plot([a, b], [j, j], color=color, lw=1.5)
            ax.plot(a, j, "o", color=color, ms=4)
            ax.text(
                (a + b) / 2,
                j - 0.04,
                f"{w:.4f}".rstrip("0").rstrip("."),
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.plot(1, j, "o", mfc="white", mec=color, ms=5)
    ax.set(
        yticks=range(6),
        yticklabels=labels,
        xlim=(-0.01, 1.01),
        ylim=(5.6, -0.6),
        xlabel="Flow progress: noise to action; interval labels show widths",
        title="(c) Exact timestep allocation from the implementation",
    )
    ax.grid(axis="x", alpha=0.15)
    fig.suptitle("Flow Dynamics and Integration Difficulty in SmolVLA", fontsize=16)
    fig.text(
        0.09,
        0.035,
        "40 matched observation–noise pairs, one per task. Shading: pointwise 95% task-bootstrap intervals.\nPanels (a–b) use the same approximate RK4-1024 path; starts stop at 1 − h. Panel (c): filled = evaluation, open = terminal.",
        fontsize=9,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(path / f"flow_dynamics.{ext}", dpi=180)
    plt.close(fig)














