"""Solver, reference-refinement and trajectory-disagreement analysis."""

from pathlib import Path

import numpy as np
from common import rmse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def task_mean(rows, metric):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["suite"], row["task"]), []).append(float(row[metric]))
    suites = {}
    for (suite, _), values in grouped.items():
        suites.setdefault(suite, []).append(float(np.mean(values)))
    return float(np.mean([np.mean(values) for values in suites.values()]))


def task_interval(rows, metric, seed, draws=4000):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["suite"], row["task"]), []).append(float(row[metric]))
    suites = {}
    for key, values in grouped.items():
        suites.setdefault(key[0], []).append(float(np.mean(values)))
    if not suites or min(map(len, suites.values())) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    samples = np.empty(draws)
    for i in range(draws):
        suite_means = [
            np.mean(rng.choice(values, len(values), replace=True))
            for values in suites.values()
        ]
        samples[i] = np.mean(suite_means)
    return tuple(map(float, np.quantile(samples, [0.025, 0.975])))


def analyze(path, cfg, cases):
    rows, references = [], []
    for directory, record in cases:
        with np.load(directory / "predictions.npz", allow_pickle=False) as raw:
            if "demonstration_actions" in raw:
                demonstration = raw["demonstration_actions"]
            else:
                with np.load(directory / "observation.npz", allow_pickle=False) as obs:
                    demonstration = obs["demo_actions"]
            if record.get("upstream_parity"):
                for n in (2, 4):
                    np.testing.assert_array_equal(
                        raw[f"upstream_{n}_actions"], raw[f"legacy_euler_{n}_actions"]
                    )
            budgets = cfg["reference"]["rk4_nfe"]
            attempted = record["case"].get("reference_validation", True)
            if record.get("reference_validation_attempted", True) != attempted:
                raise ValueError("Reference subset differs from manifest")
            selected = budgets if attempted else budgets[-1:]
            latents = [raw[f"rk4_{n}_latent"] for n in selected]
            fine = latents[-1]
            differences = [rmse(a, b) for a, b in zip(latents, latents[1:])]
            references.append(
                dict(
                    case=directory.name,
                    rk4_budgets=selected,
                    consecutive_refinement_rmse=differences,
                    final_refinement_rmse=differences[-1] if differences else None,
                )
            )
            for policy in cfg["policies"]:
                name = policy["name"]
                actions = raw[name + "_actions"]
                normalized = raw[name + "_normalized"]
                ref_actions = raw[f"rk4_{budgets[-1]}_actions"]
                ref_normalized = raw[f"rk4_{budgets[-1]}_normalized"]
                calls = [c for c in record["calls"] if c["policy"] == name]
                repeats = cfg.get("timing_repeats", 1)
                if len(calls) != repeats or any(c["nfe"] != policy["nfe"] for c in calls):
                    raise ValueError("Missing calls or actual NFE differs from manifest")
                latency = [c["latency_ms"] for c in calls]
                if any(not np.isfinite(v) or v <= 0 for v in latency):
                    raise ValueError("Invalid prediction latency")
                expert = None
                if cfg.get("measure_expert"):
                    values = [c["expert_integration_ms"] for c in calls]
                    if any(not np.isfinite(v) or v <= 0 or v > c["latency_ms"] * 1.01
                           for v, c in zip(values, calls)):
                        raise ValueError("Invalid expert integration timing")
                    expert = float(np.mean(values))
                rows.append(
                    dict(
                        case=directory.name,
                        suite=record["case"]["suite"],
                        task=record["case"]["task"],
                        episode=record["case"]["episode"],
                        policy=name,
                        nfe=policy["nfe"],
                        latency_ms=float(np.mean(latency)),
                        timing_repeats=repeats,
                        expert_integration_ms=expert,
                        reference_validation_attempted=attempted,
                        latent_disagreement_rmse=rmse(raw[name + "_latent"], fine),
                        chunk_normalized_rmse=rmse(normalized, ref_normalized),
                        prefix_normalized_rmse=rmse(normalized[:, :5], ref_normalized[:, :5]),
                        chunk_postprocessed_rmse=rmse(actions, ref_actions),
                        prefix_postprocessed_rmse=rmse(actions[:, :5], ref_actions[:, :5]),
                        prefix_continuous_rmse=rmse(actions[:, :5, :6], ref_actions[:, :5, :6]),
                        prefix_gripper_rmse=rmse(actions[:, :5, 6], ref_actions[:, :5, 6]),
                        first_action_demonstration_rmse=rmse(actions[0, 0], demonstration[0]),
                        prefix_gripper_sign_disagreement=float(
                            np.mean((actions[:, :5, 6] > 0) != (ref_actions[:, :5, 6] > 0))
                        ),
                    )
                )
    return dict(
        rows=rows,
        references=references,
        interpretation="RK4 refinement differences describe numerical convergence; RK4-1024 is approximate, not ground truth.",
    )


def summarize(path, cfg, result, cases):
    """Write paired summary rows; RK4-1024 is a comparator, not ground truth."""
    rows = result["rows"]
    summary = []
    for policy in cfg["policies"]:
        selected = [row for row in rows if row["policy"] == policy["name"]]
        for metric in ("chunk_normalized_rmse", "latency_ms"):
            low, high = task_interval(selected, metric, cfg["seed"])
            summary.append(
                dict(
                    policy=policy["name"], solver=policy["solver"], nfe=policy["nfe"],
                    metric=metric, mean=task_mean(selected, metric),
                    ci_low=low, ci_high=high, cases=len(selected),
                    tasks=len({(r["suite"], r["task"]) for r in selected}),
                )
            )
    by_case = {(r["case"], r["policy"]): r for r in rows}
    contrasts = []
    for policy in cfg["policies"]:
        if policy["solver"] == "euler":
            continue
        baseline = f"euler_{policy['nfe']}"
        for metric in ("chunk_normalized_rmse", "latency_ms"):
            paired = []
            for row in rows:
                if row["policy"] == policy["name"]:
                    paired.append(dict(row, difference=row[metric] - by_case[row["case"], baseline][metric]))
            low, high = task_interval(paired, "difference", cfg["seed"])
            contrasts.append(
                dict(
                    baseline=baseline, solver=policy["name"], metric=metric,
                    mean_difference=task_mean(paired, "difference"),
                    ci_low=low, ci_high=high, cases=len(paired),
                )
            )
    result["numerical_fidelity"] = dict(
        reference="RK4-1024 is an approximate numerical comparator, not ground truth",
        cases=len(cases), summary=summary, paired_differences=contrasts,
        refinements=result["references"],
    )
    return result["numerical_fidelity"]


def plot(path, result):

    rows = result["numerical_fidelity"]["summary"]
    families = list(dict.fromkeys(row["solver"] for row in rows))
    colors = plt.get_cmap("tab10")
    labels = {
        "euler": "Euler", "ab2": "AB2", "midpoint": "Midpoint", "heun": "Heun",
        "power_half": "Power-half", "power_two": "Power-two", "rk4": "RK4",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    for metric, ax in zip(("chunk_normalized_rmse", "latency_ms"), axes):
        for index, family in enumerate(families):
            points = sorted(
                (row for row in rows if row["solver"] == family and row["metric"] == metric),
                key=lambda row: row["nfe"],
            )
            if not points:
                continue
            x = [row["nfe"] for row in points]
            y = [row["mean"] for row in points]
            ax.plot(x, y, marker="o", label=labels.get(family, family), color=colors(index))
            if all(row["ci_low"] is not None for row in points):
                ax.fill_between(x, [r["ci_low"] for r in points], [r["ci_high"] for r in points], color=colors(index), alpha=0.12)
        ax.set_xlabel("Action Expert evaluations (actual NFE)")
        ax.set_ylabel("Normalized RMSE vs. RK4-1024" if metric == "chunk_normalized_rmse" else "Prediction latency (ms)")
        ax.grid(alpha=0.2)
    axes[0].set_yscale("log")
    axes[0].set_title("Numerical disagreement")
    axes[1].set_title("Inference cost")
    axes[1].legend(fontsize=8, ncol=2)
    fig.savefig(Path(path) / "solver-fidelity-and-cost.png", dpi=180)
    plt.close(fig)

    trade = [
        (row["solver"], row["nfe"], row["mean"])
        for row in rows if row["metric"] == "chunk_normalized_rmse"
    ]
    latency = {(r["solver"], r["nfe"]): r["mean"] for r in rows if r["metric"] == "latency_ms"}
    points = [(name, nfe, error, latency[name, nfe]) for name, nfe, error in trade]
    frontier = {
        i for i, (_, _, error, cost) in enumerate(points)
        if not any(other_error <= error and other_cost <= cost and (other_error < error or other_cost < cost)
                   for j, (_, _, other_error, other_cost) in enumerate(points) if i != j)
    }
    fig, ax = plt.subplots(figsize=(6.8, 4.8), layout="constrained")
    for index, family in enumerate(families):
        group = [(i, point) for i, point in enumerate(points) if point[0] == family]
        if not group:
            continue
        ax.plot([p[1][3] for p in group], [p[1][2] for p in group], "o--", color=colors(index), label=labels.get(family, family))
        for i, (_, nfe, error, cost) in group:
            ax.annotate(str(nfe), (cost, error), xytext=(3, 3), textcoords="offset points", fontsize=8)
            if i in frontier:
                ax.scatter(cost, error, facecolors="none", edgecolors="black", s=90, zorder=4)
    ax.set_yscale("log")
    ax.set_xlabel("Mean prediction latency (ms)")
    ax.set_ylabel("Normalized RMSE vs. RK4-1024")
    ax.set_title("Numerical fidelity–latency trade-off")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, ncol=2)
    fig.savefig(Path(path) / "solver-fidelity-latency-tradeoff.png", dpi=180)
    plt.close(fig)


def reference_indices(progress, reference_progress):
    """Require exact time matches; never compare ordinal nodes or interpolate."""
    s = np.asarray(progress, dtype=float)
    r = np.asarray(reference_progress, dtype=float)
    if (
        s.ndim != 1
        or r.ndim != 1
        or not np.isfinite(s).all()
        or not np.isfinite(r).all()
    ):
        raise ValueError("Finite one-dimensional progress arrays required")
    if not np.all(np.diff(s) > 0) or not np.all(np.diff(r) > 0):
        raise ValueError("Progress must be strictly increasing")
    positions = np.searchsorted(r, s)
    if np.any(positions >= len(r)) or not np.array_equal(r[positions], s):
        raise ValueError(
            "Solver node missing from reference grid; interpolation is forbidden"
        )
    return positions

def disagreement(states, progress, reference, reference_progress):
    indices = reference_indices(progress, reference_progress)
    x = np.asarray(states, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if x.shape != (len(progress), 1, 50, 32) or ref.shape != (
        len(reference_progress),
        1,
        50,
        32,
    ):
        raise ValueError("Expected full internal state shapes")
    if not np.isfinite(x).all() or not np.isfinite(ref).all():
        raise ValueError("Nonfinite trajectory")
    delta = x[:, 0, :, :7] - ref[indices, 0, :, :7]
    return np.sqrt(np.mean(delta**2, axis=(1, 2)))

def analyze_trajectory(path, cfg, cases):
    profiles = {p["name"]: [] for p in cfg["policies"]}
    suites = []
    rows = []
    for directory, record in cases:
        case = record["case"]
        key = directory.name
        if (
            record["parent_identity"] != cfg["parent_identity"]
            or record["nfe"] != 12
            or record["reference_inference_nfe"] != 0
        ):
            raise ValueError("Wrong reconstruction accounting")
        if record.get("parent_case_id") != key:
            raise ValueError("Parent case does not match the enrolled case")
        suites.append(case["suite"])
        with (
            np.load(
                directory / "candidate_trajectories.npz", allow_pickle=False
            ) as raw,
            np.load(directory / "reference_trajectory.npz", allow_pickle=False) as ref,
            np.load(directory / "parent_outputs.npz", allow_pickle=False) as parent,
        ):
            np.testing.assert_array_equal(ref["progress_nodes"], np.arange(257) / 256)
            np.testing.assert_array_equal(ref["states"][0], parent["noise"])
            np.testing.assert_array_equal(ref["states"][-1], parent["rk4_1024_latent"])
            if len(record["calls"]) != 4:
                raise ValueError("Expected four candidate solves")
            for p in cfg["policies"]:
                name = p["name"]
                progress = 1 - np.array(p["nodes"])
                states = raw[name + "_states"]
                calls = [c for c in record["calls"] if c["policy"] == name]
                if (
                    len(calls) != 1
                    or calls[0]["nfe"] != p["nfe"]
                    or calls[0]["endpoint_exact"] is not True
                ):
                    raise ValueError("Invalid candidate replay record")
                np.testing.assert_array_equal(raw[name + "_progress"], progress)
                np.testing.assert_array_equal(states[0], parent["noise"])
                np.testing.assert_array_equal(
                    states[-1, :, :, :7], parent[name + "_normalized"]
                )
                values = disagreement(
                    states, progress, ref["states"], ref["progress_nodes"]
                )
                np.testing.assert_array_equal(values, raw[name + "_rmse"])
                profiles[name].append(values)
                for i, (s, v) in enumerate(zip(progress, values)):
                    rows.append(
                        dict(
                            case=key,
                            suite=case["suite"],
                            task=case["task"],
                            policy=name,
                            nfe=p["nfe"],
                            node=i,
                            progress=float(s),
                            reference_index=int(
                                reference_indices(progress, ref["progress_nodes"])[i]
                            ),
                            rmse=float(v),
                        )
                    )
    summaries = []
    contrasts = []
    paired = []
    for p in cfg["policies"]:
        name = p["name"]
        values = np.stack(profiles[name])
        m, l, h = bootstrap_profiles(values, suites, cfg["seed"])
        for i, s in enumerate(1 - np.array(p["nodes"])):
            summaries.append(
                dict(
                    policy=name,
                    solver=p["solver"],
                    nfe=p["nfe"],
                    progress=float(s),
                    mean=float(m[i]),
                    ci95_low=float(l[i]),
                    ci95_high=float(h[i]),
                )
            )
    for budget in [2, 4]:
        e, p = f"euler_{budget}", f"power_two_{budget}"
        es = 1 - np.array(next(x["nodes"] for x in cfg["policies"] if x["name"] == e))
        ps = 1 - np.array(next(x["nodes"] for x in cfg["policies"] if x["name"] == p))
        common = np.intersect1d(es, ps)
        delta = (
            np.stack(profiles[p])[:, reference_indices(common, ps)]
            - np.stack(profiles[e])[:, reference_indices(common, es)]
        )
        m, l, h = bootstrap_profiles(delta, suites, cfg["seed"])
        for j, s in enumerate(common):
            contrasts.append(
                dict(
                    nfe=budget,
                    progress=float(s),
                    mean_power_two_minus_euler=float(m[j]),
                    ci95_low=float(l[j]),
                    ci95_high=float(h[j]),
                    pairs_power_two_lower=int((delta[:, j] < 0).sum()),
                    pairs=len(cases),
                )
            )
            for i, (directory, record) in enumerate(cases):
                paired.append(
                    dict(
                        case=directory.name,
                        suite=record["case"]["suite"],
                        task=record["case"]["task"],
                        nfe=budget,
                        progress=float(s),
                        power_two_minus_euler=float(delta[i, j]),
                    )
                )
    return dict(
        study="numerical_trajectory",
        pairs=len(cases),
        candidate_nfe=sum(r["nfe"] for _, r in cases),
        reference_inference_nfe=0,
        exact_candidate_endpoint_replays=4 * len(cases),
        common_time_contrasts=contrasts,
        aggregates=summaries,
        confidence_intervals="Pointwise 95% bootstrap of whole task trajectories within suites; 2000 common paired resamples",
        interpolation="None: exact cached reference states at actual solver nodes; dashed segments are visual guides only",
        interpretation="Disagreement with approximate RK4-1024 path; no proof of error cancellation, causation, or robot success",
    )

def plot_trajectory(path, summary):

    path = Path(path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.80, bottom=0.27, wspace=0.13)
    for ax, budget, panel in zip(axes, [2, 4], ["a", "b"]):
        for method, label, color, marker in [
            ("euler", "Euler", "#2779ad", "o"),
            ("power_two", "Power-two", "#168e83", "s"),
        ]:
            rows = sorted(
                [
                    r
                    for r in summary["aggregates"]
                    if r["policy"] == f"{method}_{budget}"
                ],
                key=lambda r: r["progress"],
            )
            x = np.array([r["progress"] for r in rows])
            y = np.array([r["mean"] for r in rows])
            ax.plot(x, y, linestyle="--", lw=1, color=color, alpha=0.65)
            ax.errorbar(
                x,
                y,
                yerr=[
                    y - [r["ci95_low"] for r in rows],
                    np.array([r["ci95_high"] for r in rows]) - y,
                ],
                fmt=marker,
                ms=6,
                color=color,
                capsize=3,
                label=f"{label}-{budget}",
            )
        ax.set(
            title=f"({panel}) NFE = {budget}",
            xlabel="Flow progress: noise to action",
            xlim=(-0.025, 1.025),
            ylim=(0, None),
            xticks=[0, 0.25, 0.5, 0.75, 1],
        )
        ax.legend()
        ax.grid(alpha=0.18)
    axes[0].set_ylabel("Mean normalized trajectory RMSE vs RK4-1024")
    fig.suptitle("Evolution of Numerical Trajectory Disagreement", fontsize=16, y=0.96)
    fig.text(
        0.09,
        0.11,
        "40 matched pairs, one per task. Markers: actual integration nodes; bars: pointwise 95% task-bootstrap intervals.\nEach state uses the reference at exactly the same flow time. No interpolation is used.\nDashed segments are visual guides, not densely measured trajectories.",
        fontsize=10,
        linespacing=1.5,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(path / f"trajectory_disagreement.{ext}", dpi=180)
    plt.close(fig)
