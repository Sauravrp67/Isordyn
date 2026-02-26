"""Analyze saved experiment cases and write figures and paper tables."""

import argparse
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from common import (
    bind_dependencies,
    in_workspace,
    names,
    parent_bootstrap_indices as bootstrap_indices,
    bootstrap_summary_interval as interval,
    rank_correlation as spearman,
    verified_cases,
    write_csv,
)
from physical import (
    FIELDS,
    PHASES,
    POLICIES,
    get_states,
    metrics,
    select_requests,
    trajectory_difference,
)

from closed_loop import analyze as analyze_closed_loop, plot as plot_closed_loop
from component_analysis import (
    analyze as analyze_components,
    plot as plot_components,
)
from action_diagnostics import generate
from stage_diagnostics import generate_stage_diagnostics
from endpoint_sensitivity import analyze as analyze_endpoint, plot as plot_endpoint
from independent_validation import (
    analyze_replication,
    plot_replication,
)
from numerical_fidelity import (
    analyze_trajectory,
    analyze as analyze_fidelity,
    plot_trajectory,
    plot as plot_fidelity,
    summarize as summarize_fidelity,
)
from numerical_paths import (
    analyze_flow,
    plot_flow,
)
from rk2_sweep import analyze as analyze_rk2, plot as plot_rk2
from stage_input_intervention import (
    analyze_stage_input,
    plot_stage_input,
)

def analyze_physical(path, cfg, cases):
    rows = []
    keys = []
    profiles = {n: [] for n, _, _ in POLICIES[:-1]}
    direct = {2: [], 4: []}
    paired = []
    gate_count = 0
    parent_steps = 0
    parent_nfe = 0
    for directory, record in cases:
        case = record["case"]
        parent = record["parent"]
        parent_steps += parent["duration"]
        parent_nfe += parent["nfe"]
        with np.load(directory / "parent.npz", allow_pickle=False) as p:
            if len(p["actions"]) != parent["duration"]:
                raise ValueError("Parent duration mismatch")
            selected = select_requests(p["request_ticks"], len(p["actions"]))
            if selected != parent["selected_requests"] or len(record["states"]) != 3:
                raise ValueError("Temporal selection changed")
            for phase, index, entry in zip(PHASES, selected, record["states"]):
                if (
                    entry["phase"] != phase
                    or entry["request_index"] != index
                    or entry["tick"] != int(p["request_ticks"][index])
                ):
                    raise ValueError("Invalid temporal selection")
                label = phase.lower()
                state_id = f"{directory.name}_{label}"
                key = dict(
                    suite=case["suite"],
                    task=case["task"],
                    parent=directory.name,
                    initialization=case["initialization"],
                    phase=phase,
                    state=state_id,
                )
                keys.append(key)
                with (
                    np.load(
                        directory / f"{label}_predictions.npz", allow_pickle=False
                    ) as pred,
                    np.load(
                        directory / f"{label}_physical.npz", allow_pickle=False
                    ) as phys,
                    np.load(
                        directory / f"{label}_bank.npz", allow_pickle=False
                    ) as bank,
                ):
                    np.testing.assert_array_equal(pred["noise"], bank["noise"])
                    np.testing.assert_array_equal(
                        bank["noise"], p[f"call{index}_noise"]
                    )
                    np.testing.assert_array_equal(
                        bank["replay_actions"], p["actions"][: entry["tick"]]
                    )
                    # Parent and Euler-4 share observations, grids and noise.
                    np.testing.assert_array_equal(
                        pred["euler_4_actions"], p[f"call{index}_actions"]
                    )
                    if [(x["policy"], x["nfe"]) for x in entry["calls"]] != [
                        (n, b) for n, _, b in POLICIES
                    ]:
                        raise ValueError("Candidate NFE mismatch")
                    states = {n: get_states(phys, n) for n, _, _ in POLICIES}
                    for name, trace in states.items():
                        flags = entry["flags"][name]
                        if len(flags) != 10 or any(
                            bool(s["success"]) != f["success"]
                            for s, f in zip(trace[1:], flags)
                        ):
                            raise ValueError(
                                "Recorded success flags differ from physical states"
                            )
                    for control in ("identical_replay", "tail_control"):
                        if not trajectory_difference(
                            states["euler_4"],
                            get_states(phys, control),
                            cfg["restore_atol"],
                        )["passed"]:
                            raise ValueError("Raw restoration/control mismatch")
                        gate_count += 1
                    for name in states:
                        if not trajectory_difference(
                            [states["rk4_1024"][0]],
                            [states[name][0]],
                            cfg["restore_atol"],
                        )["passed"]:
                            raise ValueError("Unequal branch initial state")
                    if entry["tick"]:
                        original = {
                            f: p[f"step{entry['tick'] - 1}_{f}"] for f in FIELDS
                        }
                        if not trajectory_difference(
                            [original], [states["rk4_1024"][0]], cfg["restore_atol"]
                        )["passed"]:
                            raise ValueError("Bank differs from parent")
                    per = {}
                    for name, _, _ in POLICIES[:-1]:
                        for field, shape in [
                            ("actions", (1, 50, 7)),
                            ("normalized", (1, 50, 7)),
                            ("latent", (1, 50, 32)),
                        ]:
                            for method in (name, "rk4_1024"):
                                value = pred[method + "_" + field]
                                if value.shape != shape or not np.isfinite(value).all():
                                    raise ValueError("Invalid prediction artifact")
                        m, curve = metrics(
                            states[name],
                            states["rk4_1024"],
                            pred[name + "_normalized"],
                            pred["rk4_1024_normalized"],
                            pred[name + "_actions"],
                            pred["rk4_1024_actions"],
                            list(record["object_body_ids"].values()),
                        )
                        per[name] = m
                        profiles[name].append(curve)
                        rows.append(dict(**key, policy=name, **m))
                    for b in (2, 4):
                        e = per[f"euler_{b}"]
                        q = per[f"power_two_{b}"]
                        separation = 100 * np.linalg.norm(
                            np.array(
                                [s["robot_position"] for s in states[f"euler_{b}"]]
                            )
                            - np.array(
                                [s["robot_position"] for s in states[f"power_two_{b}"]]
                            ),
                            axis=1,
                        )
                        direct[b].append(separation)
                        paired.append(
                            dict(
                                **key,
                                nfe=b,
                                delta_action=e["action_rmse"] - q["action_rmse"],
                                delta_physical_cm=e["ee_mean_cm"] - q["ee_mean_cm"],
                                direct_ee_mean_cm=float(separation[1:].mean()),
                                direct_ee_step10_cm=float(separation[-1]),
                            )
                        )
    draws = bootstrap_indices(keys, cfg["bootstrap_repeats"], cfg["seed"])
    summaries = []
    curves = []
    correspondence = []
    temporal = []
    for name, _, _ in POLICIES[:-1]:
        selected = [r for r in rows if r["policy"] == name]
        for field in (
            "action_rmse",
            "ee_mean_cm",
            "ee_step10_cm",
            "object_mean_cm",
            "ee_rotation_mean_rad",
            "object_rotation_mean_rad",
            "contact_disagreement_fraction",
            "continuous_command_rmse",
            "gripper_command_rmse",
        ):
            values = np.array(
                [r[field] if r[field] is not None else np.nan for r in selected]
            )
            eligible = np.isfinite(values)
            if not eligible.all():
                # Keep missing metrics explicit in parent/task resampling.
                with np.errstate(invalid="ignore", divide="ignore"):
                    den = eligible[draws].sum(axis=1)
                    boot = np.nansum(values[draws], axis=1) / np.maximum(den, 1)
                valid = den > 0
                ci = (
                    np.quantile(boot[valid], [0.025, 0.975])
                    if valid.any()
                    else [None, None]
                )
                stats = dict(
                    value=float(np.nanmean(values)) if eligible.any() else None,
                    ci95_low=ci[0],
                    ci95_high=ci[1],
                )
            else:
                stats = interval(values, draws)
            summaries.append(
                dict(policy=name, metric=field, n_states=int(eligible.sum()), **stats)
            )
        a = np.array(profiles[name])
        boot = a[draws].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
        curves.extend(
            dict(
                policy=name,
                step=j,
                mean_cm=float(a[:, j].mean()),
                ci95_low=float(lo[j]),
                ci95_high=float(hi[j]),
            )
            for j in range(11)
        )
    for b in (2, 4):
        selected = [r for r in paired if r["nfe"] == b]
        x = np.array([r["delta_action"] for r in selected])
        y = np.array([r["delta_physical_cm"] for r in selected])
        rho = float(spearman(x, y))
        boot = spearman(x[draws], y[draws])
        valid = np.isfinite(boot)
        ci = np.quantile(boot[valid], [0.025, 0.975]) if valid.any() else [None, None]
        entry = dict(
            nfe=b,
            n_states=len(x),
            spearman=rho if np.isfinite(rho) else None,
            ci95_low=ci[0],
            ci95_high=ci[1],
            valid_bootstrap_correlations=int(valid.sum()),
            delta_action=interval(x, draws),
            delta_physical_cm=interval(y, draws),
            quadrants={},
        )
        for label, mask in [
            ("both_power_two", (x > 0) & (y > 0)),
            ("numerical_only", (x > 0) & (y < 0)),
            ("physical_only", (x < 0) & (y > 0)),
            ("both_euler", (x < 0) & (y < 0)),
            ("on_axis", (x == 0) | (y == 0)),
        ]:
            entry["quadrants"][label] = dict(
                count=int(mask.sum()), **interval(mask.astype(float), draws)
            )
        correspondence.append(entry)
        for phase in PHASES:
            indices = np.array([i for i, k in enumerate(keys) if k["phase"] == phase])
            # Each bootstrap draw contains one observation per temporal category per sampled parent.
            phase_draws = draws[
                np.array([[keys[i]["phase"] == phase for i in row] for row in draws])
            ].reshape(len(draws), -1)
            for metric, values in [
                ("delta_physical_cm", y),
                (
                    "direct_ee_mean_cm",
                    np.array([r["direct_ee_mean_cm"] for r in selected]),
                ),
            ]:
                boot = np.median(values[phase_draws], axis=1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                temporal.append(
                    dict(
                        nfe=b,
                        phase=phase,
                        metric=metric,
                        n_states=len(indices),
                        median=float(np.median(values[indices])),
                        ci95_low=float(lo),
                        ci95_high=float(hi),
                    )
                )
    table = []
    for name, _, _ in POLICIES[:-1]:
        r = dict(policy=name)
        for field in ("action_rmse", "ee_mean_cm", "ee_step10_cm", "object_mean_cm"):
            item = next(
                s for s in summaries if s["policy"] == name and s["metric"] == field
            )
            for k in ("value", "ci95_low", "ci95_high", "n_states"):
                r[field + "_" + k] = item[k]
        table.append(r)
    write_csv(path / "physical_branching_table.csv", table)
    return dict(
        study="physical_branching",
        phase=cfg["phase"],
        states=len(keys),
        parents=len(cases),
        tasks=len({(k["suite"], k["task"]) for k in keys}),
        raw_control_gates_passed=gate_count,
        branch_expert_evaluations=len(keys) * 1036,
        parent_expert_evaluations=parent_nfe,
        parent_control_steps=parent_steps,
        branch_control_steps=len(keys) * 50,
        check_control_steps=len(keys) * 20,
        summary=summaries,
        curves=curves,
        correspondence=correspondence,
        paired_advantages=paired,
        temporal=temporal,
        table=table,
        uncertainty=(
            "Exploratory pointwise 95% hierarchical bootstrap: tasks within suites, "
            "parents within sampled tasks; temporal triples and solver pairs retained. "
            "Not simultaneous or multiplicity-adjusted; excludes numerical-reference uncertainty."
        ),
        interpretation=(
            "Physical fidelity relative to approximate RK4-1024, not task success "
            "or verified exact ODE accuracy. Temporal labels are not manipulation phases."
        ),
    )


def plot_physical(path, summary):

    outputs = []

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained", sharey=True)
    for ax, b in zip(axes, (2, 4)):
        for name, color, marker in [
            (f"euler_{b}", "#2878b5", "o"),
            (f"power_two_{b}", "#a55a42", "s"),
        ]:
            data = [r for r in summary["curves"] if r["policy"] == name]
            ax.plot(
                [r["step"] for r in data],
                [r["mean_cm"] for r in data],
                marker=marker,
                color=color,
                label=name.replace("_", " ").title(),
            )
            ax.fill_between(
                [r["step"] for r in data],
                [r["ci95_low"] for r in data],
                [r["ci95_high"] for r in data],
                color=color,
                alpha=0.17,
            )
        ax.set(
            title=f"NFE = {b}", xlabel="Physical execution step", xticks=range(0, 11, 2)
        )
        ax.grid(alpha=0.2)
        ax.legend()
    axes[0].set_ylabel("End-effector deviation from RK4-1024 (cm)")
    fig.suptitle("Physical Trajectory Divergence")
    outputs.extend(save_figure(path, fig, "physical_trajectory_divergence", plt))
    return outputs


ANALYSIS = {
    "independent_validation": (analyze_replication, plot_replication),
    "endpoint_control": (analyze_stage_input, plot_stage_input),
    "endpoint_sensitivity": (analyze_endpoint, plot_endpoint),
    "component_factorial": (analyze_components, plot_components),
    "rk2_offline": (analyze_rk2, plot_rk2),
    "rk2_control": (analyze_rk2, plot_rk2),
    "closed_loop_success": (analyze_closed_loop, plot_closed_loop),
    "physical_branching": (analyze_physical, plot_physical),
    "numerical_reference": (analyze_fidelity, plot_fidelity),
    "numerical_trajectory": (analyze_trajectory, plot_trajectory),
    "numerical_flow": (analyze_flow, plot_flow),
}


def analyze_run(path, cfg):
    cases = verified_cases(path, cfg)
    result = ANALYSIS[cfg["study"]][0](path, cfg, cases)
    result.update(
        study=cfg["study"],
        evidence_status=cfg["evidence_status"],
        verified_cases=len(cases),
    )
    if "contrasts" in cfg:
        result["contrasts"] = cfg["contrasts"]
    if cfg["study"] == "numerical_reference":
        summarize_fidelity(path, cfg, result, cases)
    return result


def plot_run(path, summary):
    return ANALYSIS[summary["study"]][1](path, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs", type=Path, help="Path to an experiment's cases directory")
    source.add_argument(
        "--diagnostic",
        choices=("rk2-action-diagnostics",),
        help="Rebuild a derived diagnostic from completed named experiments",
    )
    parser.add_argument(
        "--scope",
        choices=("paper", "check"),
        default="paper",
        help="Analyze the full frozen case set or its fixed implementation sample",
    )
    parser.add_argument("--workspace", type=Path, default=Path("temp"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.diagnostic:
        output = (args.output or args.workspace / args.diagnostic).resolve()
        with in_workspace(args.workspace):
            offline_run = Path("rk2-stage-placement")
            closed_loop_run = Path("closed-loop-solvers")
            generate_stage_diagnostics(offline_run, output)
            generate(
                offline_run,
                closed_loop_run,
                output,
            )
        print(f"Saved diagnostic files to {output}")
        return
    cases_path = args.runs.resolve()
    experiment = cases_path.parent.name
    if experiment not in names():
        parser.error(f"Could not match run folder to an experiment: {cases_path.parent}")
    with in_workspace(cases_path.parent.parent):
        cfg = bind_dependencies(experiment, args.scope, Path.cwd())
        summary = analyze_run(Path(experiment), cfg)
        plot_run(Path(experiment), summary)
    print(f"Analyzed {summary['verified_cases']} cases in {cases_path.parent}")


if __name__ == "__main__":
    main()
