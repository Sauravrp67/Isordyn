"""Matched-input action-component and execution diagnostics."""

from pathlib import Path
import numpy as np
from common import (
    SUITES, interval, noise_key, task_bootstrap_indices as bootstrap_indices,
    verified_cases, write_csv, configuration_for_run,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = ("midpoint_2", "heun_2", "midpoint_4", "heun_4")

def paired_metrics(midpoint, heun):
    m, h = [np.asarray(a, dtype=np.float64) for a in (midpoint, heun)]
    if (
        m.shape != h.shape
        or m.ndim != 2
        or m.shape[1] != 7
        or len(m) < 2
        or not np.isfinite([m, h]).all()
    ):
        raise ValueError("Finite matching Hx7 chunks with H>=2 required")
    d = h - m
    ms, hs = np.sign(m[:, 6]), np.sign(h[:, 6])
    count = len(m) - 1
    mr = 100 * np.count_nonzero(np.diff(ms)) / count
    hr = 100 * np.count_nonzero(np.diff(hs)) / count
    return dict(
        arm_rmse=float(np.sqrt(np.mean(d[:, :6] ** 2))),
        translation_command_rmse=float(np.sqrt(np.mean(d[:, :3] ** 2))),
        rotation_command_rmse=float(np.sqrt(np.mean(d[:, 3:6] ** 2))),
        gripper_rmse=float(np.sqrt(np.mean(d[:, 6] ** 2))),
        gripper_mae=float(np.mean(abs(d[:, 6]))),
        gripper_sign_disagreement_percent=float(100 * np.mean(ms != hs)),
        gripper_sign_disagreement_count=int(np.count_nonzero(ms != hs)),
        midpoint_within_chunk_switch_percent=float(mr),
        heun_within_chunk_switch_percent=float(hr),
        delta_within_chunk_switch_pp=float(hr - mr),
        midpoint_within_chunk_switches=int(np.count_nonzero(np.diff(ms))),
        heun_within_chunk_switches=int(np.count_nonzero(np.diff(hs))),
        midpoint_zero_sign_commands=int(np.count_nonzero(ms == 0)),
        heun_zero_sign_commands=int(np.count_nonzero(hs == 0)),
        commands=len(m),
        adjacent_commands=count,
        **{
            f"dimension{j}_rmse": float(np.sqrt(np.mean(d[:, j] ** 2)))
            for j in range(7)
        },
    )

def execution_switches(actions, ticks):
    a = np.asarray(actions)
    ticks = np.asarray(ticks)
    if (
        a.ndim != 2
        or a.shape[1] != 7
        or len(a) < 1
        or not np.isfinite(a).all()
        or ticks.ndim != 1
        or len(ticks) < 1
        or not np.issubdtype(ticks.dtype, np.integer)
        or ticks[0] != 0
        or (np.diff(ticks) <= 0).any()
        or ticks[-1] >= len(a)
    ):
        raise ValueError("Invalid actions or policy-request ticks")
    switches = np.diff(np.sign(a[:, 6])) != 0
    boundary = np.zeros(len(a) - 1, dtype=bool)
    boundary[ticks[1:] - 1] = True
    result = {}
    for label, mask in [
        ("within_executed_prefix", ~boundary),
        ("across_chunk_boundary", boundary),
        ("all", np.ones(len(a) - 1, dtype=bool)),
    ]:
        num = int(np.count_nonzero(switches & mask))
        den = int(mask.sum())
        result[label + "_switches"] = num
        result[label + "_transitions"] = den
        result[label + "_percent"] = 100 * num / den if den else None
    assert (
        result["within_executed_prefix_switches"]
        + result["across_chunk_boundary_switches"]
        == result["all_switches"]
    )
    assert (
        result["within_executed_prefix_transitions"]
        + result["across_chunk_boundary_transitions"]
        == len(a) - 1
    )
    return result

def matched_rows(rows, source, case, budget, m, h, mz, hz):
    for horizon in (5, 50):
        for boundary, x, y in [("postprocessed", m, h), ("normalized", mz, hz)]:
            rows.append(
                dict(
                    source=source,
                    case=case["id"],
                    suite=case["suite"],
                    task=case["task"],
                    initialization=case["initialization"],
                    nfe=budget,
                    horizon=horizon,
                    boundary=boundary,
                    **paired_metrics(x[:horizon], y[:horizon]),
                )
            )

def summarize_matched(rows, repeats=10000):
    metrics = [
        "arm_rmse",
        "translation_command_rmse",
        "rotation_command_rmse",
        "gripper_rmse",
        "gripper_mae",
        "gripper_sign_disagreement_percent",
        "midpoint_within_chunk_switch_percent",
        "heun_within_chunk_switch_percent",
        "delta_within_chunk_switch_pp",
    ] + [f"dimension{j}_rmse" for j in range(7)]
    keys = [(s, t) for s in SUITES for t in range(10)]
    draws = bootstrap_indices([(s, t, 0) for s, t in keys], repeats, 6301)
    summary = []
    for source in sorted({r["source"] for r in rows}):
        expected = 6 if source == "offline_demonstrations" else 2
        for b in (2, 4):
            for h in (5, 50):
                for boundary in ("postprocessed", "normalized"):
                    rr = [
                        r
                        for r in rows
                        if (r["source"], r["nfe"], r["horizon"], r["boundary"])
                        == (source, b, h, boundary)
                    ]
                    if len(rr) != 40 * expected:
                        raise ValueError("Incomplete matched cohort")
                    taskmeans = []
                    for key in keys:
                        task = [r for r in rr if (r["suite"], r["task"]) == key]
                        if len(task) != expected:
                            raise ValueError("Unequal task representation")
                        taskmeans.append(
                            [np.mean([r[k] for r in task]) for k in metrics]
                        )
                    x = np.array(taskmeans)
                    boot = x[draws].mean(axis=1)
                    for j, k in enumerate(metrics):
                        lo, hi = interval(boot[:, j])
                        summary.append(
                            dict(
                                source=source,
                                nfe=b,
                                horizon=h,
                                boundary=boundary,
                                metric=k,
                                mean=float(x[:, j].mean()),
                                ci95_low=lo,
                                ci95_high=hi,
                                pairs=len(rr),
                                tasks=40,
                                interval_degenerate=bool(lo == hi),
                            )
                        )
    return summary

def summarize_execution(rows, repeats=10000):
    keys = [(s, t, i) for s in SUITES for t in range(10) for i in (0, 1)]
    draws = bootstrap_indices(keys, repeats, 6302)
    table = []
    contrasts = []
    stats = {}
    for name in NAMES:
        lookup = {
            (r["suite"], r["task"], r["initialization"]): r
            for r in rows
            if r["policy"] == name
        }
        if set(lookup) != set(keys):
            raise ValueError("Incomplete executed cohort")
        for kind in ("within_executed_prefix", "across_chunk_boundary", "all"):
            num = np.array([lookup[k][kind + "_switches"] for k in keys])
            den = np.array([lookup[k][kind + "_transitions"] for k in keys])
            if not den.sum() or (den[draws].sum(axis=1) == 0).any():
                raise ValueError("Undefined pooled switch rate")
            point = 100 * num.sum() / den.sum()
            boot = 100 * num[draws].sum(axis=1) / den[draws].sum(axis=1)
            lo, hi = interval(boot)
            ep = np.divide(100 * num, den, out=np.full(80, np.nan), where=den > 0)
            table.append(
                dict(
                    policy=name,
                    nfe=int(name.rsplit("_", 1)[1]),
                    transition_type=kind,
                    switches=int(num.sum()),
                    transitions=int(den.sum()),
                    percent=float(point),
                    ci95_low=lo,
                    ci95_high=hi,
                    episode_mean_percent=float(np.nanmean(ep)),
                    episode_median_percent=float(np.nanmedian(ep)),
                    eligible_episodes=int(np.isfinite(ep).sum()),
                    episodes=80,
                )
            )
            stats[name, kind] = (point, boot)
    for b in (2, 4):
        for kind in ("within_executed_prefix", "across_chunk_boundary", "all"):
            m, mb = stats[f"midpoint_{b}", kind]
            h, hb = stats[f"heun_{b}", kind]
            lo, hi = interval(hb - mb)
            contrasts.append(
                dict(
                    nfe=b,
                    transition_type=kind,
                    heun_minus_midpoint_pp=float(h - m),
                    ci95_low=lo,
                    ci95_high=hi,
                )
            )
    return table, contrasts

def paper_table(summary):
    table = []
    for source in ("offline_demonstrations", "robot_initial_states"):
        pairs = 240 if source == "offline_demonstrations" else 80
        for horizon in (50, 5):
            values = {}
            for metric in (
                "arm_rmse",
                "gripper_rmse",
                "gripper_sign_disagreement_percent",
                "midpoint_within_chunk_switch_percent",
                "heun_within_chunk_switch_percent",
            ):
                row = next(
                    r for r in summary
                    if (r["source"], r["nfe"], r["horizon"], r["boundary"], r["metric"])
                    == (source, 2, horizon, "postprocessed", metric)
                )
                values[metric] = row["mean"]
            table.append(
                dict(
                    source=source,
                    horizon=horizon,
                    nfe=2,
                    matched_pairs=pairs,
                    **values,
                )
            )
    return table

def generate(offline_run, closed_loop_run, output=None, figures=True):
    offline_run = Path(offline_run)
    closed_loop_run = Path(closed_loop_run)
    output = Path(output) if output else offline_run / "component_diagnostics_v1"
    output.mkdir(parents=True, exist_ok=True)
    offline_cfg = configuration_for_run(offline_run)
    closed_loop_cfg = configuration_for_run(closed_loop_run)
    if (
        offline_cfg["study"] != "rk2_offline"
        or closed_loop_cfg.get("study") != "closed_loop_success"
        or closed_loop_cfg["phase"] != "full"
    ):
        raise ValueError(
            "Require completed RK2 sweep offline and Closed-loop evaluation full runs"
        )
    offline = verified_cases(offline_run, offline_cfg)
    control = verified_cases(closed_loop_run, closed_loop_cfg)
    control = [(d, r) for d, r in control if r["case"]["policy"] in NAMES]
    if len(offline) != 240 or len(control) != 320:
        raise ValueError("Unexpected source sizes")
    rows = []
    executed = []
    first = {}
    gates = 0
    for d, r in offline:
        case = r["case"]
        key, seed = noise_key(
            offline_cfg["seed"],
            case["suite"],
            case["task"],
            case["initialization"],
            case["replicate"],
            case.get("call", 0),
        )
        if r["noise"] != dict(key=key, seed=seed) or r["endpoint_parity_checks"] != 4:
            raise ValueError("Offline matched-input gate failed")
        with np.load(d / "predictions.npz", allow_pickle=False) as raw:
            for b in (2, 4):
                m, h = f"midpoint_{b}", f"heun_{b}"
                # Both solvers start from the stored identical latent/noise, at the same time.
                np.testing.assert_array_equal(raw[m + "_stage0_state"], raw["noise"])
                np.testing.assert_array_equal(raw[h + "_stage0_state"], raw["noise"])
                np.testing.assert_array_equal(
                    raw[m + "_stage0_velocity"], raw[h + "_stage0_velocity"]
                )
                matched_rows(
                    rows,
                    "offline_demonstrations",
                    dict(case, id=d.name),
                    b,
                    raw[m + "_actions"][0],
                    raw[h + "_actions"][0],
                    raw[m + "_normalized"][0],
                    raw[h + "_normalized"][0],
                )
                gates += 1
    print(
        "Verified 240 matched offline inputs and 480 equal first-stage/noise comparisons; no inference",
        flush=True,
    )
    for idx, (d, r) in enumerate(control, 1):
        c = r["case"]
        name = c["policy"]
        calls = r["calls"]
        n = r["actions"]
        if r["execution_horizon"] != 5 or len(calls) != (n + 4) // 5:
            raise ValueError("Execution horizon/workload mismatch")
        with np.load(d / "trajectory.npz", allow_pickle=False) as raw:
            a = raw["executed_actions"]
            ticks = [x["tick"] for x in calls]
            if ticks != list(range(0, n, 5)) or a.shape != (n, 7):
                raise ValueError("Execution request layout mismatch")
            for j, tick in enumerate(ticks):
                np.testing.assert_array_equal(
                    a[tick : min(tick + 5, n)],
                    raw[f"call{j}_actions"][0, : min(5, n - tick)],
                )
            executed.append(
                dict(
                    case=d.name,
                    suite=c["suite"],
                    task=c["task"],
                    initialization=c["initialization"],
                    policy=name,
                    actions=n,
                    calls=len(calls),
                    **execution_switches(a, ticks),
                )
            )
            first[c["suite"], c["task"], c["initialization"], name] = dict(
                noise=raw["call0_noise"],
                actions=raw["call0_actions"][0],
                normalized=raw["call0_normalized"][0],
                observation=calls[0]["observation_sha256"],
                key=calls[0]["noise"],
            )
        if idx % 80 == 0:
            print(
                f"Decomposed executed switches: {idx}/320 endpoint episodes", flush=True
            )
    for s in SUITES:
        for t in range(10):
            for i in (0, 1):
                for b in (2, 4):
                    m = first[s, t, i, f"midpoint_{b}"]
                    h = first[s, t, i, f"heun_{b}"]
                    if m["observation"] != h["observation"] or m["key"] != h["key"]:
                        raise ValueError("Initial observations/noise keys differ")
                    np.testing.assert_array_equal(m["noise"], h["noise"])
                    matched_rows(
                        rows,
                        "robot_initial_states",
                        dict(id=f"{s}/{t}/{i}", suite=s, task=t, initialization=i),
                        b,
                        m["actions"],
                        h["actions"],
                        m["normalized"],
                        h["normalized"],
                    )
    summary = summarize_matched(rows)
    switch_table, contrasts = summarize_execution(executed)
    write_csv(output / "action_diagnostics_table.csv", paper_table(summary))
    report = dict(
        status="complete",
        new_model_evaluations=0,
        offline_pairs=240,
        matched_initial_states=80,
        offline_equal_first_stage_checks=gates,
        initial_observation_noise_checks=160,
        executed_episodes=320,
        matched_summary=summary,
        executed_switch_summary=switch_table,
        executed_switch_contrasts=contrasts,
        definitions=dict(
            disagreement="Compare midpoint and Heun at the same action index from identical observation/noise.",
            within_generated_chunk="Compare consecutive predicted gripper signs within each 50-action chunk or first-five prefix, separately for each solver.",
            within_executed_prefix="Consecutive actually executed commands drawn from the same prediction; truncated final prefixes retain their actual length.",
            across_chunk_boundary="Last actually executed command of one prediction to first actually executed command of the next prediction.",
            signs="np.sign of postprocessed gripper commands, including zero as a distinct sign; no deadband.",
            units="Postprocessed command-space differences before controller clipping/sign mapping; not physical pose distances or forces.",
            normalized="Separate model-normalized values before checkpoint postprocessing; use postprocessed signs for control interpretation.",
        ),
        uncertainty="Exploratory pointwise 95% task bootstrap within suites (10000 draws); retain all offline frames or both initializations and both solver outcomes. No equivalence or multiplicity-adjusted claim.",
        limitation="Offline and initial-state comparisons remove visited-state differences for those inputs. Later executed traces are on-policy descriptions and remain confounded by differing states, episode lengths and termination. No causal failure attribution from switching alone.",
    )
    if figures:
        plot(output, report)
    return dict(
        status="complete",
        output=str(output),
        offline_pairs=240,
        matched_initial_states=80,
        executed_episodes=320,
        new_model_evaluations=0,
    )

def plot(output, report):

    kinds = ["within_executed_prefix", "across_chunk_boundary", "all"]
    positions = np.arange(len(kinds))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, budget in zip(axes, (2, 4)):
        for offset, method, color in [
            (-0.17, "midpoint", "#2878b5"),
            (0.17, "heun", "#d56b21"),
        ]:
            rows = [
                next(
                    row for row in report["executed_switch_summary"]
                    if row["policy"] == f"{method}_{budget}"
                    and row["transition_type"] == kind
                )
                for kind in kinds
            ]
            mean = np.array([row["percent"] for row in rows])
            low = np.array([row["ci95_low"] for row in rows])
            high = np.array([row["ci95_high"] for row in rows])
            ax.bar(
                positions + offset,
                mean,
                width=0.3,
                color=color,
                label=method.capitalize(),
                yerr=[np.maximum(0, mean - low), np.maximum(0, high - mean)],
                capsize=3,
            )
        ax.set_xticks(
            positions,
            ["Within executed\nprefix", "Across replanning\nboundary", "All executed\ntransitions"],
        )
        ax.set_title(f"NFE = {budget}")
        ax.legend()
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Executed gripper sign-switch frequency (%)")
    fig.suptitle("Executed gripper switching within and across replanning boundaries")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.text(
        0.08,
        0.015,
        "80 episodes per solver; pointwise task-bootstrap 95% intervals. Later observations differ across policies.",
        fontsize=9,
    )
    for extension in ("png", "pdf"):
        fig.savefig(output / f"executed_switch_boundaries.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)

def rounding_check(actual, expected, scale):
    # Roundoff-aware algebraic consistency check, not an ODE reference tolerance.
    error = abs(np.asarray(actual, dtype=np.float64) - expected)
    tolerance = 8 * np.finfo(np.float32).eps * np.maximum(1.0, scale)
    if np.any(error > tolerance):
        raise ValueError("Cached RK2 stage/update violates signed RK2 equation")
    return float(np.max(error)), float(np.max(error / tolerance))

