"""Matched-input RK2 stage diagnostics."""

from pathlib import Path
import numpy as np

from common import (
    SUITES,
    configuration_for_run,
    interval,
    noise_key,
    save_figure,
    task_bootstrap_indices as bootstrap_indices,
    verified_cases,
)
from action_diagnostics import paired_metrics, rounding_check
from rk2_sweep import ALPHAS, policies
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def cosine(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.shape != b.shape or not np.isfinite([a, b]).all():
        raise ValueError("Invalid velocity vectors")
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return (
        float(np.clip(np.dot(a, b) / denominator, -1, 1)) if denominator > 0 else None
    )

def rms(a):
    return float(np.sqrt(np.mean(np.asarray(a, dtype=np.float64) ** 2)))

def stage_metrics(k1, k2, horizon):
    a, b = [np.asarray(v, dtype=np.float64)[0, :horizon] for v in (k1, k2)]
    if a.shape != (horizon, 32) or b.shape != a.shape:
        raise ValueError("Expected Hx32 internal velocity")
    return {
        "cosine_action7": cosine(a[:, :7], b[:, :7]),
        "k2_gripper_rms": rms(b[:, 6]),
    }

def verify_trace(raw, p, call):
    name = p["name"]
    n = p["nfe"]
    alpha = p["alpha"]
    checks = []
    if call["nfe"] != n:
        raise ValueError("Actual NFE mismatch")
    for field in ("noise", name + "_latent", name + "_normalized", name + "_actions"):
        if not np.isfinite(raw[field]).all():
            raise ValueError("Nonfinite trace/endpoint")
    if raw["noise"].shape != (1, 50, 32) or raw[name + "_latent"].shape != (1, 50, 32):
        raise ValueError("Latent shape mismatch")
    for field in ("normalized", "actions"):
        if raw[name + "_" + field].shape != (1, 50, 7):
            raise ValueError("Action shape mismatch")
    np.testing.assert_array_equal(raw[name + "_stage0_state"], raw["noise"])
    times = []
    for i, (t, u) in enumerate(zip(p["nodes"], p["nodes"][1:])):
        h = u - t
        x, k1, y, k2 = [
            raw[f"{name}_stage{j}_{field}"]
            for j, field in [
                (2 * i, "state"),
                (2 * i, "velocity"),
                (2 * i + 1, "state"),
                (2 * i + 1, "velocity"),
            ]
        ]
        if any(
            v.shape != (1, 50, 32) or v.dtype != np.float32 or not np.isfinite(v).all()
            for v in (x, k1, y, k2)
        ):
            raise ValueError("Invalid stage array")
        expected_times = np.asarray([t, t + alpha * h], dtype=np.float32)
        actual_times = np.array(
            [raw[f"{name}_stage{2 * i + j}_time"][0] for j in (0, 1)], dtype=np.float32
        )
        np.testing.assert_array_equal(actual_times, expected_times)
        times.extend(actual_times.tolist())
        a, b = x.astype(float), k1.astype(float)
        c = k2.astype(float)
        predictor = a + alpha * h * b
        e1, q1 = rounding_check(y, predictor, abs(a) + abs(alpha * h * b))
        term1 = h * (1 - 1 / (2 * alpha)) * b
        term2 = h / (2 * alpha) * c
        target = (
            raw[f"{name}_stage{2 * i + 2}_state"]
            if i + 1 < n // 2
            else raw[name + "_latent"]
        )
        e2, q2 = rounding_check(
            target, a + term1 + term2, abs(a) + abs(term1) + abs(term2)
        )
        checks.append(
            dict(
                interval=i + 1,
                t_start=t,
                t_end=u,
                t_stage2=float(expected_times[1]),
                predictor_max_abs_residual=e1,
                update_max_abs_residual=e2,
                max_roundoff_bound_ratio=max(q1, q2),
            )
        )
    np.testing.assert_array_equal(
        np.asarray(call["stage_times"], np.float32), np.asarray(times, np.float32)
    )
    np.testing.assert_array_equal(
        raw[name + "_normalized"], raw[name + "_latent"][:, :, :7]
    )
    return checks

def summarize_stage_diagnostics(rows, group_fields, metrics, repeats=10000):
    """Equal-task means; resample tasks within suites, carrying all six inputs together."""
    keys = [(s, t) for s in SUITES for t in range(10)]
    draws = bootstrap_indices([(s, t, 0) for s, t in keys], repeats, 6303)
    weights = np.stack([np.bincount(d, minlength=40) for d in draws]) / 40
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[f] for f in group_fields), []).append(row)
    summaries = []
    for group, rr in sorted(groups.items()):
        if len(rr) != 240 or len({r["case"] for r in rr}) != 240:
            raise ValueError("Expected exactly 240 unique inputs per group")
        task_rows = [[r for r in rr if (r["suite"], r["task"]) == key] for key in keys]
        if any(len(r) != 6 for r in task_rows):
            raise ValueError("Expected six inputs per task")
        for metric in metrics:
            tasks = []
            valid = 0
            for tr in task_rows:
                values = [r[metric] for r in tr if r[metric] is not None]
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite diagnostic")
                valid += len(values)
                tasks.append(np.mean(values) if values else np.nan)
            x = np.asarray(tasks)
            mask = np.isfinite(x)
            den = weights @ mask.astype(float)
            if mask.any():
                samples = np.divide(
                    weights @ np.nan_to_num(x),
                    den,
                    out=np.full(repeats, np.nan),
                    where=den > 0,
                )
                eligible = samples[np.isfinite(samples)]
                lo, hi = (
                    np.percentile(eligible, [2.5, 97.5])
                    if len(eligible)
                    else (None, None)
                )
                mean = float(x[mask].mean())
                lo = float(lo) if lo is not None else None
                hi = float(hi) if hi is not None else None
            else:
                mean = lo = hi = None
                eligible = []
            summaries.append(
                dict(
                    zip(group_fields, group),
                    metric=metric,
                    mean=mean,
                    ci95_low=lo,
                    ci95_high=hi,
                    inputs=240,
                    eligible_inputs=valid,
                    eligible_tasks=int(mask.sum()),
                    valid_bootstrap_draws=len(eligible),
                    interval_degenerate=bool(lo == hi) if lo is not None else None,
                )
            )
    return summaries

def generate_stage_diagnostics(run, output=None, figures=True):
    run = Path(run)
    out = Path(output) if output else run / "stage_diagnostics_v1"
    out.mkdir(parents=True, exist_ok=True)
    cfg = configuration_for_run(run)
    if cfg.get("study") != "rk2_offline" or cfg["policies"] != policies():
        raise ValueError("Expected complete two-budget RK2 offline run")
    cases = verified_cases(run, cfg)
    if len(cases) != 240:
        raise ValueError("Expected 240 matched input pairs")
    action_rows = []
    stage_rows = []
    trace_checks = []
    shared = 0
    for idx, (d, r) in enumerate(cases, 1):
        c = r["case"]
        key, seed = noise_key(
            cfg["seed"],
            c["suite"],
            c["task"],
            c["initialization"],
            c["replicate"],
            c.get("call", 0),
        )
        if r["noise"] != dict(key=key, seed=seed):
            raise ValueError("Observation/noise provenance mismatch")
        calls = {v["policy"]: v for v in r["calls"]}
        if set(calls) != {p["name"] for p in policies()} or len(r["calls"]) != 12:
            raise ValueError("Missing/duplicate configuration")
        base = dict(
            case=d.name,
            suite=c["suite"],
            task=c["task"],
            episode=c["episode"],
            frame=c["frame"],
        )
        with np.load(d / "predictions.npz", allow_pickle=False) as raw:
            for p in policies():
                name = p["name"]
                b = p["nfe"]
                alpha = p["alpha"]
                checks = verify_trace(raw, p, calls[name])
                np.testing.assert_array_equal(
                    raw[name + "_stage0_velocity"], raw["midpoint_2_stage0_velocity"]
                )
                shared += 1
                for check in checks:
                    trace_checks.append(
                        dict(**base, policy=name, nfe=b, alpha=alpha, **check)
                    )
                # Figure uses the five actions executed by the controller.
                for horizon in (5,):
                    for boundary, field in [
                        ("postprocessed", "actions"),
                        ("normalized", "normalized"),
                    ]:
                        values = paired_metrics(
                            raw[f"midpoint_{b}_{field}"][0, :horizon],
                            raw[f"{name}_{field}"][0, :horizon],
                        )
                        values = {
                            k.replace("heun_", "candidate_"): v
                            for k, v in values.items()
                        }
                        action_rows.append(
                            dict(
                                **base,
                                policy=name,
                                nfe=b,
                                alpha=alpha,
                                horizon=horizon,
                                boundary=boundary,
                                **values,
                            )
                        )
                    for i, (t, u) in enumerate(zip(p["nodes"], p["nodes"][1:])):
                        k1 = raw[f"{name}_stage{2 * i}_velocity"]
                        k2 = raw[f"{name}_stage{2 * i + 1}_velocity"]
                        stage_rows.append(
                            dict(
                                **base,
                                policy=name,
                                nfe=b,
                                alpha=alpha,
                                horizon=horizon,
                                interval=i + 1,
                                t_start=t,
                                t_end=u,
                                t_stage2=float(raw[f"{name}_stage{2 * i + 1}_time"][0]),
                                **stage_metrics(k1, k2, horizon),
                            )
                        )
            # Both query exactly x0 - 0.5*k1 at t=0.5, despite different global budgets.
            for field in ("state", "time", "velocity"):
                np.testing.assert_array_equal(
                    raw["midpoint_2_stage1_" + field], raw["heun_4_stage1_" + field]
                )
        if idx % 40 == 0:
            print(
                f"Verified all alpha/stage traces and measured components: {idx}/240 pairs",
                flush=True,
            )
    action_metrics = ["arm_rmse", "gripper_sign_disagreement_percent"]
    stage_fields = ["cosine_action7", "k2_gripper_rms"]
    action_summary = summarize_stage_diagnostics(
        action_rows, ["nfe", "alpha", "horizon", "boundary"], action_metrics
    )
    stage_summary = summarize_stage_diagnostics(
        stage_rows, ["nfe", "alpha", "horizon", "interval"], stage_fields
    )
    result = dict(
        status="complete",
        pairs=240,
        configurations=12,
        configuration_input_pairs=2880,
        interval_pairs=len(trace_checks),
        shared_initial_velocity_checks=shared,
        cross_budget_identical_second_stage_checks=240,
        new_model_evaluations=0,
        max_roundoff_bound_ratio=max(
            c["max_roundoff_bound_ratio"] for c in trace_checks
        ),
        component_summary=action_summary,
        stage_summary=stage_summary,
        definitions=dict(
            primary_horizon=5,
            prefix_horizon=5,
            action_comparator="Midpoint at the same NFE; same observation and initial noise.",
            primary_cosine="Dot product of flattened first-five-action x 7 k1 and k2 vectors divided by their norms, per input and integration interval. Only actual action dimensions enter the main figure.",
            cosine_sensitivity="Cosine is calculated from the first five actions and seven command dimensions. Zero norms produce undefined values, not arbitrary zero cosine.",
            primary_gripper_magnitude="Per-input RMS of k2[:,6] over action positions, in normalized latent units per model flow time; then task-weighted average. It is a velocity, not a final robot command or force.",
            stages="NFE2: one interval t=1 to 0. NFE4: interval1 t=1 to .5 and interval2 t=.5 to 0, analyzed separately.",
            direction="Native noise-at-one convention: dx/dt=v, h<0. Negating both stages for progress coordinates preserves cosine and RMS.",
            predictor_validation="FP64 reconstruction from cached FP32 stages, with 8*FP32 epsilon times max(1,sum absolute terms) per-element roundoff allowance; distinct from numerical reference convergence.",
        ),
        uncertainty="Exploratory pointwise 95% bootstrap, 10000 task resamples within each suite; all six observations and all configurations retained per task. No simultaneous or equivalence claims.",
        interpretation="The sweep changes stage time, predictor state and RK2 weights together. NFE4 second-interval start states already differ across alpha. Diagnostics locate differences but cannot isolate endpoint-time effects or prove gripper-driven task failure.",
    )
    if figures:
        plot_stage_diagnostics(out, result)
    return {
        k: result[k]
        for k in [
            "status",
            "pairs",
            "configurations",
            "interval_pairs",
            "new_model_evaluations",
            "max_roundoff_bound_ratio",
        ]
    } | dict(output=str(out))

def plot_stage_curve(ax, rows, metric, conditions, label, color, style="-", marker="o"):
    selected = sorted(
        [
            row
            for row in rows
            if row["metric"] == metric
            and all(row[key] == value for key, value in conditions.items())
        ],
        key=lambda row: row["alpha"],
    )
    if len(selected) != 6:
        raise ValueError("Missing alpha points")
    x = np.array([row["alpha"] for row in selected])
    y = np.array(
        [row["mean"] if row["mean"] is not None else np.nan for row in selected]
    )
    low = np.array(
        [row["ci95_low"] if row["ci95_low"] is not None else np.nan for row in selected]
    )
    high = np.array(
        [row["ci95_high"] if row["ci95_high"] is not None else np.nan for row in selected]
    )
    ax.plot(x, y, linestyle=style, marker=marker, color=color, label=label)
    ax.fill_between(x, low, high, color=color, alpha=0.13)

def plot_stage_diagnostics(out, result):

    horizon = 5
    figure, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), sharex=True)
    for budget, color in ((2, "#2878b5"), (4, "#d56b21")):
        conditions = dict(nfe=budget, horizon=horizon, boundary="postprocessed")
        plot_stage_curve(
            axes[0, 0], result["component_summary"], "arm_rmse", conditions,
            f"NFE {budget}", color,
        )
        plot_stage_curve(
            axes[1, 0], result["component_summary"],
            "gripper_sign_disagreement_percent", conditions, f"NFE {budget}", color,
        )
    for budget, interval, color, style, marker in (
        (2, 1, "#2878b5", "-", "o"),
        (4, 1, "#d56b21", "--", "^"),
        (4, 2, "#9b3d12", "-", "s"),
    ):
        conditions = dict(nfe=budget, interval=interval, horizon=horizon)
        label = f"NFE {budget}, interval {interval}"
        plot_stage_curve(
            axes[0, 1], result["stage_summary"], "cosine_action7", conditions,
            label, color, style, marker,
        )
        plot_stage_curve(
            axes[1, 1], result["stage_summary"], "k2_gripper_rms", conditions,
            label, color, style, marker,
        )
    axes[0, 0].set_title("(a) Same-observation component changes", loc="left")
    axes[0, 1].set_title("(b) Intermediate RK2 stage diagnostics", loc="left")
    axes[0, 0].set_ylabel("Arm-command RMSE vs. midpoint")
    axes[1, 0].set_ylabel("Gripper-sign disagreement vs. midpoint (%)")
    axes[0, 1].set_ylabel("Stage-velocity cosine (action dimensions 1–7)")
    axes[1, 1].set_ylabel("Second-stage gripper velocity RMS")
    axes[0, 1].set_ylim(-1.05, 1.05)
    for ax in axes.flat:
        ax.set_xticks(ALPHAS, [str(alpha) for alpha in ALPHAS])
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel(r"RK2 stage parameter $\alpha$")
    figure.suptitle("RK2 stage placement: first-five-action diagnostics")
    figure.tight_layout(rect=(0, 0.075, 1, 0.95))
    figure.text(
        0.075,
        0.025,
        "240 shared observation–noise pairs; first five actions; pointwise task-bootstrap 95% intervals. "
        "NFE 4 intervals: t=1→0.5 and t=0.5→0. Commands are postprocessed; "
        "stage velocities are model-normalized.",
        fontsize=9,
    )
    save_figure(out, figure, "action_diagnostics_components_stages", plt)
