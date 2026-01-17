"""Summaries and figures for the arm–gripper intervention."""

import numpy as np

from common import (
    interval,
    paired_counts,
    save_figure,
    task_bootstrap_indices as bootstrap_indices,
    validate_episode,
)
from action_diagnostics import execution_switches
from collection import cohort as control_cohort
from component_intervention import (
    BASELINES,
    CONDITIONS,
    CONTRASTS,
    load_parents,
    validate_hybrid,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _matrix(lookup, keys, field):
    return np.asarray(
        [[lookup[(*key, condition)][field] for condition in CONDITIONS] for key in keys],
        dtype=float,
    )

def diagnostics(directory, r):
    n = r["actions"]
    ticks = [c["tick"] for c in r["calls"]]
    with np.load(directory / "trajectory.npz") as raw:
        a = raw["executed_actions"]
        g = a[:, 6]
        switch = execution_switches(a, ticks)
        contact_changes = 0
        previous = raw["step0_contacts"]
        object_max = 0.0
        objects = sorted(
            {v for ids in r.get("object_body_ids", {}).values() for v in ids}
        )
        initial = raw["step0_body_position"]
        for j in range(1, n + 1):
            contact = raw[f"step{j}_contacts"]
            contact_changes += not np.array_equal(previous, contact)
            previous = contact
            if objects:
                object_max = max(
                    object_max,
                    float(
                        np.linalg.norm(
                            raw[f"step{j}_body_position"][objects] - initial[objects],
                            axis=1,
                        ).max()
                        * 1000
                    ),
                )
        return dict(
            **switch,
            gripper_mean=float(g.mean()),
            gripper_abs_p99=float(np.percentile(abs(g), 99)),
            gripper_abs_max=float(abs(g).max()),
            gripper_negative_commands=int((g < 0).sum()),
            gripper_zero_commands=int((g == 0).sum()),
            gripper_positive_commands=int((g > 0).sum()),
            contact_set_change_steps=int(contact_changes),
            mapped_objects=len(objects),
            max_object_displacement_mm=object_max if objects else None,
        )

def summarize(rows, cfg):
    keys = control_cohort("full")
    lookup = {
        (r["suite"], r["task"], r["initialization"], r["condition"]): r for r in rows
    }
    if (
        len(rows) != 320
        or len(lookup) != 320
        or set(lookup) != {(*k, n) for k in keys for n in CONDITIONS}
    ):
        raise ValueError("Incomplete factorial pairing")

    outcomes = np.array(
        [[lookup[(*key, name)]["success"] for name in CONDITIONS] for key in keys],
        float,
    )
    draws = bootstrap_indices(keys, cfg["bootstrap_repeats"], cfg["seed"])
    boot = 100 * outcomes[draws].mean(axis=1)
    tables = []
    switches = []
    effects = []
    for j, n in enumerate(CONDITIONS):
        lo, hi = interval(boot[:, j])
        subset = [r for r in rows if r["condition"] == n]
        tables.append(
            dict(
                condition=n,
                arm_source=n[0],
                gripper_source=n[1],
                episodes=80,
                successes=int(outcomes[:, j].sum()),
                success_percent=float(outcomes[:, j].mean() * 100),
                ci95_low=lo,
                ci95_high=hi,
                actual_nfe=2 if n in BASELINES else 4,
                reused=n in BASELINES,
                mean_episode_actions=float(np.mean([r["actions"] for r in subset])),
                mean_prediction_ms=float(
                    np.average(
                        [r["mean_latency_ms"] for r in subset],
                        weights=[r["policy_calls"] for r in subset],
                    )
                ),
                policy_calls=sum(r["policy_calls"] for r in subset),
                mean_episode_wall_seconds=float(
                    np.mean([r["episode_wall_seconds"] for r in subset])
                ),
            )
        )
        for kind in ("within_executed_prefix", "across_chunk_boundary", "all"):
            num = _matrix(lookup, keys, kind + "_switches")[:, j]
            den = _matrix(lookup, keys, kind + "_transitions")[:, j]
            rate = 100 * num.sum() / den.sum()
            dist = 100 * num[draws].sum(axis=1) / den[draws].sum(axis=1)
            slo, shi = interval(dist)
            ep = np.divide(100 * num, den, out=np.full(80, np.nan), where=den > 0)
            switches.append(
                dict(
                    condition=n,
                    transition_type=kind,
                    switches=int(num.sum()),
                    transitions=int(den.sum()),
                    percent=float(rate),
                    ci95_low=slo,
                    ci95_high=shi,
                    episode_mean_percent=float(np.nanmean(ep)),
                    episode_median_percent=float(np.nanmedian(ep)),
                    eligible_episodes=int(np.isfinite(ep).sum()),
                )
            )
    for name, left, right in CONTRASTS:
        a = CONDITIONS.index(left)
        b = CONDITIONS.index(right)
        delta = 100 * (outcomes[:, a] - outcomes[:, b])
        lo, hi = interval(delta[draws].mean(axis=1))
        effects.append(
            dict(
                name=name,
                left=left,
                right=right,
                difference_pp=float(delta.mean()),
                ci95_low=lo,
                ci95_high=hi,
                interval_degenerate=bool(lo == hi),
                **paired_counts(outcomes[:, a], outcomes[:, b]),
            )
        )
    factorial = []
    for name, weights in [
        ("gripper_H_minus_M", [-0.5, 0.5, -0.5, 0.5]),
        ("arm_H_minus_M", [-0.5, -0.5, 0.5, 0.5]),
        ("interaction_HH_minus_HM_minus_MH_plus_MM", [1, -1, -1, 1]),
    ]:
        delta = 100 * outcomes @ np.asarray(weights)
        lo, hi = interval(delta[draws].mean(axis=1))
        factorial.append(
            dict(
                name=name,
                difference_pp=float(delta.mean()),
                ci95_low=lo,
                ci95_high=hi,
                interval_degenerate=bool(lo == hi),
            )
        )
    paired = [
        dict(
            suite=k[0],
            task=k[1],
            initialization=k[2],
            **{n: int(outcomes[i, j]) for j, n in enumerate(CONDITIONS)},
        )
        for i, k in enumerate(keys)
    ]
    return tables, switches, effects, factorial, paired

def analyze(path, cfg, cases):
    parent_cfg, old = load_parents(cfg)
    rows = []
    noise_hashes = {}
    fingerprints = {}
    reuse = {v: k for k, v in BASELINES.items()}
    for idx, (d, r) in enumerate(old + cases, 1):
        name = r["case"]["policy"]
        baseline = name in reuse
        if baseline:
            p = next(p for p in parent_cfg["policies"] if p["name"] == name)
            row = validate_episode(
                d, r, parent_cfg, p, noise_hashes, fingerprints
            )
            condition = reuse[name]
        else:
            row = validate_hybrid(d, r, cfg, noise_hashes, fingerprints)
            condition = name
        # Normalize fields across reused and new records before writing a single table.
        row = {
            k: row[k]
            for k in (
                "suite",
                "task",
                "initialization",
                "success",
                "actions",
                "policy_calls",
                "mean_latency_ms",
                "p95_latency_ms",
                "episode_wall_seconds",
                "end_reason",
                "case",
            )
        }
        row.update(
            condition=condition,
            reused=baseline,
            source_run=cfg["parent_run"] if baseline else str(path),
            **diagnostics(d, r),
        )
        rows.append(row)
        if idx % 40 == 0:
            print(f"Verified component-intervention episodes {idx}/320", flush=True)
    table, switches, effects, factorial, paired = summarize(rows, cfg)
    return dict(
        study="component_factorial",
        episodes=len(rows),
        new_episodes=len(cases),
        reused_episodes=len(old),
        videos_verified=len(rows),
        hard_reset_groups_verified=len(fingerprints),
        matched_noise_keys=len(noise_hashes),
        source_initial_parity_checks=sum(
            r["first_call_source_parity_checks"] for d, r in cases
        ),
        reverse_order_warmup_checks=sum(
            r["reverse_order_warmup_checks"] for d, r in cases
        ),
        table=table,
        switching=switches,
        paired_effects=effects,
        factorial_effects=factorial,
        uncertainty="Exploratory pointwise 95% task bootstrap within suites; 10000 paired resamples retaining both initializations and all four outcomes. No formal significance, simultaneous coverage, equivalence or independent confirmation claims.",
        switching_definition="Actual executed postprocessed gripper signs; transitions separated within executed prefixes, across replanning boundaries and pooled. Never across episode boundaries; per-episode rates also reported.",
        interpretation="Component substitution changes a complete closed-loop policy. A gripper-source rescue does not establish switching as the causal mediator. Hybrid coordination may be out of distribution. Baselines were collected earlier; hybrid decisions use four expert calls versus two for reused baselines.",
        physical_diagnostics="Contact-set changes describe all simulator contacts, not semantic grasps. Object mapping is available for the 160 new episodes only; raw body trajectories exist for all four conditions.",
    )

def plot(path, result):

    colors = {"M": "#2878b5", "H": "#d56b21"}
    files = []

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for j, r in enumerate(result["table"]):
        y = r["success_percent"]
        ax.bar(
            j,
            y,
            color=colors[r["gripper_source"]],
            hatch="//" if r["arm_source"] == "H" else None,
            yerr=[[max(0, y - r["ci95_low"])], [max(0, r["ci95_high"] - y)]],
            capsize=4,
            width=0.65,
        )
        ax.text(j, min(106, r["ci95_high"] + 3), f"{r['successes']}/80", ha="center")
    ax.set_xticks(
        range(4),
        [
            "MM\nMidpoint arm + midpoint gripper",
            "MH\nMidpoint arm + Heun gripper",
            "HM\nHeun arm + midpoint gripper",
            "HH\nHeun arm + Heun gripper",
        ],
        fontsize=8,
    )
    ax.set(
        ylim=(0, 112),
        ylabel="Terminal task success (%)",
        title="Task Success under Arm–Gripper Component Substitution",
    )
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.text(
        0.12,
        -0.02,
        "80 paired cases per condition; pointwise task-bootstrap 95% intervals. MM/HH reused; MH/HM use four expert evaluations.",
        fontsize=9,
    )
    files.extend(save_figure(path, fig, "component_intervention_success", plt))
    fig, ax = plt.subplots(figsize=(10, 5.5))
    labels = []
    descriptions = {
        "gripper_rescue": "Gripper rescue: HM − HH",
        "gripper_degradation": "Gripper degradation: MM − MH",
        "arm_degradation": "Arm degradation: MM − HM",
        "arm_rescue": "Arm rescue: MH − HH",
    }
    for j, r in enumerate(result["paired_effects"]):
        x = r["difference_pp"]
        ax.errorbar(
            x,
            j,
            xerr=[[max(0, x - r["ci95_low"])], [max(0, r["ci95_high"] - x)]],
            fmt="o",
            mfc="white" if r["interval_degenerate"] else "#2878b5",
            color="#2878b5",
            capsize=4,
        )
        labels.append(descriptions[r["name"]])
        ax.text(
            1.02,
            j,
            f"{r['n10']} / {r['n01']}",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=9,
        )
    ax.set_yticks(range(4), labels)
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=1)
    ax.grid(axis="x", alpha=0.2)
    ax.set(
        xlabel="Paired success difference (percentage points)",
        title="Paired Arm and Gripper Intervention Effects",
    )
    ax.text(1.02, 1.03, "Wins / losses", transform=ax.transAxes, fontsize=9)
    fig.text(
        0.12,
        -0.02,
        "Pointwise task-bootstrap 95% intervals; all four conditions resampled together. Hollow marker: degenerate interval.",
        fontsize=9,
    )
    files.extend(save_figure(path, fig, "component_intervention_paired_effects", plt))
