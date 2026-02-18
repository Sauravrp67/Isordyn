"""Independent initialization replication of the RK2 control interventions."""

import numpy as np

from common import (
    SUITES, interval, paired_counts, task_bootstrap_indices as bootstrap_indices,
    write_csv,
    validate_episode,
)
from closed_loop import collect_case as collect_closed_loop
from action_diagnostics import execution_switches, rounding_check
from stage_input_intervention import (
    stage_input_policies as diagnostic_policies,
    prediction as diagnostic_prediction,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = ("midpoint_2", "heun_2", "rk2_a0p95_2", "A", "B", "C")
INIT_IDS = (2, 3)
WEIGHTS = {
    "midpoint_minus_heun": [1, -1, 0, 0, 0, 0],
    "state_time_interaction": [0, 1, 0, 1, -1, -1],
    "A_minus_RK2_095": [0, 0, -1, 1, 0, 0],
    "state_at_time005": [0, 0, 0, 1, 0, -1],
    "state_at_time0": [0, -1, 0, 0, 1, 0],
    "time_at_state095": [0, 0, 0, 1, -1, 0],
    "time_at_state1": [0, -1, 0, 0, 0, 1],
}
PRIMARY = list(WEIGHTS)[:3]


def replication_cohort():
    return [(s, t, i) for s in SUITES for t in range(10) for i in INIT_IDS]


def replication_policies():
    return [
        dict(name="midpoint_2", solver="midpoint", nfe=2, nodes=[1.0, 0.0]),
        dict(name="heun_2", solver="heun", nfe=2, nodes=[1.0, 0.0]),
        dict(name="rk2_a0p95_2", solver="rk2", alpha=0.95, nfe=2, nodes=[1.0, 0.0]),
    ] + diagnostic_policies()




def collect_replication_case(adapter, cfg, case, directory):
    p = next(p for p in cfg["policies"] if p["name"] == case["policy"])
    # Reuse the exact previously validated prediction paths; no new solver arithmetic.
    collect_closed_loop(
        adapter,
        cfg,
        case,
        directory,
        prediction_fn=diagnostic_prediction
        if p["solver"] == "diagnostic_heun"
        else None,
    )


def summarize_replication(rows, cfg):
    keys = replication_cohort()
    lookup = {
        (r["suite"], r["task"], r["initialization"], r["policy"]): r for r in rows
    }
    if len(rows) != 480 or set(lookup) != {(*k, n) for k in keys for n in NAMES}:
        raise ValueError("Incomplete validation cohort")
    y = np.array([[lookup[(*k, n)]["success"] for n in NAMES] for k in keys], float)
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Binary outcomes required")
    draws = bootstrap_indices(keys, cfg["bootstrap_repeats"], cfg["bootstrap_seed"])
    boot = 100 * y[draws].mean(axis=1)
    table = []
    effects = []
    switching = []
    for j, n in enumerate(NAMES):
        rr = [lookup[(*k, n)] for k in keys]
        lo, hi = interval(boot[:, j])
        calls = sum(r["policy_calls"] for r in rr)
        table.append(
            dict(
                policy=n,
                successes=int(y[:, j].sum()),
                episodes=80,
                success_percent=float(100 * y[:, j].mean()),
                ci95_low=lo,
                ci95_high=hi,
                interval_degenerate=bool(lo == hi),
                policy_calls=calls,
                mean_inference_ms=sum(
                    r["mean_latency_ms"] * r["policy_calls"] for r in rr
                )
                / calls,
                mean_episode_wall_seconds=float(
                    np.mean([r["episode_wall_seconds"] for r in rr])
                ),
            )
        )
        for kind in ("within_executed_prefix", "across_chunk_boundary", "all"):
            num = np.array([r[kind + "_switches"] for r in rr])
            den = np.array([r[kind + "_transitions"] for r in rr])
            rate = 100 * num.sum() / den.sum()
            sl, sh = interval(100 * num[draws].sum(axis=1) / den[draws].sum(axis=1))
            switching.append(
                dict(
                    policy=n,
                    transition_type=kind,
                    switches=int(num.sum()),
                    transitions=int(den.sum()),
                    percent=float(rate),
                    ci95_low=sl,
                    ci95_high=sh,
                )
            )
    for name, weights in WEIGHTS.items():
        w = np.array(weights)
        delta = 100 * y @ w
        samples = delta[draws].mean(axis=1)
        lo, hi = interval(samples)
        primary = name in PRIMARY
        adj = (
            np.percentile(samples, [100 * 0.05 / (2 * 3), 100 * (1 - 0.05 / (2 * 3))])
            if primary
            else [None, None]
        )
        positive = np.flatnonzero(w == 1)
        negative = np.flatnonzero(w == -1)
        counts = (
            paired_counts(y[:, positive[0]], y[:, negative[0]])
            if len(positive) == len(negative) == 1
            else {k: None for k in ("n11", "n10", "n01", "n00")}
        )
        effects.append(
            dict(
                contrast=name,
                primary=primary,
                difference_pp=float(delta.mean()),
                ci95_low=lo,
                ci95_high=hi,
                family_adjusted_low=float(adj[0]) if primary else None,
                family_adjusted_high=float(adj[1]) if primary else None,
                interval_degenerate=bool(lo == hi),
                **counts,
            )
        )
    paired = [
        dict(
            suite=k[0], task=k[1], initialization=k[2], **dict(zip(NAMES, map(int, v)))
        )
        for k, v in zip(keys, y)
    ]
    return table, effects, switching, paired


def analyze_replication(path, cfg, cases):
    fingerprints = {}
    noises = {}
    rows = []
    checks = 0
    for d, r in cases:
        p = next(p for p in cfg["policies"] if p["name"] == r["case"]["policy"])
        row = validate_episode(d, r, cfg, p, noises, fingerprints)
        with np.load(d / "trajectory.npz") as raw:
            row.update(
                execution_switches(
                    raw["executed_actions"], [c["tick"] for c in r["calls"]]
                )
            )
            if p["solver"] == "diagnostic_heun":
                for j, _ in enumerate(r["calls"]):
                    x = raw[f"call{j}_noise"].astype(float)
                    k1 = raw[f"call{j}_diagnostic_k1"].astype(float)
                    k2 = raw[f"call{j}_diagnostic_k2"].astype(float)
                    state = raw[f"call{j}_diagnostic_state"]
                    t = raw[f"call{j}_diagnostic_time"]
                    if not np.isfinite([x, k1, k2, state]).all():
                        raise ValueError("Nonfinite diagnostic trace")
                    np.testing.assert_array_equal(
                        t, np.array([p["second_time"]], np.float32)
                    )
                    rounding_check(
                        state, x - p["state_fraction"] * k1, abs(x) + abs(k1)
                    )
                    rounding_check(
                        raw[f"call{j}_latent"],
                        x - 0.5 * (k1 + k2),
                        abs(x) + 0.5 * (abs(k1) + abs(k2)),
                    )
                    np.testing.assert_array_equal(
                        raw[f"call{j}_normalized"], raw[f"call{j}_latent"][:, :, :7]
                    )
                    checks += 1
        rows.append(row)
    table, effects, switching, paired = summarize_replication(rows, cfg)
    for name, data in [
        ("table", table),
        ("effects", effects),
    ]:
        write_csv(path / f"independent_replication_{name}.csv", data)
    return dict(
        study="independent_validation",
        episodes=480,
        paired_cases=80,
        initialization_ids=list(INIT_IDS),
        outcomes_reused=0,
        table=table,
        effects=effects,
        switching=switching,
        hard_reset_groups_verified=len(fingerprints),
        videos_verified=len(rows),
        matched_noise_keys=len(noises),
        diagnostic_policy_calls_verified=checks,
        uncertainty="10000 task-stratified paired bootstrap draws; retain two initializations and all six outcomes jointly. Pointwise 95% percentile intervals. Three primary contrasts also receive Bonferroni-adjusted 98.3333% percentile intervals targeting 95% family coverage; bootstrap coverage is approximate.",
        scope="Independent replication on previously unused simulator initialization IDs within the same 40 tasks and frozen checkpoint; no unseen-task, training-holdout, equivalence, or universal generalization claim.",
        stopping="Fixed 480 episodes; infrastructure failures stop collection and are not task failures; no outcome-based stopping, exclusions, retuning, or replacement cases.",
        timing="Diagnostic configurations include stage capture; no inference-speed superiority claim from these instrumented results.",
    )


def plot_replication(path, result):

    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 1.15]}
    )
    rr = result["table"]
    y = np.array([r["success_percent"] for r in rr])
    lo = np.array([r["ci95_low"] for r in rr])
    hi = np.array([r["ci95_high"] for r in rr])
    ax.errorbar(range(6), y, yerr=[y - lo, hi - y], fmt="o", capsize=4)
    for j, r in enumerate(rr):
        ax.annotate(
            f"{r['successes']}/80",
            (j, y[j]),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    ax.set_xticks(
        range(6), ["Midpoint", "Heun / D", "RK2 .95", "A", "B", "C"], rotation=20
    )
    ax.set(
        ylim=(-3, 108),
        ylabel="Terminal task success (%)",
        title="(a) New initializations 2 and 3",
    )
    ax.grid(axis="y", alpha=0.2)
    ee = [r for r in result["effects"] if r["primary"]]
    for j, r in enumerate(ee):
        bx.plot(
            [r["family_adjusted_low"], r["family_adjusted_high"]],
            [j, j],
            color="lightsteelblue",
            lw=6,
            label="Family-adjusted interval" if j == 0 else None,
        )
        bx.plot(
            [r["ci95_low"], r["ci95_high"]],
            [j, j],
            color="steelblue",
            lw=2,
            label="Pointwise 95% interval" if j == 0 else None,
        )
        bx.plot(
            r["difference_pp"],
            j,
            "o",
            color="steelblue",
            mfc="white" if r["interval_degenerate"] else "steelblue",
        )
    bx.set_yticks(
        range(3),
        ["Midpoint − Heun", "Interaction: A − B − C + Heun", "A − standard RK2 .95"],
    )
    bx.invert_yaxis()
    bx.axvline(0, color="gray", lw=1)
    bx.grid(axis="x", alpha=0.2)
    bx.legend(fontsize=8)
    bx.set(
        xlabel="Paired difference (percentage points)",
        title="(b) Frozen primary contrasts",
    )
    fig.suptitle("Independent initialization replication — frozen SmolVLA, NFE 2, E=5")
    fig.text(
        0.04,
        0.02,
        "480 new episodes; 80 paired cases; all six outcomes resampled jointly by task within suite. No development outcomes pooled.",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    files = []
    for ext in ("png", "pdf"):
        p = path / f"independent_replication_success_effects.{ext}"
        fig.savefig(p, dpi=180)
        files.append(p)
    plt.close(fig)
