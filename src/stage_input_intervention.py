"""Closed-loop stage-state and flow-time intervention."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from policy import predict_custom
from common import (
    array_digest, interval, observation_digest, paired_counts,
    task_bootstrap_indices as bootstrap_indices,
    verified_cases, write_csv, configuration_for_run,
    validate_episode,
)
from action_diagnostics import (
    rounding_check, execution_switches,
)
from collection import cohort
from closed_loop import collect_case as collect_closed_loop
from collection import numpy
from collection import physical_state
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONDITIONS = ("A", "B", "C", "D")
INPUTS = {"A": (0.95, 0.05), "B": (0.95, 0.0), "C": (1.0, 0.05), "D": (1.0, 0.0)}
CONTRASTS = (
    ("state_at_time005", "A", "C"),
    ("state_at_time0", "B", "D"),
    ("time_at_state095", "A", "B"),
    ("time_at_state1", "C", "D"),
    ("joint_vs_heun", "A", "D"),
)


def stage_input_policies():
    return [
        dict(
            name=n,
            solver="diagnostic_heun",
            nfe=2,
            state_fraction=INPUTS[n][0],
            second_time=INPUTS[n][1],
            weights=[0.5, 0.5],
        )
        for n in CONDITIONS[:3]
    ]




def load_parents(cfg):
    p = Path(cfg["parent_run"])
    parent_cfg = configuration_for_run(p)
    if p.name != cfg["parent_identity"]:
        raise ValueError("Baseline run changed")
    cases = [(d, r) for d, r in verified_cases(p, parent_cfg) if r["case"]["policy"] == "heun_2"]
    if {d.name for d, _ in cases} != set(cfg["parent_case_ids"]):
        raise ValueError("Baseline case selection changed")
    index = {
        f"{r['case']['suite']}/{r['case']['task']}/{r['case']['initialization']}": d.name
        for d, r in cases
    }
    if index != cfg["baseline_case_keys"]:
        raise ValueError("Baseline mapping mismatch")
    return parent_cfg, cases


def integrate_diagnostic(v, x, fraction, second_time, trace=None):
    if (fraction, second_time) not in INPUTS.values():
        raise ValueError("Unsupported diagnostic stage inputs")
    t = torch.ones((x.shape[0],), device=x.device, dtype=torch.float32)
    k1 = v(x, t)
    state = x + (-fraction) * k1
    t2 = torch.full_like(t, second_time)
    k2 = v(state, t2)
    if trace is not None:
        trace.update(
            k1=k1.detach().clone(),
            state=state.detach().clone(),
            time=t2.detach().clone(),
            k2=k2.detach().clone(),
        )
    return x + (-0.5) * (k1 + k2)


class DiagnosticSolver:
    def __init__(self, policy, trace):
        self.policy = policy
        self.trace = trace

    def __call__(self, velocity, initial):
        return integrate_diagnostic(
            velocity,
            initial,
            self.policy["state_fraction"],
            self.policy["second_time"],
            self.trace,
        )


def prediction(adapter, observation, noise, policy):
    trace = {}
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    solver = DiagnosticSolver(policy, trace)
    a, z, x, n = predict_custom(adapter, observation, noise, solver)
    result = dict(actions=numpy(a), normalized=numpy(z), latent=numpy(x))
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - begin) / 1e6
    if n != 2:
        raise ValueError("Diagnostic must use exactly two expert calls")
    result.update(
        nfe=n,
        latency_ms=elapsed,
        diagnostic_trace={k: numpy(v) for k, v in trace.items()},
    )
    return result


class BaselineParityHook:
    def __init__(self, adapter, record, source):
        self.adapter = adapter
        self.record = record
        self.source = source

    def __call__(self, env, observation, noise, warmup):
        fingerprint = observation_digest(observation)
        state = array_digest(physical_state(env))
        if (
            fingerprint != self.record["initial_observation_sha256"]
            or state != self.record["initial_state_sha256"]
        ):
            raise ValueError("Historical reset mismatch")
        baseline = prediction(
            self.adapter, observation, noise,
            dict(state_fraction=1.0, second_time=0.0),
        )
        with np.load(self.source / "trajectory.npz") as raw:
            np.testing.assert_array_equal(noise.detach().cpu().numpy(), raw["call0_noise"])
            for field in ("actions", "normalized", "latent"):
                np.testing.assert_array_equal(baseline[field], raw["call0_" + field])
        if (
            observation_digest(observation) != fingerprint
            or array_digest(physical_state(env)) != state
        ):
            raise ValueError("Warmup changed observation or simulator")
        return dict(
            baseline_parity=True,
            extra_expert_calls=2,
            baseline_case=self.source.name,
        )


def collect_stage_input_case(adapter, cfg, case, directory):
    key = f"{case['suite']}/{case['task']}/{case['initialization']}"
    source = Path(cfg["parent_run"]) / "cases" / cfg["baseline_case_keys"][key]
    if source.name not in cfg["parent_case_ids"]:
        raise ValueError("Case was not selected from the bound baseline")
    old = json.loads((source / "record.json").read_text())

    collect_closed_loop(
        adapter,
        cfg,
        case,
        directory,
        prediction_fn=prediction,
        warmup_hook=BaselineParityHook(adapter, old, source),
    )


def summarize(rows, cfg):
    keys = cohort("full")
    lookup = {
        (r["suite"], r["task"], r["initialization"], r["condition"]): r for r in rows
    }
    if (
        len(rows) != 320
        or len(lookup) != 320
        or set(lookup) != {(*k, n) for k in keys for n in CONDITIONS}
    ):
        raise ValueError("Exact paired 320-episode matrix required")
    y = np.array(
        [[lookup[(*k, n)]["success"] for n in CONDITIONS] for k in keys], float
    )
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Binary outcomes required")
    draws = bootstrap_indices(keys, cfg["bootstrap_repeats"], cfg["seed"])
    boots = 100 * y[draws].mean(axis=1)
    table = []
    effects = []
    switches = []
    paired = []
    for j, n in enumerate(CONDITIONS):
        rr = [lookup[(*k, n)] for k in keys]
        lo, hi = interval(boots[:, j])
        calls = sum(r["policy_calls"] for r in rr)
        table.append(
            dict(
                condition=n,
                state_fraction=INPUTS[n][0],
                second_time=INPUTS[n][1],
                nfe=2,
                successes=int(y[:, j].sum()),
                episodes=80,
                success_percent=float(100 * y[:, j].mean()),
                ci95_low=lo,
                ci95_high=hi,
                interval_degenerate=bool(lo == hi),
                reused=n == "D",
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
            bs = 100 * num[draws].sum(axis=1) / den[draws].sum(axis=1)
            sl, sh = interval(bs)
            switches.append(
                dict(
                    condition=n,
                    transition_type=kind,
                    switches=int(num.sum()),
                    transitions=int(den.sum()),
                    percent=float(100 * num.sum() / den.sum()),
                    ci95_low=sl,
                    ci95_high=sh,
                )
            )
    for label, a, b in CONTRASTS:
        j, k = CONDITIONS.index(a), CONDITIONS.index(b)
        delta = 100 * (y[:, j] - y[:, k])
        lo, hi = interval(delta[draws].mean(axis=1))
        effects.append(
            dict(
                name=label,
                left=a,
                right=b,
                difference_pp=float(delta.mean()),
                ci95_low=lo,
                ci95_high=hi,
                interval_degenerate=bool(lo == hi),
                **paired_counts(y[:, j], y[:, k]),
            )
        )
    interaction = 100 * (y[:, 0] - y[:, 1] - y[:, 2] + y[:, 3])
    lo, hi = interval(interaction[draws].mean(axis=1))
    inter = dict(
        formula="SR_A - SR_B - SR_C + SR_D",
        difference_pp=float(interaction.mean()),
        ci95_low=lo,
        ci95_high=hi,
        interval_degenerate=bool(lo == hi),
        interpretation="Exploratory interaction on success-probability scale; no equivalence or mechanistic mediation claim",
    )
    for key, v in zip(keys, y):
        paired.append(
            dict(
                suite=key[0],
                task=key[1],
                initialization=key[2],
                **{n: int(x) for n, x in zip(CONDITIONS, v)},
            )
        )
    return table, effects, inter, switches, paired


def analyze_stage_input(path, cfg, cases):
    parent_cfg, parents = load_parents(cfg)
    rows = []
    noise_hashes = {}
    fingerprints = {}
    trace_checks = 0
    parity = 0
    for d, r in parents + cases:
        is_old = r["case"]["policy"] == "heun_2"
        n = "D" if is_old else r["case"]["policy"]
        p = next(
            p
            for p in (parent_cfg["policies"] if is_old else cfg["policies"])
            if p["name"] == r["case"]["policy"]
        )
        row = validate_episode(d, r, cfg, p, noise_hashes, fingerprints)
        row.update(
            condition=n,
            source_run=str(Path(cfg["parent_run"]) if is_old else path),
            reused=is_old,
        )
        with np.load(d / "trajectory.npz") as raw:
            row.update(
                execution_switches(
                    raw["executed_actions"], [c["tick"] for c in r["calls"]]
                )
            )
            for j, _ in enumerate(r["calls"]):
                if is_old:
                    continue
                x = raw[f"call{j}_noise"].astype(float)
                k1 = raw[f"call{j}_diagnostic_k1"].astype(float)
                k2 = raw[f"call{j}_diagnostic_k2"].astype(float)
                fraction, t = INPUTS[n]
                state = raw[f"call{j}_diagnostic_state"]
                time = raw[f"call{j}_diagnostic_time"]
                if (
                    x.shape != (1, 50, 32)
                    or k1.shape != x.shape
                    or k2.shape != x.shape
                    or not np.isfinite([x, k1, k2, state]).all()
                ):
                    raise ValueError("Invalid diagnostic trace")
                np.testing.assert_array_equal(time, np.array([t], np.float32))
                rounding_check(state, x - fraction * k1, abs(x) + abs(k1))
                rounding_check(
                    raw[f"call{j}_latent"],
                    x - 0.5 * (k1 + k2),
                    abs(x) + 0.5 * (abs(k1) + abs(k2)),
                )
                np.testing.assert_array_equal(
                    raw[f"call{j}_normalized"], raw[f"call{j}_latent"][:, :, :7]
                )
                trace_checks += 1
            if not is_old:
                pre = r.get("preflight", {})
                key = f"{r['case']['suite']}/{r['case']['task']}/{r['case']['initialization']}"
                if pre != dict(
                    baseline_parity=True,
                    extra_expert_calls=2,
                    baseline_case=cfg["baseline_case_keys"][key],
                ):
                    raise ValueError("Missing live baseline parity")
                parity += 1
        rows.append(row)
    table, effects, interaction, switching, paired = summarize(rows, cfg)
    write_csv(path / "stage_input_intervention_table.csv", table)
    return dict(
        study="endpoint_control",
        new_episodes=240,
        reused_episodes=80,
        episodes=320,
        table=table,
        effects=effects,
        interaction=interaction,
        switching=switching,
        hard_reset_groups_verified=len(fingerprints),
        videos_verified=len(rows),
        live_baseline_parity_checks=parity,
        diagnostic_policy_calls_verified=trace_checks,
        matched_noise_keys=len(noise_hashes),
        actual_new_policy_expert_calls=2 * trace_checks,
        new_warmup_expert_calls=480,
        new_baseline_parity_expert_calls=480,
        uncertainty="10000 paired task bootstrap draws within suites; retain both initializations and all four outcomes; seed 20261107; pointwise 95% percentile intervals",
        interpretation="Exploratory fixed-weight state/time intervention. Nonclassical diagnostic solver; no independent confirmation, equivalence, or switching-mediator claim",
        latency_scope="New configurations include stage tensor capture; baseline historical timing lacks it. No speed superiority claim.",
        offline_context="Use Endpoint sensitivity offline matched-input diagnostics for arm disagreement; do not compare unmatched on-policy arm outputs as a fidelity metric.",
    )


def plot_stage_input(path, result):

    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.3]}
    )
    table = result["table"]
    y = np.array([r["success_percent"] for r in table])
    lo = np.array([r["ci95_low"] for r in table])
    hi = np.array([r["ci95_high"] for r in table])
    ax.errorbar(
        range(4), y, yerr=[y - lo, hi - y], fmt="o", capsize=5, color="steelblue"
    )
    for j, r in enumerate(table):
        ax.annotate(
            f"{r['successes']}/80",
            (j, y[j]),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
        )
    ax.set_xticks(
        range(4),
        [
            "A\nstate .95, time .05",
            "B\nstate .95, time 0",
            "C\nstate 1, time .05",
            "D: Heun\nstate 1, time 0",
        ],
        fontsize=9,
    )
    ax.set(
        xlim=(-0.5, 3.5),
        ylim=(-3, 108),
        ylabel="Terminal task success (%)",
        title="(a) Four controlled configurations",
    )
    ax.grid(axis="y", alpha=0.25)
    rr = result["effects"][:4] + [result["interaction"]]
    labels = [
        "State effect at time .05: A − C",
        "State effect at time 0: B − D",
        "Time effect at state .95: A − B",
        "Time effect at state 1: C − D",
        "Interaction: A − B − C + D",
    ]
    for j, r in enumerate(rr):
        bx.plot([r["ci95_low"], r["ci95_high"]], [j, j], color="steelblue")
        bx.plot(
            r["difference_pp"],
            j,
            "o",
            color="steelblue",
            mfc="white" if r["interval_degenerate"] else "steelblue",
        )
    bx.set_yticks(range(5), labels, fontsize=9)
    bx.invert_yaxis()
    bx.axvline(0, color="gray", lw=1)
    bx.set(
        xlabel="Paired success difference (percentage points)",
        title="(b) Paired effects and interaction",
    )
    bx.grid(axis="x", alpha=0.25)
    fig.suptitle("Stage-state and flow-time effects on closed-loop task success")
    fig.text(
        0.04,
        0.02,
        "80 paired cases; fixed Heun weights, NFE 2, E=5. Pointwise 95% task-stratified paired bootstrap intervals.",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    files = []
    for ext in ("png", "pdf"):
        p = path / f"stage_input_intervention_success_effects.{ext}"
        fig.savefig(p, dpi=180)
        files.append(p)
    plt.close(fig)
