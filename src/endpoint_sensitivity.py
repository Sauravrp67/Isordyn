"""Matched-input probes of RK2 stage state and flow time."""


from pathlib import Path
import numpy as np
import torch
from policy import predict_custom
from setup_assets import load_observation
from common import (
    case_id,
    noise_key,
    save_arrays,
    verified_cases,
    write_json,
    configuration_for_run,
)
from action_diagnostics import (
    rounding_check,
)
from stage_diagnostics import (
    cosine,
    rms,
    summarize_stage_diagnostics as summarize,
)
from collection import case_noise, numpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TIMES = (0.0, 0.001, 0.005, 0.01, 0.025, 0.05)


def policies():
    return [
        dict(
            name="h_t" + str(t).replace(".", "p"),
            state_fraction=1.0,
            second_time=t,
        )
        for t in TIMES
    ] + [
        dict(
            name="a95_t0",
            state_fraction=0.95,
            second_time=0.0,
        ),
        dict(
            name="a95_t05",
            state_fraction=0.95,
            second_time=0.05,
        ),
    ]


def parent_cases(cfg):
    path = Path(cfg["parent_run"])
    parent_cfg = configuration_for_run(path)
    if (
        path.name != cfg["parent_identity"]
        or parent_cfg["study"] != "rk2_offline"
    ):
        raise ValueError("Expected frozen RK2 offline parent")
    cases = verified_cases(path, parent_cfg)
    if [r["case"] for _, r in cases] != cfg["cases"] or {
        d.name for d, _ in cases
    } != set(cfg["parent_case_ids"]):
        raise ValueError("Parent cases changed")
    return parent_cfg, cases



def probe(velocity, x, order):
    """One shared k1, eight k2 queries, then reverse-order replay checks."""
    ps = policies()
    t1 = torch.ones((x.shape[0],), device=x.device, dtype=torch.float32)
    k1 = velocity(x, t1)
    states = {a: x + (-a) * k1 for a in (1.0, 0.95)}
    outputs = {}
    for i in order:
        p = ps[i]
        state = states[p["state_fraction"]]
        t = torch.full_like(t1, p["second_time"])
        k2 = velocity(state, t)
        outputs[p["name"]] = dict(
            state=state.clone(),
            time=t.clone(),
            velocity=k2.clone(),
            latent=x + (-0.5) * (k1 + k2),
        )
    for i in reversed(order):
        p = ps[i]
        item = outputs[p["name"]]
        repeated = velocity(item["state"].clone(), item["time"].clone())
        if not torch.equal(repeated, item["velocity"]):
            raise ValueError("Stage-query order dependence")
    return k1, outputs


class MatchedProbe:
    def __init__(self, order):
        self.order = order
        self.k1 = None
        self.items = None

    def __call__(self, velocity, initial):
        self.k1, self.items = probe(velocity, initial, self.order)
        return self.items["h_t0p0"]["latent"]


def collect_case(adapter, cfg, case, directory):
    source = Path(cfg["parent_run"]) / "cases" / case_id(case)
    if source.name not in cfg["parent_case_ids"]:
        raise ValueError("Case was not selected from the bound parent run")
    obs, _ = load_observation(case["observation"])
    noise, key = case_noise(adapter, cfg, case)
    arrays = dict(noise=numpy(noise))
    order = np.random.default_rng(key["seed"]).permutation(8).tolist()
    solve = MatchedProbe(order)
    a, z, x, n = predict_custom(adapter, obs, noise, solve)
    if n != 17:
        raise ValueError("Expected 9 unique evaluations and 8 replay checks")
    arrays["k1"] = numpy(solve.k1)
    with (
        torch.inference_mode(),
        np.load(source / "predictions.npz", allow_pickle=False) as raw,
    ):
        np.testing.assert_array_equal(arrays["noise"], raw["noise"])
        np.testing.assert_array_equal(arrays["k1"], raw["heun_2_stage0_velocity"])
        for p in policies():
            name = p["name"]
            item = solve.items[name]
            for field, value in item.items():
                arrays[name + "_" + field] = numpy(value)
            norm = item["latent"][:, :, :7].clone()
            arrays[name + "_normalized"] = numpy(norm)
            arrays[name + "_actions"] = numpy(adapter.post(norm.clone()))
        for field, value in [("actions", a), ("normalized", z), ("latent", x)]:
            np.testing.assert_array_equal(numpy(value), raw["heun_2_" + field])
            np.testing.assert_array_equal(
                arrays["h_t0p0_" + field], raw["heun_2_" + field]
            )
        for name, old in [("h_t0p0", "heun_2"), ("a95_t05", "rk2_a0p95_2")]:
            for field in ("state", "velocity", "time"):
                np.testing.assert_array_equal(
                    arrays[name + "_" + field], raw[old + "_stage1_" + field]
                )
        # Reproduce the alpha=.95 endpoint with its original weights separately.
        w = 1 / (2 * 0.95)
        original95 = noise + (-1.0) * (
            (1 - w) * capture["k1"] + w * capture["items"]["a95_t05"]["velocity"]
        )
        np.testing.assert_array_equal(numpy(original95), raw["rk2_a0p95_2_latent"])
        for label in ("midpoint_2", "rk2_a0p95_2"):
            for field in ("actions", "normalized", "latent"):
                arrays[label + "_" + field] = raw[label + "_" + field]
    save_arrays(directory / "predictions.npz", **arrays)
    write_json(
        directory / "record.json",
        dict(
            case=case,
            noise=key,
            actual_expert_calls=n,
            stage_order=order,
            exact_parent_parity=True,
            order_replay_checks=8,
            parent_case_id=source.name,
        ),
    )


def action_metrics(a, base):
    a, base = np.asarray(a, float), np.asarray(base, float)
    sign, baseline = np.sign(a[:, 6]), np.sign(base[:, 6])
    switch = lambda s: 100 * float(np.mean(s[1:] != s[:-1]))
    return dict(
        arm_action_rmse=rms(a[:, :6] - base[:, :6]),
        gripper_action_rmse=rms(a[:, 6] - base[:, 6]),
        gripper_sign_disagreement_percent=100 * float(np.mean(sign != baseline)),
        switching_percent=switch(sign),
        switching_difference_pp=switch(sign) - switch(baseline),
        zero_command_percent=100 * float(np.mean(sign == 0)),
    )


def vector_metrics(v, ref):
    v, ref = np.asarray(v, float), np.asarray(ref, float)
    return {
        f"{part}_{metric}": value
        for part, dims in [
            ("arm", slice(0, 6)),
            ("gripper", slice(6, 7)),
            ("action7", slice(0, 7)),
        ]
        for metric, value in [
            ("velocity_rmse", rms(v[:, dims] - ref[:, dims])),
            ("velocity_cosine", cosine(v[:, dims], ref[:, dims])),
        ]
    }


def factorial_vectors(a, b, c, d):
    # A=(.95,.05), B=(.95,0), C=(1,.05), D=(1,0).
    return dict(
        time_at_heun=d - c,
        time_at_095=b - a,
        state_at_zero=d - b,
        state_at_005=c - a,
        interaction=d - c - b + a,
        joint=d - a,
    )


def analyze(path, cfg, cases):
    _, parents = parent_cases(cfg)
    parent_lookup = {d.name: d for d, _ in parents}
    rows = []
    contrasts = []
    interactions = []
    gates = 0
    for directory, record in cases:
        c = record["case"]
        nk, seed = noise_key(
            cfg["seed"],
            c["suite"],
            c["task"],
            c["initialization"],
            c["replicate"],
            c.get("call", 0),
        )
        if (
            record["noise"] != dict(key=nk, seed=seed)
            or record["actual_expert_calls"] != 17
            or record["order_replay_checks"] != 8
            or not record["exact_parent_parity"]
            or record["parent_case_id"] != directory.name
            or sorted(record["stage_order"]) != list(range(8))
        ):
            raise ValueError("Case contract mismatch")
        ident = dict(case=directory.name, suite=c["suite"], task=c["task"])
        with (
            np.load(directory / "predictions.npz") as r,
            np.load(parent_lookup[directory.name] / "predictions.npz") as old,
        ):
            if any(not np.isfinite(r[k]).all() for k in r.files):
                raise ValueError("Nonfinite diagnostics")
            np.testing.assert_array_equal(r["noise"], old["noise"])
            np.testing.assert_array_equal(r["k1"], old["heun_2_stage0_velocity"])
            for name, oldname in [("h_t0p0", "heun_2"), ("a95_t05", "rk2_a0p95_2")]:
                for field in ("state", "velocity", "time"):
                    np.testing.assert_array_equal(
                        r[name + "_" + field], old[oldname + "_stage1_" + field]
                    )
            for field in ("actions", "normalized", "latent"):
                np.testing.assert_array_equal(
                    r["h_t0p0_" + field], old["heun_2_" + field]
                )
            for p in policies():
                name = p["name"]
                x = r["noise"].astype(float)
                k = r["k1"].astype(float)
                v = r[name + "_velocity"].astype(float)
                if r[name + "_state"].shape != (1, 50, 32) or r[
                    name + "_actions"
                ].shape != (1, 50, 7):
                    raise ValueError("Shape mismatch")
                np.testing.assert_array_equal(
                    r[name + "_time"], np.array([p["second_time"]], np.float32)
                )
                rounding_check(
                    r[name + "_state"], x - p["state_fraction"] * k, abs(x) + abs(k)
                )
                rounding_check(
                    r[name + "_latent"],
                    x - 0.5 * (k + v),
                    abs(x) + 0.5 * (abs(k) + abs(v)),
                )
                np.testing.assert_array_equal(
                    r[name + "_normalized"], r[name + "_latent"][:, :, :7]
                )
                for h in (5, 50):
                    for boundary in ("normalized", "actions"):
                        a = r[name + "_" + boundary][0, :h]
                        baseline = r["h_t0p0_" + boundary][0, :h]
                        metrics = action_metrics(a, baseline)
                        mid = action_metrics(a, r["midpoint_2_" + boundary][0, :h])
                        metrics.update(
                            {
                                key + "_vs_midpoint": mid[key]
                                for key in (
                                    "arm_action_rmse",
                                    "gripper_action_rmse",
                                    "gripper_sign_disagreement_percent",
                                )
                            }
                        )
                        metrics.update(
                            vector_metrics(
                                r[name + "_velocity"][0, :h],
                                r["h_t0p0_velocity"][0, :h],
                            )
                        )
                        rows.append(
                            dict(
                                **ident,
                                condition=name,
                                horizon=h,
                                boundary=boundary,
                                **metrics,
                            )
                        )
            for h in (5, 50):
                names = ["a95_t05", "a95_t0", "h_t0p05", "h_t0p0"]
                vs = [r[n + "_velocity"][0, :h].astype(float) for n in names]
                for label, delta in factorial_vectors(*vs).items():
                    interactions.append(
                        dict(
                            **ident,
                            horizon=h,
                            contrast=label,
                            arm_velocity_rms=rms(delta[:, :6]),
                            gripper_velocity_rms=rms(delta[:, 6]),
                            action7_velocity_rms=rms(delta[:, :7]),
                        )
                    )
                for boundary in ("normalized", "actions"):
                    actions = [r[n + "_" + boundary][0, :h] for n in names]
                    for label, left, right in [
                        ("time_at_heun", 3, 2),
                        ("time_at_095", 1, 0),
                        ("state_at_zero", 3, 1),
                        ("state_at_005", 2, 0),
                        ("joint", 3, 0),
                    ]:
                        contrasts.append(
                            dict(
                                **ident,
                                horizon=h,
                                boundary=boundary,
                                contrast=label,
                                **action_metrics(actions[left], actions[right]),
                            )
                        )
                    # Fixed-weight A versus true alpha=.95 isolates combination weights.
                    contrasts.append(
                        dict(
                            **ident,
                            horizon=h,
                            boundary=boundary,
                            contrast="fixed_vs_original095_weights",
                            **action_metrics(
                                actions[0], r["rk2_a0p95_2_" + boundary][0, :h]
                            ),
                        )
                    )
                    rates = [action_metrics(a, a)["switching_percent"] for a in actions]
                    interactions.append(
                        dict(
                            **ident,
                            horizon=h,
                            contrast="switch_interaction_" + boundary,
                            arm_velocity_rms=None,
                            gripper_velocity_rms=None,
                            action7_velocity_rms=None,
                            switching_interaction_pp=rates[3]
                            - rates[2]
                            - rates[1]
                            + rates[0],
                        )
                    )
            gates += 1
    for r in interactions:
        r.setdefault("switching_interaction_pp", None)
    table = summarize(
        rows,
        ["condition", "horizon", "boundary"],
        [
            k
            for k in rows[0]
            if k not in ("case", "suite", "task", "condition", "horizon", "boundary")
        ],
    )
    paired = summarize(
        contrasts,
        ["contrast", "horizon", "boundary"],
        list(action_metrics(np.zeros((5, 7)), np.zeros((5, 7)))),
    )
    factorial = summarize(
        interactions,
        ["contrast", "horizon"],
        [
            "arm_velocity_rms",
            "gripper_velocity_rms",
            "action7_velocity_rms",
            "switching_interaction_pp",
        ],
    )
    result = dict(
        study="endpoint_sensitivity",
        pairs=len(cases),
        exact_parent_parity_pairs=gates,
        order_replay_checks=8 * gates,
        actual_expert_calls=17 * gates,
        unique_expert_calls=9 * gates,
        replay_expert_calls=8 * gates,
        table=table,
        paired=paired,
        factorial=factorial,
        uncertainty="10000 task-stratified paired bootstrap draws, seed 6303; six inputs and all conditions retained per task; pointwise 95% intervals",
        scope="Offline input interventions with fixed Heun weights; no task-success, training-cause, classical-order or reference-convergence claim",
        definitions="Velocity metrics use normalized action coordinates 0:6 arm, 6 gripper; cosine zero norms are ineligible. Actions boundary is checkpoint postprocessed. Switching counts 49 or 4 adjacent sign transitions, not cross-replanning transitions.",
        interaction="RMS of signed vector D-C-B+A per input, not a subtraction of RMS values. Scalar switching interaction is separately D-C-B+A in percentage points.",
    )
    return result


def table_entries(table, metric, horizon, conditions, boundary="actions"):
    return [
        next(
            row
            for row in table
            if (row["metric"], row["horizon"], row["condition"], row["boundary"])
            == (metric, horizon, condition, boundary)
        )
        for condition in conditions
    ]


def plot_curve(ax, x, rows, label):
    y = np.array([row["mean"] for row in rows])
    low = np.array([row["ci95_low"] for row in rows])
    high = np.array([row["ci95_high"] for row in rows])
    (line,) = ax.plot(x, y, "o-", label=label)
    ax.fill_between(x, low, high, color=line.get_color(), alpha=0.16)


def plot(path, result):

    table = result["table"]
    artifacts = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    selected = [
        "time_at_heun",
        "time_at_095",
        "state_at_zero",
        "state_at_005",
        "interaction",
    ]
    labels = ["Time at H", "Time at .95", "State at 0", "State at .05", "Interaction"]
    for ax, part in zip(axes[:2], ("arm", "gripper")):
        rr = [
            next(
                r
                for r in result["factorial"]
                if (r["contrast"], r["horizon"], r["metric"])
                == (n, 50, part + "_velocity_rms")
            )
            for n in selected
        ]
        y = np.array([r["mean"] for r in rr])
        ax.bar(range(5), y, color="steelblue")
        ax.errorbar(
            range(5),
            y,
            yerr=[y - [r["ci95_low"] for r in rr], [r["ci95_high"] for r in rr] - y],
            fmt="none",
            color="black",
            capsize=3,
        )
        ax.set_xticks(range(5), labels, rotation=25, ha="right")
        ax.set(
            title=f"{part.capitalize()} velocity effects",
            ylabel="RMS of paired velocity contrast",
        )
        ax.grid(axis="y", alpha=0.2)
    names = ["a95_t05", "a95_t0", "h_t0p05", "h_t0p0"]
    rows = table_entries(table, "switching_percent", 50, names)
    plot_curve(axes[2], range(4), rows, "Fixed Heun weights")
    axes[2].set_xticks(range(4), ["A\n.95, .05", "B\n.95, 0", "C\n1, .05", "D\n1, 0"])
    axes[2].set(
        title="Generated gripper switching",
        ylabel="Adjacent commands switching sign (%)",
        xlabel="Condition: state fraction, time",
    )
    axes[2].grid(alpha=0.2)
    fig.suptitle("Stage state × flow time — controlled input decomposition")
    fig.text(
        0.05,
        0.02,
        "240 matched inputs; full 50-action chunk. Pointwise 95% task bootstrap intervals. Mixed inputs are diagnostic.",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    for ext in ("png", "pdf"):
        target = path / f"endpoint_sensitivity_state_time.{ext}"
        fig.savefig(target, dpi=180)
        artifacts.append(target)
    plt.close(fig)
