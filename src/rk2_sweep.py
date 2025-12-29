"""Two-budget RK2 mechanism study; reuse immutable endpoints, collect only additions."""

import sys
from pathlib import Path
import numpy as np
import torch
from common import (
    SUITES,
    case_id,
    interval,
    noise_key,
    rmse,
    save_arrays,
    task_bootstrap_indices as bootstrap_indices,
    verified_cases,
    configuration_for_run,
    validate_episode,
)
from collection import (
    FixedStepSolver,
    cohort,
)
from policy import grid_nodes
from policy import predict_custom
from collection import case_noise, numpy, observation_arrays
from setup_assets import load_observation
from closed_loop import collect_case
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALPHAS = (0.5, 0.625, 0.75, 0.875, 0.95, 1.0)
NEW_ALPHAS = ALPHAS[1:-1]
ENDPOINTS = ("midpoint_2", "heun_2", "midpoint_4", "heun_4")


def policies(new_only=False):
    return [
        dict(
            name=(
                f"midpoint_{b}"
                if a == 0.5
                else f"heun_{b}"
                if a == 1
                else f"rk2_a{str(a).replace('.', 'p')}_{b}"
            ),
            solver="rk2",
            alpha=a,
            nfe=b,
            nodes=grid_nodes(b, "rk2"),
        )
        for b in (2, 4)
        for a in (NEW_ALPHAS if new_only else ALPHAS)
    ]




def parent_cases(cfg):
    path = Path(cfg["parent_run"])
    parent_cfg = configuration_for_run(path)
    if path.name != cfg["parent_identity"]:
        raise ValueError("Parent run changed")
    cases = verified_cases(path, parent_cfg)
    selected = [
        (d, r)
        for d, r in cases
        if cfg["study"] == "rk2_offline" or r["case"]["policy"] in ENDPOINTS
    ]
    if {d.name for d, _ in selected} != set(cfg["parent_case_ids"]):
        raise ValueError("Parent case selection changed")
    return parent_cfg, selected



def collect_offline(adapter, cfg, case, directory):
    source = Path(cfg["parent_run"]) / "cases" / case_id(case)
    if source.name not in cfg["parent_case_ids"]:
        raise ValueError("Case was not selected from the bound parent run")
    obs, _ = load_observation(case["observation"])
    noise, key = case_noise(adapter, cfg, case)
    arrays = dict(noise=numpy(noise))
    calls = []
    parity = 0
    with np.load(source / "predictions.npz", allow_pickle=False) as parent:
        np.testing.assert_array_equal(arrays["noise"], parent["noise"])
        arrays["reference_normalized"] = parent["rk4_1024_normalized"]
        arrays["reference_actions"] = parent["rk4_1024_actions"]
        order = np.random.default_rng(key["seed"]).permutation(len(cfg["policies"]))
        for idx in order:
            p = cfg["policies"][int(idx)]
            stages = []
            name = p["name"]

            solve = FixedStepSolver(p, trace=stages.append)

            torch.cuda.synchronize()
            a, z, x, n = predict_custom(adapter, obs, noise, solve)
            torch.cuda.synchronize()
            if n != p["nfe"] or len(stages) != n:
                raise ValueError("Wrong actual RK2 NFE")
            for field, value in [("actions", a), ("normalized", z), ("latent", x)]:
                arrays[name + "_" + field] = numpy(value)
                if name in ENDPOINTS:
                    np.testing.assert_array_equal(
                        arrays[name + "_" + field], parent[name + "_" + field]
                    )
            if name in ENDPOINTS:
                parity += 1
            times = []
            for j, stage in enumerate(stages):
                for field in ("state", "velocity", "time"):
                    arrays[f"{name}_stage{j}_{field}"] = numpy(stage[field])
                times.append(float(stage["time"][0]))
            wanted = [
                v
                for t, u in zip(p["nodes"], p["nodes"][1:])
                for v in (t, t + p["alpha"] * (u - t))
            ]
            np.testing.assert_array_equal(
                np.array(times, dtype=np.float32), np.array(wanted, dtype=np.float32)
            )
            calls.append(dict(policy=name, nfe=n))
    save_arrays(directory / "predictions.npz", **arrays)
    write_json(
        directory / "record.json",
        dict(
            case=case,
            noise=key,
            calls=calls,
            endpoint_parity_checks=parity,
            parent_case_id=source.name,
        ),
    )


def collect_control(adapter, cfg, case, directory):

    try:
        collect_case(adapter, cfg, case, directory)
    except BaseException:
        # Preserve the initial arrays on a reset failure; never auto-retry until a gate passes.
        tb = sys.exc_info()[2]
        while tb:
            f = tb.tb_frame
            if f.f_code.co_name == "collect_case" and "initial" in f.f_locals:
                save_arrays(
                    directory / "failed_initial_state.npz", **f.f_locals["initial"]
                )
                formatted = f.f_locals.get("formatted")
                if formatted is not None:
                    save_arrays(
                        directory / "failed_observation.npz",
                        **observation_arrays(formatted),
                    )
            tb = tb.tb_next
        raise


def offline_analysis(path, cfg, cases):

    rows = []
    names = [p["name"] for p in policies()]
    keys = []
    errors = []
    for directory, r in cases:
        c = r["case"]
        keys.append((c["suite"], c["task"]))
        if r["endpoint_parity_checks"] != 4:
            raise ValueError("Missing exact endpoint parity")
        if r["parent_case_id"] != directory.name:
            raise ValueError("Parent mismatch")
        expected_key, seed = noise_key(
            cfg["seed"],
            c["suite"],
            c["task"],
            c["initialization"],
            c["replicate"],
            c.get("call", 0),
        )
        if r["noise"] != dict(key=expected_key, seed=seed):
            raise ValueError("Offline noise key mismatch")
        calls = {x["policy"]: x for x in r["calls"]}
        if len(calls) != 12:
            raise ValueError("Missing offline configuration")
        er = []
        with np.load(directory / "predictions.npz", allow_pickle=False) as raw:
            if any(not np.isfinite(raw[k]).all() for k in raw.files):
                raise ValueError("Nonfinite RK2 stage/output")
            for p in policies():
                name = p["name"]
                n = p["nfe"]
                alpha = p["alpha"]
                z = raw[name + "_normalized"]
                a = raw[name + "_actions"]
                if calls[name]["nfe"] != n:
                    raise ValueError("Recorded NFE mismatch")
                want = np.array(
                    [
                        v
                        for t, u in zip(p["nodes"], p["nodes"][1:])
                        for v in (t, t + alpha * (u - t))
                    ],
                    np.float32,
                )
                actual = np.array(
                    [raw[f"{name}_stage{j}_time"][0] for j in range(n)], np.float32
                )
                np.testing.assert_array_equal(actual, want)
                value = rmse(z, raw["reference_normalized"])
                er.append(value)
                stages = [raw[f"{name}_stage{j}_state"] for j in range(n)]
                rows.append(
                    dict(
                        case=directory.name,
                        suite=c["suite"],
                        task=c["task"],
                        episode=c["episode"],
                        frame=c["frame"],
                        policy=name,
                        alpha=alpha,
                        nfe=n,
                        rmse=value,
                        prefix5_rmse=rmse(z[:, :5], raw["reference_normalized"][:, :5]),
                        arm_rmse=rmse(
                            z[:, :, :6], raw["reference_normalized"][:, :, :6]
                        ),
                        gripper_rmse=rmse(
                            z[:, :, 6], raw["reference_normalized"][:, :, 6]
                        ),
                        gripper_sign_disagreement=float(
                            np.mean(
                                np.sign(a[:, :, 6])
                                != np.sign(raw["reference_actions"][:, :, 6])
                            )
                        ),
                        second_stage_abs_max=max(
                            float(abs(stages[j]).max()) for j in range(1, n, 2)
                        ),
                    )
                )
        errors.append(er)
    # Resample tasks within each suite, retaining all six paired observations per task.
    taskkeys = [(s, t) for s in SUITES for t in range(10)]
    taskmeans = np.array(
        [
            np.asarray(errors)[[j for j, k in enumerate(keys) if k == key]].mean(axis=0)
            for key in taskkeys
        ]
    )
    draws = bootstrap_indices(
        [(s, t, 0) for s, t in taskkeys], cfg["bootstrap_repeats"], cfg["seed"]
    )
    means = taskmeans.mean(axis=0)
    boot = taskmeans[draws].mean(axis=1)
    table = []
    for j, p in enumerate(policies()):
        lo, hi = interval(boot[:, j])
        table.append(
            dict(
                policy=p["name"],
                alpha=p["alpha"],
                nfe=p["nfe"],
                pairs=len(cases),
                rmse=float(means[j]),
                rmse_ci95_low=lo,
                rmse_ci95_high=hi,
            )
        )
    return dict(
        study="rk2_offline",
        mode="offline",
        pairs=len(cases),
        endpoint_parity_checks=4 * len(cases),
        table=table,
        actual_expert_calls=sum(c["nfe"] for d, r in cases for c in r["calls"]),
        reference="Disagreement with cached RK4-1024; no new reference acceptance claim",
        uncertainty="Pointwise 95% task bootstrap within suites; all six observations and all configurations retained per task",
    )




def control_analysis(path, cfg, cases):
    parent_cfg, old = parent_cases(cfg)
    allcases = old + cases
    names = [p["name"] for p in policies()]
    keys = cohort("full")
    noise_hashes = {}
    fingerprints = {}
    rows = []
    lookup = {}
    for idx, (d, r) in enumerate(allcases, 1):
        name = r["case"]["policy"]
        parent = name in ENDPOINTS
        expected = next(
            p
            for p in (parent_cfg["policies"] if parent else cfg["policies"])
            if p["name"] == name
        )
        row = validate_episode(d, r, cfg, expected, noise_hashes, fingerprints)
        row["alpha"] = next(p["alpha"] for p in policies() if p["name"] == name)
        row["nfe"] = expected["nfe"]
        row["source_run"] = str(Path(cfg["parent_run"]) if parent else path)
        row["reused"] = parent
        k = (row["suite"], row["task"], row["initialization"], name)
        if k in lookup:
            raise ValueError("Duplicate episode")
        lookup[k] = row
        rows.append(row)
        if idx % 80 == 0:
            print(f"Verified stage-placement episodes {idx}/960", flush=True)

    success = np.array(
        [[lookup[(*key, name)]["success"] for name in names] for key in keys], float
    )
    switches = np.array(
        [[lookup[(*key, name)]["switches"] for name in names] for key in keys], float
    )
    den = np.array(
        [[lookup[(*key, name)]["adjacent_steps"] for name in names] for key in keys],
        float,
    )
    draws = bootstrap_indices(keys, cfg["bootstrap_repeats"], cfg["seed"])
    table = []
    contrasts = []
    success_boot = success[draws].mean(axis=1) * 100
    switch_boot = switches[draws].sum(axis=1) / den[draws].sum(axis=1) * 100
    for col, p in enumerate(policies()):
        name = p["name"]
        sr = float(success[:, col].mean() * 100)
        lo, hi = interval(success_boot[:, col])
        rate = float(switches[:, col].sum() / den[:, col].sum() * 100)
        slo, shi = interval(switch_boot[:, col])
        episode_rates = (
            np.divide(
                switches[:, col],
                den[:, col],
                out=np.full(80, np.nan),
                where=den[:, col] > 0,
            )
            * 100
        )
        base = names.index(f"midpoint_{p['nfe']}")
        diff = (success[:, col] - success[:, base]) * 100
        dc = interval(diff[draws].mean(axis=1))
        subset = [r for r in rows if r["policy"] == name]
        table.append(
            dict(
                policy=name,
                alpha=p["alpha"],
                nfe=p["nfe"],
                successes=int(success[:, col].sum()),
                episodes=80,
                success_percent=sr,
                success_ci95_low=lo,
                success_ci95_high=hi,
                switch_percent=rate,
                switch_ci95_low=slo,
                switch_ci95_high=shi,
                episode_switch_mean_percent=float(np.nanmean(episode_rates)),
                episode_switch_median_percent=float(np.nanmedian(episode_rates)),
                episodes_with_switch_denominator=int(np.isfinite(episode_rates).sum()),
                switches=int(switches[:, col].sum()),
                adjacent_steps=int(den[:, col].sum()),
                delta_vs_midpoint_pp=float(diff.mean()),
                delta_ci95_low=dc[0],
                delta_ci95_high=dc[1],
                delta_interval_degenerate=bool(dc[0] == dc[1]),
                mean_episode_wall_seconds=float(
                    np.mean([r["episode_wall_seconds"] for r in subset])
                ),
            )
        )
    # Paired difference-in-differences: stage effect at NFE4 minus stage effect at NFE2.
    for alpha in ALPHAS[1:]:
        ix = [
            next(
                j
                for j, p in enumerate(policies())
                if p["nfe"] == b and p["alpha"] == alpha
            )
            for b in (2, 4)
        ]
        bases = [names.index(f"midpoint_{b}") for b in (2, 4)]
        v = 100 * (
            (success[:, ix[1]] - success[:, bases[1]])
            - (success[:, ix[0]] - success[:, bases[0]])
        )
        lo, hi = interval(v[draws].mean(axis=1))
        contrasts.append(
            dict(
                alpha=alpha,
                interaction_pp=float(v.mean()),
                ci95_low=lo,
                ci95_high=hi,
                degenerate=bool(lo == hi),
            )
        )
    write_csv(path / "rk2_sweep_table.csv", table)
    return dict(
        study="rk2_control",
        mode="control",
        new_episodes=len(cases),
        reused_episodes=len(old),
        episodes=len(allcases),
        hard_reset_groups_verified=len(fingerprints),
        videos_verified=len(allcases),
        matched_noise_keys=len(noise_hashes),
        table=table,
        interactions=contrasts,
        uncertainty="Pointwise 95% task bootstrap within suites, 10000 paired resamples retaining both initializations and all configurations; exploratory, not multiplicity-adjusted or equivalence evidence",
        gripper="Pooled sign-switch percentage over adjacent executed commands within episodes; signs include zero; per-episode rates also exported",
        interpretation="Alpha changes stage state, time and weights together; stage sweep alone does not isolate terminal-time causality",
    )


def analyze(path, cfg, cases):
    return (
        offline_analysis(path, cfg, cases)
        if cfg["study"] == "rk2_offline"
        else control_analysis(path, cfg, cases)
    )


def plot(path, result):
    if result["mode"] == "offline":
        return []

    panels = [
        (
            "rk2_sweep_success",
            "RK2 Stage Placement and Task Success",
            "Terminal task success (%)",
            "success",
            result["table"],
        ),
        (
            "rk2_sweep_gripper_switching",
            "RK2 Stage Placement and Gripper Switching",
            "Adjacent executed-command sign changes (%)",
            "switch",
            result["table"],
        ),
    ]
    files = []
    for stem, title, ylabel, metric, table in panels:
        fig, ax = plt.subplots(figsize=(9, 5.8))
        for b, color, marker in [(2, "#2878b5", "o"), (4, "#d56b21", "s")]:
            selected = sorted(
                [r for r in table if r["nfe"] == b], key=lambda r: r["alpha"]
            )
            x = [r["alpha"] for r in selected]
            name = metric if metric == "rmse" else metric + "_percent"
            y = np.array([r[name] for r in selected])
            lo = np.array([r[metric + "_ci95_low"] for r in selected])
            hi = np.array([r[metric + "_ci95_high"] for r in selected])
            ax.plot(x, y, marker=marker, color=color, label=f"NFE = {b}")
            ax.fill_between(x, lo, hi, color=color, alpha=0.15)
        ax.set(xlabel=r"RK2 stage parameter $\alpha$", ylabel=ylabel, title=title)
        ax.set_xticks(ALPHAS, [str(a) for a in ALPHAS])
        ax.grid(alpha=0.2)
        ax.legend()
        if metric == "success":
            ax.set_ylim(0, 100)
        if metric == "rmse":
            ax.set_yscale("log")
        fig.text(
            0.12,
            -0.01,
            "Pointwise 95% task-bootstrap intervals; exploratory. Lines connect measured configurations.",
            fontsize=9,
        )
        for suffix in ("png", "pdf"):
            f = path / (stem + "." + suffix)
            fig.savefig(f, dpi=180, bbox_inches="tight")
            files.append(f)
        plt.close(fig)
