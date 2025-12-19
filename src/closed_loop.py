"""Exploratory paired closed-loop evaluation; one atomic case and MP4 per episode."""

import json
import shutil
import time
from pathlib import Path
import numpy as np
import torch
from common import (
    array_digest, interval, observation_digest, paired_counts,
    task_bootstrap_indices as bootstrap_indices,
    write_csv, write_json, video_probe,
)
from common import save_figure
from common import recording_path, save_arrays
from collection import (
    Video, cohort,
    make_environment, format_observation, case_noise, timed_prediction, numpy,
    physical_state,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def collect_case(
    adapter, cfg, case, directory, *, prediction_fn=None, warmup_hook=None
):
    if shutil.disk_usage(directory).free < 5 * 2**30:
        raise RuntimeError("Less than 5 GiB free; stop before another episode")
    if prediction_fn is not None:
        timed_prediction = prediction_fn
    preflight = None
    started = time.perf_counter()
    env = make_environment(case)
    video = None
    policy = next(p for p in cfg["policies"] if p["name"] == case["policy"])
    try:
        env.init_state_id = case["initialization"]
        obs, _ = env.reset(seed=cfg["seed"])
        formatted = format_observation(env, obs)
        initial = physical_state(env)
        initial_hash = observation_digest(formatted)
        state_hash = array_digest(initial)
        # Check paired hard resets before any candidate action is executed, including resumes.
        roots = [directory.parent]
        if cfg.get("reset_reference_run"):
            roots.append(Path(cfg["reset_reference_run"]) / "cases")
        for other in (f for root in roots for f in root.glob("*/record.json")):
            if other.parent == directory:
                continue
            old = json.loads(other.read_text())
            c = old["case"]
            if (c["suite"], c["task"], c["initialization"]) == (
                case["suite"],
                case["task"],
                case["initialization"],
            ):
                if (
                    old["initial_observation_sha256"] != initial_hash
                    or old["initial_state_sha256"] != state_hash
                ):
                    raise RuntimeError("Paired hard-reset state/observation mismatch")
        save_arrays(directory / "initial_state.npz", **initial)
        # One unmeasured warmup per episode; explicit noise does not advance the keyed sequence.
        noise, _ = case_noise(adapter, cfg, case, 0)
        saved = noise.clone()
        warmup = timed_prediction(adapter, formatted, noise, policy)
        if warmup_hook is not None:
            preflight = warmup_hook(env, formatted, noise, warmup)
        if not torch.equal(noise, saved):
            raise RuntimeError("Warmup mutated noise")
        video_file = recording_path(directory)
        video_file.parent.mkdir(parents=True, exist_ok=True)
        video = Video(video_file)
        video.append(obs)
        arrays = {}
        calls = []
        actions = []
        flags = []
        states = [initial]
        limit = cfg["action_limits"][case["suite"]]
        loop_start = time.perf_counter()
        terminal = False
        success = False
        while len(actions) < limit and not terminal:
            tick = len(actions)
            idx = len(calls)
            formatted = format_observation(env, obs)
            noise, key = case_noise(adapter, cfg, case, idx)
            saved = noise.clone()
            pred = timed_prediction(adapter, formatted, noise, policy)
            if not torch.equal(noise, saved):
                raise RuntimeError("Policy mutated keyed noise")
            if any(
                not np.isfinite(pred[f]).all()
                for f in ("actions", "normalized", "latent")
            ):
                raise ValueError("Nonfinite prediction")
            arrays[f"call{idx}_noise"] = numpy(noise)
            for f in ("actions", "normalized", "latent"):
                arrays[f"call{idx}_{f}"] = pred[f]
            for f, value in pred.get("diagnostic_trace", {}).items():
                arrays[f"call{idx}_diagnostic_{f}"] = value
            calls.append(
                dict(
                    tick=tick,
                    noise=key,
                    nfe=pred["nfe"],
                    latency_ms=pred["latency_ms"],
                    observation_sha256=observation_digest(formatted),
                )
            )
            for action in pred["actions"][0, : min(5, limit - len(actions))]:
                obs, _, terminated, truncated, info = env.step(action.copy())
                state = physical_state(env)
                success = bool(info["is_success"])
                if bool(state["success"]) != success:
                    raise ValueError(
                        "Official predicate disagrees with wrapper success"
                    )
                if not np.isclose(
                    float(state["time"]) - float(states[-1]["time"]),
                    0.05,
                    rtol=0,
                    atol=1e-9,
                ):
                    raise ValueError(
                        "Simulator clock did not advance one control action"
                    )
                actions.append(action.copy())
                states.append(state)
                video.append(obs)
                flags.append(
                    dict(
                        success=success,
                        terminated=bool(terminated),
                        truncated=bool(truncated),
                    )
                )
                terminal = bool(success or terminated or truncated)
                if terminal:
                    break
        loop_seconds = time.perf_counter() - loop_start
        probe = video.close()
        video = None
        arrays["executed_actions"] = np.asarray(actions)
        for j, state in enumerate(states):
            for k, v in state.items():
                arrays[f"step{j}_{k}"] = v
        save_arrays(directory / "trajectory.npz", **arrays)
        end_reason = (
            "success"
            if success
            else "terminated"
            if flags[-1]["terminated"]
            else "truncated"
            if flags[-1]["truncated"]
            else "timeout"
        )
        lat = [c["latency_ms"] for c in calls]
        record = dict(
            case=case,
            policy=policy,
            success=success,
            end_reason=end_reason,
            completion_step=len(actions) if success else None,
            censored=not success,
            actions=len(actions),
            action_limit=limit,
            execution_horizon=5,
            calls=calls,
            nfe=sum(c["nfe"] for c in calls),
            warmup_nfe=policy["nfe"],
            flags=flags,
            initial_observation_sha256=initial_hash,
            initial_state_sha256=state_hash,
            final_predicates=states[-1]["predicates"].tolist(),
            video=probe,
            mean_latency_ms=float(np.mean(lat)),
            p95_latency_ms=float(np.percentile(lat, 95)),
            control_loop_seconds=loop_seconds,
            episode_wall_seconds=time.perf_counter() - started,
            recording=str(video_file.relative_to(directory.parent.parent)),
            video_bytes=video_file.stat().st_size,
        )
        if preflight is not None:
            record["preflight"] = preflight
        write_json(directory / "record.json", record)
        print(
            f"  {case['suite']}/{case['task']}/init{case['initialization']} {case['policy']}: {end_reason}, "
            f"{len(actions)} actions, {len(calls)} calls, {record['episode_wall_seconds']:.1f}s, MP4 verified",
            flush=True,
        )
    finally:
        if video is not None:
            video.abort()
        env.close()


def analyze(path, cfg, cases):
    keys = cohort(cfg["phase"])
    names = [p["name"] for p in cfg["policies"]]
    outcomes = np.full((len(keys), 12), -1, dtype=int)
    rows = []
    latencies = {n: [] for n in names}
    fingerprints = {}
    for directory, r in cases:
        c = r["case"]
        name = c["policy"]
        key = (c["suite"], c["task"], c["initialization"])
        idx = keys.index(key)
        col = names.index(name)
        if outcomes[idx, col] != -1:
            raise ValueError("Duplicate episode")
        p = cfg["policies"][col]
        n = r["actions"]
        calls = r["calls"]
        limit = cfg["action_limits"][c["suite"]]
        if (
            r["policy"] != p
            or r["action_limit"] != limit
            or r["execution_horizon"] != 5
            or not 1 <= n <= limit
        ):
            raise ValueError("Episode protocol mismatch")
        if (
            len(calls) != (n + 4) // 5
            or len(r["flags"]) != n
            or r["nfe"] != len(calls) * p["nfe"]
            or r["warmup_nfe"] != p["nfe"]
        ):
            raise ValueError("Episode workload mismatch")
        with np.load(directory / "initial_state.npz", allow_pickle=False) as z:
            if array_digest(dict(z)) != r["initial_state_sha256"]:
                raise ValueError("Initial state hash mismatch")
        fp = (r["initial_observation_sha256"], r["initial_state_sha256"])
        if key in fingerprints and fingerprints[key] != fp:
            raise ValueError("Paired reset mismatch")
        fingerprints[key] = fp
        with np.load(directory / "trajectory.npz", allow_pickle=False) as raw:
            executed = raw["executed_actions"]
            if executed.shape != (n, 7):
                raise ValueError("Invalid action trace")
            for j, call in enumerate(calls):
                k, seed = noise_key(cfg["seed"], *key, c["replicate"], j)
                if (
                    call["noise"] != dict(key=k, seed=seed)
                    or call["nfe"] != p["nfe"]
                    or call["tick"] != 5 * j
                ):
                    raise ValueError("Noise/NFE/request mismatch")
                np.testing.assert_array_equal(
                    executed[5 * j : min(n, 5 * j + 5)],
                    raw[f"call{j}_actions"][0, : min(5, n - 5 * j)],
                )
            times = [float(raw[f"step{j}_time"]) for j in range(n + 1)]
            if not np.allclose(np.diff(times), 0.05, atol=1e-9, rtol=0):
                raise ValueError("Physical clock mismatch")
            for j, f in enumerate(r["flags"]):
                if bool(raw[f"step{j + 1}_success"]) != f["success"]:
                    raise ValueError("Success trace mismatch")
                if j < n - 1 and any(f.values()):
                    raise ValueError("Episode continued after termination")
            if (
                bool(raw[f"step{n}_success"]) != r["success"]
                or raw[f"step{n}_predicates"].tolist() != r["final_predicates"]
            ):
                raise ValueError("Terminal outcome mismatch")
            if any(not np.isfinite(raw[k]).all() for k in raw.files):
                raise ValueError("Nonfinite saved arrays")
        success = bool(r["success"])
        last = r["flags"][-1]
        reason = (
            "success"
            if success
            else "terminated"
            if last["terminated"]
            else "truncated"
            if last["truncated"]
            else "timeout"
        )
        if (
            r["end_reason"] != reason
            or (reason == "timeout" and n != limit)
            or r["censored"] == success
            or r["completion_step"] != (n if success else None)
        ):
            raise ValueError("Outcome/censoring mismatch")
        probe = video_probe(recording_path(directory, r))
        if probe != r["video"] or int(probe["nb_read_frames"]) != n + 1:
            raise ValueError("Video mismatch")
        lat = np.array([call["latency_ms"] for call in calls])
        if not np.isfinite(lat).all() or np.min(lat) <= 0:
            raise ValueError("Invalid latency")
        if not np.isclose(lat.mean(), r["mean_latency_ms"]) or not np.isclose(
            np.percentile(lat, 95), r["p95_latency_ms"]
        ):
            raise ValueError("Latency summary mismatch")
        outcomes[idx, col] = success
        latencies[name].extend(lat.tolist())
        rows.append(
            dict(
                suite=key[0],
                task=key[1],
                initialization=key[2],
                policy=name,
                nfe=p["nfe"],
                success=success,
                actions=n,
                policy_calls=len(calls),
                expert_evaluations=r["nfe"],
                end_reason=reason,
                completion_step=r["completion_step"],
                censored=r["censored"],
                mean_latency_ms=float(lat.mean()),
                p95_latency_ms=float(np.percentile(lat, 95)),
                episode_wall_seconds=r["episode_wall_seconds"],
                video_bytes=r["video_bytes"],
                case=directory.name,
            )
        )
    if np.any(outcomes < 0):
        raise ValueError("Incomplete solver pairing")
    draws = bootstrap_indices(keys, cfg["bootstrap_repeats"], cfg["seed"])
    table = []
    contrasts = []
    for col, p in enumerate(cfg["policies"]):
        name = p["name"]
        y = outcomes[:, col]
        b = p["nfe"]
        baseline = outcomes[:, names.index(f"euler_{b}")]
        sr_ci = interval(y[draws].mean(axis=1) * 100)
        delta = y - baseline
        delta_ci = interval(delta[draws].mean(axis=1) * 100)
        subset = [r for r in rows if r["policy"] == name]
        is_euler = p["solver"] == "euler"
        row = dict(
            policy=name,
            nfe=b,
            successes=int(y.sum()),
            episodes=len(y),
            success_percent=float(y.mean() * 100),
            success_ci95_low=sr_ci[0],
            success_ci95_high=sr_ci[1],
            mean_inference_ms=float(np.mean(latencies[name])),
            p95_inference_ms=float(np.percentile(latencies[name], 95)),
            episode_weighted_mean_inference_ms=float(
                np.mean([r["mean_latency_ms"] for r in subset])
            ),
            mean_episode_actions=float(np.mean([r["actions"] for r in subset])),
            policy_calls=sum(r["policy_calls"] for r in subset),
            mean_episode_wall_seconds=float(
                np.mean([r["episode_wall_seconds"] for r in subset])
            ),
            delta_success_pp=None if is_euler else float(delta.mean() * 100),
            delta_ci95_low=None if is_euler else delta_ci[0],
            delta_ci95_high=None if is_euler else delta_ci[1],
            bootstrap_degenerate=bool(delta_ci[0] == delta_ci[1])
            if not is_euler
            else None,
            primary_contrast=name in cfg["primary_contrasts"],
        )
        table.append(row)
        if not is_euler:
            contrasts.append(
                dict(
                    policy=name,
                    nfe=b,
                    delta_pp=float(delta.mean() * 100),
                    ci95_low=delta_ci[0],
                    ci95_high=delta_ci[1],
                    **paired_counts(y, baseline),
                    bootstrap_degenerate=bool(delta_ci[0] == delta_ci[1]),
                    primary=name in cfg["primary_contrasts"],
                )
            )
    write_csv(path / "closed_loop_table.csv", table)
    result = dict(
        study="closed_loop_success",
        phase=cfg["phase"],
        episodes=len(rows),
        paired_cases=len(keys),
        table=table,
        contrasts=contrasts,
        hard_reset_groups_verified=len(fingerprints),
        videos_verified=len(rows),
        control_steps=sum(r["actions"] for r in rows),
        policy_calls=sum(r["policy_calls"] for r in rows),
        video_bytes=sum(r["video_bytes"] for r in rows),
        episode_wall_seconds=sum(r["episode_wall_seconds"] for r in rows),
        uncertainty="Exploratory pointwise percentile 95% bootstrap, 10000 task resamples within suites; both initializations and all solvers retained. No significance tests, simultaneous claims, equivalence claims, or unseen-task guarantees. Degenerate intervals cannot establish certainty.",
        latency="Primary latency pools measured calls; episode-weighted mean is also exported. Warmup excluded from prediction latency but included in wall time.",
        video="One initial frame plus every executed action; 20 fps simulation time, not wall time; agent camera left, wrist right.",
        scope="Frozen checkpoint, 40 fixed tasks, two previously inspected initializations; exploratory terminal success, not confirmation or equivalence.",
    )
    return result


def plot(path, result):

    labels = dict(
        euler="Euler",
        ab2="AB2",
        midpoint="Midpoint",
        heun="Heun",
        power_half="Power-half",
        power_two="Power-two",
    )
    colors = dict(zip(METHODS, plt.get_cmap("tab10").colors[:6]))
    files = []

    fig, ax = plt.subplots(figsize=(10, 6))
    for row in result["table"]:
        method = row["policy"].rsplit("_", 1)[0]
        x = row["mean_inference_ms"]
        y = row["success_percent"]
        ax.errorbar(
            x,
            y,
            yerr=[
                [max(0, y - row["success_ci95_low"])],
                [max(0, row["success_ci95_high"] - y)],
            ],
            fmt="o" if row["nfe"] == 2 else "s",
            color=colors[method],
            capsize=3,
            label=f"{labels[method]}-{row['nfe']}",
        )
    ax.set(
        xlabel="Mean action-chunk inference latency (ms)",
        ylabel="Terminal task success (%)",
        ylim=(-3, 103),
        title="Closed-Loop Task Success versus Inference Latency",
    )
    ax.grid(alpha=0.2)
    ax.legend(ncol=2, fontsize=9, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.text(
        0.12,
        -0.015,
        "Pointwise task-stratified 95% bootstrap intervals. Exploratory; no equivalence claim.",
        fontsize=9,
    )
    files.extend(save_figure(path, fig, "closed_loop_success_latency", plt))
    fig, ax = plt.subplots(figsize=(10, 6))
    rows = result["contrasts"]
    for i, r in enumerate(rows):
        method = r["policy"].rsplit("_", 1)[0]
        x = r["delta_pp"]
        ax.errorbar(
            x,
            i,
            xerr=[[max(0, x - r["ci95_low"])], [max(0, r["ci95_high"] - x)]],
            fmt="o",
            capsize=4,
            color=colors[method],
            mfc="white" if r["bootstrap_degenerate"] else colors[method],
        )
        ax.text(
            1.02,
            i,
            f"{r['n10']} / {r['n01']}",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=9,
        )
    ax.set_yticks(
        range(len(rows)),
        [
            f"{labels[r['policy'].rsplit('_', 1)[0]]}-{r['nfe']} − Euler-{r['nfe']}"
            for r in rows
        ],
    )
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=1)
    ax.grid(axis="x", alpha=0.2)
    ax.set(
        xlabel="Paired success difference (percentage points)",
        title="Solver Success Differences at Matched NFE",
    )
    ax.text(1.02, 1.03, "Wins / losses", transform=ax.transAxes, fontsize=9)
    fig.text(
        0.12,
        -0.015,
        "Pointwise 95% task bootstrap. Hollow markers: degenerate interval; not evidence of equivalence.",
        fontsize=9,
    )
    files.extend(save_figure(path, fig, "closed_loop_paired_success", plt))
    return files
