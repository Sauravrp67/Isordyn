"""Closed-loop arm and gripper component intervention."""

import json
import shutil
import time
from pathlib import Path
import numpy as np
import torch
from robosuite.models.grippers.panda_gripper import PandaGripper
from common import (
    array_digest,
    noise_key,
    observation_digest,
    verified_cases,
    recording_path,
    save_arrays,
    write_json,
    configuration_for_run,
    video_probe,
)
from collection import (
    Video,
    case_noise,
    format_observation,
    make_environment,
    numpy,
    observation_arrays,
    physical_state,
    timed_prediction,
)
BASELINES = {"MM": "midpoint_2", "HH": "heun_2"}
SOURCE_POLICIES = {
    k: dict(name=m + "_2", solver=m, nfe=2, nodes=[1.0, 0.0])
    for k, m in [("M", "midpoint"), ("H", "heun")]
}
CONDITIONS = ("MM", "MH", "HM", "HH")
CONTRASTS = (
    ("gripper_rescue", "HM", "HH"),
    ("gripper_degradation", "MM", "MH"),
    ("arm_degradation", "MM", "HM"),
    ("arm_rescue", "MH", "HH"),
)

def policies():
    return [
        dict(
            name=n,
            kind="component_hybrid",
            arm_source=n[0],
            gripper_source=n[1],
            actual_nfe=4,
            composition="postprocessed_7d_before_libero",
            sources=SOURCE_POLICIES,
        )
        for n in ("MH", "HM")
    ]

def load_parents(cfg):
    p = Path(cfg["parent_run"])
    parent_cfg = configuration_for_run(p)
    if p.name != cfg["parent_identity"]:
        raise ValueError("Baseline run changed")
    cases = [
        (d, r)
        for d, r in verified_cases(p, parent_cfg)
        if r["case"]["policy"] in BASELINES.values()
    ]
    if {d.name for d, _ in cases} != set(cfg["parent_case_ids"]):
        raise ValueError("Baseline case selection changed")
    index = {}
    for d, r in cases:
        c = r["case"]
        key = f"{c['suite']}/{c['task']}/{c['initialization']}"
        source = "M" if c["policy"] == "midpoint_2" else "H"
        index.setdefault(key, {})[source] = d.name
    if index != cfg["baseline_case_keys"]:
        raise ValueError("Baseline mapping differs")
    return parent_cfg, cases

def combine(midpoint, heun, condition):
    if condition not in CONDITIONS:
        raise ValueError("Unknown factorial condition")
    m, h = np.asarray(midpoint), np.asarray(heun)
    if (
        m.shape != (1, 50, 7)
        or h.shape != m.shape
        or m.dtype != np.float32
        or h.dtype != m.dtype
        or not np.isfinite([m, h]).all()
    ):
        raise ValueError("Expected finite postprocessed FP32 1x50x7 chunks")
    sources = {"M": m, "H": h}
    out = np.concatenate(
        [sources[condition[0]][:, :, :6], sources[condition[1]][:, :, 6:7]], axis=-1
    )
    if np.shares_memory(out, m) or np.shares_memory(out, h):
        raise ValueError("Hybrid aliases source")
    return out

def check_action_interface(env):
    robot = env._env.env.robots[0]
    controller = robot.controller
    gripper = robot.gripper
    if (
        controller.control_dim != 6
        or not controller.use_delta
        or not controller.use_ori
        or not isinstance(gripper, PandaGripper)
        or gripper.dof != 1
        or env.action_space.shape != (7,)
    ):
        raise ValueError("Expected six OSC pose deltas and one Panda gripper command")
    # Probe a separate object, never mutate the live gripper/controller state.
    probe = PandaGripper.__new__(PandaGripper)
    for value in (-2.0, -1.0, 0.0, 1.0, 2.0):
        probe.current_action = np.zeros(2)
        result = probe.format_action(np.array([value]))
        np.testing.assert_array_equal(
            result, np.array([-1.0, 1.0]) * 0.01 * np.sign(value)
        )

def predict_sources(adapter, observation, noise, order):
    if set(order) != {"M", "H"} or len(order) != 2:
        raise ValueError("Each source exactly once")
    fingerprint = observation_digest(observation)
    saved = noise.clone()
    results = {}
    torch.cuda.synchronize()
    begin = time.perf_counter()
    for source in order:
        results[source] = timed_prediction(
            adapter, observation, noise, SOURCE_POLICIES[source]
        )
        if (
            results[source]["nfe"] != 2
            or not torch.equal(saved, noise)
            or observation_digest(observation) != fingerprint
        ):
            raise ValueError("Source NFE/noise/observation contract violated")
    torch.cuda.synchronize()
    return results, (time.perf_counter() - begin) * 1000

def baseline_records(cfg, case):
    key = f"{case['suite']}/{case['task']}/{case['initialization']}"
    result = {}
    for s, k in cfg["baseline_case_keys"][key].items():
        d = Path(cfg["parent_run"]) / "cases" / k
        if k not in cfg["parent_case_ids"]:
            raise ValueError("Case was not selected from the bound baseline")
        result[s] = (d, json.loads((d / "record.json").read_text()))
    return result

def collect_case(adapter, cfg, case, directory):
    if shutil.disk_usage(directory).free < 5 * 2**30:
        raise RuntimeError("Less than 5 GiB free")
    started = time.perf_counter()
    env = make_environment(case)
    video = None
    policy = next(p for p in policies() if p["name"] == case["policy"])
    try:
        env.init_state_id = case["initialization"]
        obs, _ = env.reset(seed=cfg["seed"])
        formatted = format_observation(env, obs)
        initial = physical_state(env)
        check_action_interface(env)
        save_arrays(directory / "initial_state.npz", **initial)
        save_arrays(
            directory / "initial_observation.npz", **observation_arrays(formatted)
        )
        fp = observation_digest(formatted)
        sp = array_digest(initial)
        parents = baseline_records(cfg, case)
        for d, r in parents.values():
            if r["initial_observation_sha256"] != fp or r["initial_state_sha256"] != sp:
                raise RuntimeError("Paired hard-reset mismatch")
        noise, key = case_noise(adapter, cfg, case, 0)
        order = ["M", "H"] if key["seed"] % 2 == 0 else ["H", "M"]
        warmup, _ = predict_sources(adapter, formatted, noise, order[::-1])
        if float(physical_state(env)["time"]) != float(initial["time"]):
            raise ValueError("Simulation advanced during inference")
        video_file = recording_path(directory)
        video_file.parent.mkdir(parents=True, exist_ok=True)
        video = Video(video_file)
        video.append(obs)
        arrays = {}
        actions = []
        states = [initial]
        flags = []
        calls = []
        limit = cfg["action_limits"][case["suite"]]
        loop_begin = time.perf_counter()
        terminal = False
        success = False
        while len(actions) < limit and not terminal:
            idx = len(calls)
            tick = len(actions)
            formatted = format_observation(env, obs)
            obs_hash = observation_digest(formatted)
            noise, key = case_noise(adapter, cfg, case, idx)
            order = ["M", "H"] if key["seed"] % 2 == 0 else ["H", "M"]
            sim_time = float(states[-1]["time"])
            sources, latency = predict_sources(adapter, formatted, noise, order)
            composed_at = time.perf_counter()
            hybrid = combine(
                sources["M"]["actions"], sources["H"]["actions"], case["policy"]
            )
            latency += (time.perf_counter() - composed_at) * 1000
            if float(physical_state(env)["time"]) != sim_time:
                raise ValueError("Simulation advanced during source prediction")
            if idx == 0:
                for source in ("M", "H"):
                    d, r = parents[source]
                    if (
                        r["calls"][0]["observation_sha256"] != obs_hash
                        or r["calls"][0]["noise"] != key
                    ):
                        raise ValueError("Initial source observation/noise differs")
                    with np.load(d / "trajectory.npz") as old:
                        np.testing.assert_array_equal(numpy(noise), old["call0_noise"])
                        for field in ("actions", "normalized", "latent"):
                            np.testing.assert_array_equal(
                                sources[source][field], old["call0_" + field]
                            )
                            np.testing.assert_array_equal(
                                sources[source][field], warmup[source][field]
                            )
            arrays[f"call{idx}_noise"] = numpy(noise)
            arrays[f"call{idx}_actions"] = hybrid
            for source in ("M", "H"):
                for field in ("actions", "normalized", "latent"):
                    arrays[f"call{idx}_{source}_{field}"] = sources[source][field]
            calls.append(
                dict(
                    tick=tick,
                    noise=key,
                    nfe=4,
                    source_order=order,
                    observation_sha256=obs_hash,
                    latency_ms=latency,
                    source_calls={
                        s: dict(
                            nfe=sources[s]["nfe"],
                            latency_ms=sources[s]["latency_ms"],
                            observation_sha256=obs_hash,
                        )
                        for s in ("M", "H")
                    },
                )
            )
            for action in hybrid[0, : min(5, limit - len(actions))]:
                obs, _, terminated, truncated, info = env.step(action.copy())
                state = physical_state(env)
                success = bool(info["is_success"])
                if bool(state["success"]) != success or not np.isclose(
                    float(state["time"]) - float(states[-1]["time"]),
                    0.05,
                    atol=1e-9,
                    rtol=0,
                ):
                    raise ValueError("Official predicate or simulator clock mismatch")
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
        loop_seconds = time.perf_counter() - loop_begin
        probe = video.close()
        video = None
        arrays["executed_actions"] = np.asarray(actions)
        for j, state in enumerate(states):
            for k, v in state.items():
                arrays[f"step{j}_{k}"] = v
        save_arrays(directory / "trajectory.npz", **arrays)
        core = env._env.env
        objects = {
            k: np.asarray(v).astype(int).reshape(-1).tolist()
            for k, v in core.obj_body_id.items()
        }
        record = dict(
            case=case,
            policy=policy,
            success=success,
            end_reason="success"
            if success
            else "terminated"
            if flags[-1]["terminated"]
            else "truncated"
            if flags[-1]["truncated"]
            else "timeout",
            completion_step=len(actions) if success else None,
            censored=not success,
            actions=len(actions),
            action_limit=limit,
            execution_horizon=5,
            calls=calls,
            nfe=4 * len(calls),
            warmup_nfe=4,
            flags=flags,
            video=probe,
            initial_observation_sha256=fp,
            initial_state_sha256=sp,
            final_predicates=states[-1]["predicates"].tolist(),
            first_call_source_parity_checks=2,
            reverse_order_warmup_checks=2,
            object_body_ids=objects,
            mean_latency_ms=float(np.mean([c["latency_ms"] for c in calls])),
            p95_latency_ms=float(np.percentile([c["latency_ms"] for c in calls], 95)),
            control_loop_seconds=loop_seconds,
            episode_wall_seconds=time.perf_counter() - started,
            recording=str(video_file.relative_to(directory.parent.parent)),
            video_bytes=video_file.stat().st_size,
        )
        write_json(directory / "record.json", record)
        print(
            f"  {case['suite']}/{case['task']}/init{case['initialization']} {case['policy']}: {record['end_reason']}, {len(actions)} actions, {len(calls)} hybrid calls, {record['episode_wall_seconds']:.1f}s, MP4 verified",
            flush=True,
        )
    finally:
        if video is not None:
            video.abort()
        env.close()

def validate_hybrid(directory, r, cfg, noise_hashes, fingerprints):
    c = r["case"]
    key = (c["suite"], c["task"], c["initialization"])
    n = r["actions"]
    calls = r["calls"]
    condition = c["policy"]
    p = next(p for p in policies() if p["name"] == condition)
    if (
        r["policy"] != p
        or r["action_limit"] != cfg["action_limits"][c["suite"]]
        or r["execution_horizon"] != 5
        or not 1 <= n <= r["action_limit"]
        or len(calls) != (n + 4) // 5
        or len(r["flags"]) != n
        or r["nfe"] != 4 * len(calls)
        or r["warmup_nfe"] != 4
        or r["first_call_source_parity_checks"] != 2
        or r["reverse_order_warmup_checks"] != 2
    ):
        raise ValueError("Hybrid protocol mismatch")
    fp = (r["initial_observation_sha256"], r["initial_state_sha256"])
    if key in fingerprints and fingerprints[key] != fp:
        raise ValueError("Cross-condition reset mismatch")
    fingerprints[key] = fp
    with np.load(directory / "initial_state.npz") as initial:
        if array_digest(dict(initial)) != fp[1]:
            raise ValueError("Initial physical hash mismatch")
    with np.load(directory / "initial_observation.npz") as initial:
        if array_digest(dict(initial)) != fp[0]:
            raise ValueError("Initial observation hash mismatch")
    parents = baseline_records(cfg, c)
    with np.load(directory / "trajectory.npz", allow_pickle=False) as raw:
        a = raw["executed_actions"]
        if a.shape != (n, 7):
            raise ValueError("Executed shape mismatch")
        for j, call in enumerate(calls):
            nk, seed = noise_key(cfg["seed"], *key, c["replicate"], j)
            order = ["M", "H"] if seed % 2 == 0 else ["H", "M"]
            if (
                call["noise"] != dict(key=nk, seed=seed)
                or call["tick"] != 5 * j
                or call["nfe"] != 4
                or call["source_order"] != order
            ):
                raise ValueError("Hybrid key/order/count mismatch")
            nh = array_digest(dict(noise=raw[f"call{j}_noise"]))
            nk = (*key, j)
            if nk in noise_hashes and noise_hashes[nk] != nh:
                raise ValueError("Cross-condition noise bytes differ")
            noise_hashes[nk] = nh
            expected = combine(
                raw[f"call{j}_M_actions"], raw[f"call{j}_H_actions"], condition
            )
            np.testing.assert_array_equal(expected, raw[f"call{j}_actions"])
            np.testing.assert_array_equal(
                a[5 * j : min(n, 5 * j + 5)], expected[0, : min(5, n - 5 * j)]
            )
            for source in ("M", "H"):
                sc = call["source_calls"][source]
                if (
                    sc["nfe"] != 2
                    or sc["observation_sha256"] != call["observation_sha256"]
                    or not np.isfinite(sc["latency_ms"])
                    or sc["latency_ms"] <= 0
                ):
                    raise ValueError("Source observation/NFE/latency mismatch")
                for field, shape in [
                    ("actions", (1, 50, 7)),
                    ("normalized", (1, 50, 7)),
                    ("latent", (1, 50, 32)),
                ]:
                    value = raw[f"call{j}_{source}_{field}"]
                    if value.shape != shape or not np.isfinite(value).all():
                        raise ValueError("Invalid source prediction")
                if j == 0:
                    d, old = parents[source]
                    if (
                        old["calls"][0]["observation_sha256"]
                        != call["observation_sha256"]
                        or old["calls"][0]["noise"] != call["noise"]
                    ):
                        raise ValueError("Initial baseline source mismatch")
                    with np.load(d / "trajectory.npz") as baseline:
                        for field in ("actions", "normalized", "latent"):
                            np.testing.assert_array_equal(
                                raw[f"call0_{source}_{field}"],
                                baseline["call0_" + field],
                            )
            if call["latency_ms"] + 1e-6 < sum(
                v["latency_ms"] for v in call["source_calls"].values()
            ):
                raise ValueError("Hybrid latency cannot exclude source costs")
        for j, flag in enumerate(r["flags"]):
            if bool(raw[f"step{j + 1}_success"]) != flag["success"] or (
                j < n - 1 and any(flag.values())
            ):
                raise ValueError("Terminal trace mismatch")
        if not np.allclose(
            np.diff([float(raw[f"step{j}_time"]) for j in range(n + 1)]),
            0.05,
            atol=1e-9,
            rtol=0,
        ):
            raise ValueError("Simulator clock mismatch")
        if (
            bool(raw[f"step{n}_success"]) != r["success"]
            or raw[f"step{n}_predicates"].tolist() != r["final_predicates"]
        ):
            raise ValueError("Final predicate mismatch")
    last = r["flags"][-1]
    reason = (
        "success"
        if r["success"]
        else "terminated"
        if last["terminated"]
        else "truncated"
        if last["truncated"]
        else "timeout"
    )
    if (
        r["end_reason"] != reason
        or (reason == "timeout" and n != r["action_limit"])
        or r["censored"] == r["success"]
        or r["completion_step"] != (n if r["success"] else None)
    ):
        raise ValueError("Outcome/censoring mismatch")
    if (
        video_probe(recording_path(directory, r)) != r["video"]
        or int(r["video"]["nb_read_frames"]) != n + 1
    ):
        raise ValueError("MP4 mismatch")
    lat = np.array([x["latency_ms"] for x in calls])
    if (
        not np.isfinite(lat).all()
        or (lat <= 0).any()
        or not np.isclose(lat.mean(), r["mean_latency_ms"])
        or not np.isclose(np.percentile(lat, 95), r["p95_latency_ms"])
    ):
        raise ValueError("Latency summary mismatch")
    return dict(
        suite=key[0],
        task=key[1],
        initialization=key[2],
        policy=condition,
        success=int(r["success"]),
        actions=n,
        policy_calls=len(calls),
        mean_latency_ms=float(lat.mean()),
        p95_latency_ms=float(np.percentile(lat, 95)),
        episode_wall_seconds=r["episode_wall_seconds"],
        end_reason=reason,
        case=directory.name,
    )

