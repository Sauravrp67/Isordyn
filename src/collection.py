"""Shared collection routines for numerical and LIBERO experiments."""

from pathlib import Path
import os
import shutil
import subprocess
import time
import numpy as np
import torch
from setup_assets import load_observation
from policy import integrate, grid_nodes
from policy import predict_custom
from common import SUITES, case_id, noise_key, save_arrays, video_probe, write_json

LIBERO_CONFIG = Path(os.environ.get(
    "LIBERO_CONFIG_PATH", Path(__file__).resolve().parents[1] / "models/libero"
))
if (LIBERO_CONFIG / "config.yaml").is_file():
    from lerobot.envs.utils import preprocess_observation
    from lerobot.processor.env_processor import LiberoProcessorStep
    from lerobot.envs.libero import LiberoEnv
    from libero.libero import benchmark


def numpy(x):
    return x.detach().cpu().numpy().copy()


class FixedStepSolver:
    def __init__(self, policy, events=None, trace=None):
        self.policy = policy
        self.events = events
        self.trace = trace

    def __call__(self, velocity, state):
        if self.events:
            self.events[0].record()
        policy = self.policy
        result = integrate(
            velocity,
            state,
            policy["nfe"],
            policy["solver"],
            nodes=policy["nodes"],
            **({"alpha": policy["alpha"]} if "alpha" in policy else {}),
            trace=self.trace,
        )
        if self.events:
            self.events[1].record()
        return result


def capture_candidate(velocity, initial, policy):
    stages = []
    endpoint = integrate(
        velocity,
        initial,
        policy["nfe"],
        policy["solver"],
        nodes=policy["nodes"],
        trace=stages.append,
    )
    if any(stage["stage"] != 0 for stage in stages):
        raise ValueError("Expected one-stage Euler schedule")
    times = [float(stage["time"][0]) for stage in stages]
    if times != policy["nodes"][:-1]:
        raise ValueError("Actual candidate stage times differ from manifest")
    states = [stage["state"] for stage in stages]
    return endpoint, torch.stack(states + [endpoint.clone()])


class CandidateTrajectorySolver:
    def __init__(self, policy):
        self.policy = policy
        self.states = None

    def __call__(self, velocity, initial):
        endpoint, self.states = capture_candidate(velocity, initial, self.policy)
        return endpoint


def timed_prediction(adapter, observation, noise, policy, measure_expert=False):
    events = (
        [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        if measure_expert
        else None
    )

    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    solver = FixedStepSolver(policy, events)
    a, z, latent, count = predict_custom(adapter, observation, noise, solver)
    result = dict(actions=numpy(a), normalized=numpy(z), latent=numpy(latent))
    torch.cuda.synchronize()
    result["latency_ms"] = (time.perf_counter_ns() - begin) / 1e6
    if events:
        result["expert_integration_ms"] = events[0].elapsed_time(events[1])
    result["nfe"] = count
    if count != policy["nfe"]:
        raise RuntimeError("Actual NFE differs from requested budget")
    return result


def case_noise(adapter, cfg, case, call=None):
    key, seed = noise_key(
        cfg["seed"],
        case["suite"],
        case["task"],
        case["initialization"],
        case["replicate"],
        case.get("call", 0) if call is None else call,
    )
    return adapter.noise(seed), dict(key=key, seed=seed)


def numerical_case(adapter, cfg, case, directory):
    started = time.perf_counter()
    source = Path(case["observation"])
    if not source.is_file():
        raise FileNotFoundError(source)
    observation, demo = load_observation(source)
    if observation["task"] != case["task_language"] or demo is None or len(demo) < 50:
        raise ValueError("Task language or valid demonstration action horizon mismatch")
    noise, noise_record = case_noise(adapter, cfg, case)
    arrays = dict(noise=numpy(noise), demonstration_actions=np.asarray(demo))
    calls = []
    # Separate functional gate for the unchanged upstream arithmetic contract.
    for n in (2, 4):
        upstream_a, upstream_z = adapter.predict(observation, n, noise)
        a, z, _, count = predict_custom(
            adapter, observation, noise, lambda v, x: integrate(v, x, n, "euler")
        )
        torch.testing.assert_close(a, upstream_a, rtol=0, atol=0)
        torch.testing.assert_close(z, upstream_z, rtol=0, atol=0)
        arrays[f"upstream_{n}_actions"], arrays[f"legacy_euler_{n}_actions"] = (
            numpy(upstream_a),
            numpy(a),
        )
        calls.extend(
            [
                dict(policy=f"upstream_{n}", nfe=n, latency_ms=None),
                dict(policy=f"legacy_euler_{n}", nfe=count, latency_ms=None),
            ]
        )
    for policy in cfg["policies"]:
        for _ in range(cfg.get("warmups", 1)):
            timed_prediction(
                adapter, observation, noise, policy, cfg.get("measure_expert", False)
            )
    # Pair order is keyed independently of global RNG and independent of resume.
    rng = np.random.default_rng(noise_record["seed"])
    schedule = [
        (repeat, rank, int(i))
        for repeat in range(cfg.get("timing_repeats", 1))
        for rank, i in enumerate(rng.permutation(len(cfg["policies"])))
    ]
    for repeat, rank, i in schedule:
        policy = cfg["policies"][i]
        result = timed_prediction(
            adapter, observation, noise, policy, cfg.get("measure_expert", False)
        )
        calls.append(
            dict(
                policy=policy["name"],
                nfe=result["nfe"],
                latency_ms=result["latency_ms"],
                repeat=repeat,
                order=rank,
            )
        )
        if cfg.get("measure_expert"):
            calls[-1]["expert_integration_ms"] = result["expert_integration_ms"]
        for field in ("actions", "normalized", "latent"):
            key = policy["name"] + "_" + field
            if repeat:
                np.testing.assert_array_equal(arrays[key], result[field])
            else:
                arrays[key] = result[field]
        if cfg.get("stage_traces", False) and repeat == 0:
            stages = []
            a, _, _, nfe = predict_custom(
                adapter,
                observation,
                noise,
                lambda v, x: integrate(
                    v,
                    x,
                    policy["nfe"],
                    policy["solver"],
                    nodes=policy["nodes"],
                    trace=stages.append,
                ),
            )
            np.testing.assert_array_equal(numpy(a), result["actions"])
            for j, stage in enumerate(stages):
                for field in ("state", "velocity", "time"):
                    arrays[f"trace_{policy['name']}_{j}_{field}"] = numpy(stage[field])
            calls.append(
                dict(policy=policy["name"] + "_trace", nfe=nfe, latency_ms=None)
            )
    ref = cfg["reference"]
    validate_reference = case.get("reference_validation", True)
    budgets = ref["rk4_nfe"] if validate_reference else [ref["rk4_nfe"][-1]]
    for n in budgets:
        a, z, latent, count = predict_custom(
            adapter,
            observation,
            noise,
            lambda v, x: integrate(v, x, n, "rk4", nodes=grid_nodes(n, "rk4")),
        )
        for field, value in [("actions", a), ("normalized", z), ("latent", latent)]:
            arrays[f"rk4_{n}_{field}"] = numpy(value)
        calls.append(dict(policy=f"rk4_{n}", nfe=count, latency_ms=None))
        print(f"  RK4 {n} complete ({time.perf_counter() - started:.1f}s)", flush=True)
    record = dict(
        case=case,
        noise=noise_record,
        calls=calls,
        upstream_parity="exact actions and normalized outputs at Euler2/4 using legacy constant-dt arithmetic",
        reference_validation_attempted=validate_reference,
    )
    save_arrays(directory / "predictions.npz", **arrays)
    elapsed = time.perf_counter() - started
    print(f"  RK4 refinements recorded; case {elapsed:.1f}s", flush=True)
    write_json(directory / "record.json", record)


def format_observation(env, observation):
    result = LiberoProcessorStep().observation(
        preprocess_observation(batched(observation))
    )
    result["task"] = env.task_description
    return result


def batched(value):
    if isinstance(value, dict):
        return {key: batched(item) for key, item in value.items()}
    return value[None] if isinstance(value, np.ndarray) else value


def observation_arrays(observation):
    return {
        k: np.array(v) if isinstance(v, str) else numpy(v)
        for k, v in observation.items()
    }


def make_environment(case):
    suite = benchmark.get_benchmark_dict()[case["suite"]]()
    if case["initialization"] >= len(suite.get_task_init_states(case["task"])):
        raise ValueError("Initialization does not exist (wrapping is forbidden)")
    return LiberoEnv(
        suite,
        case["task"],
        case["suite"],
        obs_type="pixels_agent_pos",
        observation_width=256,
        observation_height=256,
        init_states=True,
        episode_index=case["initialization"],
        control_freq=20,
        num_steps_wait=10,
        hard_reset=True,
    )


def uniform(n):
    return dict(name=f"euler_{n}", solver="euler", nfe=n, nodes=grid_nodes(n, "euler"))


def physical_state(env):
    """Return robot, object, contact and task-predicate state from LIBERO."""
    core = env._env.env
    data = core.sim.data
    contacts = sorted(
        set(
            tuple(sorted((int(contact.geom1), int(contact.geom2))))
            for contact in data.contact[: data.ncon]
        )
    )
    robot = core.robots[0]
    return dict(
        qpos=data.qpos.copy(),
        qvel=data.qvel.copy(),
        ctrl=data.ctrl.copy(),
        body_position=data.body_xpos.copy(),
        body_quaternion=data.body_xquat.copy(),
        robot_position=data.site_xpos[robot.eef_site_id].copy(),
        robot_rotation=data.site_xmat[robot.eef_site_id].copy(),
        gripper_qpos=data.qpos[robot._ref_gripper_joint_pos_indexes].copy(),
        contacts=np.asarray(contacts, dtype=np.int64).reshape(-1, 2),
        predicates=np.asarray(
            [core._eval_predicate(p) for p in core.parsed_problem["goal_state"]],
            dtype=np.bool_,
        ),
        success=np.array(core._check_success(), dtype=np.bool_),
        time=np.array(data.time),
    )


def rollout_immediate(
    env, adapter, cfg, case, observation, policy, limit, start_call=0
):
    """Synchronous zero-delay receding-horizon controller; retains failed/capped runs."""
    requests, actions, physical = [], [], []
    terminal, success, nfe = False, False, 0
    while len(actions) < limit and not terminal:
        call = start_call + len(requests)
        formatted = format_observation(env, observation)
        noise, key = case_noise(adapter, cfg, case, call)
        result = timed_prediction(adapter, formatted, noise, policy)
        nfe += result["nfe"]
        requests.append(
            dict(
                tick=len(actions),
                observation=formatted,
                noise=numpy(noise),
                noise_record=key,
                prediction=result,
                physical=physical_state(env),
            )
        )
        for a in result["actions"][
            0, : min(cfg["execution_horizon"], limit - len(actions))
        ]:
            observation, _, terminated, truncated, info = env.step(a.copy())
            actions.append(a.copy())
            physical.append(physical_state(env))
            terminal, success = bool(terminated or truncated), bool(info["is_success"])
            if terminal:
                break
    return dict(
        requests=requests,
        actions=np.asarray(actions),
        physical=physical,
        success=success,
        terminal=terminal,
        capped=not terminal,
        nfe=nfe,
    )


def collect_trajectory_case(adapter, cfg, case, directory):
    begin = time.perf_counter()
    key = case_id(case)
    source = Path(cfg["parent_run"]) / "cases" / key
    if key not in cfg["parent_case_ids"]:
        raise ValueError("Case was not selected from the bound parent run")
    for original, target in [
        ("trajectory.npz", "reference_trajectory.npz"),
        ("parent_outputs.npz", "parent_outputs.npz"),
    ]:
        shutil.copyfile(source / original, directory / target)
    obs, _ = load_observation(case["observation"])
    if obs["task"] != case["task_language"]:
        raise ValueError("Language mismatch")
    noise, noise_record = case_noise(adapter, cfg, case)
    arrays = {}
    calls = []
    with (
        np.load(directory / "parent_outputs.npz", allow_pickle=False) as parent,
        np.load(directory / "reference_trajectory.npz", allow_pickle=False) as ref,
    ):
        np.testing.assert_array_equal(numpy(noise), parent["noise"])
        np.testing.assert_array_equal(ref["states"][0], parent["noise"])
        np.testing.assert_array_equal(ref["states"][-1], parent["rk4_1024_latent"])
        for policy in cfg["policies"]:
            solver = CandidateTrajectorySolver(policy)
            _, z, endpoint, nfe = predict_custom(adapter, obs, noise, solver)
            if nfe != policy["nfe"]:
                raise ValueError("Wrong actual NFE")
            name = policy["name"]
            states = numpy(solver.states)
            progress = 1 - np.array(policy["nodes"])
            np.testing.assert_array_equal(numpy(z), parent[name + "_normalized"])
            np.testing.assert_array_equal(states[0], parent["noise"])
            np.testing.assert_array_equal(states[-1], numpy(endpoint))
            np.testing.assert_array_equal(states[-1, :, :, :7], numpy(z))
            values = disagreement(
                states, progress, ref["states"], ref["progress_nodes"]
            )
            arrays.update(
                {
                    name + "_states": states,
                    name + "_progress": progress,
                    name + "_rmse": values,
                }
            )
            calls.append(
                dict(policy=name, nfe=nfe, endpoint_exact=True)
            )
    save_arrays(directory / "candidate_trajectories.npz", **arrays)
    write_json(
        directory / "record.json",
        dict(
            case=case,
            noise=noise_record,
            calls=calls,
            nfe=sum(c["nfe"] for c in calls),
            parent_identity=cfg["parent_identity"],
            parent_case_id=key,
            reference_inference_nfe=0,
        ),
    )
    print(
        f"  {case['suite']}/{case['task']}: 12 NFE; four endpoints exact; {time.perf_counter() - begin:.2f}s",
        flush=True,
    )


LIMITS = dict(libero_spatial=280, libero_object=280, libero_goal=300, libero_10=520)
VIDEO = dict(
    fps=20,
    width=512,
    height=256,
    codec="libx264",
    crf=23,
    preset="veryfast",
    layout="agentview_left_wrist_right",
    flip_both_axes=True,
)
METHODS = ("euler", "ab2", "midpoint", "heun", "power_half", "power_two")


def policies():
    return [
        dict(name=f"{method}_{budget}", solver=method, nfe=budget, nodes=grid_nodes(budget, method))
        for budget in (2, 4)
        for method in METHODS
    ]


def cohort(phase):
    return [
        (suite, task, initialization)
        for suite in SUITES
        for task in (range(10) if phase == "full" else [0])
        for initialization in ([0, 1] if phase == "full" else [0])
    ]


def video_frame(observation):
    frames = [np.asarray(observation["pixels"][key])[::-1, ::-1] for key in ("image", "image2")]
    if any(frame.shape != (256, 256, 3) or frame.dtype != np.uint8 for frame in frames):
        raise ValueError("Unexpected camera format")
    return np.ascontiguousarray(np.concatenate(frames, axis=1))




class Video:
    def __init__(self, path):
        self.path = Path(path)
        self.frames = 0
        self.stderr = self.path.with_suffix(".encoder.log").open("wb")
        self.proc = subprocess.Popen(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "512x256", "-r", "20",
                "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "1",
                "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(self.path),
            ],
            stdin=subprocess.PIPE,
            stderr=self.stderr,
        )

    def append(self, observation):
        self.proc.stdin.write(video_frame(observation).tobytes())
        self.frames += 1

    def close(self):
        self.proc.stdin.close()
        try:
            if self.proc.wait(timeout=60):
                raise RuntimeError("MP4 encoder failed")
        except BaseException:
            self.proc.kill()
            self.proc.wait()
            raise
        finally:
            self.stderr.close()
        probe = video_probe(self.path)
        expected = (self.frames, 512, 256, "20/1", "h264")
        measured = (
            int(probe["nb_read_frames"]), probe["width"], probe["height"],
            probe["r_frame_rate"], probe["codec_name"],
        )
        if measured != expected:
            raise ValueError("MP4 decode/frame-count verification failed")
        return probe

    def abort(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        if not self.proc.stdin.closed:
            self.proc.stdin.close()
        if not self.stderr.closed:
            self.stderr.close()


