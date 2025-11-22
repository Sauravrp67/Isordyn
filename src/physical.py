"""Same-process LIBERO restoration and component interventions.

This adapter is specific to the pinned LeRobot/LIBERO/robosuite stack. A copied
MjData includes integration and solver warm-start state; Python state includes
controllers, buffers, observables, wrappers and RNGs. Every branch must still
pass identical-action replay. Disk state banks include reset/replay recipes;
these in-memory snapshots do not pretend to be portable simulator checkpoints.
"""

import copy
import random

import numpy as np
import torch
import mujoco
from common import (
    observation_digest,
    rmse,
    save_arrays,
    write_json,
)
from collection import (
    format_observation,
    observation_arrays,
    make_environment,
    rollout_immediate,
    uniform,
    timed_prediction,
    case_noise,
    numpy,
    physical_state,
)


class LiberoSnapshot:
    def __init__(self, env):
        self.env = env
        core = env._env.env
        self.sim = core.sim
        self.model, self.data = self.sim.model._model, self.sim.data._data
        self.saved_data = copy.copy(self.data)
        roots = [env, env._env, core]
        for robot in core.robots:
            roots.extend([robot, robot.controller, robot.gripper])
        roots += list(core._observables.values())
        roots += list(core.object_states_dict.values())
        self.roots = list({id(obj): obj for obj in roots}.values())
        # Preserve identities referenced by sensors' closures and controller code.
        pinned = self.roots + [
            self.sim,
            self.sim.model,
            self.sim.data,
            self.model,
            self.data,
            core.model,
            core.viewer,
            self.sim._render_context_offscreen,
        ]
        pinned += [r.robot_model for r in core.robots]
        self.memo = {id(obj): obj for obj in pinned if obj is not None}
        self.python = copy.deepcopy(
            [vars(obj).copy() for obj in self.roots], self.memo.copy()
        )
        # Visualization hooks mutate model arrays (e.g. site_rgba); preserve all
        # array-valued fields, including masses/geometries, without copying GL.
        self.model_arrays = {}
        for name in dir(self.model):
            value = getattr(self.model, name)
            if isinstance(value, np.ndarray) and value.flags.writeable:
                self.model_arrays[name] = value.copy()
        self.python_rng = random.getstate()
        self.numpy_rng = np.random.get_state()
        self.torch_rng = torch.random.get_rng_state().clone()
        self.cuda_rng = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        )

    def restore(self):
        for name, value in self.model_arrays.items():
            getattr(self.model, name)[...] = value
        self.data = copy.copy(self.saved_data)
        self.sim.data._data = self.data
        # Do not call forward(): it recomputes derived state and can disturb the
        # exact saved solver state. MuJoCo's native copy includes derived arrays.
        states = copy.deepcopy(self.python, self.memo.copy())
        for obj, state in zip(self.roots, states):
            vars(obj).clear()
            vars(obj).update(state)
        random.setstate(self.python_rng)
        np.random.set_state(self.numpy_rng)
        torch.random.set_rng_state(self.torch_rng)
        if self.cuda_rng is not None:
            torch.cuda.set_rng_state_all(self.cuda_rng)

    def integration_state(self):
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(self.model, spec))
        mujoco.mj_getState(self.model, self.saved_data, state, spec)
        return state

def trajectory_difference(a, b, atol):
    if len(a) != len(b):
        return dict(passed=False, reason="different trajectory length")
    maxima = {}
    for left, right in zip(a, b):
        for name in left:
            x, y = left[name], right[name]
            exact = name in ("contacts", "success", "predicates")
            same = x.shape == y.shape
            delta = (
                float(np.max(np.abs(x.astype(float) - y.astype(float)), initial=0))
                if same
                else float("inf")
            )
            maxima[name] = max(maxima.get(name, 0.0), delta)
            if not same or not np.isfinite(delta) or (delta > (0 if exact else atol)):
                return dict(
                    passed=False,
                    reason=f"replay mismatch: {name}",
                    maxima={
                        k: v if np.isfinite(v) else None for k, v in maxima.items()
                    },
                )
    return dict(passed=True, maxima=maxima)


POLICIES = [
    ("euler_2", "euler", 2),
    ("power_two_2", "power_two", 2),
    ("euler_4", "euler", 4),
    ("power_two_4", "power_two", 4),
    ("rk4_1024", "rk4", 1024),
]
PHASES = ["Early", "Middle", "Late"]
LIMITS = dict(libero_spatial=280, libero_object=280, libero_goal=300, libero_10=520)
FIELDS = (
    "qpos",
    "qvel",
    "ctrl",
    "body_position",
    "body_quaternion",
    "robot_position",
    "robot_rotation",
    "gripper_qpos",
    "contacts",
    "predicates",
    "success",
    "time",
)




def select_requests(ticks, duration, fractions=(0.2, 0.5, 0.8)):
    ticks = np.asarray(ticks, dtype=int)
    if (
        duration < 1
        or len(ticks) < 3
        or ticks[0] != 0
        or np.any(np.diff(ticks) <= 0)
        or ticks[-1] >= duration
    ):
        raise ValueError("Parent cannot supply three distinct temporal requests")
    selected = [int(np.argmin(abs(ticks - f * duration))) for f in fractions]
    if len(set(selected)) != 3:
        raise ValueError(
            "Temporal selection duplicated a request; retain failure, do not substitute"
        )
    return selected


def execute_ten(env, actions):
    actions = np.asarray(actions)
    if actions.shape != (50, 7) or not np.isfinite(actions).all():
        raise ValueError("Invalid action chunk")
    states = [physical_state(env)]
    flags = []
    for action in actions[:10]:
        _, _, terminated, truncated, info = env.step(action.copy())
        current = physical_state(env)
        if not np.isclose(
            float(current["time"] - states[-1]["time"]), 0.05, rtol=0, atol=1e-9
        ):
            raise RuntimeError(
                "Branch reset or incorrect 20 Hz simulator time increment"
            )
        if truncated:
            raise RuntimeError("Unexpected truncation inside fixed physical branch")
        states.append(current)
        flags.append(
            dict(terminated=bool(terminated), success=bool(info["is_success"]))
        )
    return states, flags


def put_states(raw, prefix, states):
    for j, state in enumerate(states):
        for field in FIELDS:
            raw[f"{prefix}_{j}_{field}"] = state[field]


def get_states(raw, prefix):
    states = [{f: raw[f"{prefix}_{j}_{f}"] for f in FIELDS} for j in range(11)]
    if any(not np.isfinite(v).all() for s in states for v in s.values()):
        raise ValueError("Nonfinite physical trace")
    if not np.allclose(
        np.diff([float(s["time"]) for s in states]), 0.05, rtol=0, atol=1e-9
    ):
        raise ValueError("Incorrect physical trace times")
    return states


def collect_case(adapter, cfg, case, directory):
    env = make_environment(case)
    try:
        env.init_state_id = case["initialization"]
        reset_obs, _ = env.reset(seed=cfg["seed"])
        initial = LiberoSnapshot(env)
        trajectory = rollout_immediate(
            env,
            adapter,
            cfg,
            case,
            reset_obs,
            uniform(4),
            cfg["parent_limits"][case["suite"]],
        )
        requests = trajectory["requests"]
        duration = len(trajectory["actions"])
        selected = select_requests(
            [r["tick"] for r in requests], duration, cfg["sample_fractions"]
        )
        raw = dict(
            actions=trajectory["actions"],
            request_ticks=np.array([r["tick"] for r in requests]),
        )
        for j, s in enumerate(trajectory["physical"]):
            for f in FIELDS:
                raw[f"step{j}_{f}"] = s[f]
        for j, r in enumerate(requests):
            raw[f"call{j}_noise"] = r["noise"]
            for f in ("actions", "normalized", "latent"):
                raw[f"call{j}_{f}"] = r["prediction"][f]
        save_arrays(directory / "parent.npz", **raw)
        parent = dict(
            duration=duration,
            success=trajectory["success"],
            terminal=trajectory["terminal"],
            capped=trajectory["capped"],
            nfe=trajectory["nfe"],
            selected_requests=selected,
        )
        core = env._env.env
        objects = {
            n: int(core.obj_body_id[n])
            for n in sorted(core.objects_dict)
            if n in core.obj_body_id
        }
        record = dict(
            case=case,
            parent=parent,
            states=[],
            object_body_ids=objects,
        )
        initial.restore()
        replay_obs = reset_obs
        tick = 0
        for phase, index in zip(PHASES, selected):
            request = requests[index]
            target = request["tick"]
            while tick < target:
                replay_obs, *_ = env.step(trajectory["actions"][tick].copy())
                tick += 1
            formatted = format_observation(env, replay_obs)
            gate = trajectory_difference(
                [request["physical"]], [physical_state(env)], cfg["restore_atol"]
            )
            if not gate["passed"] or observation_digest(
                formatted
            ) != observation_digest(request["observation"]):
                write_json(
                    directory / "bank_failure.json", dict(phase=phase, gate=gate)
                )
                raise RuntimeError("Parent replay state/observation mismatch")
            snapshot = LiberoSnapshot(env)
            # Reuse the generator request key; all candidates receive one owned noise tensor.
            noise, _ = case_noise(adapter, cfg, case, index)
            original = noise.clone()
            np.testing.assert_array_equal(numpy(noise), request["noise"])
            label = phase.lower()
            save_arrays(
                directory / f"{label}_bank.npz",
                integration=snapshot.integration_state(),
                replay_actions=trajectory["actions"][:target],
                noise=numpy(noise),
                **observation_arrays(formatted),
            )
            preds = {}
            calls = []
            arrays = dict(noise=numpy(noise))
            for policy in cfg["policies"]:
                result = timed_prediction(adapter, formatted, noise, policy)
                if not torch.equal(noise, original):
                    raise RuntimeError("Noise modified during inference")
                preds[policy["name"]] = result
                for f in ("actions", "normalized", "latent"):
                    arrays[policy["name"] + "_" + f] = result[f]
                calls.append(
                    dict(
                        policy=policy["name"],
                        nfe=result["nfe"],
                    )
                )
            save_arrays(directory / f"{label}_predictions.npz", **arrays)
            physical = {}
            branches = {}
            flags = {}
            for name, _, _ in POLICIES:
                snapshot.restore()
                states, terminal_flags = execute_ten(env, preds[name]["actions"][0])
                branches[name] = states
                flags[name] = terminal_flags
                put_states(physical, name, states)
            # Actual Euler-4 commands are a fixed, saved replay sequence selected independently of results.
            snapshot.restore()
            repeated, _ = execute_ten(env, preds["euler_4"]["actions"][0])
            put_states(physical, "identical_replay", repeated)
            replay_gate = trajectory_difference(
                branches["euler_4"], repeated, cfg["restore_atol"]
            )
            # Tail-only intervention must have no effect on the physical prefix.
            tail = preds["euler_4"]["actions"][0].copy()
            tail[10:] = preds["power_two_4"]["actions"][0, 10:]
            snapshot.restore()
            tail_states, _ = execute_ten(env, tail)
            put_states(physical, "tail_control", tail_states)
            tail_gate = trajectory_difference(
                branches["euler_4"], tail_states, cfg["restore_atol"]
            )
            save_arrays(directory / f"{label}_physical.npz", **physical)
            entry = dict(
                phase=phase,
                request_index=index,
                tick=target,
                calls=calls,
                flags=flags,
            )
            record["states"].append(entry)
            if not replay_gate["passed"] or not tail_gate["passed"]:
                raise RuntimeError("Physical branching restoration gate failed")
            snapshot.restore()
            del snapshot
            print(
                f"  {case['suite']}/{case['task']}/init{case['initialization']} {phase}: tick {target}/{duration}; 5 branches, replay and tail passed",
                flush=True,
            )
        write_json(directory / "record.json", record)
        del initial
    finally:
        env.close()


def angle(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return 2 * np.arccos(np.clip(np.abs(np.sum(a * b, axis=-1)), 0, 1))


def metrics(
    candidate, reference, normalized, ref_normalized, commands, ref_commands, object_ids
):
    ee = 100 * np.linalg.norm(
        np.array([s["robot_position"] for s in candidate])
        - np.array([s["robot_position"] for s in reference]),
        axis=1,
    )
    rotations = []
    objects = []
    orientations = []
    contacts = []
    for a, b in zip(candidate[1:], reference[1:]):
        ra = a["robot_rotation"].reshape(3, 3)
        rb = b["robot_rotation"].reshape(3, 3)
        rotations.append(
            float(np.arccos(np.clip((np.trace(ra.T @ rb) - 1) / 2, -1, 1)))
        )
        if object_ids:
            objects.append(
                float(
                    100
                    * np.linalg.norm(
                        a["body_position"][object_ids] - b["body_position"][object_ids],
                        axis=1,
                    ).mean()
                )
            )
            orientations.append(
                float(
                    angle(
                        a["body_quaternion"][object_ids],
                        b["body_quaternion"][object_ids],
                    ).mean()
                )
            )
        contacts.append(not np.array_equal(a["contacts"], b["contacts"]))
    row = dict(
        action_rmse=rmse(normalized[0, :10, :7], ref_normalized[0, :10, :7]),
        continuous_command_rmse=rmse(commands[0, :10, :6], ref_commands[0, :10, :6]),
        gripper_command_rmse=rmse(commands[0, :10, 6], ref_commands[0, :10, 6]),
        ee_mean_cm=float(ee[1:].mean()),
        ee_step10_cm=float(ee[-1]),
        ee_rotation_mean_rad=float(np.mean(rotations)),
        object_mean_cm=float(np.mean(objects)) if objects else None,
        object_rotation_mean_rad=float(np.mean(orientations)) if orientations else None,
        object_count=len(object_ids),
        contact_disagreement_fraction=float(np.mean(contacts)),
    )
    return row, ee
