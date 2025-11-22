"""Numerical and simulator-restoration checks."""

import math
import os
from pathlib import Path
import numpy as np
import pytest
import torch
from policy import integrate, grid_nodes
from common import noise_key
from physical import trajectory_difference
from libero_runtime import activate_libero
from collection import make_environment
from physical import LiberoSnapshot, physical_state


def _interventions(left, right, horizon):
    tail = left.copy()
    tail[horizon:] = right[horizon:]
    arm = left.copy()
    arm[:, :6] = right[:, :6]
    gripper = left.copy()
    gripper[:, 6] = right[:, 6]
    return dict(left=left, right=right, tail=tail, continuous_swap=arm, gripper_swap=gripper)


def _execute_prefix(env, actions, horizon, state):
    states = []
    terminal = False
    for action in actions[:horizon]:
        _, _, terminated, truncated, _ = env.step(action.copy())
        states.append(state(env))
        terminal = bool(terminated or truncated)
        if terminal:
            break
    return states, terminal


def _branch_pair(env, snapshot, left, right, horizon, atol, state):
    results = {}
    for name, actions in _interventions(left, right, horizon).items():
        snapshot.restore()
        states, terminal = _execute_prefix(env, actions, horizon, state)
        results[name] = dict(states=states, terminal=terminal)
    snapshot.restore()
    replay, replay_terminal = _execute_prefix(env, left, horizon, state)
    replay_gate = trajectory_difference(results["left"]["states"], replay, atol)
    tail_gate = trajectory_difference(results["left"]["states"], results["tail"]["states"], atol)
    results["replay"] = dict(states=replay, terminal=replay_terminal)
    snapshot.restore()
    return results, dict(
        identical_action=replay_gate,
        unexecuted_tail=tail_gate,
        accepted=replay_gate["passed"] and tail_gate["passed"],
    )


def test_grids_and_stage_locations_are_explicit_and_distinct():
    assert grid_nodes(2, "power_two") == [1.0, 0.25, 0.0]
    assert grid_nodes(2, "euler") == [1.0, 0.5, 0.0]
    x = torch.ones(1, 1, 1, dtype=torch.float64)
    for method, times in [
        ("heun", [1.0, 0.0]),
        ("midpoint", [1.0, 0.5]),
        ("rk4", [1.0, 0.5, 0.5, 0.0]),
    ]:
        stages = []
        integrate(lambda x, t: x, x, len(times), method, trace=stages.append)
        assert [s["time"].item() for s in stages] == times
        stages[0]["state"].zero_()
        assert x.item() == 1.0
    for nodes in [[1, 0, 0], [0, 0.5, 1], [1, float("nan"), 0], [1, 0]]:
        with pytest.raises(ValueError):
            integrate(lambda x, t: x, x, 2, "euler", nodes=nodes)


def test_rk4_fourth_order_signed_time_and_nonautonomous_endpoint():
    x = torch.ones(1, 1, 1, dtype=torch.float64)
    errors = [
        abs(integrate(lambda x, t: x, x, n, "rk4").item() - math.exp(-1))
        for n in [32, 64]
    ]
    assert 15 < errors[0] / errors[1] < 18
    for method, n in [("rk4", 4), ("midpoint", 2), ("heun", 2)]:
        y = integrate(lambda x, t: 2 * t[:, None, None], x, n, method)
        assert abs(y.item()) < 1e-12


def test_noise_keys_cover_all_suites_and_are_policy_order_independent():
    suites = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
    keys = [
        noise_key(7, s, t, i, r, c)
        for s in suites
        for t in (0, 1)
        for i in (0, 1)
        for r in (0, 1)
        for c in (0, 1)
    ]
    assert len({seed for key, seed in keys}) == len(keys)
    assert noise_key(7, suites[0], 0, 0, 0, 0) == noise_key(7, suites[0], 0, 0, 0, 0)
    with pytest.raises(ValueError):
        noise_key(7, "unknown", 0, 0, 0, 0)


def test_component_swaps_and_unexecuted_tail_are_exact():
    left = np.arange(350, dtype=float).reshape(50, 7)
    right = -left
    c = _interventions(left, right, 5)
    np.testing.assert_array_equal(c["tail"][:5], left[:5])
    np.testing.assert_array_equal(c["continuous_swap"][:, :6], right[:, :6])
    np.testing.assert_array_equal(c["continuous_swap"][:, 6], left[:, 6])
    np.testing.assert_array_equal(c["gripper_swap"][:, :6], left[:, :6])
    np.testing.assert_array_equal(c["gripper_swap"][:, 6], right[:, 6])
    assert not trajectory_difference(
        [dict(contacts=np.array([[1, 2]]))], [dict(contacts=np.array([[1, 3]]))], 100
    )["passed"]




@pytest.mark.skipif(
    not (
        Path(os.environ.get("FLOWPROBE_ASSETS", "models")) / "libero/config.yaml"
    ).exists(),
    reason="Pinned LIBERO assets not installed",
)
@pytest.mark.parametrize(
    "suite", ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
)
def test_live_libero_full_state_restore_with_nontrivial_controls(monkeypatch, suite):
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("PYOPENGL_PLATFORM", "egl")
    activate_libero(Path(os.environ.get("FLOWPROBE_ASSETS", "models")) / "libero")

    env = make_environment(dict(suite=suite, task=0, initialization=33))
    try:
        env.reset(seed=7)
        a = np.zeros((50, 7), np.float32)
        a[:, 6] = -1
        a[:, 0] = 0.1
        env.step(a[0])
        env.step(a[0])
        snapshot = LiberoSnapshot(env)
        b = a.copy()
        b[:, 1] = 0.1
        b[:, 6] = 1
        results, gates = _branch_pair(
            env, snapshot, a, b, 10, 1e-10, physical_state
        )
        assert gates["accepted"]
        assert not np.array_equal(
            results["left"]["states"][-1]["qpos"],
            results["right"]["states"][-1]["qpos"],
        )
        assert len(snapshot.integration_state()) > len(env._env.env.sim.data.qpos)
        del snapshot
    finally:
        env.close()
