from tests.helpers import experiment_config
import copy
import json
from pathlib import Path
import numpy as np
import pytest
import torch
import endpoint_sensitivity as s
from common import digest
from policy import integrate


def config():
    cfg = experiment_config("endpoint-sensitivity")
    cfg.update(
        parent_run="rk2-stage-placement",
        parent_identity="fixture",
        parent_case_ids=[digest(case) for case in cfg["cases"]],
    )
    return cfg


def test_probe_signed_inputs_fixed_weights_and_order():
    x = torch.linspace(-1, 1, 1600).reshape(1, 50, 32)
    original = x.clone()
    seen = []

    def v(y, t):
        seen.append((y.clone(), t.clone()))
        return 0.2 * y + t[:, None, None] ** 2

    k1, items = s.probe(v, x, list(range(8)))
    assert len(seen) == 17 and torch.equal(original, x)
    for p in s.policies():
        r = items[p["name"]]
        target = x - p["state_fraction"] * k1
        torch.testing.assert_close(r["state"], target, rtol=0, atol=0)
        assert r["time"].item() == np.float32(p["second_time"])
        torch.testing.assert_close(
            r["latent"], x - 0.5 * (k1 + r["velocity"]), rtol=0, atol=0
        )
    expected = integrate(
        lambda y, t: 0.2 * y + t[:, None, None] ** 2, x, 2, "heun", nodes=[1.0, 0.0]
    )
    assert torch.equal(items["h_t0p0"]["latent"], expected)
    _, other = s.probe(
        lambda y, t: 0.2 * y + t[:, None, None] ** 2, x, list(reversed(range(8)))
    )
    for name in items:
        assert torch.equal(items[name]["latent"], other[name]["latent"])
    # A is deliberately not alpha=.95 integration: its weights remain 1/2,1/2.
    actual95 = integrate(
        lambda y, t: 0.2 * y + t[:, None, None] ** 2,
        x,
        2,
        "rk2",
        alpha=0.95,
        nodes=[1.0, 0.0],
    )
    assert not torch.equal(items["a95_t05"]["latent"], actual95)


def test_probe_rejects_stateful_velocity():
    calls = 0

    def bad(x, t):
        nonlocal calls
        calls += 1
        return torch.ones_like(x) * calls

    with pytest.raises(ValueError, match="order dependence"):
        s.probe(bad, torch.zeros(1, 50, 32), list(range(8)))


def test_factorial_vectors_separate_linear_and_interaction_effects():
    a = np.ones((5, 7))
    state = 2 * a
    time = 3 * a
    interaction = 4 * a
    got = s.factorial_vectors(a, a + time, a + state, a + time + state + interaction)
    np.testing.assert_array_equal(got["interaction"], interaction)
    np.testing.assert_array_equal(got["time_at_heun"], time + interaction)
    np.testing.assert_array_equal(got["state_at_zero"], state + interaction)
    independent = s.factorial_vectors(a, a + time, a + state, a + time + state)
    assert not independent["interaction"].any()


def test_switch_units_and_baseline_direction():
    base = np.ones((5, 7))
    a = base.copy()
    a[:, 6] = [1, -1, 1, -1, 1]
    got = s.action_metrics(a, base)
    assert got["switching_percent"] == 100 and got["switching_difference_pp"] == 100
    assert (
        got["gripper_sign_disagreement_percent"] == 40 and got["arm_action_rmse"] == 0
    )
    assert s.action_metrics(base, a)["switching_difference_pp"] == -100
    assert (
        s.vector_metrics(np.zeros((5, 32)), np.zeros((5, 32)))["arm_velocity_cosine"]
        is None
    )


