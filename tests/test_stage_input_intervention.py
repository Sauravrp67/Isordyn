from tests.helpers import experiment_config
import copy
import json
from pathlib import Path
import numpy as np
import pytest
import torch
import stage_input_intervention as s
from policy import integrate
from action_diagnostics import execution_switches
import closed_loop, collection as sc, physical as branching
from common import noise_key


def config():
    cfg = experiment_config("stage-input-intervention")
    cfg.update(
        parent_run="closed-loop-solvers",
        parent_identity="fixture",
        parent_case_ids=[f"baseline-{i}" for i in range(80)],
        baseline_case_keys={f"task-{i}": f"baseline-{i}" for i in range(80)},
        offline_run="rk2-stage-placement",
        offline_identity="fixture",
        reset_reference_run="closed-loop-solvers",
    )
    return cfg


def test_exact_stage_inputs_fixed_weights_and_nfe():
    x = torch.linspace(-1, 1, 1600).reshape(1, 50, 32)
    original = x.clone()
    for name, (fraction, time) in s.INPUTS.items():
        seen = []
        trace = {}

        def v(y, t):
            seen.append((y.clone(), t.clone()))
            return 0.2 * y + t[:, None, None] ** 2

        result = s.integrate_diagnostic(v, x, fraction, time, trace)
        assert len(seen) == 2 and torch.equal(x, original)
        k1 = 0.2 * x + 1
        assert torch.equal(seen[1][0], x + (-fraction) * k1)
        assert seen[0][1].item() == 1 and seen[1][1].item() == np.float32(time)
        assert torch.equal(result, x + (-0.5) * (trace["k1"] + trace["k2"]))
        if name == "D":
            assert torch.equal(
                result,
                integrate(
                    lambda y, t: 0.2 * y + t[:, None, None] ** 2,
                    x,
                    2,
                    "heun",
                    nodes=[1.0, 0.0],
                ),
            )
        if name == "A":
            assert not torch.equal(
                result,
                integrate(
                    lambda y, t: 0.2 * y + t[:, None, None] ** 2,
                    x,
                    2,
                    "rk2",
                    alpha=0.95,
                    nodes=[1.0, 0.0],
                ),
            )
    with pytest.raises(ValueError):
        s.integrate_diagnostic(v, x, 0.5, 0)




def test_factorial_direction_joint_pairing_and_counts():
    cfg = dict(bootstrap_repeats=50, seed=42)
    rows = []
    # Pure time effect: A=C=success; B=D=failure. Interaction must be zero.
    for suite, task, init in s.cohort("full"):
        for n in s.CONDITIONS:
            a = np.zeros((6, 7))
            a[:, 6] = [1, -1, 1, -1, 1, -1]
            rows.append(
                dict(
                    suite=suite,
                    task=task,
                    initialization=init,
                    condition=n,
                    success=int(n in ("A", "C")),
                    policy_calls=2,
                    mean_latency_ms=1,
                    episode_wall_seconds=2,
                    **execution_switches(a, [0, 5]),
                )
            )
    table, effects, inter, switches, paired = s.summarize(rows, cfg)
    assert [r["difference_pp"] for r in effects] == [0, 0, 100, 100, 100]
    assert inter["difference_pp"] == 0 and inter["interval_degenerate"]
    assert effects[2]["n10"] == 80 and effects[2]["n01"] == 0
    assert len(paired) == 80 and len(switches) == 12
    # Only A succeeds: positive 100 pp interaction.
    for row in rows:
        row["success"] = int(row["condition"] == "A")
    assert s.summarize(rows, cfg)[2]["difference_pp"] == 100
    with pytest.raises(ValueError):
        s.summarize(rows[:-1], cfg)


def test_closed_loop_prediction_hook_traces_and_own_observation(tmp_path, monkeypatch):

    cfg = config()
    case = cfg["cases"][0]
    cfg["reset_reference_run"] = str(tmp_path / "baseline")
    cfg["action_limits"] = {k: 7 for k in s.LIMITS}

    class Env:
        def reset(self, seed):
            self.n = 0
            return {"state": torch.tensor([[0.0]])}, {}

        def step(self, a):
            self.n += 1
            return (
                {"state": torch.tensor([[float(self.n)]])},
                0,
                False,
                False,
                {"is_success": False},
            )

        def close(self):
            pass

    env = Env()

    class Video:
        def __init__(self, p):
            p.write_bytes(b"video")
            self.n = 0

        def append(self, obs):
            self.n += 1

        def close(self):
            return {"nb_read_frames": str(self.n)}

        def abort(self):
            pass

    monkeypatch.setattr(closed_loop, "Video", Video)
    monkeypatch.setattr(sc, "make_environment", lambda _: env)
    monkeypatch.setattr(sc, "format_observation", lambda e, o: o)
    monkeypatch.setattr(
        branching,
        "physical_state",
        lambda e: dict(
            time=np.array(e.n * 0.05),
            success=np.array(False),
            predicates=np.array([False]),
        ),
    )

    def noise(adapter, cfg, c, idx):
        k, seed = noise_key(
            cfg["seed"], c["suite"], c["task"], c["initialization"], 0, idx
        )
        return torch.zeros(1, 50, 32), dict(key=k, seed=seed)

    monkeypatch.setattr(sc, "case_noise", noise)
    seen = []
    hooks = []

    def predict(adapter, obs, noise, policy):
        val = float(obs["state"][0, 0])
        seen.append(val)
        a = np.full((1, 50, 7), val, np.float32)
        return dict(
            actions=a,
            normalized=a,
            latent=np.zeros((1, 50, 32), np.float32),
            nfe=2,
            latency_ms=1,
            diagnostic_trace=dict(k1=np.full((1, 50, 32), val, np.float32)),
        )

    def hook(e, obs, noise, warmup):
        hooks.append(e.n)
        return dict(checked=True)

    d = tmp_path / "cases" / "test"
    d.mkdir(parents=True)
    closed_loop.collect_case(
        None, cfg, case, d, prediction_fn=predict, warmup_hook=hook
    )
    assert seen == [0.0, 0.0, 5.0] and hooks == [0]
    r = json.loads((d / "record.json").read_text())
    assert r["preflight"] == dict(checked=True) and r["nfe"] == 4 and r["actions"] == 7
    with np.load(d / "trajectory.npz") as raw:
        assert np.all(raw["call1_diagnostic_k1"] == 5) and np.all(
            raw["executed_actions"][5:] == 5
        )
