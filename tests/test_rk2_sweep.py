"""RK2 integration and paired-outcome checks."""
from tests.helpers import experiment_config, sha256

import json
import math
from pathlib import Path
import numpy as np
import pytest
import torch
from policy import integrate, grid_nodes
from rk2_sweep import ALPHAS, policies
import rk2_sweep as study
from common import digest, noise_key, save_arrays
import collection
import setup_assets
import policy


def config(name):
    cfg = experiment_config(name)
    cfg.update(
        parent_run="rk2-stage-placement",
        parent_identity="fixture",
        parent_case_ids=[
            digest(case) for case in cfg["cases"]
        ] if name == "rk2-stage-placement" else ["parent-case"],
    )
    if name == "rk2-control-outcomes":
        cfg.update(
            offline_run="rk2-stage-placement",
            reset_reference_run="rk2-stage-placement",
        )
    return cfg


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("nfe", [2, 4])
def test_rk2_independent_stages_signed_time_and_count(alpha, nfe):
    initial = torch.tensor([[[0.2, -0.3]]], dtype=torch.float64)
    saved = initial.clone()
    stages = []

    def field(x, t):
        return 0.2 * x * x + t[:, None, None] * x + 0.1

    got = integrate(field, initial, nfe, "rk2", alpha=alpha, trace=stages.append)
    x = initial.clone()
    h = -2 / nfe
    expected = []
    for i in range(nfe // 2):
        t = 1 + i * h
        ta = torch.tensor([t], dtype=torch.float32)
        tb = torch.tensor([t + alpha * h], dtype=torch.float32)
        k1 = field(x, ta)
        stage = x + alpha * h * k1
        k2 = field(stage, tb)
        expected.extend([(t, x.clone()), (float(tb[0]), stage.clone())])
        x = x + h * ((1 - 1 / (2 * alpha)) * k1 + k2 / (2 * alpha))
    torch.testing.assert_close(got, x, atol=1e-15, rtol=0)
    assert len(stages) == nfe and torch.equal(initial, saved)
    for got, (t, want) in zip(stages, expected):
        assert float(got["time"][0]) == t
        torch.testing.assert_close(got["state"], want, atol=1e-15, rtol=0)


@pytest.mark.parametrize("alpha", ALPHAS)
def test_order_and_time_dependent_exact_integral(alpha):
    x = torch.ones(1, 1, 1, dtype=torch.float64)
    errors = [
        abs(integrate(lambda x, t: x, x, n, "rk2", alpha=alpha).item() - math.exp(-1))
        for n in (32, 64)
    ]
    assert 3.7 < errors[0] / errors[1] < 4.3
    got = integrate(
        lambda x, t: torch.ones_like(x) * t[:, None, None], x, 4, "rk2", alpha=alpha
    )
    torch.testing.assert_close(got, x - 0.5, atol=2e-8, rtol=0)


@pytest.mark.parametrize("alpha,method", [(0.5, "midpoint"), (1.0, "heun")])
def test_endpoint_bitwise_parity(alpha, method):
    x = torch.randn(1, 50, 32)
    f = lambda x, t: 0.3 * x.square() + t[:, None, None] * x
    for n in (2, 4):
        assert torch.equal(
            integrate(f, x, n, "rk2", alpha=alpha, nodes=grid_nodes(n, "rk2")),
            integrate(f, x, n, method, nodes=grid_nodes(n, method)),
        )


def test_rk2_rejects_invalid_alpha_and_budget():
    for a in (None, float("inf"), 0.4, 1.01):
        with pytest.raises(ValueError):
            integrate(lambda x, t: x, torch.ones(1, 1, 1), 2, "rk2", alpha=a)
    with pytest.raises(ValueError):
        integrate(lambda x, t: x, torch.ones(1, 1, 1), 3, "rk2", alpha=0.75)


def test_paired_interaction_uses_same_cases_and_budget_baselines(tmp_path, monkeypatch):

    cfg = config("rk2-control-outcomes")
    cfg["bootstrap_repeats"] = 50
    cfg["offline_run"] = str(tmp_path / "offline")
    (tmp_path / "offline").mkdir()
    (tmp_path / "offline" / "analysis.json").write_text(
        json.dumps(dict(endpoint_parity_checks=960, table=[]))
    )
    old = []
    new = []
    for s, t, i in study.cohort("full"):
        for p in policies():
            c = dict(suite=s, task=t, initialization=i, policy=p["name"])
            # All endpoints start from 100% midpoint; stage degradation differs by budget.
            success = int(p["alpha"] == 0.5 or p["nfe"] == 4)
            r = dict(case=c, success=success)
            (old if p["name"] in study.ENDPOINTS else new).append((tmp_path, r))
    meta = dict(identity="fixture", configuration=dict(policies=policies()))
    monkeypatch.setattr(study, "parent_cases", lambda cfg: (meta, old))

    def fake_validate(d, r, cfg, p, noise, fps):
        c = r["case"]
        fps[(c["suite"], c["task"], c["initialization"])] = "same"
        return dict(
            **c,
            success=r["success"],
            switches=1,
            adjacent_steps=3,
            actions=4,
            mean_latency_ms=1.0,
            p95_latency_ms=1.0,
            policy_calls=1,
            episode_wall_seconds=1.0,
            case="fixture",
            end_reason="success",
        )

    monkeypatch.setattr(study, "validate_episode", fake_validate)
    result = study.control_analysis(tmp_path, cfg, new)
    assert (
        result["episodes"] == 960
        and result["new_episodes"] == 640
        and result["reused_episodes"] == 320
    )
    assert all(r["interaction_pp"] == 100 for r in result["interactions"])
    assert all(r["degenerate"] for r in result["interactions"])
    assert result["hard_reset_groups_verified"] == 80
    assert all(r["switch_percent"] == pytest.approx(100 / 3) for r in result["table"])


def test_offline_capture_and_cached_endpoint_gate(tmp_path, monkeypatch):

    cfg = config("rk2-stage-placement")
    case = cfg["cases"][0]
    cfg["parent_run"] = str(tmp_path / "parent")
    source = Path(cfg["parent_run"]) / "cases" / digest(case)
    source.mkdir(parents=True)
    save_arrays(source / "observation.npz", placeholder=np.zeros(1))
    case["observation_sha256"] = sha256(source / "observation.npz")
    # case digest changes with the audited observation hash
    newsource = source.parent / digest(case)
    source.rename(newsource)
    source = newsource
    (source / "complete.json").write_text("{}")
    cfg["parent_case_ids"] = [source.name]
    noise = torch.ones(1, 50, 32)
    key, seed = noise_key(
        cfg["seed"],
        case["suite"],
        case["task"],
        case["initialization"],
        0,
        case.get("call", 0),
    )
    monkeypatch.setattr(
        collection,
        "case_noise",
        lambda *args: (noise.clone(), dict(key=key, seed=seed)),
    )
    monkeypatch.setattr(setup_assets, "load_observation", lambda path: ({}, None))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def field(x, t):
        return 0.2 * x + t[:, None, None]

    def fake_predict(adapter, obs, noise, solve):
        count = 0

        def counted(x, t):
            nonlocal count
            count += 1
            return field(x, t)

        x = solve(counted, noise)
        return x[:, :, :7].clone(), x[:, :, :7].clone(), x, count

    monkeypatch.setattr(policy, "predict_custom", fake_predict)
    arrays = dict(
        noise=noise.numpy(),
        rk4_1024_normalized=np.zeros((1, 50, 7)),
        rk4_1024_actions=np.zeros((1, 50, 7)),
    )
    for name in study.ENDPOINTS:
        m, b = name.rsplit("_", 1)
        x = integrate(field, noise, int(b), m, nodes=grid_nodes(int(b), m)).numpy()
        for f in ("actions", "normalized", "latent"):
            arrays[name + "_" + f] = x if f == "latent" else x[:, :, :7]
    save_arrays(source / "predictions.npz", **arrays)
    target = tmp_path / "case"
    target.mkdir()
    study.collect_offline(None, cfg, case, target)
    record = json.loads((target / "record.json").read_text())
    assert (
        record["endpoint_parity_checks"] == 4
        and sum(c["nfe"] for c in record["calls"]) == 36
    )
    with np.load(target / "predictions.npz") as raw:
        assert raw["rk2_a0p95_4_stage3_state"].shape == (1, 50, 32)
    arrays["heun_2_actions"] = arrays["heun_2_actions"] + 0.01
    save_arrays(source / "predictions.npz", **arrays)
    with pytest.raises(AssertionError):
        study.collect_offline(None, cfg, case, target)
