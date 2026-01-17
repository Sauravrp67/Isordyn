import copy
import numpy as np
import pytest
import torch
from policy import integrate
from rk2_sweep import policies
from stage_diagnostics import (
    cosine,
    stage_metrics,
    verify_trace,
)
from stage_diagnostics import summarize_stage_diagnostics as summarize
from common import SUITES


def test_cosine_direction_scale_and_zero_norm():
    assert cosine([1, 2], [2, 4]) == pytest.approx(1)
    assert cosine([1, 2], [-2, -4]) == pytest.approx(-1)
    assert cosine([1, 0], [0, 2]) == 0
    assert cosine([0, 0], [1, 2]) is None
    with pytest.raises(ValueError):
        cosine([np.nan], [1])


def test_stage_action_dimensions_and_gripper_are_separate():
    k1 = np.ones((1, 50, 32), np.float32)
    k2 = k1.copy()
    k2[:, :, 7:] = -100
    r = stage_metrics(k1, k2, 5)
    assert r["cosine_action7"] == pytest.approx(1)
    assert r["k2_gripper_rms"] == pytest.approx(1)
    k2[:, :, 6] = -2
    r = stage_metrics(k1, k2, 5)
    assert r["cosine_action7"] == pytest.approx(20 / np.sqrt(35 * 50))
    assert r["k2_gripper_rms"] == 2


@pytest.mark.parametrize("p", policies())
def test_trace_reconstruction_and_corruption(p):
    name = p["name"]
    noise = torch.ones((1, 50, 32))
    stages = []
    z = integrate(
        lambda x, t: 0.2 * x + t[:, None, None],
        noise,
        p["nfe"],
        "rk2",
        nodes=p["nodes"],
        alpha=p["alpha"],
        trace=stages.append,
    )
    raw = dict(noise=noise.numpy())
    raw[name + "_latent"] = z.numpy()
    raw[name + "_normalized"] = z[:, :, :7].numpy()
    raw[name + "_actions"] = z[:, :, :7].numpy()
    for j, r in enumerate(stages):
        for field in ("state", "time", "velocity"):
            raw[f"{name}_stage{j}_{field}"] = r[field].numpy()
    call = dict(nfe=p["nfe"], stage_times=[float(r["time"][0]) for r in stages])
    checks = verify_trace(raw, p, call)
    assert len(checks) == p["nfe"] // 2
    assert max(c["max_roundoff_bound_ratio"] for c in checks) < 1
    bad = copy.deepcopy(raw)
    bad[name + "_stage1_state"][0, 0, 0] += 0.1
    with pytest.raises(ValueError, match="signed RK2"):
        verify_trace(bad, p, call)
    bad = copy.deepcopy(raw)
    bad[name + "_stage1_time"][0] += 0.01
    with pytest.raises(AssertionError):
        verify_trace(bad, p, call)


def test_bootstrap_preserves_task_inputs_and_reports_undefined():
    rows = [
        dict(
            case=f"{s}/{t}/{i}",
            suite=s,
            task=t,
            nfe=2,
            metric_a=float(t),
            zero_cos=None,
        )
        for s in SUITES
        for t in range(10)
        for i in range(6)
    ]
    result = summarize(rows, ["nfe"], ["metric_a", "zero_cos"], repeats=50)
    assert result[0]["mean"] == 4.5 and result[0]["eligible_inputs"] == 240
    assert result[0]["ci95_low"] < 4.5 < result[0]["ci95_high"]
    assert result[1]["mean"] is None and result[1]["eligible_inputs"] == 0
    assert result[1]["valid_bootstrap_draws"] == 0
    with pytest.raises(ValueError):
        summarize(rows[:-1], ["nfe"], ["metric_a"], repeats=50)
