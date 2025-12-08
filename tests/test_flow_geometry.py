from tests.helpers import experiment_config, sha256
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from numerical_paths import reconstruct_path, diagnostics
from common import digest, case_id, save_arrays
from common import write_json
from numerical_paths import bootstrap_profiles
import numerical_paths as module
import collection as collector
from policy import integrate, grid_nodes


def configuration():
    cfg = experiment_config("flow-progress")
    cfg.update(
        parent_run="solver-latency-accuracy",
        parent_identity="fixture",
        parent_case_ids=[case_id(case) for case in cfg["cases"]],
    )
    return cfg


def test_signed_time_nonautonomous_variation_and_fixed_width_defect():
    calls = []

    def velocity(x, t):
        calls.append(float(t[0]))
        return torch.ones_like(x) * (t[0] - 1)  # u(s)=s, x(s)=s^2/2.

    initial = torch.zeros((1, 50, 32), dtype=torch.float64)
    endpoint, x, u = reconstruct_path(velocity, initial)
    assert len(calls) == 1024 and calls[0] == 1 and calls[-1] == 0
    np.testing.assert_allclose(
        x[:, 0, 0, 0], 0.5 * (np.arange(257) / 256) ** 2, atol=1e-14
    )
    np.testing.assert_array_equal(initial, torch.zeros_like(initial))
    out = diagnostics(x.numpy(), u.numpy())
    np.testing.assert_allclose(out["variation"], 1, atol=1e-12)
    np.testing.assert_allclose(out["local_defect"], 0.5 / 32**2, atol=1e-14)
    assert out["progress"][-1] == 1 - 1 / 32
    assert endpoint.shape == (1, 50, 32)


def test_autonomous_path_and_constant_velocity():
    initial = torch.ones((1, 50, 32), dtype=torch.float64)
    endpoint, x, u = reconstruct_path(lambda x, t: -x, initial)
    assert float(endpoint[0, 0, 0]) == pytest.approx(np.e, rel=1e-10)
    s = np.arange(249) / 256
    out = diagnostics(x.numpy(), u.numpy())
    np.testing.assert_allclose(
        out["variation"], np.exp(s) * (np.exp(1 / 256) - 1) * 256, rtol=1e-10
    )
    np.testing.assert_allclose(
        out["local_defect"], np.exp(s) * (np.exp(1 / 32) - 1 - 1 / 32), rtol=1e-9
    )
    _, x, u = reconstruct_path(lambda x, t: -torch.ones_like(x) * 2, initial)
    out = diagnostics(x.numpy(), u.numpy())
    np.testing.assert_array_equal(out["variation"], np.zeros(249))
    np.testing.assert_array_equal(out["local_defect"], np.zeros(249))
    with pytest.raises(ValueError):
        diagnostics(x[:, :, :, :7], u[:, :, :, :7])




def test_bootstrap_uses_whole_curves_and_equal_suite_weights():
    curves = np.array([[1, 2], [3, 6], [10, 20]], dtype=float)
    mean, low, high = bootstrap_profiles(curves, ["a", "a", "b"], draws=100)
    np.testing.assert_allclose(mean, [6, 12])
    assert low[0] < mean[0] < high[0]
    assert low[1] == 2 * low[0] and high[1] == 2 * high[0]


def test_case_collection_analysis_and_figure_without_model(tmp_path, monkeypatch):

    cfg = configuration()
    case = copy.deepcopy(cfg["cases"][0])
    parent = tmp_path / "parent"
    observation = tmp_path / "obs.npz"
    np.savez(
        observation,
        task=np.asarray(case["task_language"]),
        demo_actions=np.zeros((50, 7)),
    )
    case["observation_sha256"] = sha256(observation)
    case["observation"] = str(observation)
    key = case_id(case)
    source = parent / "cases" / key
    source.mkdir(parents=True)
    (source / "observation.npz").write_bytes(observation.read_bytes())
    write_json(source / "record.json", dict(case=case))
    initial = torch.zeros((1, 50, 32), dtype=torch.float32)
    velocity = lambda x, t: torch.ones_like(x) * (t[0] - 1)
    end = integrate(velocity, initial, 1024, "rk4", nodes=grid_nodes(1024, "rk4"))
    z = end[:, :, :7].numpy()
    arrays = dict(
        noise=initial.numpy(),
        rk4_1024_latent=end.numpy(),
        rk4_1024_normalized=z,
        rk4_1024_actions=z,
    )
    arrays.update({p["name"] + "_normalized": z + 0.1 for p in cfg["policies"]})
    save_arrays(source / "predictions.npz", **arrays)
    write_json(
        source / "complete.json",
        dict(
            artifacts={
                n: sha256(source / n)
                for n in ["record.json", "observation.npz", "predictions.npz"]
            }
        ),
    )
    cfg["parent_run"] = str(parent)
    cfg["parent_case_ids"] = [key]
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        collector, "case_noise", lambda *args: (initial.clone(), {"seed": 1})
    )

    def predict(adapter, obs, noise, solve):
        count = 0

        def counted(x, t):
            nonlocal count
            count += 1
            return velocity(x, t)

        e = solve(counted, noise)
        return e[:, :, :7], e[:, :, :7], e, count

    monkeypatch.setattr(module, "predict_custom", predict)
    directory = tmp_path / "cases" / key
    directory.mkdir(parents=True)
    module.collect_flow_case(SimpleNamespace(), cfg, case, directory)
    record = json.loads((directory / "record.json").read_text())
    result = module.analyze_flow(tmp_path, cfg, [(directory, record)])
    assert result["nfe"] == 1024 and result["endpoint_exact_pairs"] == 1
    module.plot_flow(tmp_path, result)
    assert (tmp_path / "flow_dynamics.png").is_file()
    assert (tmp_path / "flow_geometry_summary.csv").is_file()
    # Endpoint mismatch cannot turn into an accepted reconstruction.
    arrays["rk4_1024_latent"] = end.numpy() + 1
    save_arrays(source / "predictions.npz", **arrays)
    write_json(
        source / "complete.json",
        dict(
            artifacts={
                n: sha256(source / n)
                for n in ["record.json", "observation.npz", "predictions.npz"]
            }
        ),
    )
    cfg["parent_case_ids"] = [key]
    with pytest.raises(AssertionError):
        module.collect_flow_case(SimpleNamespace(), cfg, case, directory)
