from tests.helpers import experiment_config, sha256
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from numerical_fidelity import (
    reference_indices,
    disagreement,
)
from collection import capture_candidate
from policy import grid_nodes
from common import digest, save_arrays
from common import write_json
import numerical_paths as module
import collection as collector


def config():
    cfg = experiment_config("trajectory-disagreement")
    cfg.update(
        parent_run="flow-progress",
        parent_identity="fixture",
        parent_case_ids=[digest(case) for case in cfg["cases"]],
    )
    return cfg


def test_exact_time_matching_rejects_interpolation():
    ref = np.arange(257) / 256
    np.testing.assert_array_equal(
        reference_indices([0, 0.4375, 0.75, 0.9375, 1], ref), [0, 112, 192, 240, 256]
    )
    np.testing.assert_array_equal(
        reference_indices([0, 0.25, 0.5, 0.75, 1], ref), [0, 64, 128, 192, 256]
    )
    for nodes in [[0, 0.3, 1], [0, 1.1], [0.5, 0.25], [0, np.nan]]:
        with pytest.raises(ValueError):
            reference_indices(nodes, ref)


def test_sparse_capture_matches_analytic_time_dependent_euler():
    initial = torch.zeros((1, 50, 32), dtype=torch.float64)
    reference_s = np.arange(257) / 256
    reference = np.broadcast_to(
        (0.5 * reference_s**2)[:, None, None, None], (257, 1, 50, 32)
    )
    for method, nfe in [("euler", 2), ("power_two", 2), ("euler", 4), ("power_two", 4)]:
        p = dict(solver=method, nfe=nfe, nodes=grid_nodes(nfe, method))
        calls = []

        def velocity(x, t):
            calls.append(float(t[0]))
            return torch.ones_like(x) * (t[0] - 1)

        end, states = capture_candidate(velocity, initial, p)
        assert len(calls) == nfe and calls == p["nodes"][:-1]
        progress = 1 - np.array(p["nodes"])
        expected = np.r_[0, np.cumsum(np.diff(progress) * progress[:-1])]
        np.testing.assert_allclose(states[:, 0, 0, 0], expected, atol=1e-14)
        np.testing.assert_allclose(
            disagreement(states.numpy(), progress, reference, reference_s),
            abs(expected - 0.5 * progress**2),
            atol=1e-14,
        )
        np.testing.assert_array_equal(states[-1], end)
        assert torch.count_nonzero(initial) == 0




def test_collection_analysis_and_plot_reuse_cached_reference(tmp_path, monkeypatch):

    cfg = config()
    case = copy.deepcopy(cfg["cases"][0])
    parent = tmp_path / "parent"
    obs = tmp_path / "obs.npz"
    np.savez(
        obs, task=np.asarray(case["task_language"]), demo_actions=np.zeros((50, 7))
    )
    case.update(observation=str(obs), observation_sha256=sha256(obs))
    key = digest(case)
    source = parent / "cases" / key
    source.mkdir(parents=True)
    (source / "observation.npz").write_bytes(obs.read_bytes())
    write_json(source / "record.json", dict(case=case))
    noise = torch.zeros((1, 50, 32), dtype=torch.float32)
    s = np.arange(257) / 256
    ref = np.broadcast_to((0.5 * s**2)[:, None, None, None], (257, 1, 50, 32)).astype(
        np.float32
    )
    save_arrays(source / "trajectory.npz", states=ref, progress_nodes=s)
    parent_arrays = dict(noise=noise.numpy(), rk4_1024_latent=ref[-1])
    velocity = lambda x, t: torch.ones_like(x) * (t[0] - 1)
    for p in cfg["policies"]:
        endpoint, _ = capture_candidate(velocity, noise, p)
        parent_arrays[p["name"] + "_normalized"] = endpoint[:, :, :7].numpy()
    save_arrays(source / "parent_outputs.npz", **parent_arrays)
    files = ["record.json", "observation.npz", "trajectory.npz", "parent_outputs.npz"]
    write_json(
        source / "complete.json", dict(artifacts={n: sha256(source / n) for n in files})
    )
    cfg["parent_run"] = str(parent)
    cfg["parent_case_ids"] = [key]
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        collector, "case_noise", lambda *args: (noise.clone(), dict(seed=1))
    )
    counts = []

    def predict(adapter, obs, initial, solve):
        calls = 0

        def counted(x, t):
            nonlocal calls
            calls += 1
            return velocity(x, t)

        end = solve(counted, initial)
        counts.append(calls)
        return end[:, :, :7], end[:, :, :7], end, calls

    monkeypatch.setattr(module, "predict_custom", predict)
    out = tmp_path / "cases" / key
    out.mkdir(parents=True)
    module.collect_case(SimpleNamespace(), cfg, case, out)
    assert counts == [2, 2, 4, 4]
    record = json.loads((out / "record.json").read_text())
    result = module.analyze(tmp_path, cfg, [(out, record)])
    write_json(tmp_path / "analysis.json", result)
    module.plot(tmp_path, result)
    assert result["candidate_nfe"] == 12 and result["reference_inference_nfe"] == 0
    assert [
        r["progress"] for r in result["common_time_contrasts"] if r["nfe"] == 2
    ] == [0, 1]
    assert [
        r["progress"] for r in result["common_time_contrasts"] if r["nfe"] == 4
    ] == [0, 0.75, 1]
    assert (tmp_path / "trajectory_disagreement.png").exists()
    # A copied reference changed after collection must fail its parent hash check.
    save_arrays(out / "reference_trajectory.npz", states=ref + 1, progress_nodes=s)
    with pytest.raises(ValueError, match="Changed parent artifact"):
        module.analyze(tmp_path, cfg, [(out, record)])
