"""Fixed-budget solver comparisons and RK4 refinement reporting."""
from tests.helpers import experiment_config, sha256

import copy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
import collection
from numerical_fidelity import analyze as numerical_analysis
from policy import integrate
from numerical_fidelity import plot, summarize


def configuration():
    return experiment_config("solver-latency-accuracy")




def test_collection_records_fixed_rk4_refinements(tmp_path, monkeypatch):

    cfg = configuration()
    cfg["policies"] = cfg["policies"][:2]
    observation = tmp_path / "input.npz"
    np.savez(observation, task=np.asarray("fixture"), demo_actions=np.zeros((50, 7)))
    case = dict(cfg["cases"][0], observation=str(observation),
                observation_sha256=sha256(observation), task_language="fixture")

    def fake_predict(adapter, obs, noise, solve):
        calls = 0
        def velocity(x, t):
            nonlocal calls
            calls += 1
            return -x
        latent = solve(velocity, noise.clone())
        actions = latent[:, :, :7].clone()
        return actions, actions, latent, calls

    def fake_timed(adapter, obs, noise, policy, measure_expert=False):
        actions, normalized, latent, nfe = fake_predict(
            adapter, obs, noise,
            lambda v, x: integrate(v, x, policy["nfe"], policy["solver"], nodes=policy["nodes"]),
        )
        return dict(actions=actions.numpy(), normalized=normalized.numpy(),
                    latent=latent.numpy(), nfe=nfe, latency_ms=1.0,
                    expert_integration_ms=0.5)

    adapter = SimpleNamespace(noise=lambda seed: torch.full((1, 50, 32), 0.1, dtype=torch.float64))
    adapter.predict = lambda obs, n, noise: fake_predict(
        adapter, obs, noise, lambda v, x: integrate(v, x, n, "euler")
    )[:2]
    monkeypatch.setattr(collection, "predict_custom", fake_predict)
    monkeypatch.setattr(collection, "timed_prediction", fake_timed)
    directory = tmp_path / "case"
    directory.mkdir()
    collection.numerical_case(adapter, cfg, case, directory)

    record = json.loads((directory / "record.json").read_text())
    assert [call["nfe"] for call in record["calls"] if call["policy"].startswith("rk4_")] == [64, 128, 256, 512, 1024]
    assert record["reference_validation_attempted"] is True
    result = numerical_analysis(tmp_path, cfg, [(directory, record)])
    assert len(result["references"][0]["consecutive_refinement_rmse"]) == 4
    assert all(row["expert_integration_ms"] == 0.5 for row in result["rows"])
    assert (tmp_path / "error_profiles.npz").exists()


def test_summary_and_figures_use_rk4_1024_as_a_comparator(tmp_path):

    cfg = configuration()
    cfg["policies"] = [p for p in cfg["policies"] if p["name"] in ("euler_2", "power_two_2")]
    rows = []
    for suite in ("spatial", "goal"):
        for task in range(2):
            for policy in cfg["policies"]:
                error = 1.0 - (0.25 if policy["solver"] == "power_two" else 0.0) + task * 0.1
                rows.append(dict(case=f"{suite}_{task}", suite=suite, task=task,
                                 episode=task, policy=policy["name"], nfe=2,
                                 chunk_normalized_rmse=error, latency_ms=10.0))
    result = dict(rows=rows, references=[])
    summarize(tmp_path, cfg, result, [])
    assert result["numerical_fidelity"]["reference"].startswith("RK4-1024 is an approximate")
    plot(tmp_path, result)
    assert (tmp_path / "solver-fidelity-and-cost.png").is_file()
    assert (tmp_path / "solver-fidelity-latency-tradeoff.png").is_file()
