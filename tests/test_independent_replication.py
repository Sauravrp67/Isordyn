from common import configuration, validate_configuration
import copy
import json
from pathlib import Path
import numpy as np
import pytest
import independent_validation as s
from common import task_bootstrap_indices as bootstrap_indices
from action_diagnostics import execution_switches
import closed_loop


def cfg():
    return configuration("independent-validation", "paper")


def fixture():
    rows = []
    for suite, task, init in s.replication_cohort():
        for name in s.NAMES:
            a = np.zeros((6, 7))
            a[:, 6] = [1, -1, 1, -1, 1, -1]
            # deterministic different outcomes over tasks/initializations, no simulator needed
            success = int(
                (name in ("midpoint_2", "A", "rk2_a0p95_2") and task < 7)
                or (name in ("heun_2", "B", "C") and task < 2)
            )
            rows.append(
                dict(
                    suite=suite,
                    task=task,
                    initialization=init,
                    policy=name,
                    success=success,
                    policy_calls=2,
                    mean_latency_ms=1,
                    episode_wall_seconds=2,
                    **execution_switches(a, [0, 5]),
                )
            )
    return rows


def test_locked_unexposed_cohort_and_policy_parameters():
    c = cfg()
    validate_configuration(c)
    assert len(c["cases"]) == 480 and len(s.replication_cohort()) == 80
    assert {x["initialization"] for x in c["cases"]} == {2, 3}
    for field, value in [
        ("evidence_status", "development"),
        ("initialization_ids", [0, 1]),
        ("execution_horizon", 10),
        ("seed", 1),
        ("primary_contrasts", []),
    ]:
        bad = copy.deepcopy(c)
        bad[field] = value
        with pytest.raises(ValueError):
            validate_configuration(bad)
    for field, value in [("initialization", 0), ("previously_inspected", True)]:
        bad = copy.deepcopy(c)
        bad["cases"][0][field] = value
        with pytest.raises(ValueError):
            validate_configuration(bad)
    bad = copy.deepcopy(c)
    bad["policies"][-1]["weights"] = [0.4, 0.6]
    with pytest.raises(ValueError):
        validate_configuration(bad)


def test_exact_primary_contrasts_multiplicity_and_pair_retention():
    c = cfg()
    c["bootstrap_repeats"] = 100
    rows = fixture()
    table, effects, switching, paired = s.summarize_replication(rows, c)
    e = {r["contrast"]: r for r in effects}
    assert e["midpoint_minus_heun"]["difference_pp"] == 50
    assert e["state_time_interaction"]["difference_pp"] == 50
    assert (
        e["A_minus_RK2_095"]["difference_pp"] == 0
        and e["A_minus_RK2_095"]["interval_degenerate"]
    )
    for r in effects:
        if r["primary"]:
            assert (
                r["family_adjusted_low"]
                <= r["ci95_low"]
                <= r["ci95_high"]
                <= r["family_adjusted_high"]
            )
        else:
            assert r["family_adjusted_low"] is None
    assert len(paired) == 80 and len(table) == 6 and len(switching) == 18
    keys = s.replication_cohort()
    draws = bootstrap_indices(keys, 10, 2)
    for row in draws:
        for a, b in zip(row[::2], row[1::2]):
            assert keys[a][:2] == keys[b][:2] and (keys[a][2], keys[b][2]) == (2, 3)
    with pytest.raises(ValueError):
        s.summarize_replication(rows[:-1], c)


def test_collector_dispatches_identical_existing_paths(monkeypatch, tmp_path):

    seen = []

    def collect(adapter, cfg, case, directory, **kw):
        seen.append((case["policy"], kw.get("prediction_fn")))

    monkeypatch.setattr(closed_loop, "collect_case", collect)
    c = cfg()
    for p in s.replication_policies():
        s.collect_replication_case(None, c, dict(c["cases"][0], policy=p["name"]), tmp_path)
    assert [v for n, v in seen[:3]] == [None, None, None]
    assert all(v is s.diagnostic_prediction for n, v in seen[3:])


