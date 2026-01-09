import numpy as np
import pytest
from action_diagnostics import (
    paired_metrics,
    execution_switches,
    summarize_execution,
    NAMES,
)
from common import SUITES


def actions(signs):
    a = np.zeros((len(signs), 7))
    a[:, 6] = signs
    return a


def test_disagreement_is_not_switching():
    r = paired_metrics(actions([1] * 5), actions([-1] * 5))
    assert r["gripper_sign_disagreement_percent"] == 100
    assert (
        r["midpoint_within_chunk_switch_percent"]
        == r["heun_within_chunk_switch_percent"]
        == 0
    )
    assert r["gripper_rmse"] == 2 and r["arm_rmse"] == 0
    a = actions([1, -1, 1, -1, 1])
    r = paired_metrics(a, a)
    assert r["gripper_sign_disagreement_percent"] == 0
    assert (
        r["midpoint_within_chunk_switch_percent"]
        == r["heun_within_chunk_switch_percent"]
        == 100
    )


def test_components_and_zero_signs():
    m = actions([-1, 0, 1])
    h = actions([-1, 1, 1])
    h[:, :3] = 2
    h[:, 3:6] = 1
    r = paired_metrics(m, h)
    assert r["arm_rmse"] == pytest.approx(np.sqrt(2.5))
    assert r["translation_command_rmse"] == 2 and r["rotation_command_rmse"] == 1
    assert r["gripper_sign_disagreement_percent"] == pytest.approx(100 / 3)
    assert r["midpoint_zero_sign_commands"] == 1 and r["heun_zero_sign_commands"] == 0
    assert (
        r["midpoint_within_chunk_switch_percent"] == 100
        and r["heun_within_chunk_switch_percent"] == 50
    )


def test_boundary_only_switch_and_truncated_final_prefix():
    r = execution_switches(actions([1] * 5 + [-1] * 2), [0, 5])
    assert r["across_chunk_boundary_switches"] == r["all_switches"] == 1
    assert r["within_executed_prefix_switches"] == 0
    assert (
        r["within_executed_prefix_transitions"] == 5
        and r["across_chunk_boundary_transitions"] == 1
    )
    assert r["across_chunk_boundary_percent"] == 100 and r[
        "all_percent"
    ] == pytest.approx(100 / 6)


def test_within_only_switch_and_no_cross_episode_transition():
    r = execution_switches(actions([1, -1, 1, -1, 1, 1]), [0, 5])
    assert (
        r["within_executed_prefix_switches"] == 4
        and r["across_chunk_boundary_switches"] == 0
    )
    r = execution_switches(actions([0]), [0])
    assert r["all_switches"] == r["all_transitions"] == 0 and r["all_percent"] is None
    for ticks in ([1], [0, 0], [0, 7], [0.0, 5.0]):
        with pytest.raises(ValueError):
            execution_switches(actions([1] * 7), ticks)


def test_paired_execution_summary_uses_counts_and_preserves_grouping():
    rows = []
    for s in SUITES:
        for t in range(10):
            for i in (0, 1):
                for name in NAMES:
                    # Four within-prefix changes for Heun, one boundary change for midpoint.
                    a = (
                        actions([1, -1, 1, -1, 1, 1])
                        if name.startswith("heun")
                        else actions([1] * 5 + [-1])
                    )
                    rows.append(
                        dict(
                            suite=s,
                            task=t,
                            initialization=i,
                            policy=name,
                            **execution_switches(a, [0, 5]),
                        )
                    )
    table, contrasts = summarize_execution(rows, repeats=40)
    h = next(
        r
        for r in table
        if r["policy"] == "heun_2" and r["transition_type"] == "within_executed_prefix"
    )
    assert h["switches"] == 320 and h["transitions"] == 320 and h["percent"] == 100
    d = next(
        r
        for r in contrasts
        if r["nfe"] == 2 and r["transition_type"] == "across_chunk_boundary"
    )
    assert d["heun_minus_midpoint_pp"] == d["ci95_low"] == d["ci95_high"] == -100
    with pytest.raises(ValueError):
        summarize_execution(rows[:-1], repeats=40)
