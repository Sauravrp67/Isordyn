"""Configuration and run-name checks; no model or simulator is started."""
from graphlib import TopologicalSorter

import pytest
from specs import check_names, specification

from common import (
    names,
    configuration,
    selected_cases,
    specification,
    validate_configuration,
)


def test_all_configurations_are_readable_and_named():
    assert len(names()) == 11
    assert len(names()) == len(set(names()))
    for name in names():
        cfg = configuration(name, "paper")
        assert validate_configuration(cfg) is cfg
        assert cfg["cases"]


def test_dependencies_name_other_experiments():
    graph = {
        name: set(specification(name)["dependencies"].values()) for name in names()
    }
    assert all(dependencies <= set(names()) for dependencies in graph.values())
    assert set(TopologicalSorter(graph).static_order()) == set(names())


def test_fixed_verification_sample_selects_declared_cases():
    def cases(name):
        return specification(name)["configuration"]["cases"]
    assert sum(
        len(selected_cases(name, "check", cases(name))) for name in check_names()
    ) == 10
    assert all(
        selected_cases(name, "check", cases(name))
        for name in check_names()
    )
    with pytest.raises(ValueError):
        selected_cases("physical-branching", "check", cases("physical-branching"))


def test_frozen_configuration_rejects_changes():
    for name in names():
        cfg = configuration(name, "paper")
        cfg["seed"] += 1
        with pytest.raises(ValueError):
            validate_configuration(cfg)
