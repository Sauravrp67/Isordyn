"""Frozen experiment settings and policy configurations."""

from copy import deepcopy

from policy import grid_nodes
from tasks import (
    ADDITIONAL_CASES, CHECK_CASES, OFFLINE_SUITES, REFERENCE_CASES, SUITES, TASK_TEXT,
)


def _solver(solver, nfe, alpha=None, name=None):
    policy = dict(name=name or f"{solver}_{nfe}", solver=solver, nfe=nfe,
                  nodes=grid_nodes(nfe, solver))
    if alpha is not None:
        policy["alpha"] = alpha
    return policy


def _rk2(alpha, nfe):
    name = (f"midpoint_{nfe}" if alpha == 0.5 else
            f"heun_{nfe}" if alpha == 1 else
            f"rk2_a{str(alpha).replace('.', 'p')}_{nfe}")
    return _solver("rk2", nfe, alpha, name)


def _methods(methods, budgets):
    return [_solver(method, nfe) for method in methods for nfe in budgets[method]]


METHOD_BUDGETS = {
    "euler": (1, 2, 4, 6, 10, 20),
    "ab2": (2, 4, 6, 10, 20),
    "midpoint": (2, 4, 6, 10, 20),
    "heun": (2, 4, 6, 10, 20),
    "power_half": (1, 2, 4, 6, 10, 20),
    "power_two": (1, 2, 4, 6, 10, 20),
    "rk4": (4, 20),
}
FAMILIES = tuple(METHOD_BUDGETS)[:-1]


def _budget_policies(methods, budgets=(2, 4)):
    return [_solver(method, nfe) for nfe in budgets for method in methods]


def _offline_cases(reference_only=False):
    cases = []
    for i, (episode, frame, exposed) in enumerate(REFERENCE_CASES):
        suite_index, task = divmod(i, 10)
        cases.append(_observation_case(suite_index, task, episode, frame, exposed, True))
    if reference_only:
        return cases
    for i, encoded in enumerate(ADDITIONAL_CASES):
        suite_index, task = divmod(i, 10)
        for item in encoded.split():
            episode, frame = item.rstrip("!").split(":")
            cases.append(_observation_case(
                suite_index, task, int(episode), int(frame), item.endswith("!"), False
            ))
    return cases


def _observation_case(suite_index, task, episode, frame, exposed, reference):
    suite = OFFLINE_SUITES[suite_index]
    return dict(
        suite=suite, task=task, initialization=episode, replicate=0,
        call=frame, episode=episode, frame=frame,
        previously_inspected=True,
        observation=f"inputs/observations/ep{episode:04d}_frame{frame:04d}.npz",
        task_language=TASK_TEXT[suite_index * 10 + task],
        exposed_before_selection=bool(exposed), reference_validation=reference,
    )


def _cohort(initializations=(0, 1), policies=(), inspected=True):
    cases = []
    for suite in SUITES:
        for task in range(10):
            for initialization in initializations:
                base = dict(suite=suite, task=task, initialization=initialization,
                            replicate=0, previously_inspected=inspected)
                if policies:
                    cases.extend({**base, "policy": name} for name in policies)
                else:
                    cases.append(base)
    return cases


def _config(name, study, seed, policies, cases, **fields):
    config = dict(
        schema="numerical_behavior_v1", study=study, name=name,
        evidence_status="development", precision="fp32",
        prediction_horizon=50, execution_horizon=5, seed=seed,
        policies=policies, cases=cases,
    )
    config.update(fields)
    return config


ACTION_LIMITS = dict(libero_spatial=280, libero_object=280,
                     libero_goal=300, libero_10=520)
CONTRASTS = [
    dict(name="gripper_rescue", left="HM", right="HH"),
    dict(name="gripper_degradation", left="MM", right="MH"),
    dict(name="arm_degradation", left="MM", right="HM"),
    dict(name="arm_rescue", left="MH", right="HH"),
]
STAGE_CONTRASTS = [
    dict(name=name, left=left, right=right)
    for name, left, right in (
        ("state_at_time005", "A", "C"), ("state_at_time0", "B", "D"),
        ("time_at_state095", "A", "B"), ("time_at_state1", "C", "D"),
        ("joint_vs_heun", "A", "D"),
    )
]
RK2_ALPHAS = (0.5, 0.625, 0.75, 0.875, 0.95, 1.0)
RK2_NEW_ALPHAS = RK2_ALPHAS[1:-1]
DIAGNOSTIC_POLICIES = [
    dict(name=name, solver="diagnostic_heun", nfe=2,
         state_fraction=fraction, second_time=time, weights=[0.5, 0.5])
    for name, fraction, time in (
        ("A", 0.95, 0.05), ("B", 0.95, 0.0), ("C", 1.0, 0.05)
    )
]
SOURCE_POLICIES = {
    key: dict(name=f"{method}_2", solver=method, nfe=2, nodes=[1.0, 0.0])
    for key, method in (("M", "midpoint"), ("H", "heun"))
}


def _register(name, config, dependencies=()):
    if len(dependencies) == 2 and isinstance(dependencies[0], str):
        dependencies = (dependencies,)
    return dict(
        schema="flowprobe_experiment_v1", experiment=name,
        dependencies=dict(dependencies), configuration=config,
    )


SOLVER_POLICIES = _methods(FAMILIES, METHOD_BUDGETS) + [
    _solver("rk4", nfe) for nfe in METHOD_BUDGETS["rk4"]
]
SMALL_SOLVERS = ("euler", "power_half", "power_two")
RK2_POLICIES = [_rk2(a, n) for n in (2, 4) for a in RK2_ALPHAS]
RK2_CONTROL_POLICIES = [_rk2(a, n) for n in (2, 4) for a in RK2_NEW_ALPHAS]
COMPONENT_POLICIES = [
    dict(name=name, kind="component_hybrid", arm_source=name[0],
         gripper_source=name[1], actual_nfe=4,
         composition="postprocessed_7d_before_libero", sources=SOURCE_POLICIES)
    for name in ("MH", "HM")
]
ENDPOINT_POLICIES = [
    dict(name=f"h_t{str(t).replace('.', 'p')}", state_fraction=1.0, second_time=t)
    for t in (0.0, 0.001, 0.005, 0.01, 0.025, 0.05)
] + [
    dict(name="a95_t0", state_fraction=0.95, second_time=0.0),
    dict(name="a95_t05", state_fraction=0.95, second_time=0.05),
]


SPECS = {
    "solver-latency-accuracy": _register(
        "solver-latency-accuracy",
        _config("solver-latency-accuracy", "numerical_reference", 20261105,
                SOLVER_POLICIES, _offline_cases(), warmups=2, stage_traces=False,
                reference=dict(rk4_nfe=[64, 128, 256, 512, 1024],
                               agreement_atol=1e-4, agreement_rtol=1e-4,
                               separation_factor=10), phase="bounded",
                timing_repeats=3, measure_expert=True),
    ),
    "flow-progress": _register(
        "flow-progress",
        _config("flow-progress", "numerical_flow", 20261105,
                _budget_policies(SMALL_SOLVERS), _offline_cases(True),
                phase="mechanism", reference_nfe=1024, delta=1/256,
                local_h=1/32, action_dimensions=7),
        ("parent", "solver-latency-accuracy"),
    ),
    "trajectory-disagreement": _register(
        "trajectory-disagreement",
        _config("trajectory-disagreement", "numerical_trajectory", 20261105,
                _budget_policies(("euler", "power_two"), (2, 4)),
                _offline_cases(True), phase="trajectory_disagreement",
                reference_nfe=1024, action_dimensions=7),
        ("parent", "flow-progress"),
    ),
    "physical-branching": _register(
        "physical-branching",
        _config("physical-branching", "physical_branching", 20261107,
                [_solver(m, n) for n in (2, 4) for m in ("euler", "power_two")]
                + [_solver("rk4", 1024)], _cohort(), phase="full",
                branch_horizon=10, parent_nfe=4, parent_limits=ACTION_LIMITS,
                sample_fractions=[0.2, 0.5, 0.8], restore_atol=1e-10,
                bootstrap_repeats=2000),
    ),
    "closed-loop-solvers": _register(
        "closed-loop-solvers",
        _config("closed-loop-solvers", "closed_loop_success", 20261107,
                _budget_policies(FAMILIES), _cohort(policies=[
                    p["name"] for p in _budget_policies(FAMILIES)
                ]), phase="full", action_limits=ACTION_LIMITS,
                bootstrap_repeats=10000,
                primary_contrasts=["power_two_2", "power_two_4"]),
    ),
    "rk2-stage-placement": _register(
        "rk2-stage-placement",
        _config("rk2-stage-placement", "rk2_offline", 20261105,
                RK2_POLICIES, _offline_cases(), bootstrap_repeats=10000),
        ("parent", "solver-latency-accuracy"),
    ),
    "rk2-control-outcomes": _register(
        "rk2-control-outcomes",
        _config("rk2-control-outcomes", "rk2_control", 20261107,
                RK2_CONTROL_POLICIES,
                _cohort(policies=[p["name"] for p in RK2_CONTROL_POLICIES]),
                parent_policies=["midpoint_2", "midpoint_4", "heun_2", "heun_4"],
                bootstrap_repeats=10000, action_limits=ACTION_LIMITS),
        (("parent", "closed-loop-solvers"), ("offline", "rk2-stage-placement")),
    ),
    "arm-gripper-intervention": _register(
        "arm-gripper-intervention",
        _config("arm-gripper-intervention", "component_factorial", 20261107,
                COMPONENT_POLICIES, _cohort(policies=("MH", "HM")),
                parent_policies=["midpoint_2", "heun_2"],
                baseline_source_policies={"M": "midpoint_2", "H": "heun_2"},
                reset_reference=True, action_limits=ACTION_LIMITS,
                bootstrap_repeats=10000, contrasts=CONTRASTS),
        (("parent", "closed-loop-solvers"), ("parity", "rk2-stage-placement")),
    ),
    "endpoint-sensitivity": _register(
        "endpoint-sensitivity",
        _config("endpoint-sensitivity", "endpoint_sensitivity", 20261105,
                ENDPOINT_POLICIES, _offline_cases(), bootstrap_repeats=10000,
                bootstrap_seed=6303),
        ("parent", "rk2-stage-placement"),
    ),
    "stage-input-intervention": _register(
        "stage-input-intervention",
        _config("stage-input-intervention", "endpoint_control", 20261107,
                DIAGNOSTIC_POLICIES, _cohort(policies=("A", "B", "C")),
                parent_policies=["heun_2"],
                baseline_source_policies={"D": "heun_2"},
                reset_reference=True, action_limits=ACTION_LIMITS,
                bootstrap_repeats=10000, contrasts=STAGE_CONTRASTS),
        (("parent", "closed-loop-solvers"), ("offline", "endpoint-sensitivity")),
    ),
    "independent-validation": _register(
        "independent-validation",
        _config("independent-validation", "independent_validation", 20261107,
                [_solver("midpoint", 2), _solver("heun", 2),
                 _solver("rk2", 2, 0.95, "rk2_a0p95_2")] + DIAGNOSTIC_POLICIES,
                _cohort((2, 3), ("midpoint_2", "heun_2", "rk2_a0p95_2", "A", "B", "C"),
                        inspected=False),
                evidence_status="independent_replication", bootstrap_repeats=10000,
                bootstrap_seed=20261107,
                primary_contrasts=["midpoint_minus_heun", "state_time_interaction",
                                   "A_minus_RK2_095"], action_limits=ACTION_LIMITS),
    ),
}


def names():
    return sorted(SPECS)


def check_names():
    return sorted(CHECK_CASES)


def specification(name):
    if name not in SPECS:
        raise ValueError(f"Unknown experiment: {name}")
    return deepcopy(SPECS[name])


def selected_cases(name, scope, cases):
    if scope == "paper":
        return deepcopy(cases)
    if scope != "check" or name not in CHECK_CASES:
        raise ValueError(f"No fixed check sample for {name}")
    selectors = CHECK_CASES[name]
    return [
        deepcopy(next(case for case in cases
                      if all(case.get(key) == value for key, value in selector.items())))
        for selector in selectors
    ]
