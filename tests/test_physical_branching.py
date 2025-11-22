from tests.helpers import experiment_config
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
import physical as study
import physical as branching
import collection as collection, physical as branching


def config():
    cfg = experiment_config("physical-branching")
    return cfg




def test_temporal_selection_uses_duration_not_ordinal_request_fraction():
    assert study.select_requests([0, 5, 10, 15, 20, 25], 28) == [1, 3, 4]
    # Nearest request, tie breaks toward earlier time; duplicates are never substituted.
    assert study.select_requests([0, 5, 10, 15, 20], 25) == [1, 2, 4]
    with pytest.raises(ValueError):
        study.select_requests([0, 5], 8)
    with pytest.raises(ValueError):
        study.select_requests([0, 5, 100], 101)


def physical(env):
    p = np.array([env.x, 0.0, 0.0])
    b = np.array([[0.0, 0.0, 0.0], p])
    return dict(
        qpos=p.copy(),
        qvel=np.zeros(3),
        ctrl=np.zeros(7),
        body_position=b,
        body_quaternion=np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        robot_position=p,
        robot_rotation=np.eye(3).ravel(),
        gripper_qpos=np.array([0.0, 0.0]),
        contacts=np.empty((0, 2), dtype=np.int64),
        predicates=np.array([False]),
        success=np.array(False),
        time=np.array(env.time),
    )


class Env:
    task_description = "mock"
    init_state_id = 0

    def __init__(self):
        self.x = 0.0
        self.time = 0.0
        self.steps = 0
        model = SimpleNamespace(ngeom=0, nbody=2, body_id2name=lambda i: f"body{i}")
        self._env = SimpleNamespace(
            env=SimpleNamespace(
                objects_dict={"object": None},
                obj_body_id={"object": 1},
                sim=SimpleNamespace(model=model),
                parsed_problem={"goal_state": []},
            )
        )

    def reset(self, seed=None):
        self.x = 0.0
        self.time = 0.0
        self.steps = 0
        return self.obs(), {}

    def obs(self):
        return dict(state=torch.tensor([[self.x]], dtype=torch.float32), task="mock")

    def step(self, a):
        self.x += float(a[0]) * 0.05
        self.time += 0.05
        self.steps += 1
        return self.obs(), 0.0, False, False, dict(is_success=False)

    def close(self):
        pass


class Snapshot:
    def __init__(self, env):
        self.env = env
        self.saved = (env.x, env.time, env.steps)

    def restore(self):
        self.env.x, self.env.time, self.env.steps = self.saved

    def integration_state(self):
        return np.array(self.saved)

    def inventory(self):
        return dict(mock=True)


def test_fixed_ten_continues_success_and_saves_initial_state(monkeypatch):

    monkeypatch.setattr(branching, "physical_state", physical)
    env = Env()
    original = env.step

    def success(a):
        obs, reward, _, _, info = original(a)
        return obs, reward, True, False, dict(is_success=True)

    env.step = success
    states, flags = study.execute_ten(env, np.ones((50, 7), np.float32))
    assert len(states) == 11 and len(flags) == 10 and env.steps == 10
    assert states[0]["time"] == 0 and states[-1]["time"] == pytest.approx(0.5)
    assert all(f["success"] for f in flags)


def test_metrics_use_prefix_cm_and_exclude_fixtures():
    env = Env()
    a = [physical(env) for _ in range(11)]
    b = copy.deepcopy(a)
    for s in b[1:]:
        s["robot_position"][0] = 0.02
        s["body_position"][1, 0] = 0.03
        s["body_position"][0, 0] = 100
    z = np.zeros((1, 50, 7))
    other = z.copy()
    other[:, 10:] = 100
    other[:, :10] = 2
    m, curve = study.metrics(a, b, z, other, z, other, [1])
    assert m["action_rmse"] == 2 and m["ee_mean_cm"] == pytest.approx(2)
    assert (
        m["object_mean_cm"] == pytest.approx(3)
        and curve[0] == 0
        and curve[-1] == pytest.approx(2)
    )
    assert study.angle([[1, 0, 0, 0]], [[-1, 0, 0, 0]])[0] == 0


def test_bootstrap_preserves_whole_parents_and_pairs():
    keys = [
        dict(suite=s, task=t, parent=f"{s}{t}{p}", phase=phase)
        for s in ("a", "b")
        for t in range(3)
        for p in range(2)
        for phase in study.PHASES
    ]
    draws = study.bootstrap_indices(keys, 30, 11)
    assert draws.shape == (30, 36)
    for row in draws:
        for triple in row.reshape(-1, 3):
            assert len({keys[i]["parent"] for i in triple}) == 1
            assert [keys[i]["phase"] for i in triple] == study.PHASES
    assert study.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1)
    assert np.isnan(study.spearman([1, 1, 1], [1, 2, 3]))


def test_mock_collection_raw_analysis_plot_and_corruption(tmp_path, monkeypatch):

    monkeypatch.setattr(collection, "make_environment", lambda c: Env())
    monkeypatch.setattr(collection, "format_observation", lambda e, o: o)
    monkeypatch.setattr(branching, "physical_state", physical)
    monkeypatch.setattr(branching, "LiberoSnapshot", Snapshot)

    def predict(adapter, obs, noise, p):
        z = np.full(
            (1, 50, 7), (1 + 0.01 * float(obs["state"][0, 0])) / p["nfe"], np.float32
        )
        if p["solver"] == "power_two":
            z *= 0.8
        latent = np.zeros((1, 50, 32), np.float32)
        latent[:, :, :7] = z
        return dict(
            actions=z.copy(), normalized=z, latent=latent, nfe=p["nfe"], latency_ms=1.0
        )

    monkeypatch.setattr(collection, "timed_prediction", predict)
    adapter = SimpleNamespace(noise=lambda seed: torch.zeros((1, 50, 32)), device="cpu")
    cfg = config()
    cfg["parent_limits"] = {s: 25 for s in study.SUITES}
    cfg["bootstrap_repeats"] = 40
    case = cfg["cases"][0]
    directory = tmp_path / "case"
    directory.mkdir()
    study.collect_case(adapter, cfg, case, directory)
    record = json.loads((directory / "record.json").read_text())
    result = study.analyze(tmp_path, cfg, [(directory, record)])
    assert result["states"] == 3 and result["raw_control_gates_passed"] == 6
    assert result["branch_expert_evaluations"] == 3108
    for c in result["correspondence"]:
        assert c["delta_action"]["value"] > 0 and c["delta_physical_cm"]["value"] > 0
    (tmp_path / "analysis.json").write_text(json.dumps(result))
    study.plot(tmp_path, result)
    assert len(list(tmp_path.glob("*.png"))) == 3
    f = directory / "early_physical.npz"
    with np.load(f) as data:
        raw = {k: data[k] for k in data.files}
    raw["identical_replay_1_robot_position"] = np.ones(3)
    np.savez_compressed(f, **raw)
    with pytest.raises(ValueError, match="restoration"):
        study.analyze(tmp_path, cfg, [(directory, record)])
