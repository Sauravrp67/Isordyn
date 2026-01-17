from tests.helpers import experiment_config
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
import component_intervention as s
from component_analysis import summarize
from common import noise_key, save_arrays
from action_diagnostics import execution_switches
from robosuite.models.grippers.panda_gripper import PandaGripper
import collection as sc, physical as branching
import collection as sc


def config():
    cfg = experiment_config("arm-gripper-intervention")
    cfg.update(
        parent_run="closed-loop-solvers",
        parent_identity="fixture",
        parent_case_ids=[f"parent-{i}" for i in range(160)],
        parity_run="closed-loop-solvers",
        parity_identity="fixture",
        baseline_case_keys={
            f"{suite}/{task}/{initialization}": {
                "M": f"midpoint-{suite}-{task}-{initialization}",
                "H": f"heun-{suite}-{task}-{initialization}",
            }
            for suite, task, initialization in s.control_cohort("full")
        },
    )
    return cfg


def test_component_boundary_and_ownership():
    m = np.arange(350, dtype=np.float32).reshape(1, 50, 7)
    h = -m - 1
    for n in s.CONDITIONS:
        a = s.combine(m, h, n)
        src = {"M": m, "H": h}
        np.testing.assert_array_equal(a[:, :, :6], src[n[0]][:, :, :6])
        np.testing.assert_array_equal(a[:, :, 6], src[n[1]][:, :, 6])
        a[:] = 99
        assert m[0, 0, 0] == 0 and h[0, 0, 0] == -1
    with pytest.raises(ValueError):
        s.combine(m[:, :, :6], h, "MH")
    with pytest.raises(ValueError):
        s.combine(m, h, "invalid")




def test_paired_factorial_contrast_directions_and_interaction():
    cfg = config()
    cfg["bootstrap_repeats"] = 30
    rows = []
    # Gripper-only failure fixture: MM and HM succeed, MH and HH fail.
    for suite, task, init in s.control_cohort("full"):
        for n in s.CONDITIONS:
            actions = np.zeros((6, 7), np.float32)
            actions[:, 6] = [1, -1, 1, -1, 1, -1]
            rows.append(
                dict(
                    suite=suite,
                    task=task,
                    initialization=init,
                    condition=n,
                    success=int(n[1] == "M"),
                    actions=6,
                    policy_calls=2,
                    mean_latency_ms=1.0,
                    episode_wall_seconds=1.0,
                    **execution_switches(actions, [0, 5]),
                )
            )
    table, switch, effects, factorial, paired = summarize(rows, cfg)
    vals = {r["name"]: r["difference_pp"] for r in effects}
    assert vals == dict(
        gripper_rescue=100, gripper_degradation=100, arm_degradation=0, arm_rescue=0
    )
    assert [r["difference_pp"] for r in factorial] == [-100, 0, 0]
    assert len(paired) == 80 and len(table) == 4 and len(switch) == 12
    with pytest.raises(ValueError):
        summarize(rows[:-1], cfg)


def test_actual_panda_sign_mapping_does_not_mutate_live_gripper(monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("PYOPENGL_PLATFORM", "egl")

    g = PandaGripper.__new__(PandaGripper)
    g.current_action = np.array([0.4, -0.4])
    ctrl = SimpleNamespace(
        control_dim=6,
        use_delta=True,
        use_ori=True,
        input_min=-np.ones(6),
        input_max=np.ones(6),
        output_min=-np.ones(6),
        output_max=np.ones(6),
    )
    env = SimpleNamespace(
        _env=SimpleNamespace(
            env=SimpleNamespace(robots=[SimpleNamespace(controller=ctrl, gripper=g)])
        ),
        action_space=SimpleNamespace(shape=(7,)),
    )
    s.check_action_interface(env)
    np.testing.assert_array_equal(g.current_action, [0.4, -0.4])


@pytest.mark.parametrize("condition", ["MH", "HM"])
def test_collector_uses_own_observation_and_stops_on_partial_prefix(
    tmp_path, monkeypatch, condition
):

    cfg = config()
    case = dict(cfg["cases"][0], policy=condition)
    cfg["parent_run"] = str(tmp_path / "parents")
    cfg["action_limits"] = {k: 9 for k in s.LIMITS}
    keystr = f"{case['suite']}/{case['task']}/{case['initialization']}"

    class Env:
        def __init__(self):
            self.n = 0
            self.sent = []
            self.closed = False
            self._env = SimpleNamespace(
                env=SimpleNamespace(
                    obj_body_id={"object": 1},
                    sim=SimpleNamespace(model=SimpleNamespace(ngeom=0)),
                )
            )

        def reset(self, seed):
            return self.n, {}

        def step(self, a):
            self.sent.append(a)
            self.n += 1
            return self.n, 0, self.n == 7, False, dict(is_success=self.n == 7)

        def close(self):
            self.closed = True

    env = Env()

    def state(e):
        return dict(
            time=np.array(e.n * 0.05),
            success=np.array(e.n == 7),
            predicates=np.array([e.n == 7]),
            contacts=np.empty((0, 2), int),
            body_position=np.zeros((2, 3)),
        )

    def formatted(e, obs):
        return dict(state=np.array([obs], np.float32), task=np.array("test"))

    monkeypatch.setattr(sc, "make_environment", lambda c: env)
    monkeypatch.setattr(sc, "format_observation", formatted)
    monkeypatch.setattr(sc, "observation_digest", s.array_digest)
    monkeypatch.setattr(sc, "observation_arrays", lambda x: x)
    monkeypatch.setattr(branching, "physical_state", state)
    monkeypatch.setattr(s, "check_action_interface", lambda e: None)

    def noise(*args):
        call = args[-1]
        k, seed = noise_key(
            cfg["seed"], case["suite"], case["task"], case["initialization"], 0, call
        )
        return torch.ones(1, 50, 32), dict(key=k, seed=seed)

    monkeypatch.setattr(sc, "case_noise", noise)
    seen = []

    def predictions(adapter, obs, z, order):
        seen.append((float(obs["state"][0]), order))
        r = {}
        for source, v in [("M", 1), ("H", 2)]:
            a = np.full((1, 50, 7), v + obs["state"][0], np.float32)
            a[:, :, 6] = -1 if source == "M" else 1
            r[source] = dict(
                actions=a,
                normalized=a.copy(),
                latent=np.zeros((1, 50, 32), np.float32),
                nfe=2,
                latency_ms=1.0,
            )
        return r, 3.0

    monkeypatch.setattr(s, "predict_sources", predictions)
    initial = state(env)
    obs = formatted(env, 0)
    nk = noise(None, cfg, case, 0)[1]
    sources, _ = predictions(None, obs, None, ["M", "H"])
    seen.clear()
    cfg["baseline_case_keys"] = {keystr: {}}
    cfg["parent_case_ids"] = []
    for source in ("M", "H"):
        d = Path(cfg["parent_run"]) / "cases" / source
        d.mkdir(parents=True)
        save_arrays(
            d / "trajectory.npz",
            call0_noise=np.ones((1, 50, 32), np.float32),
            **{
                "call0_" + f: sources[source][f]
                for f in ("actions", "normalized", "latent")
            },
        )
        (d / "record.json").write_text(
            json.dumps(
                dict(
                    initial_state_sha256=s.array_digest(initial),
                    initial_observation_sha256=s.array_digest(obs),
                    calls=[dict(noise=nk, observation_sha256=s.array_digest(obs))],
                )
            )
        )
        (d / "complete.json").write_text("{}")
        cfg["baseline_case_keys"][keystr][source] = source
        cfg["parent_case_ids"].append(source)
    probe = dict(
        codec_name="h264",
        width=512,
        height=256,
        r_frame_rate="20/1",
        nb_read_frames="8",
    )

    class Video:
        def __init__(self, path):
            Path(path).write_bytes(b"fixture")

        def append(self, obs):
            pass

        def close(self):
            return probe

        def abort(self):
            pass

    monkeypatch.setattr(s, "Video", Video)
    out = tmp_path / "run"
    out.mkdir()
    s.collect_case(None, cfg, case, out)
    r = json.loads((out / "record.json").read_text())
    assert (
        r["actions"] == 7
        and r["nfe"] == 8
        and r["warmup_nfe"] == 4
        and r["success"]
        and env.closed
    )
    assert [v[0] for v in seen] == [0, 0, 5] and seen[0][1] == seen[1][1][::-1]
    assert len(env.sent) == 7 and env.sent[5][0] == (6 if condition == "MH" else 7)
    assert all(a[6] == (1 if condition == "MH" else -1) for a in env.sent)
    monkeypatch.setattr(s, "video_probe", lambda p: probe)
    checked = s.validate_hybrid(out, r, cfg, {}, {})
    assert checked["success"] == 1
    with np.load(out / "trajectory.npz") as z:
        arrays = dict(z)
    arrays["call1_actions"][0, 0, 6] *= -1
    save_arrays(out / "trajectory.npz", **arrays)
    with pytest.raises(AssertionError):
        s.validate_hybrid(out, r, cfg, {}, {})


def test_source_inputs_immutable_and_nfe_checked(monkeypatch):

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(sc, "observation_digest", s.array_digest)
    obs = {"state": np.zeros(7, np.float32)}
    noise = torch.zeros(1, 50, 32)
    seen = []

    def good(adapter, o, z, p):
        seen.append((id(o), id(z), p["solver"]))
        return dict(nfe=2, latency_ms=1)

    monkeypatch.setattr(sc, "timed_prediction", good)
    result, _ = s.predict_sources(None, obs, noise, ["H", "M"])
    assert [v[2] for v in seen] == ["heun", "midpoint"]
    assert all(v[:2] == (id(obs), id(noise)) for v in seen)
    for failure in ("noise", "observation", "nfe"):

        def bad(adapter, o, z, p):
            if failure == "noise":
                z.add_(1)
            if failure == "observation":
                o["state"][0] += 1
            return dict(nfe=3 if failure == "nfe" else 2)

        monkeypatch.setattr(sc, "timed_prediction", bad)
        with pytest.raises(ValueError):
            s.predict_sources(None, obs, noise, ["M", "H"])
