from tests.helpers import experiment_config
import copy
import json
from pathlib import Path
import numpy as np
import pytest
import torch
import closed_loop as study
from collection import cohort, video_frame
from common import (
    array_digest, interval, paired_counts, task_bootstrap_indices,
    noise_key,
)
from common import save_arrays
import collection as collect, physical as branching


def config():
    cfg = experiment_config("closed-loop-solvers")
    return cfg




def test_task_bootstrap_preserves_both_initializations():
    keys = cohort("full")
    draws = task_bootstrap_indices(keys, 40, 2)
    assert draws.shape == (40, 80)
    for row in draws:
        for j in range(0, 80, 2):
            a, b = keys[row[j]], keys[row[j + 1]]
            assert a[:2] == b[:2] and (a[2], b[2]) == (0, 1)
        assert [sum(keys[i][0] == s for i in row) for s in study.SUITES] == [20] * 4


def test_paired_counts_and_boundary_interval():
    assert paired_counts([1, 1, 0, 0], [1, 0, 1, 0]) == dict(
        n11=1, n10=1, n01=1, n00=1
    )
    # Explicitly expose degeneration; it must never become an equivalence result.
    assert interval(np.zeros(100)) == [0.0, 0.0]


def test_raw_analysis_pairing_censoring_and_corruption(monkeypatch, tmp_path):

    cfg = config()
    cfg["action_limits"] = {s: 2 for s in study.SUITES}
    cfg["bootstrap_repeats"] = 20
    probe = dict(
        codec_name="h264",
        width=512,
        height=256,
        r_frame_rate="20/1",
        nb_read_frames="3",
    )
    monkeypatch.setattr(study, "video_probe", lambda p: probe)
    cases = []
    for j, c in enumerate(cfg["cases"]):
        d = tmp_path / str(j)
        d.mkdir()
        p = next(p for p in cfg["policies"] if p["name"] == c["policy"])
        success = p["solver"] == "power_two"
        initial = dict(time=np.array(0.0))
        study.save_arrays(d / "initial_state.npz", **initial)
        k, seed = noise_key(
            cfg["seed"], c["suite"], c["task"], c["initialization"], 0, 0
        )
        r = dict(
            case=c,
            policy=p,
            actions=2,
            action_limit=2,
            execution_horizon=5,
            nfe=p["nfe"],
            warmup_nfe=p["nfe"],
            calls=[
                dict(
                    tick=0, noise=dict(key=k, seed=seed), nfe=p["nfe"], latency_ms=10.0
                )
            ],
            initial_state_sha256=array_digest(initial),
            initial_observation_sha256="same",
            flags=[
                dict(success=False, terminated=False, truncated=False),
                dict(success=success, terminated=success, truncated=False),
            ],
            success=success,
            end_reason="success" if success else "timeout",
            censored=not success,
            completion_step=2 if success else None,
            video=probe,
            final_predicates=[success],
            mean_latency_ms=10.0,
            p95_latency_ms=10.0,
            episode_wall_seconds=1.0,
            video_bytes=100,
        )
        arrays = dict(
            executed_actions=np.zeros((2, 7)), call0_actions=np.zeros((1, 50, 7))
        )
        for step in range(3):
            arrays[f"step{step}_time"] = np.array(step * 0.05)
            arrays[f"step{step}_success"] = np.array(success and step == 2)
            arrays[f"step{step}_predicates"] = np.array([success and step == 2])
        save_arrays(d / "trajectory.npz", **arrays)
        cases.append((d, r))
    result = study.analyze(tmp_path, cfg, cases)
    assert result["episodes"] == 48 and result["videos_verified"] == 48
    pt = next(r for r in result["contrasts"] if r["policy"] == "power_two_2")
    assert pt["n10"] == 4 and pt["delta_pp"] == 100 and pt["bootstrap_degenerate"]
    assert (
        next(r for r in result["table"] if r["policy"] == "euler_2")["successes"] == 0
    )
    bad = copy.deepcopy(cases)
    bad[0][1]["completion_step"] = 1
    with pytest.raises(ValueError, match="censoring"):
        study.analyze(tmp_path, cfg, bad)
    bad = copy.deepcopy(cases)
    bad[0][1]["calls"][0]["noise"]["seed"] += 1
    with pytest.raises(ValueError, match="Noise"):
        study.analyze(tmp_path, cfg, bad)


def test_mp4_stream_decode_and_camera_layout(tmp_path):
    left = np.zeros((256, 256, 3), np.uint8)
    left[:128, :, 0] = 255
    right = np.zeros_like(left)
    right[:, :, 1] = 255
    obs = dict(pixels=dict(image=left, image2=right))
    f = video_frame(obs)
    assert f.shape == (256, 512, 3) and f[200, 10, 0] == 255 and f[0, 300, 1] == 255
    writer = study.Video(tmp_path / "episode.mp4")
    for _ in range(6):
        writer.append(obs)
    probe = writer.close()
    assert int(probe["nb_read_frames"]) == 6


@pytest.mark.parametrize(
    "success_at,truncated_at,expected_steps,expected_reason",
    [(3, None, 3, "success"), (None, 4, 4, "truncated"), (None, None, 7, "timeout")],
)
def test_closed_loop_stops_and_preserves_partial_prefix(
    monkeypatch, tmp_path, success_at, truncated_at, expected_steps, expected_reason
):

    c = config()
    case = c["cases"][0]
    c["action_limits"] = dict(c["action_limits"])
    c["action_limits"][case["suite"]] = 7

    class Env:
        task_description = "mock"

        def reset(self, seed):
            self.n = 0
            return self.obs(), {}

        def obs(self):
            return dict(state=torch.tensor([[float(self.n)]]), task="mock")

        def step(self, a):
            self.n += 1
            return (
                self.obs(),
                0.0,
                False,
                self.n == truncated_at,
                dict(is_success=self.n == success_at),
            )

        def close(self):
            pass

    env = Env()

    def physical(e):
        return dict(
            time=np.array(e.n * 0.05),
            success=np.array(e.n == success_at),
            predicates=np.array([e.n == success_at]),
            qpos=np.array([e.n], float),
        )

    class FakeVideo:
        def __init__(self, p):
            self.p = p
            self.n = 0
            p.write_bytes(b"fake")

        def append(self, obs):
            self.n += 1

        def close(self):
            return dict(nb_read_frames=str(self.n))

        def abort(self):
            pass

    monkeypatch.setattr(study, "Video", FakeVideo)
    monkeypatch.setattr(collect, "make_environment", lambda case: env)
    monkeypatch.setattr(collect, "format_observation", lambda e, o: o)
    monkeypatch.setattr(branching, "physical_state", physical)

    def noise(adapter, cfg, case, idx):
        k, s = noise_key(
            cfg["seed"],
            case["suite"],
            case["task"],
            case["initialization"],
            case["replicate"],
            idx,
        )
        return torch.zeros(1, 50, 32), dict(key=k, seed=s)

    monkeypatch.setattr(collect, "case_noise", noise)

    def prediction(adapter, obs, noise, p):
        a = np.full((1, 50, 7), float(obs["state"][0, 0]), np.float32)
        return dict(
            actions=a,
            normalized=a,
            latent=np.zeros((1, 50, 32), np.float32),
            nfe=p["nfe"],
            latency_ms=2.0,
        )

    monkeypatch.setattr(collect, "timed_prediction", prediction)
    d = tmp_path / "cases" / "abc"
    d.mkdir(parents=True)
    study.collect_case(None, c, case, d)
    r = json.loads((d / "record.json").read_text())
    assert r["actions"] == expected_steps and r["end_reason"] == expected_reason
    assert len(r["calls"]) == (expected_steps + 4) // 5 and r["video"][
        "nb_read_frames"
    ] == str(expected_steps + 1)
    assert r["completion_step"] == (3 if success_at else None)
    with np.load(d / "trajectory.npz") as z:
        assert len(z["executed_actions"]) == expected_steps
        if expected_steps == 7:
            assert np.all(z["executed_actions"][5:] == 5)
