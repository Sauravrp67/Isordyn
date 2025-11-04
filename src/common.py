"""Shared case, seed, file and paired-analysis helpers."""

import copy
import csv
import hashlib
import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def video_probe(path):
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,nb_read_frames,r_frame_rate,codec_name",
            "-of", "json", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)["streams"][0]


SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
ROOT = Path(__file__).resolve().parents[1]
from specs import names, selected_cases, specification

GENERATED_FIELDS = {
    "parent_run", "parent_identity", "parent_case_ids", "offline_run",
    "offline_identity", "parity_run", "parity_identity", "baseline_case_keys",
    "reset_reference_run",
}


def configuration(name, scope):
    cfg = copy.deepcopy(specification(name)["configuration"])
    cfg["cases"] = selected_cases(name, scope, cfg["cases"])
    cfg.update(experiment=name, scope=scope)
    return cfg


def validate_configuration(cfg):
    expected = configuration(cfg["experiment"], cfg["scope"])
    actual = {
        key: value for key, value in cfg.items() if key not in GENERATED_FIELDS
    }
    expected = {
        key: value for key, value in expected.items() if key not in GENERATED_FIELDS
    }
    if actual != expected:
        raise ValueError("Experiment configuration differs from its frozen specification")
    return cfg


def configuration_for_run(path, scope="paper"):
    return configuration(Path(path).name, scope)


def bind_dependencies(name, scope, output_root):
    cfg = configuration(name, scope)
    for role, dependency in specification(name)["dependencies"].items():
        path = Path(output_root) / dependency
        cases = verified_cases(path, configuration(dependency, scope))
        cfg[f"{role}_run"] = str(path)
        cfg[f"{role}_identity"] = dependency
        if role != "parent":
            continue

        if cfg.get("parent_policies"):
            wanted = set(cfg["parent_policies"])
            cases = [(d, r) for d, r in cases if r["case"].get("policy") in wanted]
        elif "observation" in cfg["cases"][0]:
            wanted = {case_id(case) for case in cfg["cases"]}
            cases = [(d, r) for d, r in cases if d.name in wanted]

        cfg["parent_case_ids"] = sorted(directory.name for directory, _ in cases)
        source_policies = cfg.get("baseline_source_policies", {})
        if source_policies:
            baseline_keys = {}
            for directory, record in cases:
                case = record["case"]
                key = f"{case['suite']}/{case['task']}/{case['initialization']}"
                for source, policy in source_policies.items():
                    if case.get("policy") == policy:
                        baseline_keys.setdefault(key, {})[source] = directory.name
            if len(source_policies) == 1:
                cfg["baseline_case_keys"] = {
                    key: next(iter(sources.values()))
                    for key, sources in baseline_keys.items()
                }
            else:
                cfg["baseline_case_keys"] = baseline_keys
        if cfg.get("reset_reference"):
            cfg["reset_reference_run"] = str(path)
    return validate_configuration(cfg)


@contextmanager
def in_workspace(directory):
    previous = Path.cwd()
    os.chdir(Path(directory).resolve())
    try:
        yield
    finally:
        os.chdir(previous)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def array_digest(arrays):
    h = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        value = np.asarray(value)
        h.update(name.encode())
        h.update(str((value.shape, value.dtype)).encode())
        h.update(value.tobytes())
    return h.hexdigest()


def observation_digest(observation):
    return array_digest(observation)


def case_id(case):
    """Readable directory name from the fields that identify a collected case."""
    fields = (
        "suite", "task", "initialization", "episode", "frame", "replicate",
        "call", "policy",
    )
    values = [str(case[field]) for field in fields if field in case]
    return "-".join(values)


def noise_key(seed, suite, task, initialization, replicate, call):
    if suite not in SUITES or any(
        type(x) is not int or x < 0
        for x in (seed, task, initialization, replicate, call)
    ):
        raise ValueError(
            "Noise key needs a named suite and nonnegative integer components"
        )
    key = dict(
        version="noise_v1",
        seed=seed,
        suite=suite,
        task=task,
        initialization=initialization,
        replicate=replicate,
        call=call,
    )
    # Torch's portable positive signed range; full SHA key is retained alongside seed.
    return key, int(digest(key)[:16], 16) & ((1 << 63) - 1)


def rmse(x, y):
    return float(
        np.sqrt(np.mean((np.asarray(x, dtype=float) - np.asarray(y, dtype=float)) ** 2))
    )


def task_bootstrap_indices(keys, repeats, seed):
    """Resample tasks within each suite, keeping each task's paired rows together."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(repeats):
        indices = []
        for suite in SUITES:
            tasks = sorted({task for name, task, _ in keys if name == suite})
            for task in rng.choice(tasks, len(tasks), replace=True):
                indices.extend(
                    index
                    for index, (name, case_task, _) in enumerate(keys)
                    if name == suite and case_task == task
                )
        draws.append(indices)
    return np.asarray(draws, dtype=int)


def interval(values):
    return [float(value) for value in np.percentile(values, [2.5, 97.5])]


def paired_counts(method, baseline):
    method = np.asarray(method, dtype=bool)
    baseline = np.asarray(baseline, dtype=bool)
    return dict(
        n11=int(np.sum(method & baseline)),
        n10=int(np.sum(method & ~baseline)),
        n01=int(np.sum(~method & baseline)),
        n00=int(np.sum(~method & ~baseline)),
    )


def verified_cases(path, cfg):
    """Read the cases declared by a frozen experiment configuration."""
    cfg = validate_configuration(cfg)
    result = []
    for case in cfg["cases"]:
        key = case_id(case)
        directory = Path(path) / "cases" / key
        record = json.loads((directory / "record.json").read_text())
        recorded_case = {
            field: value
            for field, value in record["case"].items()
            if field != "observation_sha256"
        }
        if recorded_case != case:
            raise ValueError(f"Case data does not match the experiment config: {key}")
        result.append((directory, record))
    return result


def save_arrays(path, **arrays):
    """Atomic compressed payload; object arrays are never permitted."""
    if any(np.asarray(a).dtype.hasobject for a in arrays.values()):
        raise ValueError("Object arrays are not portable artifacts")
    path = Path(path)
    with path.with_suffix(".tmp").open("wb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    path.with_suffix(".tmp").replace(path)


def recording_path(case_directory, record=None):
    """Return a case video path in the run-level recordings directory."""
    case_directory = Path(case_directory)
    run_directory = case_directory.parent.parent
    if record and record.get("recording"):
        return run_directory / record["recording"]
    return run_directory / "recordings" / f"{case_directory.name}.mp4"


def save_figure(directory, figure, name, pyplot, dpi=180):
    """Write the PNG and PDF version of one paper figure."""
    paths = []
    for extension in ("png", "pdf"):
        path = Path(directory) / f"{name}.{extension}"
        figure.savefig(path, dpi=dpi, bbox_inches="tight")
        paths.append(path)
    pyplot.close(figure)
    return paths




def validate_episode(directory, r, cfg, p, noise_hashes, fingerprints):
    c = r["case"]
    key = (c["suite"], c["task"], c["initialization"])
    n = r["actions"]
    calls = r["calls"]
    if (
        r["policy"] != p
        or r["action_limit"] != cfg["action_limits"][c["suite"]]
        or r["execution_horizon"] != 5
        or not 1 <= n <= r["action_limit"]
        or len(calls) != (n + 4) // 5
        or len(r["flags"]) != n
        or r["nfe"] != len(calls) * p["nfe"]
        or r["warmup_nfe"] != p["nfe"]
    ):
        raise ValueError("Episode protocol/workload mismatch")
    fp = (r["initial_observation_sha256"], r["initial_state_sha256"])
    if key in fingerprints and fingerprints[key] != fp:
        raise ValueError("Cross-run paired reset mismatch")
    fingerprints[key] = fp
    with np.load(directory / "initial_state.npz") as initial:
        if array_digest(dict(initial)) != fp[1]:
            raise ValueError("Initial state hash mismatch")
    with np.load(directory / "trajectory.npz", allow_pickle=False) as raw:
        executed = raw["executed_actions"]
        if executed.shape != (n, 7) or not np.isfinite(executed).all():
            raise ValueError("Invalid actions")
        for j, call in enumerate(calls):
            nk, seed = noise_key(cfg["seed"], *key, c["replicate"], j)
            if (
                call["noise"] != dict(key=nk, seed=seed)
                or call["tick"] != 5 * j
                or call["nfe"] != p["nfe"]
            ):
                raise ValueError("Noise/call contract mismatch")
            nh = array_digest(dict(noise=raw[f"call{j}_noise"]))
            nk = (*key, j)
            if nk in noise_hashes and noise_hashes[nk] != nh:
                raise ValueError("Cross-policy noise bytes differ")
            noise_hashes[nk] = nh
            np.testing.assert_array_equal(
                executed[5 * j : min(n, 5 * j + 5)],
                raw[f"call{j}_actions"][0, : min(5, n - 5 * j)],
            )
            for field in ("actions", "normalized", "latent"):
                if not np.isfinite(raw[f"call{j}_{field}"]).all():
                    raise ValueError("Nonfinite prediction")
        times = [float(raw[f"step{j}_time"]) for j in range(n + 1)]
        if not np.allclose(np.diff(times), 0.05, atol=1e-9, rtol=0):
            raise ValueError("Physical clock mismatch")
        for j, flag in enumerate(r["flags"]):
            if bool(raw[f"step{j + 1}_success"]) != flag["success"] or (
                j < n - 1 and any(flag.values())
            ):
                raise ValueError("Success/termination trace mismatch")
        if (
            bool(raw[f"step{n}_success"]) != r["success"]
            or raw[f"step{n}_predicates"].tolist() != r["final_predicates"]
        ):
            raise ValueError("Final predicate mismatch")
    last = r["flags"][-1]
    success = r["success"]
    reason = (
        "success"
        if success
        else "terminated"
        if last["terminated"]
        else "truncated"
        if last["truncated"]
        else "timeout"
    )
    if (
        reason != r["end_reason"]
        or (reason == "timeout" and n != r["action_limit"])
        or r["censored"] == success
        or r["completion_step"] != (n if success else None)
    ):
        raise ValueError("Outcome accounting mismatch")
    if (
        video_probe(recording_path(directory, r)) != r["video"]
        or int(r["video"]["nb_read_frames"]) != n + 1
    ):
        raise ValueError("Video integrity mismatch")
    lat = np.array([x["latency_ms"] for x in calls])
    if (
        not np.isfinite(lat).all()
        or (lat <= 0).any()
        or not np.isclose(lat.mean(), r["mean_latency_ms"])
    ):
        raise ValueError("Latency mismatch")
    return dict(
        suite=key[0],
        task=key[1],
        initialization=key[2],
        policy=c["policy"],
        success=int(success),
        actions=n,
        switches=int(np.count_nonzero(np.diff(np.sign(executed[:, 6])))),
        adjacent_steps=max(0, n - 1),
        mean_latency_ms=float(lat.mean()),
        p95_latency_ms=float(np.percentile(lat, 95)),
        policy_calls=len(calls),
        episode_wall_seconds=r["episode_wall_seconds"],
        end_reason=reason,
        case=directory.name,
    )


def parent_bootstrap_indices(keys, repeats=2000, seed=20261107):
    """Resample tasks within suites, then whole parents; keep temporal triples paired."""
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(k["suite"], {}).setdefault(k["task"], {}).setdefault(
            k["parent"], []
        ).append(i)
    for tasks in groups.values():
        for parents in tasks.values():
            if len({len(v) for v in parents.values()}) != 1:
                raise ValueError("Unequal temporal coverage")
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(repeats):
        indices = []
        for suite, tasks in sorted(groups.items()):
            task_ids = sorted(tasks)
            for t in rng.choice(task_ids, len(task_ids), replace=True):
                parents = tasks[t]
                ids = sorted(parents)
                for p in rng.choice(ids, len(ids), replace=True):
                    indices.extend(parents[p])
        draws.append(indices)
    return np.array(draws, dtype=int)

def bootstrap_summary_interval(values, draws, stat="mean"):
    a = np.asarray(values, dtype=float)
    fn = np.mean if stat == "mean" else np.median
    point = float(fn(a))
    boot = fn(a[draws], axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(value=point, ci95_low=float(lo), ci95_high=float(hi))

def rank_correlation(x, y):
    x = rankdata(x, axis=-1)
    y = rankdata(y, axis=-1)
    x = x - x.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)
    den = np.sqrt((x * x).sum(axis=-1) * (y * y).sum(axis=-1))
    return np.divide(
        (x * y).sum(axis=-1),
        den,
        out=np.full_like(den, np.nan, dtype=float),
        where=den > 0,
    )
