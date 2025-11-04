"""Download pinned assets and prepare selected demonstration observations.

Setup is explicit and resumable. Evaluation does not download assets, modify
installed packages, or write the user's global LIBERO configuration.
"""

import argparse
import importlib.metadata
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import av
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from configs.sources import SOURCES
from specs import check_names, names, selected_cases, specification

CAMERAS = ("observation.images.image", "observation.images.image2")


def libero_package_root():
    return Path(
        importlib.metadata.distribution("hf-libero").locate_file("libero/libero")
    ).resolve()


def download_asset(repo, commit_hash, repo_type, dst_dir):
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo,
        repo_type=repo_type,
        revision=commit_hash,
        local_dir=dst_dir,
        max_workers=4,
    )
    return dst_dir


def configure_libero(root, package_root):
    root = Path(root).resolve()
    package = Path(package_root).resolve()
    assets = root / "models/libero-assets"
    target = root / "models/libero/config.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    config = dict(
        benchmark_root=str(package),
        bddl_files=str(package / "bddl_files"),
        init_states=str(package / "init_files"),
        datasets=str(root / "datasets/libero"),
        assets=str(assets),
    )
    target.write_text(json.dumps(config, indent=2) + "\n")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Checkout root; defaults to current directory",
    )

    parser.add_argument(
        "--skip-simulator",
        action="store_true",
        help="Download only the policy and vision-language model assets",
    )
    parser.add_argument(
        "--prepare-data",
        action="store_true",
        help="Prepare the observations selected by the frozen experiment definitions",
    )
    parser.add_argument("--experiment", choices=names())
    parser.add_argument(
        "--scope",
        choices=("paper", "check"),
        default="paper",
        help="Prepare the full observation set or the fixed check sample",
    )
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--download", action="store_true")

    args = parser.parse_args(argv)
    root = args.root.resolve()
    pins = SOURCES
    os.environ.setdefault("HF_HOME", str(root / "models/.cache/huggingface"))

    if args.prepare_data:
        experiments = [args.experiment] if args.experiment else (
            check_names() if args.scope == "check" else names()
        )
        configs = []
        for name in experiments:
            config = specification(name)
            config["configuration"]["cases"] = selected_cases(
                name, args.scope, config["configuration"]["cases"]
            )
            configs.append(config)
        dataset = args.dataset_root or root / "datasets/libero"
        files = prepare(configs, pins, dataset, args.download)
        print(f"Prepared {len(files)} observations", flush=True)
        return

    download_asset(
        pins["checkpoint"],
        pins["checkpoint_hash"],
        "model",
        root / "models/policy",
    )
    download_asset(
        pins["vlm"], pins["vlm_hash"], "model", root / "models/vlm"
    )

    print("Model setup complete: models/policy and models/vlm.", flush=True)
    if args.skip_simulator:
        return

    package_root = libero_package_root()
    download_asset(
        pins["simulator_assets"],
        pins["simulator_assets_hash"],
        "dataset",
        root / "models/libero-assets",
    )
    configure_libero(root, package_root)
    print("LIBERO setup complete: models/libero/config.yaml.", flush=True)



def load_observation(path):
    with np.load(path, allow_pickle=False) as data:
        observation = {
            k: str(data[k]) if k == "task" else torch.from_numpy(data[k].copy())
            for k in data.files
            if k != "demo_actions"
        }
        demonstration = data["demo_actions"].copy() if "demo_actions" in data else None
    for key, image in observation.items():
        if key.startswith("observation.images.") and image.dtype == torch.uint8:
            observation[key] = image.to(torch.float32).div_(255)
    return observation, demonstration

def frame_at(path, timestamp):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        container.seek(
            max(0, int(timestamp / stream.time_base)), stream=stream, backward=True
        )
        for frame in container.decode(stream):
            actual = float(frame.pts * stream.time_base)
            if actual >= timestamp - 0.005:
                if abs(actual - timestamp) > 0.01:
                    raise ValueError(f"Video timestamp mismatch: {timestamp}, {actual}")
                return frame.to_ndarray(format="rgb24").transpose(2, 0, 1), actual
    raise ValueError(f"No video frame at {timestamp}")


def fetch(name, pins, root, download, fetched):
    if name not in fetched:
        path = root / name
        if download:
            path = Path(
                hf_hub_download(
                    pins["dataset"],
                    name,
                    repo_type="dataset",
                    revision=pins["dataset_hash"],
                    local_dir=root,
                )
            )
        if not path.is_file():
            raise FileNotFoundError(
                f"{path}; use --download to retrieve the pinned public file"
            )
        fetched[name] = path
    return fetched[name]


def prepare(configs, pins, dataset_root, download=False):
    requested = sorted(
        {
            case["observation"]
            for config in configs
            for case in config["configuration"]["cases"]
            if "observation" in case
        }
    )
    episode_shards = {}
    for config in configs:
        for episode, shards in config.get("episode_shards", {}).items():
            episode = int(episode)
            if episode in episode_shards and episode_shards[episode] != shards:
                raise ValueError(f"Conflicting dataset shards for episode {episode}")
            episode_shards[episode] = shards
    if not requested:
        return []
    fetched, outputs = {}, []
    root = Path(dataset_root)
    info = json.loads(fetch("meta/info.json", pins, root, download, fetched).read_text())
    if info["fps"] != 10:
        raise ValueError("Declared cohort requires 10 Hz dataset timestamps")
    episodes = pd.read_parquet(
        fetch("meta/episodes/chunk-000/file-000.parquet", pins, root, download, fetched)
    ).set_index("episode_index")
    tasks = {
        int(row.task_index): name
        for name, row in pd.read_parquet(
            fetch("meta/tasks.parquet", pins, root, download, fetched)
        ).iterrows()
    }
    tables = {}
    for destination in requested:
        match = re.fullmatch(r"ep(\d+)_frame(\d+)\.npz", Path(destination).name)
        if not match:
            raise ValueError(f"Expected explicit episode/frame filename: {destination}")
        ep, frame = map(int, match.groups())
        e = episodes.loc[ep]
        if ep not in tables:
            name = f"data/chunk-{int(e['data/chunk_index']):03d}/file-{int(e['data/file_index']):03d}.parquet"
            shards = episode_shards.get(ep, [name])
            table = pd.concat(
                [
                    pd.read_parquet(fetch(shard, pins, root, download, fetched))
                    for shard in shards
                ],
                ignore_index=True,
            )
            table = (
                table[table.episode_index == ep]
                .sort_values("frame_index")
                .reset_index(drop=True)
            )
            if len(table) != int(e.length) or list(table.frame_index) != list(
                range(int(e.length))
            ):
                raise ValueError(
                    "Episode is incomplete, duplicated or noncontiguous; supply audited episode_shards"
                )
            if table.task_index.nunique() != 1:
                raise ValueError("Episode changes task")
            tables[ep] = table
        table = tables[ep]
        window = table[table.frame_index.between(frame, frame + 49)]
        if len(window) != 50 or list(window.frame_index) != list(
            range(frame, frame + 50)
        ):
            raise ValueError("Need 50 contiguous demonstration commands")
        row = window.iloc[0]
        if abs(float(row.timestamp) - frame / 10) > 1e-5:
            raise ValueError("Dataset timestamp mismatch")
        payload = {
            "observation.state": np.asarray(row["observation.state"], dtype=np.float32),
            "task": np.asarray(tasks[int(row.task_index)]),
            "demo_actions": np.stack(window.action).astype(np.float32),
        }
        if payload["observation.state"].shape != (8,) or payload[
            "demo_actions"
        ].shape != (50, 7):
            raise ValueError("Unexpected state/action shape")
        timestamps = {}
        for key in CAMERAS:
            name = f"videos/{key}/chunk-{int(e[f'videos/{key}/chunk_index']):03d}/file-{int(e[f'videos/{key}/file_index']):03d}.mp4"
            target = float(e[f"videos/{key}/from_timestamp"]) + float(row.timestamp)
            payload[key], actual = frame_at(
                fetch(name, pins, root, download, fetched), target
            )
            if payload[key].shape != (3, 256, 256):
                raise ValueError("Unexpected camera shape")
            timestamps[key] = {"target": target, "decoded": actual}
        out = Path(destination)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            with np.load(out, allow_pickle=False) as old:
                if set(old.files) != set(payload):
                    raise ValueError(f"Existing input schema differs: {out}")
                for key in payload:
                    np.testing.assert_array_equal(
                        old[key], payload[key], err_msg=str(out)
                    )
        else:
            with out.open("xb") as stream:
                np.savez_compressed(stream, **payload)
        outputs.append(out)
        if len(outputs) % 25 == 0:
            print(f"Prepared {len(outputs)}/{len(requested)} observations", flush=True)
    return outputs


if __name__ == "__main__":
    main()
