from common import configuration, validate_configuration
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from setup_assets import prepare, CAMERAS




def test_extraction_reads_cross_shard_episode_and_rejects_duplicate_frames(
    tmp_path, monkeypatch
):

    root = tmp_path / "dataset"

    def save(name, table):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path)

    save("meta/tasks.parquet", pd.DataFrame({"task_index": [0]}, index=["a task"]))
    metadata = {
        "episode_index": 0,
        "length": 60,
        "data/chunk_index": 0,
        "data/file_index": 0,
    }
    for camera in CAMERAS:
        metadata.update(
            {
                f"videos/{camera}/chunk_index": 0,
                f"videos/{camera}/file_index": 0,
                f"videos/{camera}/from_timestamp": 0,
            }
        )
        path = root / f"videos/{camera}/chunk-000/file-000.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    save("meta/episodes/chunk-000/file-000.parquet", pd.DataFrame([metadata]))
    (root / "meta/info.json").write_text(json.dumps(dict(fps=10)))
    table = pd.DataFrame(
        dict(
            episode_index=[0] * 60,
            task_index=[0] * 60,
            frame_index=list(range(60)),
            timestamp=np.arange(60) / 10,
            **{"observation.state": [np.zeros(8)] * 60, "action": [np.ones(7)] * 60},
        )
    )
    shards = ["data/chunk-000/file-000.parquet", "data/chunk-000/file-001.parquet"]
    save(shards[0], table.iloc[:30])
    save(shards[1], table.iloc[30:])
    out = tmp_path / "observations/ep0000_frame0005.npz"
    spec = dict(
        configuration={"cases": [{"observation": str(out)}]},
        episode_shards={"0": shards},
    )
    monkeypatch.setattr(
        "setup_assets.frame_at",
        lambda path, t: (np.zeros((3, 256, 256), dtype=np.uint8), t),
    )
    result = prepare([spec], dict(dataset="fixture", dataset_hash="test"), root)
    assert len(result) == 1
    with np.load(out) as raw:
        assert raw["demo_actions"].shape == (50, 7)
    save(shards[1], table.iloc[29:])
    with pytest.raises(ValueError, match="duplicated"):
        prepare([spec], dict(dataset="fixture", dataset_hash="test"), root)
