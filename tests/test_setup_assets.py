"""Synthetic setup contracts: pinned downloads, preservation and local config."""

import json
from types import SimpleNamespace
import libero_runtime

from setup_assets import (
    download_asset,
    configure_libero,
)


def test_download_uses_the_pinned_repository_revision(tmp_path, monkeypatch):
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr("setup_assets.snapshot_download", snapshot_download)
    result = download_asset("example/model", "a" * 40, "model", tmp_path)
    assert result == tmp_path
    assert calls == [
        {
            "repo_id": "example/model",
            "repo_type": "model",
            "revision": "a" * 40,
            "local_dir": tmp_path,
            "max_workers": 4,
        }
    ]


def test_configuration_does_not_modify_installed_package(tmp_path, monkeypatch):
    package = tmp_path / "installed/libero"
    package.mkdir(parents=True)
    project = tmp_path / "project"
    (project / "models/libero-assets").mkdir(parents=True)
    before = set(package.rglob("*"))
    config = configure_libero(project, package)
    assert json.loads(config.read_text())["assets"] == str(
        project / "models/libero-assets"
    )
    assert configure_libero(project, package) == config
    assert set(package.rglob("*")) == before
    assert not (package / "assets").exists()
    fake = SimpleNamespace(
        config_file=str(config), __file__=str(package / "__init__.py")
    )
    fake.get_assets_path = lambda: fake._assets_path_cache
    monkeypatch.setattr(libero_runtime, "libero", fake)
    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(tmp_path / "old-global-config"))
    resolved = libero_runtime.activate_libero(config.parent)
    assert resolved["assets"] == str(project / "models/libero-assets")
    assert not (tmp_path / "old-global-config").exists()
