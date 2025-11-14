"""LIBERO activation for collection runs after asset setup."""

import json
import os
from pathlib import Path

CONFIG_DIR = Path(os.environ.get("LIBERO_CONFIG_PATH", "models/libero")).resolve()
if (CONFIG_DIR / "config.yaml").is_file():
    import libero.libero as libero
else:
    libero = None


def activate_libero(config_dir):
    config_dir = Path(config_dir).resolve()
    config_file = config_dir / "config.yaml"
    config = json.loads(config_file.read_text())
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    if libero is None or Path(libero.config_file).resolve() != config_file:
        raise RuntimeError("Import LIBERO after selecting its config directory")
    # hf-libero ignores config['assets']; select its local cache in this process.
    libero._assets_path_cache = str(Path(config["assets"]).resolve())
    return {"config": str(config_file), "assets": libero.get_assets_path()}
