"""Small helpers shared by the experiment tests."""

import hashlib
from pathlib import Path

from common import configuration


def experiment_config(name):
    return configuration(name, "paper")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
