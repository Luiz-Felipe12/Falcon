"""Shared paths for local datasets."""

import os
from pathlib import Path


def get_data_root():
    configured_root = os.environ.get("FALCON_DATA_DIR")
    if configured_root:
        return Path(configured_root).expanduser()
    return Path(__file__).resolve().parents[1] / "data"
