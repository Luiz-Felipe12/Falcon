"""Single source of truth for the ACSIncome round-two protocol."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "manifest.json"


def load_manifest(path=None):
    manifest_path = Path(path) if path is not None else MANIFEST_PATH
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    required = ("seeds", "models", "variants", "n_iters", "R")
    missing = [key for key in required if key not in manifest]
    if missing:
        raise ValueError(f"Manifesto sem campos obrigatorios: {', '.join(missing)}")
    return manifest


def expected_cells(manifest):
    return {
        (int(seed), model, variant)
        for seed in manifest["seeds"]
        for model in manifest["models"]
        for variant in manifest["variants"]
    }
