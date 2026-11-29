"""Run provenance captured next to every round-two artifact."""

import json
import hashlib
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def git_info(root):
    def run(*args):
        try:
            return subprocess.check_output(
                ["git", "-C", str(root), *args],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    dirty = bool(run("status", "--porcelain"))
    return {"commit": run("rev-parse", "HEAD"), "status": dirty, "git_dirty": dirty}


def build_provenance(
    root, manifest, command, policies=None, source_paths=None, data_paths=None
):
    root = Path(root)
    git = git_info(root)
    hashes = {}
    for path in source_paths or []:
        source_path = Path(path)
        if not source_path.is_absolute():
            source_path = root / source_path
        hashes[str(source_path.relative_to(root))] = hashlib.sha256(
            source_path.read_bytes()
        ).hexdigest()
    data_hashes = {
        Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for path in data_paths or []
    }
    return {
        "manifest": manifest,
        "command": command,
        "python": sys.version,
        "packages": {
            name: package_version(name)
            for name in (
                "scikit-learn", "xgboost", "folktables", "aif360",
                "imbalanced-learn", "numpy", "pandas",
            )
        },
        "git": git,
        "git_dirty": git["git_dirty"],
        "sha256": hashes,
        "dataset_sha256": data_hashes,
        "policy_source": "reward_ablation.run_ablation.build_policies",
        "policies": policies or [],
        "policy_count": len(policies or []),
    }


def write_provenance(path, provenance):
    Path(path).write_text(
        json.dumps(provenance, indent=2, sort_keys=True),
        encoding="utf-8",
    )
