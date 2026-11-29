"""Run provenance captured next to every round-two artifact."""

import json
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
    return {"commit": run("rev-parse", "HEAD"), "status": bool(run("status", "--porcelain"))}


def build_provenance(root, manifest, command, policies=None):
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
        "git": git_info(root),
        "policy_source": "reward_ablation.run_ablation.build_policies",
        "policies": policies or [],
        "policy_count": len(policies or []),
    }


def write_provenance(path, provenance):
    Path(path).write_text(
        json.dumps(provenance, indent=2, sort_keys=True),
        encoding="utf-8",
    )
