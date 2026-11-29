"""Validation and safe persistence for round-two experiment artifacts."""

import csv
import os
import tempfile
from pathlib import Path

import pandas as pd

KEY_COLUMNS = ("seed", "model", "variant", "iteration")
IDENTITY_COLUMNS = ("seed", "model", "variant")
REQUIRED_COLUMNS = (
    "seed", "dataset", "model", "variant", "iteration", "technique",
    "reward", "raw_reward", "val_fairness", "test_fairness", "test_acc",
    "none_test_fairness", "baseline_dp_gap_pp", "none_test_acc",
    "static_best", "static_top2",
    "static_best_val_fairness", "static_best_test_fairness",
    "static_best_test_gain_pp", "gamma",
)
NUMERIC_COLUMNS = (
    "seed", "iteration", "reward", "raw_reward", "val_fairness",
    "test_fairness", "test_acc", "none_test_fairness",
    "baseline_dp_gap_pp", "none_test_acc",
    "static_top2", "static_best_val_fairness", "static_best_test_fairness",
    "static_best_test_gain_pp", "gamma",
)


def read_csv_checked(path):
    """Read a CSV only if every record has the header width."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"CSV vazio: {path}") from exc
        bad_lines = []
        for line_number, row in enumerate(reader, start=2):
            if len(row) != len(header):
                bad_lines.append((line_number, len(row), len(header)))
    if bad_lines:
        preview = ", ".join(
            f"linha {line}: {actual} campos (esperado {expected})"
            for line, actual, expected in bad_lines[:3]
        )
        raise ValueError(f"CSV inconsistente em {path}: {preview}")
    frame = pd.read_csv(path, keep_default_na=False, dtype=str)
    for column in NUMERIC_COLUMNS:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
    return frame


def validate_run_frame(frame, seeds, models, variants, n_iters, require_complete=True):
    """Validate schema, keys, row counts, and requested experiment coverage."""
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Colunas ausentes no artefato: {', '.join(missing)}")
    data = frame.copy()
    for column in ("seed", "iteration"):
        data[column] = pd.to_numeric(data[column], errors="raise").astype(int)
    data["model"] = data["model"].astype(str)
    data["variant"] = data["variant"].astype(str)
    if data.duplicated(list(KEY_COLUMNS)).any():
        raise ValueError("Artefato contém chaves duplicadas por seed/model/variant/iteration")
    if (data["iteration"] < 1).any() or (data["iteration"] > n_iters).any():
        raise ValueError(f"Iterações fora do intervalo 1..{n_iters}")

    expected = {(int(seed), model, variant) for seed in seeds for model in models for variant in variants}
    actual = set(map(tuple, data[list(IDENTITY_COLUMNS)].drop_duplicates().itertuples(index=False, name=None)))
    unexpected = actual - expected
    if unexpected:
        raise ValueError(f"Artefato contém combinações não solicitadas: {sorted(unexpected)[:3]}")
    counts = data.groupby(list(IDENTITY_COLUMNS)).size()
    incomplete = [key for key in expected if counts.get(key, 0) != n_iters]
    if require_complete and incomplete:
        raise ValueError(
            f"Cobertura incompleta: {len(incomplete)} combinações não têm "
            f"exatamente {n_iters} iterações; exemplo: {incomplete[:3]}"
        )
    return data


def atomic_write_csv(frame, path):
    """Replace a CSV atomically after writing it to the same directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f"{path.stem}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temporary_path = Path(temporary)
    try:
        frame.to_csv(temporary_path, index=False)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def cell_path(directory, seed, model, variant):
    return Path(directory) / "cells" / f"seed_{int(seed)}_{model}_{variant}.csv"


def write_cell(frame, directory, seed, model, variant):
    path = cell_path(directory, seed, model, variant)
    atomic_write_csv(frame, path)
    return path


def collect_cells(directory):
    cells = sorted((Path(directory) / "cells").glob("seed_*.csv"))
    if not cells:
        raise ValueError(f"Nenhuma celula encontrada em {Path(directory) / 'cells'}")
    frames = [read_csv_checked(path) for path in cells]
    return pd.concat(frames, ignore_index=True)
