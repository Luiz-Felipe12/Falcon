import pandas as pd
import pytest

from reward_ablation_round2.validation import (
    atomic_write_csv,
    read_csv_checked,
    validate_run_frame,
)


def frame(rows=2):
    columns = [
        "seed", "dataset", "model", "variant", "iteration", "technique",
        "reward", "raw_reward", "val_fairness", "test_fairness", "test_acc",
        "none_test_fairness", "baseline_dp_gap_pp", "none_test_acc",
        "static_best", "static_top2",
        "static_best_val_fairness", "static_best_test_fairness",
        "static_best_test_gain_pp", "gamma",
    ]
    return pd.DataFrame(
        [[0, "income", "lr", "V0", i, "None", 0.1, 0.1, 0.8, 0.8, 0.7,
          0.7, 30.0, 0.7, "None", 1, 0.8, 0.8, 0.0, 0.1]
         for i in range(1, rows + 1)],
        columns=columns,
    )


def test_validation_rejects_incomplete_combination():
    with pytest.raises(ValueError, match="Cobertura incompleta"):
        validate_run_frame(frame(1), [0], ["lr"], ["V0"], 2)


def test_csv_reader_rejects_malformed_rows(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n3,4,5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="CSV inconsistente"):
        read_csv_checked(path)


def test_csv_reader_preserves_none_as_technique(tmp_path):
    path = tmp_path / "none.csv"
    atomic_write_csv(frame(1), path)
    loaded = read_csv_checked(path)
    assert loaded.loc[0, "technique"] == "None"
    assert loaded.loc[0, "static_best"] == "None"
    assert not loaded["technique"].isna().any()


def test_atomic_write_replaces_target(tmp_path):
    path = tmp_path / "out.csv"
    atomic_write_csv(frame(2), path)
    loaded = read_csv_checked(path)
    assert len(loaded) == 2
    assert list(loaded.columns) == list(frame(2).columns)
