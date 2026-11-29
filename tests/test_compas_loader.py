import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from compas_loader import (  # noqa: E402
    COMPAS_FEATURE_COLUMNS,
    COMPAS_FAVORABLE_CLASS,
    COMPAS_LABEL,
    COMPAS_SENSITIVE,
    assert_no_compas_label_leakage,
    load_compas,
)


def test_compas_schema_and_label_orientation(tmp_path):
    frame = pd.DataFrame({
        COMPAS_LABEL: [0, 1, 0, 1],
        COMPAS_SENSITIVE: ["African-American", "Other", "Other", "African-American"],
        **{column: [1, 2, 3, 4] for column in COMPAS_FEATURE_COLUMNS},
        "decile_score": [1, 2, 3, 4],
        "is_recid": [0, 1, 0, 1],
    })
    path = tmp_path / "compas.csv"
    frame.to_csv(path, index=False)
    X, y, z = load_compas(path, verbose=False)
    assert X.shape == (4, len(COMPAS_FEATURE_COLUMNS))
    assert y.mean() == 0.5
    assert COMPAS_FAVORABLE_CLASS == 1
    assert np.array_equal(z, [1, 0, 0, 1])


def test_compas_rejects_label_derived_feature():
    with pytest.raises(AssertionError, match="contaminadas"):
        assert_no_compas_label_leakage(["age", "decile_score"])


def test_compas_loader_does_not_fit_transform(tmp_path):
    frame = pd.DataFrame({
        COMPAS_LABEL: [0, 1],
        COMPAS_SENSITIVE: ["African-American", "Other"],
        **{column: [1, 2] for column in COMPAS_FEATURE_COLUMNS},
    })
    path = tmp_path / "compas.csv"
    frame.to_csv(path, index=False)
    X, y, _ = load_compas(path, verbose=False)
    assert X[0, 0] == 1
    assert np.array_equal(y, [1, 0])
