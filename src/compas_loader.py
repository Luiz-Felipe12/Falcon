"""Canonical COMPAS loader and schema for all experiments."""

from pathlib import Path

import numpy as np
import pandas as pd

from data_paths import get_data_root


COMPAS_LABEL = "two_year_recid"
COMPAS_SENSITIVE = "race"
COMPAS_FAVORABLE_CLASS = 1
COMPAS_PROTECTED_VALUE = "African-American"
COMPAS_LABEL_DERIVED_COLUMNS = frozenset({
    "decile_score",
    "v_decile_score",
    "two_year_recid",
    "is_recid",
    "event",
    "end",
    "r_days_from_arrest",
    "vr_days_from_arrest",
    "is_violent_recid",
    "violent_recid",
})
COMPAS_EXCLUDED_COLUMNS = frozenset({
    "id",
    "name",
    "first",
    "last",
    "dob",
    "sex",
    "race",
    "compas_screening_date",
    "screening_date",
    "v_screening_date",
    "c_case_number",
    "r_case_number",
    "vr_case_number",
    "c_offense_date",
    "r_offense_date",
    "vr_offense_date",
    "c_jail_in",
    "c_jail_out",
    "r_jail_in",
    "r_jail_out",
    "in_custody",
    "out_custody",
    "type_of_assessment",
    "v_type_of_assessment",
    "score_text",
    "v_score_text",
    "c_charge_desc",
    "r_charge_desc",
    "c_charge_degree",
    "r_charge_degree",
    "vr_charge_degree",
})
COMPAS_FEATURE_COLUMNS = (
    "age",
    "juv_fel_count",
    "juv_misd_count",
    "juv_other_count",
    "priors_count",
    "days_b_screening_arrest",
    "c_days_from_compas",
)


def compas_schema():
    return {
        "sensitive_attribute": COMPAS_SENSITIVE,
        "label": COMPAS_LABEL,
        "favorable_class": COMPAS_FAVORABLE_CLASS,
        "protected_value": COMPAS_PROTECTED_VALUE,
        "feature_columns": list(COMPAS_FEATURE_COLUMNS),
        "excluded_columns": sorted(COMPAS_EXCLUDED_COLUMNS | COMPAS_LABEL_DERIVED_COLUMNS),
    }


def _default_path():
    return get_data_root() / "compas" / "compas-scores-two-years.csv"


def _validate_columns(frame):
    missing = [
        column for column in (COMPAS_LABEL, COMPAS_SENSITIVE, *COMPAS_FEATURE_COLUMNS)
        if column not in frame.columns
    ]
    if missing:
        raise ValueError(f"COMPAS sem colunas obrigatorias: {', '.join(missing)}")
    leaked = set(COMPAS_FEATURE_COLUMNS) & (
        COMPAS_LABEL_DERIVED_COLUMNS | {COMPAS_LABEL, COMPAS_SENSITIVE}
    )
    if leaked:
        raise AssertionError(f"Features COMPAS contaminadas por rótulo: {sorted(leaked)}")


def load_compas(path=None, num_samples=None, rng=None, verbose=True):
    """Load COMPAS without fitting transformations or exposing outcome columns."""
    csv_path = Path(path) if path else _default_path()
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV COMPAS não encontrado: {csv_path}")
    frame = pd.read_csv(csv_path)
    _validate_columns(frame)
    frame = frame.dropna(subset=[COMPAS_LABEL, COMPAS_SENSITIVE, *COMPAS_FEATURE_COLUMNS]).copy()
    y = (1 - frame[COMPAS_LABEL].astype(int)).to_numpy()
    z = (frame[COMPAS_SENSITIVE].astype(str) == COMPAS_PROTECTED_VALUE).astype(int).to_numpy()
    X = frame[list(COMPAS_FEATURE_COLUMNS)].to_numpy(dtype=float)
    if num_samples is not None and num_samples < len(y):
        rng = rng or np.random.default_rng()
        indices = rng.choice(len(y), num_samples, replace=False)
        X, y, z = X[indices], y[indices], z[indices]
    if verbose:
        counts = np.bincount(y, minlength=2)
        print(
            f"[LOADING DATA] COMPAS: n={len(y)} | features={list(COMPAS_FEATURE_COLUMNS)} | "
            f"label.mean()={y.mean():.6f} | favorable class={COMPAS_FAVORABLE_CLASS} "
            f"(no recidivism) | labels={counts.tolist()} | groups={np.bincount(z, minlength=2).tolist()}"
        )
    return X, y, z


def assert_no_compas_label_leakage(feature_columns):
    leaked = set(feature_columns) & (
        COMPAS_LABEL_DERIVED_COLUMNS | {COMPAS_LABEL, COMPAS_SENSITIVE}
    )
    if leaked:
        raise AssertionError(f"Features COMPAS contaminadas por rótulo: {sorted(leaked)}")
