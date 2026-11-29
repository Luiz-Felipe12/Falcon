"""Tests for inequality_decomposition (Speicher et al., 2018).

Run with:  pytest test_inequality_decomposition.py -v

The AIF360 comparison tests are skipped automatically if aif360 is not
installed; AIF360 is only a correctness oracle, not a dependency.
"""

import numpy as np
import pytest

from inequality_decomposition import (
    between_group_inequality,
    decompose_inequality,
    generalized_entropy_index,
    within_group_inequality,
)

ALPHAS = [0.0, 0.5, 1.0, 2.0, 3.0]
SEEDS = [0, 1, 2, 3, 4, 5, 6]
TOL = 1e-8


def _synthetic(seed, n_groups=None):
    """Random strictly positive x with 2-5 groups of unequal size/mean."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(50, 2000))
    k = n_groups or int(rng.integers(2, 6))
    groups = rng.integers(0, k, size=n)
    scale = rng.uniform(0.5, 3.0, size=k)
    x = rng.gamma(shape=2.0, scale=scale[groups]) + 1e-3
    return x, groups


# --- 1. Trivial case --------------------------------------------------------

@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("value", [0.3, 1.0, 7.5])
def test_constant_vector_has_zero_inequality(alpha, value):
    x = np.full(100, value)
    assert generalized_entropy_index(x, alpha) == pytest.approx(0.0, abs=1e-12)


def test_all_zero_vector_is_zero_for_positive_alpha():
    assert generalized_entropy_index(np.zeros(10), 2.0) == 0.0


# --- 2. Internally equal groups, different means ----------------------------

@pytest.mark.parametrize("alpha", ALPHAS)
def test_homogeneous_groups_have_only_between_inequality(alpha):
    x = np.concatenate([np.full(40, 1.0), np.full(60, 3.0)])
    groups = np.array([0] * 40 + [1] * 60)
    d = decompose_inequality(x, groups, alpha)
    assert d["within"] == pytest.approx(0.0, abs=1e-12)
    assert d["between"] > 0
    assert d["between"] == pytest.approx(d["total"], abs=TOL)


# --- 3. Single group --------------------------------------------------------

@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("seed", SEEDS[:3])
def test_single_group_has_only_within_inequality(alpha, seed):
    x, _ = _synthetic(seed)
    groups = np.zeros(len(x), dtype=int)
    d = decompose_inequality(x, groups, alpha)
    assert d["between"] == pytest.approx(0.0, abs=1e-12)
    assert d["within"] == pytest.approx(d["total"], abs=TOL)


# --- 4. Additive decomposition ----------------------------------------------

@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("seed", SEEDS)
def test_additive_decomposition(alpha, seed):
    x, groups = _synthetic(seed)
    d = decompose_inequality(x, groups, alpha)
    assert d["total"] == pytest.approx(d["check"], abs=TOL)
    assert d["within"] >= -TOL and d["between"] >= -TOL


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("seed", SEEDS[:5])
def test_additive_decomposition_weighted(alpha, seed):
    x, groups = _synthetic(seed)
    w = np.random.default_rng(seed + 100).uniform(0.1, 5.0, size=len(x))
    d = decompose_inequality(x, groups, alpha, weights=w)
    assert d["total"] == pytest.approx(d["check"], abs=TOL)


def test_standalone_functions_match_decompose():
    x, groups = _synthetic(42)
    d = decompose_inequality(x, groups, 2.0)
    assert within_group_inequality(x, groups, 2.0) == d["within"]
    assert between_group_inequality(x, groups, 2.0) == d["between"]
    assert generalized_entropy_index(x, 2.0) == d["total"]


def test_decomposition_with_zeros_and_string_labels():
    # 0/1 losses (e.g. 1 - correct) with a group that has no errors at all.
    rng = np.random.default_rng(7)
    groups = np.array(["a"] * 50 + ["b"] * 50 + ["c"] * 20)
    x = np.concatenate([rng.integers(0, 2, 100), np.zeros(20)]).astype(float)
    for alpha in [0.5, 1.0, 2.0]:
        d = decompose_inequality(x, groups, alpha)
        assert d["total"] == pytest.approx(d["check"], abs=TOL)


# --- Closed forms / weighting sanity ----------------------------------------

@pytest.mark.parametrize("seed", SEEDS[:3])
def test_alpha_two_is_half_squared_cv(seed):
    x, _ = _synthetic(seed)
    expected = x.var() / (2 * x.mean() ** 2)
    assert generalized_entropy_index(x, 2.0) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_limits_are_continuous(alpha):
    # The special-case formulas at alpha = 0, 1 are the limits of the general one.
    x, _ = _synthetic(3)
    exact = generalized_entropy_index(x, alpha)
    for eps in (-1e-6, 1e-6):
        assert generalized_entropy_index(x, alpha + eps) == pytest.approx(exact, rel=1e-4)


def test_integer_weights_equal_replication():
    rng = np.random.default_rng(11)
    x = rng.uniform(0.1, 2.0, 30)
    groups = rng.integers(0, 3, 30)
    w = rng.integers(1, 4, 30)
    rep_x, rep_g = np.repeat(x, w), np.repeat(groups, w)
    for alpha in ALPHAS:
        a = decompose_inequality(x, groups, alpha, weights=w)
        b = decompose_inequality(rep_x, rep_g, alpha)
        for key in ("total", "within", "between"):
            assert a[key] == pytest.approx(b[key], rel=1e-10, abs=1e-14)


# --- Input validation -------------------------------------------------------

def test_rejects_negative_values():
    with pytest.raises(ValueError):
        generalized_entropy_index(np.array([1.0, -1.0]))


def test_alpha_zero_rejects_zeros():
    with pytest.raises(ValueError):
        generalized_entropy_index(np.array([0.0, 1.0]), alpha=0.0)


def test_rejects_length_mismatch():
    with pytest.raises(ValueError):
        decompose_inequality(np.ones(3), np.zeros(4))


# --- 5. AIF360 oracle -------------------------------------------------------

def _aif360_metric(y_true, y_pred, prot):
    """Build an AIF360 ClassificationMetric for binary labels and attribute."""
    pd = pytest.importorskip("pandas")
    datasets = pytest.importorskip("aif360.datasets")
    metrics = pytest.importorskip("aif360.metrics")

    df = pd.DataFrame({"prot": prot.astype(float), "label": y_true.astype(float)})
    kw = dict(
        favorable_label=1.0,
        unfavorable_label=0.0,
        label_names=["label"],
        protected_attribute_names=["prot"],
    )
    ds_true = datasets.BinaryLabelDataset(df=df, **kw)
    ds_pred = ds_true.copy(deepcopy=True)
    ds_pred.labels = y_pred.astype(float).reshape(-1, 1)
    return metrics.ClassificationMetric(
        ds_true,
        ds_pred,
        unprivileged_groups=[{"prot": 0.0}],
        privileged_groups=[{"prot": 1.0}],
    )


def _synthetic_classification(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(200, 2000))
    prot = rng.integers(0, 2, n)
    y_true = rng.integers(0, 2, n)
    # Group-dependent error rate so between-group inequality is non-trivial.
    err_rate = np.where(prot == 1, 0.15, 0.35)
    flip = rng.random(n) < err_rate
    y_pred = np.where(flip, 1 - y_true, y_true)
    return y_true, y_pred, prot


# AIF360 uses log for alpha in {0, 1}; with benefits b in {0,1,2} alpha=0 is
# undefined (log 0), so it is compared only for alpha > 0.
@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.0, 3.0])
@pytest.mark.parametrize("seed", SEEDS[:5])
def test_matches_aif360(alpha, seed):
    y_true, y_pred, prot = _synthetic_classification(seed)
    metric = _aif360_metric(y_true, y_pred, prot)

    # Speicher et al.'s benefit function, as used by AIF360.
    b = y_pred - y_true + 1.0

    ours_total = generalized_entropy_index(b, alpha)
    ours_between = between_group_inequality(b, prot, alpha)
    assert ours_total == pytest.approx(
        metric.generalized_entropy_index(alpha=alpha), abs=1e-10
    )
    assert ours_between == pytest.approx(
        metric.between_group_generalized_entropy_index(alpha=alpha), abs=1e-10
    )
    d = decompose_inequality(b, prot, alpha)
    assert d["total"] == pytest.approx(d["check"], abs=TOL)
