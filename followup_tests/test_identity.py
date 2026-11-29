"""Numerical tests of the closed forms for GE alpha=2."""
import numpy as np
import pytest

from inequality_decomposition.inequality_decomposition import decompose_inequality


def closed_forms(x, groups):
    x, groups = np.asarray(x, float), np.asarray(groups)
    mu = x.mean()
    means, variances, weights = [], [], []
    for group in np.unique(groups):
        values = x[groups == group]
        weights.append(len(values) / len(x)); means.append(values.mean()); variances.append(values.var())
    means, variances, weights = map(np.asarray, (means, variances, weights))
    between = np.sum(weights * (means - mu) ** 2) / (2 * mu ** 2)
    within = np.sum(weights * variances) / (2 * mu ** 2)
    return within, between


@pytest.mark.parametrize("seed", range(20))
def test_alpha_two_closed_forms(seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.01, 5.0, 1000)
    groups = rng.integers(0, 5, len(x))
    within, between = closed_forms(x, groups)
    result = decompose_inequality(x, groups, alpha=2)
    assert abs(result["within"] - within) < 1e-10
    assert abs(result["between"] - between) < 1e-10


def test_two_group_closed_form():
    x = np.array([1.0, 2.0, 10.0, 12.0])
    groups = np.array([0, 0, 1, 1])
    within, between = closed_forms(x, groups)
    result = decompose_inequality(x, groups, alpha=2)
    expected = 0.5 * 0.5 * (11.0 - 1.5) ** 2 / (2 * x.mean() ** 2)
    assert abs(within - result["within"]) < 1e-10
    assert abs(between - expected) < 1e-10
