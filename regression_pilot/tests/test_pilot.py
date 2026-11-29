import numpy as np
import pytest
from regression_pilot.ge_decomposition import decompose_inequality
from regression_pilot.stats_utils import holm
from regression_pilot.techniques import density_weights, quantile_align_targets

def test_decomposition_closes_for_nonnegative_continuous_outputs():
    rng = np.random.default_rng(4); x = rng.uniform(0.01, 10, 200); z = rng.integers(0, 2, 200)
    for alpha in (1.0, 2.0):
        d = decompose_inequality(x, z, alpha); assert d["total"] == pytest.approx(d["check"], abs=1e-8)

def test_density_weights_are_finite_and_normalized():
    w = density_weights(np.linspace(1, 100, 100), np.tile([0, 1], 50)); assert np.isfinite(w).all(); assert w.mean() == pytest.approx(1)

def test_quantile_alignment_preserves_group_sizes_and_is_deterministic():
    y = np.arange(20, dtype=float); z = np.repeat([0, 1], 10); a = quantile_align_targets(y, z, 3)
    assert np.array_equal(quantile_align_targets(y, z, 3), a); assert len(a[z == 0]) == len(a[z == 1]) == 10

def test_holm_is_monotone_adjustment():
    adjusted = holm([.001, .02, .5]); assert np.all(adjusted >= np.array([.001, .02, .5])); assert adjusted[0] <= adjusted[1]
