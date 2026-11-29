import numpy as np
import pytest

from reward_ablation_round2.run_round2 import split_data
from reward_ablation_round2.seed_context import SeedContext
from reward_ablation_round2.variants import variant_names


def test_manifest_has_canonical_cells():
    assert variant_names() == ["V0", "V1", "V2", "V3a", "V5", "V6b", "V7b"]


def test_same_seed_reuses_identical_sample_and_split():
    first = split_data(10, 100, SeedContext(10))
    second = split_data(10, 100, SeedContext(10))
    for left, right in zip(first, second):
        np.testing.assert_array_equal(left, right)


def test_different_seed_changes_sample_or_split():
    first = split_data(10, 100, SeedContext(10))
    second = split_data(11, 100, SeedContext(11))
    assert any(not np.array_equal(left, right) for left, right in zip(first, second))


@pytest.mark.slow
def test_v0_matches_original_seed_10():
    from reward_ablation.run_ablation import validate_v0

    diff, _, _ = validate_v0(10, "income", "lr", 10000, 20)
    assert diff < 1e-10
