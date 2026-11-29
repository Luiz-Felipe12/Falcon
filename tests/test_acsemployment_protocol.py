from folktables import ACSEmployment

from reward_ablation_round2.config import MANIFEST_PATH as ACS_MANIFEST_PATH, load_manifest
from reward_ablation_round2.run_acsemployment_round2 import (
    MANIFEST_PATH,
    _validate_manifest,
)
from reward_ablation_round2.run_round2 import split_data
from reward_ablation_round2.seed_context import SeedContext


def test_acsemployment_protocol_is_separate_and_explicit():
    manifest = load_manifest(MANIFEST_PATH)
    _validate_manifest(manifest)

    assert manifest["dataset"] == "ACSEmployment"
    assert manifest["state"] == "CA"
    assert manifest["survey_year"] == "2018"
    assert manifest["num_samples"] == 10000
    assert manifest["label_definition"] == "ESR == 1 (employed)"
    assert manifest["R_recalibrated"] is False
    assert "RAC1P" in ACSEmployment.features
    assert "dataset" not in load_manifest()
    assert MANIFEST_PATH != ACS_MANIFEST_PATH


def test_acsemployment_split_is_unstratified_20_20_30_30():
    manifest = load_manifest(MANIFEST_PATH)
    assert manifest["split"] == {
        "train": 0.2,
        "validation": 0.2,
        "unlabeled": 0.3,
        "test": 0.3,
        "stratified": False,
    }


def test_acsemployment_split_uses_manifest_sample_and_state():
    import numpy as np

    calls = []

    def loader(state, num_samples):
        calls.append((state, num_samples))
        rng = np.random.default_rng(42)
        return (
            rng.normal(size=(num_samples, 3)),
            rng.integers(0, 2, num_samples),
            rng.integers(0, 2, num_samples),
        )

    split = split_data(10, 100, SeedContext(10), loader=loader, state="CA")
    assert calls == [("CA", 100)]
    assert [len(split[index]) for index in (0, 3, 6, 9)] == [20, 20, 30, 30]
