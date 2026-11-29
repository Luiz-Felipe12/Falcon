"""Execute the manifest-defined ACSEmployment reward-ablation protocol."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_preproc_mab_real_data import load_acs_employment
from reward_ablation_round2.config import load_manifest
from reward_ablation_round2.run_round2 import run_protocol

MANIFEST_PATH = ROOT / "experiments" / "acsemployment" / "manifest.json"


def _validate_manifest(manifest):
    expected = {
        "dataset": "ACSEmployment",
        "state": "CA",
        "survey_year": "2018",
        "survey": "person",
        "num_samples": 10000,
        "sensitive_attribute": "RAC1P",
        "sensitive_encoding": "group = (RAC1P != 1)",
        "sensitive_attribute_in_features": True,
        "label": "ESR",
        "label_definition": "ESR == 1 (employed)",
        "favorable_label": 1,
        "split": {
            "train": 0.2,
            "validation": 0.2,
            "unlabeled": 0.3,
            "test": 0.3,
            "stratified": False,
        },
        "grid_search": False,
        "expected_arms": 8,
        "fairness_metric": "DP",
        "fairness_target": 0.98,
        "fairness_focus": 2.0,
        "acc_floor": 0.03,
        "reward_lambda": 0.05,
        "R_calibrated_on": "ACSIncome",
        "R_recalibrated": False,
        "rng_isolated_by_seed": True,
        "verbose_loader": True,
    }
    mismatches = {
        key: (manifest.get(key), value)
        for key, value in expected.items()
        if manifest.get(key) != value
    }
    if mismatches:
        raise ValueError(f"ACSEmployment manifest has unexpected values: {mismatches}")
    from folktables import ACSEmployment

    if "RAC1P" not in ACSEmployment.features:
        raise RuntimeError("ACSEmployment no longer includes RAC1P among its features")
    if len(manifest["seeds"]) != 20 or manifest["seeds"] != list(range(10, 30)):
        raise ValueError("ACSEmployment protocol requires seeds 10 through 29")
    if manifest["models"] != ["lr", "xgb"]:
        raise ValueError("ACSEmployment protocol requires lr and xgb")
    expected_hyperparameters = {
        "lr": {"solver": "lbfgs", "C": 1, "max_iter": 500},
        "xgb": {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "eta": 0.05,
            "max_depth": 6,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "num_boost_round": 300,
            "seed": "isolated by repetition context",
            "nthread": 1,
        },
    }
    if manifest["model_hyperparameters"] != expected_hyperparameters:
        raise ValueError("ACSEmployment model hyperparameters differ from round two")
    if manifest["variants"] != ["V0", "V1", "V2", "V3a", "V5", "V6b", "V7b"]:
        raise ValueError("ACSEmployment protocol variants differ from round two")
    if manifest["n_iters"] != 500 or manifest["include_smote"] is not True:
        raise ValueError("ACSEmployment protocol requires 500 iterations and 8 arms")
    if manifest["R"] != 0.288226823066:
        raise ValueError("ACSEmployment protocol R must remain frozen to ACSIncome")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "experiments" / "acsemployment" / "reproduction"),
    )
    args = parser.parse_args()

    manifest = load_manifest(MANIFEST_PATH)
    _validate_manifest(manifest)
    manifest["_path"] = str(MANIFEST_PATH)
    run_protocol(
        manifest,
        "employment",
        load_acs_employment,
        args.out_dir,
        " ".join(sys.argv),
    )


if __name__ == "__main__":
    main()
