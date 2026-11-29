"""Run the round-two protocol on COMPAS with the canonical loader."""

import argparse
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from compas_loader import load_compas
from reward_ablation.run_ablation import set_xgb_seed, build_policies
from reward_ablation_round2.config import load_manifest
from reward_ablation_round2.run_round2 import Round2MAB, train_policy
from reward_ablation_round2.seed_context import SeedContext
from reward_ablation_round2.validation import atomic_write_csv, cell_path, collect_cells, validate_run_frame, write_cell
from reward_ablation_round2.variants import variant_names

MANIFEST = load_manifest()
VARIANTS = variant_names()
R = float(MANIFEST["R"])
DATASET = "compas"


def split_data(seed, num_samples):
    context = SeedContext(seed)
    with context.global_numpy(context.sample()):
        X, y, z = load_compas(
            num_samples=num_samples,
            rng=np.random.default_rng(context.sample()),
            verbose=True,
        )
    split_seed = context.split()
    X_train, X_temp, y_train, y_temp, z_train, z_temp = train_test_split(
        X, y, z, test_size=0.8, random_state=split_seed
    )
    X_val, X_rest, y_val, y_rest, z_val, z_rest = train_test_split(
        X_temp, y_temp, z_temp, test_size=0.75, random_state=split_seed
    )
    X_un, X_test, y_un, y_test, z_un, z_test = train_test_split(
        X_rest, y_rest, z_rest, test_size=0.5, random_state=split_seed
    )
    return (
        X_train, y_train, z_train, X_val, y_val, z_val,
        X_un, y_un, z_un, X_test, y_test, z_test,
    )


def static_reference(seed, split, method):
    from reward_ablation.run_ablation import build_policies
    from utils import fairness_metrics, model_training

    context = SeedContext(seed)
    set_xgb_seed(context.xgb("static"))
    X_train, y_train, z_train, X_val, y_val, z_val, _, _, _, X_test, y_test, z_test = split
    base = model_training(X_train, y_train, X_val, y_val, method)
    policies = build_policies(protocol_only=True, include_smote=MANIFEST["include_smote"])
    rows = []
    for index, policy in enumerate(policies):
        with context.global_numpy(context.static_policy(index)):
            with contextlib.redirect_stdout(io.StringIO()):
                model = train_policy(policy, X_train, y_train, z_train, X_val, y_val, z_val, method)
        val_fair, _ = fairness_metrics(model, X_val, y_val, z_val, MANIFEST["fairness_metric"])
        test_fair, _ = fairness_metrics(model, X_test, y_test, z_test, MANIFEST["fairness_metric"])
        rows.append({
            "technique": policy.name,
            "val_fairness": float(val_fair),
            "test_fairness": float(test_fair),
            "test_acc": float(model.score(X_test, y_test)),
        })
    best = max(enumerate(rows), key=lambda item: (item[1]["val_fairness"], -item[0]))[1]
    none = next(row for row in rows if row["technique"] == "None")
    return base, best, none, rows


def run_one(seed, split, method, variant, n_iters, static_best, static_none, static_top2):
    from reward_ablation_round2.run_round2 import _run_one
    context = SeedContext(seed)
    with context.global_numpy(context.repetition):
        rows = _run_one(
            seed, split, method, variant, n_iters,
            static_best, static_none, static_top2,
        )
    for row in rows:
        row["dataset"] = DATASET
        row["baseline_dp_gap_pp"] = 100.0 * (1.0 - static_none["test_fairness"])
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(ROOT / "reward_ablation_round2" / "output_compas_10_29"))
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--n-iters", type=int, default=500)
    args = parser.parse_args()
    if args.n_iters != MANIFEST["n_iters"]:
        raise ValueError("n-iters diverge do protocolo ACSIncome")

    output = Path(args.out_dir)
    (output / "cells").mkdir(parents=True, exist_ok=True)
    policies = build_policies(protocol_only=True, include_smote=MANIFEST["include_smote"])
    for seed in MANIFEST["seeds"]:
        split = split_data(int(seed), args.num_samples)
        for method in MANIFEST["models"]:
            _, best, none, static_rows = static_reference(int(seed), split, method)
            top2 = {
                row["technique"]
                for row in sorted(static_rows, key=lambda row: row["val_fairness"], reverse=True)[:2]
            }
            for variant in VARIANTS:
                path = cell_path(output, int(seed), method, variant)
                if path.exists():
                    existing = pd.read_csv(path)
                    validate_run_frame(existing, [int(seed)], [method], [variant], args.n_iters)
                    continue
                rows = pd.DataFrame(run_one(
                    int(seed), split, method, variant, args.n_iters, best, none, top2
                ))
                validate_run_frame(rows, [int(seed)], [method], [variant], args.n_iters)
                write_cell(rows, output, int(seed), method, variant)
                print(f"[DONE] seed={seed} model={method} variant={variant}")
    final = collect_cells(output)
    validate_run_frame(final, MANIFEST["seeds"], MANIFEST["models"], VARIANTS, args.n_iters)
    atomic_write_csv(final, output / "per_seed.csv")
    print(f"[OUTPUT] {output / 'per_seed.csv'} ({len(final)} linhas validadas)")


if __name__ == "__main__":
    main()
