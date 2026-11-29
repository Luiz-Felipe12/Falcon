"""Execute the manifest-defined ACSIncome reward-ablation protocol."""

import argparse
import contextlib
import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_preproc_mab_real_data import load_acs_income
from utils import fairness_metrics, model_training
from reward_ablation.run_ablation import AblationMAB, monotonic_unit_reward, set_xgb_seed
from reward_ablation_round2.config import load_manifest
from reward_ablation_round2.provenance import build_provenance, write_provenance
from reward_ablation_round2.seed_context import SeedContext
from reward_ablation_round2.validation import (
    atomic_write_csv,
    cell_path,
    collect_cells,
    validate_run_frame,
    write_cell,
)
from reward_ablation_round2.variants import variant_names

MANIFEST = load_manifest()
R = float(MANIFEST["R"])
VARIANTS = variant_names()
ACS_STATE = "CA"
ACS_NUM_SAMPLES = 10000


class Round2MAB(AblationMAB):
    def cal_reward(self, model, prev_model):
        value, _ = fairness_metrics(model, self.val_data, self.val_label, self.val_z, "DP")
        previous, _ = fairness_metrics(prev_model, self.val_data, self.val_label, self.val_z, "DP")
        delta_fair = value - previous
        previous_gap = max(0.0, self.fairness_target - previous)
        current_gap = max(0.0, self.fairness_target - value)
        gap_reduction = previous_gap - current_gap
        delta_acc = model.score(self.val_data, self.val_label) - prev_model.score(
            self.val_data, self.val_label
        )
        raw = self._raw_reward(delta_fair, delta_acc, gap_reduction)
        self.last_metrics = {
            "delta_fair": float(delta_fair),
            "delta_acc": float(delta_acc),
            "fairness_score": float(value),
            "fairness_target_gap_reduction": float(gap_reduction),
            "raw": float(raw),
        }
        if self.variant == "V6b":
            reward = monotonic_unit_reward(raw)
        elif self.variant == "V7b":
            reward = float(np.clip((raw + R) / (2.0 * R), 0.0, 1.0))
        else:
            if raw > self.max_val:
                self.max_val = raw
            if self.max_val > 0:
                self.max = self.max_val
            reward = max(0.0, raw / max(1e-12, self.max))
        self.last_reward = float(reward)
        return self.last_reward


def split_data(seed, num_samples, context=None):
    context = context or SeedContext(seed)
    with context.global_numpy(context.sample()):
        X, y, z = load_acs_income(state=ACS_STATE, num_samples=num_samples)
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


def train_policy(policy, X_train, y_train, z_train, X_val, y_val, z_val, method):
    new_X, new_y, new_z = policy.apply(
        X_train, y_train, z_train, val_data=X_val, val_label=y_val, val_z=z_val
    )
    if hasattr(policy, "model_training_with_weights") and getattr(policy, "_last_weights", None) is not None:
        return policy.model_training_with_weights(new_X, new_y, X_val, y_val, method)
    return model_training(new_X, new_y, X_val, y_val, method)


def static_reference(seed, split, method, context=None):
    context = context or SeedContext(seed)
    set_xgb_seed(context.xgb("static"))
    X_train, y_train, z_train, X_val, y_val, z_val, _, _, _, X_test, y_test, z_test = split
    base = model_training(X_train, y_train, X_val, y_val, method)
    rows = []
    from reward_ablation.run_ablation import build_policies

    policies = build_policies(protocol_only=True, include_smote=MANIFEST["include_smote"])
    for index, policy in enumerate(policies):
        with context.global_numpy(context.static_policy(index)):
            with contextlib.redirect_stdout(io.StringIO()):
                model = train_policy(policy, X_train, y_train, z_train, X_val, y_val, z_val, method)
        val_fair, _ = fairness_metrics(model, X_val, y_val, z_val, MANIFEST["fairness_metric"])
        test_fair, _ = fairness_metrics(model, X_test, y_test, z_test, MANIFEST["fairness_metric"])
        rows.append({
            "technique": policy.name,
            "val_fairness": val_fair,
            "test_fairness": test_fair,
            "test_acc": model.score(X_test, y_test),
        })
    expected_k = len(policies)
    if len(rows) != expected_k:
        raise RuntimeError(f"Numero inesperado de politicas: {len(rows)} != {expected_k}")
    best = max(enumerate(rows), key=lambda item: (item[1]["val_fairness"], -item[0]))[1]
    return base, best, next(row for row in rows if row["technique"] == "None"), rows


def _run_one(seed, split, method, variant, n_iters, static_best, static_none, static_top2):
    context = SeedContext(seed)
    set_xgb_seed(context.xgb("bandit", VARIANTS.index(variant)))
    X_train, y_train, z_train, X_val, y_val, z_val, X_un, y_un, z_un, X_test, y_test, z_test = split
    base = model_training(X_train, y_train, X_val, y_val, method)
    mab = Round2MAB(
        X_train, y_train, z_train, X_un, y_un, z_un, X_val, y_val, z_val,
        ml_method=method,
        acc_floor=MANIFEST["acc_floor"],
        reward_lambda=MANIFEST["reward_lambda"],
        fairness_target=MANIFEST["fairness_target"],
        fairness_focus=MANIFEST["fairness_focus"],
        variant=variant,
        n_iters_estimate=n_iters,
        include_smote=MANIFEST["include_smote"],
    )
    rows = []
    for iteration in range(1, n_iters + 1):
        model = mab.make_query(base)
        test_fair, _ = fairness_metrics(model, X_test, y_test, z_test, MANIFEST["fairness_metric"])
        rows.append({
            "seed": seed, "dataset": "income", "model": method, "variant": variant,
            "iteration": iteration, "technique": mab.last_action["policy"],
            "reward": mab.last_reward, "raw_reward": mab.last_metrics["raw"],
            "val_fairness": mab.last_metrics["fairness_score"],
            "test_fairness": test_fair, "test_acc": model.score(X_test, y_test),
            "none_test_fairness": static_none["test_fairness"],
            "baseline_dp_gap_pp": 100.0 * (1.0 - static_none["test_fairness"]),
            "none_test_acc": static_none["test_acc"],
            "static_best": static_best["technique"],
            "static_top2": int(mab.last_action["policy"] in static_top2),
            "static_best_val_fairness": static_best["val_fairness"],
            "static_best_test_fairness": static_best["test_fairness"],
            "static_best_test_gain_pp": 100.0 * (
                static_best["test_fairness"] - static_none["test_fairness"]
            ),
            "gamma": mab.last_action["gamma"],
        })
    return rows


def run_one(seed, split, method, variant, n_iters, static_best, static_none, static_top2):
    """Run one cell with the historical LR RNG stream isolated by context."""
    context = SeedContext(seed)
    with context.global_numpy(context.repetition):
        return _run_one(
            seed, split, method, variant, n_iters,
            static_best, static_none, static_top2,
        )


def parse_seeds(spec):
    result = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            result.extend(range(int(start), int(end) + 1))
        else:
            result.append(int(part))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default=",".join(map(str, MANIFEST["seeds"])))
    parser.add_argument("--models", default=",".join(MANIFEST["models"]))
    parser.add_argument("--num-samples", type=int, default=ACS_NUM_SAMPLES)
    parser.add_argument("--n-iters", type=int, default=MANIFEST["n_iters"])
    parser.add_argument("--out-dir", default=str(ROOT / "experiments" / "acsincome_round2" / "reproduction"))
    args = parser.parse_args()
    seeds = parse_seeds(args.seeds)
    models = [model.strip() for model in args.models.split(",") if model.strip()]
    if seeds != [int(seed) for seed in MANIFEST["seeds"]] or models != MANIFEST["models"]:
        raise ValueError("Seeds/modelos da linha de comando divergem do manifesto")
    if args.num_samples != ACS_NUM_SAMPLES or args.n_iters != MANIFEST["n_iters"]:
        raise ValueError("num-samples/n-iters divergem do manifesto")

    output = Path(args.out_dir)
    (output / "cells").mkdir(parents=True, exist_ok=True)
    from reward_ablation.run_ablation import build_policies
    policies = build_policies(protocol_only=True, include_smote=MANIFEST["include_smote"])
    write_provenance(
        output / "run_provenance.json",
        build_provenance(
            ROOT,
            MANIFEST,
            " ".join(sys.argv),
            [policy.name for policy in policies],
        ),
    )
    for seed in seeds:
        split = split_data(seed, args.num_samples, SeedContext(seed))
        for method in models:
            _, best, none, static_rows = static_reference(seed, split, method, SeedContext(seed))
            top2 = {
                row["technique"]
                for row in sorted(static_rows, key=lambda row: row["val_fairness"], reverse=True)[:2]
            }
            for variant in VARIANTS:
                path = cell_path(output, seed, method, variant)
                if path.exists():
                    existing = pd.read_csv(path)
                    validate_run_frame(existing, [seed], [method], [variant], args.n_iters)
                    continue
                rows = pd.DataFrame(run_one(seed, split, method, variant, args.n_iters, best, none, top2))
                validate_run_frame(rows, [seed], [method], [variant], args.n_iters)
                write_cell(rows, output, seed, method, variant)
                print(f"[DONE] seed={seed} model={method} variant={variant}")
    final = collect_cells(output)
    validate_run_frame(final, seeds, models, VARIANTS, args.n_iters)
    atomic_write_csv(final, output / "per_seed.csv")
    print(f"[OUTPUT] {output / 'per_seed.csv'} ({len(final)} linhas validadas)")


if __name__ == "__main__":
    main()
