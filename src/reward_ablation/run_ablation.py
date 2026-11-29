"""Execução da ablação da recompensa do PreprocMAB.

O módulo mantém todo o código novo dentro de reward_ablation/: src/ e scripts/
não são modificados. A validação V0 deve ser executada antes da rodada completa.
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import utils
from preproc_mab import PreprocMAB
from run_preproc_mab_real_data import load_acs_income, load_acs_employment
from utils import fairness_metrics, model_training

LOADERS = {
    "income": load_acs_income,
    "employment": load_acs_employment,
}
VARIANTS = ["V0", "V1", "V2", "V3a", "V3b", "V5", "V6", "V7"]
STATIC_NAMES = [
    "SampleWeight", "ReweighingCell", "FairPositiveOversample",
    "FairDualOversample", "GroupOversample", "ClassGroupBalance", "None",
]
# Bounds conservadores da recompensa bruta V0:
# delta_fair in [-1, 1], gap_reduction in [-0.98, 0.98], lambda*delta_acc in [-.05,.05].
FIXED_RAW_MIN = -3.01
FIXED_RAW_MAX = 3.01


class SeededXGB:
    def __init__(self, module, seed):
        self._module = module
        self._seed = int(seed)

    def __getattr__(self, name):
        return getattr(self._module, name)

    def train(self, params, *args, **kwargs):
        return self._module.train(dict(params, seed=self._seed, nthread=1), *args, **kwargs)


REAL_XGB = utils.xgb


def set_xgb_seed(seed):
    if REAL_XGB is not None:
        utils.xgb = SeededXGB(REAL_XGB, seed)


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


def build_policies(protocol_only=True, include_smote=True):
    # O protocolo inclui SMOTE quando solicitado; Massaging e DIR continuam fora.
    from preproc_mab import (
        SampleWeightPolicy, ReweighingCellPolicy, FairPositiveOversamplePolicy,
        FairDualOversamplePolicy, GroupOversamplePolicy, ClassGroupBalancePolicy,
        PreprocPolicy,
    )
    policies = [
        SampleWeightPolicy(), ReweighingCellPolicy(), FairPositiveOversamplePolicy(),
        FairDualOversamplePolicy(), GroupOversamplePolicy(), ClassGroupBalancePolicy(),
    ]
    from preproc_mab import _has_smote
    if include_smote and _has_smote:
        from preproc_mab import SMOTEPolicy
        policies.append(SMOTEPolicy())
    if not protocol_only:
        from preproc_mab import _has_aif360_preproc
        if _has_aif360_preproc:
            from preproc_mab import MassagingPolicy, DIRPolicy
            policies.extend([MassagingPolicy(), DIRPolicy()])
    policies.append(PreprocPolicy("None"))
    return policies


def fixed_shift(raw):
    return float(np.clip((raw - FIXED_RAW_MIN) / (FIXED_RAW_MAX - FIXED_RAW_MIN), 0.0, 1.0))


def monotonic_unit_reward(raw):
    """Mapeia toda recompensa real para (0, 1), sem truncamento em zero."""
    return float(1.0 / (1.0 + np.exp(-np.clip(raw, -60.0, 60.0))))


class AblationMAB(PreprocMAB):
    def __init__(self, *args, variant="V0", protocol_only=True, include_smote=True, **kwargs):
        self.variant = variant
        super().__init__(*args, **kwargs)
        if protocol_only:
            self.policies = build_policies(protocol_only=True, include_smote=include_smote)
            self.K = len(self.policies)
            self.w = np.ones(self.K)
            self.eta = float(np.sqrt(np.log(max(self.K, 2)) / (self.K * max(kwargs.get("n_iters_estimate", 500), 1))))

    def _raw_reward(self, delta_fair, delta_acc, gap_reduction):
        fair_term = delta_fair + self.fairness_focus * gap_reduction
        if self.variant == "V1":
            fair_term = fair_term
            accuracy_term = 0.0
        elif self.variant == "V2":
            fair_term = 0.0
            accuracy_term = self.reward_lambda * delta_acc
        elif self.variant == "V3a":
            fair_term = delta_fair
            accuracy_term = self.reward_lambda * delta_acc
        else:
            accuracy_term = self.reward_lambda * delta_acc

        if self.variant == "V3b":
            return fair_term + accuracy_term
        if delta_acc < -self.acc_floor:
            penalty = max(0.0, 1.0 + (delta_acc + self.acc_floor) / self.acc_floor)
            return fair_term * penalty + accuracy_term
        return fair_term + accuracy_term

    def cal_reward(self, model, prev_model):
        value, _ = fairness_metrics(model, self.val_data, self.val_label, self.val_z, "DP")
        prev_value, _ = fairness_metrics(prev_model, self.val_data, self.val_label, self.val_z, "DP")
        delta_fair = value - prev_value
        prev_gap = max(0.0, self.fairness_target - prev_value)
        curr_gap = max(0.0, self.fairness_target - value)
        gap_reduction = prev_gap - curr_gap
        delta_acc = model.score(self.val_data, self.val_label) - prev_model.score(self.val_data, self.val_label)
        raw = self._raw_reward(delta_fair, delta_acc, gap_reduction)

        self.last_metrics = {
            "delta_fair": float(delta_fair), "delta_acc": float(delta_acc),
            "fairness_score": float(value), "fairness_target_gap_reduction": float(gap_reduction),
            "raw": float(raw),
        }
        if self.variant == "V6":
            # Sem truncamento em zero: transformação monotônica para (0, 1).
            reward = monotonic_unit_reward(raw)
        elif self.variant == "V7":
            # Normalização fixa proposta: faixa teórica conservadora [-3.01, 3.01].
            reward = fixed_shift(raw)
        else:
            if raw > self.max_val:
                self.max_val = raw
            if self.max_val > 0:
                self.max = self.max_val
            reward = max(0.0, raw / max(1e-12, self.max))
        self.last_reward = float(reward)
        return float(reward)

    def make_query(self, prev_model, num_examples=None):
        if self.variant != "V5":
            return super().make_query(prev_model, num_examples=num_examples)
        self.iter += 1
        self.gamma = max(self.gamma_min, self.gamma_init * (self.gamma_decay ** self.iter))
        p = np.full(self.K, 1.0 / self.K)
        arm = int(np.random.choice(np.arange(self.K), p=p))
        policy = self.policies[arm]
        new_X, new_y, new_z = policy.apply(
            self._base_train_data, self._base_train_label, self._base_train_z,
            val_data=self.val_data, val_label=self.val_label, val_z=self.val_z,
        )
        if hasattr(policy, "model_training_with_weights") and getattr(policy, "_last_weights", None) is not None:
            model = policy.model_training_with_weights(new_X, new_y, self.val_data, self.val_label, self.ml_method)
        else:
            model = model_training(new_X, new_y, self.val_data, self.val_label, self.ml_method)
        reward = self.cal_reward(model, prev_model)
        # Controle sem bandit: não atualiza pesos.
        self.train_data, self.train_label, self.train_z = new_X, new_y, new_z
        self.last_action = {"arm": arm, "policy": policy.name, "p": p[arm],
                    "old_weight": float(self.w[arm]), "new_weight": float(self.w[arm]),
                    "gamma": float(self.gamma), "eta": float(self.eta),
                    "reward": float(reward)}
        return model


def train_policy(policy, X_train, y_train, z_train, X_val, y_val, z_val, method):
    new_X, new_y, new_z = policy.apply(X_train, y_train, z_train, val_data=X_val, val_label=y_val, val_z=z_val)
    if hasattr(policy, "model_training_with_weights") and getattr(policy, "_last_weights", None) is not None:
        return policy.model_training_with_weights(new_X, new_y, X_val, y_val, method)
    return model_training(new_X, new_y, X_val, y_val, method)


def split_for_seed(seed, dataset, num_samples):
    np.random.seed(seed)
    X, y, z = LOADERS[dataset](state="CA", num_samples=num_samples)
    X_train, X_temp, y_train, y_temp, z_train, z_temp = train_test_split(X, y, z, test_size=0.8, random_state=seed)
    X_val, X_rest, y_val, y_rest, z_val, z_rest = train_test_split(X_temp, y_temp, z_temp, test_size=0.75, random_state=seed)
    X_un, X_test, y_un, y_test, z_un, z_test = train_test_split(X_rest, y_rest, z_rest, test_size=0.5, random_state=seed)
    return X_train, y_train, z_train, X_val, y_val, z_val, X_un, y_un, z_un, X_test, y_test, z_test


def static_reference(seed, split, method):
    X_train, y_train, z_train, X_val, y_val, z_val, _, _, _, X_test, y_test, z_test = split
    np.random.seed(seed * 1000 + 9000)
    base = model_training(X_train, y_train, X_val, y_val, method)
    rows = []
    for k, policy in enumerate(build_policies()):
        np.random.seed(seed * 1000 + k)
        with contextlib.redirect_stdout(io.StringIO()):
            model = train_policy(policy, X_train, y_train, z_train, X_val, y_val, z_val, method)
        val_fair, _ = fairness_metrics(model, X_val, y_val, z_val, "DP")
        test_fair, _ = fairness_metrics(model, X_test, y_test, z_test, "DP")
        rows.append({"technique": policy.name, "val_fairness": val_fair,
                     "test_fairness": test_fair, "test_acc": model.score(X_test, y_test)})
    # Critério simples e pré-definido: maior fairness na validação; ordem da lista resolve empates.
    best = max(enumerate(rows), key=lambda item: (item[1]["val_fairness"], -item[0]))[1]
    none = next(row for row in rows if row["technique"] == "None")
    return best, none, rows, base


def run_variant(seed, split, method, variant, n_iters):
    X_train, y_train, z_train, X_val, y_val, z_val = split[:6]
    X_un, y_un, z_un = split[6:9]
    X_test, y_test, z_test = split[9:]
    np.random.seed(seed)
    set_xgb_seed(seed)
    base_model = model_training(X_train, y_train, X_val, y_val, method)
    mab = AblationMAB(X_train, y_train, z_train, X_un, y_un, z_un, X_val, y_val, z_val,
                      ml_method=method, acc_floor=0.03, reward_lambda=0.05,
                      fairness_target=0.98, fairness_focus=2.0,
                      variant=variant, n_iters_estimate=n_iters, include_smote=True)
    initial_test_fair, _ = fairness_metrics(base_model, X_test, y_test, z_test, "DP")
    initial_test_acc = base_model.score(X_test, y_test)
    rows = []
    for iteration in range(1, n_iters + 1):
        model = mab.make_query(base_model)
        metrics = mab.last_metrics
        test_fair, _ = fairness_metrics(model, X_test, y_test, z_test, "DP")
        rows.append({"seed": seed, "dataset": None, "model": method, "variant": variant,
                     "iteration": iteration, "technique": mab.last_action["policy"],
                     "reward": float(mab.last_reward),
                     "raw_reward": metrics["raw"], "val_fairness": metrics["fairness_score"],
                     "test_fairness": test_fair, "test_acc": model.score(X_test, y_test),
                     "gamma": mab.last_action["gamma"]})
    final = rows[-1]
    final.update({"initial_test_fairness": initial_test_fair, "initial_test_acc": initial_test_acc})
    return rows, final


def validate_v0(seed, dataset, method, num_samples, n_iters):
    """Compara recompensas do original e da implementação V0 sob o mesmo estado."""
    original = []
    variant = []
    for target in (original, variant):
        np.random.seed(seed)
        split = split_for_seed(seed, dataset, num_samples)
        X_train, y_train, z_train, X_val, y_val, z_val, X_un, y_un, z_un = split[:9]
        set_xgb_seed(seed)
        base = model_training(X_train, y_train, X_val, y_val, method)
        cls = PreprocMAB if target is original else AblationMAB
        kwargs = dict(ml_method=method, acc_floor=0.03, reward_lambda=0.05,
                      fairness_target=0.98, fairness_focus=2.0, n_iters_estimate=n_iters)
        mab = cls(X_train, y_train, z_train, X_un, y_un, z_un, X_val, y_val, z_val, **kwargs) if target is original else cls(X_train, y_train, z_train, X_un, y_un, z_un, X_val, y_val, z_val, variant="V0", protocol_only=False, **kwargs)
        for _ in range(n_iters):
            mab.make_query(base)
            original_or_variant = mab.last_metrics.get("raw", 0.0) if False else None
            if target is original:
                reward = max(0.0, mab.last_metrics["raw"] / max(1e-12, mab.max))
            else:
                reward = max(0.0, mab.last_metrics["raw"] / max(1e-12, mab.max))
            target.append(float(reward))
    diff = max(abs(a - b) for a, b in zip(original, variant))
    return diff, original, variant


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--datasets", default="income,employment")
    parser.add_argument("--models", default="lr")
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--n-iters", type=int, default=500)
    parser.add_argument("--out-dir", default=os.path.join(HERE, "output_round1"))
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    seeds = parse_seeds(args.seeds)
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    models = [item.strip() for item in args.models.split(",") if item.strip()]
    os.makedirs(args.out_dir, exist_ok=True)
    output_path = os.path.join(args.out_dir, "per_seed.csv")
    config_path = os.path.join(args.out_dir, "run_config.json")
    if not args.skip_validation:
        diff, _, _ = validate_v0(seeds[0], datasets[0], models[0], args.num_samples, min(20, args.n_iters))
        print(f"[VALIDACAO V0] diferenca maxima={diff:.3e}")
        if diff >= 1e-10:
            raise RuntimeError("V0 não reproduziu as recompensas originais; rodada interrompida.")
        if args.validate_only:
            return
    done = set()
    if os.path.exists(output_path):
        old = pd.read_csv(output_path)
        done = set(zip(old.seed.astype(int), old.dataset, old.model, old.variant))
    config = {"seeds": seeds, "datasets": datasets, "models": models, "variants": VARIANTS,
              "num_samples": args.num_samples, "n_iters": args.n_iters,
              "fixed_raw_range": [FIXED_RAW_MIN, FIXED_RAW_MAX], "started": time.time()}
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    first = not os.path.exists(output_path)
    for seed in seeds:
        for dataset in datasets:
            np.random.seed(seed)
            split = split_for_seed(seed, dataset, args.num_samples)
            for model in models:
                static_best, static_none, static_rows, _ = static_reference(seed, split, model)
                for variant in VARIANTS:
                    key = (seed, dataset, model, variant)
                    if key in done:
                        continue
                    rows, final = run_variant(seed, split, model, variant, args.n_iters)
                    static_gain_val = static_best["val_fairness"] - static_none["val_fairness"]
                    static_gain_test = static_best["test_fairness"] - static_none["test_fairness"]
                    for row in rows:
                        row["dataset"] = dataset
                        row["static_best"] = static_best["technique"]
                        row["static_gain_val_fairness"] = static_gain_val
                        row["static_gain_test_fairness"] = static_gain_test
                        row["static_best_test_fairness"] = static_best["test_fairness"]
                        row["none_test_fairness"] = static_none["test_fairness"]
                        row["static_best_test_gain_pct"] = (100.0 * static_gain_test / static_none["test_fairness"] if static_none["test_fairness"] else np.nan)
                        row["variant_test_gain_abs"] = row["test_fairness"] - static_none["test_fairness"]
                        row["variant_test_gain_pct_static"] = (100.0 * (row["test_fairness"] - static_none["test_fairness"]) / static_gain_test if static_gain_test else np.nan)
                        row["variant_test_acc_vs_none"] = row["test_acc"] - static_none["test_acc"]
                        row["static_best_val_fairness"] = static_best["val_fairness"]
                    pd.DataFrame(rows).to_csv(output_path, mode="a", header=first, index=False)
                    first = False
    print(f"[OUTPUT] {output_path}")


if __name__ == "__main__":
    main()
