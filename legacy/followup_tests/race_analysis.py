"""Analyze all-RAC1P output after baseline_multiseed_race.py finishes."""
import argparse
import ast
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from regression_pilot.stats_utils import bootstrap_ci, holm, wilcoxon_p, wilson_ci


def parse_means(value):
    return {int(k): float(v) for k, v in ast.literal_eval(value).items()}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("input"); args = parser.parse_args()
    out = Path(args.input); per_seed = pd.read_csv(out / "per_seed.csv", keep_default_na=False)
    individual = pd.read_csv(out / "individual.csv.gz", keep_default_na=False)
    rows = []
    for keys, group in individual.groupby(["seed", "dataset_name", "ml_method", "tecnica"]):
        race = group["RAC1P"].to_numpy(); prediction = group["y_predito"].to_numpy(); y = group["y_verdadeiro"].to_numpy()
        means = {int(g): prediction[race == g].mean() for g in np.unique(race)}
        rows.append({**dict(zip(["seed", "dataset_name", "ml_method", "tecnica"], keys)), "max_pairwise_gap": max(means.values()) - min(means.values()), "race_means": repr(means)})
    race = pd.DataFrame(rows); race.to_csv(out / "race_metrics.csv", index=False)
    merged = per_seed.merge(race, on=["seed", "dataset_name", "ml_method", "tecnica"], validate="1:1")
    base = merged[merged.tecnica == "None"]; treated = merged[merged.tecnica != "None"]
    pairs = treated.merge(base, on=["seed", "dataset_name", "ml_method"], suffixes=("", "_base"), validate="m:1")
    metrics = {"delta_b": "delta_b", "delta_w": "delta_w", "max_pairwise_gap": "max_pairwise_gap"}
    result = []
    for keys, group in pairs.groupby(["tecnica", "dataset_name", "ml_method"]):
        for metric, column in metrics.items():
            diff = group[column] - group[column + "_base"]
            total = group["total_base"].abs().replace(0, np.nan)
            result.append({**dict(zip(["tecnica", "dataset_name", "ml_method"], keys)), "metric": metric, "n": len(diff), "mean_diff": diff.mean(), "ci95_lo": bootstrap_ci(diff.to_numpy())[0], "ci95_hi": bootstrap_ci(diff.to_numpy())[1], "p_wilcoxon": wilcoxon_p(diff), "pct_baseline_total_mean": 100 * (diff / total).mean()})
    summary = pd.DataFrame(result); summary["p_holm"] = holm(summary.p_wilcoxon.to_numpy()); summary["significant_holm"] = summary.p_holm < .05; summary["practically_irrelevant"] = summary.significant_holm & (summary.pct_baseline_total_mean.abs() < 1); summary.to_csv(out / "race_paired.csv", index=False)
    binary = individual.copy(); binary["benefit"] = binary.y_predito - binary.y_verdadeiro + 1; binary["z"] = binary.z.astype(int)
    gaps = binary.groupby(["seed", "dataset_name", "ml_method", "tecnica", "z"]).benefit.mean().unstack("z").reset_index(); gaps["gap"] = gaps[1] - gaps[0]
    base_gap = gaps[gaps.tecnica == "None"][["seed", "dataset_name", "ml_method", "gap"]].rename(columns={"gap": "gap_base"})
    gaps = gaps.merge(base_gap, on=["seed", "dataset_name", "ml_method"]); gaps["supercorrection"] = (np.sign(gaps.gap) != np.sign(gaps.gap_base)) & (gaps.gap.abs() > gaps.gap_base.abs())
    freq = gaps[gaps.tecnica != "None"].groupby(["dataset_name", "ml_method", "tecnica"]).supercorrection.agg(["sum", "count"]).reset_index(); freq["lo"], freq["hi"] = zip(*freq.apply(lambda row: wilson_ci(row["sum"], row["count"]), axis=1)); freq["classification"] = np.where(freq.lo > .25, "supercorrecao real", np.where(freq.hi < .25, "ruido", "inconclusivo")); freq.to_csv(out / "supercorrection.csv", index=False)
    print(summary.to_string(index=False)); print(freq.to_string(index=False))


if __name__ == "__main__": main()