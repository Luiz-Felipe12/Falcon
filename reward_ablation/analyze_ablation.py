"""Agrega a saída da ablação e aplica o critério pré-fixado."""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

VARIANTS = ["V0", "V1", "V2", "V3a", "V3b", "V5", "V6", "V7"]


def bootstrap_ci(values, rng, n=10000):
    values = np.asarray(values, dtype=float)
    means = np.mean(rng.choice(values, size=(n, len(values)), replace=True), axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def aggregate(input_path, output_dir):
    df = pd.read_csv(input_path)
    final = df.sort_values("iteration").groupby(["seed", "dataset", "model", "variant"], as_index=False).tail(1).copy()
    final["main_metric_pp"] = final["variant_test_gain_pct_static"]
    final["gain_abs_dp_pp"] = 100.0 * final["variant_test_gain_abs"]
    final.to_csv(os.path.join(output_dir, "final_per_seed.csv"), index=False)

    fractions = (df.groupby(["seed", "dataset", "model", "variant", "technique"])
                   .size().rename("pulls").reset_index())
    totals = fractions.groupby(["seed", "dataset", "model", "variant"])["pulls"].transform("sum")
    fractions["pull_fraction"] = fractions["pulls"] / totals
    fractions.to_csv(os.path.join(output_dir, "pull_fractions.csv"), index=False)

    stabilization_rows = []
    for keys, group in df.sort_values("iteration").groupby(["seed", "dataset", "model", "variant"]):
        counts = {}
        leader = None
        stable_at = np.nan
        for _, row in group.iterrows():
            technique = row["technique"]
            counts[technique] = counts.get(technique, 0) + 1
            current = max(counts.items(), key=lambda item: (item[1], str(item[0])))[0]
            if current != leader:
                leader = current
                stable_at = row["iteration"]
        stabilization_rows.append({"seed": keys[0], "dataset": keys[1], "model": keys[2],
                                   "variant": keys[3], "dominant_technique": leader,
                                   "stabilization_iteration": stable_at})
    pd.DataFrame(stabilization_rows).to_csv(os.path.join(output_dir, "stabilization.csv"), index=False)

    rows = []
    comparisons = []
    rng = np.random.default_rng(20261024)
    for (dataset, model), combo in final.groupby(["dataset", "model"]):
        v0 = combo.loc[combo.variant == "V0"].set_index("seed")["main_metric_pp"]
        for variant in VARIANTS:
            values = combo.loc[combo.variant == variant].set_index("seed")["main_metric_pp"]
            rows.append({"dataset": dataset, "model": model, "variant": variant,
                         "n": int(values.notna().sum()), "mean_metric_pp": values.mean(),
                         "sd_metric_pp": values.std(ddof=1),
                         "mean_gain_abs_dp_pp": combo.loc[combo.variant == variant, "gain_abs_dp_pp"].mean()})
            if variant == "V0":
                continue
            paired = pd.concat([values.rename("variant"), v0.rename("v0")], axis=1).dropna()
            diff = paired["variant"] - paired["v0"]
            try:
                p = float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
            except ValueError:
                p = 1.0
            ci_low, ci_high = bootstrap_ci(diff.to_numpy(), rng)
            comparisons.append({"dataset": dataset, "model": model, "variant": variant,
                                "mean_diff_pp": diff.mean(),
                                "sd_diff_pp": diff.std(ddof=1),
                                "ci95_low_pp": ci_low,
                                "ci95_high_pp": ci_high,
                                "p_wilcoxon": p, "n": len(diff)})
    comparison_df = pd.DataFrame(comparisons)
    if not comparison_df.empty:
        comparison_df["p_holm"] = multipletests(comparison_df.p_wilcoxon, method="holm")[1]
    else:
        comparison_df["p_holm"] = []
    comparison_df.to_csv(os.path.join(output_dir, "comparisons.csv"), index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(output_dir, "aggregated.csv"), index=False)

    report = ["# Relatório da ablação da recompensa", "", "## Métrica principal", "",
              "A métrica principal é o ganho de fairness no teste em pontos percentuais do ganho da melhor técnica estática. A técnica estática é escolhida pelo maior fairness na validação.", "",
              "## Comparações pareadas", "",
              comparison_df.to_markdown(index=False) if not comparison_df.empty else "Sem comparações disponíveis.", "",
              "## Aplicação literal do critério", "",
              "Uma variante removida é relevante quando a diferença absoluta em relação a V0 é de pelo menos 5 p.p., o IC95% exclui zero e p_holm < 0,05 em pelo menos 2 das 4 combinações. É irrelevante quando o IC95% fica inteiro em [-5, 5] p.p. em pelo menos 3 das 4 combinações; caso contrário, é inconclusiva."]
    with open(os.path.join(output_dir, "relatorio_ablacao.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(report) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    output_dir = args.output_dir or os.path.dirname(os.path.abspath(args.input_path))
    os.makedirs(output_dir, exist_ok=True)
    aggregate(args.input_path, output_dir)


if __name__ == "__main__":
    main()
