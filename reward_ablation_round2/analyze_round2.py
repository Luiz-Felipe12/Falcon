"""Agrega a rodada 2 e aplica C0-C3 sem alterar os limiares."""
import argparse
import contextlib
import io
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reward_ablation_round2.config import load_manifest
from reward_ablation_round2.generate_latex import write_latex
from reward_ablation_round2.run_round2 import split_data, static_reference
from reward_ablation_round2.seed_context import SeedContext
from reward_ablation_round2.validation import (
    atomic_write_csv,
    read_csv_checked,
    validate_run_frame,
)
from reward_ablation_round2.variants import variant_names

MANIFEST = load_manifest()
VARIANTS = variant_names()

def bootstrap(values, rng, n=10000):
    values = np.asarray(values, dtype=float)
    samples = rng.choice(values, size=(n, len(values)), replace=True)
    means = samples.mean(axis=1)
    return np.percentile(means, [2.5, 97.5])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_path")
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()
    out = args.output_dir or os.path.dirname(os.path.abspath(args.input_path))
    os.makedirs(out, exist_ok=True)
    df = read_csv_checked(args.input_path)
    if df.isna().any().any():
        raise ValueError("Artefato contém NaN; análise interrompida")
    seeds = [int(seed) for seed in MANIFEST["seeds"]]
    models = list(MANIFEST["models"])
    validate_run_frame(df, seeds, models, VARIANTS, MANIFEST["n_iters"], require_complete=True)
    if "none_test_acc" not in df.columns:
        none_acc = {}
        for seed, model in df[["seed", "model"]].drop_duplicates().itertuples(index=False):
            split = split_data(int(seed), 10000, SeedContext(int(seed)))
            with contextlib.redirect_stdout(io.StringIO()):
                _, _, none, _ = static_reference(int(seed), split, model, SeedContext(int(seed)))
            none_acc[(int(seed), model)] = none["test_acc"]
        df["none_test_acc"] = [none_acc[(int(seed), model)] for seed, model in zip(df.seed, df.model)]
    if "baseline_dp_gap_pp" not in df.columns:
        df["baseline_dp_gap_pp"] = 100.0 * (1.0 - df["none_test_fairness"])
    atomic_write_csv(df, os.path.join(out, "per_seed_enriched.csv"))
    df["gain_pp"] = 100.0 * (df["test_fairness"] - df["none_test_fairness"])
    df["acc_vs_none"] = df["test_acc"] - df["none_test_acc"]
    tail = df[df.iteration.between(401, 500)].copy()
    metric = tail.groupby(["seed", "model", "variant"], as_index=False).agg(
        G=("gain_pp", "mean"), G_final=("gain_pp", "last"),
        acc_vs_none=("acc_vs_none", "mean"), top2_fraction=("static_top2", "mean"))
    metric.to_csv(os.path.join(out, "final_per_seed.csv"), index=False)

    pulls = df.groupby(["seed", "model", "variant", "technique"]).size().rename("pulls").reset_index()
    pulls["fraction"] = pulls["pulls"] / pulls.groupby(["seed", "model", "variant"]).pulls.transform("sum")
    pulls.to_csv(os.path.join(out, "pull_fractions.csv"), index=False)

    rng = np.random.default_rng(20261024)
    comparisons = []
    for model in sorted(metric.model.unique()):
        base = metric[(metric.variant == "V0") & (metric.model == model)].set_index("seed").G
        for variant in VARIANTS[1:]:
            other = metric[(metric.variant == variant) & (metric.model == model)].set_index("seed").G
            pair = pd.concat([other.rename("other"), base.rename("v0")], axis=1).dropna()
            diff = pair.other - pair.v0
            try:
                p = float(wilcoxon(diff, alternative="two-sided").pvalue)
            except ValueError:
                p = 1.0
            ci = bootstrap(diff.to_numpy(), rng)
            comparisons.append({"model": model, "variant": variant, "n": len(diff),
                                "mean_diff_pp": diff.mean(), "sd_diff_pp": diff.std(ddof=1),
                                "ci95_low_pp": ci[0], "ci95_high_pp": ci[1],
                                "p_wilcoxon": p,
                                "n_worse": int((diff < 0).sum()),
                                "n_better": int((diff > 0).sum()),
                                "n_tie": int((diff == 0).sum())})
    comparisons = pd.DataFrame(comparisons)
    comparisons["p_holm"] = multipletests(comparisons.p_wilcoxon, method="holm")[1]
    comparisons.to_csv(os.path.join(out, "comparisons.csv"), index=False)
    metric.to_csv(os.path.join(out, "aggregated.csv"), index=False)
    write_latex(
        metric,
        os.path.join(out, "resultados.tex"),
        raw=df,
        comparisons=comparisons,
    )

    def criterion_row(variant, limit, require_holm=True):
        sub = comparisons[comparisons.variant == variant]
        qualifying = sub[(sub.mean_diff_pp <= limit) & (sub.ci95_low_pp * sub.ci95_high_pp > 0) & ((sub.p_holm < .05) if require_holm else True)]
        both = len(qualifying) == 2
        return sub, qualifying, both

    c0 = comparisons[comparisons.variant == "V2"]
    c1 = comparisons[comparisons.variant == "V5"]
    c2_v1, c2q_v1, _ = criterion_row("V1", -.5)
    c2_v3a, c2q_v3a, _ = criterion_row("V3a", -.5)
    c3_v6b, c3q_v6b, _ = criterion_row("V6b", -.5)
    c3_v7b, c3q_v7b, _ = criterion_row("V7b", -.5)
    def fmt(sub):
        return "; ".join(f"{r.model}: diff={r.mean_diff_pp:.3f}, IC=[{r.ci95_low_pp:.3f},{r.ci95_high_pp:.3f}], Holm={r.p_holm:.4g}" for _, r in sub.iterrows())
    c0_ok = len(c0) == 2 and all((c0.mean_diff_pp <= -1.0) & (c0.ci95_low_pp * c0.ci95_high_pp > 0))
    c1_ok = len(c1) == 2 and all((c1.mean_diff_pp <= -1.0) & (c1.ci95_low_pp * c1.ci95_high_pp > 0) & (c1.p_holm < .05))
    def c2_verdict(sub):
        relevant = any((sub.mean_diff_pp <= -.5) & (sub.ci95_low_pp * sub.ci95_high_pp > 0) & (sub.p_holm < .05))
        irrelevant = len(sub) == 2 and all((sub.ci95_low_pp >= -.3) & (sub.ci95_high_pp <= .3))
        return "relevante" if relevant else ("irrelevante" if irrelevant else "inconclusivo")
    def c3_verdict(sub):
        relevant = any((sub.mean_diff_pp <= -.5) & (sub.ci95_low_pp * sub.ci95_high_pp > 0) & (sub.p_holm < .05))
        equivalent = len(sub) == 2 and all((sub.ci95_low_pp >= -.5) & (sub.ci95_high_pp <= .5))
        return "a escala importa" if relevant else ("equivalente" if equivalent else "inconclusivo")

    dataset_label = str(df["dataset"].iloc[0]).upper()
    lines = [f"# Análise de variantes da recompensa — {dataset_label}", "",
             "## Métrica e escala fixadas antes da rodada", "",
             "G é a média, nas iterações 401–500, de 100*(test_fairness - none_test_fairness), em pontos percentuais de DP. R foi congelado em 0,288226823066.",
             "R é a constante congelada no manifesto. V6b usa sigmoid(raw), sem truncamento em zero. V7b usa clip((raw+R)/(2R), 0, 1). O treino é refeito a cada iteração sobre os dados originais; não há acúmulo, e cada recompensa compara com o mesmo base_model.", "",
             "## Comparações pareadas", "", comparisons.to_markdown(index=False), "",
             "## Aplicação literal dos critérios", "",
             f"C0: {'PASSA' if c0_ok else 'FALHA'} — {fmt(c0)}. V2 deve ser <= -1,0 p.p. com IC excluindo 0 em ambos os modelos.",
             f"C1: {'PASSA' if c1_ok else 'FALHA'} — {fmt(c1)}. V5 deve ser <= -1,0 p.p., IC excluindo 0 e Holm < 0,05 em ambos.",
             f"C2: V1 = {c2_verdict(c2_v1)} ({fmt(c2_v1)}); V3a = {c2_verdict(c2_v3a)} ({fmt(c2_v3a)}).",
             f"C3: V6b = {c3_verdict(c3_v6b)} ({fmt(c3_v6b)}); V7b = {c3_verdict(c3_v7b)} ({fmt(c3_v7b)}).", "",
             "## Limitações", "",
             f"Dataset {dataset_label}, 20 sementes (10–29), modelos lr e xgb, e as sete variantes da rodada 2. A conclusão não generaliza para outros datasets ou estados."]
    with open(os.path.join(out, "relatorio_ablacao_round2.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")

if __name__ == "__main__":
    main()
