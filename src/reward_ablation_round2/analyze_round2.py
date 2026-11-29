"""Agrega a rodada 2 e aplica C0-C3 sem alterar os limiares."""
import argparse
import contextlib
import io
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from reward_ablation_round2.config import load_manifest
from reward_ablation_round2.generate_latex import write_latex
from reward_ablation_round2.run_round2 import split_data, static_reference
from reward_ablation_round2.seed_context import SeedContext
from reward_ablation_round2.validation import (
    atomic_write_csv,
    read_csv_checked,
    validate_run_frame,
)
MANIFEST = load_manifest()

def bootstrap(values, rng, n=10000):
    values = np.asarray(values, dtype=float)
    samples = rng.choice(values, size=(n, len(values)), replace=True)
    means = samples.mean(axis=1)
    return np.percentile(means, [2.5, 97.5])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_path")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--manifest", default=None)
    args = ap.parse_args()
    manifest = load_manifest(args.manifest)
    variants = list(manifest["variants"])
    out = args.output_dir or os.path.dirname(os.path.abspath(args.input_path))
    os.makedirs(out, exist_ok=True)
    df = read_csv_checked(args.input_path)
    if df.isna().any().any():
        raise ValueError("Artefato contém NaN; análise interrompida")
    if "dataset" in manifest and set(df["dataset"].astype(str)) != {
        manifest["dataset"].lower().replace("acs", "")
    }:
        raise ValueError(
            f"Dataset no artefato diverge do manifesto {manifest['dataset']}"
        )
    seeds = [int(seed) for seed in manifest["seeds"]]
    models = list(manifest["models"])
    validate_run_frame(df, seeds, models, variants, manifest["n_iters"], require_complete=True)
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
    tail = df[df.iteration.between(max(1, manifest["n_iters"] - 99), manifest["n_iters"])].copy()
    metric = tail.groupby(["seed", "model", "variant"], as_index=False).agg(
        G=("gain_pp", "mean"), G_final=("gain_pp", "last"),
        acc_vs_none=("acc_vs_none", "mean"))
    top2_start = max(1, manifest["n_iters"] - 49)
    tail50 = df[df.iteration.between(top2_start, manifest["n_iters"])]
    top2 = tail50.groupby(["seed", "model", "variant"], as_index=False).agg(
        top2_fraction=("static_top2", "mean")
    )
    metric = metric.merge(top2, on=["seed", "model", "variant"], validate="one_to_one")
    metric.to_csv(os.path.join(out, "final_per_seed.csv"), index=False)

    static_reference = (
        df.groupby(["seed", "model"], as_index=False)
        .agg(
            static_best=("static_best", "first"),
            static_best_val_fairness=("static_best_val_fairness", "first"),
            static_best_test_fairness=("static_best_test_fairness", "first"),
            static_best_test_gain_pp=("static_best_test_gain_pp", "first"),
            baseline_dp_gap_pp=("baseline_dp_gap_pp", "first"),
            none_test_acc=("none_test_acc", "first"),
        )
    )
    static_reference.to_csv(os.path.join(out, "static_reference.csv"), index=False)

    ratio = metric[metric.variant == "V0"][
        ["seed", "model", "G"]
    ].rename(columns={"G": "G_V0"}).merge(
        static_reference[["seed", "model", "static_best_test_gain_pp"]],
        on=["seed", "model"],
        validate="one_to_one",
    )
    expected_per_model = len(seeds)
    if not ratio.groupby("model").size().eq(expected_per_model).all():
        raise ValueError(f"Tabela principal de razão deve incluir {expected_per_model} sementes por modelo")
    ratio["paired_diff_pp"] = ratio["G_V0"] - ratio["static_best_test_gain_pp"]
    ratio.to_csv(os.path.join(out, "ratio.csv"), index=False)
    ratio_filtered = ratio[
        ratio.static_best_test_gain_pp >= manifest["ratio_min_static_gain_pp"]
    ].copy()
    ratio_filtered.to_csv(os.path.join(out, "ratio_filtered.csv"), index=False)

    pull_counts = tail50.groupby(
        ["seed", "model", "variant", "technique"]
    ).size().rename("pulls").reset_index()
    pull_groups = tail50[["seed", "model", "variant"]].drop_duplicates().assign(_cross=1)
    technique_names = pd.DataFrame(
        {"technique": sorted(df["technique"].astype(str).unique()), "_cross": 1}
    )
    pulls = pull_groups.merge(technique_names, on="_cross").drop(columns="_cross")
    pulls = pulls.merge(
        pull_counts,
        on=["seed", "model", "variant", "technique"],
        how="left",
        validate="one_to_one",
    )
    pulls["pulls"] = pulls["pulls"].fillna(0).astype(int)
    pulls["fraction"] = pulls["pulls"] / pulls.groupby(["seed", "model", "variant"]).pulls.transform("sum")
    pulls.to_csv(os.path.join(out, "pull_fractions.csv"), index=False)
    pulls.to_csv(os.path.join(out, "pull_fractions_last50.csv"), index=False)

    rng = np.random.default_rng(20261024)
    comparisons = []
    for model in sorted(metric.model.unique()):
        base = metric[(metric.variant == "V0") & (metric.model == model)].set_index("seed").G
        for variant in variants[1:]:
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
    audit_lines = []
    provenance_path = os.path.join(out, "compas_provenance.json")
    if dataset_label == "COMPAS" and os.path.isfile(provenance_path):
        with open(provenance_path, encoding="utf-8") as handle:
            provenance = json.load(handle)
        loader_line = provenance.get("loader_log_line")
        if loader_line:
            audit_lines.extend([
                "## Log do carregador e determinismo",
                "",
                f"Carregador COMPAS: `{loader_line}`",
            ])
        determinism = provenance.get("determinism_test")
        if determinism:
            audit_lines.extend([
                "",
                "Teste de determinismo (`test_compas_determinism.py`): "
                f"{determinism['result']}; verificou semente {determinism['seed']}, "
                f"V0, LR e XGBoost, duas execuções por modelo, igualdade exata de "
                "`G` e `acc_vs_none`.",
            ])
    lines = [f"# Análise de variantes da recompensa — {dataset_label}", "",
             "## Métrica e escala fixadas antes da rodada", "",
             f"G é a média, nas iterações {max(1, manifest['n_iters'] - 99)}–{manifest['n_iters']}, de 100*(test_fairness - none_test_fairness), em pontos percentuais de DP. R = {manifest['R']:.12f} foi calibrado em {manifest.get('R_calibrated_on', 'ACSIncome')}; recalibrado para este conjunto: {manifest.get('R_recalibrated', False)}.",
             f"A tabela principal da razão usa todas as {len(seeds)} sementes: razão das médias G_V0/G_static e diferença pareada média, ambas com IC bootstrap de 95% (seed 20261024). A tabela filtrada por ganho estático >= {manifest['ratio_min_static_gain_pp']:g} p.p. é apenas auxiliar e pode sofrer viés de seleção.",
             "V6b usa sigmoid(raw), sem truncamento em zero. V7b usa clip((raw+R)/(2R), 0, 1). O treino é refeito a cada iteração sobre os dados originais; não há acúmulo, e cada recompensa compara com o mesmo base_model.",
             f"As frações de escolha por técnica e a fração top-2 usam as últimas {min(50, manifest['n_iters'])} iterações.", "",
             "## Comparações pareadas", "", comparisons.to_markdown(index=False), "",
             "## Aplicação literal dos critérios", "",
             f"C0: {'PASSA' if c0_ok else 'FALHA'} — {fmt(c0)}. V2 deve ser <= -1,0 p.p. com IC excluindo 0 em ambos os modelos.",
             f"C1: {'PASSA' if c1_ok else 'FALHA'} — {fmt(c1)}. V5 deve ser <= -1,0 p.p., IC excluindo 0 e Holm < 0,05 em ambos.",
             f"C2: V1 = {c2_verdict(c2_v1)} ({fmt(c2_v1)}); V3a = {c2_verdict(c2_v3a)} ({fmt(c2_v3a)}).",
             f"C3: V6b = {c3_verdict(c3_v6b)} ({fmt(c3_v6b)}); V7b = {c3_verdict(c3_v7b)} ({fmt(c3_v7b)}).", "",
             "## Limitações", "",
             f"Dataset {dataset_label}, {len(seeds)} sementes ({min(seeds)}–{max(seeds)}), modelos {', '.join(models)} e {len(variants)} variantes. A conclusão não generaliza para outros datasets ou estados."]
    if audit_lines:
        lines.extend(["", *audit_lines])
    with open(os.path.join(out, "relatorio_ablacao_round2.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")

if __name__ == "__main__":
    main()
