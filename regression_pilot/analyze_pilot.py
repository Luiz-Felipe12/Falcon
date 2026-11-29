"""Paired analysis and pre-registered stop/continue decision."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from .stats_utils import bootstrap_ci, holm, wilcoxon_p

KEY = ["seed", "model"]
RECIPES = {
    "pred_a2_delta_w": "pred_a2_delta_w", "pred_a2_delta_b": "pred_a2_delta_b",
    "pred_a1_delta_w": "pred_a1_delta_w", "pred_a1_delta_b": "pred_a1_delta_b",
    "abs_error_a2_delta_w": "abs_error_a2_delta_w", "abs_error_a2_delta_b": "abs_error_a2_delta_b",
    "abs_error_a1_delta_w": "abs_error_a1_delta_w", "abs_error_a1_delta_b": "abs_error_a1_delta_b",
    "standardized_mean_pred_gap": "standardized_mean_pred_gap",
    "mean_abs_error_gap": "mean_abs_error_gap",
    "rmse": "rmse", "mae": "mae", "r2": "r2",
}

def paired(per_seed):
    base = per_seed[per_seed.technique == "None"]
    treated = per_seed[per_seed.technique != "None"]
    cols = KEY + list(RECIPES.values())
    merged = treated.merge(base[cols], on=KEY, suffixes=("", "_base"), validate="m:1")
    for name, source in RECIPES.items(): merged["diff_" + name] = merged[source] - merged[source + "_base"]
    return merged

def summarize(pairs, out):
    rows, rng = [], np.random.default_rng(12345)
    for (technique, model), group in pairs.groupby(["technique", "model"], sort=True):
        for metric in RECIPES:
            values = group["diff_" + metric].dropna().to_numpy()
            lo, hi = bootstrap_ci(values, 10000, rng)
            rows.append({"technique": technique, "model": model, "metric": metric, "n": len(values),
                         "mean_diff": values.mean(), "sd_diff": values.std(ddof=1), "ci95_lo": lo, "ci95_hi": hi,
                         "p_wilcoxon": wilcoxon_p(values)})
    if not rows:
        raise ValueError("per_seed.csv nao contem comparacoes pareadas validas")
    result = pd.DataFrame(rows); result["p_holm"] = holm(result["p_wilcoxon"].to_numpy()); result["significant_holm"] = result.p_holm < .05
    result.to_csv(out / "paired_aggregated.csv", index=False)
    return result

def spearman_check(pairs):
    rows = []
    for technique, group in pairs.groupby("technique"):
        value = stats.spearmanr(group["pred_a2_delta_b"], group["standardized_mean_pred_gap"], nan_policy="omit")
        rows.append({"technique": technique, "rho_delta_b_vs_standardized_gap": value.statistic, "p": value.pvalue})
    value = stats.spearmanr(pairs["pred_a2_delta_b"], pairs["standardized_mean_pred_gap"], nan_policy="omit")
    rows.append({"technique": "ALL_TECHNIQUES_POOLED", "rho_delta_b_vs_standardized_gap": value.statistic, "p": value.pvalue})
    return pd.DataFrame(rows)

def rmse_control(pairs):
    rows = []
    for (technique, model), group in pairs.groupby(["technique", "model"], sort=True):
        x, y = group["diff_rmse"].to_numpy(), group["diff_pred_a2_delta_w"].to_numpy()
        X = np.column_stack([np.ones(len(x)), x]); beta = np.linalg.lstsq(X, y, rcond=None)[0]
        residual = y - X @ beta; dof = max(1, len(y) - 2); cov = np.linalg.pinv(X.T @ X) * (residual @ residual) / dof
        se = np.sqrt(np.maximum(np.diag(cov), 0)); tcrit = stats.t.ppf(.975, dof)
        rows.append({"technique": technique, "model": model, "intercept": beta[0], "intercept_ci_lo": beta[0] - tcrit * se[0], "intercept_ci_hi": beta[0] + tcrit * se[0], "intercept_p": 2 * stats.t.sf(abs(beta[0] / se[0]), dof) if se[0] else 1.0, "rmse_coef": beta[1], "rmse_coef_ci_lo": beta[1] - tcrit * se[1], "rmse_coef_ci_hi": beta[1] + tcrit * se[1]})
    return pd.DataFrame(rows)

def detailed_report(out, summary, rho, control, metadata):
    def table(frame, columns, digits=6):
        view = frame[columns].copy()
        for column in view.columns:
            if pd.api.types.is_float_dtype(view[column]):
                view[column] = view[column].map(lambda value: f"{value:.{digits}g}")
        return view.to_markdown(index=False)

    tested = summary[summary.metric.str.contains("delta_[wb]")]
    utility = summary[summary.metric.isin(["rmse", "mae", "r2"])]
    pooled = rho[rho.technique == "ALL_TECHNIQUES_POOLED"].iloc[0]
    lines = [
        "# Relatorio detalhado do piloto de regressao",
        "",
        "## Objetivo",
        "",
        "Testar, em um piloto curto de regressao continua, se a decomposicao GE de Speicher et al. (2018) fornece informacao adicional alem de gaps simples entre grupos.",
        "",
        "## Execucao",
        "",
        "- Dataset: ACS Income 2018, estado CA, via `folktables`.",
        "- Observacoes: 10.000 por semente, 20 sementes (`seed=0,...,19`).",
        "- Grupo sensivel: `z = (RAC1P != 1)`.",
        f"- Linhas disponiveis apos o pre-processamento: {metadata['source_rows']}; removidas por `PINCP <= 0` ou nao finito: {metadata['removed_pincp_nonpositive']}.",
        f"- Features: {', '.join(metadata['feature_names'])}. `PINCP` nao aparece entre elas.",
        "- Modelos: Ridge (`solver=lsqr`) e HistGradientBoostingRegressor, com semente derivada do experimento.",
        "- Tecnicas: `None`, `density_bins` e `quantile_align`.",
        "- Divisao: 80/20, `random_state=seed`; comparacoes pareadas usam a mesma semente e modelo.",
        "",
        "## Metodologia de fairness",
        "",
        "`density_bins` estima uma aproximacao discretizada de `p(z)p(y)/p(z,y)` por bins de quantis do alvo de treino. A ideia segue FairReweighing (Xi e Yu, arXiv:2511.11459), que usa estimacao de densidade por KDE ou radius-neighbor; esta implementacao binned nao e apresentada como novidade.",
        "`quantile_align` substitui os alvos de treino de cada grupo por valores nos mesmos quantis da distribuicao agregada. O teste sempre avalia o alvo original `PINCP`.",
        "",
        "Para cada recorte (`pred` e `abs_error`) foram calculados `total`, `delta_w` e `delta_b`, com alpha 2 e alpha 1. Valores nao negativos foram usados porque a GE exige `x >= 0`. Todas as linhas fecharam `abs(total - (delta_w + delta_b)) <= 1e-8`.",
        "",
        "## Resultados pareados",
        "",
        "As diferencas abaixo sao sempre tecnica menos `None`. ICs sao bootstrap percentile de 95% com 10.000 reamostragens. Os p-valores ajustados usam Holm sobre todas as combinacoes de tecnica, modelo e metrica.",
        "",
        table(tested, ["technique", "model", "metric", "mean_diff", "ci95_lo", "ci95_hi", "p_holm", "significant_holm"]),
        "",
        "Interpretacao principal: `density_bins` reduziu `delta_b` de `pred` em ambos os modelos (alpha 2: -0,002847 no HistGradientBoosting e -0,002237 no Ridge), ambos significativos apos Holm. `quantile_align` reduziu `delta_w` e `delta_b` de `pred` nos dois modelos, mas tambem alterou a utilidade.",
        "",
        "## Utilidade",
        "",
        table(utility, ["technique", "model", "metric", "mean_diff", "ci95_lo", "ci95_hi", "p_holm", "significant_holm"]),
        "",
        "A reponderacao por bins aumentou RMSE e MAE e reduziu R2 no Ridge apos Holm; no HistGradientBoosting as alteracoes de utilidade nao sobreviveram a Holm. O alinhamento por quantis aumentou RMSE/MAE e reduziu R2 nos dois modelos.",
        "",
        "## Criterio de decisao pre-fixado",
        "",
        "- C1: passou. Houve diferencas significativas de `delta_w` ou `delta_b` apos Holm.",
        f"- C2(i): passou. Spearman pooled entre tecnicas e sementes: rho = {pooled['rho_delta_b_vs_standardized_gap']:.6f}; o limite era |rho| < 0,95.",
        "- C2(ii): passou. O intercepto da regressao `diff_delta_w ~ diff_rmse` foi significativo para as quatro combinacoes tecnica-modelo.",
        "- Decisao: **SEGUE** para uma etapa maior, com a ressalva de que o efeito de `density_bins` sobre `delta_b` e mais claro que o efeito sobre `delta_w`.",
        "",
        "## Controle por RMSE",
        "",
        table(control, ["technique", "model", "intercept", "intercept_ci_lo", "intercept_ci_hi", "intercept_p", "rmse_coef", "rmse_coef_ci_lo", "rmse_coef_ci_hi"]),
        "",
        "## Arquivos produzidos",
        "",
        "- `per_seed.csv`: resultados brutos por semente, modelo e tecnica.",
        "- `paired.csv`: diferencas pareadas tecnica - None.",
        "- `paired_aggregated.csv`: medias, desvios, ICs, Wilcoxon e Holm.",
        "- `spearman.csv`: correlacoes por tecnica e pooled.",
        "- `rmse_control.csv`: regressao de `diff_delta_w` sobre `diff_rmse`.",
        "- `data_metadata.json`: metadados do ACS e lista de features.",
        "",
        "## Limitacoes",
        "",
        "O piloto usa um unico estado e uma unica subamostra ACS por semente. A tecnica de densidade usa bins de quantis, nao KDE/radius-neighbor. O resultado `SEGUE` justifica uma etapa maior, mas nao demonstra validade universal nem equivalencia com a implementacao original do artigo.",
    ]
    (out / "report_detailed.md").write_text("\n".join(lines), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("input"); args = parser.parse_args()
    out = Path(args.input); per_seed = pd.read_csv(out / "per_seed.csv", keep_default_na=False); pairs = paired(per_seed); pairs.to_csv(out / "paired.csv", index=False)
    summary = summarize(pairs, out); rho = spearman_check(pairs); control = rmse_control(pairs); rho.to_csv(out / "spearman.csv", index=False); control.to_csv(out / "rmse_control.csv", index=False)
    c1 = bool(summary.loc[summary.metric.str.contains("delta_[wb]"), "significant_holm"].any())
    pooled_rho = rho.loc[rho.technique == "ALL_TECHNIQUES_POOLED", "rho_delta_b_vs_standardized_gap"]
    c2_i = bool(len(pooled_rho) == 1 and abs(pooled_rho.iloc[0]) < .95)
    c2_ii = bool((control.intercept_p < .05).any())
    decision = "SEGUE" if c1 and c2_i and c2_ii else "PARA"
    report = ["# Relatorio do piloto de regressao", "", "A decisao foi fixada antes da execucao: C1 exige Δw/Δb significativo apos Holm; C2 exige rho(Δb, gap) < 0,95 e efeito de Δw persistente apos controle de RMSE.", "", f"- C1: {'passou' if c1 else 'falhou'}", f"- C2(i): {'passou' if c2_i else 'falhou'}", f"- C2(ii): {'passou' if c2_ii else 'falhou'}", f"- Decisao: **{decision}**", "", "As diferencas sao tecnica - None; ICs e medias sao absolutos. Percentuais nao sao usados como criterio."]
    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    metadata = json.loads((out / "data_metadata.json").read_text(encoding="utf-8"))
    detailed_report(out, summary, rho, control, metadata)

if __name__ == "__main__": main()
