"""Generate reproducible LaTeX tables and numeric commands."""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

BOOTSTRAP_SEED = 20261024
VARIANT_MACRO_NAMES = {
    "V0": "VZero",
    "V1": "VOne",
    "V2": "VTwo",
    "V3a": "VThreeA",
    "V5": "VFive",
    "V6b": "VSixB",
    "V7b": "VSevenB",
}


def _decimal(value, digits=2):
    formatted = f"{float(value):.{digits}f}".replace(".", ",")
    return "\\ensuremath{-}" + formatted[1:] if formatted.startswith("-") else formatted


def _ci(low, high):
    return f"[{_decimal(low)}; {_decimal(high)}]"


def _p_value(value):
    if float(value) < 0.001:
        return "<0,001"
    return _decimal(value, 3)


def _latex_number(value, digits=2):
    return "{" + _decimal(value, digits) + "}"


def _name(value):
    return re.sub(r"[^A-Za-z0-9]", "", str(value))


def _macro(lines, name, value, digits=2):
    if any(character.isdigit() for character in name):
        raise ValueError(f"Macro LaTeX não pode conter dígitos: {name}")
    lines.append(f"\\newcommand{{\\{name}}}{_latex_number(value, digits)}")


def _macro_text(lines, name, value):
    if any(character.isdigit() for character in name):
        raise ValueError(f"Macro LaTeX não pode conter dígitos: {name}")
    lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")


def _table(lines, caption, label, columns, rows):
    lines.extend([
        "\\begin{table}[ht]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{" + "l" * len(columns) + "}",
        "\\toprule",
        " & ".join(columns) + r" \\",
        "\\midrule",
    ])
    lines.extend(rows)
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])


def _ratio_bootstrap(ratio_frame, n=10000):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    values = ratio_frame[["G_v0", "static_gain_pp"]].to_numpy(dtype=float)
    sample_indices = rng.integers(0, len(values), size=(n, len(values)))
    samples = values[sample_indices]
    ratios = samples[:, :, 0].mean(axis=1) / samples[:, :, 1].mean(axis=1)
    differences = (samples[:, :, 0] - samples[:, :, 1]).mean(axis=1)
    ratio_ci = np.percentile(ratios, [2.5, 97.5])
    difference_ci = np.percentile(differences, [2.5, 97.5])
    return (*ratio_ci, *difference_ci)


def write_latex(frame, output, raw=None, comparisons=None):
    required = {"model", "variant", "G", "G_final", "acc_vs_none", "top2_fraction"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Colunas ausentes: {', '.join(sorted(missing))}")
    if raw is None or comparisons is None:
        raise ValueError("raw e comparisons são necessários para gerar as tabelas completas")
    if len(comparisons) != 12:
        raise ValueError(f"Esperadas 12 comparações (2 modelos x 6 variantes), obtidas {len(comparisons)}")

    raw_seed_model = raw.groupby(["seed", "model"], as_index=False).agg(
        baseline_dp_gap_pp=("baseline_dp_gap_pp", "first"),
        static_gain_pp=("static_best_test_gain_pp", "first"),
    )
    if raw_seed_model.duplicated(["seed", "model"]).any():
        raise ValueError("Baseline estático duplicado por semente/modelo")
    variant = frame.groupby(["model", "variant"], as_index=False).agg(
        G=("G", "mean"),
        G_final=("G_final", "mean"),
        acc_vs_none=("acc_vs_none", "mean"),
        top2_fraction=("top2_fraction", "mean"),
    )
    ratio_base = frame[frame.variant == "V0"][["seed", "model", "G"]].rename(
        columns={"G": "G_v0"}
    )
    ratio = ratio_base.merge(raw_seed_model, on=["seed", "model"], validate="one_to_one")
    ratio["paired_diff_pp"] = ratio["G_v0"] - ratio["static_gain_pp"]

    def summarize_ratio(data):
        summaries = []
        for model, group in data.groupby("model"):
            ratio_ci_low, ratio_ci_high, diff_ci_low, diff_ci_high = _ratio_bootstrap(group)
            g_v0_mean = group["G_v0"].mean()
            static_mean = group["static_gain_pp"].mean()
            summaries.append({
                "model": model,
                "n": len(group),
                "g_v0_mean": g_v0_mean,
                "static_gain_pp": static_mean,
                "ratio_mean": g_v0_mean / static_mean,
                "ratio_ci_low": ratio_ci_low,
                "ratio_ci_high": ratio_ci_high,
                "paired_diff_mean": group["paired_diff_pp"].mean(),
                "paired_diff_ci_low": diff_ci_low,
                "paired_diff_ci_high": diff_ci_high,
            })
        return pd.DataFrame(summaries)

    ratio_summary = summarize_ratio(ratio)
    ratio_filtered = ratio[ratio.static_gain_pp >= 2.0].copy()
    ratio_filtered_summary = summarize_ratio(ratio_filtered)
    last_iteration = int(raw["iteration"].max())
    recent = raw[raw["iteration"] >= max(1, last_iteration - 49)]
    technique_counts = recent.groupby(
        ["seed", "model", "variant", "technique"]
    ).size().rename("pulls").reset_index()
    pull_groups = recent[["seed", "model", "variant"]].drop_duplicates().assign(_cross=1)
    technique_names = pd.DataFrame(
        {"technique": sorted(raw["technique"].astype(str).unique()), "_cross": 1}
    )
    technique_counts = pull_groups.merge(technique_names, on="_cross").drop(
        columns="_cross"
    ).merge(
        technique_counts,
        on=["seed", "model", "variant", "technique"],
        how="left",
        validate="one_to_one",
    )
    technique_counts["pulls"] = technique_counts["pulls"].fillna(0)
    technique_counts["fraction"] = technique_counts["pulls"] / technique_counts.groupby(
        ["seed", "model", "variant"]
    ).pulls.transform("sum")
    technique_fractions = technique_counts.groupby(
        ["model", "variant", "technique"], as_index=False
    ).fraction.mean()
    baseline = raw_seed_model.groupby("model").agg(
        baseline_gap_pp=("baseline_dp_gap_pp", "mean"),
        static_gain_pp=("static_gain_pp", "mean"),
    ).reset_index()
    baseline["eliminated_fraction"] = (
        baseline["static_gain_pp"] / baseline["baseline_gap_pp"]
    )

    lines = [
        "% Generated by reward_ablation_round2.generate_latex; do not edit.",
        f"% Bootstrap seed: {BOOTSTRAP_SEED}.",
        "\\providecommand{\\roundTwoN}{%d}" % len(frame),
    ]
    for _, row in variant.iterrows():
        variant_name = VARIANT_MACRO_NAMES.get(str(row.variant))
        if variant_name is None:
            raise ValueError(f"Variante sem nome de macro LaTeX: {row.variant}")
        key = f"\\roundTwoG{_name(row.model)}{variant_name}"
        _macro(lines, key[1:], row.G)
        _macro(lines, f"roundTwoGFinal{_name(row.model)}{variant_name}", row.G_final)
        _macro(lines, f"roundTwoDeltaAcc{_name(row.model)}{variant_name}", 100 * row.acc_vs_none)
        _macro(lines, f"roundTwoTopTwo{_name(row.model)}{variant_name}", row.top2_fraction)
    for _, row in comparisons.iterrows():
        variant_name = VARIANT_MACRO_NAMES.get(str(row.variant))
        if variant_name is None:
            raise ValueError(f"Variante sem nome de macro LaTeX: {row.variant}")
        prefix = f"roundTwoDiff{_name(row.model)}{variant_name}"
        _macro(lines, prefix, row.mean_diff_pp)
        _macro(lines, prefix + "CILow", row.ci95_low_pp)
        _macro(lines, prefix + "CIHigh", row.ci95_high_pp)
        _macro_text(
            lines,
            prefix + "Holm",
            "<0,001" if row.p_holm < 0.001 else _decimal(row.p_holm, 3),
        )
        _macro(lines, prefix + "VZeroWins", row.n_worse, 0)
        _macro(lines, prefix + "VZeroTies", row.n_tie, 0)
        _macro(lines, prefix + "VZeroLosses", row.n_better, 0)
    for _, row in baseline.iterrows():
        prefix = f"roundTwo{_name(row.model)}"
        _macro(lines, prefix + "BaselineDPGap", row.baseline_gap_pp)
        _macro(lines, prefix + "StaticEliminatedFraction", row.eliminated_fraction)
    for _, row in ratio_summary.iterrows():
        prefix = f"roundTwoRatio{_name(row.model)}"
        _macro(lines, prefix + "N", row.n, 0)
        _macro(lines, prefix + "Mean", row.ratio_mean)
        _macro(lines, prefix + "CILow", row.ratio_ci_low)
        _macro(lines, prefix + "CIHigh", row.ratio_ci_high)
        _macro(lines, prefix + "PairedDiff", row.paired_diff_mean)
        _macro(lines, prefix + "PairedDiffCILow", row.paired_diff_ci_low)
        _macro(lines, prefix + "PairedDiffCIHigh", row.paired_diff_ci_high)
    for _, row in ratio_filtered_summary.iterrows():
        prefix = f"roundTwoRatioFiltered{_name(row.model)}"
        _macro(lines, prefix + "N", row.n, 0)
        _macro(lines, prefix + "Mean", row.ratio_mean)
        _macro(lines, prefix + "CILow", row.ratio_ci_low)
        _macro(lines, prefix + "CIHigh", row.ratio_ci_high)

    rows = [
        f"{r.model} & {r.variant} & {_decimal(r.G)} & {_decimal(100 * r.acc_vs_none)} \\\\"
        for _, r in variant.sort_values(["model", "variant"]).iterrows()
    ]
    _table(lines, "Ganho médio de fairness por modelo e variante.",
           "tab:round2-gain", ["Modelo", "Variante", "$G$ (p.p.)", "$\\Delta$acc (p.p.)"], rows)

    rows = [
        f"{r.model} & {r.variant} & {_decimal(r.mean_diff_pp)} & "
        f"{_ci(r.ci95_low_pp, r.ci95_high_pp)} & "
        f"{_p_value(r.p_holm)} & {int(r.n_worse)} & {int(r.n_tie)} & {int(r.n_better)} \\\\"
        for _, r in comparisons.sort_values(["model", "variant"]).iterrows()
    ]
    _table(lines, "Diferenças em relação a V0; IC 95\\% por bootstrap e p ajustado por Holm.",
           "tab:round2-differences",
           ["Modelo", "Variante", "$\\Delta G$ (p.p.)", "IC 95\\%", "$p_{Holm}$",
            "V0 vence", "Empata", "V0 perde"], rows)

    rows = [
        f"{r.model} & {_decimal(r.baseline_gap_pp)} & {_decimal(r.static_gain_pp)} & "
        f"{_decimal(100 * r.eliminated_fraction)}\\% \\\\"
        for _, r in baseline.sort_values("model").iterrows()
    ]
    _table(lines, "Gap de DP sem mitigação e parcela eliminada pela melhor técnica estática.",
           "tab:round2-baseline-dp",
           ["Modelo", "Gap DP None (p.p.)", "Ganho estático (p.p.)", "Parcela eliminada"], rows)

    rows = [
        f"{r.model} & {int(r.n)} & {_decimal(r.g_v0_mean)} & {_decimal(r.static_gain_pp)} & "
        f"{_decimal(r.ratio_mean)} & {_ci(r.ratio_ci_low, r.ratio_ci_high)} & "
        f"{_decimal(r.paired_diff_mean)} & "
        f"{_ci(r.paired_diff_ci_low, r.paired_diff_ci_high)} \\\\"
        for _, r in ratio_summary.sort_values("model").iterrows()
    ]
    _table(lines, "Razão entre as médias usando as 20 sementes e diferença pareada; IC 95\\% por bootstrap.",
           "tab:round2-ratio",
           ["Modelo", "$n$", "$\\overline{G}_{V0}$", "$\\overline{G}_{static}$",
            "Razão", "IC 95\\% razão", "$\\overline{G_{V0}-G_{static}}$",
            "IC 95\\% diferença"], rows)

    rows = [
        f"{r.model} & {int(r.n)} & {_decimal(r.ratio_mean)} & "
        f"{_ci(r.ratio_ci_low, r.ratio_ci_high)} \\\\"
        for _, r in ratio_filtered_summary.sort_values("model").iterrows()
    ]
    _table(lines, "Análise auxiliar filtrada: ganho estático por semente $\\geq 2$ p.p. "
                  "(pode sofrer viés de seleção; não é a análise principal).",
           "tab:round2-ratio-filtered",
           ["Modelo", "$n$", "Razão", "IC 95\\%"], rows)

    rows = [
        f"{r.model} & {r.variant} & {_decimal(r.G)} & {_decimal(100 * r.acc_vs_none)} & "
        f"{_decimal(100 * r.top2_fraction)}\\% \\\\"
        for _, r in variant.sort_values(["model", "variant"]).iterrows()
    ]
    _table(lines, "Análise de variantes: ganho, acurácia e fração top-2.",
           "tab:round2-variants",
           ["Modelo", "Variante", "$G$ (p.p.)", "$\\Delta$acc (p.p.)", "Top-2"], rows)
    rows = [
        f"{r.model} & {r.variant} & {r.technique} & {_decimal(100 * r.fraction)}\\% \\\\"
        for _, r in technique_fractions.sort_values(
            ["model", "variant", "technique"]
        ).iterrows()
    ]
    _table(lines, "Frequência média de escolha de cada técnica nas últimas 50 iterações.",
           "tab:round2-technique-pulls-last-fifty",
           ["Modelo", "Variante", "Técnica", "Fração"], rows)
    Path(output).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path")
    parser.add_argument("--comparisons", required=True)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    write_latex(
        pd.read_csv(args.input_path),
        args.output,
        raw=pd.read_csv(args.raw),
        comparisons=pd.read_csv(args.comparisons),
    )


if __name__ == "__main__":
    main()
