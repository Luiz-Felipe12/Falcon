import re

import pandas as pd

from reward_ablation_round2.generate_latex import write_latex
from reward_ablation_round2.variants import variant_names


def test_generated_macro_names_have_no_digits(tmp_path):
    models = ("lr", "xgb")
    variants = variant_names()
    frame = pd.DataFrame([
        {
            "seed": seed,
            "model": model,
            "variant": variant,
            "G": 0.5,
            "G_final": 0.6,
            "acc_vs_none": -0.01,
            "top2_fraction": 0.75,
        }
        for seed in range(2)
        for model in models
        for variant in variants
    ])
    raw = pd.DataFrame([
        {
            "seed": seed,
            "model": model,
            "baseline_dp_gap_pp": 20.0,
            "static_best_test_gain_pp": 2.5,
            "variant": variant,
            "iteration": 500,
            "technique": "None",
        }
        for seed in range(2)
        for model in models
        for variant in variants
        for iteration in range(451, 501)
    ])
    comparisons = pd.DataFrame([
        {
            "model": model,
            "variant": variant,
            "mean_diff_pp": 0.1,
            "ci95_low_pp": -0.1,
            "ci95_high_pp": 0.2,
            "p_holm": 0.0005,
            "n_worse": 1,
            "n_tie": 0,
            "n_better": 1,
        }
        for model in models
        for variant in variants[1:]
    ])
    output = tmp_path / "tables.tex"

    write_latex(frame, output, raw=raw, comparisons=comparisons)

    macro_names = re.findall(r"\\newcommand\{\\([^}]+)\}", output.read_text(encoding="utf-8"))
    assert macro_names
    assert all(not re.search(r"\d", name) for name in macro_names)
    assert r"\roundTwoGlrVZero" in output.read_text(encoding="utf-8")
    text = output.read_text(encoding="utf-8")
    assert "[\\ensuremath{-}0,10; 0,20]" in text
    assert "<0,001" in text
    assert "Empata" in text
    assert "V0 perde" in text
