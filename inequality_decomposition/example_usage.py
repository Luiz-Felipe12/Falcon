"""Example: within- vs between-group inequality of prediction errors.

Synthetic setup with two sensitive groups where the model is noisier for the
minority group. Shows how the choice of the per-individual quantity x is left
to the caller, and how sample weights (e.g. from reweighing) can be passed.

Run:  python example_usage.py
"""

import numpy as np

from inequality_decomposition import decompose_inequality


def report(title, x, groups, alpha=2.0, weights=None):
    d = decompose_inequality(x, groups, alpha=alpha, weights=weights)
    print(f"\n{title}  (alpha={alpha})")
    print(f"  total   F(x)      = {d['total']:.6f}")
    print(f"  within  Delta_w   = {d['within']:.6f}  ({d['within'] / d['total']:.1%})")
    print(f"  between Delta_b   = {d['between']:.6f}  ({d['between'] / d['total']:.1%})")
    print(f"  check  Dw + Db    = {d['check']:.6f}  |diff| = {abs(d['total'] - d['check']):.2e}")


rng = np.random.default_rng(0)
n = 5000
group = (rng.random(n) < 0.3).astype(int)  # 1 = minority (30%)

# --- Regression: x = |y_true - y_pred| --------------------------------------
y_true = rng.normal(50, 10, n)
noise_sd = np.where(group == 1, 8.0, 4.0)  # model is worse on the minority
y_pred = y_true + rng.normal(0, noise_sd)
abs_err = np.abs(y_true - y_pred)
report("Regression, x = |y_true - y_pred|", abs_err, group)

# --- Classification: x = 1 - correct, and Speicher's benefit ----------------
yc_true = rng.integers(0, 2, n)
err_rate = np.where(group == 1, 0.30, 0.10)
flip = rng.random(n) < err_rate
yc_pred = np.where(flip, 1 - yc_true, yc_true)

loss01 = (yc_pred != yc_true).astype(float)
report("Classification, x = 1 - correct", loss01, group)

# Speicher et al. (2018) benefit, b_i in {0, 1, 2}. Here errors are symmetric
# (FP and FN equally likely), so both group means are ~1 and Delta_b ~ 0 even
# though the minority has 3x more errors: the benefit only captures group
# unfairness when errors are skewed towards FP or FN.
benefit = yc_pred - yc_true + 1.0
report("Classification, x = y_pred - y_true + 1 (Speicher benefit)", benefit, group)
report("Same, Theil index", benefit, group, alpha=1.0)

# --- Sample weights (e.g. produced by a reweighing pre-processor) ------------
weights = np.where(group == 1, 0.7 / 0.3, 1.0)
report("Speicher benefit, with sample weights", benefit, group, weights=weights)
