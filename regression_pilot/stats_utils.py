"""Small statistical helpers copied from the multiseed analysis workflow."""
import numpy as np
from scipy import stats

def bootstrap_ci(x, n_boot=10000, rng=None, level=0.95):
    x = np.asarray(x, dtype=float)
    if x.size == 0: return np.nan, np.nan
    rng = rng or np.random.default_rng(12345)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    tail = (1 - level) / 2
    return tuple(np.quantile(means, [tail, 1 - tail]))

def wilson_ci(k, n, z=1.959963984540054):
    if n == 0: return np.nan, np.nan
    p, den = k / n, 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return max(0.0, center - half), min(1.0, center + half)

def holm(pvals):
    p, order = np.asarray(pvals, dtype=float), np.argsort(pvals)
    adjusted, running = np.empty(len(p)), 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted

def wilcoxon_p(d):
    d = np.asarray(d, dtype=float)
    if np.allclose(d, 0): return 1.0
    return float(stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
