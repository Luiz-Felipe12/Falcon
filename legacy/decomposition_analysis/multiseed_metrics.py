"""multiseed_metrics.py
---------------------
Métricas por (semente, dataset, modelo, técnica) a partir de y, ŷ e grupos.
Compartilhado por baseline_multiseed.py (Fase 1, 2 grupos) e
analyze_multiseed.py (Fase 2, grupos interseccionais). Só depende de NumPy e
do módulo inequality_decomposition (Speicher et al., 2018).

Benefício: b_i = ŷ_i - y_i + 1. Para o grupo g, m_g = mean(b | g)
= 1 + P(ŷ=1|g) - P(y=1|g).
"""

import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'inequality_decomposition'))
from inequality_decomposition import decompose_inequality  # noqa: E402

CHECK_TOL = 1e-8


def benefit(y_true, y_pred):
    return (np.asarray(y_pred) - np.asarray(y_true) + 1).astype(float)


def decomposition_row(y_true, y_pred, groups, alpha=2.0):
    """Δw, Δb, total e estatísticas por grupo, para qualquer número de grupos.

    Colunas por grupo usam o sufixo _g<rótulo>. Levanta AssertionError se
    |total - (Δw + Δb)| > CHECK_TOL.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    groups = np.asarray(groups)
    b = benefit(y_true, y_pred)
    d = decompose_inequality(b, groups, alpha=alpha)
    err = abs(d['total'] - d['check'])
    assert err <= CHECK_TOL, f"decomposição não fecha: |F - (Δw+Δb)| = {err:.3e}"

    row = {
        'delta_w': d['within'], 'delta_b': d['between'], 'total': d['total'],
        'check_abs_err': err, 'acc': float(np.mean(y_true == y_pred)), 'n': len(b),
    }
    means = {}
    for g in np.unique(groups):
        m = groups == g
        pos, neg = m & (y_true == 1), m & (y_true == 0)
        means[g] = float(b[m].mean())
        row.update({
            f'n_g{g}': int(m.sum()),
            f'm_g{g}': means[g],
            f'base_rate_g{g}': float(y_true[m].mean()),
            f'ppr_g{g}': float(y_pred[m].mean()),
            f'tpr_g{g}': float(y_pred[pos].mean()) if pos.any() else np.nan,
            f'fpr_g{g}': float(y_pred[neg].mean()) if neg.any() else np.nan,
            f'acc_g{g}': float(np.mean(y_true[m] == y_pred[m])),
        })
    vals = np.array(list(means.values()))
    row['max_pairwise_benefit_gap'] = float(vals.max() - vals.min())
    return row


def binary_gaps(row):
    """Gaps com sinal (grupo 1 - grupo 0) para o caso de 2 grupos {0, 1}."""
    return {
        'benefit_gap': row['m_g1'] - row['m_g0'],
        'dp_gap': row['ppr_g1'] - row['ppr_g0'],
        'tpr_gap': row['tpr_g1'] - row['tpr_g0'],
        'fpr_gap': row['fpr_g1'] - row['fpr_g0'],
    }
