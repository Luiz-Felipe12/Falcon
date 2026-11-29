"""analisar_plausibilidade.py
------------------------------
Checa se o Δb (between-group GE, benefit de Speicher, alpha=2) calculado por
analyze_decomposition.py é plausível, comparando-o com as métricas de fairness
tradicionais para as mesmas combinações (dataset, modelo, técnica).

Entradas (só leitura, nada é re-executado):
  output/baseline_static_<ts>.csv             métrica do PreprocMAB (fairness_score
                                              = 1 - gap DP, via utils.fairness_metrics,
                                              no X_test, mesmo run)
  output/baseline_static_individual_<ts>.csv  predições por indivíduo (mesmo run)
  output/decomposition_benefit_a2_<ts>.csv    Δw/Δb já calculados

Passos:
  1. Valida que o z por indivíduo é o mesmo usado pelo PreprocMAB: o gap DP
     recalculado a partir do CSV por indivíduo deve bater com 1 - fairness_score.
  2. Recalcula, a partir das predições, métricas extras (TPR/FPR gap, DI) e a
     quantidade que Δb mede de fato: a diferença entre grupos do benefício médio
     m_g = 1 + P(ŷ=1|g) - P(y=1|g). Para dois grupos, Δb tem forma fechada
         Δb = π0 π1 (m1 - m0)^2 / (2 μ^2),   π_g = n_g / n
     (conferida contra o Δb do CSV de decomposição).
  3. Tabela lado a lado + razão Δb/gap_DP^2 + correlações de Spearman entre
     rankings (por dataset/modelo, ao longo das técnicas).

Uso:
    python analisar_plausibilidade.py [--ts 20260930_091659] [--datasets income,employment]
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

script_dir = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(script_dir, 'output')
KEYS = ['dataset_name', 'ml_method', 'tecnica']


def _read(path):
    # keep_default_na=False: a técnica "None" não pode virar NaN.
    return pd.read_csv(path, keep_default_na=False)


def _latest_ts():
    files = sorted(glob.glob(os.path.join(out_dir, 'baseline_static_individual_*.csv')))
    if not files:
        raise SystemExit("Nenhum baseline_static_individual_*.csv em output/.")
    return os.path.basename(files[-1]).replace('baseline_static_individual_', '').replace('.csv', '')


def group_metrics(g):
    """Métricas por (dataset, modelo, técnica) a partir das predições individuais."""
    z, y, yh = g['z'].to_numpy(), g['y_verdadeiro'].to_numpy(), g['y_predito'].to_numpy()
    n = len(z)
    r = {'n': n}
    stats = {}
    for zv in (0, 1):
        m = z == zv
        stats[zv] = dict(
            n=int(m.sum()),
            base_rate=float(y[m].mean()),                       # P(y=1|z)
            ppr=float(yh[m].mean()),                             # P(ŷ=1|z)
            tpr=float(yh[m & (y == 1)].mean()) if (m & (y == 1)).any() else np.nan,
            fpr=float(yh[m & (y == 0)].mean()) if (m & (y == 0)).any() else np.nan,
        )
        stats[zv]['mean_benefit'] = 1.0 + stats[zv]['ppr'] - stats[zv]['base_rate']
        for k, v in stats[zv].items():
            r[f'{k}_z{zv}'] = v

    s0, s1 = stats[0], stats[1]
    r['dp_gap_recalc'] = abs(s1['ppr'] - s0['ppr'])
    r['base_rate_gap'] = abs(s1['base_rate'] - s0['base_rate'])
    r['tpr_gap'] = abs(s1['tpr'] - s0['tpr'])                  # equal opportunity
    r['fpr_gap'] = abs(s1['fpr'] - s0['fpr'])
    r['eq_odds_max'] = max(r['tpr_gap'], r['fpr_gap'])
    lo, hi = sorted([s0['ppr'], s1['ppr']])
    r['disparate_impact'] = lo / hi if hi > 0 else np.nan     # min/max
    r['benefit_gap'] = s1['mean_benefit'] - s0['mean_benefit']  # o que Δb enxerga

    b = yh - y + 1.0
    mu = b.mean()
    p0, p1 = s0['n'] / n, s1['n'] / n
    r['delta_b_closed_form'] = p0 * p1 * r['benefit_gap'] ** 2 / (2 * mu ** 2)
    return pd.Series(r)


def spearman(a, b):
    return pd.Series(a).rank().corr(pd.Series(b).rank())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ts', default=None, help='timestamp dos CSVs (default: o mais recente)')
    ap.add_argument('--datasets', default='income,employment',
                    help='datasets a incluir (COMPAS excluído por padrão: vazamento de rótulo)')
    args = ap.parse_args()
    ts = args.ts or _latest_ts()
    datasets = [d.strip() for d in args.datasets.split(',') if d.strip()]

    agg = _read(os.path.join(out_dir, f'baseline_static_{ts}.csv')).rename(columns={'metodo_preproc': 'tecnica'})
    ind = _read(os.path.join(out_dir, f'baseline_static_individual_{ts}.csv'))
    dec = _read(os.path.join(out_dir, f'decomposition_benefit_a2_{ts}.csv'))
    agg, ind, dec = (d[d['dataset_name'].isin(datasets)] for d in (agg, ind, dec))

    met = ind.groupby(KEYS, sort=False).apply(group_metrics, include_groups=False).reset_index()
    t = (agg[KEYS + ['fairness_score', 'test_acc']]
         .merge(met, on=KEYS, how='inner', validate='1:1')
         .merge(dec[KEYS + ['delta_w', 'delta_b', 'total']], on=KEYS, how='inner', validate='1:1'))
    t['dp_gap_preprocmab'] = 1.0 - t['fairness_score']
    t['delta_b_share_pct'] = 100 * t['delta_b'] / t['total']
    t['ratio_db_over_dp2'] = t['delta_b'] / t['dp_gap_preprocmab'] ** 2
    t['ratio_db_over_benefitgap2'] = t['delta_b'] / t['benefit_gap'] ** 2

    print("=" * 100)
    print(f"PLAUSIBILIDADE DE Δb  —  run {ts}  —  datasets: {', '.join(datasets)}")
    print("=" * 100)

    # ── 1. Mesmo z? ────────────────────────────────────────────────────────
    err_dp = (t['dp_gap_recalc'] - t['dp_gap_preprocmab']).abs().max()
    err_db = (t['delta_b_closed_form'] - t['delta_b']).abs().max()
    print(f"\n[1] Gap DP recalculado do CSV por indivíduo vs 1 - fairness_score do PreprocMAB:"
          f" max |diff| = {err_dp:.2e}  (arredondamento do CSV agregado: 1e-6)")
    print(f"    Δb forma fechada π0π1(m1-m0)²/(2μ²) vs Δb do CSV de decomposição:"
          f" max |diff| = {err_db:.2e}")
    print("    Tamanhos por grupo no teste:")
    print(t.groupby('dataset_name')[['n', 'n_z0', 'n_z1']].first().to_string())

    # ── 2. Tabela lado a lado ─────────────────────────────────────────────
    cols = ['dataset_name', 'ml_method', 'tecnica', 'dp_gap_preprocmab', 'tpr_gap', 'fpr_gap',
            'disparate_impact', 'benefit_gap', 'delta_b', 'delta_b_share_pct',
            'ratio_db_over_dp2', 'ratio_db_over_benefitgap2']
    fmt = {c: '{:.4f}'.format for c in ['dp_gap_preprocmab', 'tpr_gap', 'fpr_gap', 'disparate_impact']}
    fmt.update({'benefit_gap': '{:+.4f}'.format, 'delta_b': '{:.2e}'.format,
                'delta_b_share_pct': '{:.3f}'.format, 'ratio_db_over_dp2': '{:.3f}'.format,
                'ratio_db_over_benefitgap2': '{:.4f}'.format})
    t = t.sort_values(['dataset_name', 'ml_method', 'dp_gap_preprocmab'], ascending=[True, True, False])
    print("\n[2] Lado a lado (ordenado por gap DP decrescente dentro de cada dataset/modelo):")
    print(t[cols].to_string(index=False, formatters=fmt))

    print("\n    Taxas-base e taxas de predição positiva por grupo (técnica None):")
    base = t[t['tecnica'] == 'None']
    print(base[['dataset_name', 'ml_method', 'base_rate_z0', 'base_rate_z1', 'ppr_z0', 'ppr_z1',
                'mean_benefit_z0', 'mean_benefit_z1']].to_string(index=False, float_format='{:.4f}'.format))

    # ── 3. Rankings ───────────────────────────────────────────────────────
    rows = []
    for (ds, mm), g in t.groupby(['dataset_name', 'ml_method']):
        rows.append({
            'dataset_name': ds, 'ml_method': mm, 'n_tecnicas': len(g),
            'rho(Δb, DP gap)': spearman(g['delta_b'], g['dp_gap_preprocmab']),
            'rho(Δb, TPR gap)': spearman(g['delta_b'], g['tpr_gap']),
            'rho(Δb, FPR gap)': spearman(g['delta_b'], g['fpr_gap']),
            'rho(Δb, |benefit gap|)': spearman(g['delta_b'], g['benefit_gap'].abs()),
            'top_DP': g.loc[g['dp_gap_preprocmab'].idxmax(), 'tecnica'],
            'top_Δb': g.loc[g['delta_b'].idxmax(), 'tecnica'],
        })
    corr = pd.DataFrame(rows)
    pooled = {
        'dataset_name': 'TODOS', 'ml_method': '-', 'n_tecnicas': len(t),
        'rho(Δb, DP gap)': spearman(t['delta_b'], t['dp_gap_preprocmab']),
        'rho(Δb, TPR gap)': spearman(t['delta_b'], t['tpr_gap']),
        'rho(Δb, FPR gap)': spearman(t['delta_b'], t['fpr_gap']),
        'rho(Δb, |benefit gap|)': spearman(t['delta_b'], t['benefit_gap'].abs()),
        'top_DP': '-', 'top_Δb': '-',
    }
    corr = pd.concat([corr, pd.DataFrame([pooled])], ignore_index=True)
    print("\n[3] Correlação de Spearman entre rankings das técnicas (por dataset/modelo):")
    print(corr.to_string(index=False, float_format='{:+.3f}'.format))

    out_table = os.path.join(out_dir, f'plausibilidade_{ts}.csv')
    out_corr = os.path.join(out_dir, f'plausibilidade_correlacoes_{ts}.csv')
    t.to_csv(out_table, index=False)
    corr.to_csv(out_corr, index=False)
    print(f"\n[OUTPUT]\n  {out_table}\n  {out_corr}")


if __name__ == '__main__':
    main()
