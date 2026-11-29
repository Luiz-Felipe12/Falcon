"""analyze_multiseed.py
---------------------
Análise das execuções de baseline_multiseed.py.

Fase 1 (grupos binários z = RAC1P != 1, a partir de per_seed.csv)
  - diferenças PAREADAS técnica − None na mesma semente:
      diff_delta_b, diff_delta_w, diff_abs_benefit_gap (|gap_t| − |gap_None|),
      diff_abs_dp_gap (|DP_t| − |DP_None|)
  - média, desvio-padrão, IC 95% bootstrap percentil (10.000 reamostragens)
  - Wilcoxon pareado (bicaudal) + Holm sobre TODAS as comparações
    (técnicas × dataset × modelo × métricas); t pareado e Shapiro só como referência
  - frações (IC de Wilson) de: Δb↓, gangorra (Δb↓ e Δw↑) e supercorreção
    (sinal do gap de benefício ≠ sinal no None E |gap| aumentou)

Fase 2 (grupos interseccionais SEXO × (RAC1P==1), a partir de individual.csv.gz)
  - as técnicas continuam mitigando o z binário de raça; muda só a avaliação
  - Δb com 4 grupos, maior gap de benefício par a par, mesmas diferenças
    pareadas, e Spearman entre técnicas de Δb4 × maior gap (por semente)

Uso:
    python analyze_multiseed.py output/multiseed_20261008 [--phase 1|2|all] [--n-boot 10000]
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

from multiseed_metrics import decomposition_row

BASELINE = 'None'
CELL = ['dataset_name', 'ml_method', 'tecnica']
PAIR = ['seed', 'dataset_name', 'ml_method']
SEX_LABEL = {1: 'M', 2: 'F'}
RACE_LABEL = {0: 'branco', 1: 'nao_branco'}


# ==================== ESTATÍSTICA ====================

def bootstrap_ci(x, n_boot, rng, level=0.95):
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    a = (1 - level) / 2
    return np.quantile(means, a), np.quantile(means, 1 - a)


def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return max(0.0, c - h), min(1.0, c + h)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def wilcoxon_p(d):
    d = np.asarray(d, dtype=float)
    if np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(d, zero_method='wilcox', alternative='two-sided').pvalue)


# ==================== DIFERENÇAS PAREADAS ====================

def paired_diffs(per_seed, metrics):
    """Une cada técnica ao None da mesma (semente, dataset, modelo)."""
    base = per_seed[per_seed['tecnica'] == BASELINE]
    tech = per_seed[per_seed['tecnica'] != BASELINE]
    cols = sorted(set(sum((m['needs'] for m in metrics.values()), [])))
    m = tech.merge(base[PAIR + cols], on=PAIR, suffixes=('', '_base'), validate='m:1')
    for name, spec in metrics.items():
        m[name] = spec['fn'](m)
    return m


def aggregate(pairs, metrics, n_boot, seed=12345):
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in pairs.groupby(CELL, sort=True):
        for name, spec in metrics.items():
            d = g[name].to_numpy(dtype=float)
            lo, hi = bootstrap_ci(d, n_boot, rng)
            base_level = g[spec['base_level']].mean() if spec.get('base_level') else np.nan
            rows.append({
                **dict(zip(CELL, key)), 'metrica': name, 'n_seeds': len(d),
                'mean': d.mean(), 'sd': d.std(ddof=1), 'ci95_lo': lo, 'ci95_hi': hi,
                'pct_vs_base_mean': 100 * d.mean() / base_level if base_level else np.nan,
                'frac_neg': float(np.mean(d < 0)),
                'p_wilcoxon': wilcoxon_p(d),
                'p_ttest': float(stats.ttest_1samp(d, 0).pvalue) if d.std() > 0 else 1.0,
                'p_shapiro': float(stats.shapiro(d).pvalue) if len(d) >= 3 and d.std() > 0 else np.nan,
            })
    agg = pd.DataFrame(rows)
    agg['p_holm'] = holm(agg['p_wilcoxon'])
    agg['signif_holm_05'] = agg['p_holm'] < 0.05
    return agg


def frequency_table(pairs, flags):
    rows = []
    for key, g in pairs.groupby(CELL, sort=True):
        r = dict(zip(CELL, key))
        r['n_seeds'] = len(g)
        for name, fn in flags.items():
            k = int(fn(g).sum())
            lo, hi = wilson_ci(k, len(g))
            r.update({f'{name}_k': k, f'{name}_frac': k / len(g), f'{name}_lo': lo, f'{name}_hi': hi})
        rows.append(r)
    return pd.DataFrame(rows)


# ==================== FASE 1 ====================

PHASE1_METRICS = {
    'diff_delta_b': {'needs': ['delta_b'], 'base_level': 'delta_b_base',
                     'fn': lambda m: m['delta_b'] - m['delta_b_base']},
    'diff_delta_w': {'needs': ['delta_w'], 'base_level': 'delta_w_base',
                     'fn': lambda m: m['delta_w'] - m['delta_w_base']},
    'diff_abs_benefit_gap': {'needs': ['benefit_gap'], 'base_level': None,
                             'fn': lambda m: m['benefit_gap'].abs() - m['benefit_gap_base'].abs()},
    'diff_abs_dp_gap': {'needs': ['dp_gap'], 'base_level': None,
                        'fn': lambda m: m['dp_gap'].abs() - m['dp_gap_base'].abs()},
    'diff_acc': {'needs': ['acc'], 'base_level': None,
                 'fn': lambda m: m['acc'] - m['acc_base']},
}
HOLM_METRICS_1 = ['diff_delta_b', 'diff_delta_w', 'diff_abs_benefit_gap', 'diff_abs_dp_gap']

PHASE1_FLAGS = {
    'db_down': lambda g: g['diff_delta_b'] < 0,
    'gangorra': lambda g: (g['diff_delta_b'] < 0) & (g['diff_delta_w'] > 0),
    'supercorrecao': lambda g: (np.sign(g['benefit_gap']) != np.sign(g['benefit_gap_base']))
                               & (g['benefit_gap'].abs() > g['benefit_gap_base'].abs()),
}


def run_phase1(in_dir, n_boot):
    per_seed = pd.read_csv(os.path.join(in_dir, 'per_seed.csv'), keep_default_na=False)
    bad = per_seed['check_abs_err'].max()
    assert bad <= 1e-8, f"check Δw+Δb=total falhou: {bad:.2e}"
    pairs = paired_diffs(per_seed, PHASE1_METRICS)

    tested = aggregate(pairs, {k: PHASE1_METRICS[k] for k in HOLM_METRICS_1}, n_boot)
    context = aggregate(pairs, {'diff_acc': PHASE1_METRICS['diff_acc']}, n_boot)
    context[['p_holm', 'signif_holm_05']] = np.nan  # fora da família de Holm
    agg = pd.concat([tested, context], ignore_index=True)
    freq = frequency_table(pairs, PHASE1_FLAGS)

    base = per_seed[per_seed['tecnica'] == BASELINE]
    base_summary = base.groupby(['dataset_name', 'ml_method']).agg(
        n_seeds=('seed', 'size'), delta_b_mean=('delta_b', 'mean'), delta_b_sd=('delta_b', 'std'),
        delta_w_mean=('delta_w', 'mean'), benefit_gap_mean=('benefit_gap', 'mean'),
        frac_benefit_gap_neg=('benefit_gap', lambda s: float(np.mean(s < 0))),
        dp_gap_mean=('dp_gap', 'mean')).reset_index()

    pairs.to_csv(os.path.join(in_dir, 'phase1_paired.csv'), index=False)
    agg.to_csv(os.path.join(in_dir, 'phase1_aggregated.csv'), index=False)
    freq.to_csv(os.path.join(in_dir, 'phase1_frequencies.csv'), index=False)
    base_summary.to_csv(os.path.join(in_dir, 'phase1_baseline_none.csv'), index=False)
    return per_seed, agg, freq, base_summary


# ==================== FASE 2 ====================

def intersectional_groups(df):
    return (df['sex'].map(SEX_LABEL) + '_' + df['z'].map(RACE_LABEL)).to_numpy()


def build_phase2_per_seed(in_dir):
    ind = pd.read_csv(os.path.join(in_dir, 'individual.csv.gz'), keep_default_na=False)
    rows = []
    for key, g in ind.groupby(PAIR + ['tecnica'], sort=False):
        r = decomposition_row(g['y_verdadeiro'], g['y_predito'], intersectional_groups(g))
        rows.append({**dict(zip(PAIR + ['tecnica'], key)), **r})
    return pd.DataFrame(rows)


PHASE2_METRICS = {
    'diff_delta_b': PHASE1_METRICS['diff_delta_b'],
    'diff_delta_w': PHASE1_METRICS['diff_delta_w'],
    'diff_max_pairwise_gap': {'needs': ['max_pairwise_benefit_gap'], 'base_level': 'max_pairwise_benefit_gap_base',
                              'fn': lambda m: m['max_pairwise_benefit_gap'] - m['max_pairwise_benefit_gap_base']},
}
PHASE2_FLAGS = {k: PHASE1_FLAGS[k] for k in ('db_down', 'gangorra')}


def spearman(a, b):
    return pd.Series(a).rank().corr(pd.Series(b).rank())


def run_phase2(in_dir, n_boot):
    per_seed = build_phase2_per_seed(in_dir)
    pairs = paired_diffs(per_seed, PHASE2_METRICS)
    agg = aggregate(pairs, PHASE2_METRICS, n_boot)
    freq = frequency_table(pairs, PHASE2_FLAGS)

    # Spearman entre técnicas (7 pontos, incluindo None) de Δb4 vs maior gap, por semente
    rho = (per_seed.groupby(PAIR)
           .apply(lambda g: pd.Series({
               'rho_db_maxgap': spearman(g['delta_b'], g['max_pairwise_benefit_gap']),
               'top_db': g.loc[g['delta_b'].idxmax(), 'tecnica'],
               'top_maxgap': g.loc[g['max_pairwise_benefit_gap'].idxmax(), 'tecnica'],
           }), include_groups=False).reset_index())
    rho['same_top'] = rho['top_db'] == rho['top_maxgap']
    rho_summary = rho.groupby(['dataset_name', 'ml_method']).agg(
        n_seeds=('seed', 'size'), rho_mean=('rho_db_maxgap', 'mean'), rho_median=('rho_db_maxgap', 'median'),
        rho_min=('rho_db_maxgap', 'min'), frac_rho_ge_09=('rho_db_maxgap', lambda s: float(np.mean(s >= 0.9))),
        frac_same_top=('same_top', 'mean')).reset_index()
    # Correlação também nas diferenças pareadas (o que importa para "técnica X vs None")
    pooled = pairs.groupby(['dataset_name', 'ml_method']).apply(
        lambda g: pd.Series({'rho_diff_db_vs_diff_maxgap': spearman(g['diff_delta_b'], g['diff_max_pairwise_gap'])}),
        include_groups=False).reset_index()
    rho_summary = rho_summary.merge(pooled, on=['dataset_name', 'ml_method'])

    per_seed.to_csv(os.path.join(in_dir, 'phase2_per_seed.csv'), index=False)
    agg.to_csv(os.path.join(in_dir, 'phase2_aggregated.csv'), index=False)
    freq.to_csv(os.path.join(in_dir, 'phase2_frequencies.csv'), index=False)
    rho.to_csv(os.path.join(in_dir, 'phase2_spearman_per_seed.csv'), index=False)
    rho_summary.to_csv(os.path.join(in_dir, 'phase2_spearman_summary.csv'), index=False)
    return per_seed, agg, freq, rho_summary


# ==================== RELATÓRIO ====================

def md_table(df, fmt=None):
    fmt = fmt or {}
    cols = list(df.columns)
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '|'.join(['---'] * len(cols)) + '|']
    for _, r in df.iterrows():
        out.append('| ' + ' | '.join(fmt[c](r[c]) if c in fmt else str(r[c]) for c in cols) + ' |')
    return '\n'.join(out)


def _ci_cell(r, scale=1.0, spec='{:+.2e}'):
    return f"{spec.format(r['mean'] * scale)} [{spec.format(r['ci95_lo'] * scale)}, {spec.format(r['ci95_hi'] * scale)}]"


def diff_wide(agg, metrics):
    rows = []
    for key, g in agg.groupby(CELL, sort=True):
        r = dict(zip(CELL, key))
        for _, x in g.set_index('metrica').loc[[m for m in metrics if m in set(g['metrica'])]].iterrows():
            star = '' if pd.isna(x['signif_holm_05']) else (' **\\***' if x['signif_holm_05'] else '')
            r[x.name] = _ci_cell(x) + star
        rows.append(r)
    return pd.DataFrame(rows)


def freq_cell(r, name):
    return f"{r[f'{name}_k']}/{r['n_seeds']} [{r[f'{name}_lo']:.2f}, {r[f'{name}_hi']:.2f}]"


def write_report(in_dir, p1, p2):
    lines = ['# Decomposição Δw/Δb com múltiplas sementes', '',
             f'Fonte: `{in_dir}`. Benefício de Speicher b = ŷ − y + 1, GE α=2. '
             'Diferenças sempre PAREADAS (técnica − None na mesma semente). '
             'Células: média [IC 95% bootstrap percentil, 10.000 reamostragens]; '
             '**\\*** = significativo (Wilcoxon pareado bicaudal, Holm sobre todas as comparações da fase, α=0,05).', '']
    if p1 is not None:
        per_seed, agg, freq, base = p1
        n_tests = int(agg['p_holm'].notna().sum())
        lines += ['## Fase 1 — grupos binários (RAC1P ≠ 1)', '',
                  f'Sementes: {per_seed["seed"].nunique()} | testes na família de Holm: {n_tests} | '
                  f'max |F − (Δw+Δb)| = {per_seed["check_abs_err"].max():.1e}', '',
                  '### Baseline None (média entre sementes)', '',
                  md_table(base, {c: '{:.3e}'.format for c in ['delta_b_mean', 'delta_b_sd', 'delta_w_mean',
                                                               'benefit_gap_mean', 'dp_gap_mean']}
                           | {'frac_benefit_gap_neg': '{:.2f}'.format}), '',
                  '### Diferenças pareadas vs None', '',
                  md_table(diff_wide(agg, HOLM_METRICS_1 + ['diff_acc'])), '',
                  '### Frequências por semente [IC 95% Wilson]', '']
        f = freq.copy()
        for name in PHASE1_FLAGS:
            f[name] = f.apply(lambda r: freq_cell(r, name), axis=1)
        lines += [md_table(f[CELL + list(PHASE1_FLAGS)]), '']
    if p2 is not None:
        per_seed, agg, freq, rho = p2
        lines += ['## Fase 2 — grupos interseccionais SEXO × (RAC1P == 1)', '',
                  'As técnicas continuam mitigando o z binário de raça; os 4 grupos só entram na avaliação.', '',
                  '### Diferenças pareadas vs None', '',
                  md_table(diff_wide(agg, list(PHASE2_METRICS))), '',
                  '### Frequências [IC 95% Wilson]', '']
        f = freq.copy()
        for name in PHASE2_FLAGS:
            f[name] = f.apply(lambda r: freq_cell(r, name), axis=1)
        lines += [md_table(f[CELL + list(PHASE2_FLAGS)]), '',
                  '### Δb (4 grupos) × maior gap par a par — Spearman entre as 7 técnicas, por semente', '',
                  md_table(rho, {c: '{:+.3f}'.format for c in ['rho_mean', 'rho_median', 'rho_min',
                                                               'rho_diff_db_vs_diff_maxgap']}
                           | {'frac_rho_ge_09': '{:.2f}'.format, 'frac_same_top': '{:.2f}'.format}), '']
    path = os.path.join(in_dir, 'relatorio_multiseed.md')
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('in_dir')
    ap.add_argument('--phase', choices=['1', '2', 'all'], default='all')
    ap.add_argument('--n-boot', type=int, default=10000)
    args = ap.parse_args()

    p1 = run_phase1(args.in_dir, args.n_boot) if args.phase in ('1', 'all') else None
    p2 = run_phase2(args.in_dir, args.n_boot) if args.phase in ('2', 'all') else None
    path = write_report(args.in_dir, p1, p2)
    print(open(path, encoding='utf-8').read())
    print(f"\n[OUTPUT] {path} (+ phase*_*.csv em {args.in_dir})")


if __name__ == '__main__':
    main()
