"""analyze_decomposition.py
--------------------------
Decomposição aditiva da desigualdade das perdas individuais (Speicher et al.,
2018) para cada (dataset, modelo, técnica de pré-processamento fixa):

    F(x) = Δw (dentro dos grupos sensíveis) + Δb (entre grupos)

Entrada: CSV por indivíduo gerado por baseline_static_individual.py, com
colunas dataset_name, ml_method, tecnica, z, y_verdadeiro, y_predito.

Saída: tabela com Δw, Δb, checagem e variação de cada técnica em relação ao
baseline 'None' no mesmo dataset/modelo. As linhas em que Δb CAIU e Δw SUBIU
(a técnica pode estar "empurrando" a injustiça de entre-grupos para dentro
dos grupos) são sinalizadas e ordenadas no topo.

Uso:
    python analyze_decomposition.py [csv_por_individuo] [--alpha 2] [--loss zero_one|benefit]

Sem argumento, usa o baseline_static_individual_*.csv mais recente em output/.
Não importa nada do PreprocMAB/FALCON; só consome inequality_decomposition.py.
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(script_dir, '..', 'inequality_decomposition'))

from inequality_decomposition import decompose_inequality  # noqa: E402

BASELINE = 'None'
KEYS = ['dataset_name', 'ml_method', 'tecnica']


# ==================== PERDA POR INDIVÍDUO ====================

def zero_one_loss(y_true, y_pred):
    """x_i = 1 - acerto_i."""
    return (y_true != y_pred).astype(float)


def speicher_benefit(y_true, y_pred):
    """b_i = y_pred_i - y_true_i + 1 (Speicher et al., 2018; AIF360)."""
    return (y_pred - y_true + 1).astype(float)


LOSSES = {'zero_one': zero_one_loss, 'benefit': speicher_benefit}


# ==================== ADAPTADOR ====================

def load_group_diagnostics_for_decomposition(csv_path, loss='zero_one'):
    """Lê o CSV por indivíduo e devolve {(dataset, modelo, técnica): (x, groups)}.

    x é a perda individual (configurável via ``loss``: nome em LOSSES ou uma
    função (y_true, y_pred) -> array) e groups é o atributo sensível z.
    """
    loss_fn = LOSSES[loss] if isinstance(loss, str) else loss
    # keep_default_na=False: senão o pandas lê a técnica "None" como NaN.
    df = pd.read_csv(csv_path, keep_default_na=False)
    missing = set(KEYS + ['z', 'y_verdadeiro', 'y_predito']) - set(df.columns)
    if missing:
        raise ValueError(f"CSV sem as colunas: {sorted(missing)}")

    out = {}
    for key, g in df.groupby(KEYS, sort=False):
        y_true = g['y_verdadeiro'].to_numpy(dtype=int)
        y_pred = g['y_predito'].to_numpy(dtype=int)
        out[key] = (loss_fn(y_true, y_pred), g['z'].to_numpy())
    return out


# ==================== DECOMPOSIÇÃO + RELATÓRIO ====================

def _pct_change(new, base):
    return np.where(base != 0, 100.0 * (new - base) / np.where(base != 0, base, 1.0), np.nan)


def build_decomposition_table(data, alpha=2.0):
    rows = []
    for (dataset, model, tech), (x, groups) in data.items():
        d = decompose_inequality(x, groups, alpha=alpha)
        rows.append({
            'dataset_name': dataset, 'ml_method': model, 'tecnica': tech,
            'n': len(x), 'mean_loss': float(np.mean(x)),
            'total': d['total'], 'delta_w': d['within'], 'delta_b': d['between'],
            'check_w_plus_b': d['check'],
            'check_abs_err': abs(d['total'] - d['check']),
        })
    table = pd.DataFrame(rows)

    base = (table[table['tecnica'] == BASELINE]
            .set_index(['dataset_name', 'ml_method'])[['delta_w', 'delta_b']]
            .rename(columns={'delta_w': 'base_delta_w', 'delta_b': 'base_delta_b'}))
    table = table.join(base, on=['dataset_name', 'ml_method'])

    table['diff_delta_w'] = table['delta_w'] - table['base_delta_w']
    table['diff_delta_b'] = table['delta_b'] - table['base_delta_b']
    table['pct_delta_w'] = _pct_change(table['delta_w'].to_numpy(), table['base_delta_w'].to_numpy())
    table['pct_delta_b'] = _pct_change(table['delta_b'].to_numpy(), table['base_delta_b'].to_numpy())
    table['b_down_w_up'] = (table['diff_delta_b'] < 0) & (table['diff_delta_w'] > 0)

    # Casos sinalizados primeiro (maior aumento de Δw no topo); depois o resto
    # agrupado por dataset/modelo, com o baseline no fim de cada bloco.
    table['_is_base'] = table['tecnica'] == BASELINE
    table = table.sort_values(
        ['b_down_w_up', 'diff_delta_w', 'dataset_name', 'ml_method', '_is_base'],
        ascending=[False, False, True, True, True],
    ).drop(columns='_is_base').reset_index(drop=True)
    return table


def print_report(table, alpha, loss, csv_path):
    print("=" * 100)
    print(f"DECOMPOSIÇÃO Δw + Δb  (alpha={alpha}, x={loss})  —  {os.path.basename(csv_path)}")
    print("=" * 100)
    print(f"Checagem aditiva: max |F - (Δw+Δb)| = {table['check_abs_err'].max():.2e}")
    if table['base_delta_w'].isna().any():
        print("AVISO: há combinações sem baseline 'None'; variações ficam NaN.")
    if loss == 'zero_one' and alpha == 2.0:
        print("AVISO: com x binário (perda 0-1) e alpha=2, F(x) = (1-p)/(2p), p = taxa de erro;\n"
              "       o total depende só da acurácia, e Δw sobe sempre que o erro cai.")
    print("NOTA: pct_* explode quando o Δb do baseline é ~0; olhe também diff_* (absoluto).")

    cols = ['dataset_name', 'ml_method', 'tecnica', 'mean_loss', 'delta_w', 'delta_b',
            'check_w_plus_b', 'diff_delta_w', 'diff_delta_b', 'pct_delta_w', 'pct_delta_b',
            'b_down_w_up']
    fmt = {c: '{:.6f}'.format for c in ['mean_loss', 'delta_w', 'delta_b', 'check_w_plus_b']}
    fmt.update({c: '{:+.2e}'.format for c in ['diff_delta_w', 'diff_delta_b']})
    fmt.update({c: '{:+.2f}%'.format for c in ['pct_delta_w', 'pct_delta_b']})

    flagged = table[table['b_down_w_up']]
    print(f"\n>>> {len(flagged)} caso(s) em que Δb CAIU e Δw SUBIU em relação ao baseline '{BASELINE}':")
    if flagged.empty:
        print("  (nenhum)")
    else:
        print(flagged[cols].to_string(index=False, formatters=fmt))

    print("\n>>> Tabela completa (sinalizados primeiro):")
    print(table[cols].to_string(index=False, formatters=fmt))


def _latest_individual_csv():
    files = sorted(glob.glob(os.path.join(script_dir, 'output', 'baseline_static_individual_*.csv')))
    if not files:
        raise SystemExit("Nenhum baseline_static_individual_*.csv em output/. "
                         "Rode baseline_static_individual.py antes.")
    return files[-1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='?', help='CSV por indivíduo (default: o mais recente em output/)')
    ap.add_argument('--alpha', type=float, default=2.0)
    ap.add_argument('--loss', choices=sorted(LOSSES), default='zero_one')
    ap.add_argument('--out', help='caminho do CSV de saída (default: output/decomposition_<entrada>.csv)')
    args = ap.parse_args()

    csv_path = args.csv or _latest_individual_csv()
    data = load_group_diagnostics_for_decomposition(csv_path, loss=args.loss)
    table = build_decomposition_table(data, alpha=args.alpha)
    print_report(table, args.alpha, args.loss, csv_path)

    stem = os.path.splitext(os.path.basename(csv_path))[0].replace('baseline_static_individual_', '')
    out_path = args.out or os.path.join(script_dir, 'output',
                                        f"decomposition_{args.loss}_a{args.alpha:g}_{stem}.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    table.to_csv(out_path, index=False)
    print(f"\n[OUTPUT] Tabela salva em:\n  {out_path}")
