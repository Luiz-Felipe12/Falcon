"""baseline_multiseed.py
----------------------
Versão multi-semente de baseline_static_individual.py: para cada semente,
cada (dataset, modelo) e cada técnica fixa (incluindo 'None'), treina um
modelo, prediz no teste e grava Δw/Δb (benefício de Speicher, alpha=2) e
métricas de grupo. Também grava as predições por indivíduo (com SEX e RAC1P)
para a análise interseccional (Fase 2) sem precisar re-treinar.

O que varia com a semente s:
  - subamostra de num_samples   np.random.seed(s); np.random.choice(...)
                                (mesma chamada de load_custom_dataset)
  - divisão treino/val/un/teste train_test_split(..., random_state=s)
  - sorteios das técnicas       np.random.seed(s * 1000 + k) antes da técnica k
                                (oversampling usa np.random global)
  - XGBoost                     utils.model_training fixa params['seed']=42;
                                aqui xgb.train é interceptado EM TEMPO DE
                                EXECUÇÃO para usar seed=s (src/ não é alterado).
                                A interceptação também força nthread=1: com
                                nthread=-1 (16 threads) cada ajuste levava ~11 s
                                contra ~0,13 s, com probabilidades idênticas.
  - Logistic Regression         lbfgs é determinística: não há o que variar
                                além dos dados.

Com s=42 a amostra, a divisão e as técnicas determinísticas reproduzem o run
único anterior (baseline_static_individual_20260930_091659.csv).

Uso:
    python baseline_multiseed.py --seeds 0-19 --out-dir output/multiseed_<ts>
    python baseline_multiseed.py --seeds 42 --datasets income --models lr
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

from sklearn.model_selection import train_test_split

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(script_dir, '..', 'src'))
sys.path.append(os.path.join(script_dir, '..', 'scripts'))
sys.path.append(os.path.join(script_dir, '..', 'decomposition_analysis'))

import utils  # noqa: E402
from utils import model_training  # noqa: E402
from run_preproc_mab_real_data import load_acs_income, load_acs_employment  # noqa: E402
from baseline_static_individual import build_policies  # noqa: E402
from multiseed_metrics import decomposition_row, binary_gaps  # noqa: E402

LOADERS = {'income': (load_acs_income, 'ACSIncome'), 'employment': (load_acs_employment, 'ACSEmployment')}


class _SeededXGB:
    """Proxy do módulo xgboost que sobrescreve params['seed'] (e nthread=1) em xgb.train."""

    def __init__(self, module, seed):
        self._module, self._seed = module, int(seed)

    def __getattr__(self, name):
        return getattr(self._module, name)

    def train(self, params, *args, **kwargs):
        return self._module.train(dict(params, seed=self._seed, nthread=1), *args, **kwargs)


_REAL_XGB = utils.xgb


def set_xgb_seed(seed):
    if _REAL_XGB is not None:
        utils.xgb = _SeededXGB(_REAL_XGB, seed)


def parse_seeds(spec):
    seeds = []
    for part in spec.split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-')
            seeds.extend(range(int(a), int(b) + 1))
        elif part:
            seeds.append(int(part))
    return seeds


def load_full(dataset_name):
    """Carrega o dataset ACS completo (sem subamostra) + colunas SEX e RAC1P."""
    loader, task_name = LOADERS[dataset_name]
    X, y, z = loader(state='CA', num_samples=None)
    import folktables
    feats = getattr(folktables, task_name).features
    sex = X[:, feats.index('SEX')].astype(int)        # 1 = masculino, 2 = feminino
    rac1p = X[:, feats.index('RAC1P')].astype(int)    # 1 = branco
    assert np.array_equal(z, (rac1p != 1).astype(int)), "z deveria ser RAC1P != 1"
    return X, y, z, sex, rac1p


def train_policy(policy, X_train, y_train, z_train, X_val, y_val, z_val, ml_method):
    """Mesma lógica de run_single_policy (pei.py), sem as métricas agregadas."""
    new_X, new_y, new_z = policy.apply(X_train, y_train, z_train,
                                       val_data=X_val, val_label=y_val, val_z=z_val)
    if hasattr(policy, 'model_training_with_weights') and getattr(policy, '_last_weights', None) is not None:
        return policy.model_training_with_weights(new_X, new_y, X_val, y_val, ml_method)
    return model_training(new_X, new_y, X_val, y_val, ml_method)


def run_seed(seed, data, models, num_samples, verbose=False):
    rows, indiv = [], []
    for dataset_name, (X_all, y_all, z_all, sex_all, race_all) in data.items():
        np.random.seed(seed)
        if num_samples is not None and num_samples < len(y_all):
            idx = np.random.choice(len(y_all), num_samples, replace=False)
        else:
            idx = np.arange(len(y_all))
        X, y, z, sex, race = X_all[idx], y_all[idx], z_all[idx], sex_all[idx], race_all[idx]

        X_train, X_temp, y_train, y_temp, z_train, z_temp, s_train, s_temp, r_train, r_temp = train_test_split(
            X, y, z, sex, race, test_size=0.8, random_state=seed)
        X_val, X_rest, y_val, y_rest, z_val, z_rest, s_val, s_rest, r_val, r_rest = train_test_split(
            X_temp, y_temp, z_temp, s_temp, r_temp, test_size=0.75, random_state=seed)
        X_un, X_test, y_un, y_test, z_un, z_test, s_un, s_test, r_un, r_test = train_test_split(
            X_rest, y_rest, z_rest, s_rest, r_rest, test_size=0.5, random_state=seed)

        for ml_method in models:
            set_xgb_seed(seed)
            for k, policy in enumerate(build_policies()):
                np.random.seed(seed * 1000 + k)
                sink = io.StringIO()
                with contextlib.redirect_stdout(sys.stdout if verbose else sink):
                    model = train_policy(policy, X_train, y_train, z_train, X_val, y_val, z_val, ml_method)
                y_pred = np.asarray(model.predict(X_test)).astype(int).ravel()

                r = decomposition_row(y_test, y_pred, z_test)
                r.update(binary_gaps(r))
                r.update({'seed': seed, 'dataset_name': dataset_name, 'ml_method': ml_method,
                          'tecnica': policy.name})
                rows.append(r)
                indiv.append(pd.DataFrame({
                    'seed': seed, 'dataset_name': dataset_name, 'ml_method': ml_method,
                    'tecnica': policy.name, 'z': z_test.astype(int), 'sex': s_test.astype(int),
                    'RAC1P': r_test.astype(int),
                    'y_verdadeiro': np.asarray(y_test).astype(int), 'y_predito': y_pred,
                }))
    return rows, indiv


ID_COLS = ['seed', 'dataset_name', 'ml_method', 'tecnica']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeds', default='0-19', help="ex.: '0-19' ou '0,1,5' (default 0-19)")
    ap.add_argument('--datasets', default='income,employment')
    ap.add_argument('--models', default='lr,xgb')
    ap.add_argument('--num-samples', type=int, default=10000)
    ap.add_argument('--out-dir', default=None,
                    help='default: output/multiseed_<timestamp>/ ; se existir, sementes já gravadas são puladas')
    ap.add_argument('--verbose', action='store_true', help='mostra o print interno das técnicas')
    args = ap.parse_args()

    seeds = parse_seeds(args.seeds)
    datasets = [d.strip() for d in args.datasets.split(',') if d.strip()]
    models = [m.strip() for m in args.models.split(',') if m.strip()]
    ts = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.out_dir or os.path.join(script_dir, 'output', f'multiseed_{ts}')
    os.makedirs(out_dir, exist_ok=True)
    per_seed_path = os.path.join(out_dir, 'per_seed.csv')
    indiv_path = os.path.join(out_dir, 'individual.csv.gz')

    done = set()
    if os.path.exists(per_seed_path):
        done = set(pd.read_csv(per_seed_path, usecols=['seed'])['seed'].unique())
        print(f"[RESUME] sementes já gravadas em {per_seed_path}: {sorted(done)}")

    with open(os.path.join(out_dir, 'run_config.json'), 'w') as f:
        json.dump({'seeds': seeds, 'datasets': datasets, 'models': models,
                   'num_samples': args.num_samples, 'started': ts,
                   'policies': [p.name for p in build_policies()]}, f, indent=2)

    t0 = time.time()
    data = {d: load_full(d) for d in datasets}
    print(f"[LOAD] {', '.join(f'{d}: {len(v[1])} linhas' for d, v in data.items())} ({time.time() - t0:.1f}s)")

    for seed in seeds:
        if seed in done:
            continue
        t = time.time()
        rows, indiv = run_seed(seed, data, models, args.num_samples, verbose=args.verbose)
        df = pd.DataFrame(rows)
        df = df[ID_COLS + [c for c in df.columns if c not in ID_COLS]]
        df.to_csv(per_seed_path, mode='a', header=not os.path.exists(per_seed_path), index=False)
        pd.concat(indiv).to_csv(indiv_path, mode='a', header=not os.path.exists(indiv_path),
                                index=False, compression='gzip')
        print(f"[SEED {seed:>3}] {len(df)} linhas | max |F-(Δw+Δb)| = {df['check_abs_err'].max():.1e} "
              f"| {time.time() - t:.1f}s")

    print(f"\n[OUTPUT]\n  {per_seed_path}\n  {indiv_path}\n[TEMPO TOTAL] {time.time() - t0:.1f}s")


if __name__ == '__main__':
    main()
