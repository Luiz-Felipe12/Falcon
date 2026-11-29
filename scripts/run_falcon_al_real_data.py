"""Falcon original (Active Learning) com dados reais do Censo Americano e COMPAS.

Diferença fundamental em relação ao run_preproc_mab_real_data.py:
  - O MAB controla QUAL AMOSTRA buscar no pool não rotulado (AL puro)
  - O pool encolhe a cada iteração (amostras migram para o treino)
  - As políticas são Single_policy(group, r): selecionam amostras de um
    grupo demográfico específico com logit próximo do threshold r
  - O gamma é calculado pela fórmula teórica do EXP3 após o warm-up

Por isso usamos datasets maiores (30.000 amostras para ACS, ~6.000 para COMPAS)
para que o pool nunca se esgote durante as iterações:
  - ACS:   30.000 → pool ~9.000 | 400 iter × 10 amostras = 4.000 consumidas
  - COMPAS: ~6.000 → pool ~1.800 | 200 iter × 5  amostras = 1.000 consumidas

Requisitos:
  pip install folktables aif360 imbalanced-learn
"""

import sys
import os
import copy
import warnings
import numpy as np
warnings.filterwarnings("ignore")

try:
    import pandas as pd
except Exception as e:
    print("Erro ao importar pandas. Instale com: pip install pandas")
    raise SystemExit(e)

from sklearn.model_selection import train_test_split

# Folktables
from folktables import ACSDataSource, ACSIncome, ACSTravelTime, ACSEmployment

# Adicionar src ao path
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(script_dir, '..', 'src'))

from falcon import Combined
from utils import model_training, fairness_metrics, load_dataset, _has_aif360_datasets
from data_paths import get_data_root


# ============================================================
#  Funções de carga dos datasets
# ============================================================

def _impute(X: np.ndarray) -> np.ndarray:
    """Substitui NaN pela mediana da coluna (datasets ACS têm valores ausentes)."""
    from sklearn.impute import SimpleImputer
    return SimpleImputer(strategy='median').fit_transform(X)


def load_acs(task: str, state: str = "CA", num_samples: int = 30_000) -> tuple:
    """Carrega ACSIncome, ACSTravelTime ou ACSEmployment.

    Retorna (X, y, z) com grupos binarizados:
      z=0 → Branco (privilegiado)
      z=1 → demais raças (não-privilegiado)
    """
    task_map = {
        'income':     ACSIncome,
        'traveltime': ACSTravelTime,
        'employment': ACSEmployment,
    }
    assert task in task_map, f"task deve ser um de {list(task_map.keys())}"

    print(f"[LOAD] ACS-{task} | estado={state} | amostras={num_samples}")
    ds = ACSDataSource(
        survey_year='2018', horizon='1-Year', survey='person', root_dir=str(get_data_root())
    )
    raw = ds.get_data(states=[state], download=True)
    X, y, g = task_map[task].df_to_numpy(raw)

    # binarizar grupo
    z = (g != 1).astype(int)

    # imputar NaN
    X = _impute(X)

    if num_samples and num_samples < len(y):
        idx = np.random.choice(len(y), num_samples, replace=False)
        X, y, z = X[idx], y[idx], z[idx]

    print(f"  n={len(y)} | features={X.shape[1]} | "
          f"labels={np.bincount(y)} | grupos={np.bincount(z)}")
    return X, y, z


def load_compas(num_samples: int = None) -> tuple:
    """Carrega COMPAS via aif360 ou CSV local (fallback).

    Atributo protegido: raça (1 = African-American, 0 = outros).
    """
    # --- tentativa 1: aif360 ---
    if _has_aif360_datasets and not os.environ.get("FALCON_DATA_DIR"):
        try:
            data, label, z, *_ = load_dataset('COMPAS')
            y = (label != 0).astype(int)
            z = (z != z.min()).astype(int)
            if num_samples and num_samples < len(y):
                idx = np.random.choice(len(y), num_samples, replace=False)
                data, y, z = data[idx], y[idx], z[idx]
            print(f"[LOAD] COMPAS (aif360) | n={len(y)} | features={data.shape[1]} | "
                  f"labels={np.bincount(y)} | grupos={np.bincount(z)}")
            return _impute(data), y, z
        except Exception as e:
            print(f"[LOAD] aif360 falhou: {e} — tentando CSV...")

    # --- tentativa 2: CSV local ou download ---
    import urllib.request
    csv_candidates = [
        os.path.join(get_data_root(), 'compas', 'compas-scores-two-years.csv'),
        os.path.join(get_data_root(), 'compas-scores-two-years.csv'),
    ]
    csv_path = next((p for p in csv_candidates if os.path.exists(p)), None)

    if csv_path is None:
        dest_dir = os.path.abspath(os.path.join(get_data_root(), 'compas'))
        os.makedirs(dest_dir, exist_ok=True)
        csv_path = os.path.join(dest_dir, 'compas-scores-two-years.csv')
        url = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"
        print(f"[LOAD] Baixando COMPAS de {url}")
        urllib.request.urlretrieve(url, csv_path)

    df = pd.read_csv(csv_path)
    y = (df['two_year_recid'] != 0).astype(int).to_numpy()
    race = df['race'].to_numpy() if 'race' in df.columns else None
    z = ((race == 'African-American') | (race == 'Black')).astype(int) if race is not None else \
        (df['sex'] == 'Male').astype(int).to_numpy()
    feat_cols = [c for c in df.columns if c not in ['two_year_recid', 'race', 'sex']]
    X = df[feat_cols].select_dtypes(include=[float, int]).to_numpy()
    X = _impute(X)

    if num_samples and num_samples < len(y):
        idx = np.random.choice(len(y), num_samples, replace=False)
        X, y, z = X[idx], y[idx], z[idx]

    print(f"[LOAD] COMPAS (CSV) | n={len(y)} | features={X.shape[1]} | "
          f"labels={np.bincount(y)} | grupos={np.bincount(z)}")
    return X, y, z


# ============================================================
#  Configuração dos experimentos
# ============================================================

# Cada entrada: (nome, função de carga, kwargs, N_ITERS, num_examples)
# ACS usa 30.000 amostras → pool de ~9.000 → 400 iter × 10 = 4.000 consumidas (seguro)
# COMPAS usa todos os dados (~6.000) → pool de ~1.800 → 200 iter × 5 = 1.000 consumidas

EXPERIMENTS = [
    {
        'name':        'income',
        'loader':      load_acs,
        'loader_args': {'task': 'income', 'state': 'CA', 'num_samples': 30_000},
        'n_iters':     400,
        'batch':       10,
    },
    {
        'name':        'employment',
        'loader':      load_acs,
        'loader_args': {'task': 'employment', 'state': 'CA', 'num_samples': 30_000},
        'n_iters':     400,
        'batch':       10,
    },
    {
        'name':        'compas',
        'loader':      load_compas,
        'loader_args': {'num_samples': None},
        'n_iters':     200,
        'batch':       5,
    },
]

# Política do Falcon: mesmas do artigo original
POLICY_SET     = ["r=0.7", "r=0.6", "r=0.5", "r=0.4", "r=0.3"]
TARGET_FAIRNESS = "DP"   # Demographic Parity
ML_METHOD       = "lr"
LAMBDA_         = 1.0    # 1.0 = só Falcon (sem Entropy mixing); 0.5 = 50/50
SEEDS           = [42]   # repetir com [42, 1, 2] para análise mais robusta


# ============================================================
#  Loop principal
# ============================================================

if __name__ == "__main__":
    np.random.seed(42)

    results_dir = os.path.abspath(os.path.join(script_dir, '..', 'results'))
    os.makedirs(results_dir, exist_ok=True)

    all_rows = []   # lista de dicts para o CSV final

    for exp in EXPERIMENTS:
        name     = exp['name']
        n_iters  = exp['n_iters']
        batch    = exp['batch']

        print("\n" + "=" * 70)
        print(f"EXPERIMENTO FALCON-AL  |  dataset={name}  |  "
              f"iters={n_iters}  |  batch={batch}")
        print("=" * 70)

        # ---- carga ----
        try:
            X, y, z = exp['loader'](**exp['loader_args'])
        except Exception as e:
            print(f"[ERRO] Falha ao carregar {name}: {e}")
            continue

        for seed in SEEDS:
            np.random.seed(seed)

            # ---- split: 20% train | 20% val | 30% unlabeled | 30% test ----
            X_tr, X_tmp, y_tr, y_tmp, z_tr, z_tmp = train_test_split(
                X, y, z, test_size=0.8, random_state=seed)
            X_val, X_rst, y_val, y_rst, z_val, z_rst = train_test_split(
                X_tmp, y_tmp, z_tmp, test_size=0.75, random_state=seed)
            X_un, X_te, y_un, y_te, z_un, z_te = train_test_split(
                X_rst, y_rst, z_rst, test_size=0.5, random_state=seed)

            print(f"\n[seed={seed}] train={len(X_tr)} | val={len(X_val)} | "
                  f"unlabeled={len(X_un)} | test={len(X_te)}")

            capacidade = len(X_un)
            necessario = n_iters * batch
            if necessario > capacidade:
                print(f"[AVISO] Pool ({capacidade}) < iterações×batch ({necessario}). "
                      f"Reduzindo iters para {capacidade // batch}.")
                n_iters = capacidade // batch

            # ---- modelo inicial ----
            train_data  = copy.deepcopy(X_tr)
            train_label = copy.deepcopy(y_tr)
            train_z     = copy.deepcopy(z_tr)
            un_data     = copy.deepcopy(X_un)
            un_label    = copy.deepcopy(y_un)
            un_z        = copy.deepcopy(z_un)
            val_data, val_label, val_z = X_val, y_val, z_val

            model = model_training(train_data, train_label, val_data, val_label, ML_METHOD)
            fair0, target_groups = fairness_metrics(
                model, val_data, val_label, val_z, TARGET_FAIRNESS)
            acc0 = model.score(X_te, y_te)

            print(f"  Acurácia inicial:  {acc0:.4f}")
            print(f"  Fairness inicial ({TARGET_FAIRNESS}): {fair0:.4f}")
            print(f"  target_groups: {target_groups}")

            # ---- instanciar Falcon ----
            falcon = Combined(
                train_data, train_label, train_z,
                un_data,    un_label,    un_z,
                val_data,   val_label,   val_z,
                POLICY_SET, LAMBDA_, TARGET_FAIRNESS, ML_METHOD
            )

            # gravar iteração 0
            all_rows.append({
                'dataset':    name,
                'seed':       seed,
                'iteracao':   0,
                'test_acc':   float(acc0),
                'test_fair':  float(fair0),
                'train_size': len(train_data),
                'pool_size':  len(un_data),
                'policy':     'initial',
            })

            # ---- loop de AL ----
            for t in range(n_iters):
                model = falcon.make_query(model, target_groups, batch)

                # recalcular target_groups para próxima iteração
                fair_val, target_groups = fairness_metrics(
                    model, val_data, val_label, val_z, TARGET_FAIRNESS)
                test_acc  = model.score(X_te, y_te)
                test_fair, _ = fairness_metrics(model, X_te, y_te, z_te, TARGET_FAIRNESS)

                # tamanho atual do treino e pool
                pool_remaining = len(falcon.un_data)
                train_now      = len(falcon.train_data)

                if (t + 1) % 50 == 0 or t == 0:
                    print(f"  iter {t+1:>4}/{n_iters} | "
                          f"acc={test_acc:.4f} | fair={test_fair:.4f} | "
                          f"train={train_now} | pool={pool_remaining}")

                all_rows.append({
                    'dataset':    name,
                    'seed':       seed,
                    'iteracao':   t + 1,
                    'test_acc':   float(test_acc),
                    'test_fair':  float(test_fair),
                    'train_size': int(train_now),
                    'pool_size':  int(pool_remaining),
                    'policy':     'falcon',
                })

            # ---- resumo ----
            print(f"\n  [RESUMO seed={seed}]")
            print(f"  Acurácia:  {acc0:.4f} → {test_acc:.4f}  "
                  f"({'↑' if test_acc >= acc0 else '↓'} {abs(test_acc - acc0)*100:.2f}%)")
            print(f"  Fairness:  {fair0:.4f} → {test_fair:.4f}  "
                  f"({'↓ melhorou' if test_fair < fair0 else '↑ piorou'} "
                  f"{abs(test_fair - fair0)*100:.2f}%)")

    # ---- salvar CSV ----
    if all_rows:
        ts = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
        out = os.path.join(results_dir, f"falcon_al_{ts}.csv")
        pd.DataFrame(all_rows).to_csv(out, index=False)
        print(f"\nResultados salvos em: {out}")
    else:
        print("\nNenhum resultado para salvar.")
