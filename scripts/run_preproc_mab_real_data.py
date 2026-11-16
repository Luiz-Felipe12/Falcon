"""Exemplo de uso do PreprocMAB com dados reais do Censo Americano (ACSIncome).
Carrega dados da folktables, realiza pré-processamento e executa iterações
onde o MAB escolhe a melhor técnica de preprocessamento.

Requisitos prévios:
- pip install folktables
- pip install aif360
- pip install imbalanced-learn
"""

import sys
import numpy as np
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
try:
    import pandas as pd
except Exception as e:
    print("Erro ao importar 'pandas'. Possível causa: incompatibilidade binária com NumPy 2.x ou módulos compilados contra NumPy 1.x.")
    print("Soluções recomendadas:")
    print("  1) Crie um ambiente separado (recomendado):")
    print("       conda create -n falcon python=3.10 numpy=1.26 pandas scikit-learn folktables imbalanced-learn -c conda-forge")
    print("       conda activate falcon")
    print("       pip install aif360  # opcional; pode requerer tensorflow")
    print("  2) Ou downgrade rápido do numpy no ambiente atual:")
    print("       pip install 'numpy<2' --upgrade")
    print("Depois reinicie o interpretador/terminal e execute o script novamente.")
    raise SystemExit(e)
from sklearn.model_selection import train_test_split

from folktables import ACSDataSource, ACSIncome, ACSTravelTime, ACSEmployment

import os
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(script_dir, '..', 'src'))

from preproc_mab import PreprocMAB
from utils import model_training, fairness_metrics
from compas_loader import load_compas


# ==================== HELPERS ====================

def _safe_predict_proba_binary(model, X):
    """Retorna P(y=1) de forma robusta para classificadores binários."""
    if hasattr(model, 'predict_proba'):
        prob = model.predict_proba(X)
        if prob.ndim == 2 and prob.shape[1] >= 2:
            return np.clip(prob[:, 1], 0.0, 1.0)
        if prob.ndim == 1:
            return np.clip(prob, 0.0, 1.0)
    if hasattr(model, 'decision_function'):
        scores = model.decision_function(X)
        prob = 1.0 / (1.0 + np.exp(-scores))
        return np.clip(prob, 0.0, 1.0)
    pred = model.predict(X)
    return np.clip(pred.astype(float), 0.0, 1.0)


def _group_names(dataset_name):
    if dataset_name in ('income', 'employment'):
        return {0: 'branco_privilegiado', 1: 'nao_branco_nao_privilegiado'}
    if dataset_name == 'compas':
        return {0: 'nao_negro', 1: 'negro'}
    return {0: 'grupo_0', 1: 'grupo_1'}


# ==================== DIAGNÓSTICO DE GRUPOS ====================

def identify_informative_group_types(
    model, X_pool, y_pool, z_pool,
    dataset_name, fairness_type='DP',
    min_count=30, top_k=8,
):
    """Ranqueia tipos de exemplos mais úteis para melhorar fairness."""
    y_pred = model.predict(X_pool)
    p1 = _safe_predict_proba_binary(model, X_pool)
    uncertainty = 1.0 - np.abs(2.0 * p1 - 1.0)

    _, target_groups = fairness_metrics(model, X_pool, y_pool, z_pool, fairness_type)
    target_set = {(int(label), int(group)) for label, group in target_groups}

    total_n = len(y_pool)
    rows = []
    group_map = _group_names(dataset_name)
    unique_groups = np.unique(z_pool)

    for z_value in unique_groups:
        for true_label in (0, 1):
            for pred_label in (0, 1):
                mask = (z_pool == z_value) & (y_pool == true_label) & (y_pred == pred_label)
                count = int(np.sum(mask))
                if count == 0:
                    continue

                mean_unc = float(np.mean(uncertainty[mask]))
                mean_p1 = float(np.mean(p1[mask]))
                group_share = count / max(1, total_n)
                scarcity = 1.0 - group_share

                mismatch_target = (1 - pred_label, int(z_value)) in target_set
                is_error = int(true_label != pred_label)

                fairness_priority = 1.0 if mismatch_target else 0.0
                info_score = (
                    1.6 * fairness_priority +
                    1.2 * is_error +
                    0.8 * mean_unc +
                    0.4 * scarcity
                )
                needs_labeling = (mean_unc >= 0.35) or mismatch_target
                action = 'rotular_prioritario' if needs_labeling else 'enfatizar_treino'

                if true_label == 1 and pred_label == 0:
                    pattern = 'falso_negativo'
                elif true_label == 0 and pred_label == 1:
                    pattern = 'falso_positivo'
                elif true_label == 1 and pred_label == 1:
                    pattern = 'verdadeiro_positivo'
                else:
                    pattern = 'verdadeiro_negativo'

                rows.append({
                    'dataset_name': dataset_name,
                    'grupo': group_map.get(int(z_value), f'grupo_{int(z_value)}'),
                    'z': int(z_value),
                    'y_verdadeiro': int(true_label),
                    'y_predito': int(pred_label),
                    'padrao_erro': pattern,
                    'count': count,
                    'share_pool': float(group_share),
                    'mean_uncertainty': mean_unc,
                    'mean_p1': mean_p1,
                    'fairness_target_cell': int(mismatch_target),
                    'is_error_cell': is_error,
                    'info_score': float(info_score),
                    'recomendacao': action,
                })

    if not rows:
        return pd.DataFrame()

    diag_df = pd.DataFrame(rows)
    filt_df = diag_df[diag_df['count'] >= min_count].copy()
    if filt_df.empty:
        filt_df = diag_df.copy()
    filt_df = filt_df.sort_values(['info_score', 'mean_uncertainty', 'count'], ascending=[False, False, False])
    return filt_df.head(top_k)


# ==================== SAÍDA CENTRALIZADA ====================

def _sep(label, width=80):
    """Linha separadora com rótulo para demarcar seções no CSV."""
    return f"{'#'*3} {label} {'#'*3}"


def save_consolidated_csv(
    run_config: dict,
    summary_rows: list,
    detail_rows: list,
    informative_rows: list,
    out_path: str,
):
    """
    Salva um único CSV consolidado com três seções demarcadas:

      [1] CONFIGURAÇÃO DA EXECUÇÃO  — parâmetros globais do experimento
      [2] RESUMO POR DATASET/MODELO — métricas agregadas finais
      [3] DETALHAMENTO POR ITERAÇÃO — uma linha por (dataset, modelo, iteração)
          inclui: política selecionada, método de pré-processamento, reward,
                  delta_fair, delta_acc, fairness_score, acurácia, gamma
      [4] GRUPOS INFORMATIVOS        — diagnóstico de fairness por subgrupo

    As seções são separadas por linhas começando com '### <SEÇÃO> ###'
    para facilitar parse futuro via `pd.read_csv(skiprows=...)` ou grep.
    """
    lines = []

    # ── Seção 1: Configuração ───────────────────────────────────────────────
    lines.append(_sep("SECAO 1: CONFIGURACAO DA EXECUCAO"))
    lines.append("parametro,valor")
    for k, v in run_config.items():
        lines.append(f"{k},{v}")
    lines.append("")

    # ── Seção 2: Resumo por dataset/modelo ─────────────────────────────────
    lines.append(_sep("SECAO 2: RESUMO POR DATASET E MODELO"))
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        # Reordenar colunas de forma legível
        col_order = [
            'dataset_name', 'ml_method',
            'initial_test_acc', 'final_test_acc', 'mean_test_acc',
            'delta_acc_total',
            'mean_fairness_score', 'best_fairness_score',
            'mean_delta_fair', 'mean_delta_acc', 'mean_reward',
            'politica_mais_usada', 'preproc_mais_usado',
            'n_iteracoes',
        ]
        col_order = [c for c in col_order if c in summary_df.columns]
        summary_df = summary_df[col_order]
        lines.append(summary_df.to_csv(index=False).strip())
    else:
        lines.append("(sem dados)")
    lines.append("")

    # ── Seção 3: Detalhamento por iteração ─────────────────────────────────
    lines.append(_sep("SECAO 3: DETALHAMENTO POR ITERACAO"))
    if detail_rows:
        detail_df = pd.DataFrame(detail_rows)
        col_order = [
            'dataset_name', 'ml_method', 'iteracao',
            'arm_selecionado', 'metodo_preproc',
            'reward', 'delta_fair', 'delta_acc',
            'fairness_score', 'test_acc', 'gamma',
        ]
        col_order = [c for c in col_order if c in detail_df.columns]
        detail_df = detail_df[col_order]
        lines.append(detail_df.to_csv(index=False).strip())
    else:
        lines.append("(sem dados)")
    lines.append("")

    # ── Seção 4: Grupos informativos ────────────────────────────────────────
    lines.append(_sep("SECAO 4: GRUPOS INFORMATIVOS (DIAGNOSTICO FAIRNESS)"))
    if informative_rows:
        inf_df = pd.DataFrame(informative_rows)
        col_order = [
            'dataset_name', 'ml_method',
            'grupo', 'z', 'y_verdadeiro', 'y_predito', 'padrao_erro',
            'count', 'share_pool',
            'mean_uncertainty', 'mean_p1',
            'fairness_target_cell', 'is_error_cell',
            'info_score', 'recomendacao',
        ]
        col_order = [c for c in col_order if c in inf_df.columns]
        inf_df = inf_df[col_order]
        lines.append(inf_df.to_csv(index=False).strip())
    else:
        lines.append("(sem dados)")
    lines.append("")

    with open(out_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))

    print(f"\n[OUTPUT] Relatório consolidado salvo em:\n  {out_path}")
    print(f"  → {len(summary_rows)} combinações dataset×modelo")
    print(f"  → {len(detail_rows)} linhas de detalhe (iterações)")
    print(f"  → {len(informative_rows)} linhas de diagnóstico de grupos")


# ==================== CARREGAMENTO DE DADOS ====================

def download_compas_if_needed():
    import urllib.request
    compas_url = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"
    aif360_path = None
    if _has_aif360_datasets:
        try:
            import aif360
            aif360_base_dir = os.path.dirname(aif360.__file__)
            aif360_data_dir = os.path.join(aif360_base_dir, 'data', 'raw', 'compas')
            aif360_path = os.path.join(aif360_data_dir, 'compas-scores-two-years.csv')
        except:
            pass
    if aif360_path is None:
        local_data_dir = os.path.abspath(os.path.join(script_dir, '..', 'data', 'compas'))
        aif360_path = os.path.join(local_data_dir, 'compas-scores-two-years.csv')
    if os.path.exists(aif360_path):
        return aif360_path
    os.makedirs(os.path.dirname(aif360_path), exist_ok=True)
    print(f"[DOWNLOAD] Baixando arquivo COMPAS de: {compas_url}")
    print(f"[DOWNLOAD] Salvando em: {aif360_path}")
    try:
        urllib.request.urlretrieve(compas_url, aif360_path)
        print(f"[DOWNLOAD] Download concluído com sucesso!")
        return aif360_path
    except Exception as e:
        print(f"[DOWNLOAD] Erro ao baixar arquivo COMPAS: {e}")
        return None


def load_acs_income(state="CA", num_samples=None):
    print(f"[LOADING DATA] Baixando dados ACSIncome para estado: {state}")
    data_source = ACSDataSource(survey_year='2018', horizon='1-Year', survey='person')
    acs_data = data_source.get_data(states=[state], download=True)
    features, label, group = ACSIncome.df_to_numpy(acs_data)
    group = (group != 1).astype(int)
    if num_samples is not None and num_samples < len(label):
        indices = np.random.choice(len(label), num_samples, replace=False)
        features, label, group = features[indices], label[indices], group[indices]
    print(f"[LOADING DATA] ACSIncome: {len(label)} amostras | {features.shape[1]} features | labels={np.bincount(label)} | grupos={np.bincount(group)}")
    return features, label, group


def load_acs_employment(state="CA", num_samples=None):
    print(f"[LOADING DATA] Baixando dados ACSEmployment para estado: {state}")
    data_source = ACSDataSource(survey_year='2018', horizon='1-Year', survey='person')
    acs_data = data_source.get_data(states=[state], download=True)
    features, label, group = ACSEmployment.df_to_numpy(acs_data)
    group = (group != 1).astype(int)
    if num_samples is not None and num_samples < len(label):
        indices = np.random.choice(len(label), num_samples, replace=False)
        features, label, group = features[indices], label[indices], group[indices]
    print(f"[LOADING DATA] ACSEmployment: {len(label)} amostras | {features.shape[1]} features | labels={np.bincount(label)} | grupos={np.bincount(group)}")
    return features, label, group


def load_custom_dataset(name, state="CA", num_samples=10000):
    name = name.lower()
    if name == 'income':
        return load_acs_income(state=state, num_samples=num_samples)
    elif name == 'employment':
        return load_acs_employment(state=state, num_samples=num_samples)
    elif name == 'compas':
        return load_compas(num_samples=num_samples, rng=np.random.default_rng(), verbose=True)
    else:
        raise ValueError(f'Dataset desconhecido: {name}')


# ==================== FLUXO PRINCIPAL ====================

if __name__ == "__main__":
    datasets_to_run  = [d.strip() for d in os.getenv('FALCON_DATASETS',   'income,employment,compas').split(',') if d.strip()]
    models_to_run    = [m.strip() for m in os.getenv('FALCON_MODELS',     'lr,rf,xgb').split(',')              if m.strip()]
    num_samples      = int(os.getenv('FALCON_NUM_SAMPLES',   '10000'))
    n_iters          = int(os.getenv('FALCON_N_ITERS',       '500'))
    acc_floor        = float(os.getenv('FALCON_ACC_FLOOR',   '0.03'))
    reward_lambda    = float(os.getenv('FALCON_REWARD_LAMBDA','0.05'))
    fairness_target  = float(os.getenv('FALCON_FAIRNESS_TARGET','0.98'))
    fairness_focus   = float(os.getenv('FALCON_FAIRNESS_FOCUS', '2.0'))

    results_dir    = os.path.abspath(os.path.join(script_dir, '..', 'results'))
    os.makedirs(results_dir, exist_ok=True)
    run_timestamp  = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    out_path       = os.path.join(results_dir, f"falcon_consolidated_{run_timestamp}.csv")

    # Configuração que vai para a Seção 1 do CSV
    run_config = {
        'timestamp':       run_timestamp,
        'datasets':        ','.join(datasets_to_run),
        'modelos':         ','.join(models_to_run),
        'num_samples':     num_samples,
        'n_iters':         n_iters,
        'acc_floor':       acc_floor,
        'reward_lambda':   reward_lambda,
        'fairness_target': fairness_target,
        'fairness_focus':  fairness_focus,
    }

    summary_rows    = []
    detail_rows     = []   # uma linha por iteração (Seção 3)
    informative_rows = []

    for dataset_name in datasets_to_run:
        print("\n" + "="*70)
        print(f"DATASET: {dataset_name}")
        print("="*70)
        try:
            X, y, z = load_custom_dataset(dataset_name, state='CA', num_samples=num_samples)
        except BaseException as e:
            print(f"Falha ao carregar dataset {dataset_name}: {e}")
            continue

        np.random.seed(42)
        X_train, X_temp, y_train, y_temp, z_train, z_temp = train_test_split(X, y, z, test_size=0.8,  random_state=42)
        X_val,   X_rest, y_val,   y_rest, z_val,   z_rest = train_test_split(X_temp, y_temp, z_temp, test_size=0.75, random_state=42)
        X_un,    X_test, y_un,    y_test, z_un,    z_test = train_test_split(X_rest, y_rest, z_rest, test_size=0.5,  random_state=42)

        print(f"Train={len(X_train)}  Val={len(X_val)}  Unlabeled={len(X_un)}  Test={len(X_test)}")

        for ml_method in models_to_run:
            print("\n" + "-"*60)
            print(f"MODELO: {ml_method}")
            print("-"*60)
            try:
                base_model = model_training(X_train, y_train, X_val, y_val, ml_method)
            except Exception as e:
                print(f"Falha ao treinar modelo base '{ml_method}' em {dataset_name}: {e}")
                continue

            initial_acc = base_model.score(X_test, y_test)
            print(f"Acurácia inicial (test): {initial_acc:.4f}")

            mab = PreprocMAB(
                X_train, y_train, z_train,
                X_un, y_un, z_un,
                X_val, y_val, z_val,
                ml_method=ml_method,
                acc_floor=acc_floor,
                reward_lambda=reward_lambda,
                fairness_target=fairness_target,
                fairness_focus=fairness_focus,
            )

            iter_detail   = []   # acumula detalhes desta combinação
            fairness_hist = []   # fairness_score por iteração (para resumo)

            for t in range(n_iters):
                p = (1 - mab.gamma) * (mab.w / np.sum(mab.w)) + mab.gamma / mab.K
                print(f"\n--- Iteração {t+1}/{n_iters} (gamma={mab.gamma:.4f}) ---")
                for i, pol in enumerate(mab.policies):
                    print(f"  {i}: {pol.name:20s} | p={p[i]:.4f} | w={mab.w[i]:.4f}")

                model = mab.make_query(base_model)
                test_acc = model.score(X_test, y_test)

                selected_name = mab.last_action['policy']
                # Recupera o nome limpo do método de pré-processamento (arm_name sem sufixo interno)
                metodo_preproc = getattr(mab.policies[mab.last_action['arm']], 'preproc_name', selected_name)

                metrics        = getattr(mab, 'last_metrics', {})
                delta_fair     = float(metrics.get('delta_fair', 0.0))
                delta_acc      = float(metrics.get('delta_acc',  0.0))
                raw_reward     = float(metrics.get('raw', 0.0))
                max_reward     = float(getattr(mab, 'max', 1) or 1)
                reward_norm    = max(0.0, raw_reward / max(1e-12, max_reward))
                # fairness_score = 1 - gap_DP (quanto mais próximo de 1, melhor)
                fairness_score = float(metrics.get('fairness_score', 0.0))
                gamma_atual    = float(mab.last_action.get('gamma', mab.gamma))

                row = {
                    'dataset_name':  dataset_name,
                    'ml_method':     ml_method,
                    'iteracao':      t + 1,
                    'arm_selecionado': selected_name,
                    'metodo_preproc':  metodo_preproc,
                    'reward':        round(reward_norm,  6),
                    'delta_fair':    round(delta_fair,   6),
                    'delta_acc':     round(delta_acc,    6),
                    'fairness_score': round(fairness_score, 6),
                    'test_acc':      round(test_acc,     6),
                    'gamma':         round(gamma_atual,  6),
                }
                iter_detail.append(row)
                fairness_hist.append(fairness_score)

                print(f"Política: {selected_name} | Pré-proc: {metodo_preproc}")
                print(f"Acc={test_acc:.4f}  Δfair={delta_fair:+.4f}  Δacc={delta_acc:+.4f}  fair_score={fairness_score:.4f}  reward={reward_norm:.4f}")

            detail_rows.extend(iter_detail)

            # ── Diagnóstico de grupos informativos ──────────────────────────
            try:
                diag_df = identify_informative_group_types(
                    model=model, X_pool=X_un, y_pool=y_un, z_pool=z_un,
                    dataset_name=dataset_name, fairness_type='DP',
                    min_count=max(15, int(0.005 * len(y_un))), top_k=8,
                )
                if not diag_df.empty:
                    diag_df.insert(1, 'ml_method', ml_method)
                    informative_rows.extend(diag_df.to_dict(orient='records'))
            except Exception as e:
                print(f"Falha no diagnóstico de grupos ({dataset_name}, {ml_method}): {e}")

            # ── Contagem de políticas/pré-proc usados ────────────────────────
            iter_df = pd.DataFrame(iter_detail)
            politica_mais_usada = iter_df['arm_selecionado'].value_counts().idxmax() if not iter_df.empty else ''
            preproc_mais_usado  = iter_df['metodo_preproc'].value_counts().idxmax()  if not iter_df.empty else ''

            summary_rows.append({
                'dataset_name':      dataset_name,
                'ml_method':         ml_method,
                'initial_test_acc':  round(initial_acc,                    6),
                'final_test_acc':    round(iter_df['test_acc'].iloc[-1],    6),
                'mean_test_acc':     round(iter_df['test_acc'].mean(),      6),
                'delta_acc_total':   round(iter_df['test_acc'].iloc[-1] - initial_acc, 6),
                'mean_fairness_score': round(iter_df['fairness_score'].mean(), 6),
                'best_fairness_score': round(iter_df['fairness_score'].max(),  6),
                'mean_delta_fair':   round(iter_df['delta_fair'].mean(),    6),
                'mean_delta_acc':    round(iter_df['delta_acc'].mean(),     6),
                'mean_reward':       round(iter_df['reward'].mean(),        6),
                'politica_mais_usada': politica_mais_usada,
                'preproc_mais_usado':  preproc_mais_usado,
                'n_iteracoes':       n_iters,
            })

    # ── Salvar tudo em um único CSV consolidado ──────────────────────────────
    save_consolidated_csv(
        run_config=run_config,
        summary_rows=summary_rows,
        detail_rows=detail_rows,
        informative_rows=informative_rows,
        out_path=out_path,
    )