"""baseline_static_individual.py
--------------------------------
CÓPIA de scripts/pei.py (baseline_static_policies.py) com uma única adição:
além do CSV agregado, grava um CSV POR INDIVÍDUO do conjunto de teste
(dataset_name, ml_method, tecnica, z, y_verdadeiro, y_predito) para cada
técnica fixa, incluindo 'None'. Consumido por analyze_decomposition.py.
Saídas vão para decomposition_analysis/output/ (não toca em results/).

--- docstring original ---
Roda CADA política de pré-processamento ISOLADAMENTE (sem o loop adaptativo
do MAB) para servir como baseline de comparação do PreprocMAB.

Diferença em relação ao falcon_experiment.py:
- Em vez de deixar o `PreprocMAB.make_query()` escolher o braço via EXP3 a
  cada iteração, este script instancia cada `PreprocPolicy` diretamente e
  aplica a MESMA política do início ao fim, treinando e avaliando uma única
  vez (a política é determinística/estocástica mas não adaptativa).

Isso responde à pergunta: "a seleção dinâmica do MAB é melhor do que
simplesmente escolher uma técnica fixa de antemão?"

Saída: um CSV com uma linha por (dataset, modelo, técnica fixa), no MESMO
formato de colunas usado na Tabela 2 do artigo, para comparação direta linha
a linha com os resultados do PreprocMAB.

Requisitos: idênticos aos do falcon_experiment.py (folktables, aif360 opcional,
imbalanced-learn opcional).
"""

import sys
import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

from sklearn.model_selection import train_test_split

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(script_dir, '..', 'src'))
sys.path.append(os.path.join(script_dir, '..', 'scripts'))

from preproc_mab import (
    SampleWeightPolicy, ReweighingCellPolicy, FairPositiveOversamplePolicy,
    FairDualOversamplePolicy, GroupOversamplePolicy, ClassGroupBalancePolicy,
    PreprocPolicy, _has_smote, _has_aif360_preproc,
)
from utils import model_training, fairness_metrics

# Reaproveita os carregadores de dataset do falcon_experiment.py
# (assume que falcon_experiment.py está no mesmo diretório deste script)
from run_preproc_mab_real_data import load_custom_dataset


# ==================== MONTAGEM DAS POLÍTICAS (mesma ordem do PreprocMAB) ===

def build_policies():
    """Espelha exatamente a lista de políticas usada em PreprocMAB.__init__,
    incluindo o braço baseline 'None' (sem pré-processamento)."""
    policies = [
        SampleWeightPolicy(),
        ReweighingCellPolicy(),
        FairPositiveOversamplePolicy(),
        FairDualOversamplePolicy(),
        GroupOversamplePolicy(),
        ClassGroupBalancePolicy(),
    ]
    if _has_smote:
        from preproc_mab import SMOTEPolicy
        policies.append(SMOTEPolicy())
    if _has_aif360_preproc:
        from preproc_mab import MassagingPolicy, DIRPolicy
        policies.extend([MassagingPolicy(), DIRPolicy()])
    policies.append(PreprocPolicy('None'))  # baseline sem mitigação
    return policies


def run_single_policy(policy, X_train, y_train, z_train, X_val, y_val, z_val,
                       X_test, y_test, z_test, ml_method, base_model):
    """Aplica UMA política, treina UM modelo, avalia UMA vez.

    Retorna um dicionário com as mesmas métricas usadas no CSV consolidado
    do PreprocMAB (Seção 2): acurácia final, delta_acc, delta_fair, etc.
    """
    new_X, new_y, new_z = policy.apply(
        X_train, y_train, z_train,
        val_data=X_val, val_label=y_val, val_z=z_val,
    )

    if hasattr(policy, 'model_training_with_weights') and getattr(policy, '_last_weights', None) is not None:
        model = policy.model_training_with_weights(new_X, new_y, X_val, y_val, ml_method)
    else:
        model = model_training(new_X, new_y, X_val, y_val, ml_method)

    # Métricas no conjunto de TESTE (mesmo conjunto usado no falcon_experiment.py
    # para reportar test_acc na Tabela 2)
    test_acc = model.score(X_test, y_test)
    base_acc = base_model.score(X_test, y_test)
    delta_acc = test_acc - base_acc

    fair_score, _ = fairness_metrics(model, X_test, y_test, z_test, "DP")
    base_fair_score, _ = fairness_metrics(base_model, X_test, y_test, z_test, "DP")
    delta_fair = fair_score - base_fair_score

    y_pred = np.asarray(model.predict(X_test)).astype(int).ravel()

    return y_pred, {
        'metodo_preproc': policy.name,
        'test_acc': round(float(test_acc), 6),
        'baseline_acc': round(float(base_acc), 6),
        'delta_acc': round(float(delta_acc), 6),
        'fairness_score': round(float(fair_score), 6),
        'baseline_fairness_score': round(float(base_fair_score), 6),
        'delta_fair': round(float(delta_fair), 6),
    }


if __name__ == "__main__":
    datasets_to_run = [d.strip() for d in os.getenv('BASELINE_DATASETS', 'income,employment,compas').split(',') if d.strip()]
    models_to_run   = [m.strip() for m in os.getenv('BASELINE_MODELS',   'lr,xgb').split(',')                  if m.strip()]
    num_samples     = int(os.getenv('BASELINE_NUM_SAMPLES', '10000'))

    results_dir = os.path.abspath(os.path.join(script_dir, 'output'))
    os.makedirs(results_dir, exist_ok=True)
    run_timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    out_path = os.path.join(results_dir, f"baseline_static_{run_timestamp}.csv")
    indiv_path = os.path.join(results_dir, f"baseline_static_individual_{run_timestamp}.csv")

    all_rows = []
    indiv_frames = []   # uma linha por indivíduo do teste, por técnica

    for dataset_name in datasets_to_run:
        print("\n" + "=" * 70)
        print(f"DATASET: {dataset_name}")
        print("=" * 70)
        # Adição: semente ANTES da subamostragem de load_custom_dataset (no
        # original a semente só é fixada depois, então a amostra varia a cada run).
        np.random.seed(int(os.getenv('BASELINE_DATA_SEED', '42')))
        try:
            X, y, z = load_custom_dataset(dataset_name, state='CA', num_samples=num_samples)
        except BaseException as e:
            print(f"Falha ao carregar dataset {dataset_name}: {e}")
            continue

        # MESMO split usado no falcon_experiment.py para garantir comparação justa
        np.random.seed(42)
        X_train, X_temp, y_train, y_temp, z_train, z_temp = train_test_split(X, y, z, test_size=0.8, random_state=42)
        X_val, X_rest, y_val, y_rest, z_val, z_rest = train_test_split(X_temp, y_temp, z_temp, test_size=0.75, random_state=42)
        X_un, X_test, y_un, y_test, z_un, z_test = train_test_split(X_rest, y_rest, z_rest, test_size=0.5, random_state=42)

        for ml_method in models_to_run:
            print("\n" + "-" * 60)
            print(f"MODELO: {ml_method}")
            print("-" * 60)
            try:
                base_model = model_training(X_train, y_train, X_val, y_val, ml_method)
            except Exception as e:
                print(f"Falha ao treinar modelo base '{ml_method}' em {dataset_name}: {e}")
                continue

            policies = build_policies()
            for policy in policies:
                print(f"\n>>> Rodando política fixa: {policy.name}")
                try:
                    y_pred, result = run_single_policy(
                        policy, X_train, y_train, z_train,
                        X_val, y_val, z_val, X_test, y_test, z_test,
                        ml_method, base_model,
                    )
                except Exception as e:
                    print(f"  Falha ao rodar política {policy.name}: {e}")
                    continue

                result['dataset_name'] = dataset_name
                result['ml_method'] = ml_method
                all_rows.append(result)
                indiv_frames.append(pd.DataFrame({
                    'dataset_name': dataset_name,
                    'ml_method': ml_method,
                    'tecnica': policy.name,
                    'z': np.asarray(z_test).astype(int),
                    'y_verdadeiro': np.asarray(y_test).astype(int),
                    'y_predito': y_pred,
                }))
                print(f"  Acc={result['test_acc']:.4f}  ΔAcc={result['delta_acc']:+.4f}  "
                      f"Fair={result['fairness_score']:.4f}  ΔFair={result['delta_fair']:+.4f}")

    df = pd.DataFrame(all_rows)
    col_order = [
        'dataset_name', 'ml_method', 'metodo_preproc',
        'test_acc', 'baseline_acc', 'delta_acc',
        'fairness_score', 'baseline_fairness_score', 'delta_fair',
    ]
    col_order = [c for c in col_order if c in df.columns]
    df = df[col_order]
    df.to_csv(out_path, index=False)
    print(f"\n[OUTPUT] Baseline de políticas fixas salvo em:\n  {out_path}")
    print(f"  → {len(df)} linhas (dataset × modelo × política)")

    if indiv_frames:
        indiv_df = pd.concat(indiv_frames, ignore_index=True)
        indiv_df.to_csv(indiv_path, index=False)
        print(f"\n[OUTPUT] Predições por indivíduo salvas em:\n  {indiv_path}")
        print(f"  → {len(indiv_df)} linhas (indivíduo × dataset × modelo × política)")

    # ── Destaque automático: melhor técnica fixa por combinação ────────────
    print("\n" + "=" * 70)
    print("MELHOR TÉCNICA FIXA POR DATASET/MODELO (maior delta_fair, |delta_acc| <= 0.03)")
    print("=" * 70)
    if not df.empty:
        viable = df[df['delta_acc'].abs() <= 0.03]
        if not viable.empty:
            best = viable.loc[viable.groupby(['dataset_name', 'ml_method'])['delta_fair'].idxmax()]
            print(best[['dataset_name', 'ml_method', 'metodo_preproc', 'delta_fair', 'delta_acc']].to_string(index=False))
        else:
            print("Nenhuma política respeitou a restrição de acurácia (acc_floor=3%).")