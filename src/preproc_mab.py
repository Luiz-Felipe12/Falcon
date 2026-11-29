"""
preproc_mab.py
----------------
Módulo que implementa políticas de pré-processamento de dados (SMOTE, Massaging,
DisparateImpactRemover) e um MAB baseado em EXP3 que escolhe qual técnica aplicar
em cada iteração, treinando um modelo sobre o conjunto resultante e usando uma
recompensa baseada em medidas de fairness para atualizar os pesos.

Este arquivo adapta o fluxo de AL existente para que o agente multi-armed bandit
escolha a técnica de pré-processamento em vez de selecionar amostras individuais.

Observações importantes:
- Nem todas as técnicas estão garantidas disponíveis no ambiente (checagens
  com _has_smote e _has_aif360_preproc). Quando ausentes, a política faz no-op.
- A integração completa com alguns preprocessadores do AIF360 requer conversões
  detalhadas entre DataFrame <-> BinaryLabelDataset; aqui optamos por um fallback
  seguro (no-op) quando a conversão/transformação falha.

CORREÇÃO (investigação de baseline vs PreprocMAB):
- A taxa de aprendizado EXP3 (`eta`) foi DESACOPLADA do parâmetro de
  exploração `gamma`. Antes, a atualização de peso usava
  `self.w[arm] *= exp(gamma * x / K)`, o que fazia a velocidade de
  aprendizado decair junto com a exploração — causando convergência
  prematura para braços penalizados por ruído nas primeiras iterações,
  sem chance real de correção depois que gamma atinge o piso (gamma_min).
- Agora `eta` é fixo (ou calculado uma única vez pela fórmula clássica do
  EXP3: eta = sqrt(ln(K) / (K * T))), e a atualização passa a ser
  `self.w[arm] *= exp(eta * x)`, independente do valor atual de gamma.
"""

import numpy as np
from copy import deepcopy
import importlib
import pandas as _pd

# Funções utilitárias do projeto
from utils import model_training, fairness_metrics

# Tenta importar SMOTE do imbalanced-learn; se não disponível, a política SMOTE
# simplesmente não altera os dados (comportamento de fallback).
try:
    spec = importlib.util.find_spec("imblearn.over_sampling")
    if spec is not None:
        mod = importlib.import_module("imblearn.over_sampling")
        SMOTE = getattr(mod, "SMOTE", None)
        _has_smote = SMOTE is not None
    else:
        SMOTE = None
        _has_smote = False
except Exception:
    _has_smote = False

# Tenta importar pré-processadores do AIF360 (Massaging, DisparateImpactRemover)
# e o BinaryLabelDataset. Se não disponíveis, os policies correspondentes farão
# fallback para no-op.
try:
    from aif360.algorithms.preprocessing import Massaging
    from aif360.algorithms.preprocessing import DisparateImpactRemover
    from aif360.datasets import BinaryLabelDataset
    _has_aif360_preproc = True
except Exception:
    _has_aif360_preproc = False


class PreprocPolicy:
    """Classe base para políticas de pré-processamento.

    Cada política implementa `apply(train_data, train_label, train_z, ...)`
    e retorna uma tupla `(train_data, train_label, train_z)` transformada.
    """
    def __init__(self, name):
        self.name = name

    def apply(self, train_data, train_label, train_z, val_data=None, val_label=None, val_z=None):
        # Implementação padrão: não faz nada (no-op).
        return train_data, train_label, train_z


class GroupOversamplePolicy(PreprocPolicy):
    """Superamostragem do grupo protegido minoritário.

    Duplica (com reposição) amostras do grupo com menor representação até
    igualar o count do grupo majoritário. Não requer dependências externas.
    Diretamente endereça o desbalanceamento demográfico que causa unfairness.
    """
    def __init__(self):
        super().__init__('GroupOversample')

    def apply(self, train_data, train_label, train_z, **kwargs):
        X = np.asarray(train_data)
        y = np.asarray(train_label)
        z = np.asarray(train_z)

        unique_z, counts_z = np.unique(z, return_counts=True)
        if len(unique_z) < 2:
            return train_data, train_label, train_z

        max_count = int(np.max(counts_z))
        X_parts, y_parts, z_parts = [X], [y], [z]

        for z_val, count in zip(unique_z, counts_z):
            n_extra = max_count - int(count)
            if n_extra > 0:
                idxs = np.where(z == z_val)[0]
                chosen = np.random.choice(idxs, size=n_extra, replace=True)
                X_parts.append(X[chosen])
                y_parts.append(y[chosen])
                z_parts.append(z[chosen])

        pre = _summarize(X, y, z)
        X_res = np.concatenate(X_parts, axis=0)
        y_res = np.concatenate(y_parts, axis=0)
        z_res = np.concatenate(z_parts, axis=0)
        post = _summarize(X_res, y_res, z_res)
        print(f"GroupOversamplePolicy: {pre['protected_counts']} -> {post['protected_counts']}")
        return X_res, y_res, z_res


class ClassGroupBalancePolicy(PreprocPolicy):
    """Balanceamento por combinação (classe × grupo protegido).

    Para cada combinação (y, z), superamostra até igualar a combinação mais
    frequente. Isso equaliza tanto o desbalanceamento de classes quanto o
    desbalanceamento demográfico dentro de cada classe.
    Não requer dependências externas.
    """
    def __init__(self):
        super().__init__('ClassGroupBalance')

    def apply(self, train_data, train_label, train_z, **kwargs):
        X = np.asarray(train_data)
        y = np.asarray(train_label)
        z = np.asarray(train_z)

        combos = {}
        for yi in np.unique(y):
            for zi in np.unique(z):
                mask = (y == yi) & (z == zi)
                if np.sum(mask) > 0:
                    combos[(int(yi), int(zi))] = np.where(mask)[0]

        if len(combos) < 2:
            return train_data, train_label, train_z

        max_count = max(len(v) for v in combos.values())
        X_parts, y_parts, z_parts = [X], [y], [z]

        for (yi, zi), idxs in combos.items():
            n_extra = max_count - len(idxs)
            if n_extra > 0:
                chosen = np.random.choice(idxs, size=n_extra, replace=True)
                X_parts.append(X[chosen])
                y_parts.append(np.full(n_extra, yi, dtype=y.dtype))
                z_parts.append(np.full(n_extra, zi, dtype=z.dtype))

        pre = _summarize(X, y, z)
        X_res = np.concatenate(X_parts, axis=0)
        y_res = np.concatenate(y_parts, axis=0)
        z_res = np.concatenate(z_parts, axis=0)
        post = _summarize(X_res, y_res, z_res)
        print(f"ClassGroupBalancePolicy: {pre['class_counts']}/{pre['protected_counts']} -> {post['class_counts']}/{post['protected_counts']}")
        return X_res, y_res, z_res


def _summarize(X, y, z):
    """Retorna estatísticas simples para debug: counts por classe, por grupo
    protegido e taxa positiva por grupo."""
    X = np.asarray(X)
    y = np.asarray(y)
    z = np.asarray(z)
    unique_y, counts_y = np.unique(y, return_counts=True)
    unique_z, counts_z = np.unique(z, return_counts=True)
    pos_rate_by_z = {}
    for val in unique_z:
        mask = (z == val)
        if np.sum(mask) == 0:
            pos_rate_by_z[val] = None
        else:
            pos_rate_by_z[val] = float(np.mean(y[mask]))
    return {
        'n_samples': len(y),
        'class_counts': dict(zip(unique_y.tolist(), counts_y.tolist())),
        'protected_counts': dict(zip(unique_z.tolist(), counts_z.tolist())),
        'pos_rate_by_protected': pos_rate_by_z
    }


class SampleWeightPolicy(PreprocPolicy):
    """Treina com pesos por amostra inversamente proporcionais ao grupo.

    Não altera os dados. Em vez disso, devolve os dados originais marcados com
    um array `sample_weight` que será utilizado por `model_training` ao chamar
    `fit`. Amostras do grupo minoritário recebem peso maior, forçando o modelo
    a priorizar esses exemplos durante o gradiente — sem gerar dados sintéticos.

    Esquema de pesos (inverse-frequency):
        w_i = n_total / (n_grupos * count(z == z_i))
    Grupo com metade das amostras do outro terá dobro do peso.
    """
    def __init__(self):
        super().__init__('SampleWeight')
        self._last_weights = None  # exposto para debug

    def apply(self, train_data, train_label, train_z, **kwargs):
        X = np.asarray(train_data)
        y = np.asarray(train_label)
        z = np.asarray(train_z)

        unique_z, counts_z = np.unique(z, return_counts=True)
        n_total = len(z)
        n_groups = len(unique_z)

        weights = np.ones(n_total)
        for z_val, count in zip(unique_z, counts_z):
            w = n_total / (n_groups * count)
            weights[z == z_val] = w

        self._last_weights = weights
        grupo_pesos = {int(zv): round(float(n_total / (n_groups * c)), 4) for zv, c in zip(unique_z, counts_z)}
        print(f"SampleWeightPolicy: grupo_pesos={grupo_pesos}")
        # Retorna dados inalterados; os pesos são passados via atributo
        return X, y, z

    def model_training_with_weights(self, x_train, y_train, val_data, val_label, ml_method):
        """Versão de model_training que injeta os pesos calculados em `apply`."""
        from utils import model_training as _mt
        return _mt(x_train, y_train, val_data, val_label, ml_method,
                   sample_weight=self._last_weights)


class ReweighingCellPolicy(PreprocPolicy):
    """Treino ponderado por célula (y, z) no estilo reweighing.

    Usa pesos: w(y,z) = P(y)P(z)/P(y,z), que aproximam independência entre
    target e atributo protegido no risco empírico, frequentemente com menor
    perda de acurácia do que oversampling agressivo.
    """
    def __init__(self):
        super().__init__('ReweighingCell')
        self._last_weights = None

    def apply(self, train_data, train_label, train_z, **kwargs):
        X = np.asarray(train_data)
        y = np.asarray(train_label)
        z = np.asarray(train_z)

        n = float(len(y))
        if n <= 0:
            self._last_weights = None
            return X, y, z

        unique_y = np.unique(y)
        unique_z = np.unique(z)
        p_y = {int(yi): float(np.mean(y == yi)) for yi in unique_y}
        p_z = {int(zi): float(np.mean(z == zi)) for zi in unique_z}

        weights = np.ones(len(y), dtype=float)
        cell_debug = {}
        for yi in unique_y:
            for zi in unique_z:
                mask = (y == yi) & (z == zi)
                p_yz = float(np.mean(mask))
                if p_yz <= 0:
                    continue
                w = (p_y[int(yi)] * p_z[int(zi)]) / p_yz
                weights[mask] = w
                cell_debug[(int(yi), int(zi))] = round(w, 4)

        # Normalização para média=1 melhora estabilidade numérica.
        mean_w = float(np.mean(weights))
        if mean_w > 0:
            weights = weights / mean_w

        self._last_weights = weights
        print(f"ReweighingCellPolicy: cell_weights={cell_debug}")
        return X, y, z

    def model_training_with_weights(self, x_train, y_train, val_data, val_label, ml_method):
        from utils import model_training as _mt
        return _mt(x_train, y_train, val_data, val_label, ml_method,
                   sample_weight=self._last_weights)


class FairPositiveOversamplePolicy(PreprocPolicy):
    """Superamostragem cirúrgica da célula (grupo_minoritário, y=1).

    Objetivo: igualar a taxa positiva (Pr(y=1|z)) entre grupos protegidos.
    É a técnica mais direta para reduzir o DP gap:

    1. Identifica o grupo com menor taxa positiva (grupo desfavorecido)
    2. Calcula quantas amostras positivas faltam para igualar ao outro grupo
    3. Superamostra (com reposição) apenas nessa célula

    Não altera amostras negativas nem o grupo majoritário — preserva acurácia.
    """
    def __init__(self):
        super().__init__('FairPositiveOversample')

    def apply(self, train_data, train_label, train_z, **kwargs):
        X = np.asarray(train_data)
        y = np.asarray(train_label)
        z = np.asarray(train_z)

        unique_z = np.unique(z)
        if len(unique_z) < 2:
            return train_data, train_label, train_z

        # taxa positiva por grupo
        pos_rates = {}
        for zv in unique_z:
            mask = (z == zv)
            pos_rates[int(zv)] = float(np.mean(y[mask])) if np.sum(mask) > 0 else 0.0

        # grupo desfavorecido = menor taxa positiva
        z_disadv = min(pos_rates, key=pos_rates.get)
        z_adv    = max(pos_rates, key=pos_rates.get)
        target_rate = pos_rates[z_adv]
        current_rate = pos_rates[z_disadv]

        if target_rate <= current_rate or target_rate <= 0:
            print(f"FairPositiveOversamplePolicy: grupos já equilibrados ({pos_rates}), no-op")
            return train_data, train_label, train_z

        # quantas amostras positivas adicionar
        n_disadv = int(np.sum(z == z_disadv))
        n_pos_current = int(np.sum((z == z_disadv) & (y == 1)))
        # Pr(y=1|z_disadv) = n_pos / n_disadv = target_rate
        # → n_pos_target = target_rate * n_disadv
        n_pos_target = int(np.round(target_rate * n_disadv))
        n_extra = n_pos_target - n_pos_current

        if n_extra <= 0:
            print(f"FairPositiveOversamplePolicy: nada a adicionar, no-op")
            return train_data, train_label, train_z

        # índices da célula (z_disadv, y=1)
        cell_idxs = np.where((z == z_disadv) & (y == 1))[0]
        if len(cell_idxs) == 0:
            print(f"FairPositiveOversamplePolicy: sem positivos no grupo {z_disadv}, no-op")
            return train_data, train_label, train_z

        # limitar para não inflar demais (no máximo dobrar o grupo)
        n_extra = min(n_extra, n_disadv)
        chosen = np.random.choice(cell_idxs, size=n_extra, replace=True)

        X_res = np.concatenate([X, X[chosen]], axis=0)
        y_res = np.concatenate([y, y[chosen]], axis=0)
        z_res = np.concatenate([z, z[chosen]], axis=0)

        new_rate = float(np.mean(y_res[z_res == z_disadv]))
        print(f"FairPositiveOversamplePolicy: Pr(y=1|z={z_disadv}) {current_rate:.3f} -> {new_rate:.3f} "
              f"(alvo={target_rate:.3f}) | +{n_extra} amostras")
        return X_res, y_res, z_res


class FairDualOversamplePolicy(PreprocPolicy):
    """Ajusta DP pelos dois lados para reduzir gap mais rápido.

    Estratégia:
    - adiciona positivos no grupo com menor Pr(y=1|z)
    - adiciona negativos no grupo com maior Pr(y=1|z)

    O alvo é a média entre as duas taxas atuais e há limite de expansão por
    grupo para conter perda de acurácia.
    """
    def __init__(self, max_expand_ratio=0.5):
        super().__init__('FairDualOversample')
        self.max_expand_ratio = float(max_expand_ratio)

    def apply(self, train_data, train_label, train_z, **kwargs):
        X = np.asarray(train_data)
        y = np.asarray(train_label)
        z = np.asarray(train_z)

        unique_z = np.unique(z)
        if len(unique_z) < 2:
            return train_data, train_label, train_z

        rates = {}
        counts = {}
        pos_counts = {}
        for zv in unique_z:
            mask = (z == zv)
            counts[int(zv)] = int(np.sum(mask))
            pos_counts[int(zv)] = int(np.sum(mask & (y == 1)))
            rates[int(zv)] = float(np.mean(y[mask])) if counts[int(zv)] > 0 else 0.0

        z_disadv = min(rates, key=rates.get)
        z_adv = max(rates, key=rates.get)
        r_disadv = rates[z_disadv]
        r_adv = rates[z_adv]

        if r_adv <= r_disadv:
            return train_data, train_label, train_z

        target = 0.5 * (r_disadv + r_adv)
        n_disadv = counts[z_disadv]
        n_adv = counts[z_adv]
        p_disadv = pos_counts[z_disadv]
        p_adv = pos_counts[z_adv]

        # (p_disadv + x) / (n_disadv + x) ~= target
        denom = max(1e-9, 1.0 - target)
        x_pos_disadv = int(np.ceil(max(0.0, (target * n_disadv - p_disadv) / denom)))
        # p_adv / (n_adv + x) ~= target
        x_neg_adv = int(np.ceil(max(0.0, (p_adv / max(target, 1e-9)) - n_adv)))

        cap_disadv = int(np.ceil(self.max_expand_ratio * n_disadv))
        cap_adv = int(np.ceil(self.max_expand_ratio * n_adv))
        x_pos_disadv = min(x_pos_disadv, cap_disadv)
        x_neg_adv = min(x_neg_adv, cap_adv)

        idx_pos_disadv = np.where((z == z_disadv) & (y == 1))[0]
        idx_neg_adv = np.where((z == z_adv) & (y == 0))[0]

        X_parts, y_parts, z_parts = [X], [y], [z]
        if x_pos_disadv > 0 and len(idx_pos_disadv) > 0:
            c = np.random.choice(idx_pos_disadv, size=x_pos_disadv, replace=True)
            X_parts.append(X[c])
            y_parts.append(y[c])
            z_parts.append(z[c])

        if x_neg_adv > 0 and len(idx_neg_adv) > 0:
            c = np.random.choice(idx_neg_adv, size=x_neg_adv, replace=True)
            X_parts.append(X[c])
            y_parts.append(y[c])
            z_parts.append(z[c])

        if len(X_parts) == 1:
            print("FairDualOversamplePolicy: sem células válidas para ajuste, no-op")
            return train_data, train_label, train_z

        X_res = np.concatenate(X_parts, axis=0)
        y_res = np.concatenate(y_parts, axis=0)
        z_res = np.concatenate(z_parts, axis=0)

        def _rate(arr_y, arr_z, zv):
            m = (arr_z == zv)
            return float(np.mean(arr_y[m])) if np.sum(m) > 0 else 0.0

        new_disadv = _rate(y_res, z_res, z_disadv)
        new_adv = _rate(y_res, z_res, z_adv)
        print(
            "FairDualOversamplePolicy: "
            f"z{z_disadv} {r_disadv:.3f}->{new_disadv:.3f}, "
            f"z{z_adv} {r_adv:.3f}->{new_adv:.3f} "
            f"| +pos_disadv={x_pos_disadv}, +neg_adv={x_neg_adv}"
        )
        return X_res, y_res, z_res


class SMOTEPolicy(PreprocPolicy):
    """Aplica SMOTE para balanceamento de classes.

    Observações:
    - SMOTE atua somente sobre `X` e `y`. Precisamos reconstruir/estimar o vetor
      `z` (atributo protegido) para as amostras sintetizadas. Aqui usamos uma
      heurística simples: copiar/repetir valores de `z` dos exemplos da mesma
      classe original.
    - Se `imblearn` não estiver instalado, faz no-op.
    """
    def __init__(self):
        super().__init__('SMOTE')

    def apply(self, train_data, train_label, train_z, **kwargs):
        if not _has_smote:
            # fallback seguro
            return train_data, train_label, train_z

        # imprimir resumo pré
        pre = _summarize(train_data, train_label, train_z)
        print(f"SMOTEPolicy: before n={pre['n_samples']}, class_counts={pre['class_counts']}, protected={pre['protected_counts']}, pos_rate_by_protected={pre['pos_rate_by_protected']}")

        sm = SMOTE()
        X_res, y_res = sm.fit_resample(train_data, train_label)

        # Se SMOTE não alterou o tamanho, mantemos z
        if len(y_res) == len(train_label):
            z_res = train_z
        else:
            # Heurística simples para atribuir `z` às amostras sintetizadas:
            # para cada classe y, repetimos os valores originais de z na mesma
            # proporção. Não é perfeita, mas é um compromisso prático.
            z_res = np.zeros_like(y_res)
            for val in np.unique(y_res):
                mask = (y_res == val)
                orig = train_z[train_label == val]
                if len(orig) == 0:
                    z_res[mask] = 0
                else:
                    z_res[mask] = np.resize(orig, np.sum(mask))

        post = _summarize(X_res, y_res, z_res)
        print(f"SMOTEPolicy: after n={post['n_samples']}, class_counts={post['class_counts']}, protected={post['protected_counts']}, pos_rate_by_protected={post['pos_rate_by_protected']}")
        return X_res, y_res, z_res


class MassagingPolicy(PreprocPolicy):
    """Stub para Massaging (AIF360).

    Nota: o pipeline completo do Massaging no AIF360 exige criar um
    BinaryLabelDataset a partir de um DataFrame, executar o algoritmo e
    reconverter. Aqui fazemos uma tentativa mínima; em caso de falha, retornamos
    os dados originais (no-op). Isso mantém robustez do experimento quando o
    ambiente não tem todas as dependências ou formatos necessários.
    """
    def __init__(self):
        super().__init__('Massaging')

    def apply(self, train_data, train_label, train_z, val_data=None, val_label=None, val_z=None):
        if not _has_aif360_preproc:
            return train_data, train_label, train_z

        # A implementação completa exigiria conversões detalhadas; aqui usamos
        # um fallback seguro para evitar que a falta de infraestrutura quebre
        # a execução do experimento.
        try:
            pre = _summarize(train_data, train_label, train_z)
            print(f"MassagingPolicy: before n={pre['n_samples']}, class_counts={pre['class_counts']}, protected={pre['protected_counts']}, pos_rate_by_protected={pre['pos_rate_by_protected']}")

            # converter para DataFrame / BinaryLabelDataset
            X = np.asarray(train_data)
            y = np.asarray(train_label)
            z = np.asarray(train_z)
            df_cols = [f'f{i}' for i in range(X.shape[1])]
            import pandas as pd
            df = pd.DataFrame(X, columns=df_cols)
            df['label'] = y
            df['protected'] = z

            bld = BinaryLabelDataset(df=df, label_names=['label'], protected_attribute_names=['protected'])

            # detectar valores privilegiados / não privilegiados (assumindo binário)
            unique_z = np.unique(z)
            if len(unique_z) >= 2:
                privileged_val = int(np.max(unique_z))
                unprivileged_val = int(np.min(unique_z))
            else:
                privileged_val = int(unique_z[0])
                unprivileged_val = privileged_val

            privileged_groups = [{ 'protected': privileged_val }]
            unprivileged_groups = [{ 'protected': unprivileged_val }]

            mass = Massaging(privileged_groups=privileged_groups, unprivileged_groups=unprivileged_groups)
            bld_repaired = mass.fit_transform(bld)
            df_rep = bld_repaired.convert_to_dataframe()[0]
            X_rep = df_rep[df_cols].to_numpy()
            y_rep = df_rep['label'].to_numpy()
            z_rep = df_rep['protected'].to_numpy()

            post = _summarize(X_rep, y_rep, z_rep)
            print(f"MassagingPolicy: after n={post['n_samples']}, class_counts={post['class_counts']}, protected={post['protected_counts']}, pos_rate_by_protected={post['pos_rate_by_protected']}")
            return X_rep, y_rep, z_rep
        except Exception as e:
            print(f"MassagingPolicy: failed ({e}), falling back to no-op")
            return train_data, train_label, train_z


class DIRPolicy(PreprocPolicy):
    """Aplica DisparateImpactRemover do AIF360 quando possível.

    Converte o `train_data` para DataFrame + BinaryLabelDataset, aplica o
    reparo e reconstrói arrays numpy. Se algo falhar, retorna dados inalterados.
    """
    def __init__(self):
        super().__init__('DisparateImpactRemover')

    def apply(self, train_data, train_label, train_z, val_data=None, val_label=None, val_z=None):
        if not _has_aif360_preproc:
            return train_data, train_label, train_z

        try:
            # Converter para DataFrame para usar AIF360
            X = np.asarray(train_data)
            y = np.asarray(train_label)
            df_cols = [f'f{i}' for i in range(X.shape[1])]
            import pandas as pd
            df = pd.DataFrame(X, columns=df_cols)
            df['label'] = y
            df['protected'] = train_z
            pre = _summarize(X, y, train_z)
            print(f"DIRPolicy: before n={pre['n_samples']}, class_counts={pre['class_counts']}, protected={pre['protected_counts']}, pos_rate_by_protected={pre['pos_rate_by_protected']}")

            bld = BinaryLabelDataset(df=df, label_names=['label'], protected_attribute_names=['protected'])
            dirp = DisparateImpactRemover(repair_level=1.0)
            bld_repaired = dirp.fit_transform(bld)
            df_rep = bld_repaired.convert_to_dataframe()[0]
            X_rep = df_rep[df_cols].to_numpy()
            y_rep = df_rep['label'].to_numpy()
            z_rep = df_rep['protected'].to_numpy()

            post = _summarize(X_rep, y_rep, z_rep)
            print(f"DIRPolicy: after n={post['n_samples']}, class_counts={post['class_counts']}, protected={post['protected_counts']}, pos_rate_by_protected={post['pos_rate_by_protected']}")
            return X_rep, y_rep, z_rep
        except Exception:
            # Em caso de qualquer erro de conversão/execução, fazemos no-op
            return train_data, train_label, train_z


class PreprocMAB:
    """MAB (EXP3) que escolhe uma técnica de pré-processamento a cada iteração.

    Fluxo resumido:
    1. Calcula distribuição de seleção `p` a partir dos pesos `w` (EXP3).
    2. Seleciona uma política (braço) e aplica ao `train_data` atual.
    3. Treina um modelo novo sobre os dados pré-processados.
    4. Calcula recompensa baseada em fairness (comparando com `prev_model`).
    5. Atualiza os pesos `w` via atualização EXP3 usando estimador de importância,
       com taxa de aprendizado `eta` FIXA (desacoplada de `gamma`).

    Parâmetros importantes do construtor:
    - `train_data, train_label, train_z`: conjunto atualmente rotulado (será
      atualizado pelo MAB quando uma política modificar os dados).
    - `un_data, un_label, un_z`: conjunto não rotulado (mantido para compatibilidade
      com o resto do framework, não usado diretamente aqui).
    - `val_data, val_label, val_z`: conjunto de validação usado para calcular a
      recompensa de fairness.
    - `ml_method`: string que indica o tipo de modelo (ex.: 'lr' ou 'nn') para
      passar para `model_training` do projeto.
    - `eta`: taxa de aprendizado EXP3, FIXA durante toda a execução. Se None,
      é calculada automaticamente pela fórmula clássica do EXP3:
          eta = sqrt(ln(K) / (K * n_iters_estimate))
      Use um valor explícito se quiser reproduzir resultados de forma
      determinística independente do número de braços disponíveis no ambiente
      (K varia conforme aif360/imblearn estarem instalados ou não).
    - `n_iters_estimate`: usado apenas para calcular o `eta` automático quando
      `eta=None`. Deve corresponder ao número de iterações que você pretende
      rodar (ex.: 500), para que a magnitude de atualização de peso seja
      adequada à duração total do experimento.
    """
    def __init__(self, train_data, train_label, train_z, un_data, un_label, un_z, val_data, val_label, val_z, ml_method,
                 gamma_init=0.5, gamma_min=0.05, gamma_decay=0.992, reward_lambda=0.3, acc_floor=0.01,
                 fairness_target=0.98, fairness_focus=2.0, eta=None, n_iters_estimate=500):
        self.train_data = deepcopy(train_data)
        self.train_label = deepcopy(train_label)
        self.train_z = deepcopy(train_z)
        self.un_data = deepcopy(un_data)
        self.un_label = deepcopy(un_label)
        self.un_z = deepcopy(un_z)
        self.val_data = val_data
        self.val_label = val_label
        self.val_z = val_z
        self.ml_method = ml_method

        # Lista de políticas disponíveis.
        # Ordem por mecanismo de ação:
        #   1. SampleWeight          — pesos no treino (sem alterar dados)
        #   2. FairPositiveOversample — superamostra (grupo_min, y=1) cirurgicamente
        #   3. GroupOversample        — equaliza tamanho dos grupos
        #   4. ClassGroupBalance      — equaliza todas as combinações (classe × grupo)
        #   5. SMOTE                  — gera amostras sintéticas (se imblearn instalado)
        #   6. Massaging              — modifica labels (se aif360 instalado)
        #   7. DIR                    — repara features (se aif360 instalado)
        #   8. None                   — baseline sem pré-processamento
        self.policies = [
            SampleWeightPolicy(),
            ReweighingCellPolicy(),
            FairPositiveOversamplePolicy(),
            FairDualOversamplePolicy(),
            GroupOversamplePolicy(),
            ClassGroupBalancePolicy(),
        ]
        if _has_smote:
            self.policies.append(SMOTEPolicy())
        if _has_aif360_preproc:
            self.policies.extend([MassagingPolicy(), DIRPolicy()])
        # Mantém braço baseline explícito para preservar lógica do MAB.
        self.policies.append(PreprocPolicy('None'))
        self.K = len(self.policies)
        self.w = np.ones(self.K)  # pesos iniciais
        # Gamma decrescente: começa com exploração alta e vai reduzindo.
        # gamma_init: taxa de exploração inicial (0.5 = 50% aleatório)
        # gamma_min:  piso mínimo de exploração (nunca para de explorar)
        # gamma_decay: fator multiplicativo por iteração (< 1)
        # Após N iterações: gamma = max(gamma_min, gamma_init * gamma_decay^N)
        # Exemplo com defaults (N=500): 0.5 * 0.992^500 ≈ 0.018 → capped em 0.05
        #
        # IMPORTANTE: gamma controla EXCLUSIVAMENTE a taxa de exploração
        # (mistura com distribuição uniforme). Ele NÃO é mais usado para
        # escalar a atualização de peso EXP3 — essa responsabilidade agora é
        # do parâmetro `eta`, fixo (ver abaixo). Esse desacoplamento evita que
        # o aprendizado "congele" junto com a exploração nas iterações finais.
        self.gamma_init = gamma_init
        self.gamma_min = gamma_min
        self.gamma_decay = gamma_decay
        self.gamma = gamma_init  # gamma atual (atualizado a cada iteração)
        self.iter = 0

        # CORREÇÃO: taxa de aprendizado EXP3 fixa, independente de `gamma`.
        # Fórmula clássica (Auer et al., 2002 / Bubeck & Cesa-Bianchi, 2012):
        #     eta = sqrt(ln(K) / (K * T))
        # onde T é o número de iterações planejado. Se não especificado
        # explicitamente, usa `n_iters_estimate` como proxy de T.
        if eta is not None:
            self.eta = float(eta)
        else:
            self.eta = float(np.sqrt(np.log(max(self.K, 2)) / (self.K * max(n_iters_estimate, 1))))
        print(f"PreprocMAB: K={self.K} braços | eta (fixo) = {self.eta:.6f} | "
              f"gamma_init={gamma_init}, gamma_min={gamma_min}, gamma_decay={gamma_decay}")

        # variáveis auxiliares usadas para normalizar/monitorar recompensas
        self.max_val = 0
        self.max = 1
        # peso que penaliza mudanças na acurácia (Δfairness - lambda * Δaccuracy)
        self.reward_lambda = reward_lambda
        self.fairness_target = float(fairness_target)
        self.fairness_focus = float(fairness_focus)
        # acc_floor: perda máxima de acurácia tolerada sem penalidade.
        # Se uma política perder mais que acc_floor de acurácia, o ganho de
        # fairness é multiplicado por um fator de penalidade calculado pela
        # expressão usada em `cal_reward` (penalty = max(0.0, 1.0 + (delta_acc +
        # acc_floor) / acc_floor)). Na implementação atual esse fator atinge
        # 0 quando a perda de acurácia chega a 2 * acc_floor (i.e. perda =
        # -2 * acc_floor). Mantemos acc_floor como parâmetro de tolerância
        # (ex.: acc_floor=0.01 corresponde a 1% de tolerância), mas observe que
        # a penalidade completa (fator 0) ocorre em perdas maiores que isso.
        # Isso impede que o MAB aprenda políticas que destroem acurácia.
        self.acc_floor = acc_floor
        # armazena métricas da última chamada a cal_reward para logging/exame
        self.last_metrics = {}
        # CORREÇÃO 1: guardar cópia dos dados originais de treino para que cada
        # política seja avaliada SEMPRE sobre a mesma base, evitando que o sinal
        # de recompensa se esgote nas primeiras iterações.
        self._base_train_data = deepcopy(train_data)
        self._base_train_label = deepcopy(train_label)
        self._base_train_z = deepcopy(train_z)

    def cal_reward(self, model, prev_model):
        """Calcula a recompensa como diferença da métrica de fairness entre o
        modelo atual e o anterior, no conjunto de validação.

        Atualmente usa a métrica 'DP' (demographic parity) por padrão — isso
        pode ser parametrizado se necessário.
        """
        value, _ = fairness_metrics(model, self.val_data, self.val_label, self.val_z, "DP")
        prev_value, _ = fairness_metrics(prev_model, self.val_data, self.val_label, self.val_z, "DP")
        # fairness_metrics retorna fairness_score (1 - gap), ou seja,
        # valor MAIOR significa modelo MAIS justo.
        # Logo, melhoria de fairness deve ser positiva quando o novo score sobe.
        delta_fair = value - prev_value

        # Bônus por progresso em direção a uma meta de justiça absoluta.
        # Quando ainda estamos abaixo da meta, ganhos de fairness são ampliados.
        prev_gap = max(0.0, self.fairness_target - prev_value)
        curr_gap = max(0.0, self.fairness_target - value)
        gap_reduction = prev_gap - curr_gap

        # diferença de acurácia no conjunto de validação (positivo = melhora)
        try:
            val_acc = model.score(self.val_data, self.val_label)
            prev_acc = prev_model.score(self.val_data, self.val_label)
            delta_acc = val_acc - prev_acc
        except Exception:
            delta_acc = 0.0

        # Recompensa combinada com constraint de acurácia:
        # - ganho de fairness é penalizado multiplicativamente se a política
        #   perder mais que acc_floor de acurácia
        # - dentro da tolerância (|perda| <= acc_floor): sem penalidade
        # - além da tolerância: fator cai linearmente até 0
        fair_term = delta_fair + self.fairness_focus * gap_reduction
        if delta_acc < -self.acc_floor:
            # penalidade proporcional ao excesso de perda de acurácia
            penalty = max(0.0, 1.0 + (delta_acc + self.acc_floor) / self.acc_floor)
            raw = fair_term * penalty + self.reward_lambda * delta_acc
        else:
            raw = fair_term + self.reward_lambda * delta_acc

        # salvar métricas para consumo externo (script de execução, logs)
        self.last_metrics = {
            'delta_fair': float(delta_fair),
            'delta_acc': float(delta_acc),
            'fairness_score': float(value),
            'fairness_target_gap_reduction': float(gap_reduction),
            'raw': float(raw)
        }

        # CORREÇÃO 2: atualizar self.max com o maior valor bruto observado para
        # que a normalização seja adaptativa em vez de estática (sempre = 1).
        if raw > self.max_val:
            self.max_val = raw
        if self.max_val > 0:
            self.max = self.max_val

        # normalizar reward (pequeno epsilon para estabilidade)
        reward = raw / max(1e-12, self.max)

        # logs rápidos para diagnóstico
        print(
            "cal_reward: "
            f"fair={value:.6f}, delta_fair={delta_fair:.6f}, "
            f"gap_red={gap_reduction:.6f}, delta_acc={delta_acc:.6f}, "
            f"lambda={self.reward_lambda:.3f}, raw={raw:.6f}, reward_norm={reward:.6f}"
        )
        return max(0.0, reward)

    def make_query(self, prev_model, num_examples=None):
        """Executa uma iteração do MAB:

        - seleciona uma política pela distribuição p (EXP3 + mistura uniforme
          controlada por `gamma`),
        - treina um modelo com `model_training` e calcula a recompensa,
        - atualiza os pesos EXP3 usando `eta` FIXO (não mais escalado por
          `gamma`) e substitui `self.train_*` pelo conjunto pré-processado.

        Retorna o `model` treinado sobre os dados pré-processados.
        """
        self.iter += 1
        # Decair gamma a cada iteração: muita exploração no início,
        # convergência gradual para o melhor braço ao longo das iterações.
        # NOTA: gamma agora afeta APENAS a probabilidade de exploração `p`,
        # não a magnitude da atualização de peso (ver CORREÇÃO abaixo).
        self.gamma = max(self.gamma_min, self.gamma_init * (self.gamma_decay ** self.iter))
        p = (1 - self.gamma) * (self.w / np.sum(self.w)) + self.gamma / self.K
        arm = np.random.choice(np.arange(self.K), p=p)
        policy = self.policies[arm]

        # log: política escolhida nesta iteração (útil para debug/monitoramento)
        print(f"PreprocMAB: selected policy {policy.name} (arm={arm})")

        # CORREÇÃO 1: aplicar a política SEMPRE sobre os dados originais para que
        # o sinal de recompensa (Δfairness) seja comparável entre todas as iterações.
        new_X, new_y, new_z = policy.apply(
            self._base_train_data, self._base_train_label, self._base_train_z,
            val_data=self.val_data, val_label=self.val_label, val_z=self.val_z
        )

        # treina modelo sobre os dados pré-processados.
        # SampleWeightPolicy não altera os dados mas calcula pesos por amostra
        # que devem ser passados ao fit() — usa o método especializado da política.
        if hasattr(policy, 'model_training_with_weights') and getattr(policy, '_last_weights', None) is not None:
            model = policy.model_training_with_weights(
                new_X, new_y, self.val_data, self.val_label, self.ml_method)
        else:
            model = model_training(new_X, new_y, self.val_data, self.val_label, self.ml_method)
        reward = self.cal_reward(model, prev_model)
        print(f"PreprocMAB: numeric reward={reward:.6f}")

        # estimador de importância (EXP3 clássico)
        x = reward / max(p[arm], 1e-12)
        old_w = float(self.w[arm])

        # CORREÇÃO PRINCIPAL: usa `self.eta` (FIXO) em vez de `self.gamma`
        # (que decai) para escalar a atualização de peso. Antes:
        #     self.w[arm] = self.w[arm] * np.exp(self.gamma * x / self.K)
        # Isso fazia a velocidade de aprendizado cair junto com a exploração,
        # "congelando" o MAB em torno dos braços escolhidos nas primeiras
        # iterações (quando gamma ainda era alto e a estimativa de reward
        # mais ruidosa), sem chance real de correção depois.
        self.w[arm] = self.w[arm] * np.exp(self.eta * x)

        # CORREÇÃO 3: normalizar pesos para evitar divergência numérica em centenas
        # de iterações (pesos equivalentes a w/max(w), escala relativa preservada).
        self.w = self.w / np.max(self.w)

        print(f"PreprocMAB: updated weight for arm {arm}: {old_w:.6f} -> {self.w[arm]:.6f} (eta={self.eta:.6f})")
        print(f"PreprocMAB: gamma={self.gamma:.4f} | all weights (normalized): {self.w}")

        # O conjunto de treino interno agora é o resultado da política selecionada,
        # mas a BASE original permanece inalterada para a próxima iteração.
        self.train_data, self.train_label, self.train_z = new_X, new_y, new_z

        # expor última ação e métricas para logging externo
        self.last_action = {
            'arm': int(arm),
            'policy': policy.name,
            'p': float(p[arm]),
            'old_weight': float(old_w),
            'new_weight': float(self.w[arm]),
            'gamma': float(self.gamma),
            'eta': float(self.eta),
        }

        return model