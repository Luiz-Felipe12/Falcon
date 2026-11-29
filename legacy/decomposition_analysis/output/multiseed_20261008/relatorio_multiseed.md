# Decomposição Δw/Δb com múltiplas sementes

Fonte: `output/multiseed_20261008`. Benefício de Speicher b = ŷ − y + 1, GE α=2. Diferenças sempre PAREADAS (técnica − None na mesma semente). Células: média [IC 95% bootstrap percentil, 10.000 reamostragens]; **\*** = significativo (Wilcoxon pareado bicaudal, Holm sobre todas as comparações da fase, α=0,05).

## Fase 1 — grupos binários (RAC1P ≠ 1)

Sementes: 20 | testes na família de Holm: 96 | max |F − (Δw+Δb)| = 7.5e-15

### Baseline None (média entre sementes)

| dataset_name | ml_method | n_seeds | delta_b_mean | delta_b_sd | delta_w_mean | benefit_gap_mean | frac_benefit_gap_neg | dp_gap_mean |
|---|---|---|---|---|---|---|---|---|
| employment | lr | 20 | 1.652e-04 | 2.252e-04 | 9.773e-02 | 2.593e-02 | 0.25 | 1.984e-02 |
| employment | xgb | 20 | 5.766e-05 | 6.860e-05 | 9.062e-02 | 7.407e-03 | 0.40 | 1.316e-03 |
| income | lr | 20 | 1.771e-04 | 2.206e-04 | 1.104e-01 | -2.446e-02 | 0.85 | -1.158e-01 |
| income | xgb | 20 | 1.321e-04 | 1.802e-04 | 1.005e-01 | -2.281e-02 | 0.80 | -1.141e-01 |

### Diferenças pareadas vs None

| dataset_name | ml_method | tecnica | diff_delta_b | diff_delta_w | diff_abs_benefit_gap | diff_abs_dp_gap | diff_acc |
|---|---|---|---|---|---|---|---|
| employment | lr | ClassGroupBalance | -8.62e-05 [-1.43e-04, -3.60e-05] | -7.29e-03 [-8.62e-03, -6.03e-03] **\*** | -1.06e-02 [-1.74e-02, -4.34e-03] | -7.59e-03 [-1.39e-02, -2.03e-03] | -2.80e-03 [-4.60e-03, -1.05e-03] |
| employment | lr | FairDualOversample | -4.83e-05 [-9.41e-05, -8.45e-06] | -1.10e-04 [-6.42e-04, +4.10e-04] | -5.57e-03 [-1.15e-02, +1.55e-04] | -3.84e-03 [-9.60e-03, +1.53e-03] | -2.50e-04 [-1.18e-03, +6.67e-04] |
| employment | lr | FairPositiveOversample | -3.51e-05 [-6.71e-05, -7.86e-06] | -1.20e-03 [-1.89e-03, -6.09e-04] | -3.35e-03 [-6.91e-03, +1.54e-04] | -3.16e-03 [-6.68e-03, +1.32e-04] | -1.50e-04 [-9.67e-04, +7.00e-04] |
| employment | lr | GroupOversample | +4.73e-06 [-2.00e-05, +2.89e-05] | -2.96e-04 [-8.86e-04, +3.05e-04] | +1.29e-03 [-2.61e-03, +5.42e-03] | +3.50e-05 [-3.78e-03, +3.86e-03] | -1.03e-03 [-2.15e-03, +8.33e-05] |
| employment | lr | ReweighingCell | -4.60e-05 [-8.96e-05, -7.42e-06] | +1.56e-04 [-2.15e-04, +5.39e-04] | -5.42e-03 [-1.13e-02, +3.86e-04] | -3.48e-03 [-9.09e-03, +1.71e-03] | -5.00e-04 [-1.33e-03, +2.83e-04] |
| employment | lr | SampleWeight | +5.61e-06 [-4.35e-06, +1.82e-05] | +2.09e-05 [-5.05e-04, +5.47e-04] | +6.73e-04 [-7.17e-04, +2.18e-03] | +1.87e-04 [-1.39e-03, +1.96e-03] | -1.03e-03 [-2.20e-03, +6.71e-05] |
| employment | xgb | ClassGroupBalance | -2.13e-05 [-4.68e-05, +4.39e-07] | -2.50e-03 [-3.13e-03, -1.83e-03] **\*** | -3.68e-03 [-8.12e-03, +6.33e-04] | +4.79e-05 [-3.76e-03, +3.91e-03] | -6.67e-05 [-1.22e-03, +1.17e-03] |
| employment | xgb | FairDualOversample | -5.10e-06 [-2.05e-05, +9.13e-06] | -6.26e-04 [-1.21e-03, -1.56e-05] | -9.02e-04 [-4.65e-03, +2.58e-03] | -1.45e-03 [-5.13e-03, +2.04e-03] | +7.67e-04 [-2.00e-04, +1.78e-03] |
| employment | xgb | FairPositiveOversample | -1.00e-05 [-2.30e-05, +2.47e-06] | -4.24e-04 [-8.78e-04, +5.38e-05] | -2.00e-03 [-4.81e-03, +7.35e-04] | -2.02e-03 [-4.89e-03, +8.19e-04] | +1.33e-04 [-6.83e-04, +9.00e-04] |
| employment | xgb | GroupOversample | -1.62e-06 [-1.96e-05, +1.60e-05] | -7.07e-05 [-8.16e-04, +7.45e-04] | +7.32e-04 [-2.74e-03, +4.34e-03] | -6.18e-04 [-3.29e-03, +2.24e-03] | +1.67e-04 [-1.03e-03, +1.32e-03] |
| employment | xgb | ReweighingCell | -2.16e-05 [-3.48e-05, -8.94e-06] | -4.26e-04 [-8.23e-04, -3.66e-05] | -4.68e-03 [-7.58e-03, -1.65e-03] | -1.09e-03 [-4.23e-03, +2.30e-03] | +4.17e-04 [-2.67e-04, +1.12e-03] |
| employment | xgb | SampleWeight | -4.95e-06 [-1.47e-05, +4.59e-06] | -5.45e-04 [-1.03e-03, -1.91e-05] | -4.25e-04 [-2.64e-03, +1.77e-03] | -5.37e-04 [-2.88e-03, +1.69e-03] | +8.00e-04 [+1.67e-05, +1.60e-03] |
| income | lr | ClassGroupBalance | +9.12e-06 [-1.43e-04, +1.57e-04] | -1.33e-02 [-1.49e-02, -1.17e-02] **\*** | +5.98e-03 [-1.17e-02, +2.26e-02] | -5.98e-02 [-6.81e-02, -5.15e-02] **\*** | -6.45e-03 [-8.82e-03, -4.12e-03] |
| income | lr | FairDualOversample | +2.23e-05 [-1.34e-04, +1.72e-04] | +2.62e-03 [+1.91e-03, +3.30e-03] **\*** | +4.39e-03 [-1.33e-02, +2.09e-02] | -5.85e-02 [-6.60e-02, -5.05e-02] **\*** | -1.90e-03 [-3.40e-03, -4.50e-04] |
| income | lr | FairPositiveOversample | -1.01e-04 [-2.18e-04, +4.36e-06] | -3.16e-03 [-4.01e-03, -2.32e-03] **\*** | -8.91e-03 [-2.26e-02, +4.38e-03] | -3.84e-02 [-4.35e-02, -3.32e-02] **\*** | -6.00e-04 [-1.85e-03, +6.17e-04] |
| income | lr | GroupOversample | +1.30e-05 [-1.49e-05, +4.15e-05] | +1.36e-05 [-6.26e-04, +7.41e-04] | +3.10e-03 [+8.06e-05, +6.34e-03] | -1.10e-03 [-4.47e-03, +2.55e-03] | -2.17e-04 [-1.35e-03, +9.00e-04] |
| income | lr | ReweighingCell | +2.03e-05 [-1.28e-04, +1.63e-04] | +3.53e-04 [-1.53e-04, +8.36e-04] | +5.68e-03 [-1.15e-02, +2.19e-02] | -5.96e-02 [-6.65e-02, -5.27e-02] **\*** | -1.35e-03 [-2.35e-03, -4.00e-04] |
| income | lr | SampleWeight | -3.17e-07 [-1.53e-05, +1.43e-05] | +3.24e-04 [-1.41e-04, +7.74e-04] | -2.30e-04 [-1.90e-03, +1.35e-03] | -1.11e-03 [-2.64e-03, +4.42e-04] | -1.17e-04 [-7.67e-04, +5.33e-04] |
| income | xgb | ClassGroupBalance | -7.56e-05 [-1.34e-04, -2.47e-05] | -3.06e-03 [-3.97e-03, -2.18e-03] **\*** | -9.97e-03 [-1.63e-02, -3.62e-03] | -1.76e-02 [-2.20e-02, -1.32e-02] **\*** | -2.53e-03 [-4.32e-03, -7.00e-04] |
| income | xgb | FairDualOversample | -7.35e-05 [-1.40e-04, -1.29e-05] | +9.46e-04 [+3.26e-05, +1.80e-03] | -9.03e-03 [-1.73e-02, -8.64e-04] | -2.14e-02 [-2.64e-02, -1.65e-02] **\*** | -3.17e-04 [-1.73e-03, +1.17e-03] |
| income | xgb | FairPositiveOversample | -5.75e-05 [-1.14e-04, -8.85e-06] | -6.49e-04 [-1.27e-03, -6.18e-05] | -5.61e-03 [-1.11e-02, -3.61e-05] | -1.19e-02 [-1.64e-02, -7.48e-03] **\*** | -1.00e-04 [-1.32e-03, +1.03e-03] |
| income | xgb | GroupOversample | +2.18e-05 [-5.76e-06, +4.86e-05] | +3.39e-04 [-7.28e-04, +1.46e-03] | +3.00e-03 [-4.05e-04, +6.67e-03] | +3.33e-04 [-3.59e-03, +4.11e-03] | -1.67e-04 [-2.03e-03, +1.70e-03] |
| income | xgb | ReweighingCell | -8.29e-05 [-1.64e-04, -1.20e-05] | +9.29e-04 [+2.60e-04, +1.56e-03] | -1.03e-02 [-2.03e-02, -6.62e-04] | -2.64e-02 [-3.19e-02, -2.11e-02] **\*** | -9.00e-04 [-2.07e-03, +1.83e-04] |
| income | xgb | SampleWeight | +4.65e-06 [-1.92e-05, +2.48e-05] | +3.13e-04 [-4.42e-04, +1.05e-03] | +1.34e-03 [-1.02e-03, +3.60e-03] | +1.66e-03 [-6.94e-04, +3.90e-03] | -1.83e-04 [-1.28e-03, +1.00e-03] |

### Frequências por semente [IC 95% Wilson]

| dataset_name | ml_method | tecnica | db_down | gangorra | supercorrecao |
|---|---|---|---|---|---|
| employment | lr | ClassGroupBalance | 16/20 [0.58, 0.92] | 0/20 [0.00, 0.16] | 0/20 [0.00, 0.16] |
| employment | lr | FairDualOversample | 11/20 [0.34, 0.74] | 3/20 [0.05, 0.36] | 2/20 [0.03, 0.30] |
| employment | lr | FairPositiveOversample | 13/20 [0.43, 0.82] | 3/20 [0.05, 0.36] | 1/20 [0.01, 0.24] |
| employment | lr | GroupOversample | 9/20 [0.26, 0.66] | 4/20 [0.08, 0.42] | 2/20 [0.03, 0.30] |
| employment | lr | ReweighingCell | 11/20 [0.34, 0.74] | 5/20 [0.11, 0.47] | 2/20 [0.03, 0.30] |
| employment | lr | SampleWeight | 10/20 [0.30, 0.70] | 5/20 [0.11, 0.47] | 0/20 [0.00, 0.16] |
| employment | xgb | ClassGroupBalance | 12/20 [0.39, 0.78] | 0/20 [0.00, 0.16] | 2/20 [0.03, 0.30] |
| employment | xgb | FairDualOversample | 10/20 [0.30, 0.70] | 4/20 [0.08, 0.42] | 1/20 [0.01, 0.24] |
| employment | xgb | FairPositiveOversample | 11/20 [0.34, 0.74] | 2/20 [0.03, 0.30] | 1/20 [0.01, 0.24] |
| employment | xgb | GroupOversample | 10/20 [0.30, 0.70] | 6/20 [0.15, 0.52] | 1/20 [0.01, 0.24] |
| employment | xgb | ReweighingCell | 16/20 [0.58, 0.92] | 8/20 [0.22, 0.61] | 0/20 [0.00, 0.16] |
| employment | xgb | SampleWeight | 9/20 [0.26, 0.66] | 3/20 [0.05, 0.36] | 1/20 [0.01, 0.24] |
| income | lr | ClassGroupBalance | 7/20 [0.18, 0.57] | 0/20 [0.00, 0.16] | 10/20 [0.30, 0.70] |
| income | lr | FairDualOversample | 9/20 [0.26, 0.66] | 9/20 [0.26, 0.66] | 8/20 [0.22, 0.61] |
| income | lr | FairPositiveOversample | 11/20 [0.34, 0.74] | 1/20 [0.01, 0.24] | 7/20 [0.18, 0.57] |
| income | lr | GroupOversample | 8/20 [0.22, 0.61] | 4/20 [0.08, 0.42] | 1/20 [0.01, 0.24] |
| income | lr | ReweighingCell | 8/20 [0.22, 0.61] | 5/20 [0.11, 0.47] | 9/20 [0.26, 0.66] |
| income | lr | SampleWeight | 8/20 [0.22, 0.61] | 7/20 [0.18, 0.57] | 0/20 [0.00, 0.16] |
| income | xgb | ClassGroupBalance | 15/20 [0.53, 0.89] | 0/20 [0.00, 0.16] | 0/20 [0.00, 0.16] |
| income | xgb | FairDualOversample | 13/20 [0.43, 0.82] | 11/20 [0.34, 0.74] | 2/20 [0.03, 0.30] |
| income | xgb | FairPositiveOversample | 12/20 [0.39, 0.78] | 5/20 [0.11, 0.47] | 1/20 [0.01, 0.24] |
| income | xgb | GroupOversample | 8/20 [0.22, 0.61] | 5/20 [0.11, 0.47] | 0/20 [0.00, 0.16] |
| income | xgb | ReweighingCell | 14/20 [0.48, 0.85] | 11/20 [0.34, 0.74] | 2/20 [0.03, 0.30] |
| income | xgb | SampleWeight | 7/20 [0.18, 0.57] | 5/20 [0.11, 0.47] | 0/20 [0.00, 0.16] |

## Fase 2 — grupos interseccionais SEXO × (RAC1P == 1)

As técnicas continuam mitigando o z binário de raça; os 4 grupos só entram na avaliação.

### Diferenças pareadas vs None

| dataset_name | ml_method | tecnica | diff_delta_b | diff_delta_w | diff_max_pairwise_gap |
|---|---|---|---|---|---|
| employment | lr | ClassGroupBalance | -9.39e-05 [-2.20e-04, +2.58e-05] | -7.28e-03 [-8.63e-03, -6.00e-03] **\*** | -6.51e-03 [-1.93e-02, +6.36e-03] |
| employment | lr | FairDualOversample | -5.31e-05 [-1.11e-04, -2.80e-06] | -1.05e-04 [-6.56e-04, +4.17e-04] | -6.03e-03 [-1.12e-02, -9.73e-04] |
| employment | lr | FairPositiveOversample | -5.10e-05 [-1.01e-04, -9.46e-06] | -1.19e-03 [-1.87e-03, -5.69e-04] | -4.24e-03 [-8.51e-03, -6.05e-04] |
| employment | lr | GroupOversample | +3.11e-05 [-3.28e-05, +9.63e-05] | -3.22e-04 [-9.03e-04, +2.69e-04] | +3.72e-03 [-3.42e-03, +1.06e-02] |
| employment | lr | ReweighingCell | -4.88e-05 [-1.00e-04, -1.25e-06] | +1.59e-04 [-2.10e-04, +5.51e-04] | -5.20e-03 [-1.01e-02, -3.91e-04] |
| employment | lr | SampleWeight | +1.79e-05 [-2.27e-05, +5.25e-05] | +8.59e-06 [-5.16e-04, +5.30e-04] | +2.53e-03 [-1.21e-03, +6.25e-03] |
| employment | xgb | ClassGroupBalance | -2.66e-05 [-6.05e-05, +5.27e-06] | -2.49e-03 [-3.13e-03, -1.82e-03] **\*** | -5.03e-03 [-9.78e-03, -3.40e-04] |
| employment | xgb | FairDualOversample | -1.09e-05 [-3.46e-05, +1.18e-05] | -6.20e-04 [-1.21e-03, -2.02e-05] | -2.75e-03 [-6.69e-03, +1.01e-03] |
| employment | xgb | FairPositiveOversample | -1.53e-05 [-4.12e-05, +9.49e-06] | -4.18e-04 [-8.75e-04, +8.30e-05] | -3.01e-03 [-6.17e-03, +2.33e-05] |
| employment | xgb | GroupOversample | +1.29e-05 [-1.76e-05, +4.23e-05] | -8.52e-05 [-8.52e-04, +7.26e-04] | +1.97e-04 [-4.10e-03, +4.35e-03] |
| employment | xgb | ReweighingCell | -2.81e-05 [-5.56e-05, +2.40e-06] | -4.19e-04 [-8.12e-04, -3.50e-05] | -6.71e-03 [-1.12e-02, -1.72e-03] |
| employment | xgb | SampleWeight | -5.57e-06 [-2.60e-05, +1.75e-05] | -5.45e-04 [-1.04e-03, -1.51e-05] | -1.66e-03 [-4.66e-03, +1.47e-03] |
| income | lr | ClassGroupBalance | -1.34e-04 [-3.26e-04, +4.00e-05] | -1.31e-02 [-1.48e-02, -1.15e-02] **\*** | -4.07e-03 [-2.08e-02, +1.18e-02] |
| income | lr | FairDualOversample | +8.96e-05 [-6.38e-05, +2.47e-04] | +2.55e-03 [+1.85e-03, +3.25e-03] **\*** | +7.82e-03 [-6.58e-03, +2.26e-02] |
| income | lr | FairPositiveOversample | -9.03e-05 [-1.98e-04, +1.76e-05] | -3.17e-03 [-4.04e-03, -2.33e-03] **\*** | -5.21e-03 [-1.56e-02, +5.19e-03] |
| income | lr | GroupOversample | +1.09e-05 [-5.27e-05, +7.29e-05] | +1.58e-05 [-6.12e-04, +7.35e-04] | +1.72e-03 [-3.74e-03, +6.97e-03] |
| income | lr | ReweighingCell | +3.42e-05 [-1.15e-04, +1.75e-04] | +3.39e-04 [-1.39e-04, +8.16e-04] | +6.53e-03 [-7.55e-03, +2.05e-02] |
| income | lr | SampleWeight | +1.68e-05 [-2.90e-05, +6.13e-05] | +3.06e-04 [-1.33e-04, +7.36e-04] | +1.47e-03 [-1.88e-03, +4.97e-03] |
| income | xgb | ClassGroupBalance | -8.48e-05 [-1.46e-04, -2.75e-05] | -3.05e-03 [-3.94e-03, -2.18e-03] **\*** | -9.63e-03 [-1.75e-02, -2.10e-03] |
| income | xgb | FairDualOversample | -5.98e-05 [-1.27e-04, -2.42e-07] | +9.32e-04 [+3.39e-05, +1.80e-03] | -8.52e-03 [-1.62e-02, -5.30e-04] |
| income | xgb | FairPositiveOversample | -5.85e-05 [-1.14e-04, -1.11e-05] | -6.48e-04 [-1.25e-03, -5.49e-05] | -4.25e-03 [-1.00e-02, +1.13e-03] |
| income | xgb | GroupOversample | +1.86e-05 [-1.30e-05, +5.31e-05] | +3.42e-04 [-7.12e-04, +1.46e-03] | +2.20e-03 [-2.51e-03, +7.09e-03] |
| income | xgb | ReweighingCell | -6.79e-05 [-1.52e-04, +3.69e-06] | +9.14e-04 [+2.59e-04, +1.56e-03] | -7.60e-03 [-1.81e-02, +1.91e-03] |
| income | xgb | SampleWeight | +1.54e-05 [-1.59e-05, +4.45e-05] | +3.02e-04 [-4.71e-04, +1.05e-03] | +3.01e-03 [-5.45e-04, +6.54e-03] |

### Frequências [IC 95% Wilson]

| dataset_name | ml_method | tecnica | db_down | gangorra |
|---|---|---|---|---|
| employment | lr | ClassGroupBalance | 11/20 [0.34, 0.74] | 0/20 [0.00, 0.16] |
| employment | lr | FairDualOversample | 12/20 [0.39, 0.78] | 4/20 [0.08, 0.42] |
| employment | lr | FairPositiveOversample | 11/20 [0.34, 0.74] | 2/20 [0.03, 0.30] |
| employment | lr | GroupOversample | 10/20 [0.30, 0.70] | 5/20 [0.11, 0.47] |
| employment | lr | ReweighingCell | 12/20 [0.39, 0.78] | 6/20 [0.15, 0.52] |
| employment | lr | SampleWeight | 8/20 [0.22, 0.61] | 5/20 [0.11, 0.47] |
| employment | xgb | ClassGroupBalance | 13/20 [0.43, 0.82] | 0/20 [0.00, 0.16] |
| employment | xgb | FairDualOversample | 11/20 [0.34, 0.74] | 5/20 [0.11, 0.47] |
| employment | xgb | FairPositiveOversample | 14/20 [0.48, 0.85] | 5/20 [0.11, 0.47] |
| employment | xgb | GroupOversample | 9/20 [0.26, 0.66] | 4/20 [0.08, 0.42] |
| employment | xgb | ReweighingCell | 16/20 [0.58, 0.92] | 7/20 [0.18, 0.57] |
| employment | xgb | SampleWeight | 14/20 [0.48, 0.85] | 5/20 [0.11, 0.47] |
| income | lr | ClassGroupBalance | 12/20 [0.39, 0.78] | 0/20 [0.00, 0.16] |
| income | lr | FairDualOversample | 7/20 [0.18, 0.57] | 7/20 [0.18, 0.57] |
| income | lr | FairPositiveOversample | 12/20 [0.39, 0.78] | 0/20 [0.00, 0.16] |
| income | lr | GroupOversample | 7/20 [0.18, 0.57] | 4/20 [0.08, 0.42] |
| income | lr | ReweighingCell | 8/20 [0.22, 0.61] | 4/20 [0.08, 0.42] |
| income | lr | SampleWeight | 10/20 [0.30, 0.70] | 5/20 [0.11, 0.47] |
| income | xgb | ClassGroupBalance | 14/20 [0.48, 0.85] | 0/20 [0.00, 0.16] |
| income | xgb | FairDualOversample | 12/20 [0.39, 0.78] | 10/20 [0.30, 0.70] |
| income | xgb | FairPositiveOversample | 14/20 [0.48, 0.85] | 5/20 [0.11, 0.47] |
| income | xgb | GroupOversample | 10/20 [0.30, 0.70] | 5/20 [0.11, 0.47] |
| income | xgb | ReweighingCell | 12/20 [0.39, 0.78] | 10/20 [0.30, 0.70] |
| income | xgb | SampleWeight | 7/20 [0.18, 0.57] | 4/20 [0.08, 0.42] |

### Δb (4 grupos) × maior gap par a par — Spearman entre as 7 técnicas, por semente

| dataset_name | ml_method | n_seeds | rho_mean | rho_median | rho_min | frac_rho_ge_09 | frac_same_top | rho_diff_db_vs_diff_maxgap |
|---|---|---|---|---|---|---|---|---|
| employment | lr | 20 | +0.889 | +0.964 | -0.090 | 0.75 | 0.85 | +0.933 |
| employment | xgb | 20 | +0.909 | +0.964 | +0.714 | 0.55 | 0.75 | +0.910 |
| income | lr | 20 | +0.870 | +0.893 | +0.429 | 0.45 | 0.85 | +0.929 |
| income | xgb | 20 | +0.916 | +0.911 | +0.750 | 0.50 | 0.75 | +0.918 |
