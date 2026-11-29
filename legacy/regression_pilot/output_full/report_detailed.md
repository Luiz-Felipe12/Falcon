# Relatorio detalhado do piloto de regressao

## Objetivo

Testar, em um piloto curto de regressao continua, se a decomposicao GE de Speicher et al. (2018) fornece informacao adicional alem de gaps simples entre grupos.

## Execucao

- Dataset: ACS Income 2018, estado CA, via `folktables`.
- Observacoes: 10.000 por semente, 20 sementes (`seed=0,...,19`).
- Grupo sensivel: `z = (RAC1P != 1)`.
- Linhas disponiveis apos o pre-processamento: 195665; removidas por `PINCP <= 0` ou nao finito: 0.
- Features: AGEP, COW, SCHL, MAR, OCCP, POBP, RELP, WKHP, SEX, RAC1P. `PINCP` nao aparece entre elas.
- Modelos: Ridge (`solver=lsqr`) e HistGradientBoostingRegressor, com semente derivada do experimento.
- Tecnicas: `None`, `density_bins` e `quantile_align`.
- Divisao: 80/20, `random_state=seed`; comparacoes pareadas usam a mesma semente e modelo.

## Metodologia de fairness

`density_bins` estima uma aproximacao discretizada de `p(z)p(y)/p(z,y)` por bins de quantis do alvo de treino. A ideia segue FairReweighing (Xi e Yu, arXiv:2511.11459), que usa estimacao de densidade por KDE ou radius-neighbor; esta implementacao binned nao e apresentada como novidade.
`quantile_align` substitui os alvos de treino de cada grupo por valores nos mesmos quantis da distribuicao agregada. O teste sempre avalia o alvo original `PINCP`.

Para cada recorte (`pred` e `abs_error`) foram calculados `total`, `delta_w` e `delta_b`, com alpha 2 e alpha 1. Valores nao negativos foram usados porque a GE exige `x >= 0`. Todas as linhas fecharam `abs(total - (delta_w + delta_b)) <= 1e-8`.

## Resultados pareados

As diferencas abaixo sao sempre tecnica menos `None`. ICs sao bootstrap percentile de 95% com 10.000 reamostragens. Os p-valores ajustados usam Holm sobre todas as combinacoes de tecnica, modelo e metrica.

| technique      | model                         | metric               |    mean_diff |      ci95_lo |      ci95_hi |      p_holm | significant_holm   |
|:---------------|:------------------------------|:---------------------|-------------:|-------------:|-------------:|------------:|:-------------------|
| density_bins   | HistGradientBoostingRegressor | pred_a2_delta_w      |  0.00139545  | -4.52226e-05 |  0.00285724  | 1           | False              |
| density_bins   | HistGradientBoostingRegressor | pred_a2_delta_b      | -0.00284662  | -0.00314828  | -0.00254931  | 9.91821e-05 | True               |
| density_bins   | HistGradientBoostingRegressor | pred_a1_delta_w      |  0.00105386  | -0.000592527 |  0.00275565  | 1           | False              |
| density_bins   | HistGradientBoostingRegressor | pred_a1_delta_b      | -0.00291144  | -0.00322746  | -0.00259595  | 9.91821e-05 | True               |
| density_bins   | HistGradientBoostingRegressor | abs_error_a2_delta_w | -0.00471348  | -0.00741938  | -0.00196823  | 0.141243    | False              |
| density_bins   | HistGradientBoostingRegressor | abs_error_a2_delta_b |  2.53914e-05 | -2.15856e-05 |  6.67402e-05 | 1           | False              |
| density_bins   | HistGradientBoostingRegressor | abs_error_a1_delta_w | -0.0041342   | -0.00691233  | -0.00134471  | 0.359259    | False              |
| density_bins   | HistGradientBoostingRegressor | abs_error_a1_delta_b |  2.54213e-05 | -2.14756e-05 |  6.672e-05   | 1           | False              |
| density_bins   | Ridge                         | pred_a2_delta_w      |  0.000232602 | -9.43713e-06 |  0.000471868 | 1           | False              |
| density_bins   | Ridge                         | pred_a2_delta_b      | -0.0022374   | -0.00249456  | -0.00198134  | 9.91821e-05 | True               |
| density_bins   | Ridge                         | pred_a1_delta_w      |  9.68871e-05 | -0.000226857 |  0.000415146 | 1           | False              |
| density_bins   | Ridge                         | pred_a1_delta_b      | -0.00228122  | -0.00254222  | -0.00201593  | 9.91821e-05 | True               |
| density_bins   | Ridge                         | abs_error_a2_delta_w | -0.00203773  | -0.00236868  | -0.00170715  | 9.91821e-05 | True               |
| density_bins   | Ridge                         | abs_error_a2_delta_b | -6.12413e-07 | -1.28865e-05 |  1.31427e-05 | 1           | False              |
| density_bins   | Ridge                         | abs_error_a1_delta_w | -0.00214654  | -0.00255839  | -0.00172844  | 9.91821e-05 | True               |
| density_bins   | Ridge                         | abs_error_a1_delta_b | -6.9176e-07  | -1.24968e-05 |  1.32982e-05 | 1           | False              |
| quantile_align | HistGradientBoostingRegressor | pred_a2_delta_w      | -0.0453207   | -0.0477137   | -0.0427129   | 9.91821e-05 | True               |
| quantile_align | HistGradientBoostingRegressor | pred_a2_delta_b      | -0.00450266  | -0.00519295  | -0.00382477  | 9.91821e-05 | True               |
| quantile_align | HistGradientBoostingRegressor | pred_a1_delta_w      | -0.0629397   | -0.0656799   | -0.0599394   | 9.91821e-05 | True               |
| quantile_align | HistGradientBoostingRegressor | pred_a1_delta_b      | -0.00458826  | -0.00530707  | -0.00390813  | 9.91821e-05 | True               |
| quantile_align | HistGradientBoostingRegressor | abs_error_a2_delta_w | -0.105261    | -0.10996     | -0.1001      | 9.91821e-05 | True               |
| quantile_align | HistGradientBoostingRegressor | abs_error_a2_delta_b | -0.000200289 | -0.000438241 |  1.00989e-05 | 1           | False              |
| quantile_align | HistGradientBoostingRegressor | abs_error_a1_delta_w | -0.0994163   | -0.103942    | -0.0943147   | 9.91821e-05 | True               |
| quantile_align | HistGradientBoostingRegressor | abs_error_a1_delta_b | -0.000203125 | -0.00044788  |  6.3604e-06  | 1           | False              |
| quantile_align | Ridge                         | pred_a2_delta_w      | -0.0219995   | -0.0230412   | -0.0209883   | 9.91821e-05 | True               |
| quantile_align | Ridge                         | pred_a2_delta_b      | -0.00291393  | -0.00327877  | -0.00253695  | 9.91821e-05 | True               |
| quantile_align | Ridge                         | pred_a1_delta_w      | -0.0282189   | -0.0296674   | -0.026803    | 9.91821e-05 | True               |
| quantile_align | Ridge                         | pred_a1_delta_b      | -0.0029662   | -0.00334856  | -0.00258248  | 9.91821e-05 | True               |
| quantile_align | Ridge                         | abs_error_a2_delta_w | -0.0222808   | -0.0236444   | -0.0210368   | 9.91821e-05 | True               |
| quantile_align | Ridge                         | abs_error_a2_delta_b | -4.65217e-06 | -1.60317e-05 |  6.87674e-06 | 1           | False              |
| quantile_align | Ridge                         | abs_error_a1_delta_w | -0.0210633   | -0.0225149   | -0.0197483   | 9.91821e-05 | True               |
| quantile_align | Ridge                         | abs_error_a1_delta_b | -4.71147e-06 | -1.64513e-05 |  6.8876e-06  | 1           | False              |

Interpretacao principal: `density_bins` reduziu `delta_b` de `pred` em ambos os modelos (alpha 2: -0,002847 no HistGradientBoosting e -0,002237 no Ridge), ambos significativos apos Holm. `quantile_align` reduziu `delta_w` e `delta_b` de `pred` nos dois modelos, mas tambem alterou a utilidade.

## Utilidade

| technique      | model                         | metric   |    mean_diff |      ci95_lo |      ci95_hi |      p_holm | significant_holm   |
|:---------------|:------------------------------|:---------|-------------:|-------------:|-------------:|------------:|:-------------------|
| density_bins   | HistGradientBoostingRegressor | rmse     |  0.000647173 |  0.000169984 |  0.00117074  | 0.372986    | False              |
| density_bins   | HistGradientBoostingRegressor | mae      |  0.00111303  |  0.000503188 |  0.00171806  | 0.0759773   | False              |
| density_bins   | HistGradientBoostingRegressor | r2       | -0.00196267  | -0.0035246   | -0.000470984 | 0.34375     | False              |
| density_bins   | Ridge                         | rmse     |  0.000439709 |  0.00026963  |  0.000587892 | 0.00548744  | True               |
| density_bins   | Ridge                         | mae      |  0.000911769 |  0.000780712 |  0.00103873  | 9.91821e-05 | True               |
| density_bins   | Ridge                         | r2       | -0.00148129  | -0.00199188  | -0.000896416 | 0.00548744  | True               |
| quantile_align | HistGradientBoostingRegressor | rmse     |  0.00536381  |  0.00447585  |  0.00626077  | 9.91821e-05 | True               |
| quantile_align | HistGradientBoostingRegressor | mae      |  0.0198588   |  0.0188688   |  0.020804    | 9.91821e-05 | True               |
| quantile_align | HistGradientBoostingRegressor | r2       | -0.0163386   | -0.0190643   | -0.0136251   | 9.91821e-05 | True               |
| quantile_align | Ridge                         | rmse     |  0.00141744  |  0.00121462  |  0.00162468  | 9.91821e-05 | True               |
| quantile_align | Ridge                         | mae      |  0.00719978  |  0.00682853  |  0.00760017  | 9.91821e-05 | True               |
| quantile_align | Ridge                         | r2       | -0.00475499  | -0.00542622  | -0.00407645  | 9.91821e-05 | True               |

A reponderacao por bins aumentou RMSE e MAE e reduziu R2 no Ridge apos Holm; no HistGradientBoosting as alteracoes de utilidade nao sobreviveram a Holm. O alinhamento por quantis aumentou RMSE/MAE e reduziu R2 nos dois modelos.

## Criterio de decisao pre-fixado

- C1: passou. Houve diferencas significativas de `delta_w` ou `delta_b` apos Holm.
- C2(i): passou. Spearman pooled entre tecnicas e sementes: rho = -0.946320; o limite era |rho| < 0,95.
- C2(ii): passou. O intercepto da regressao `diff_delta_w ~ diff_rmse` foi significativo para as quatro combinacoes tecnica-modelo.
- Decisao: **SEGUE** para uma etapa maior, com a ressalva de que o efeito de `density_bins` sobre `delta_b` e mais claro que o efeito sobre `delta_w`.

## Controle por RMSE

| technique      | model                         |    intercept |   intercept_ci_lo |   intercept_ci_hi |   intercept_p |   rmse_coef |   rmse_coef_ci_lo |   rmse_coef_ci_hi |
|:---------------|:------------------------------|-------------:|------------------:|------------------:|--------------:|------------:|------------------:|------------------:|
| density_bins   | HistGradientBoostingRegressor |  0.00222223  |       0.000511667 |       0.00393279  |   0.013765    |   -1.27752  |          -2.58844 |         0.0334061 |
| density_bins   | Ridge                         |  0.000532345 |       0.00015326  |       0.000911429 |   0.00856106  |   -0.681684 |          -1.3411  |        -0.0222634 |
| quantile_align | HistGradientBoostingRegressor | -0.0402703   |      -0.0478384   |      -0.0327022   |   1.56525e-09 |   -0.941558 |          -2.26026 |         0.377141  |
| quantile_align | Ridge                         | -0.0217889   |      -0.0254518   |      -0.0181259   |   2.61781e-10 |   -0.148644 |          -2.60349 |         2.3062    |

## Arquivos produzidos

- `per_seed.csv`: resultados brutos por semente, modelo e tecnica.
- `paired.csv`: diferencas pareadas tecnica - None.
- `paired_aggregated.csv`: medias, desvios, ICs, Wilcoxon e Holm.
- `spearman.csv`: correlacoes por tecnica e pooled.
- `rmse_control.csv`: regressao de `diff_delta_w` sobre `diff_rmse`.
- `data_metadata.json`: metadados do ACS e lista de features.

## Limitacoes

O piloto usa um unico estado e uma unica subamostra ACS por semente. A tecnica de densidade usa bins de quantis, nao KDE/radius-neighbor. O resultado `SEGUE` justifica uma etapa maior, mas nao demonstra validade universal nem equivalencia com a implementacao original do artigo.