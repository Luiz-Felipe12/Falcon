# Follow-up dos testes de redundancia de Δw/Δb

## Escopo e preservacao

Foi criada a pasta `followup_tests/`. Os pacotes `decomposition_analysis/`, `regression_pilot/` e os modulos de `src/`/`scripts/` nao foram alterados. A copia `baseline_multiseed_race.py` altera somente o transporte e a gravacao da coluna `RAC1P`.

## Identidades numericas

Foram testadas as identidades GE para alpha=2, com variancia populacional (`ddof=0`), em 20 vetores aleatorios com cinco grupos e em um caso explicito com dois grupos. O teste passou: `21 passed`.

As identidades verificadas sao:

```text
delta_b = sum_g pi_g (m_g - mu)^2 / (2 mu^2)
delta_w = sum_g pi_g Var(x | g) / (2 mu^2)
```

No caso de dois grupos, tambem foi verificado `delta_b = pi0*pi1*(m1-m0)^2/(2*mu^2)`. O erro maximo observado nos testes foi inferior a `1e-10`. Logo, para alpha=2, `delta_b` e `delta_w` sao funcoes exatas das medias e variancias simples dos grupos; nao sao estatisticas independentes dessas quantidades.

## Teste 1: regressao

O arquivo analisado foi `regression_pilot/output_full/per_seed.csv`, com 120 linhas: 20 sementes, dois modelos e tres tecnicas. As colunas existentes foram listadas pelo script e ja continham RMSE, MAE, R2, decomposicoes para `pred` e `abs_error`, medias e tamanhos dos grupos e gaps simples. Nao continham variancias por grupo nem RMSE/MAE por grupo.

O alvo `PINCP` nao foi escalado, log-transformado ou padronizado. Foi filtrado para valores positivos e usado na escala original. A regressao de controle do relatorio original usou `diff_pred_a2_delta_w` contra `diff_rmse`, isto e, o recorte de previsoes `pred`, nao o recorte `abs_error`.

Foi criado `regression_followup.py`, que reconstruiu as variancias e medias necessarias a partir do CSV existente. Antes da analise, RMSE, MAE, `delta_w`, `delta_b` e `total` foram comparados linha a linha com o CSV original; todos reproduziram com erro menor que `1e-10`.

Resultados do modelo multivariado fixado `diff_delta_w ~ diff_rmse + diff_mae + diff_std_pred`:

| tecnica | modelo | preditor | R2 | intercepto | p Holm |
|---|---|---|---:|---:|---:|
| density_bins | HistGradientBoostingRegressor | multivariado | 0.570 | 0.003204 | 0.00254 |
| density_bins | Ridge | multivariado | 0.354 | 0.001017 | 0.110 |
| quantile_align | HistGradientBoostingRegressor | multivariado | 0.743 | -0.004532 | 0.589 |
| quantile_align | Ridge | multivariado | 0.624 | -0.005126 | 0.319 |

Todos os quatro R2 ficaram abaixo de 0,90, mas somente uma das quatro combinações teve intercepto significativo após Holm. Como o critério fixado exige as duas condições simultaneamente, o Teste 1 classifica `delta_w` como **redundante pela regra literal**. Isso não significa que todos os efeitos sejam nulos: há sinal residual em algumas combinações, mas a evidência não satisfaz o critério pré-registrado de informação própria geral.

As associações de `delta_w` com CV² dos erros, RMSE, MAE e desvio-padrão das previsões, nos recortes `pred` e `abs_error`, estão em `output_regression/associations.csv`.

Arquivos: `output_regression/regression_enriched.csv`, `output_regression/regressions.csv` e `output_regression/regressions.md`.

## Teste 2: todas as categorias RAC1P

Foi criada a copia `followup_tests/baseline_multiseed_race.py`, com a coluna `RAC1P` adicionada ao CSV individual. Uma rodada smoke com income/lr/seed 0 terminou com oito linhas e erro maximo de fechamento `9,4e-15`.

A rodada completa 0-99 foi iniciada, mas ficou bloqueada antes de gravar sementes porque o ambiente utilizado pelo baseline original nao reconheceu `xgboost`. A ferramenta de instalacao reportou o pacote em ambientes diferentes, mas os executaveis disponiveis (`Anaconda3` e `miniconda3`) continuaram sem conseguir importar `xgboost`. Por isso, nao e correto apresentar resultados do Teste 2, validacao 0-19, efeitos percentuais ou supercorrecao como executados.

Quando houver um interpretador funcional com XGBoost, executar:

```text
python followup_tests/baseline_multiseed_race.py --seeds 0-99 --datasets income,employment --models lr,xgb --out-dir followup_tests/output_race
python -m followup_tests.race_analysis followup_tests/output_race
```

O script `race_analysis.py` ja implementa o maior gap par a par, as diferencas percentuais sobre o total de desigualdade do baseline, a classificacao de irrelevancia pratica abaixo de 1% e a supercorrecao com IC Wilson.

## Conclusao atual

As identidades fechadas confirmam que, em alpha=2, a decomposicao GE nao pode fornecer dimensoes independentes das medias e variancias de grupo. No piloto de regressao, o Teste 1 falha o criterio de informação própria porque os interceptos não foram significativos nas quatro combinações. O Teste 2 permanece pendente por bloqueio reprodutível de ambiente, não por resultado estatístico.