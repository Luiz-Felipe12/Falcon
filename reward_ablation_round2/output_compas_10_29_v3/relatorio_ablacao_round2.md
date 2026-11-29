# Análise de variantes da recompensa — COMPAS

## Métrica e escala fixadas antes da rodada

G é a média, nas iterações 401–500, de 100*(test_fairness - none_test_fairness), em pontos percentuais de DP. R foi congelado em 0,288226823066.
A tabela principal da razão usa todas as 20 sementes: razão das médias G_V0/G_static e diferença pareada média, ambas com IC bootstrap de 95% (seed 20261024). A tabela filtrada por ganho estático >= 2 p.p. é apenas auxiliar e pode sofrer viés de seleção.
R é a constante congelada no manifesto. V6b usa sigmoid(raw), sem truncamento em zero. V7b usa clip((raw+R)/(2R), 0, 1). O treino é refeito a cada iteração sobre os dados originais; não há acúmulo, e cada recompensa compara com o mesmo base_model.

## Comparações pareadas

| model   | variant   |   n |   mean_diff_pp |   sd_diff_pp |   ci95_low_pp |   ci95_high_pp |   p_wilcoxon |   n_worse |   n_better |   n_tie |      p_holm |
|:--------|:----------|----:|---------------:|-------------:|--------------:|---------------:|-------------:|----------:|-----------:|--------:|------------:|
| lr      | V1        |  20 |     -0.011985  |    0.0898636 |    -0.0531568 |      0.0242232 |  0.61209     |         4 |          3 |      13 | 1           |
| lr      | V2        |  20 |     -3.5035    |    2.05725   |    -4.41807   |     -2.63516   |  3.8147e-06  |        19 |          1 |       0 | 4.57764e-05 |
| lr      | V3a       |  20 |      0.0317598 |    0.101855  |    -0.0053877 |      0.0810139 |  0.507624    |         5 |          5 |      10 | 1           |
| lr      | V5        |  20 |     -2.1773    |    1.49391   |    -2.78555   |     -1.51036   |  6.29425e-05 |        19 |          1 |       0 | 0.000692368 |
| lr      | V6b       |  20 |     -1.84768   |    1.47069   |    -2.4185    |     -1.15578   |  0.000261307 |        19 |          1 |       0 | 0.00261307  |
| lr      | V7b       |  20 |     -1.28729   |    1.20388   |    -1.74184   |     -0.730756  |  0.000585556 |        19 |          1 |       0 | 0.00527     |
| xgb     | V1        |  20 |     -0.0405002 |    0.399983  |    -0.201226  |      0.137014  |  0.368277    |        12 |          8 |       0 | 1           |
| xgb     | V2        |  20 |     -0.286572  |    0.520972  |    -0.500178  |     -0.0536838 |  0.0239506   |        13 |          7 |       0 | 0.119753    |
| xgb     | V3a       |  20 |      0.15291   |    0.506152  |    -0.0591561 |      0.374846  |  0.294252    |         9 |         11 |       0 | 1           |
| xgb     | V5        |  20 |     -0.30395   |    0.368306  |    -0.458096  |     -0.144316  |  0.00143242  |        16 |          4 |       0 | 0.0114594   |
| xgb     | V6b       |  20 |     -0.33097   |    0.382171  |    -0.491302  |     -0.166147  |  0.00143242  |        16 |          4 |       0 | 0.0114594   |
| xgb     | V7b       |  20 |     -0.304662  |    0.366161  |    -0.463133  |     -0.147723  |  0.00143242  |        17 |          3 |       0 | 0.0114594   |

## Aplicação literal dos critérios

C0: FALHA — lr: diff=-3.504, IC=[-4.418,-2.635], Holm=4.578e-05; xgb: diff=-0.287, IC=[-0.500,-0.054], Holm=0.1198. V2 deve ser <= -1,0 p.p. com IC excluindo 0 em ambos os modelos.
C1: FALHA — lr: diff=-2.177, IC=[-2.786,-1.510], Holm=0.0006924; xgb: diff=-0.304, IC=[-0.458,-0.144], Holm=0.01146. V5 deve ser <= -1,0 p.p., IC excluindo 0 e Holm < 0,05 em ambos.
C2: V1 = irrelevante (lr: diff=-0.012, IC=[-0.053,0.024], Holm=1; xgb: diff=-0.041, IC=[-0.201,0.137], Holm=1); V3a = inconclusivo (lr: diff=0.032, IC=[-0.005,0.081], Holm=1; xgb: diff=0.153, IC=[-0.059,0.375], Holm=1).
C3: V6b = a escala importa (lr: diff=-1.848, IC=[-2.419,-1.156], Holm=0.002613; xgb: diff=-0.331, IC=[-0.491,-0.166], Holm=0.01146); V7b = a escala importa (lr: diff=-1.287, IC=[-1.742,-0.731], Holm=0.00527; xgb: diff=-0.305, IC=[-0.463,-0.148], Holm=0.01146).

## Limitações

Dataset COMPAS, 20 sementes (10–29), modelos lr e xgb, e as sete variantes da rodada 2. A conclusão não generaliza para outros datasets ou estados.

## Log do carregador e determinismo

Carregador COMPAS: `[LOADING DATA] COMPAS: n=6907 | features=['age', 'juv_fel_count', 'juv_misd_count', 'juv_other_count', 'priors_count', 'days_b_screening_arrest', 'c_days_from_compas'] | label.mean()=0.537281 | favorable class=1 (no recidivism) | labels=[3196, 3711] | groups=[3370, 3537]`

Teste de determinismo (`test_compas_determinism.py`): 2 passed in 171.40s; verificou semente 10, V0, LR e XGBoost, duas execuções por modelo, igualdade exata de `G` e `acc_vs_none`.
