# Análise de variantes da recompensa — rodada 2

## Métrica e escala fixadas antes da rodada

G é a média, nas iterações 401–500, de 100*(test_fairness - none_test_fairness), em pontos percentuais de DP. R foi congelado em 0,288226823066.
Passo 0: a distribuição de abs(raw_reward) no V0/income da rodada 1 foi min=0, p1=0, p50=0,154348675995, p99=0,288226823066 e max=0,311881413094; R é o p99. V6b usa sigmoid(raw), sem truncamento em zero. V7b usa clip((raw+R)/(2R), 0, 1). V0 reproduziu o código original na seed 10, 20 iterações, com diferença máxima 0,000e+00 para lr e xgb. O treino é refeito a cada iteração sobre os dados originais; não há acúmulo, e cada recompensa compara com o mesmo base_model.

## Comparações pareadas

| model   | variant   |   n |   mean_diff_pp |   sd_diff_pp |   ci95_low_pp |   ci95_high_pp |   p_wilcoxon |   n_worse |   n_better |   n_tie |      p_holm |
|:--------|:----------|----:|---------------:|-------------:|--------------:|---------------:|-------------:|----------:|-----------:|--------:|------------:|
| lr      | V1        |  20 |      0.0258612 |     0.162353 |     -0.042259 |      0.0995194 |  0.593955    |         4 |          5 |      11 | 1           |
| lr      | V2        |  20 |     -2.45836   |     1.85385  |     -3.29508  |     -1.70139   |  1.90735e-06 |        20 |          0 |       0 | 2.28882e-05 |
| lr      | V3a       |  20 |     -0.0106138 |     0.207699 |     -0.104897 |      0.0720782 |  0.861304    |         5 |          8 |       7 | 1           |
| lr      | V5        |  20 |     -2.88972   |     0.869265 |     -3.26305  |     -2.51435   |  1.90735e-06 |        20 |          0 |       0 | 2.28882e-05 |
| lr      | V6b       |  20 |     -2.32899   |     1.06272  |     -2.80024  |     -1.89977   |  1.90735e-06 |        20 |          0 |       0 | 2.28882e-05 |
| lr      | V7b       |  20 |     -0.720918  |     0.516128 |     -0.936984 |     -0.497822  |  2.67029e-05 |        17 |          3 |       0 | 0.000160217 |
| xgb     | V1        |  20 |     -0.0751555 |     0.437845 |     -0.258049 |      0.115401  |  0.474905    |        10 |         10 |       0 | 1           |
| xgb     | V2        |  20 |     -1.2876    |     0.700522 |     -1.5915   |     -0.994813  |  1.90735e-06 |        20 |          0 |       0 | 2.28882e-05 |
| xgb     | V3a       |  20 |     -0.126     |     0.474659 |     -0.325861 |      0.0805239 |  0.216167    |        14 |          6 |       0 | 0.86467     |
| xgb     | V5        |  20 |     -1.16982   |     0.637298 |     -1.43156  |     -0.890699  |  5.72205e-06 |        19 |          1 |       0 | 4.00543e-05 |
| xgb     | V6b       |  20 |     -1.13266   |     0.617355 |     -1.39827  |     -0.873784  |  1.90735e-06 |        20 |          0 |       0 | 2.28882e-05 |
| xgb     | V7b       |  20 |     -0.73215   |     0.623971 |     -1.00809  |     -0.4732    |  2.67029e-05 |        18 |          2 |       0 | 0.000160217 |

## Aplicação literal dos critérios

C0: PASSA — lr: diff=-2.458, IC=[-3.295,-1.701], Holm=2.289e-05; xgb: diff=-1.288, IC=[-1.592,-0.995], Holm=2.289e-05. V2 deve ser <= -1,0 p.p. com IC excluindo 0 em ambos os modelos.
C1: PASSA — lr: diff=-2.890, IC=[-3.263,-2.514], Holm=2.289e-05; xgb: diff=-1.170, IC=[-1.432,-0.891], Holm=4.005e-05. V5 deve ser <= -1,0 p.p., IC excluindo 0 e Holm < 0,05 em ambos.
C2: V1 = irrelevante (lr: diff=0.026, IC=[-0.042,0.100], Holm=1; xgb: diff=-0.075, IC=[-0.258,0.115], Holm=1); V3a = inconclusivo (lr: diff=-0.011, IC=[-0.105,0.072], Holm=1; xgb: diff=-0.126, IC=[-0.326,0.081], Holm=0.8647).
C3: V6b = a escala importa (lr: diff=-2.329, IC=[-2.800,-1.900], Holm=2.289e-05; xgb: diff=-1.133, IC=[-1.398,-0.874], Holm=2.289e-05); V7b = a escala importa (lr: diff=-0.721, IC=[-0.937,-0.498], Holm=0.0001602; xgb: diff=-0.732, IC=[-1.008,-0.473], Holm=0.0001602).

## Limitações

Um estado, 20 sementes novas (10–29), ACSIncome apenas, modelos lr e xgb, e as sete variantes da rodada 2. A conclusão não generaliza para employment, COMPAS ou outros estados.
