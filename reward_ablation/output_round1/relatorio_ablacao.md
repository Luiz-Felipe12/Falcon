# Relatório da ablação da recompensa

## Métrica principal

A métrica principal é o ganho de fairness no teste em pontos percentuais do ganho da melhor técnica estática. A técnica estática é escolhida pelo maior fairness na validação.

## Comparações pareadas

| dataset    | model   | variant   |   mean_diff_pp |   sd_diff_pp |   ci95_low_pp |   ci95_high_pp |   p_wilcoxon |   n |   p_holm |
|:-----------|:--------|:----------|---------------:|-------------:|--------------:|---------------:|-------------:|----:|---------:|
| employment | lr      | V1        |     792.466    |   2578.99    |     -60.6981  |     2438.76    |    1         |  10 | 1        |
| employment | lr      | V2        |     203.502    |    830.668   |    -135.412   |      752.979   |    0.431641  |  10 | 1        |
| employment | lr      | V3a       |     -38.6576   |    114.576   |    -112.086   |       24.6233  |    0.4375    |  10 | 1        |
| employment | lr      | V3b       |       0        |      0       |       0       |        0       |    1         |  10 | 1        |
| employment | lr      | V5        |     492.496    |   1567.64    |    -120.329   |     1524.07    |    0.769531  |  10 | 1        |
| employment | lr      | V6        |    -515.682    |   1346.72    |   -1391.12    |      -36.5133  |    0.0273438 |  10 | 0.328125 |
| employment | lr      | V7        |    -515.822    |   1347.08    |   -1390.73    |      -33.5895  |    0.0371094 |  10 | 0.408203 |
| income     | lr      | V1        |      -0.385251 |      9.32947 |      -6.30631 |        5.4907  |    0.75      |  10 | 1        |
| income     | lr      | V2        |     -58.3021   |     47.2039  |     -84.7901  |      -30.007   |    0.015625  |  10 | 0.203125 |
| income     | lr      | V3a       |       0.44012  |     19.377   |     -10.5149  |       12.0272  |    0.945312  |  10 | 1        |
| income     | lr      | V3b       |       0        |      0       |       0       |        0       |    1         |  10 | 1        |
| income     | lr      | V5        |     -71.0435   |     44.1533  |     -95.2979  |      -43.7277  |    0.0078125 |  10 | 0.109375 |
| income     | lr      | V6        |     -45.8627   |     61.4201  |     -81.3878  |       -9.91329 |    0.164062  |  10 | 1        |
| income     | lr      | V7        |     -34.6479   |     46.6188  |     -62.9005  |       -8.03692 |    0.0644531 |  10 | 0.644531 |

## Aplicação literal do critério

Uma variante removida é relevante quando a diferença absoluta em relação a V0 é de pelo menos 5 p.p., o IC95% exclui zero e p_holm < 0,05 em pelo menos 2 das 4 combinações. É irrelevante quando o IC95% fica inteiro em [-5, 5] p.p. em pelo menos 3 das 4 combinações; caso contrário, é inconclusiva.
