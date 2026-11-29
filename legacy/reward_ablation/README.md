# Ablação da recompensa do PreprocMAB

Este é material da primeira rodada legado. O executor compartilhado foi movido
para `src/reward_ablation/run_ablation.py`; os resultados e comandos abaixo
servem apenas como referência histórica e não definem o protocolo atual.

## Primeira rodada

A configuração aprovada é:

- datasets: `income,employment` (ACSIncome e ACSEmployment);
- modelo: `lr`;
- sementes: `0-9`;
- 500 iterações por variante;
- variantes: `V0,V1,V2,V3a,V3b,V5,V6,V7`;
- braços: seis técnicas básicas, `SMOTE` e `None` quando `SMOTE` está disponível;
- COMPAS excluído.

A seleção estática é feita uma vez por `(semente, dataset, modelo)`, escolhendo a técnica com maior fairness DP na validação. O ganho da técnica escolhida é então medido no teste. O braço `None` é a referência do ganho.

## Variantes

- `V0`: recompensa original.
- `V1`: remove o termo linear de acurácia.
- `V2`: remove todos os termos de fairness.
- `V3a`: remove apenas o bônus de aproximação à meta.
- `V3b`: remove apenas a penalidade multiplicativa de `acc_floor`.
- `V5`: seleção uniforme, sem atualização EXP3.
- `V6`: não trunca recompensas negativas; aplica `sigmoid(raw)` para mapear toda recompensa real para `(0,1)`, preservando a ordem.
- `V7`: normalização afim fixa proposta: `reward = (raw + 3,01) / 6,02`, com faixa teórica conservadora `raw ∈ [-3,01, 3,01]`.

A faixa de V7 vem de `delta_fair ∈ [-1,1]`, `gap_reduction ∈ [-0,98,0,98]`, `fairness_focus=2` e `reward_lambda * delta_acc ∈ [-0,05,0,05]`. Valores fora da faixa são limitados aos extremos.

## Estado do ambiente e custo medido

A validação V0 reproduziu as recompensas do código original em 20 iterações para `seed=0`, com diferença máxima `0,000e+00`.

Uma execução de `income/lr`, `seed=0`, com 500 iterações levou `14,15 s`. A projeção da primeira rodada aprovada é `160 × 14,15 s = 2.264,55 s`, aproximadamente `0,629 h` (37,7 minutos), abaixo do limite de quatro horas.

Durante a validação, o ambiente atual detectou `SMOTE` instalado. A rodada corrigida inclui esse braço, produzindo `K=8`, para que a técnica funcione no mesmo executor. `Massaging` e `DIR` continuam excluídos por não fazerem parte da rodada aprovada.

## Sementes e acúmulo

A semente é fixada antes do carregamento e da subamostragem. A divisão usa a mesma semente em todos os `train_test_split`. O XGBoost é interceptado em tempo de execução com `seed=seed` e `nthread=1`.

O treinamento não acumula dados entre iterações: cada técnica é aplicada à cópia da base original de treino. O atributo `train_data` interno é atualizado apenas para compatibilidade/logging. A recompensa de cada iteração compara o modelo treinado com o mesmo `base_model`, não com o modelo da iteração anterior.

## Validação e custo

Antes da rodada completa, executar a validação V0 com 20 iterações:

```text
$env:PYTHONPATH = "src;scripts"; python -m reward_ablation.run_ablation --seeds 0 --datasets income --models lr --n-iters 20 --out-dir legacy/reward_ablation/output_validation
```

A execução deve parar se a diferença máxima de recompensa for `>= 1e-10`.

A estimativa de custo deve ser feita com uma execução completa de 500 iterações antes da rodada. A primeira rodada contém `2 × 1 × 8 × 10 = 160` execuções completas. Se a projeção exceder quatro horas, não iniciar a rodada integral; reduzir para 10 sementes ou somente `lr`, conforme decisão registrada no relatório.

Depois da estimativa e da aprovação operacional:

```text
$env:PYTHONPATH = "src;scripts"; python -m reward_ablation.run_ablation --seeds 0-9 --datasets income,employment --models lr --out-dir legacy/reward_ablation/output_round1
python legacy/reward_ablation/analyze_ablation.py legacy/reward_ablation/output_round1/per_seed.csv
```

O executor retoma combinações já gravadas em `per_seed.csv`.

## Saídas

- `per_seed.csv`: uma linha por iteração;
- `final_per_seed.csv`: última iteração de cada combinação;
- `aggregated.csv`: resumo por variante e combinação;
- `comparisons.csv`: diferenças pareadas variante menos V0, bootstrap de 10.000 reamostragens, Wilcoxon e Holm;
- `relatorio_ablacao.md`: aplicação literal do critério fixado;
- `run_config.json`: configuração da execução.
