# Análise de variantes da recompensa — rodada 2

O protocolo é definido por [manifest.json](../src/reward_ablation_round2/manifest.json), única fonte de
verdade da rodada. O executor recusa sementes, modelos, número de amostras ou
iterações divergentes do manifesto.

- ACSIncome, estado CA, `num_samples=10000`;
- sementes novas `10-29`;
- modelos `lr` e `xgb`;
- 500 iterações;
- variantes `V0,V1,V2,V3a,V5,V6b,V7b`;
- braços: seis técnicas básicas, `SMOTE` e `None`; Massaging/DIR ficam fora;
- `R = 0,288226823066`, congelado a partir do p99 de `abs(raw_reward)` do V0 income da rodada 1.

A métrica principal é `G`, a média nas iterações 401-500 de `100 * (test_fairness - none_test_fairness)`, em pontos percentuais de DP. `G_final` é a iteração 500. A técnica estática é escolhida pela maior fairness na validação; seu ganho é reportado no teste. A razão `G_V0 / ganho estático` só deve ser calculada quando o ganho estático for pelo menos 2 p.p.

Cada linha de `per_seed.csv` também registra o baseline por semente e modelo:
`baseline_dp_gap_pp = 100 * (1 - none_test_fairness)` e `none_test_acc`.

V6b usa `sigmoid(raw)` sem clipping em zero. V7b usa `(raw + R)/(2R)`, limitado a `[0,1]`. V0, V1, V2, V3a e V5 mantêm as definições da rodada 1.

O modelo é treinado de novo em cada iteração sobre os dados originais de treino; a recompensa compara cada modelo com o mesmo `base_model`. A divisão e a amostra são pareadas por semente. XGBoost é interceptado com `seed=seed` e `nthread=1`.

## Execução em lotes

O custo medido foi `14,69 s` por execução `lr` e `189,58 s` por execução `xgb`. As 280 execuções projetam aproximadamente 7,94 horas. Por isso, executar em dois lotes:

```text
python scripts/run_acsincome_round2.py --seeds 10-19 --models lr,xgb --out-dir experiments/acsincome_round2/reproduction/batch_10_19
python scripts/run_acsincome_round2.py --seeds 20-29 --models lr,xgb --out-dir experiments/acsincome_round2/reproduction/batch_20_29
```

O executor calcula 280 células (`20 × 2 × 7`). Cada célula é gravada
atomicamente em `cells/seed_<seed>_<model>_<variant>.csv`; uma queda deixa
somente uma célula ausente, nunca uma linha cortada. Ao final, o executor exige
500 iterações por célula antes de produzir `per_seed.csv`.
Antes de retomar, ele exige que o CSV existente tenha schema consistente e
somente combinações completas; uma combinação parcialmente gravada precisa ser
movida para fora do diretório e executada novamente. Cada atualização do CSV é
feita por substituição atômica. Ao terminar, o executor valida todas as
`20 × 2 × 7` combinações e as 500 iterações de cada combinação antes de
anunciar sucesso.

## Manifesto, proveniência e auditoria de cobertura

Cada rodada grava `run_provenance.json` com o manifesto, comando, commit Git,
estado de alterações locais, versões de Python e pacotes, lista de políticas e
K. A seleção de políticas usa somente validação; o conjunto de teste é usado
somente depois da escolha.

O artefato arquivado `reward_ablation_round2/output_10_19/per_seed.csv` contém
somente as sementes 10--19 (10 repetições), e não as 20 sementes 10--29
descritas na configuração planejada. Ele está no arquivo externo
`C:\Users\luizf\Documents\Falcon\archive\superseded_and_raw_outputs_2026-11-28.zip`;
por isso, a acurácia do baseline `None` desse artefato não deve ser apresentada
como uma estatística baseada em 20 repetições. As referências estáticas foram
recalculadas para as 20 sementes e os dois modelos, sem sobrescrever a rodada
original; `output_static_10_29/static_reference_10_29.csv` e a auditoria
`output_static_10_29/ratio_audit_10_29.csv` também estão nesse ZIP externo.

A razão `G_V0 / ganho estático` tem dois filtros independentes: o ganho
estático precisa ser pelo menos 2 p.p. e `G_V0` precisa existir para a
semente/modelo. No recálculo estático, o primeiro filtro deixa 20/20
repetições para `lr` e 13/20 para `xgb` (sementes 10, 13, 14, 15, 16, 17,
18, 20, 21, 23, 24, 26 e 27). Portanto, a frase “13 repetições” refere-se
somente ao `xgb`, não aos dois modelos. A auditoria dos numeradores disponíveis
está em `output_static_10_29/ratio_audit_10_29.csv` dentro do ZIP; ela marca
como ausentes os `G_V0` das sementes 20--29, que ainda não foram executadas
na rodada dinâmica.

## Análise

```text
python scripts/analyze_round2.py experiments/acsincome_round2/reproduction/batch_10_19/per_seed.csv --output-dir experiments/acsincome_round2/reproduction/batch_10_19
```

O analisador é somente-leitura para o arquivo de entrada: rejeita linhas
malformadas, duplicatas e cobertura incompleta, e nunca corrige o CSV original.
Se precisar recalcular `none_test_acc`, ele grava
`per_seed_enriched.csv` no diretório de saída. Para a análise conjunta,
concatenar os dois `per_seed.csv` em um arquivo novo e validado antes de
executar o analisador. A análise calcula bootstrap com 10.000 reamostragens,
Wilcoxon pareado bicaudal, Holm sobre as 12 comparações e contagens de piora,
melhora e empate. O relatório contém C0-C3 e limitações. Também gera
`resultados.tex`, com comandos e tabelas para `\input` no artigo; os números não
devem mais ser copiados manualmente. A tabela de diferenças compara cada
variante com V0, usa o IC 95% bootstrap com semente fixa `20261024`, e conta
quantas sementes têm V0 melhor (`G_V0 > G_variante`).

A fração `top2_fraction` é calculada somente nas iterações 401--500. Para cada
semente, modelo e variante, ela é a média de `static_top2`, que vale 1 quando
a técnica escolhida pelo bandit pertence às duas políticas estáticas com maior
fairness na validação daquela semente e modelo, e 0 caso contrário. A tabela
final agrega essa fração por modelo e variante.

Na tabela de baseline, a parcela eliminada é
`ganho_estatico_pp / baseline_dp_gap_pp`, isto é, a fração do gap de DP do
`None` removida pela melhor técnica estática escolhida na validação e avaliada
no teste. A tabela de diferenças usa `variante - V0`; portanto, uma diferença
negativa indica vantagem de V0, e a coluna `V0 vence` conta essas sementes.

## Testes de protocolo

```text
python -m pytest tests/test_validation.py tests/test_protocol.py -q -m "not slow"
python -m pytest tests/test_protocol.py -q -m slow
```

Os testes cobrem a contagem de 280 células, reprodutibilidade da amostra e da
divisão, rejeição de CSV truncado e a reprodução do V0 original na semente 10.
