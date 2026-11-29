# Piloto curto de regressao ACS

Pacote autocontido: nao importa `src/`, `scripts/` ou `decomposition_analysis/`.

## Passos

```text
pip install -r legacy/regression_pilot/requirements.txt
python -m pytest tests/test_regression_pilot.py -q
$env:PYTHONPATH = "legacy"; python -m regression_pilot.run_pilot --out legacy/regression_pilot/output --seeds 20 --n 10000
$env:PYTHONPATH = "legacy"; python -m regression_pilot.analyze_pilot legacy/regression_pilot/output
```

O dado principal e ACS Income 2018, estado CA, via folktables. O alvo e `PINCP`; linhas com `PINCP <= 0` ou nao finito sao removidas, e a contagem removida fica em `data_metadata.json`. O grupo e `z = (RAC1P != 1)`. A lista de features vem de `ACSIncome.features` e o carregador falha se `PINCP` aparecer nela, evitando vazamento.

As tecnicas sao `None`, pesos por bins de quantis do alvo, `p(z)p(y)/p(z,y)`, e alinhamento de quantis do alvo de treino por grupo para a distribuicao agregada. A primeira e uma aproximacao binned do principio de FairReweighing (Xi e Yu, arXiv:2511.11459), que propoe estimacao de densidade por KDE ou radius-neighbor; portanto este piloto nao apresenta a tecnica do artigo como nova. O teste sempre usa o alvo original.

Para cada semente, modelo e tecnica sao gravados RMSE, MAE, R2, medias e tamanhos por grupo, gaps simples, e GE de Speicher com alpha 2 e alpha 1 para `max(pred, 0)` (o modulo GE exige x nao-negativo). Os recortes sao `pred` e `abs_error`; cada linha verifica `abs(total - (delta_w + delta_b)) <= 1e-8`.

A analise usa diferencas pareadas tecnica - None, bootstrap percentile com 10.000 reamostragens, Wilcoxon bicaudal e Holm sobre todas as comparacoes. O relatorio aplica literalmente C1/C2 e conclui `PARA` se qualquer condicao falhar. Communities and Crime fica fora deste piloto curto.

## Resumo do artigo lido (10 linhas)

1. FairReweighing generaliza reweighting de classificacao para regressao.
2. O objetivo de fairness e separacao, isto e, predicao independente do grupo condicionado ao alvo.
3. A tecnica atribui pesos proporcionais a `p(z)p(y)/p(z,y)`.
4. Como y e z podem ser continuos, estima densidades em vez de contar frequencias.
5. O artigo implementa estimacao por radius-neighbor e por KDE.
6. Tambem propoe uma metrica de informacao mutua condicional para separacao.
7. A metrica aceita grupo categorico ou sensivel continuo.
8. Os experimentos de regressao incluem dado sintetico, Law School e Communities and Crime.
9. Ha ainda SCUT-FBP5500 com VGG-16 e experimentos de classificacao German Credit e Heart Disease.
10. Os autores relatam menor violacao de separacao com acuracia comparavel, mas reconhecem riscos de estimacao e mudanca treino-teste.