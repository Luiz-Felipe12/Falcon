# Passo 0 — Leitura da recompensa do PreprocMAB

## Escopo

Esta etapa foi somente de leitura. Nenhum experimento foi executado e nenhum arquivo em `src/`, `scripts/` ou `decomposition_analysis/` foi alterado.

Foram analisados:

- `src/preproc_mab.py`
- `scripts/run_preproc_mab_real_data.py`
- `src/utils.py`, para verificar treinamento e sementes do XGBoost

## (a) Fórmula exata da recompensa

A recompensa é calculada em `PreprocMAB.cal_reward`.

### Métrica de fairness

A métrica usada é demographic parity (DP), calculada no conjunto de **validação**:

```text
fairness_score = 1 - |P(y_hat = 1 | z = 0) - P(y_hat = 1 | z = 1)|
```

Assim, quanto maior o valor, melhor a fairness.

O código calcula:

```text
delta_fair = fairness_atual - fairness_anterior
```

### Bônus de aproximação à meta

A meta padrão é:

```text
fairness_target = 0.98
```

O progresso em direção à meta é calculado como:

```text
prev_gap = max(0, fairness_target - fairness_anterior)
curr_gap = max(0, fairness_target - fairness_atual)
gap_reduction = prev_gap - curr_gap
```

O termo de fairness usado na recompensa é:

```text
fair_term = delta_fair + fairness_focus * gap_reduction
```

Com o valor padrão do executor:

```text
fairness_focus = 2.0
```

### Termo de acurácia

A acurácia também é calculada na **validação**:

```text
delta_acc = acc_atual - acc_anterior
```

O peso padrão usado pelo executor é:

```text
reward_lambda = 0.05
```

Embora o construtor de `PreprocMAB` tenha default `0.3`, o script passa explicitamente `0.05`.

### Penalidade de perda de acurácia

O limite padrão é:

```text
acc_floor = 0.03
```

Se a perda de acurácia não exceder esse limite, a recompensa bruta é:

```text
raw = fair_term + reward_lambda * delta_acc
```

Se:

```text
delta_acc < -acc_floor
```

é aplicado o fator:

```text
penalty = max(0, 1 + (delta_acc + acc_floor) / acc_floor)
raw = fair_term * penalty + reward_lambda * delta_acc
```

Portanto, a penalidade reduz multiplicativamente o termo de fairness quando há perda excessiva de acurácia. O termo linear de acurácia continua sendo somado.

### Normalização e clipping

A normalização é adaptativa:

```text
max_val = maior raw positivo observado até o momento
max = max_val, quando max_val > 0
reward_normalizada = raw / max(1e-12, max)
```

A recompensa entregue ao bandit é truncada inferiormente em zero:

```text
reward = max(0, reward_normalizada)
```

Logo, o EXP3 não recebe recompensas negativas.

### Conjunto usado

| Finalidade | Conjunto |
|---|---|
| Recompensa de fairness | Validação |
| Comparação de acurácia na recompensa | Validação |
| Registro da acurácia por iteração no executor | Teste |
| Pool não rotulado | Não é usado diretamente na recompensa |

O executor passa `base_model` para `make_query` em todas as iterações. Assim, a recompensa compara o modelo novo com o modelo inicial, e não necessariamente com o modelo treinado na iteração imediatamente anterior.

## (b) Entrada no EXP3

Não há um caminho ε-greedy separado. O código usa EXP3 com mistura uniforme controlada por `gamma`:

```text
p = (1 - gamma) * (w / sum(w)) + gamma / K
```

onde `K` é o número de braços e `w` são os pesos dos braços.

### Parâmetros padrão

```text
gamma_init  = 0.5
gamma_min   = 0.05
gamma_decay = 0.992
```

A cada iteração:

```text
gamma_t = max(gamma_min, gamma_init * gamma_decay^t)
```

`gamma` controla somente a exploração na distribuição `p`.

### Atualização dos pesos

Depois de selecionar o braço `arm`, o estimador de importância é:

```text
x = reward / p[arm]
```

A taxa de aprendizado `eta` é fixa durante a execução. Quando não é informada explicitamente:

```text
eta = sqrt(log(K) / (K * n_iters_estimate))
```

Com o padrão do código:

```text
n_iters_estimate = 500
```

A atualização é:

```text
w[arm] = w[arm] * exp(eta * x)
w = w / max(w)
```

A normalização dos pesos preserva a escala relativa e evita divergência numérica.

## (c) Possibilidade de trocar a recompensa

O código não oferece um parâmetro de função injetável para a recompensa.

Ainda assim, não é necessário editar `src/` para as variantes da recompensa: uma subclasse de `PreprocMAB` pode sobrescrever `cal_reward` dentro de `reward_ablation/`.

Para a variante de seleção uniforme, será necessário sobrescrever também `make_query` ou implementar um executor próprio, porque a seleção do braço ocorre internamente nesse método.

A lista de políticas também é criada dentro do construtor de `PreprocMAB`. Portanto, mudanças na lista de braços devem ser implementadas por subclasse, wrapper ou cópia em `reward_ablation/`.

## (d) Sementes

O executor original não recebe uma semente por execução.

### Divisão e amostragem

O script usa:

```python
np.random.seed(42)
```

A divisão dos dados usa `random_state=42` em todas as chamadas de `train_test_split`:

1. treino e restante;
2. validação e restante;
3. pool não rotulado e teste.

A subamostragem feita durante o carregamento pode ocorrer antes de `np.random.seed(42)`, pois o seed é definido depois do carregamento do dataset.

### Bandit e políticas

Os sorteios do bandit e os sorteios aleatórios das políticas usam o estado global do NumPy. Não há um gerador local nem uma seed específica do bandit no executor original.

### XGBoost

Em `src/utils.py`, o XGBoost é configurado originalmente com:

```text
seed = 42
nthread = -1
```

Assim, a seed do XGBoost também não depende da seed da execução.

Para o executor novo, a abordagem prevista é interceptar `xgb.train` em tempo de execução, sem alterar `src/`, forçando:

```text
seed = seed_da_execucao
nthread = 1
```

## Variantes propostas

As seis políticas sempre presentes no código são:

- `SampleWeight`
- `ReweighingCell`
- `FairPositiveOversample`
- `FairDualOversample`
- `GroupOversample`
- `ClassGroupBalance`

Além delas, existe o braço `None`.

`SMOTE`, `Massaging` e `DisparateImpactRemover` só são adicionados quando suas dependências estão disponíveis. Caso contrário, não devem ser tratados como técnicas efetivamente disponíveis; a condição do ambiente deverá ser registrada no README do experimento.

### Lista ajustada

| Variante | Definição |
|---|---|
| V0 | Recompensa completa, referência |
| V1 | Somente fairness: remove o termo `reward_lambda * delta_acc`, mantendo o bônus de meta e a penalidade de `acc_floor` |
| V2 | Somente acurácia: remove `delta_fair` e `fairness_focus * gap_reduction`, mantendo o termo de acurácia e a restrição de `acc_floor` |
| V3a | Remove somente o bônus de aproximação à meta: `fairness_focus * gap_reduction` |
| V3b | Remove somente a penalidade multiplicativa de `acc_floor` |
| V3c | Remove somente o termo linear de acurácia, preservando os demais componentes, inclusive a penalidade |
| V4a | `reward_lambda` multiplicado por `0.5` |
| V4b | `reward_lambda` multiplicado por `2` |
| V4c | `fairness_focus` multiplicado por `0.5` |
| V4d | `fairness_focus` multiplicado por `2` |
| V5 | Seleção uniformemente aleatória, sem atualização EXP3 |

V1 e V3c são deliberadamente diferentes: V1 remove toda a contribuição direta da acurácia, enquanto V3c remove apenas o termo linear e mantém a penalidade de perda de acurácia.

## Próximo passo condicionado à aprovação

Antes da rodada completa, o executor novo deverá validar V0 em uma semente fixa e 20 iterações, comparando as recompensas por iteração com o código original.

Se qualquer diferença for igual ou superior a `1e-10`, a execução deverá parar e o resultado deverá ser reportado.
