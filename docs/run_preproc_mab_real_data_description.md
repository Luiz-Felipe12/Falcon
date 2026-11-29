# Descrição detalhada: `run_preproc_mab_real_data.py`

Este documento descreve, passo a passo, como o script [scripts/run_preproc_mab_real_data.py](scripts/run_preproc_mab_real_data.py) funciona, quais são seus componentes principais, fluxos de dados, dependências e pontos a observar durante a execução.

**Resumo:**
- Objetivo: carregar datasets reais (ACSIncome, ACSTravelTime, ACSEmployment e COMPAS), executar pré-processamento automatizado via um agente MAB (`PreprocMAB`) e registrar resultados por iteração.
- Saída principal: CSV com resultados combinados salvo em `results/`.

## Pré-requisitos
- Python (recomendado em ambiente isolado).
- Bibliotecas mencionadas no script: `pandas`, `numpy`, `scikit-learn`, `folktables`, `aif360` (opcional), `imbalanced-learn`. O script também menciona compatibilidade de `pandas` com `numpy` (problemas comuns com NumPy 2.x).
- Recomendações do script em caso de erro de importação do `pandas`:
  1. Criar ambiente separado com `python=3.10` e `numpy=1.26` via conda (exemplo no script).
  2. Ou fazer downgrade rápido do `numpy` com `pip install 'numpy<2' --upgrade`.

## Arquivos relevantes
- Script principal: [scripts/run_preproc_mab_real_data.py](scripts/run_preproc_mab_real_data.py)
- Código fonte do projeto importado: `src/` (ex.: `preproc_mab`, `utils`, etc.).
- Diretório de saída: `results/` (CSV final salvo com timestamp).

## Visão geral do fluxo
1. Importações e checagens iniciais (tratamento especial para import de `pandas`).
2. Definição de helpers para baixar/ler datasets reais:
   - `download_compas_if_needed()` — baixa o CSV do COMPAS do repositório ProPublica quando necessário.
   - `load_acs_income(state, num_samples)` — baixa e converte ACSIncome via `folktables` e binariza o grupo protegido.
   - `load_acs_travel_time(state, num_samples)` — similar para ACSTravelTime.
   - `load_acs_employment(state, num_samples)` — similar para ACSEmployment.
   - `load_custom_dataset(name, state, num_samples)` — wrapper que escolhe um dataset entre `income`, `employment`, `compas`.
3. Loop principal (executado quando `__main__`):
   - Define `datasets_to_run = ['income', 'employment', 'compas']`.
   - Para cada dataset:
     a. Carrega `X, y, z` via `load_custom_dataset`.
     b. Realiza splits em `Train / Val / Unlabeled / Test` com proporções efetivas: `Train=20%`, `Val=20%`, `Unlabeled=30%`, `Test=30%` (detalhe no item "Splits").
     c. Treina um modelo base (sem pré-processamento) via `model_training(...)` do utilitário `src/utils.py`. O método usado é `ml_method = 'lr'` (regressão logística).
     d. Instancia `PreprocMAB(...)` passando os conjuntos apropriados (train, unlabeled, val) e `ml_method`.
     e. Executa `N_ITERS` iterações (no script `N_ITERS = 500`) onde, a cada iteração:
        - Calcula probabilidades de seleção das políticas: `p = (1 - mab.gamma) * (mab.w / np.sum(mab.w)) + mab.gamma / mab.K`.
        - Chama `mab.make_query(base_model)` que seleciona uma política (braço), aplica pré-processamento e retorna um modelo treinado (com a política aplicada).
        - Registra métricas: `mab.last_action` (contém `arm`, `policy`, `p`, `gamma`), `mab.last_metrics` (contém `raw`, `delta_fair`, `delta_acc`, etc.).
        - Calcula `reward_numeric` como `max(0.0, raw / max(1e-12, mab.max))` — ou seja, normaliza o reward bruto pelo máximo observado (`mab.max`).
        - Armazena histórico e resultados por iteração.
     f. Ao final do dataset, imprime um resumo e adiciona os resultados ao `combined_results`.
   - Depois de processar todos os datasets, salva `combined_results` em CSV no diretório `results/` com nome `experimento_mab_combined_{timestamp}.csv`.

## Detalhes das funções auxiliares

- `download_compas_if_needed()`
  - Tenta identificar onde o `aif360` espera encontrar o arquivo COMPAS. Se `aif360` estiver instalado, tenta construir um caminho dentro do pacote `aif360` (`aif360/.../data/raw/compas/compas-scores-two-years.csv`).
  - Se `aif360` não estiver disponível, configura um caminho local dentro de `data/compas/` do projeto.
  - Se o arquivo não existir, usa `urllib.request.urlretrieve` para baixar do repositório ProPublica.
  - Retorna o caminho onde o CSV foi salvo (ou `None` em caso de falha).

- `load_acs_income(state, num_samples)` (e equivalentes para `travel_time` e `employment`)
  - Usa `folktables.ACSDataSource` para baixar os dados do ACS (ano 2018, 1-Year) para o `state` especificado.
  - Converte o DataFrame para arrays numpy via `ACSIncome.df_to_numpy(acs_data)` — que já retorna `(features, label, group)` no formato esperado pelo projeto.
  - Binariza `group` transformando `group != 1` em `1` (assumindo que `1` = Branco = privilegiado).
  - Se `num_samples` for fornecido e menor que o tamanho do dataset, reduz amostras com seleção aleatória sem reposição.
  - Retorna `(features, label, group)` como `numpy.ndarray`.

- `load_custom_dataset(name, state, num_samples)`
  - Direciona para as funções ACS acima para `income` e `employment`.
  - Para `compas`, segue estes passos:
    1. Chama `download_compas_if_needed()` para garantir que o CSV exista.
    2. Tenta usar `load_dataset('COMPAS')` do utilitário do projeto (se disponível) para obter `data, label, z` já prontos.
    3. Se falhar, tenta localizar um CSV local (duas paths tentadas dentro de `data/compas/`).
    4. Lê o CSV com `pandas`, extrai `y` a partir de `two_year_recid`, e tenta derivar `z` a partir de `race` (ou `sex`).
    5. Seleciona colunas numéricas para `X` e (opcionalmente) reduz para `num_samples` amostras.

## Splits de dados (detalhe numérico)
- O script faz sequencialmente:
  1. `train_test_split(X, test_size=0.8, random_state=42)` → `Train = 20%`, `X_temp = 80%`.
  2. `train_test_split(X_temp, test_size=0.75, random_state=42)` → `Val = 25% of X_temp = 20%` do total, `X_rest = 60%`.
  3. `train_test_split(X_rest, test_size=0.5, random_state=42)` → `Unlabeled = 30%`, `Test = 30%`.

  Resultado final: `Train 20% / Val 20% / Unlabeled 30% / Test 30%`.

## Treinamento base e MAB
- `model_training(X_train, y_train, X_val, y_val, ml_method)` — função do utilitário `src/utils.py` que retorna um estimador (no caso `ml_method='lr'`, espera-se um classificador de regressão logística). O modelo base é treinado uma única vez e mantido fixo para todas as iterações: ele serve como referência para medir ganhos de fairness e acurácia das políticas.
- `PreprocMAB(...)` — classe central (implementada em `src/preproc_mab.py`) que representa um Multi-Armed Bandit sobre políticas de pré-processamento. O script assume a existência das propriedades e métodos seguintes na instância `mab`:
  - `mab.K`: número de braços/políticas.
  - `mab.policies`: lista de objetos de política com `name`.
  - `mab.w`: vetor de pesos para cada braço.
  - `mab.gamma`: taxa de exploração atual (valor entre 0 e 1). No comentário do script: começa em ~50% e decai até um piso de 5% (essa lógica de decaimento está internamente em `PreprocMAB`).
  - `mab.make_query(base_model)`: seleciona uma política (braço), aplica pré-processamento, treina (ou re-treina) um modelo, e atualiza `mab.last_action` e `mab.last_metrics` com os resultados.
  - `mab.last_action`: dicionário com chaves típicas: `arm` (índice do braço selecionado), `policy` (nome), `p` (probabilidade de seleção), `gamma` (valor usado naquela ação).
  - `mab.last_metrics`: dicionário com métricas resultantes, ex.: `raw` (reward bruto), `delta_fair`, `delta_acc`.

## Loop de iterações (detalhes matemáticos)
- Em cada iteração `t`:
  - O script calcula a probabilidade mista `p` usada apenas para monitoramento/print:
    p = (1 - gamma) * (w / sum(w)) + gamma / K
    onde `gamma` é `mab.gamma`, `w` são os pesos atuais dos braços e `K` é o número de braços.
  - `mab.make_query(base_model)` efetivamente escolhe um braço (com base em pesos/estratégia interna), aplica a política ao conjunto de treinamento (pode usar `X_un` como dados não rotulados para tarefas de pré-processamento sem supervisão) e retorna um `model` que é avaliado no `X_test`.
  - As métricas em `mab.last_metrics` são usadas para compor o registro de resultados. O campo `raw` é normalizado por `mab.max` antes de ser registrado como `reward`.

## Saída e salvamento
- Para cada iteração, o script armazena no `history` local e em `resultados` informações como: `iteracao`, `dataset_name`, `arm_selecionado`, `reward`, `delta_fair`, `delta_acc`, `test_acc`, `gamma`.
- Ao final de todos os datasets, se `combined_results` não for vazio, salva um CSV em `results/` com nome `experimento_mab_combined_{timestamp}.csv`.

## Mensagens, logs e pontos de atenção
- O script tem várias mensagens de `print` para acompanhar o progresso (download, redução de amostras, distribuição de labels/grupos, iterações do MAB, probabilidades e pesos das políticas).
- Importante: a função `model_training` e a própria `PreprocMAB` são partes do código fonte em `src/` (não descritas aqui). Para entender exatamente como as políticas transformam `X` e como `make_query` atualiza os pesos é preciso consultar `src/preproc_mab.py` e `src/utils.py`.

## Como executar
1. Certifique-se de ter as dependências instaladas (usar ambiente virtual é recomendado).
2. Rodar o script (diretório `scripts/`):

```bash
python scripts/run_preproc_mab_real_data.py
```

3. Saída: CSV(s) em `results/` e impressões no console com o histórico por dataset.

## Recomendações para testes rápidos
- Usar `num_samples` menores ao chamar `load_custom_dataset` se quiser rodar experiments rápidos (o script já passa `num_samples=10000` nas chamadas internas). Modificar `datasets_to_run` para testar dataset por dataset.
- Reduzir `N_ITERS` para um número menor (ex.: 10) para validação rápida.

## Possíveis pontos de falha e soluções
- ImportError em `pandas` devido a incompatibilidade com NumPy 2.x: seguir recomendações no início do script.
- `COMPAS` não disponível: o script tenta baixar automaticamente; se houver bloqueio de rede, colocar manualmente o CSV em `data/compas/compas-scores-two-years.csv`.
- Comportamento do `PreprocMAB`: se desejar entender/alterar a estratégia de exploração/atualização de pesos, inspecionar `src/preproc_mab.py`.

## Conclusão
O script é um pipeline experimental que combina dados reais (ACS e COMPAS) com um agente MAB de seleção de técnicas de pré-processamento. Ele:
- prepara e binariza atributos sensíveis,
- divide os dados em `Train/Val/Unlabeled/Test` com proporções 20/20/30/30,
- treina um modelo base (referência) e executa um MAB que testa políticas em loop,
- registra métricas por iteração e salva um CSV consolidado com os resultados.

Arquivo de referência do script: [scripts/run_preproc_mab_real_data.py](scripts/run_preproc_mab_real_data.py)

---
Documento gerado automaticamente para acompanhar e explicar o fluxo do script.
