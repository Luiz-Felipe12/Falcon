import numpy as np
from utils import model_training
    
class Decouple():
    """
        A disagreement-based fairness-aware AL algorithm. 𝐷-𝐹𝐴2𝐿 selects samples for which the decoupled models, 
        trained separately on different sensitive groups, provide different predictions.
        
        Classe `Decouple`:
        Implementa uma estratégia de Active Learning (AL) sensível à fairness baseada em
        desacordo entre modelos "decoupled". Para cada grupo sensível é treinado um
        modelo usando apenas as amostras daquele grupo; amostras do pool não rotulado
        são selecionadas quando as probabilidades preditas pelos modelos divergirem
        mais que um limiar `alpha`.

        Comportamento principal:
        - Treina um modelo por grupo sensível usando `model_training` (de `utils`).
        - Calcula as probabilidades preditas de classe positiva em todo o pool.
        - Marca amostras cujo desacordo entre quaisquer dois modelos > `alpha`.
        - Seleciona `num_examples` desses índices (complementando aleatoriamente se
            houver menos amostras discrepantes do que o pedido).
        - Move as amostras selecionadas do pool para o conjunto de treino e
            retorna um modelo re-treinado com os dados atualizados.
            
        Parâmetros:
        - train_data, train_label, train_z: dados, rótulos e atributos sensíveis do conjunto de treino.
        - un_data, un_label, un_z: dados, rótulos e atributos sensíveis do pool não rotulado.
        - val_data, val_label, val_z: dados, rótulos e atributos sensíveis do conjunto de validação.
        - alpha: limiar de desacordo entre modelos para seleção de amostras.
        - ml_method: algoritmo de machine learning para treinamento dos modelos.
    """
    def __init__(self, train_data, train_label, train_z, un_data, un_label, un_z, val_data, val_label, val_z, alpha, ml_method, random_state=None):
        self.train_data = train_data
        self.train_label = train_label
        self.train_z = train_z
        self.un_data = un_data
        self.un_label = un_label
        self.un_z = un_z
        self.val_data = val_data
        self.val_label = val_label
        self.val_z = val_z

        self.alpha = alpha
        self.ml_method = ml_method
        # Número de grupos sensíveis (ex.: valores possíveis do atributo z).
        # Usa `val_z` como referência; assumir que `val_z` contém todos os grupos.
        self.num_groups = len(np.unique(self.val_z))
        # Controle de aleatoriedade para escolhas randômicas (previsível quando seed fornecida)
        # Persistimos o gerador para preservar a sequência entre chamadas a make_query.
        self.rng = np.random.RandomState(random_state)

    def make_query(self, num_examples):
        # Pequenas validações iniciais e preparação da RNG
        # se não houver pool restante, apenas retreina e retorna o modelo
        n_pool = len(self.un_data)
        if n_pool == 0:
            return model_training(self.train_data, self.train_label, self.val_data, self.val_label, self.ml_method)

        # Ajusta `num_examples` se o pedido exceder o pool restante
        if num_examples > n_pool:
            num_examples = n_pool

        # Usa o RNG persistido no objeto para manter sequência entre chamadas
        rng = self.rng

        # 1) Para cada grupo sensível, treina um modelo usando apenas exemplos
        #    do conjunto de treino pertencentes àquele grupo.
        y_hats = []
        for z_value in range(self.num_groups):
            # `indices` é um vetor booleano para filtrar `train_*` pelo grupo z_value
            indices = (self.train_z == z_value)
            # treina o modelo específico do grupo (usa validação para ajuste)
            model = model_training(self.train_data[indices], self.train_label[indices], self.val_data, self.val_label, self.ml_method)
            # obtém a probabilidade prevista da classe positiva para todo o pool
            y_hat = model.predict_proba(self.un_data)[:,1]
            y_hats.append(y_hat)

        # 2) Determina quais amostras do pool apresentam desacordo entre quaisquer
        #    dois modelos maior que o limiar `alpha`.
        diff_indices = np.zeros(len(self.un_label), dtype=bool)
        # compara todos os pares i,j de modelos
        for i in range(self.num_groups - 1):
            for j in range(i+1, self.num_groups):
                # marca True onde |p_i - p_j| > alpha
                diff_indices += np.abs(y_hats[i] - y_hats[j]) > self.alpha

        # índices no pool que excedem o limiar de desacordo
        temp_indices = np.arange(n_pool)[diff_indices]

        # 3) Seleção final de `num_examples` índices:
        # - Evita duplicatas ao complementar com amostras aleatórias;
        # - Se não houver amostras discrepantes suficientes, escolhe entre os
        #   restantes do pool (excluindo já discrepantes) para completar a cota.
        if len(temp_indices) == 0:
            # nenhum desacordo: escolhe aleatoriamente do pool inteiro
            sel_indices = rng.choice(np.arange(n_pool), num_examples, replace=False)
        else:
            if len(temp_indices) < num_examples:
                needed = num_examples - len(temp_indices)
                # disponíveis para completar: indices do pool que NÃO estão em temp_indices
                remaining = np.setdiff1d(np.arange(n_pool), temp_indices, assume_unique=True)
                # se remaining menor que needed, ajusta needed
                if needed > len(remaining):
                    needed = len(remaining)
                temp_indices_ = rng.choice(remaining, needed, replace=False) if needed > 0 else np.array([], dtype=int)
                sel_indices = np.concatenate((temp_indices, temp_indices_), axis=0)
            else:
                sel_indices = rng.choice(temp_indices, num_examples, replace=False)

        # Garante que índices selecionados sejam inteiros e únicos
        sel_indices = np.unique(sel_indices).astype(int)

        # 4) Move as amostras selecionadas do pool (`un_*`) para o treino (`train_*`).
        self.train_data = np.concatenate((self.train_data, self.un_data[sel_indices]), axis=0)
        self.train_label = np.concatenate((self.train_label, self.un_label[sel_indices]), axis=0)
        self.train_z = np.concatenate((self.train_z, self.un_z[sel_indices]), axis=0)

        # Remove as amostras selecionadas do pool para não serem reutilizadas.
        self.un_data = np.delete(self.un_data, sel_indices, axis=0)
        self.un_label = np.delete(self.un_label, sel_indices, axis=0)
        self.un_z = np.delete(self.un_z, sel_indices, axis=0)
        
        # 5) Retreina um modelo com o conjunto de treino atualizado e retorna-o.
        model = model_training(self.train_data, self.train_label, self.val_data, self.val_label, self.ml_method)
        return model