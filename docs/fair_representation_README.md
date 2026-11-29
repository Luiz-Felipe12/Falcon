**Fair Representation Learning (adversarial)**

- **O que faz:** identifica features que são proxies do grupo protegido (mutual information) e treina uma representação latente onde informação sobre o grupo protegido é removida via treino adversarial.
- **Script:** [demos/fair_representation.py](demos/fair_representation.py)
- **Dependências:** veja `requirements-fairness.txt`.

Uso mínimo:

```
python demos/fair_representation.py --data data/your.csv --protected gender --target outcome --epochs 30 --out results/representations.npy
```

Saídas:
- imprime top-k proxies (por mutual information)
- salva matrizes de representação em `results/representations.npy`

Observações rápidas:
- Ajuste `--epochs` e `--latent` conforme dataset.
- O script usa uma arquitetura simples MLP; para produção, valide com métricas de utilidade e fairness.
