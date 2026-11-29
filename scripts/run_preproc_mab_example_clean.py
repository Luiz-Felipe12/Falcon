# Exemplo limpo de uso do PreprocMAB (dados sinteticos, sem downloads)
import sys
import numpy as np
from sklearn.datasets import make_classification
import csv
import json

import os
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(script_dir, '..', 'src'))

from preproc_mab import PreprocMAB
from utils import model_training

# gerar dataset sintetico
X, y = make_classification(n_samples=1000, n_features=10, n_informative=5, random_state=0)
# tornar `z` determinístico (por seed usaremos permutações por seed abaixo)
rng = np.random.RandomState(0)
z = rng.randint(0, 2, size=len(y))

# dividir por permutacao simples
idx = np.arange(len(y))
perm = np.random.RandomState(0).permutation(idx)
n = len(y)
n_train = n // 4
n_val = n // 4
n_un = n // 4
train_idx = perm[:n_train]
val_idx = perm[n_train:n_train+n_val]
un_idx = perm[n_train+n_val:n_train+n_val+n_un]
test_idx = perm[n_train+n_val+n_un:]

X_train, y_train, z_train = X[train_idx], y[train_idx], z[train_idx]
X_val, y_val, z_val = X[val_idx], y[val_idx], z[val_idx]
X_un, y_un, z_un = X[un_idx], y[un_idx], z[un_idx]
X_test, y_test, z_test = X[test_idx], y[test_idx], z[test_idx]

ml_method = 'lr'

# parâmetros do experimento
n_iters = 100
seeds = [0, 1, 2]

for seed in seeds:
    print(f"\n=== Run seed={seed} ===")
    # regenerar permutação determinística por seed
    perm = np.random.RandomState(seed).permutation(idx)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train+n_val]
    un_idx = perm[n_train+n_val:n_train+n_val+n_un]
    test_idx = perm[n_train+n_val+n_un:]

    X_train, y_train, z_train = X[train_idx], y[train_idx], z[train_idx]
    X_val, y_val, z_val = X[val_idx], y[val_idx], z[val_idx]
    X_un, y_un, z_un = X[un_idx], y[un_idx], z[un_idx]
    X_test, y_test, z_test = X[test_idx], y[test_idx], z[test_idx]

    prev_model = model_training(X_train, y_train, X_val, y_val, ml_method)
    print('Initial test acc:', prev_model.score(X_test, y_test))

    # criar pasta de logs
    logs_dir = os.path.join(script_dir, 'logs')
    os.makedirs(logs_dir, exist_ok=True)
    csv_path = os.path.join(logs_dir, f'preproc_mab_seed_{seed}.csv')

    mab = PreprocMAB(X_train, y_train, z_train, X_un, y_un, z_un, X_val, y_val, z_val, ml_method=ml_method, gamma=0.2, reward_lambda=0.05)

    # preparar CSV de saída
    csv_file = open(csv_path, 'w', newline='')
    fieldnames = ['seed', 'iter', 'arm', 'policy', 'p_selected', 'old_weight', 'new_weight', 'delta_fair', 'delta_acc', 'raw_reward', 'numeric_reward', 'test_acc']
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()

    rewards = []
    for t in range(n_iters):
        p = (1 - mab.gamma) * (mab.w / np.sum(mab.w)) + mab.gamma / mab.K
        names = [pol.name for pol in mab.policies]
        print('\nIter', t+1)
        for i, name in enumerate(names):
            print(f'  {i}: {name} -> p={p[i]:.3f} (w={mab.w[i]:.3f})')
        model = mab.make_query(prev_model)
        acc = model.score(X_test, y_test)
        print('  After policy, test acc:', acc)

        # coletar métricas expostas pelo MAB
        last_action = getattr(mab, 'last_action', {})
        last_metrics = getattr(mab, 'last_metrics', {})
        numeric_reward = mab.cal_reward(model, prev_model)
        rewards.append(numeric_reward)
        prev_model = model

        row = {
            'seed': seed,
            'iter': t+1,
            'arm': last_action.get('arm'),
            'policy': last_action.get('policy'),
            'p_selected': last_action.get('p'),
            'old_weight': last_action.get('old_weight'),
            'new_weight': last_action.get('new_weight'),
            'delta_fair': last_metrics.get('delta_fair'),
            'delta_acc': last_metrics.get('delta_acc'),
            'raw_reward': last_metrics.get('raw'),
            'numeric_reward': numeric_reward,
            'test_acc': acc
        }
        writer.writerow(row)

    csv_file.close()
    print(f"Seed {seed} rewards (first 10): {rewards[:10]}")

print('\nDone')
