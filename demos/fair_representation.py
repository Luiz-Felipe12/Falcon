import argparse
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


def find_proxies(df, protected_col, top_k=10):
    s = pd.Series(df[protected_col])
    features = [c for c in df.columns if c != protected_col]
    mi_scores = {}
    X = df[features].copy()
    # Encode non-numeric features
    X_enc = pd.get_dummies(X, drop_first=True)
    y_enc = pd.factorize(s)[0]
    mi = mutual_info_classif(X_enc.fillna(0).values, y_enc, discrete_features='auto')
    for col, score in zip(X_enc.columns, mi):
        mi_scores[col] = score
    mi_sorted = sorted(mi_scores.items(), key=lambda x: x[1], reverse=True)
    return mi_sorted[:top_k]


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambd, None


class Encoder(nn.Module):
    def __init__(self, in_dim, latent_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class Predictor(nn.Module):
    def __init__(self, latent_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, out_dim),
        )

    def forward(self, z):
        return self.net(z)


class Adversary(nn.Module):
    def __init__(self, latent_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, out_dim),
        )

    def forward(self, z):
        return self.net(z)


def train_adversarial(X, y, s, latent_dim=32, epochs=30, batch_size=256, lr=1e-3, adv_lambda=1.0, device='cpu'):
    X_train, X_val, y_train, y_val, s_train, s_val = train_test_split(
        X, y, s, test_size=0.2, random_state=42,
    )
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_val = scaler.transform(X_val)

    Xtr = torch.tensor(X_train, dtype=torch.float32)
    ytr = torch.tensor(y_train, dtype=torch.long)
    str_ = torch.tensor(s_train, dtype=torch.long)

    dataset = TensorDataset(Xtr, ytr, str_)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    device = torch.device(device)
    enc = Encoder(X.shape[1], latent_dim).to(device)
    # predictor and adversary output dims
    n_classes = int(np.max(y) + 1)
    n_protected = int(np.max(s) + 1)
    pred = Predictor(latent_dim, n_classes).to(device)
    adv = Adversary(latent_dim, n_protected).to(device)

    opt_main = torch.optim.Adam(list(enc.parameters()) + list(pred.parameters()), lr=lr)
    opt_adv = torch.optim.Adam(adv.parameters(), lr=lr)
    loss_ce = nn.CrossEntropyLoss()

    for ep in range(epochs):
        enc.train(); pred.train(); adv.train()
        total_y = 0.0; total_s = 0.0; n = 0
        for xb, yb, sb in loader:
            xb = xb.to(device); yb = yb.to(device); sb = sb.to(device)
            # --- adversary step: train adv to predict s from z (encoder frozen)
            with torch.no_grad():
                z = enc(xb)
            opt_adv.zero_grad()
            s_pred = adv(z.detach())
            loss_s = loss_ce(s_pred, sb)
            loss_s.backward()
            opt_adv.step()

            # --- main step: train encoder+predictor to predict y and remove s
            opt_main.zero_grad()
            z = enc(xb)
            y_pred = pred(z)
            # adversary with gradient reversal
            z_rev = GradReverse.apply(z, adv_lambda)
            s_pred_rev = adv(z_rev)
            loss_y = loss_ce(y_pred, yb)
            loss_s_rev = loss_ce(s_pred_rev, sb)
            loss = loss_y + loss_s_rev
            loss.backward()
            opt_main.step()

            total_y += loss_y.item() * xb.size(0)
            total_s += loss_s.item() * xb.size(0)
            n += xb.size(0)

        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"Epoch {ep+1}/{epochs} — loss_y: {total_y/n:.4f}, adversary_loss: {total_s/n:.4f}")

    # compute representations for full dataset
    enc.eval()
    with torch.no_grad():
        Z = enc(torch.tensor(scaler.transform(X), dtype=torch.float32).to(device)).cpu().numpy()

    return Z, enc, pred, adv, scaler


def main():
    parser = argparse.ArgumentParser(description='Proxy detection + adversarial fair representation')
    parser.add_argument('--data', required=True, help='CSV path')
    parser.add_argument('--protected', required=True, help='Protected column name')
    parser.add_argument('--target', required=True, help='Target column name')
    parser.add_argument('--topk', type=int, default=10, help='Top-k proxies to show')
    parser.add_argument('--out', default='results/representations.npy', help='Where to save learned representations')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--latent', type=int, default=32)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    print('Identificando proxies (mutual info) ...')
    proxies = find_proxies(df.drop(columns=[args.target]), args.protected, top_k=args.topk)
    print('Top proxies:')
    for name, score in proxies:
        print(f'  {name}: {score:.4f}')

    # prepare numeric features only
    features = [c for c in df.columns if c not in [args.protected, args.target]]
    X = pd.get_dummies(df[features], drop_first=True).fillna(0).values
    y = pd.factorize(df[args.target])[0]
    s = pd.factorize(df[args.protected])[0]

    print('Treinando representação adversarial (pode demorar) ...')
    Z, enc, pred, adv, scaler = train_adversarial(X, y, s, latent_dim=args.latent, epochs=args.epochs)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.save(args.out, Z)
    print(f'Representations salvo em {args.out} — shape {Z.shape}')


if __name__ == '__main__':
    main()
