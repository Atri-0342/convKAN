"""Stage 1-2 experiment: repaired Iris baseline. KAN vs parameter-matched MLP over 5 seeds.
Fixes vs sir.py: seeds, stratified train/val/test, scaler fit on train only, class-index
targets, KAN with per-edge splines. Test accuracy is printed once, at the end."""
import os, sys, random
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kan_layer import KAN, count_params

SEEDS = [0, 1, 2, 3, 4]
EPOCHS, LR = 500, 0.01


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def load(seed):
    d = load_iris()
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(d.data, d.target, test_size=0.4, stratify=d.target, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=seed)
    sc = StandardScaler().fit(X_tr)                         # fit on TRAIN only
    t = lambda a: torch.tensor(sc.transform(a), dtype=torch.float32)
    l = lambda a: torch.tensor(a, dtype=torch.long)
    return t(X_tr), l(y_tr), t(X_va), l(y_va), t(X_te), l(y_te)


def mlp_matching(target):
    best = min(range(2, 200), key=lambda h: abs(4 * h + h + 3 * h + 3 - target))
    return nn.Sequential(nn.Linear(4, best), nn.ReLU(), nn.Linear(best, 3))


def train(model, data):
    X_tr, y_tr, X_va, y_va, X_te, y_te = data
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for _ in range(EPOCHS):
        opt.zero_grad()
        nn.functional.cross_entropy(model(X_tr), y_tr).backward()
        opt.step()
    with torch.no_grad():
        acc = lambda X, y: (model(X).argmax(1) == y).float().mean().item()
        return acc(X_va, y_va), acc(X_te, y_te)


if __name__ == "__main__":
    res = {"KAN": [], "MLP": []}
    params = {}
    for s in SEEDS:
        data = load(s)
        set_seed(s); kan = KAN([4, 8, 3], grid_size=5, spline_order=3, grid_range=(-3.0, 3.0))
        set_seed(s); mlp = mlp_matching(count_params(kan))
        params = {"KAN": count_params(kan), "MLP": count_params(mlp)}
        res["KAN"].append(train(kan, data)); res["MLP"].append(train(mlp, data))
    print(f"{'model':<6}{'params':>8}{'val acc (mean±std)':>24}{'test acc (mean±std)':>24}")
    for name, r in res.items():
        v, t = np.array([a for a, _ in r]) * 100, np.array([b for _, b in r]) * 100
        print(f"{name:<6}{params[name]:>8}{v.mean():>16.1f} ± {v.std():<5.1f}{t.mean():>16.1f} ± {t.std():<5.1f}")
