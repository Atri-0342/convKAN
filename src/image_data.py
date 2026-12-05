"""MNIST / Fashion-MNIST as in-memory tensors (small enough to keep whole in RAM).
Fixed train/val split (independent of the training seed), official test set untouched."""
import torch
from torchvision import datasets

STATS = {"mnist": (0.1307, 0.3081), "fashion": (0.2860, 0.3530)}
SPLIT_SEED = 12345          # same validation split for every model and every training seed
N_VAL = 5000


def _prep(ds, mean, std):
    x = (ds.data.float() / 255.0 - mean) / std
    return x.unsqueeze(1), ds.targets.long()           # [N,1,28,28], [N]


def load_dataset(name="mnist", root="data"):
    cls = {"mnist": datasets.MNIST, "fashion": datasets.FashionMNIST}[name]
    mean, std = STATS[name]
    X, y = _prep(cls(root, train=True, download=True), mean, std)
    Xte, yte = _prep(cls(root, train=False, download=True), mean, std)
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(SPLIT_SEED))
    va, tr = perm[:N_VAL], perm[N_VAL:]
    return {"train": (X[tr], y[tr]), "val": (X[va], y[va]), "test": (Xte, yte)}
