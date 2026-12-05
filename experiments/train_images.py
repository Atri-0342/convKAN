"""Train and compare image models. One CSV row per (dataset, model, seed).

  python experiments/train_images.py --dataset mnist --models ref ref_bn a1 a2 --seeds 0 1 2 --epochs 10

Model names: ref, ref_bn, a1, a2, and a1_frozen / a2_frozen (train ref_bn first, freeze the
CNN features, then train only norm + KAN head on top).
The test set is evaluated ONCE per run, at the end. Everything is chosen on validation.
"""
import argparse, csv, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from image_data import load_dataset
from models import ImageNet, freeze_features
from kan_layer import count_params


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def evaluate(model, X, y, device, bs=1000):
    model.eval()
    correct, loss = 0, 0.0
    for i in range(0, len(X), bs):
        xb, yb = X[i:i + bs].to(device), y[i:i + bs].to(device)
        out = model(xb)
        loss += F.cross_entropy(out, yb, reduction="sum").item()
        correct += (out.argmax(1) == yb).sum().item()
    return correct / len(X), loss / len(X)


def fit(model, data, epochs, bs, lr, device, tag=""):
    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    times = []
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(Xtr))
        tot = 0.0
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t0)
        va, vl = evaluate(model, Xva, yva, device)
        print(f"  {tag}epoch {ep:2d}  train loss {tot / len(Xtr):.4f}  val loss {vl:.4f}  val acc {va * 100:.2f}%  ({times[-1]:.1f}s)")
    return float(np.mean(times))


def run(kind, dataset, data, seed, args, device):
    set_seed(seed)
    if kind.endswith("_frozen"):
        teacher = ImageNet("ref_bn").to(device)
        print(f"  [pretraining ref_bn teacher]")
        fit(teacher, data, args.epochs, args.bs, args.lr, device, tag="teacher ")
        model = ImageNet(kind[:-7]).to(device)
        model.features.load_state_dict(teacher.features.state_dict())
        freeze_features(model)
    else:
        model = ImageNet(kind).to(device)
    n_params = count_params(model)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sec = fit(model, data, args.epochs, args.bs, args.lr, device)
    peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else float("nan")
    va, _ = evaluate(model, *data["val"], device)
    te, _ = evaluate(model, *data["test"], device)         # test set: once, at the end
    model.eval()
    with torch.no_grad():
        oor = model.grid_outside_fraction(data["val"][0][:2000].to(device))
    return dict(dataset=dataset, model=kind, seed=seed, params=n_params, trainable=n_trainable,
                epochs=args.epochs, val_acc=round(va * 100, 2), test_acc=round(te * 100, 2),
                sec_per_epoch=round(sec, 2), peak_mem_mb=round(peak, 1), grid_outside=round(oor, 4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mnist", choices=["mnist", "fashion"])
    ap.add_argument("--models", nargs="+", default=["ref", "ref_bn", "a1", "a2"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--train-subset", type=int, default=0, help="use only the first N training images (quick timing checks)")
    ap.add_argument("--out", default=os.path.join(HERE, "results.csv"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    data = load_dataset(args.dataset, root=os.path.join(HERE, "..", "data"))
    if args.train_subset:
        data["train"] = tuple(t[:args.train_subset] for t in data["train"])
        print(f"NOTE: quick check on {args.train_subset} training images, do not compare with full runs")
    new = not os.path.exists(args.out)
    for kind in args.models:
        for seed in args.seeds:
            print(f"== {args.dataset} | {kind} | seed {seed}")
            row = run(kind, args.dataset, data, seed, args, device)
            with open(args.out, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    w.writeheader(); new = False
                w.writerow(row)
            print(f"  -> {row}")
