"""Experiment B: prior / symmetry, generic vs structured model.

Task (position-invariant, additive):
    input: sequence of L=4 digits in {0..4}
    true f: y = (sum of the 4 digits) % 5

Models:
  mlp      : one-hot flattened (4*5 inputs) -> MLP, no weight sharing across
             positions. "Brute force" model, no structural prior.
  deepset  : shared embedding per digit + sum pooling + small MLP head. This
             bakes in permutation-invariance and additive structure -- the
             correct prior for this task.
  transformer: the same small decoder-only LM used in experiment A (sequence
             [BOS] d1..d4 [SEP] y [EOS], predict y). Reference "generic
             sequence model".

Protocol: fixed 300 epochs per dataset size, 3 seeds, classification accuracy
on a fixed 5000-example validation set. We expect the structured model to need
far fewer examples.
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TinyGPT, count_params, get_device, set_seed, save_json

L = 4
N_VALUES = 5
VOCAB = 8  # digits 0..4, SEP=5, EOS=6, BOS=7
BOS, SEP, EOS = 7, 5, 6
TRAIN_SIZES = [50, 100, 200, 400, 800, 1600]
VAL_N = 5000
EPOCHS = 300
BATCH = 64
LR = 1e-3
SEEDS = [0, 1, 2]
MODELS = ["mlp", "deepset", "transformer"]


class MLP(nn.Module):
    def __init__(self, n_in=L * N_VALUES, hidden=128, out=N_VALUES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out),
        )

    def forward(self, x):
        return self.net(x)


class DeepSet(nn.Module):
    def __init__(self, n_values=N_VALUES, d=32, hidden=64, out=N_VALUES):
        super().__init__()
        self.emb = nn.Embedding(n_values, d)
        self.head = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Linear(hidden, out),
        )

    def forward(self, x):
        e = self.emb(x)
        return self.head(e.sum(dim=1))


def make_features(n, rng):
    digits = rng.integers(0, N_VALUES, size=(n, L))
    y = digits.sum(axis=1) % N_VALUES
    return torch.from_numpy(digits.astype(np.int64)), torch.from_numpy(y.astype(np.int64))


def make_sequences(n, rng):
    digits, y = make_features(n, rng)
    seq = torch.empty((n, L + 4), dtype=torch.long)
    seq[:, 0] = BOS
    seq[:, 1 : 1 + L] = digits
    seq[:, 1 + L] = SEP
    seq[:, 2 + L] = y
    seq[:, 3 + L] = EOS
    return seq


@torch.no_grad()
def eval_classifier_batch(model, digits, y, device):
    model.eval()
    if isinstance(model, MLP):
        x = torch.nn.functional.one_hot(digits, N_VALUES).float().reshape(len(digits), -1)
        logits = model(x)
    else:
        logits = model(digits)
    return (logits.argmax(-1) == y).float().mean().item()


@torch.no_grad()
def eval_transformer_lm(model, seqs, device):
    model.eval()
    correct = total = 0
    sep_pos = 1 + L
    for i in range(0, len(seqs), 2048):
        batch = seqs[i : i + 2048].to(device)
        logits, _ = model(batch[:, :-1])
        pred = logits[:, sep_pos, :].argmax(-1)
        target = batch[:, sep_pos + 1]
        correct += (pred == target).sum().item()
        total += len(batch)
    return correct / total


def run_one(model_type, n_train, seed, device):
    rng = np.random.default_rng(seed)
    steps = max(1, EPOCHS * n_train // BATCH)
    set_seed(seed)

    if model_type == "transformer":
        tr = make_sequences(n_train, rng)
        va = make_sequences(VAL_N, np.random.default_rng(seed + 999))
        model = TinyGPT(
            vocab_size=VOCAB, block_size=32, n_layer=3, n_head=4, n_embd=128
        ).to(device)
    else:
        Xtr, ytr = make_features(n_train, rng)
        Xva, yva = make_features(VAL_N, np.random.default_rng(seed + 999))
        model = (MLP() if model_type == "mlp" else DeepSet()).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    model.train()
    for step in range(steps):
        lr = LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = torch.randint(0, n_train, (min(BATCH, n_train),))
        if model_type == "transformer":
            seq = tr[idx].to(device)
            _, loss = model(seq[:, :-1], seq[:, 1:])
        else:
            d = Xtr[idx].to(device)
            t = ytr[idx].to(device)
            if model_type == "mlp":
                x = torch.nn.functional.one_hot(d, N_VALUES).float().reshape(len(d), -1)
            else:
                x = d
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    if model_type == "transformer":
        acc = eval_transformer_lm(model, va, device)
    else:
        acc = eval_classifier_batch(model, Xva.to(device), yva.to(device), device)
    return {
        "model": model_type,
        "n_train": n_train,
        "seed": seed,
        "epochs": EPOCHS,
        "steps": steps,
        "acc": acc,
        "params": count_params(model),
    }


def aggregate(rows):
    out = []
    for model_type in MODELS:
        for n_train in TRAIN_SIZES:
            vals = [
                r["acc"]
                for r in rows
                if r["model"] == model_type and r["n_train"] == n_train
            ]
            out.append(
                {
                    "model": model_type,
                    "n_train": n_train,
                    "acc_mean": float(np.mean(vals)),
                    "acc_std": float(np.std(vals)),
                    "accs": vals,
                }
            )
    return out


def main():
    device = get_device()
    print("device:", device, flush=True)
    rows = []
    for model_type in MODELS:
        for n_train in TRAIN_SIZES:
            for seed in SEEDS:
                row = run_one(model_type, n_train, seed, device)
                rows.append(row)
                print(
                    f"B {model_type:11s} N={n_train:4d} seed={seed} "
                    f"acc={row['acc']:.3f} steps={row['steps']}",
                    flush=True,
                )
    agg = aggregate(rows)
    for a in agg:
        print(
            f"  {a['model']:11s} N={a['n_train']:4d} "
            f"mean={a['acc_mean']:.3f} std={a['acc_std']:.3f}",
            flush=True,
        )
    base = os.path.join(os.path.dirname(__file__), "..", "results")
    save_json(os.path.join(base, "exp_b_runs.json"), rows)
    save_json(os.path.join(base, "exp_b.json"), agg)
    print("saved exp_b.json", flush=True)


if __name__ == "__main__":
    main()
