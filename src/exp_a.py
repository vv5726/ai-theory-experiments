"""Experiment A: data efficiency, relevant x vs irrelevant (noise) x.

Controlled synthetic sequence task, trained as a next-token LM with a small
decoder-only Transformer (mirroring LLM training).

Sequence: [BOS] f1 f2 f3 [noise...] [SEP] y [EOS]
Rule (the true f): y = (a*b + c) % 5, using the first three feature values.
Everything after them is independent noise drawn from the same 0..4 alphabet.

Protocol: fixed number of EPOCHS (300) over each training set, so that smaller
and larger sample sizes get the same number of passes; steps scale with N.
Conditions: clean (no noise features) vs noisy (+6 noise features).
We measure label-prediction accuracy on a fixed 5000-example validation set,
averaged over 3 seeds.
"""
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TinyGPT, count_params, get_device, set_seed, save_json

BOS, SEP, EOS = 7, 5, 6
VOCAB = 8
NOISE_COUNTS = {"clean": 0, "noisy": 6}
TRAIN_SIZES = [100, 200, 400, 800, 1600, 3200]
VAL_N = 5000
EPOCHS = 300
BATCH = 64
LR = 1e-3
N_LAYER = 3
N_HEAD = 4
N_EMBD = 128
SEEDS = [0, 1, 2]


def make_sequences(n_examples, n_noise, rng):
    length = 1 + 3 + n_noise + 3  # BOS + features + SEP + y + EOS
    arr = np.empty((n_examples, length), dtype=np.int64)
    for i in range(n_examples):
        a, b, c = (int(v) for v in rng.integers(0, 5, size=3))
        y = (a * b + c) % 5
        feats = [a, b, c] + [int(v) for v in rng.integers(0, 5, size=n_noise)]
        arr[i] = [BOS] + feats + [SEP, y, EOS]
    return torch.from_numpy(arr)


@torch.no_grad()
def evaluate(model, data, sep_pos, device):
    model.eval()
    correct = total = 0
    for i in range(0, len(data), 2048):
        batch = data[i : i + 2048].to(device)
        logits, _ = model(batch[:, :-1])
        pred = logits[:, sep_pos, :].argmax(-1)
        target = batch[:, sep_pos + 1]
        correct += (pred == target).sum().item()
        total += len(batch)
    model.train()
    return correct / total


def run_one(condition, n_train, seed, device):
    n_noise = NOISE_COUNTS[condition]
    rng = np.random.default_rng(seed)
    train = make_sequences(n_train, n_noise, rng)
    val = make_sequences(VAL_N, n_noise, np.random.default_rng(seed + 999))
    sep_pos = 1 + 3 + n_noise
    seq_len = sep_pos + 3
    steps = max(1, EPOCHS * n_train // BATCH)

    set_seed(seed)
    model = TinyGPT(
        vocab_size=VOCAB,
        block_size=32,
        n_layer=N_LAYER,
        n_head=N_HEAD,
        n_embd=N_EMBD,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    model.train()
    for step in range(steps):
        lr = LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = torch.randint(0, n_train, (min(BATCH, n_train),))
        seq = train[idx].to(device)
        _, loss = model(seq[:, :-1], seq[:, 1:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    acc = evaluate(model, val, sep_pos, device)
    return {
        "condition": condition,
        "n_train": n_train,
        "n_noise": n_noise,
        "seed": seed,
        "epochs": EPOCHS,
        "steps": steps,
        "acc": acc,
        "params": count_params(model),
        "seq_len": seq_len,
        "tokens_seen": steps * min(BATCH, n_train) * seq_len,
    }


def aggregate(rows):
    out = []
    for condition in ("clean", "noisy"):
        for n_train in TRAIN_SIZES:
            vals = [r["acc"] for r in rows if r["condition"] == condition and r["n_train"] == n_train]
            out.append(
                {
                    "condition": condition,
                    "n_train": n_train,
                    "acc_mean": float(np.mean(vals)),
                    "acc_std": float(np.std(vals)),
                    "accs": vals,
                    "tokens_seen": next(
                        r["tokens_seen"]
                        for r in rows
                        if r["condition"] == condition and r["n_train"] == n_train
                    ),
                }
            )
    return out


def main():
    device = get_device()
    print("device:", device, flush=True)
    rows = []
    for condition in ("clean", "noisy"):
        for n_train in TRAIN_SIZES:
            for seed in SEEDS:
                row = run_one(condition, n_train, seed, device)
                rows.append(row)
                print(
                    f"A {condition:5s} N={n_train:4d} seed={seed} "
                    f"acc={row['acc']:.3f} steps={row['steps']}",
                    flush=True,
                )
    agg = aggregate(rows)
    for a in agg:
        print(
            f"  {a['condition']:5s} N={a['n_train']:4d} "
            f"mean={a['acc_mean']:.3f} std={a['acc_std']:.3f}",
            flush=True,
        )
    base = os.path.join(os.path.dirname(__file__), "..", "results")
    save_json(os.path.join(base, "exp_a_runs.json"), rows)
    save_json(os.path.join(base, "exp_a.json"), agg)
    print("saved exp_a.json", flush=True)


if __name__ == "__main__":
    main()
