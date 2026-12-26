"""Experiment C: low-rank / basis compression on a real-text baseline.

1. Train a small decoder-only Transformer (char-level) on TinyShakespeare.
   This is the "real LLM-style" baseline.
2. Compress every attention/MLP weight matrix to its top-r singular values
   (SVD truncation) and measure validation loss vs retained parameter fraction.
   Optionally fine-tune the low-rank factors to see how much is recovered.

All linear weights are replaced by an explicit factorized module (U: out x r,
V: r x in) so the parameter savings are real and the factors are trainable.
"""
import copy
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TinyGPT, CharTokenizer, count_params, get_device, set_seed, save_json

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "tinyshakespeare.txt")
BASE_CONFIG = dict(
    vocab_size=65,
    block_size=128,
    n_layer=4,
    n_head=4,
    n_embd=128,
    dropout=0.1,
)
TRAIN_STEPS = 3000
BATCH = 64
LR = 1e-3
WEIGHT_DECAY = 0.1
WARMUP = 100
GRAD_CLIP = 1.0
SEED = 1337
RANK_FRACTIONS = [1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05, 0.02]
FINETUNE_FRACTIONS = [0.5, 0.25, 0.1]
FINETUNE_STEPS = 500


def load_data(device):
    text = open(DATA, "r", encoding="utf-8").read()
    tok = CharTokenizer(text)
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(len(ids) * 0.9)
    return ids[:n], ids[n:], tok


def make_eval_batches(data, block_size, n_batches, batch_size, seed=123):
    g = torch.Generator().manual_seed(seed)
    bs = []
    for _ in range(n_batches):
        ix = torch.randint(0, len(data) - block_size - 1, (batch_size,), generator=g)
        x = torch.stack([data[i : i + block_size] for i in ix])
        y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
        bs.append((x, y))
    return bs


def get_random_batch(data, block_size, batch_size, device):
    ix = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def eval_loss(model, batches, device):
    model.eval()
    losses = []
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def train_baseline(train_data, device):
    set_seed(SEED)
    cfg = dict(BASE_CONFIG)
    model = TinyGPT(**cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    history = []
    val_batches = make_eval_batches(
        val_global, cfg["block_size"], 20, batch_size=32, seed=123
    )
    model.train()
    for step in range(TRAIN_STEPS):
        if step < WARMUP:
            lr = LR * step / WARMUP
        else:
            t = (step - WARMUP) / max(1, TRAIN_STEPS - WARMUP)
            lr = LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = get_random_batch(train_data, cfg["block_size"], BATCH, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        if step % 500 == 0 or step == TRAIN_STEPS - 1:
            vl = eval_loss(model, val_batches, device)
            history.append({"step": step, "train_loss": loss.item(), "val_loss": vl})
            print(f"baseline step={step} train={loss.item():.3f} val={vl:.3f}", flush=True)
    return model, cfg, history


class LowRankLinear(nn.Module):
    def __init__(self, in_features, out_features, rank, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.u = nn.Parameter(torch.zeros(out_features, rank))
        self.v = nn.Parameter(torch.zeros(rank, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x):
        y = x @ self.v.t() @ self.u.t()
        if self.bias is not None:
            y = y + self.bias
        return y

    @classmethod
    def from_linear(cls, linear, rank):
        m = cls(linear.in_features, linear.out_features, rank, bias=linear.bias is not None)
        W = linear.weight.detach().float()
        U, S, Vt = torch.linalg.svd(W, full_matrices=False)
        s = torch.sqrt(S[:rank])
        m.u.data = (U[:, :rank] * s).to(linear.weight.dtype)
        m.v.data = (s[:, None] * Vt[:rank, :]).to(linear.weight.dtype)
        if linear.bias is not None:
            m.bias.data = linear.bias.detach().clone()
        return m


def replace_linears(model, rank_fraction):
    model = copy.deepcopy(model)
    for blk in model.blocks:
        for owner, attr in [(blk.attn, "qkv"), (blk.attn, "proj"), (blk.mlp, "0"), (blk.mlp, "2")]:
            lin = getattr(owner, attr) if attr in ("qkv", "proj") else owner[int(attr)]
            rank = max(1, int(round(rank_fraction * min(lin.in_features, lin.out_features))))
            lr_lin = LowRankLinear.from_linear(lin, rank)
            if attr in ("qkv", "proj"):
                setattr(owner, attr, lr_lin)
            else:
                owner[int(attr)] = lr_lin
    return model


def main():
    global val_global
    device = get_device()
    print("device:", device, flush=True)
    train_data, val_data, tok = load_data(device)
    val_global = val_data
    val_batches = make_eval_batches(val_data, BASE_CONFIG["block_size"], 20, 32, seed=123)
    print(f"train chars={len(train_data)} val chars={len(val_data)} vocab={tok.vocab_size}", flush=True)

    model, cfg, history = train_baseline(train_data, device)
    base_params = count_params(model)
    base_val = eval_loss(model, val_batches, device)
    print(f"baseline params={base_params} val_loss={base_val:.4f}", flush=True)

    base_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(base_dir, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "config": cfg, "base_val": base_val},
        os.path.join(base_dir, "baseline_gpt.pt"),
    )

    sweep = []
    for frac in RANK_FRACTIONS:
        comp = replace_linears(model, frac)
        comp_val = eval_loss(comp, val_batches, device)
        sweep.append(
            {
                "rank_fraction": frac,
                "params": count_params(comp),
                "param_fraction": count_params(comp) / base_params,
                "val_loss": comp_val,
                "val_loss_increase": comp_val - base_val,
            }
        )
        print(
            f"C frac={frac:.2f} params={count_params(comp)} "
            f"({count_params(comp)/base_params:.3f}x) val={comp_val:.4f}",
            flush=True,
        )

    # Optional: fine-tune the low-rank factors and measure recovery.
    recover = []
    for frac in FINETUNE_FRACTIONS:
        comp = replace_linears(model, frac)
        for p in comp.parameters():
            p.requires_grad_(True)
        opt = torch.optim.AdamW(comp.parameters(), lr=3e-4, weight_decay=0.01)
        comp.train()
        for step in range(FINETUNE_STEPS):
            x, y = get_random_batch(train_data, cfg["block_size"], BATCH, device)
            _, loss = comp(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(comp.parameters(), GRAD_CLIP)
            opt.step()
        comp_val = eval_loss(comp, val_batches, device)
        recover.append(
            {
                "rank_fraction": frac,
                "params": count_params(comp),
                "param_fraction": count_params(comp) / base_params,
                "val_loss_after_finetune": comp_val,
                "finetune_steps": FINETUNE_STEPS,
            }
        )
        print(f"C recover frac={frac:.2f} val={comp_val:.4f}", flush=True)

    save_json(
        os.path.join(base_dir, "exp_c.json"),
        {
            "config": cfg,
            "base_params": base_params,
            "base_val_loss": base_val,
            "train_history": history,
            "sweep": sweep,
            "recover": recover,
        },
    )
    print("saved exp_c.json", flush=True)


if __name__ == "__main__":
    main()
