"""Experiment D: parameter self-annotation / superposition, on the real-text
baseline Transformer trained in experiment C.

We test three things about the idea that "parameters can be labelled with
which inputs they encode, with a confidence":
  D1 intrinsic dimensionality of the residual stream (PCA) -- is the
     representation really low-dimensional ("few basis directions")?
  D2 neuron polysemanticity -- does one neuron/parameter map to one input
     character, or to several?
  D3 sparse dictionary learning (sparse autoencoder) -- do features outnumber
     neurons (superposition), i.e. is 1-parameter-per-concept even the right
     mental model?
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TinyGPT, CharTokenizer, get_device, set_seed, save_json
from join_checkpoint import join_checkpoint

BASE_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
CKPT = os.path.join(BASE_DIR, "baseline_gpt.pt")
LAYER = 2
N_BATCHES = 20
BATCH = 32
BLOCK = 128
ALPHA = 0.5          # "strong response" threshold, fraction of neuron max
L1_COEF = 10.0       # sparse autoencoder L1 penalty; chosen by a small sweep
# (L1=5 -> ~70/512 active, L1=10 -> ~33/512 active, L1=30 -> ~2.7/512 active;
#  we pick 10 to get clearly sparse features while keeping reconstruction usable)
SAE_DICT_MULT = 4    # dictionary size = 4 x representation dim
SAE_STEPS = 1200
SAE_BATCH = 1024
SEED = 1337


def load_baseline(device):
    join_checkpoint()
    ckpt = torch.load(CKPT, map_location=device)
    cfg = ckpt["config"]
    model = TinyGPT(**cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg, ckpt


def make_val_batches(text_ids, val_start, block, n_batches, batch, seed=123):
    val = text_ids[val_start:]
    g = torch.Generator().manual_seed(seed)
    bs = []
    for _ in range(n_batches):
        ix = torch.randint(0, len(val) - block - 1, (batch,), generator=g)
        x = torch.stack([val[i : i + block] for i in ix])
        bs.append(x)
    return bs


@torch.no_grad()
def collect_activations(model, batches, device):
    resid_store = []
    mlp_store = []
    token_store = []
    h1 = model.blocks[LAYER].register_forward_hook(
        lambda m, i, o: resid_store.append(o.detach().cpu())
    )
    h2 = model.blocks[LAYER].mlp[1].register_forward_hook(
        lambda m, i, o: mlp_store.append(o.detach().cpu())
    )
    for x in batches:
        x = x.to(device)
        model(x)
        token_store.append(x.cpu())
    h1.remove()
    h2.remove()
    resid = torch.cat([r.reshape(-1, r.size(-1)) for r in resid_store], dim=0).float()
    mlp = torch.cat([r.reshape(-1, r.size(-1)) for r in mlp_store], dim=0).float()
    tokens = torch.cat([t.reshape(-1) for t in token_store], dim=0)
    return resid, mlp, tokens


def pca_intrinsic_dim(resid):
    X = resid.numpy()
    X = X - X.mean(axis=0, keepdims=True)
    # covariance eigen-decomposition (d is small: 128)
    cov = (X.T @ X) / len(X)
    eigvals = np.linalg.eigvalsh(cov)[::-1]
    eigvals = np.clip(eigvals, 0, None)
    cum = np.cumsum(eigvals) / eigvals.sum()
    res = {
        "d": int(eigvals.shape[0]),
        "n_components_90": int(np.searchsorted(cum, 0.90) + 1),
        "n_components_95": int(np.searchsorted(cum, 0.95) + 1),
        "n_components_99": int(np.searchsorted(cum, 0.99) + 1),
        "cumulative_variance": cum.tolist(),
        "eigvals": eigvals.tolist(),
    }
    return res


def polysemanticity(mlp, tokens, vocab_size, toks):
    X = mlp.numpy()
    t = tokens.numpy()
    means = np.zeros((vocab_size, X.shape[1]), dtype=np.float64)
    for c in range(vocab_size):
        mask = t == c
        if mask.any():
            means[c] = X[mask].mean(axis=0)
    strong_counts = []
    top1_shares = []
    ents = []
    for j in range(X.shape[1]):
        v = means[:, j]
        mx = v.max()
        if mx <= 0:
            continue
        strong = int((v > ALPHA * mx).sum())
        strong_counts.append(strong)
        p = np.clip(v, 0, None)
        s = p.sum()
        if s <= 0:
            continue
        p = p / s
        top1_shares.append(float(p.max()))
        ent = -float((p * np.log(p + 1e-12)).sum()) / np.log(vocab_size)
        ents.append(ent)
    strong_counts = np.array(strong_counts)
    return {
        "n_neurons_active": int(len(strong_counts)),
        "alpha": ALPHA,
        "strong_count_mean": float(strong_counts.mean()),
        "strong_count_median": float(np.median(strong_counts)),
        "frac_ge2_strong": float((strong_counts >= 2).mean()),
        "frac_ge5_strong": float((strong_counts >= 5).mean()),
        "top1_share_mean": float(np.mean(top1_shares)),
        "norm_entropy_mean": float(np.mean(ents)),
        "strong_count_hist": {str(k): int(v) for k, v in zip(*np.unique(strong_counts, return_counts=True))},
    }


class SAE(nn.Module):
    def __init__(self, d_in, d_hidden):
        super().__init__()
        self.enc = nn.Linear(d_in, d_hidden)
        self.dec = nn.Linear(d_hidden, d_in)

    def forward(self, x):
        h = F.relu(self.enc(x))
        xhat = self.dec(h)
        return xhat, h


def train_sae(resid, device):
    X = resid.to(device)
    # normalize inputs
    mu = X.mean(0, keepdim=True)
    sd = X.std(0, keepdim=True) + 1e-5
    Xn = (X - mu) / sd
    d = Xn.shape[1]
    set_seed(SEED)
    sae = SAE(d, SAE_DICT_MULT * d).to(device)
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    N = Xn.shape[0]
    sae.train()
    for step in range(SAE_STEPS):
        idx = torch.randint(0, N, (min(SAE_BATCH, N),), device=device)
        xb = Xn[idx]
        xhat, h = sae(xb)
        mse = F.mse_loss(xhat, xb)
        sparsity = h.abs().mean()
        loss = mse + L1_COEF * sparsity
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    sae.eval()
    with torch.no_grad():
        idx = torch.randint(0, N, (min(20000, N),), device=device)
        xb = Xn[idx]
        xhat, h = sae(xb)
        mse = F.mse_loss(xhat, xb).item()
        l0 = (h > 1e-6).float().sum(dim=-1).mean().item()
        active_frac = (h > 1e-6).float().mean().item()
    return {
        "d_in": int(d),
        "d_dict": int(SAE_DICT_MULT * d),
        "dict_mult": SAE_DICT_MULT,
        "l1_coef": L1_COEF,
        "steps": SAE_STEPS,
        "recon_mse": mse,
        "avg_l0": l0,
        "active_feature_fraction": active_frac,
    }


def main():
    device = get_device()
    print("device:", device, flush=True)
    model, cfg, ckpt = load_baseline(device)
    text = open(os.path.join(os.path.dirname(__file__), "..", "data", "tinyshakespeare.txt"), encoding="utf-8").read()
    tok = CharTokenizer(text)
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    val_start = int(len(ids) * 0.9)
    batches = make_val_batches(ids, val_start, BLOCK, N_BATCHES, BATCH)

    resid, mlp, tokens = collect_activations(model, batches, device)
    print(f"collected positions={len(tokens)} resid={tuple(resid.shape)} mlp={tuple(mlp.shape)}", flush=True)

    d1 = pca_intrinsic_dim(resid)
    print(f"D1 intrinsic dim: 90%={d1['n_components_90']} 95%={d1['n_components_95']} 99%={d1['n_components_99']} (d={d1['d']})", flush=True)

    d2 = polysemanticity(mlp, tokens, len(tok.chars), tok)
    print(f"D2 polysemanticity: strong_mean={d2['strong_count_mean']:.2f} frac_ge2={d2['frac_ge2_strong']:.3f} frac_ge5={d2['frac_ge5_strong']:.3f} top1_share={d2['top1_share_mean']:.3f}", flush=True)

    d3 = train_sae(resid, device)
    print(f"D3 SAE: recon_mse={d3['recon_mse']:.4f} avg_l0={d3['avg_l0']:.2f} d_dict={d3['d_dict']}", flush=True)

    save_json(
        os.path.join(BASE_DIR, "exp_d.json"),
        {"layer": LAYER, "n_positions": int(len(tokens)), "D1_intrinsic_dim": d1, "D2_polysemanticity": d2, "D3_sae": d3},
    )
    print("saved exp_d.json", flush=True)


if __name__ == "__main__":
    main()
