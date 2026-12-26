"""Aggregate experiment JSONs into figures and a summary."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = os.path.join(os.path.dirname(__file__), "..", "results")


def load(name):
    with open(os.path.join(BASE, name), encoding="utf-8") as f:
        return json.load(f)


def smallest_n_at(agg, key, val, cond_key, cond_val, target=0.9):
    xs = sorted(
        r["n_train"]
        for r in agg
        if r.get(cond_key) == cond_val
    )
    for x in xs:
        r = next(r for r in agg if r.get(cond_key) == cond_val and r["n_train"] == x)
        if r["acc_mean"] >= target:
            return x
    return None


def fig_a():
    agg = load("exp_a.json")
    plt.figure(figsize=(6.4, 4.4))
    for cond, color in [("clean", "#1f77b4"), ("noisy", "#d62728")]:
        rows = sorted([r for r in agg if r["condition"] == cond], key=lambda r: r["n_train"])
        xs = [r["n_train"] for r in rows]
        ys = [r["acc_mean"] for r in rows]
        es = [r["acc_std"] for r in rows]
        plt.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=cond, color=color)
    plt.xscale("log")
    plt.ylim(0, 1.05)
    plt.xlabel("training examples N (log scale)")
    plt.ylabel("label accuracy on validation")
    plt.title("A: relevant features vs irrelevant noise features")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, "fig_a_data_efficiency.png"), dpi=150)
    plt.close()
    return {
        "clean_n_at_0.9": smallest_n_at(agg, "acc_mean", 0.9, "condition", "clean"),
        "noisy_n_at_0.9": smallest_n_at(agg, "acc_mean", 0.9, "condition", "noisy"),
    }


def fig_b():
    agg = load("exp_b.json")
    plt.figure(figsize=(6.4, 4.4))
    colors = {"mlp": "#d62728", "deepset": "#1f77b4", "transformer": "#2ca02c"}
    for model in ["mlp", "deepset", "transformer"]:
        rows = sorted([r for r in agg if r["model"] == model], key=lambda r: r["n_train"])
        xs = [r["n_train"] for r in rows]
        ys = [r["acc_mean"] for r in rows]
        es = [r["acc_std"] for r in rows]
        plt.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=model, color=colors[model])
    plt.xscale("log")
    plt.ylim(0, 1.05)
    plt.xlabel("training examples N (log scale)")
    plt.ylabel("classification accuracy")
    plt.title("B: prior / symmetry, generic vs structured model")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, "fig_b_prior.png"), dpi=150)
    plt.close()
    return {
        f"{m}_n_at_0.9": smallest_n_at(agg, "acc_mean", 0.9, "model", m)
        for m in ["mlp", "deepset", "transformer"]
    }


def fig_c():
    d = load("exp_c.json")
    sweep = d["sweep"]
    recover = d["recover"]
    base = d["base_val_loss"]
    plt.figure(figsize=(6.4, 4.4))
    xs = [r["rank_fraction"] for r in sweep]
    ys = [r["val_loss"] for r in sweep]
    plt.plot(xs, ys, marker="o", color="#1f77b4", label="post-hoc SVD truncation")
    rxs = [r["rank_fraction"] for r in recover]
    rys = [r["val_loss_after_finetune"] for r in recover]
    plt.scatter(rxs, rys, marker="*", s=140, color="#ff7f0e", zorder=5,
                label=f"SVD + {recover[0]['finetune_steps']} finetune steps")
    plt.axhline(base, linestyle="--", color="gray", label="baseline val loss")
    plt.xscale("log")
    plt.gca().invert_xaxis()
    plt.xlabel("retained rank fraction (log scale, decreasing to the right)")
    plt.ylabel("validation loss (cross-entropy)")
    plt.title("C: low-rank compression of the real-text baseline")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, "fig_c_lowrank.png"), dpi=150)
    plt.close()
    return {
        "base_val_loss": base,
        "base_params": d["base_params"],
        "at_half_params_loss": next(r["val_loss"] for r in sweep if abs(r["rank_fraction"] - 0.5) < 1e-6),
    }


def fig_d():
    d = load("exp_d.json")
    plt.figure(figsize=(11, 4.2))
    ax = plt.subplot(1, 2, 1)
    cum = np.array(d["D1_intrinsic_dim"]["cumulative_variance"])
    ax.plot(np.arange(1, len(cum) + 1), cum, color="#1f77b4")
    ax.set_xlabel("number of PCA components")
    ax.set_ylabel("cumulative explained variance")
    ax.set_title(f"D1 residual stream (d={d['D1_intrinsic_dim']['d']})")
    for frac in (0.9, 0.95, 0.99):
        key = f"n_components_{int(frac*100)}"
        n = d["D1_intrinsic_dim"][key]
        ax.axhline(frac, linestyle=":", color="gray", alpha=0.6)
        ax.annotate(f"{frac:.0%} @ {n}", xy=(n, frac), xytext=(n + 3, frac - 0.1),
                    fontsize=8, arrowprops=dict(arrowstyle="->", color="gray"))
    ax.grid(True, alpha=0.3)

    ax2 = plt.subplot(1, 2, 2)
    hist = d["D2_polysemanticity"]["strong_count_hist"]
    ks = sorted(int(k) for k in hist)
    vals = [hist[str(k)] for k in ks]
    ax2.bar(ks, vals, color="#d62728", alpha=0.8)
    ax2.set_xlabel("number of characters a neuron strongly responds to")
    ax2.set_ylabel("number of neurons")
    ax2.set_title(
        f"D2 polysemanticity: frac>=2={d['D2_polysemanticity']['frac_ge2_strong']:.2f}, "
        f"mean={d['D2_polysemanticity']['strong_count_mean']:.1f}"
    )
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, "fig_d_attribution.png"), dpi=150)
    plt.close()
    return {
        "D1": {k: d["D1_intrinsic_dim"][k] for k in ("d", "n_components_90", "n_components_95", "n_components_99")},
        "D2": {k: d["D2_polysemanticity"][k] for k in ("strong_count_mean", "frac_ge2_strong", "frac_ge5_strong", "top1_share_mean")},
        "D3": d["D3_sae"],
    }


def main():
    summary = {}
    for name, fn in [("A", fig_a), ("B", fig_b), ("C", fig_c), ("D", fig_d)]:
        summary[name] = fn()
        print(name, summary[name])
    with open(os.path.join(BASE, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("saved summary.json and figures")


if __name__ == "__main__":
    main()
