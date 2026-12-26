# Four AI-Training Hypotheses, Tested with an 800K-Parameter Transformer

English | [简体中文](README.zh-CN.md)

A small, reproducible set of controlled experiments on a local RTX 5070 (12 GB).
Every model is a pure-PyTorch, nanoGPT-style decoder-only Transformer
(causal multi-head self-attention + FFN + residuals + LayerNorm,
next-token cross-entropy) — the same training loop family as real LLMs.

The question behind it: **training an AI looks like fitting a world-function
`y = f(x)` by brute force. Can we fit it with less compute by selecting data,
adding the right priors, and compressing or annotating parameters?**

> ⚠️ **Scope.** This is a toy-scale, controlled study. It shows which effects
> are real *under these conditions*; it is not a claim that "add a prior and
> save 4× compute on a real LLM". Read the Limitations section before citing.

## TL;DR

| Hypothesis | Exp. | Result | Verdict |
|---|---|---|---|
| Dropping irrelevant inputs saves data/compute | A | To hit 0.9 accuracy: clean N=400 (≈0.84M tokens) vs noisy N=800 (≈3.12M tokens) — **≈3.7× fewer tokens**; at a 0.8 threshold, 4× fewer samples | Supported on this task |
| Correct structural prior ⇒ better sample efficiency | B | A permutation-invariant `deepset` reaches 0.9 at N≈400; a plain MLP needs N≈1600 — **4× sample efficiency** | Supported |
| Weights can be compressed to a few basis directions | C | Keep 50% rank (0.679× params): loss 1.575 → 1.661, back to 1.591 after 500 fine-tune steps; 25% rank (0.357× params): 1.688; 10% rank (0.167×): 1.995 | Partly: big compression is real, but not "free down to 2–3 dims" |
| Parameters can be 1-to-1 annotated and self-edited | D | 77.5% of neurons strongly respond to ≥2 characters (mean 2.96); sparsely representing a 128-d activation needs a 512-feature dictionary (~32 active/512) | Negative for raw-parameter annotation; superposition is real |

## Quick start

This repo ships all results, figures, and the trained baseline as sharded
parts `results/baseline_gpt.pt.part*` (rejoined automatically on demand, or run
`python src/join_checkpoint.py`). To reproduce from the repo root:

```powershell
pip install -r requirements.txt
python run_all.py        # runs A -> B -> C -> D -> plots
```

Or run each step:

```powershell
python src/exp_a.py     # ~10 min
python src/exp_b.py     # ~3-5 min
python src/exp_c.py     # ~2 min (re-saves baseline_gpt.pt)
python src/exp_d.py     # ~1 min (needs C's checkpoint)
python src/plots.py     # builds figures + summary.json
```

Tested with Python 3.12, `torch 2.11.0+cu128`, `numpy`, `matplotlib`.
No framework beyond PyTorch is used. `data/tinyshakespeare.txt` comes from
the HuggingFace mirror `Trelis/tiny-shakespeare` (1,115,394 chars, 65 symbols)
and is included, so nothing needs downloading.

```text
ai-theory-experiments/
  README.md                 # English (main)
  README.zh-CN.md           # 中文
  LICENSE
  requirements.txt
  run_all.py
  data/tinyshakespeare.txt
  src/common.py             # TinyGPT, char tokenizer, seed, helpers
  src/exp_a.py              # data efficiency: relevant vs noise features
  src/exp_b.py              # prior / symmetry vs generic MLP
  src/exp_c.py              # real-text baseline + low-rank compression
  src/exp_d.py              # intrinsic dim / polysemanticity / SAE
  src/plots.py              # figures + summary.json
  results/                  # json, logs, png figures, baseline_gpt.pt.part*
```

## Method at a glance

- **A & B use synthetic tasks with known ground truth**, so `f1` can be
  compared against the true `f` exactly. Both are still trained as
  next-token LMs (or classifiers) by the same tiny decoder-only Transformer
  where applicable.
- **C & D use a real character-level text** (TinyShakespeare) for the
  "real training" line: 4 layers, 128-dim, 4 heads, block 128, 816,000 params.
- **Protocol:** 3 seeds for A and B, fixed 300 epochs per dataset size, a
  fixed 5,000-example validation set for accuracy; fixed 20 validation
  batches for loss. The "fixed epochs" choice was deliberate: with fixed
  steps, larger datasets get fewer epochs and hit grokking-like phase
  transitions later, which made the learning curve misleading.
- Every threshold and hyperparameter is at the top of its script so it can be
  inspected or changed before re-running.

## Experiment A — relevant x vs irrelevant noise

Task: sequence `[BOS] a b c [n noise slots] [SEP] y [EOS]`, with the true rule
`y = (a*b + c) % 5`. The first three feature slots are relevant; the rest are
independent noise.

Conditions: `clean` (0 noise slots) vs `noisy` (+6 noise slots); same model
(3 layers, 128-dim, 4 heads, ~599K params).

| N | clean | noisy |
|---|---|---|
| 100 | 0.664 ± 0.025 | 0.226 ± 0.005 |
| 200 | 0.885 ± 0.031 | 0.283 ± 0.050 |
| 400 | 0.989 ± 0.008 | 0.554 ± 0.088 |
| 800 | 1.000 | 0.981 ± 0.014 |
| 1600 | 1.000 | 0.995 ± 0.002 |
| 3200 | 1.000 | 0.999 ± 0.001 |

![A: data efficiency](results/fig_a_data_efficiency.png)

Reaching 0.9 needs N=400 and ~0.84M tokens for clean, vs N=800 and ~3.12M
tokens for noisy: **≈3.7× fewer tokens** (4× fewer samples at a 0.8 target).
This supports "filter the dataset and save compute" — with the important
caveat that this is *oracle* filtering (we know which features are relevant);
identifying them in the real world is the hard part.

Side note: with fixed steps, this task shows grokking-like jumps and some
seeds get stuck on the plateau. Switching to fixed epochs stabilized the
curves — a useful protocol lesson on its own.

## Experiment B — prior/symmetry vs a generic model

Task: four digits in 0..4, true rule `y = (sum of digits) % 5`
(permutation-invariant and additive).

Models:
- `mlp` — one-hot flattened → 128 → 128 → 5, no weight sharing across
  positions (no structural prior);
- `deepset` — shared embedding + sum pooling + small MLP, i.e. the correct
  permutation-invariance / additivity prior;
- `transformer` — the same small GPT as in A (generic sequence model).

| N | mlp | deepset | transformer |
|---|---|---|---|
| 50 | 0.213 | 0.368 | 0.220 |
| 100 | 0.228 | 0.561 | 0.268 |
| 200 | 0.283 | 0.821 | 0.343 |
| 400 | 0.371 | 0.967 | 0.518 |
| 800 | 0.506 | 0.996 | 0.681 |
| 1600 | 0.944 | 0.999 | 0.834 |

![B: prior/symmetry](results/fig_b_prior.png)

`deepset` reaches 0.9 at N≈400, MLP at N≈1600 — **4× sample efficiency** from
the correct structural prior. The generic Transformer is slowest at fixed
300 epochs and has high variance at N=1600 (0.556 / 0.953 / 0.993 across
seeds), i.e. it has to discover the structure instead of being handed it.
Takeaway: when compute is scarce, **structure is a data-efficiency multiplier**.

## Experiment C — low-rank / basis compression (real-text baseline)

Baseline: char-level TinyShakespeare, 4 layers, 128-dim, 4 heads, block 128,
3000 steps (lr 1e-3, warmup 100, cosine, weight_decay 0.1, grad clip 1.0).
Validation loss **1.5752**; parameters **816,000**.

Compression: SVD each attention/MLP linear layer, keep top-r singular values,
store as `U(out×r) @ V(r×in)`, and count the real stored parameters.

| Rank fraction | Param fraction | Val loss (truncation only) | +500 fine-tune steps |
|---|---|---|---|
| 1.00 | 1.321×* | 1.5752 | - |
| 0.80 | 1.060×* | 1.5873 | - |
| 0.60 | 0.809× | 1.6211 | - |
| 0.50 | 0.679× | 1.6613 | 1.5913 |
| 0.40 | 0.548× | 1.7729 | - |
| 0.30 | 0.418× | 2.1297 | - |
| 0.25 | 0.357× | - | 1.6883 |
| 0.20 | 0.297× | 3.0244 | - |
| 0.10 | 0.167× | 5.4116 | 1.9949 |
| 0.05 | 0.096× | 7.2968 | - |
| 0.02 | 0.066× | 7.8650 | - |

\* Factorised storage costs `r*(out+in)`, so for near-square / tall matrices
high ranks cost *more* than the dense `out*in` matrix; real parameter savings
only start once r is below `min(out,in)/2`.

![C: low-rank compression](results/fig_c_lowrank.png)

There is a lot of redundancy — 67.9% of parameters (50% rank) plus 500
fine-tune steps lands within 0.016 of the baseline loss; 35.7% of parameters
(25% rank) reaches 1.688. But hard-truncating to very low rank collapses the
loss (10% rank: 5.41 before fine-tuning). So compression is real, while
"freely reduce to 2–3 basis dimensions" is not supported here.

## Experiment D — parameter self-annotation / superposition

On the C baseline, at the 3rd block, over 81,920 validation positions:

- **D1 Intrinsic dimensionality (PCA of the 128-d residual stream):**
  90% variance needs **58** components, 95% needs **77**, 99% needs **108**.
  Low-dimensional structure exists, but nowhere near 2–3 dims.
- **D2 Neuron polysemanticity** ("strong response" = activation above 0.5×
  the neuron's max character mean): mean **2.96** characters per neuron;
  **77.5%** of neurons strongly respond to ≥2 characters, **16.8%** to ≥5;
  the top character holds only 0.326 of the activation share on average.
  So "one parameter ↔ one input" does not hold.
- **D3 Sparse dictionary learning (SAE):** a 512-feature dictionary (4×
  overcomplete) sparsely represented the 128-d activations with ~31.9/512
  active features per sample (L1=10) and reconstruction MSE **0.124**.
  Many features share the same neuron/dimension — superposition.

![D: intrinsic dim and polysemanticity](results/fig_d_attribution.png)

Implication for "annotate each parameter with which inputs it encodes and a
confidence": the idea is directionally reasonable, but **the unit of
annotation must be a learned feature/module, not a raw parameter**. A sparse
dictionary or interpretability layer is needed first to disentangle the
superposition.

## What the experiments say about the original theory

1. **Training as brute-force function fitting** — the framing is useful and
   matches statistical learning; the data-efficiency curves in A are exactly
   the sample-complexity story.
2. **"Data" is a lever** — yes, but the biggest wins here come from removing
   irrelevant inputs, not from raw volume. Oracle filtering gave ~3.7× token
   savings on this task.
3. **"Rules are friends, not obstacles"** — supported: the correct prior gave
   a 4× sample-efficiency gain in B. Under a compute cap, injecting structure
   is a more direct lever than piling on data.
4. **"Compress to a few bases"** — partly true: 50–75% of parameters can go
   with little loss, but low-rank representations degrade sharply.
5. **"Parameters can self-label"** — not at the raw-parameter level:
   neurons are polysemantic and features are superposed. The workable unit is
   learned sparse features/modules, with confidence measured on those.

## Limitations

- A and B are small, controlled toy tasks with known ground truth; the
  findings are "true under these conditions", not a scaling law.
- Models are tiny (hundreds of thousands of params) and the data is orders of
  magnitude smaller than real LLM pretraining.
- Under the fixed-epoch protocol, the generic Transformer in B is clearly
  under-trained; the fair statement is "at this training budget", not
  "Transformers can't do it".
- C uses one-shot post-training SVD, not low-rank-from-scratch training,
  quantization, or MoE; D's SAE is a single small run and its L1 coefficient
  was picked by a small sweep (documented in `exp_d.py`).
- All thresholds and hyperparameters live at the top of each script so you
  can audit or change them before re-running.

## License & data

MIT License — see [LICENSE](LICENSE). TinyShakespeare is public-domain text
material and is bundled here only for reproducibility.
