---
title: "Gated DeltaNet"
summary: "A fixed-state linear-attention mechanism that combines data-dependent global decay with a key-targeted delta-rule update."
tooltip: "Gated DeltaNet (GDN) stores history in a fixed-size recurrent state. A decay gate decides how much of the old state survives, while a delta-rule write corrects only the value addressed by the current key. It is the recurrent half of Qwen3.8-Flash-Next's 3:1 hybrid."
layout: default
confidence: high
category: algorithms
sources:
  - raw/training/efficient-attention/gated-delta-networks-improving-mamba2-with-delta-rule--arxiv-2412.06464.pdf
  - raw/training/model-families/kimi/kimi-linear-expressive-efficient-attention--paper.pdf
  - raw/training/model-families/kimi/k3-technical-report--paper.pdf
  - raw/training/model-families/qwen/qwen3-8-next-architecture--tech-report.pdf
aliases:
  - GDN
  - Gated Delta Networks
  - gated delta rule
appears_in:
  - docs/training/efficient-attention/gated-delta-networks/index.md
  - docs/training/model-families/kimi/kimi-linear/index.md
  - docs/training/model-families/kimi/kimi-k3/index.md
  - docs/training/model-families/qwen/qwen3-8-next/index.md
updated: 2026-12-07
---

# Gated DeltaNet

**Gated DeltaNet** is a fixed-state linear-attention mechanism that combines data-dependent global decay with a key-targeted delta-rule update.

## Why It Exists

A fixed-size recurrent memory must do two jobs that pull in opposite directions. When the context changes, old associations should be cleared quickly; when one association changes, only that association should be corrected. A purely additive linear-attention state accumulates interference, while a global decay weakens every association together. GDN adds a decay gate for the first job and a delta-rule write for the second.

## How It Works

For each head, GDN keeps a matrix state $\mathbf S_t$ and applies

$$
\tilde{\mathbf S}_{t-1} = \alpha_t \mathbf S_{t-1}, \qquad
\mathbf e_t = \mathbf v_t - \tilde{\mathbf S}_{t-1}^{\top}\mathbf k_t,
$$

$$
\mathbf S_t = \tilde{\mathbf S}_{t-1} + \beta_t \mathbf k_t \mathbf e_t^{\top}, \qquad
\mathbf y_t = \mathbf S_t^{\top}\mathbf q_t.
$$

The decay $\alpha_t \in (0,1)$ controls how much of the old state survives; the write strength $\beta_t \in (0,1)$ controls the delta correction. Because the update first reads the value already associated with $\mathbf k_t$, repeated or similar keys update an existing association instead of accumulating unbounded outer products. Both gates are predicted from the current input. Qwen3.8-Flash-Next adds short depthwise causal convolutions and L2 normalization on queries and keys, uses a sigmoid output gate, and interleaves three GDN layers with one global-attention layer per block.

## Tradeoffs

- The state has fixed capacity, so very long or highly detailed histories can collide; the periodic global layer exists to recover exact token-level retrieval.
- Scalar per-head decay is less expressive than channel-wise decay, but maps efficiently to chunkwise matrix-multiply kernels.
- Training uses a chunkwise parallel form; inference keeps a constant-size recurrent state instead of a growing KV cache.

## Common Confusions

- **GDN vs. DeltaNet:** DeltaNet has the key-targeted delta update; GDN adds data-dependent global decay.
- **GDN vs. Kimi Delta Attention:** KDA makes the decay channel-wise and constrains it for hardware efficiency; GDN uses a scalar decay per head.
- **GDN vs. sliding-window attention:** GDN summarizes the whole prefix in a fixed state; a sliding window keeps explicit keys and values for only the latest tokens.

## Where It Appears

- [Gated Delta Networks: Improving Mamba2 with Delta Rule](../training/efficient-attention/gated-delta-networks/index.md) — The source paper for the decay-plus-delta mechanism and its chunkwise training algorithm.
- [Kimi Linear](../training/model-families/kimi/kimi-linear/index.md) — Extends GDN to channel-wise decay with Kimi Delta Attention.
- [Kimi K3](../training/model-families/kimi/kimi-k3/index.md) — Uses KDA, a GDN descendant, in a 3:1 hybrid with Gated MLA.
- [Qwen3.8-Flash-Next](../training/model-families/qwen/qwen3-8-next/index.md) — Uses a 3:1 GDN/global-attention hybrid and replaces the global layers with QSA during continued pretraining.

## Related Terms

- [Delta Rule](delta-rule.md) — The key-targeted correction that GDN augments with decay.
- [Linear Attention](linear-attention.md) — The fixed-state attention family that GDN belongs to.
- [Kimi Delta Attention](kimi-delta-attention.md) — A channel-wise GDN variant.
- [Gated Retention](gated-retention.md) — A sibling recurrent mechanism with head-wise decay.
- [Sliding-Window Attention](sliding-window-attention.md) — The local-attention alternative that GDN hybrids replace.
