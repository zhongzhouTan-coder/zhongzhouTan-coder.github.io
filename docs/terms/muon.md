---
title: "Muon"
summary: "A matrix optimizer that orthogonalizes Nesterov momentum with Newton–Schulz iterations and scales the update by matrix shape."
tooltip: "Muon replaces per-parameter adaptive updates with an orthogonalized momentum direction. It is applied to 2D linear maps, while embeddings, routers, and other non-matrix parameters usually stay on AdamW. Its cost depends on matrix shape, so fused parameters must be split before orthogonalization."
layout: default
confidence: high
category: training
sources:
  - raw/training/model-families/deepseek/deepseek-v4--paper.pdf
  - raw/training/model-families/kimi/k3-technical-report--paper.pdf
  - raw/training/model-families/qwen/qwen3-8-next-architecture--tech-report.pdf
  - raw/training/model-families/minimax/minimax-m4--tech-report.pdf
aliases:
  - Muon optimizer
  - orthogonalized momentum optimizer
appears_in:
  - docs/training/model-families/minimax/minimax-m4/index.md
  - docs/training/model-families/deepseek/deepseek-v4/index.md
  - docs/training/model-families/qwen/qwen3-8-next/index.md
updated: 2026-12-07
---

# Muon

**Muon** is a matrix optimizer that orthogonalizes Nesterov momentum with Newton–Schulz iterations and scales the resulting update by the parameter matrix's shape.

## Why It Exists

AdamW maintains a separate adaptive scale for every parameter element. At trillion-parameter scale that state is expensive, and the update direction of a weight matrix is not necessarily well conditioned. Muon instead treats each two-dimensional weight as a linear operator: it orthogonalizes the momentum matrix so that all singular directions receive comparable update magnitude, then applies one global scale. The reported effect is faster convergence and better data efficiency at large batch sizes.

## How It Works

For a momentum matrix $\mathbf M_t$, Muon computes an approximate orthogonalized direction with a Newton–Schulz iteration and updates

$$
\mathbf W_t = \mathbf W_{t-1} - \eta\,\gamma(A,B)\,\mathbf O_t,
\qquad
\gamma(A,B)=0.2\sqrt{\max(A,B)},
$$

where $\mathbf O_t$ is the orthogonalized momentum for a parameter of shape $A \times B$. The shape-dependent scale makes the update RMS independent of matrix shape. Qwen3.8-Flash-Next uses Nesterov momentum with $\mu=0.95$, the Polar Express coefficient schedule, and 8 Newton–Schulz steps. Fused parameters are split before orthogonalization: qkv and the GDN input projection at per-head granularity, and fc1 into its gate and up halves. The split prevents the iteration from mixing singular directions across unrelated sub-blocks and computes the scale from the true operator shape.

Muon is not applied to every parameter. Input embeddings, the output head, the MoE router, and the low-rank GR projections stay on AdamW; the n-gram embedding table runs on Adam with weight decay disabled. At scale, Canzona assigns whole matrices to data-parallel ranks by estimated orthogonalization cost and reconstructs each matrix across tensor-parallel ranks with a fused All-to-All.

## Tradeoffs

- Per-parameter FLOPs are cubic in the shorter matrix dimension, so shape-aware partitioning is required to avoid data-parallel stragglers.
- Applying Muon to a router can amplify early-training fluctuations; Qwen3.8-Flash-Next keeps the router on AdamW.
- Elongated low-rank projections may not benefit from orthogonalization and can perform better on AdamW.
- The optimizer step fragments into many small kernels after fused parameters are split; a CUDA graph is used to remove launch overhead.

## Common Confusions

- **Muon vs. AdamW:** AdamW adapts per element; Muon orthogonalizes a matrix-valued momentum direction and applies a shape-based global scale.
- **Muon vs. orthogonal initialization:** Muon orthogonalizes the update, not the initial weights.
- **Muon vs. Shampoo:** Both use matrix structure, but Muon uses a Newton–Schulz orthogonalization of momentum rather than full-matrix preconditioners.

## Where It Appears

- [DeepSeek-V4](../training/model-families/deepseek/deepseek-v4/index.md) — Uses Muon for most parameters with hybrid Newton–Schulz iterations.
- [Qwen3.8-Flash-Next](../training/model-families/qwen/qwen3-8-next/index.md) — Applies Muon to linear maps, splits fused parameters, and uses Canzona for shape-aware partitioning.
- [MiniMax-M4](../training/model-families/minimax/minimax-m4/index.md) — Measures the effect of lower Muon momentum on optimization stability during asynchronous on-policy distillation.

## Related Terms

- [Mixture of Experts](mixture-of-experts.md) — The sparse model family where Muon is often applied at scale.
- [Tensor Parallelism](tensor-parallelism.md) — The sharding dimension that Canzona reconstructs across for each Muon step.
- [Pipeline Parallelism](pipeline-parallelism.md) — The other training-parallelism axis that interacts with optimizer partitioning.
