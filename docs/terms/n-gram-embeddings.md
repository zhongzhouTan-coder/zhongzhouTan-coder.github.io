---
title: "N-gram Embeddings"
summary: "Lookup tables indexed by short token n-grams that add model capacity outside the accelerator with negligible per-token FLOPs."
tooltip: "N-gram embeddings map short token sequences to learned vectors. Because the lookup is deterministic and sparse, the tables can live in host memory and be prefetched, adding capacity without activating more experts or running more matrix multiplies. The trade-off is host-memory bandwidth, not per-token compute."
layout: default
confidence: high
category: training
sources:
  - raw/training/model-families/qwen/qwen3-8-next-architecture--tech-report.pdf
  - raw/training/model-families/deepseek/deepseek-v4.1-technical-report--paper.pdf
aliases:
  - n-gram embedding
  - n-gram memory
  - n-gram lookup
appears_in:
  - docs/training/model-families/qwen/qwen3-8-next/index.md
  - docs/training/model-families/deepseek/deepseek-v4.1/index.md
updated: 2026-12-07
---

# N-gram Embeddings

**N-gram Embeddings** are lookup tables indexed by short token n-grams that add model capacity outside the accelerator with negligible per-token FLOPs.

## Why It Exists

Mixture-of-Experts models add capacity by routing each token to a subset of experts, but every activated expert still performs matrix multiplies. N-gram embeddings add a different axis: short token sequences ending at the current token serve as keys into large embedding tables, and the retrieved vectors augment the token representation. The lookup is sparse and deterministically addressed, so the tables can be stored off the accelerator and prefetched asynchronously. Capacity grows with table size while the hot-path compute stays nearly unchanged.

## How It Works

For each token, the model forms one or more short n-grams ending at that token, hashes or indexes them into embedding tables, and adds the retrieved vectors to the token representation. Qwen3.8-Flash-Next uses a single n-gram embedding layer at Layer 2 with 51B parameters held in host memory; placing it early lets the prefetch overlap with Layer 1 computation. DeepSeek-V4.1-Flash uses hashed n-gram lookup tables in its Engram conditional-memory modules, also prefetched from host memory.

The capacity is complementary to MoE rather than a replacement. Under a fixed total parameter budget, Qwen3.8-Flash-Next finds the loss optimum at a 10× vocabulary with 25% of parameters, but no clear downstream gain over the MoE-only baseline. When the MoE budget is held fixed and the n-gram vocabulary is scaled from 20× to 200×, loss falls monotonically while downstream accuracy saturates or fluctuates.

## Tradeoffs

- Host-memory bandwidth and capacity become the bottleneck; prefetch overlap depends on the preceding layer's compute.
- Loss and downstream accuracy diverge: larger vocabularies keep lowering loss after benchmark gains saturate.
- Vocabulary allocation interacts with the MoE budget; moving parameters from experts to n-gram tables is not a free swap.
- The tables are sparsely accessed, so naive dense transfer or poorly pinned host memory can erase the FLOP savings.

## Common Confusions

- **N-gram embeddings vs. MoE:** MoE activates experts and performs matrix multiplies; n-gram embeddings perform a sparse lookup and add vectors.
- **N-gram embeddings vs. tokenizer vocabulary:** The tokenizer maps text to token IDs; n-gram tables map short token sequences to learned vectors.
- **N-gram embeddings vs. positional encoding:** N-grams provide local context identity, not a position signal.

## Where It Appears

- [Qwen3.8-Flash-Next](../training/model-families/qwen/qwen3-8-next/index.md) — Uses a single 51B-parameter n-gram layer at Layer 2 with host-memory prefetching.
- [DeepSeek-V4.1-Flash](../training/model-families/deepseek/deepseek-v4.1/index.md) — Adds hashed n-gram lookup tables through Engram conditional memory.

## Related Terms

- [Mixture of Experts](mixture-of-experts.md) — The sparse capacity axis that n-gram embeddings complement.
- [KV Cache Offloading](kv-cache-offloading.md) — Another mechanism that trades accelerator memory for host memory.
- [Memory Banking](memory-banking.md) — A related off-accelerator memory organization pattern.
