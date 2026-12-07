---
title: "Multi-Query Attention"
summary: "Uses a single shared key and value head with multiple query heads."
tooltip: "Each query head still scores the history independently, but the heads read the same cached key and value data. This reduces the amount of cache storage and can increase reuse during decoding."
layout: default
confidence: high
category: algorithms
sources:
  - raw/algorithms/attention/variants/multi-query-attention-one-write-head--paper.pdf
  - raw/training/model-families/minimax/minimax-m4--tech-report.pdf
aliases:
  - MQA
appears_in:
  - docs/algorithms/attention/variants/multi-query-attention.md
  - docs/training/model-families/minimax/minimax-m4/index.md
updated: 2026-12-07
---

# Multi-Query Attention

**Multi-Query Attention** uses a single shared key and value head with multiple query heads.

## Why It Exists

During decoding, a model repeatedly loads attention state for earlier tokens. One shared key/value head reduces how much history it must store and gives multiple query heads a chance to reuse each read.

## How It Works

The model projects each token into several query vectors plus one key and one value. Each query head forms a separate attention distribution from the shared keys and combines the shared values using its own weights. With eight query heads and equal head dimensions, sharing one key/value pair reduces the number of cached pairs from eight to one per token.

## Tradeoffs

All query heads rely on the same stored representation. Grouped-query attention provides more key/value capacity by assigning a separate pair to each group of query heads.

## Where It Appears

- [Fast Transformer Decoding](../algorithms/attention/variants/multi-query-attention.md) — Introduces the mechanism to reduce incremental-decoding memory traffic.
- [MiniMax-M4](../training/model-families/minimax/minimax-m4/index.md) — Reuses a single cached vector across 128 query heads to keep fine-grained sparse attention efficient.

## Related Terms

- [Grouped-Query Attention](grouped-query-attention.md) — Shares a key/value head within each of several query groups.
- [KV Cache](kv-cache.md) — Stores the history reused by attention.
