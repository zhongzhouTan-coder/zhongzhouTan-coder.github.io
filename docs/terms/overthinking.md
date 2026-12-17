---
title: "Overthinking"
summary: "A reasoning-model failure mode in which the model reaches a plausible or correct intermediate answer but keeps branching, doubting, or revisiting instead of committing to a final answer."
tooltip: "Overthinking is extra chain-of-thought that hurts accuracy or efficiency: the model reaches a correct intermediate result, then opens new branches and never commits. Aggressive quantization can amplify it at high-entropy decoding positions."
layout: default
confidence: high
category: algorithms
sources:
  - raw/hardware/numerics/quantization/quantized-reasoning-models-overthinking--arxiv-2606.00206v1.pdf
aliases:
  - overthinking errors
mention_lint: canonical
appears_in:
  - docs/hardware/numerics/quantization/quantized-reasoning-models-overthinking/index.md
updated: 2026-12-17
---

# Overthinking

**Overthinking** is a reasoning-model failure mode in which the model produces a plausible or correct intermediate answer but then opens additional reasoning branches, questions its own assumptions, or reverses its conclusion instead of committing to a final answer.

## Why It Exists

Longer chains of thought are often assumed to be more thorough, but reasoning models can allocate extra tokens to redundant deliberation on problems they have already solved. This hurts both efficiency and accuracy when the new branch displaces the correct intermediate answer. The failure is distinct from a model that cannot find the answer at all: the computational content is present, but the model fails to terminate.

## How It Works

On a math benchmark, a model may correctly compute `11111111₂ = 255` and then continue with “Wait, maybe the question means something else…” branches until the trace exhausts its budget or wanders away from the answer. One way to detect overthinking is to compare a reference model with a compressed variant at the same generation prefix: positions with high KL divergence between their output distributions tend to coincide with high next-token entropy, and quantized models disproportionately sample hesitation markers such as “Wait,” “But,” and “Alternatively” at those positions.

A training-free mitigation is to subtract a fixed logit penalty from a curated set of overthinking markers at every decoding step. For example, the quantized-reasoning paper curates 50 such markers and reports 12–23% shorter chains of thought on average while preserving or improving accuracy.

## Tradeoffs

- A fixed penalty can under-correct easy traces and over-correct questions that genuinely need revision; entropy-adaptive penalties remain open work.
- Curated marker lists are language- and tokenizer-dependent, and leading-space variants can be distinct token IDs.
- Suppressing markers does not fix other quantization-induced errors such as arithmetic or logical mistakes.
- “Longer chain of thought” is not automatically overthinking; the term refers specifically to branching or self-doubt that prevents commitment or wastes reasoning budget.

## Common Confusions

- **Overthinking vs. longer chain of thought:** Longer traces can encode useful extra computation; overthinking is the subset of extra reasoning that hurts accuracy or cost without adding useful work.
- **Overthinking vs. underthinking:** Underthinking fails to spend enough reasoning effort; overthinking fails to stop spending it.

## Where It Appears

- [Quantized Reasoning Models Think They Need to Think Longer, but They Do Not](../hardware/numerics/quantization/quantized-reasoning-models-overthinking/index.md) — Shows PTQ amplifying overthinking errors and tests a logit penalty on 50 overthinking markers.

## Related Terms

- [Post-Training Quantization](post-training-quantization.md) — Compression step that can amplify overthinking.
- [GPTQ](gptq.md) — Second-order weight-only PTQ method used in the quantized-reasoning study.
