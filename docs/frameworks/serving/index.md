---
title: "Inference Serving Systems"
summary: "Topic hub for LLM serving runtimes, cache systems, and deployment pipelines."
layout: default
confidence: high
sources:
  - ../index.md
updated: 2026-11-18
---

# Inference Serving Systems

- [vLLM](vllm/index.md) — GPU serving architecture, scheduling, caches, deployment, and model paths.
- [vLLM Router](vllm-router/index.md) — Code-reading map for worker placement, HTTP/gRPC dispatch, P/D handoff, discovery, and resilience.
- [llm-d Router](llm-d-router/index.md) — Architecture map of the proxy/EPP split, InferencePool discovery, scheduling profiles, flow control, and latency-aware placement.
- [vLLM Ascend](vllm-ascend/index.md) — Ascend NPU integration and model-specific execution paths.
- [SGLang](sglang/index.md) — Structured language-model programming and serving.
- [Sarathi](sarathi/index.md) — Chunked-prefill scheduling for efficient inference.
- [KV Cache Optimization](kv-cache-optimization/index.md) — Eviction, compression, hybrid-memory, and alternative-attention strategies.
- [HiSparse](hisparse/index.md) — Bounded GPU-hot KV caching backed by exact host-memory history for sparse-attention decoding.
- [KVSwap](kvswap/index.md) — Disk-aware KV-cache offloading for on-device inference.
- [InferenceX](inferencex/index.md) — Continuous inference benchmark and execution pipeline.
- [AgentX / InferenceX v3](agentx-inferencexv3-cuda-moat/index.md) — Agentic inference workload and hardware comparison.
- [Inference Optimization](inference-optimization/index.md) — Model, engine, and system coordination under service objectives.
