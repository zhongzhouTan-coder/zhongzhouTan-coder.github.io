---
title: "Terms Glossary"
summary: "Alphabetical glossary of technical terms used across the knowledge base, with concise definitions and cross-links to papers and insight pages."
layout: default
confidence: high
sources:
  - AGENTS.md
  - .github/instructions/docs-terms.instructions.md
updated: 2026-12-07
---

# Terms Glossary

Quick-lookup definitions for technical concepts that appear across multiple papers in this knowledge base. Each term page is a self-contained definition with a curated set of teaching examples; the generated term data supplies exhaustive consumer backlinks.

## General

- [Agent Skill](agent-skill.md) — A reusable, structured procedural artifact that guides an AI agent on a class of tasks without retraining the underlying model.
- [Monkey-Patching](monkey-patching.md) — Runtime replacement, deletion, or redirection of functions, attributes, modules, or environment lookups so code runs against controlled behavior without editing the original source.

## Training

- [Pipeline Parallelism](pipeline-parallelism.md) — Assigns layer ranges to stages and streams microbatches through them for model capacity and throughput.
- [Microbatch](microbatch.md) — A small chunk of a training batch used to enable pipeline parallelism; the unit of work injected into a pipeline schedule.
- [Mixture of Experts](mixture-of-experts.md) — Routes each token through a small subset of many expert feed-forward networks to increase total capacity without activating every parameter.
- [Hyper-Connections](hyper-connections.md) — Widens the residual stream into n parallel streams mixed by learnable mappings; mHC constrains that mixing to a doubly stochastic manifold to keep it trainable at scale.
- [Muon](muon.md) — Orthogonalizes Nesterov momentum with Newton–Schulz iterations and scales the update by matrix shape instead of per-parameter adaptive state.
- [N-gram Embeddings](n-gram-embeddings.md) — Lookup tables indexed by short token n-grams that add capacity outside the accelerator with negligible per-token FLOPs.
- [Scatter/Gather](scatter-gather.md) — A pipeline-boundary optimization that sends different activation shards across slow links, then reconstructs the full tensor on the destination side with fast local collectives.
- [All-Gather](all-gather.md) — A many-to-many collective that gathers per-rank shards into one full tensor and delivers that complete result to every rank.
- [All-to-All](all-to-all.md) — A many-to-many collective that scatters each rank's data to all ranks while gathering from all ranks, effectively performing a distributed matrix transpose.
- [All-Reduce](all-reduce.md) — A many-to-many collective that reduces equally shaped tensors across ranks and delivers the identical reduced result to every rank.
- [Sequence Parallelism](sequence-parallelism.md) — A distributed training strategy that splits the input sequence along the length dimension across GPUs, forming a fourth parallelism dimension orthogonal to data, pipeline, and tensor parallelism.
- [Tensor Parallelism](tensor-parallelism.md) — Splits weight matrices and hidden or head dimensions across accelerator ranks.

## Algorithms

- [Context Parallelism](context-parallelism.md) — Distributes a long sequence and its KV state across ranks while preserving exact attention.
- [Chunked KV-Cache Compression](chunked-kv-cache-compression.md) — Summarizes consecutive token windows into fewer cached entries at a fixed stride, with phase-dependent retention.
- [Cross-Layer Index Reuse](cross-layer-index-reuse.md) — Reuses dynamically selected token or block indices from an anchor sparse-attention layer in subsequent layers.
- [Gated DeltaNet](gated-delta-networks.md) — Combines data-dependent global decay with a key-targeted delta-rule update in a fixed-size recurrent state.
- [Gated Retention](gated-retention.md) — Uses learned head-wise decay to carry a fixed-size recurrent key-value state across tokens.
- [Grouped-Query Attention](grouped-query-attention.md) — Shares each key/value head across a group of query heads to reduce KV-cache and communication cost.
- [Delta Rule](delta-rule.md) — Corrects an associative memory using the error between its current key-addressed prediction and the target value.
- [General Matrix Multiply (GEMM)](gemm.md) — The dense multiply-accumulate kernel C = A×B whose execution rate is the standard performance reference for linear-algebra workloads on GPUs and NPUs.
- [Inner Product](inner-product.md) — The scalar dot product Σ xᵢyᵢ; GEMM is the matrix of inner products between rows of A and columns of B, and attention scores are dot products.
- [Kimi Delta Attention](kimi-delta-attention.md) — Extends delta-rule recurrent memory with channel-wise decay and hardware-efficient chunkwise computation.
- [Lightning Indexer](lightning-indexer.md) — A lightweight learned selector that scores visible token or block candidates and returns the top-k indices used by core sparse attention.
- [Hadamard Transform](hadamard-transform.md) — An orthogonal ±1 rotation that spreads a tensor's outlier mass across all coordinates, enabling accurate low-bit LLM quantization.
- [Kronecker Product](kronecker-product.md) — The block-structured matrix product A⊗B that builds a large matrix from two smaller ones by scaling copies of B by the entries of A.
- [KV Cache](kv-cache.md) — Stores earlier attention keys and values so autoregressive decoding reuses the prefix instead of recomputing it.
- [Layer Normalization](layer-normalization.md) — Standardizes each example or token across its feature dimensions, independently of other batch members.
- [Linear Attention](linear-attention.md) — Factors query–key similarity through feature maps so key–value associations can be accumulated without an explicit quadratic attention matrix.
- [Low-Rank Approximation](low-rank-approximation.md) — Represents a matrix with fewer independent directions while preserving its dominant structure.
- [Looped Transformers](looped-transformers.md) — Reuse one block's parameters across repeated applications to gain effective computational depth without adding parameters.
- [Matrix Tiling](matrix-tiling.md) — Blocking a GEMM (or any kernel) into tiles that fit on-chip SRAM and registers so operands are loaded from global memory few times and reused many times.
- [Outer Product](outer-product.md) — A rank-1 matrix u vᵀ formed from two vectors; GEMM can be computed by accumulating outer products of columns of A with rows of B.
- [Perplexity](perplexity.md) — The exponential of a causal language model's average next-token negative log likelihood on a specified tokenized corpus.
- [Ring Attention](ring-attention.md) — Circulates query or KV blocks around a rank ring and merges partial softmax results into exact attention.
- [Sliding-Window Attention](sliding-window-attention.md) — Restricts causal attention to a fixed number of recent tokens so per-layer KV state stays bounded.

## Hardware

- [Block Floating Point](block-floating-point.md) — A shared-scale numeric representation that amortizes exponent metadata and alignment work across narrow element payloads.
- [Chiplet](chiplet.md) — A package-level design that combines multiple smaller dies into one logical processor or memory system.
- [Collective Communication Unit (CCU)](ccu.md) — A hardware engine that combines remote data movement and reductions for device-side collective communication.
- [FP8](fp8.md) — An 8-bit floating-point family used to reduce model and activation memory traffic at a controlled numerical cost.
- [Global Memory](global-memory.md) — The off-chip device memory on an accelerator (GPU HBM or Ascend GM) that holds full tensors; kernels move tiles from it into on-chip storage to compute.
- [GPTQ](gptq.md) — A second-order post-training weight-quantization algorithm that compensates rounding errors and scales through shared column ordering and block updates.
- [HiF8](hif8.md) — Huawei's 8-bit floating-point format with variable-width exponent encoding and a reported 38-power-of-two combined exponent range.
- [HiFloat4 (HiF4)](hif4.md) — A 4.5-bit-per-value 64-element block-floating format with E6M2 base scaling, shared micro-exponents, and an integer-heavy dot-product path.
- [Memory Banking](memory-banking.md) — Partitioning on-chip SRAM into banks so parallel accesses to different addresses hit different banks in the same cycle, avoiding bank conflicts.
- [Microscaling](microscaling.md) — A block-floating-point representation that shares one scale across a small group of narrow elements.
- [NDDMA](nddma.md) — A multidimensional direct-memory-access engine that copies tensor data while applying layout transformations.
- [NVFP4](nvfp4.md) — NVIDIA's four-bit floating-point format with E2M1 payloads, FP8 E4M3 micro-block scales, and a tensor-level scale in the public Blackwell recipe.
- [Post-Training Quantization](post-training-quantization.md) — Applies quantization to an already-trained model using calibration data or weight statistics instead of full retraining.
- [SIMD/SIMT Hybrid Programming](simd-simt-hybrid-programming.md) — A programming model that combines lane-level SIMD throughput with thread-level SIMT flexibility for regular and irregular vector work.
- [STARS Scheduler](stars-scheduler.md) — Ascend's device-side task and resource scheduler for coordinating compute, movement, synchronization, and accelerator engines.
- [Systolic Array](systolic-array.md) — A regular grid of processing elements where data flows rhythmically between neighbors so each weight is reused across many multiply-accumulates without re-fetching.
- [Unified Bus (UB)](unified-bus.md) — Huawei's interconnect family for remote memory, asynchronous movement, collectives, and Ethernet-connected scale-out.
- [URMA](urma.md) — Unified Bus's asynchronous remote-memory access semantic for copies, messages, and atomic operations.

## Frameworks

- [Remote Direct Memory Access (RDMA)](remote-direct-memory-access.md) — A network mechanism for one-sided access to registered remote memory without per-operation remote CPU handling.
- [Chunked Prefill](chunked-prefill.md) — Splits a long prompt into causal chunks so prompt work can share iterations with decode work.

- [Continuous Batching](continuous-batching.md) — Rebuilds the active LLM-serving batch at each model iteration so finished work can leave and newly ready work can enter.
- [Block Table](block-table.md) — The per-request logical-to-physical mapping that tells paged attention kernels which physical KV block holds each logical block of a sequence.
- [KV Cache Offloading](kv-cache-offloading.md) — Moves request-specific key/value state to a slower memory or storage tier and fetches it during inference.
- [PagedAttention](pagedattention.md) — An attention algorithm that stores a sequence's KV cache in fixed-size non-contiguous blocks addressed through a per-request block table, enabling paged memory management.
- [Speculative Decoding](speculative-decoding.md) — Drafts several tokens cheaply and has the target model verify them in parallel without changing the target distribution under strict acceptance.
- [Tree Attention](tree-attention.md) — Evaluates speculative draft branches together while restricting every token to its own root-to-node ancestry.
- [Prefill-Decode Disaggregation](prefill-decode-disaggregation.md) — Separating prompt processing and autoregressive generation onto independently scheduled execution resources.
- [Attention-FFN Disaggregation](attention-ffn-disaggregation.md) — Placing attention and feedforward modules on separately provisioned resources, exchanging representations across their execution boundary.
- [Prefix Caching](prefix-caching.md) — Reusing compatible attention state for a previously processed token prefix to avoid repeated prompt computation.

## Benchmarks

- [Benchmark Compression](benchmark-compression.md) — Selects a small evaluation coreset that preserves the full benchmark's scores, rankings, or other target statistics.
