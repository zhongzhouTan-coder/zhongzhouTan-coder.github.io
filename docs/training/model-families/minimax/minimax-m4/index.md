---
title: "MiniMax-M4 — Sparse Attention, SSD Serving, and RL Scaling"
summary: "MiniMax-M4 couples two-layer sparse-attention lookahead with SSD-backed serving and consolidates 28 independently trained RL specialists through on-policy distillation."
layout: default
confidence: medium
sources:
  - raw/training/model-families/minimax/minimax-m4--tech-report.pdf
  - derived/pdf-markdown/training/model-families/minimax/minimax-m4/minimax-m4.md
updated: 2026-12-07
---

# MiniMax-M4 — Sparse Attention, SSD Serving, and RL Scaling

**Paper** · MiniMax-M4: Scaling Model Intelligence Under Compute Constraints  
**Author** · MiniMax, December 2026 technical report  
**Source** · [Supplied technical report](../../../../../raw/training/model-families/minimax/minimax-m4--tech-report.pdf)

**Related pages** · [MiniMax Sparse Attention](../../../efficient-attention/minimax-sparse-attention/index.md) · [HiSparse](../../../../frameworks/serving/hisparse/index.md) · [Kimi K3](../../kimi/kimi-k3/index.md) · [DeepSeek-V4](../../deepseek/deepseek-v4/index.md)

## TL;DR

- **What.** MiniMax reports an open-weight, natively multimodal [Mixture of Experts](../../../../terms/mixture-of-experts.md) model with 2.74T total parameters, 66B active parameters per token, and a 1M-token context window.
- **How.** MiniMax Sparse Attention 2 (MSA2) selects blocks two layers ahead so MFlashKV can fetch them from SSD while the model runs. Separately, MiniMax trains 28 domain specialists across clusters and consolidates them into one student.
- **The number.** On three distillation ablations, short-prefix training closed roughly 80% or more of the gap to the specialist using about 10–15% of the GPU-hours required by full-length distillation.

## The Big Picture

![M4 architecture with text and vision inputs, offset index and attention paths, and shared and routed experts](assets/m4-architecture.jpg)

*Figure 3 in the supplied report. ① Text embeddings and encoded image or video tokens enter one backbone. ② The lookahead branch selects 16-token blocks for the target layer, whose main branch uses those blocks for attention. ③ The feed-forward path combines shared and routed experts, with block-wise expert-choice routing for visual tokens. [Report, p. 5](../../../../../raw/training/model-families/minimax/minimax-m4--tech-report.pdf#page=5)*

The backbone has 68 layers, all using MSA2. The first four have dense feed-forward layers. Each subsequent layer has one shared expert and 384 routed experts, with top-4 routing for text. The vision encoder's output is interleaved with text embeddings. Pretraining starts with sparse attention at 24K tokens. Mid-training extends the window to 192K and then 1M, followed by trajectory-heavy supervised fine-tuning. MiniMax reports spending compute equivalent to 20% and 21% of pretraining on mid-training and RL, respectively. [Report, §§1, 2.2, 4.2, and 5.2](../../../../../raw/training/model-families/minimax/minimax-m4--tech-report.pdf#page=27)

## Why This Exists

Consider a coding agent that has accumulated hours of build logs, tool results, and earlier decisions. The next turn may need to retrieve an error from early in the session. Model weights already occupy substantial accelerator memory. Keeping every session's [KV cache](../../../../terms/kv-cache.md) there limits concurrency, while fetching cold history only when attention needs it exposes SSD latency.

The same task is expensive to learn from. Running every training rollout through final verification ties up both the model and its environment. MiniMax's ablation suggests early turns carry much of the useful distillation signal. Later turns become harder for the teacher to score once the student has followed a different path. [Report, §§1 and 6.3.4](../../../../../raw/training/model-families/minimax/minimax-m4--tech-report.pdf#page=42)

## The Landscape

```mermaid
flowchart LR
  GQA["Grouped-query attention"] --> MSA["MSA in MiniMax-M3"]
  MSA --> MSA2["MSA2 in MiniMax-M4"]
  MQA["Multi-query attention"] --> MSA2
  Compress["DeepSeek-V4-style compressed indexing"] --> MSA2
  MSA2 --> Storage["MFlashKV SSD-backed serving"]
  Sparse["Selective KV offloading"] --> Storage
  Distill["On-policy distillation"] --> Specialists["Domain RL and multi-teacher distillation"]
  Specialists --> M4["MiniMax-M4"]
  MSA2 --> M4
```

*Synthesized landscape. The attention and storage lineages converge on lookahead serving. The distillation lineage explains how the final model acquires specialist capabilities. [Editable Mermaid source](assets/minimax-m4-landscape.mmd)*

## The Core Idea

**Decide what work matters before paying its full cost.** At inference time, the model identifies the parts of the history it will need while earlier layers are still running. At training time, specialists learn in parallel, then teach one model on interactions that model actually generates. Starting with short interactions gives the student more chances to learn the early decisions before it has to practice the expensive final steps.

## Symbol Map

Layer indices are zero-based in the lookahead rule. Block sizes and attention budgets count tokens per query and layer.

| Symbol | Meaning | Scope |
|---|---|---|
| $n$, $n-2$ | Consuming layer and earlier layer supplying the indexer's input | Lookahead starts at layer 2 |
| $B_k$, $k$ | Tokens in a block and number of selected blocks | 16 and 128, for up to 2,048 tokens |
| $H_q$, $H_{kv}$ | Main-branch query and key/value head counts | 128 and 1 |
| $H_I$ | Index-branch query head count | 16 against one compressed index-key stream |
| HBM | High-bandwidth accelerator memory | Holds indices and hot KV in the SSD configuration |
| MOPD | Multi-teacher [On-Policy Distillation](../../../../terms/on-policy-distillation.md) | Learns from domain teachers on student rollouts |

## Deep Dive

### One shared KV vector makes finer selection practical

MSA2 uses [Multi-Query Attention](../../../../terms/multi-query-attention.md) so all 128 query heads share one block selection and one 256-element vector per token and layer. The key uses the full vector, including 64 rotary position channels. The value takes the 192 unrotated channels. MiniMax reports a 4× main-branch KV footprint reduction relative to MSA.

MSA selects 16 blocks of 128 tokens per [grouped-query attention](../../../../terms/grouped-query-attention.md) group. MSA2 shares one selection of 128 blocks of 16 tokens across all heads. Its finer blocks let it spread the same 2,048-token budget over more locations. Packing many query heads against the same KV data improves matrix-unit utilization even with smaller blocks. The first block and local blocks are mandatory. For other choices, the indexer pools every four adjacent index keys into a representative and scores each 16-token block by the maximum over 16 index heads and four representatives. The main branch uses unpooled KV vectors and runs exact softmax over the selected causal tokens. During training, a KL loss aligns each detached index head with the attention distribution of its group of eight main heads.

**Intuition.** Four-token summaries help locate the old build error. Attention reads the original error tokens when the indexer selects their block. **Remember the two granularities.** Four tokens per index summary and 16 tokens per fetched block serve different purposes. [Report, §§2.1 and 3.1](../../../../../raw/training/model-families/minimax/minimax-m4--tech-report.pdf#page=4)

### Lookahead gives SSD reads a deadline

![MFlashKV timeline showing selection, SSD submission, intervening model computation, and completion before target-layer attention](assets/mflashkv-timeline.jpg)

*Figure 11 in the supplied report. ① The target layer's indexer selects blocks from an earlier residual state. ② A submission kernel issues misses and returns while intervening layers run. ③ A completion kernel makes the blocks visible in HBM before attention consumes them. [Report, p. 21](../../../../../raw/training/model-families/minimax/minimax-m4--tech-report.pdf#page=21)*

The indexer for layer $n$ consumes the residual after attention and before the feed-forward block in $n-2$. It retains its own projections and produces its own block set. The resulting window covers two feed-forward blocks and one attention block. The first two layers use their own inputs.

MFlashKV implements [KV cache offloading](../../../../terms/kv-cache-offloading.md). SSDs hold complete histories, while HBM holds compressed indices, pinned first and local blocks, and cached historical blocks. The planner deduplicates requested blocks, resolves hits, and reserves slots for misses. A 16-token block at 256 bytes per token fits a 4 KiB SSD page in the report's 8-bit layout. The runtime submits reads asynchronously and protects reserved slots through consumption. The target layer waits for any selected block that arrives late.

**Intuition.** Layer 20 can request the page containing the old build error while layers 18 and 19 still have useful work to do. **Remember the dependency.** Attention still waits for every selected block. [Report, §§2.1, 3.1, and 3.3.2](../../../../../raw/training/model-families/minimax/minimax-m4--tech-report.pdf#page=21)

### Attention and expert computation need different batch sizes

For concurrent decoding outside supernodes, [attention–FFN disaggregation](../../../../terms/attention-ffn-disaggregation.md) keeps attention batches small and combines work from several attention ranks into larger batches for the routed experts. The larger batches reuse the same expert weights across more tokens. That helps while expert computation is limited by weight reads. With sufficient overlap, the slowest of attention, expert computation, and dispatch/combine sets the pipeline rate. The report uses INT8 combine to reduce communication traffic.

From the 1M-token mid-training stage onward, quantization-aware training uses block-scaled FP4 for routed expert linear layers and [FP8](../../../../terms/fp8.md) for supported attention and shared-expert projections. Training forward passes and rollouts follow the serving precision scheme, while linear-layer backpropagation uses BF16 with dequantized forward operands.

**Intuition.** The coding session's attention can run in a small batch while its routed tokens share the cost of reading expert weights with tokens from other sessions. **Remember the new bottleneck.** Expert batching helps only while communication and pipeline balance leave room for it. [Report, §§2.4.2 and 3.3.3](../../../../../raw/training/model-families/minimax/minimax-m4--tech-report.pdf#page=22)

### A domain teacher scores the student's own turns

MiniMax runs 28 specialist reinforcement-learning tracks in parallel. In consolidation, the student generates a trajectory and the assigned frozen teacher scores its sampled tokens in the same context, including tool responses and environment observations. Batched prefill supplies one teacher log probability per sampled token. The update uses the clipped difference between the teacher's score and the rollout policy's score.

MiniMax begins with short prefixes, then extends the horizon for domains that need behaviors such as final verification. This cuts rollout, teacher-prefill, and update costs. The report also reduces [Muon](../../../../terms/muon.md) momentum from 0.95 to 0.80 to curb early overshoot during asynchronous consolidation. Forge schedules teacher scoring alongside rollout generation and adjusts the balance of [prefill and decode](../../../../terms/prefill-decode-disaggregation.md) as the workload changes. When student weights change between iterations, unfinished rollouts need to prefill their accumulated context again with the new weights.

**Intuition.** The coding teacher can score the student's choice of a test command in the workspace the student actually reached. Extending the rollout later lets it teach final verification. **Remember the unit of supervision.** One assigned teacher scores the student's sampled tokens in context. [Report, §§6.2–6.4](../../../../../raw/training/model-families/minimax/minimax-m4--tech-report.pdf#page=39)

## Putting It Together

Follow one illustrative coding task through training and later serving. The layer numbers illustrate the reported mechanism.

1. **Student rollout.** The student inspects build output and chooses a test command. The initial horizon ends before final verification, yielding a short trajectory that includes the tool responses.
2. **Teacher scoring and update.** The coding teacher scores the student's tokens on that trajectory. The trainer updates the student using the clipped teacher–student gap. A later stage extends the horizon to cover verification.
3. **Serving and selection.** The consolidated model handles a long session of this kind. After layer 18 attention runs for a new token, layer 20's indexer uses that residual to select blocks, including the block containing an old error log.
4. **Storage and consumption.** MFlashKV sees an HBM miss and submits a read into a reserved slot while the intervening layers run. Completion makes the page visible. Layer 20 waits if necessary, then attends to the chosen causal tokens and continues generation.
5. **Expert computation.** In the disaggregated deployment, attention hands the resulting token state to the expert pool. The routed experts process it in an aggregated batch, and the combined result returns for the next layer.

## What This Buys You

![Figure 19 compares staged and full-length distillation scores against GPU-hours on DeepSWE, ProgramBench, and AutomationBench](assets/staged-horizon-expansion.jpg)

*Figure 19 in the supplied report. Vertical markers indicate expansions in rollout horizon. Horizontal markers indicate specialist scores. Compare the GPU-hours needed to approach each specialist under the two schedules. [Report, p. 43](../../../../../raw/training/model-families/minimax/minimax-m4--tech-report.pdf#page=43)*

**Short horizons close most of the specialist gap in the reported ablation.** The prefix stage closes roughly 80% or more of the gap on DeepSWE v1.1, ProgramBench, and AutomationBench at around 10–15% of the GPU-hours used by the full-length run. Expansion brings the student near or slightly above the teachers within 40% of the full-length budget. The comparison isolates the schedule within MiniMax's distillation setup.

| Reported comparison | MiniMax-M4 | Reference | Interpretation |
|---|---:|---:|---|
| ProgramBench, Table 2 | 40.0 | Kimi K3.1 Pro 31.5 | M4 used Max reasoning effort and the harness specified in Appendix B |
| Terminal Bench 4.1, Table 2 | 56.6 | Kimi K3.1 Pro 68.2 | The open-weight lead varies by task |

M4 leads the listed open-weight models on 27 of the 30 benchmarks in Table 2. The comparison mixes internal runs, third-party evaluations, and published results, with protocol differences documented in Appendix B. [Report, Table 2 and Appendix B](../../../../../raw/training/model-families/minimax/minimax-m4--tech-report.pdf#page=55)

![Ascend 950DT and NVIDIA peer serving throughput per chip plotted against output rate per user](assets/ascend-serving-throughput.jpg)

*Figure 1b in the supplied report pairs user-visible output rate with per-chip throughput. MiniMax reports 1,589 tokens/s/chip at 100 tokens/s/user on Ascend 950DT. The comparison uses external NVIDIA results from SemiAnalysis InferenceX. Each point reflects a model, device, and serving stack together. [Report, p. 1](../../../../../raw/training/model-families/minimax/minimax-m4--tech-report.pdf#page=1)*

## Where It Breaks

| Failure mode | When it happens | Impact |
|---|---|---|
| Sparse retrieval misses relevant history | The indexer ranks a relevant remote block outside the selected set | That layer cannot use the block in its attention computation |
| Indexing remains expensive at long context | Long prefill scores the full causal prefix for each query | Fourfold pooling reduces the cost, while all-prefix scoring still grows quadratically with input length |
| Storage reads become visible | Reads outlast intervening computation, for example when concurrent sessions request many distinct cold blocks | The target layer stalls for completion |
| A teacher sees unfamiliar states | Student decisions and tool outputs push a long rollout outside the teacher's usual distribution | Tail-token scores can bias the update |
| A benchmark overstates the expected result | Deployment uses a shorter reasoning budget or a different harness | Output length and quality can shift. Figure 28 reports 5.7× output tokens for a 7.4-point Frontier Finance gain from Low to Max |

The report also identifies gaps in specialized pretraining data, mid-training evaluation, and reliable effort allocation. The omitted-block and cold-block concurrency scenarios above are implications of the design. MinerU's extraction contains some garbled math glyphs. The PDF controls the notation, numeric checks, and figure references. [Report, §§2.1, 3.3.2, 6.3.4, 6.5, and 7](../../../../../raw/training/model-families/minimax/minimax-m4--tech-report.pdf#page=64)

## One Thing to Remember

**Early selection makes expensive work schedulable.** MSA2 selects history before attention needs it, giving MFlashKV time to fetch from SSD. MOPD learns early decisions from specialist feedback before spending compute on long trajectories. The gains depend on whether the selected blocks arrive on time and whether the teacher can score the states the student reaches.

## Go Deeper

- **Read the mechanism.** Sections 2.1 and 3.1 explain shared KV and attention-kernel tradeoffs. Section 3.3.2 traces SSD submission and completion. [Technical report](../../../../../raw/training/model-families/minimax/minimax-m4--tech-report.pdf#page=4)
- **Compare attention generations.** Follow the shift from per-group selection in MSA to a shared, compressed lookahead in MSA2. [MiniMax Sparse Attention](../../../efficient-attention/minimax-sparse-attention/index.md)
- **Compare KV storage designs.** See how a bounded device cache serves exact sparse selections from a host-backed history. [HiSparse](../../../../frameworks/serving/hisparse/index.md)
- **Compare consolidation recipes.** Kimi K3 also distills specialists into one policy, with its own domain and reasoning-effort organization. [Kimi K3](../../kimi/kimi-k3/index.md)
