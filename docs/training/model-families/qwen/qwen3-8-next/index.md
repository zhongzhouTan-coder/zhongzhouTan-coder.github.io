---
title: "Qwen3.8-Flash-Next: Architecture, Efficiency, and Training Stability"
summary: "Qwen3.8-Flash-Next pairs a 3:1 GDN/QSA hybrid, a four-branch gated residual, host-resident n-gram memory, and Muon to match a 397B-A17B flagship at roughly one-ninth the training FLOPs."
layout: default
redirect_from:
  - /training/qwen/qwen3-8-next/
confidence: high
sources:
  - raw/training/model-families/qwen/qwen3-8-next-architecture--tech-report.pdf
  - derived/pdf-markdown/training/model-families/qwen/qwen3-8-next-architecture.md
updated: 2026-12-07
---

# Qwen3.8-Flash-Next: Architecture, Efficiency, and Training Stability

**Paper:** On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability  
**Authors:** Qwen Team  
**Published:** August 26, 2026; technical report, no arXiv identifier stated

**Related pages:** [Qwen3.8-Flash-Next GPU inference path](../../../../frameworks/serving/vllm/qwen3-8-flash-next-gpu-inference-path/index.md), [Qwen3.8-Flash-Next Atlas A3 path](../../../../frameworks/serving/vllm-ascend/qwen3.8-flash-next-a3-inference-path.md), [Gated Delta Networks](../../../efficient-attention/gated-delta-networks/index.md), [Kimi K3](../../kimi/kimi-k3/index.md), [DeepSeek-V4](../../deepseek/deepseek-v4/index.md), [Gated DeltaNet](../../../../terms/gated-delta-networks.md), [Muon](../../../../terms/muon.md), [N-gram Embeddings](../../../../terms/n-gram-embeddings.md), [Hyper-Connections](../../../../terms/hyper-connections.md), [Mixture of Experts](../../../../terms/mixture-of-experts.md), [KV Cache](../../../../terms/kv-cache.md)

> **Evidence:** The page synthesizes the supplied technical report and its precise MinerU extraction. The report is an internal design document: it gives ablations and benchmark tables, but no public training code, data mixture, or full reproducibility package. Figures are reproduced from the PDF with captions.

## TL;DR

**What:** Qwen3.8-Flash-Next is a 125B-parameter sparse [Mixture of Experts](../../../../terms/mixture-of-experts.md) model with 6B activated parameters per token, designed to retain the quality of the 397B-A17B Qwen3.7-Plus flagship at roughly one-third the activated parameters, one-third the training tokens, and one-ninth the training FLOPs.

**How:** It interleaves three [Gated DeltaNet](../../../../terms/gated-delta-networks.md) (GDN) layers with one global-attention layer per block, replaces the global layers with Qwen Sparse Attention (QSA) during continued pretraining, widens the residual stream to four gated branches (Gated Residual, GR), adds 51B host-resident [n-gram embedding](../../../../terms/n-gram-embeddings.md) parameters, and trains with [Muon](../../../../terms/muon.md) plus a refitted hyperparameter law.

**The number:** On 14 base-model benchmarks it leads the 397B-A17B predecessor on 8 and trails on 6 by at most 2.6 points; at 1M-token context, QSA reports 7.6× prefill and 4.9× decode attention-kernel speedups.

## The Big Picture

![Qwen3.8-Flash-Next architecture showing the GDN/QSA hybrid backbone, GR read and write paths, n-gram embedding layer, and MTP modules](assets/qwen3-8-next-architecture.jpg)

*Source: Figure 1 in the supplied Qwen3.8-Flash-Next technical report. ① Input tokens feed the vocabulary embedding and a single n-gram embedding layer at Layer 2; its 51B parameters are prefetched from host memory. ② The backbone repeats blocks of three GDN layers and one QSA layer, so most token mixing uses a fixed-size recurrent state while every fourth layer keeps exact or sparse global retrieval. ③ Every sublayer reads and writes through GR: four residual branches, an elementwise sigmoid read gate, and a per-branch write scalar. ④ MTP modules reuse QSA top-k indices across speculative decoding steps before the prediction head produces the next token.*

The model is easiest to read as four budgets that are deliberately separated:

| Budget | Qwen3.8-Flash-Next decision | Problem it addresses |
|---|---|---|
| Token mixing | 3 GDN layers + 1 global/QSA layer per block | Full attention grows quadratically; a purely recurrent state loses exact retrieval. |
| Long-context indexing | QSA scores 4-token blocks, then reads only selected tokens | A token-level sparse indexer is still $O(n^2)$ at 1M tokens. |
| Residual capacity | Four branches, elementwise read gate, no branch-mixing matrix | Pre-norm attenuates the signal; HC-style mixing costs a full residual read. |
| Stored capacity | 51B n-gram embedding parameters off the accelerator | MoE capacity still activates experts; lookup capacity costs almost no per-token FLOPs. |

## Why This Exists

Suppose a team has a 397B-A17B flagship and a hard budget: the next model may activate one-third as many parameters, train on one-third as many tokens, and spend roughly one-ninth the training FLOPs. The obvious moves each help one axis and hurt another.

A sliding-window hybrid lowers attention cost but loses long-range retrieval: in the report's 25B-A3B ablation it scores 45.48 on MATH versus 49.40 for full attention. A token-level sparse indexer cuts attention FLOPs, but its own $O(n^2)$ score pass becomes the bottleneck at 1M tokens. Widening the residual stream adds capacity but multiplies memory traffic. A larger n-gram vocabulary lowers loss monotonically (1.585 at 0× to 1.526 at 200×) while downstream accuracy saturates. Raising the learning rate and batch size to recover quality is exactly what destabilizes a long run.

The report's answer is to stop treating these as independent knobs. Every candidate change is evaluated on three axes at once: loss together with downstream benchmarks; training, prefill, and decode cost; and the effect on the optimal hyperparameters and training stability. The design loop is the contribution; the individual layers are its outputs.

## The Landscape

The editable Mermaid source is [qwen3-8-next-landscape.mmd](assets/qwen3-8-next-landscape.mmd).

```mermaid
flowchart TD
  Full[Full softmax attention] --> SWA[Sliding-window attention]
  Full --> Hybrid[Hybrid token mixing]
  SWA --> SWAH[SWA hybrid]
  SWAH -. loses long-range retrieval .-> GDNMix

  Linear[Linear attention] --> Delta[DeltaNet]
  Delta --> GDN[Gated DeltaNet]
  GDN --> GDNMix[GDN hybrid: 3 GDN + 1 global]
  Hybrid --> GDNMix

  Sparse[Sparse attention] --> DSA[DSA token-level indexer]
  DSA --> IndexShare[IndexShare / IndexCache cross-layer reuse]
  DSA --> QSA[Qwen Sparse Attention: micro-block indexer]
  GDNMix --> QSA

  Res[Single residual stream] --> PreNorm[Pre-norm residual]
  PreNorm --> Widen[Widen the stream]
  Widen --> HC[Hyper-Connections / mHC]
  Widen --> GR[Gated Residual: elementwise read gate, no H_res]
  PreNorm --> AttnRes[Attention Residual]

  Capacity[Capacity scaling] --> MoE[Mixture of Experts]
  Capacity --> Ngram[N-gram embedding tables off accelerator]

  AdamW[AdamW] --> Muon[Muon: orthogonalized momentum]
  Muon --> Canzona[Canzona: shape-aware optimizer partitioning]

  OldHP[Qwen3.5 hyperparameter recipe] --> NewHP[New batch-size and learning-rate law]
  GR --> Stability[Stability margin]
  Muon --> Stability
  Stability --> NewHP

  GDNMix --> Model[Qwen3.8-Flash-Next]
  QSA --> Model
  GR --> Model
  AttnRes -. compared against .-> GR
  HC -. compared against .-> GR
  MoE --> Model
  Ngram --> Model
  Canzona --> Model
  NewHP --> Model

  style Model fill:#d5e8d4,stroke:#82b366,stroke-width:3px
  style GR fill:#fff2cc,stroke:#d6b656
  style QSA fill:#dae8fc,stroke:#6c8ebf
  style GDNMix fill:#dae8fc,stroke:#6c8ebf
```

Qwen3.8-Flash-Next sits at the intersection of four lineages. Token mixing descends from full attention through [linear attention](../../../../terms/linear-attention.md) to DeltaNet and GDN; [sliding-window attention](../../../../terms/sliding-window-attention.md) is the local-attention sibling that the hybrid rejects as a full replacement, and the hybrid keeps one exact global layer instead of choosing one mechanism for every layer. Sparse attention descends from DSA's token-level indexer; QSA's sibling is [cross-layer index reuse](../../../../terms/cross-layer-index-reuse.md) (IndexShare/IndexCache), which the report argues is weaker in a GDN hybrid because inter-layer similarity is lower. The residual path descends from pre-norm through Hyper-Connections/mHC and Attention Residual; GR is a sibling that spends its expressiveness on the read and drops the branch-mixing matrix. Capacity descends from MoE to n-gram embedding tables. Muon, Canzona, and the new hyperparameter law are the control layer that ties the architecture to a trainable, stable recipe.

## The Core Idea

Treat architecture, optimizer, and hyperparameters as one control loop. Put capacity where it is cheap to touch—a fixed-size GDN state, host-resident n-gram tables, four residual branches—keep exact token retrieval on a schedule with one global/QSA layer in four, and use bounded multiplicative gates to keep the whole stack stable. That stability margin is then spent on larger learning rates and batches, which improves throughput and convergence. The result is not a single clever layer; it is a recipe in which each efficiency gain is paired with the quality or stability mechanism that keeps it from becoming a false economy.

## Symbol Map

The report uses $n_r$ for the number of residual branches, $r$ for the QSA compression ratio, and $K$ for the QSA token budget. Subscript $t$ is a token position; superscript $(\ell)$ is a sublayer index. GR's $G$ is a gate, not a gradient; Muon's $B$ is batch size, not a branch count.

| Symbol | Human name | Shape / scope | Plain meaning |
|---|---|---|---|
| $n_r$ | residual branch count | 4 | Number of parallel residual streams read by every sublayer. |
| $\mathbf R^{(\ell)}$ | residual state | $n_r \times d$ | Four branches before sublayer $\ell$. |
| $\mathbf G$ | read gate | $n_r \times d$ | Elementwise sigmoid gate deciding how much of each branch/channel enters the sublayer. |
| $s_i$ | write scalar | per branch | Per-branch volume knob for writing the sublayer output. |
| $\mathbf S_t$ | GDN state | $d_k \times d_v$ per head | Fixed-size associative memory updated by decay and delta write. |
| $\alpha_t$ | GDN decay | scalar per head/token | How much of the old state survives. |
| $\beta_t$ | GDN write strength | scalar per head/token | How strongly the delta correction is written. |
| $r$ | QSA compression ratio | 4 tokens/block | Number of tokens averaged into one indexer key. |
| $K$ | QSA token budget | 2048 | Tokens the sparse core attention may read per query. |
| $K_B$ | QSA block budget | 512 | Blocks selected after top-k; $K_B = \lceil K/r \rceil$. |
| $I_{ib}$ | block importance | per query/block | ReLU query–block score summed over indexer heads. |
| $B$ | batch size | tokens per optimizer step | Hyperparameter refitted by the new scaling law. |
| $\eta$ | learning rate | scalar | Peak learning rate; also refitted. |
| $\mu$ | Nesterov momentum | 0.95 | Momentum used before Muon orthogonalization. |

## Deep Dive

### GDN hybrid: compress the prefix, keep one exact layer in four

**What it does:** Three of every four token-mixing layers use Gated DeltaNet, a fixed-size recurrent memory; the fourth uses global attention so the model retains direct token-level retrieval.

**Why it matters:** Full self-attention gives exact access to every preceding token, but its token-mixing cost grows quadratically and its [KV cache](../../../../terms/kv-cache.md) grows linearly during generation. Sliding-window attention bounds both, but information outside the window can only propagate indirectly through depth. GDN compresses the prefix into a fixed-size state at linear cost; the periodic global layer restores what a finite-state memory cannot reproduce exactly.

**How it works:** For each head, GDN keeps a state $\mathbf S_t \in \mathbb{R}^{d_k \times d_v}$ and applies a gated [delta rule](../../../../terms/delta-rule.md):

$$
\tilde{\mathbf S}_{t-1} = \alpha_t \mathbf S_{t-1}, \qquad
\mathbf e_t = \mathbf v_t - \tilde{\mathbf S}_{t-1}^{\top}\mathbf k_t,
$$

$$
\mathbf S_t = \tilde{\mathbf S}_{t-1} + \beta_t \mathbf k_t \mathbf e_t^{\top}, \qquad
\mathbf y_t = \mathbf S_t^{\top}\mathbf q_t.
$$

The decay $\alpha_t$ controls the lifetime of the existing state; the delta term estimates the value already associated with $\mathbf k_t$ and writes only the residual error. Repeated or similar keys therefore update an existing association instead of accumulating unbounded outer products. The gates are input-dependent:

$$
\beta_t = \sigma(\mathbf W_\beta \mathbf x_t), \qquad
\alpha_t = \exp\left[-\exp(\mathbf A)\operatorname{softplus}(\mathbf W_\alpha \mathbf x_t + \mathbf b_\alpha)\right].
$$

Queries and keys pass through short depthwise causal convolutions and L2 normalization before the recurrence; the output is zero-centered RMS-normalized and modulated by a sigmoid output gate. The report keeps RoPE in the global layers. A NoPE variant looks indistinguishable during pretraining but produces a substantially higher rate of endless generation after post-training, so positional encoding stays.

![Gated DeltaNet token mixer with short convolutions, L2 normalization, decay and write gates, and a sigmoid output gate](assets/gdn-token-mixer.jpg)

*Source: Figure 2 in the supplied technical report. ① Queries and keys pass through short causal convolutions and L2 normalization. ② The decay gate $\alpha_t$ and write gate $\beta_t$ control the recurrent update. ③ The delta rule erases the stale association at the current key before writing the new value. ④ A sigmoid output gate modulates the zero-centered RMS-normalized output.*

The architecture ablation uses three 28-layer 25B-A3B MoE checkpoints trained on 400B tokens at 4K context and 80B tokens at 32K context. The GDN hybrid beats the full-attention Transformer on 8 of 9 benchmarks and the SWA hybrid on 7, with the highest average:

| Architecture | MMLU | MMLU-Pro | MATH | GSM8K | BBH | EvalPlus | MultiPL-E | Avg. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full attention | 62.65 | 37.59 | 49.40 | 75.13 | 63.78 | 51.01 | 39.73 | 49.87 |
| SWA hybrid | 66.30 | 40.67 | 45.48 | 74.22 | 65.88 | 52.12 | 41.93 | 51.15 |
| GDN hybrid | 66.26 | 42.82 | 53.98 | 77.07 | 68.72 | 49.71 | 47.48 | 53.81 |

Avg. is the paper's unweighted mean over all nine benchmarks; the table shows the columns that separate the architectures. The SWA hybrid is marginally higher on MMLU and stronger on EvalPlus; the GDN hybrid is 8.5 points higher than the SWA hybrid on MATH. That is the concrete cost of replacing exact retrieval with a bounded window. FlashQLA, a TileLang-based fused linear-attention kernel library, reports a 2–3× forward and roughly 2× backward speedup over the FLA Triton baseline on NVIDIA GPUs.

**The intuition:** Let most layers carry a compact running summary of the prefix, and let every fourth layer keep a precise lookup table of the actual tokens.

**A concrete example:** In a 1M-token coding session, the GDN layers compress old tool output into a fixed-size state; the global layer can still retrieve an exact identifier or line from the repository when the task needs it.

**Remember:** GDN is not a drop-in replacement for attention. The hybrid's quality comes from the periodic exact layer, and the 3:1 ratio is an efficiency-quality compromise, not a claim that recurrence alone is sufficient.

### QSA: make the indexer cheaper, not just the attention

**What it does:** Qwen Sparse Attention replaces the global-attention layers during continued pretraining with a sparse attention module whose indexer scores 4-token blocks rather than individual tokens.

**Why it matters:** DSA-style sparse attention uses a lightweight token-level indexer to choose a sparse mask, but the indexer itself remains $O(n^2)$. At 1M tokens the indexer becomes a major bottleneck. Cross-layer index sharing (IndexShare/IndexCache) is one alternative, but it relies on adjacent full-attention layers having similar selections; in a GDN hybrid those layers are separated by three recurrent layers, so inter-layer similarity is lower.

**How it works:** The indexer is an MQA module with four query heads and one shared key head. Keys are partitioned into non-overlapping blocks of $r=4$ tokens and average-pooled before partial RoPE is applied:

$$
\widehat{\mathbf k}_b = \operatorname{RMSNorm}\left(\operatorname{AvgPool}(\mathbf k_{p_b:p_b+r-1})\right).
$$

Compression happens before positional encoding so that tokens with different rotary phases are not averaged together. Each query keeps its token position; each compressed key gets the block's starting position. Block-causal scoring sums ReLU-activated query–block similarities over indexer heads:

$$
I_{ib} = \sum_{h=1}^{H}\operatorname{ReLU}\left(\left\langle \mathbf q_i^h, \bar{\mathbf k}_b\right\rangle\right),
\qquad
\mathcal B_i = \operatorname{TopK}_{K_B}\left(\{I_{ib}\}_b\right),
\qquad
K_B = \left\lceil \frac{K}{r} \right\rceil.
$$

With $K=2048$ and $r=4$, each query selects up to 512 complete blocks, expands them to token indices, truncates to the token budget, and always includes the tail tokens in the final incomplete block. The main K/V cache is still retained at full resolution; QSA changes what is read, not what is stored.

![Qwen Sparse Attention: compressed lightweight indexer selects top-k blocks, then sparse core attention reads the selected tokens](assets/qsa-architecture.jpg)

*Source: Figure 3 in the supplied technical report. ① The compressed indexer applies average pooling and partial RoPE to keys, then scores block-causal candidates. ② Top-k selection produces block indices. ③ The indices expand into a micro-block sparse mask. ④ Sparse core attention reads only the selected tokens from the full-resolution K/V cache.*

QSA is introduced during continued pretraining at 256K sequence length in two stages. Stage 1 distills the full-attention distribution into the indexer for 1,000 steps (learning rate $1 \times 10^{-3}$, 8 sequences of 256K tokens, about 2B tokens). Stage 2 trains the backbone and indexer jointly under the sparse pattern for 8,000 steps (learning rate $2.5 \times 10^{-5}$, 96 sequences of 256K tokens, about 200B tokens). The KL loss is computed only over the selected blocks, with teacher probabilities renormalized inside the selection. A fused QSA kernel computes sparse attention and the KL loss without materializing intermediate results.

The reported results are close to full attention on short-context tasks and better at long context:

| Setting | Full attention | QSA | Delta |
|---|---:|---:|---:|
| Short-context average (8 benchmarks) | 75.9 | 76.8 | +0.9 |
| RULER, 512K–1M | 90.08 | 93.00 | +2.92 |
| MRCR, 512K | 30.66 | 40.53 | +9.87 |
| MRCR, 1M | 20.71 | 26.44 | +5.73 |
| MRCR, 128K | 97.14 | 95.98 | −1.16 |
| MRCR, 256K | 94.20 | 93.00 | −1.20 |
| MTP accepted length (4-step) | 4.06 | 4.07 | +0.01 |

The loss curve with QSA stays within about $10^{-4}$ of the full-attention baseline during sparse training. At 1M context, the kernel-level attention module is 7.6× faster in prefill and 4.9× faster in decode; the indexer's own cost falls roughly with the compression ratio. The architecture ablation also compares against training-aware IndexShare: QSA matches the full-attention baseline at a relative indexer latency of 0.25, while IndexShare remains below the baseline at 0.5. The report adopts four query heads to balance prefill speed and accuracy.

**The intuition:** Summarize the library into shelves, score the shelves, then read only the selected shelves at full resolution.

**A concrete example:** For a 1M-token agent trace, the indexer scores 250K compressed blocks rather than 1M tokens; the core attention reads 2,048 selected tokens per query instead of the whole context.

**Remember:** QSA compresses the indexer's sequence, not the main KV cache. The main K/V is still stored and read sparsely; the saving is in scoring and reading, not in cache capacity.

### Gated Residual: widen the stream, gate the read, drop the mixer

**What it does:** Gated Residual widens the residual stream to $n_r=4$ branches, normalizes each branch, predicts an elementwise sigmoid gate from all branches, averages the gated branches into the sublayer input, and writes the output back to every branch with a per-branch scalar.

**Why it matters:** Pre-normalization keeps training stable at scale, but every block reads the same stream, so a feature written early must compete with everything written after it. Hyper-Connections and mHC widen the stream, but their branch-mixing operator $H_{\mathrm{res}}$ requires a full read of the residual state per block, which dominates the inference cost of a widened stream. GR spends its expressiveness on the read instead and removes the mixer.

**How it works:** Each branch is normalized independently, then a low-rank bottleneck predicts per-branch, per-channel gates from all branches:

$$
\mathbf G = \operatorname{unvec}\,\sigma\left(\mathbf W_u\operatorname{SiLU}\left(\frac{1}{n_r}\mathbf W_d\operatorname{vec}(\widehat{\mathbf R})\right)\right),
\qquad
\mathbf x = \frac{1}{n_r}\sum_{i=1}^{n_r}\mathbf G_i \odot \widehat{\mathbf R}_i.
$$

The block output $\mathbf y$ is written to every branch through one data-dependent scalar per branch:

$$
\mathbf s = 2\sigma\left(\frac{1}{n_r}\mathbf W_w\operatorname{vec}(\widehat{\mathbf R})\right),
\qquad
\mathbf R_i' = \mathbf R_i + s_i\mathbf y.
$$

The read already normalizes and gates, so GR replaces the block's pre-normalization rather than sitting in front of it. With no mixing operator, each branch is a plain accumulator of past outputs; the branches stay separate and the information flow is easy to decompose. The reported configuration uses four branches with a separate GR module for the attention and MLP blocks of every layer.

![Cross-layer paths added by Gated Residual: one branch carries long-range paths from layer 0 to later attention layers, while three branches stay local](assets/gr-cross-layer-paths.jpg)

*Source: Figure 7 in the supplied technical report. ① Each row is one residual branch; a connection runs from the sublayer that wrote into that branch to a later sublayer that reads it back. ② Line width and opacity encode the extra share of the reader's input supplied by that writer compared with a single residual stream. ③ One branch carries long-range paths (layer 0 GDN to later attention layers), while the other three stay local. ④ Shaded regions are softmax-attention layers, every fourth in the hybrid.*

The residual ablation on 25B-A3B models trained on 560B tokens shows both a loss and a benchmark gain:

| Residual design | Loss | MMLU-Pro | MATH | BBH | EvalPlus | Avg. |
|---|---:|---:|---:|---:|---:|---:|
| Pre-norm | 1.617 | 38.40 | 53.92 | 64.73 | 49.25 | 50.91 |
| mHC (static) | 1.596 | 43.69 | 55.08 | 65.42 | 49.59 | 52.49 |
| mHC (dynamic) | 1.594 | 45.84 | 59.54 | 66.01 | 52.16 | 54.47 |
| GR | 1.590 | 46.02 | 61.18 | 66.54 | 51.36 | 54.66 |

Avg. is the paper's unweighted mean over all nine benchmarks; the table shows selected columns. Two details matter for reading this table. First, widening with static operators is worth 1.58 average points over pre-norm, and making the read and write data-dependent adds another 1.98. The loss gap between static and dynamic mHC is only 0.002, yet the benchmark gap is substantial; loss alone would have understated the change. Second, the ablation rejects several plausible shortcuts: refining the write gate to per-channel granularity gives almost nothing, the branch-mixing operator adds little once the read and write are expressive, and sparse reads of only the two highest-gated branches look fine in pre-training but degrade clearly after post-training.

The cross-layer path analysis explains where the extra width goes. One branch preserves early attention/GDN outputs across many layers; the other three stay local. Layer-0 GDN to layer-15 attention rises from a 0.020 share in the reference model to 0.138 with GR, and the share holds across readers from layer 10 to 19. Adjacent-layer paths collectively gain 0.96 in share, long-range paths gain 0.91, and mid-range paths lose 3.21; the weighted-average skip is almost unchanged, so GR redistributes cross-layer information rather than adding more of it. The sublayers that read most heavily from the branches are predominantly the global-attention layers, which act as the hub for explicit long-range context that GDN compresses away.

For inference, GR stores the residual state in FP8 and fuses the read and write into one kernel each, with group RMSNorm folded into the read. FP8 halves the bytes moved relative to BF16 with almost no quality loss. The gate also supplies the stability margin analyzed below.

**The intuition:** Give the residual stream four lanes, let each layer read all lanes through a learned per-channel gate, and write back with a per-lane volume knob; no lane-mixing matrix is needed.

**A concrete example:** In the 1M-token coding session, layer-0 GDN output stays accessible to later attention layers through one long-range branch, while the local branches carry recent tool output; a single residual stream would have only one decay rate for every writer.

**Remember:** GR's gain is not just width. It is the combination of width, elementwise read gating, and removing the residual mixing operator; the gate is also the stability mechanism.

### N-gram embedding: add capacity off the accelerator

**What it does:** A single n-gram embedding layer at Layer 2 uses short n-grams ending at each token as keys into large embedding tables; the retrieved vectors augment the token representation. The tables hold 51B parameters and are prefetched from host memory.

**Why it matters:** MoE adds capacity by activating a subset of experts, but every activated expert still costs per-token FLOPs. N-gram lookup adds capacity with negligible additional per-token computation, and deterministic addressing makes host-memory offload and asynchronous prefetch practical. The capacity is outside the backbone, so it scales parameter count without scaling the hot path.

**How it works:** The report ablates placement under a fixed parameter budget. No single depth regime dominates: the first two layers perform strongly, intermediate and deep placements remain competitive, and distributing the budget across multiple layers gives no consistent benefit. A single layer is sufficient, and Layer 2 is chosen so host-memory prefetch overlaps with Layer 1 computation. The placement ranking is similar under full attention and GDN, so it is largely insensitive to the token-mixing mechanism.

Vocabulary scaling is the more interesting result. With the MoE budget held fixed, loss falls monotonically as the n-gram vocabulary grows from 20× to 200× the base tokenizer vocabulary, while downstream accuracy saturates or fluctuates:

| Vocabulary scale | Loss | MMLU | MMLU-Pro | MATH | GSM8K | C-Eval | CMMLU |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 1.585 | 62.78 | 33.43 | 32.52 | 59.21 | 66.91 | 68.10 |
| 20× | 1.553 | 64.14 | 34.46 | 37.38 | 65.09 | 71.75 | 72.29 |
| 50× | 1.541 | 64.71 | 35.80 | 37.32 | 64.00 | 72.12 | 72.48 |
| 100× | 1.534 | 64.70 | 35.87 | 36.98 | 63.08 | 73.75 | 72.73 |
| 200× | 1.526 | 64.85 | 35.21 | 35.34 | 62.96 | 74.94 | 73.24 |

Loss keeps falling, but MMLU-Pro peaks at 100× and MATH/GSM8K are best at 20–50×. Chinese benchmarks are the exception: they improve consistently with vocabulary size. Under a fixed total parameter budget, the loss optimum is at 10× (25% of parameters), but downstream benchmarks show no clear improvement over the MoE-only baseline. The report concludes that n-gram embeddings and MoE experts play distinct roles in scaling capacity, and it does not find consistent gains from token normalization, non-uniform allocation across n-gram orders, or frequency-based slot partitioning.

**The intuition:** Add a huge but rarely touched lookup table outside the compute path; the model pays only for the rows it reads.

**A concrete example:** Repeated identifiers, names, and code tokens in a long agent trace can be supplied by the n-gram table without spending MoE FLOPs; the table is prefetched while Layer 1 runs.

**Remember:** N-gram scaling is a capacity axis, not a loss-minimization knob. Loss falls monotonically while downstream accuracy saturates, so tuning the vocabulary by loss alone would over-allocate capacity.

### Muon and Canzona: orthogonalize the right matrices

**What it does:** Muon replaces AdamW for the two-dimensional weights that genuinely act as linear maps: attention q/k/v and output projections, GDN input/output projections, routed and shared expert fc1/fc2, and the key/value projection in n-gram embedding layers.

**Why it matters:** Orthogonalizing the momentum makes the update direction better conditioned and has been shown effective at scale. But Muon's per-parameter FLOPs depend on matrix shape rather than parameter count, and Megatron's fused storage layouts concatenate independent operators. Applying Muon naively mixes singular directions across unrelated sub-blocks and computes the update scale from the wrong shape.

**How it works:** The report applies the Newton–Schulz iteration to a Nesterov-accelerated momentum with $\mu=0.95$, using the Polar Express per-step coefficient schedule and 8 iteration steps. The orthogonalized result is scaled by $\gamma(A,B)=0.2\sqrt{\max(A,B)}$ for a parameter of shape $A \times B$, making the update RMS independent of matrix shape. Fused parameters are split before orthogonalization: qkv and the GDN input projection are split at per-head granularity, and fc1 is split into gate and up halves. The GDN decay and beta projections produce one scalar per head and are excluded as vectors.

The optimizer assignment is deliberately mixed. Input embeddings and the output head stay on AdamW; the MoE router stays on AdamW because Muon exacerbates early-training fluctuations and destabilizes it; the two low-rank GR projections perform better on AdamW because of their elongated shape; the n-gram embedding table runs on Adam with weight decay disabled.

At scale, Canzona decouples logical optimizer assignment from physical parameter layout. An α-balanced static partitioner reassigns whole parameters to equalize estimated Newton–Schulz FLOPs across data-parallel ranks, and an asynchronous Micro-Group pipeline reconstructs each Muon-owned matrix via fused [All-to-All](../../../../terms/all-to-all.md) across tensor-parallel ranks. Each owner runs a step mathematically equivalent to single-device Muon, ZeRO-1 bucket geometry is preserved, and the whole step is captured in a CUDA graph to remove the launch overhead of hundreds of small kernels per layer.

**The intuition:** Orthogonalize each true linear operator, not a concatenated storage layout; then balance the cubic cost by shape, not by element count.

**A concrete example:** A fused qkv matrix contains three operators. Orthogonalizing it as one matrix mixes singular directions across queries, keys, and values; splitting it per head improves both loss and downstream benchmarks.

**Remember:** Muon is not a drop-in replacement for every parameter. The router, embeddings, output head, and GR low-rank projections stay on AdamW for stability or shape reasons.

### Hyperparameter scaling and stability: spend the stability margin

**What it does:** The report refits the Qwen3.5 scaling law for batch size $B$ and learning rate $\eta$, removes batch-size warmup, and verifies the recipe with stress tests at 2× and 4× the optimal learning rate.

**Why it matters:** The optimal hyperparameters depend on the architecture and optimizer, so a recipe tuned for Qwen3.5 may be suboptimal once both change. The new architecture is more stable, which means it can accept a larger learning rate and batch size; those larger values improve convergence and parallel throughput. Batch-size warmup, by contrast, costs optimizer steps for no final gain.

**How it works:** The new law predicts substantially larger batch sizes and learning rates, with a slower decay as model size increases. The batch-size prediction is validated on a 20-layer 10.8B-A0.89B MoE trained for 4T tokens: the previous recipe ($B=12.6$M) ends at 1.5774, the predicted optimum ($B=25.2$M) at 1.5702, and a 1.5× larger batch ($B=37.7$M) at 1.5707. The loss rises steeply below the prediction and is nearly flat above it. Reaching $B=25.2$M through a ramp from 6.3M performs no better than starting at the target and takes 18.8% more optimizer steps; no warmup run improves on the constant-batch baseline.

The learning-rate prediction is validated on a 48-layer 156B-A7B MoE over 419B tokens. The predicted optimum ($B=8.4$M, $\eta=1.76\times10^{-3}$) yields 60.55 average accuracy, versus 56.41 for the Qwen3.5 recipe; the four settings near the optimum sit within $7\times10^{-4}$ of each other in loss, a flat bowl over at least a factor of $\sqrt{2}$ in learning rate and +25% in batch size. The maximum pre-clip gradient norm reaches 28% of the clipping threshold at the predicted optimum, versus 51% under the old recipe.

The stress tests hold the learning rate constant at 2× and 4× its optimal value to reproduce large-scale instabilities within a smaller budget:

| Stress level | AdamW, Qwen3.5 structure | Muon, Qwen3.5 structure | Muon + GR |
|---|---:|---:|---:|
| 2× optimal LR, loss spikes per 10k steps | 4.3 | 0.2 | 0.2 |
| 4× optimal LR, loss spikes per 10k steps | 183 | not reported | 0 |
| 4× optimal LR, clipping-threshold crossings | 213 of 19,932 | 0 | 0 |

The gate is the key stability mechanism. At 3× the optimal learning rate, toggling GatedNorm on a fixed AdamW structure reduces the spike rate from 32.0 to 3.2 per 10k steps and cuts threshold crossings from 256 to 20. A learning-rate ladder shows that activation outliers grow almost proportionally with the learning rate on the ungated baseline, while the spike rate grows much faster; the gate supplies the rescaling directly instead of letting the network grow outliers. In the production run, the first 276B tokens show GR lowering loss by 0.026 and the full recipe by 0.058 over the Muon baseline; the gated runs have 4.3–4.7× lower gradient-norm standard deviation and never cross the clipping threshold. The full-scale training completed without a loss spike or anomalous gradient-norm fluctuation, without qk-clip or SwiGLU-clip.

![Training loss at 4× the optimal learning rate: AdamW spikes while Muon and Muon + Gated Residual remain stable](assets/stress-test-4x-learning-rate.jpg)

*Source: Figure 10(b) in the supplied technical report. The 28-layer 25B-A3B MoE is trained at a constant 4× optimal learning rate. AdamW (blue) spikes repeatedly and engages the clipper; Muon (orange) is more stable; Muon + Gated Residual (green) records zero loss spikes.*

**The intuition:** Stability is not just a safety property; it is a performance budget that lets you raise the learning rate and batch size.

**A concrete example:** At 4× the optimal learning rate, the AdamW baseline spikes 183 times per 10k steps and crosses the clipping threshold 213 times; the GR run never crosses it. That margin is what justifies the new law's larger $B$ and $\eta$.

**Remember:** The gate is the stability mechanism; the larger hyperparameters are the payoff. Removing batch-size warmup is a Muon-specific result, not a universal prescription.

## Putting It Together

Follow one decode token through the shipped architecture at a 1M-token context:

| Step | Actor | Input state | Action | Output state |
|---:|---|---|---|---|
| 1 | Vocabulary and n-gram embedding | Token ID and recent token context | Look up the token embedding and the Layer-2 n-gram embedding; the 51B table is prefetched from host memory | Augmented token representation |
| 2 | GDN layer | Previous recurrent state $\mathbf S_{t-1}$ | Apply decay $\alpha_t$, compute the delta error, write $\beta_t\mathbf k_t\mathbf e_t^\top$, read with $\mathbf q_t$ | Updated fixed-size state and token-mixer output |
| 3 | GR read | Four residual branches | Normalize each branch, predict elementwise gates from all branches, average the gated branches | Sublayer input |
| 4 | QSA layer (every fourth) | Query and compressed key blocks | Score 4-token blocks, select top-512 blocks (2,048 tokens), expand to token indices, include tail tokens | Sparse attention output over the selected K/V |
| 5 | MoE | GR output | Route the token to a small set of experts and combine their outputs | Feed-forward output |
| 6 | GR write | Sublayer output and four branches | Predict one write scalar per branch and add $s_i\mathbf y$ to each branch | Updated residual state, stored in FP8 |
| 7 | MTP modules | Hidden state and QSA top-k indices | Reuse the selected indices across speculative decoding steps and predict draft tokens | Draft tokens for verification |
| 8 | Prediction head | Final hidden state | Project to vocabulary logits and sample the next token | Next token |

The handoff is the point: GDN keeps the long history in a fixed-size state, QSA keeps exact retrieval available on a sparse schedule, GR keeps the residual path expressive without a branch-mixing read, and the n-gram table adds capacity without touching the hot path. At training time, the same components interact with Muon and the hyperparameter law: the gate lowers gradient-norm spikes, the stability margin permits a larger learning rate and batch size, and Canzona keeps the Muon step shape-balanced across data-parallel and tensor-parallel ranks.

## What This Buys You

### The headline claim

Qwen3.8-Flash-Next-Base retains the quality of the 397B-A17B Qwen3.7-Plus-Base while activating about one-third as many parameters per token, training on about one-third as many tokens, and consuming roughly one-ninth the training FLOPs. It beats the 397B predecessor on 8 of 14 benchmarks and trails on 6 by at most 2.6 points.

![Training loss of Qwen3.8-Flash-Next, Qwen3.5 + Muon, and Qwen3.5 + Gated Residual + Muon over the first 276B tokens](assets/production-loss-gap.jpg)

*Source: Figure 13(a) in the supplied technical report. The three runs share data order, learning-rate schedule, and optimizer. Adding GR lowers loss by 0.026 at 276B tokens; the full Flash-Next recipe lowers it by a further 0.032, for a total gain of 0.058 over the Muon baseline.*

### How we know: base-model benchmark evidence

| Benchmark | Qwen3.8-Flash-Next-Base (125B params / 6B active) | Qwen3.7-Plus-Base (397B params / 17B active) | Delta |
|---|---:|---:|---:|
| MMLU | 90.36 | 90.43 | −0.07 |
| MMLU-Redux | 90.68 | 91.47 | −0.79 |
| MMLU-Pro | 73.23 | 70.90 | +2.33 |
| SuperGPQA | 51.36 | 48.42 | +2.94 |
| BBH | 90.87 | 89.41 | +1.46 |
| GPQA | 51.42 | 51.52 | −0.10 |
| GSM8K | 93.29 | 92.95 | +0.34 |
| MATH | 72.78 | 74.38 | −1.60 |
| EvalPlus | 78.76 | 78.06 | +0.70 |
| MultiPL-E | 79.09 | 81.68 | −2.59 |
| SWEBench-Pretrain | 50.99 | 49.24 | +1.75 |
| MGSM | 89.33 | 85.42 | +3.91 |
| MMMLU | 84.86 | 84.53 | +0.33 |
| INCLUDE | 78.40 | 78.90 | −0.50 |

The model also beats the dense 27B Qwen3.8-27B-Base on all 14 benchmarks, which is the cleaner scaling comparison: the 125B/6B model has more total capacity but far fewer active parameters than the dense 27B.

### The mechanism behind the numbers

Three multiplicative effects explain the headline. First, token mixing: three of four layers use a fixed-size GDN state, so most layers do not grow a KV cache; the fourth keeps exact retrieval. Second, QSA: at continued-pretraining time the exact layers become sparse, and the indexer scores 4-token blocks rather than every token, so long-context prefill and decode costs fall. Third, capacity: 51B n-gram parameters sit off the accelerator and add knowledge-like capacity without per-token FLOPs, while GR adds residual capacity and stability. The hyperparameter law then converts the stability margin into larger $B$ and $\eta$, improving convergence at the same token budget.

The long-context numbers are the most direct evidence for QSA: RULER beyond 512K rises from 90.08 to 93.00, and MRCR at 1M rises from 20.71 to 26.44. The short-context average also rises slightly (75.9 to 76.8), so QSA is not trading general capability for long-context speed. MTP accepted length is essentially unchanged (4.06 to 4.07), which matters because QSA also replaces the MTP attention layers and reuses top-k indices across draft steps.

### ⚠️ How to read these numbers

> **Warning:** The 8/14 win count is not dominance. Six benchmarks trail, with MultiPL-E 2.59 points lower; the comparison is base-model pre-training, not post-trained chat or agent quality. The report gives one evaluation per setting and explicitly calls the top-setting margins observational. QSA is slightly worse than full attention on MRCR at 128K and 256K (95.98 vs 97.14 and 93.00 vs 94.20), so "QSA improves long context" should be read as "QSA improves the 512K–1M regime and keeps short-context averages close," not as a uniform win. The report describes 125B parameters plus 51B n-gram embedding parameters held off the accelerator; the activated 6B is the compute-relevant number. No public training recipe, data mixture, or infrastructure recipe is supplied.

## Where It Breaks

| Failure mode | When it happens | Impact |
|---|---|---|
| QSA block recall | The relevant token falls in a block outside the top-$K_B$ selection | Sparse core attention never reads it; tail tokens are included, but dropped blocks are unrecoverable. |
| Short-context retrieval regression | MRCR at 128K or 256K | QSA scores 95.98/93.00 versus 97.14/94.20 for full attention; a small but real regression. |
| Host-memory bandwidth | The 51B n-gram tables are prefetched from host memory | Limited PCIe/NVLink or host RAM turns lookup into a stall; prefetch overlap depends on Layer 1 compute. |
| Residual memory traffic | Four branches stored in FP8 or BF16 | Decode is memory-bound; widening multiplies state reads and writes even with fused kernels. |
| Sparse branch reads | Reading only the two highest-gated branches | Pre-training loss and benchmarks look fine, but post-training quality degrades; the report rejects it. |
| NoPE | Removing positional encoding from the global layers | Pre-training looks fine, but post-training endless generation rises; the report keeps RoPE. |
| Batch-size warmup removal | Switching back to AdamW or a different optimizer | The no-warmup result is tied to Muon's large-batch data efficiency; do not generalize it blindly. |
| Router on Muon | Applying Muon to the MoE router | Early-training fluctuations and router instability; the report keeps the router on AdamW. |
| N-gram vocabulary scaling | Tuning the vocabulary by loss alone | Loss falls monotonically while downstream accuracy saturates or fluctuates; Chinese benchmarks are the exception. |
| Evaluation noise | Single run per setting | Small ranking differences among top settings are within noise; the report says so explicitly. |
| Reproducibility | Reproducing the full recipe | No public training code, data mixture, or infrastructure; only FlashQLA is released. |

## One Thing to Remember

**Qwen3.8-Flash-Next's real contribution is the control loop, not any single layer: cheap capacity off the hot path, exact retrieval on a schedule, and bounded gates that buy enough stability to raise the learning rate and batch size.** The GDN hybrid, QSA, GR, n-gram tables, and Muon are the individual moves; the design principle is that loss, benchmarks, cost, and stability must be optimized together, because each axis can make a locally good change look better than it is.

## Go Deeper

- **Read:** [Qwen3.8-Flash-Next model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) and the supplied technical report; no arXiv identifier is stated.
- **Build on:** [Gated Delta Networks](../../../efficient-attention/gated-delta-networks/index.md), [Kimi Linear](../../kimi/kimi-linear/index.md), [Kimi K3](../../kimi/kimi-k3/index.md), [DeepSeek-V4](../../deepseek/deepseek-v4/index.md), and [mHC](../../../architectures/mhc/index.md).
- **Understand the context:** [Qwen3.8-Flash-Next GPU inference path](../../../../frameworks/serving/vllm/qwen3-8-flash-next-gpu-inference-path/index.md), [Atlas A3 inference path](../../../../frameworks/serving/vllm-ascend/qwen3.8-flash-next-a3-inference-path.md), [Mixture of Experts](../../../../terms/mixture-of-experts.md), [KV Cache](../../../../terms/kv-cache.md), and [Speculative Decoding](../../../../terms/speculative-decoding.md).
- **Reproduce:** [FlashQLA](https://github.com/QwenLM/FlashQLA) is released; the full training recipe, data mixture, and infrastructure are not.
