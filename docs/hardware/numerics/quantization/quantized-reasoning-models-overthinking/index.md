---
title: "Quantized Reasoning Models Think They Need to Think Longer, but They Do Not"
summary: "Aggressive post-training quantization amplifies overthinking in reasoning models by making hesitation and branching tokens more likely at high-entropy decoding positions, and a training-free logit penalty on 50 such markers shortens chains of thought while preserving or improving accuracy."
layout: default
confidence: high
sources:
  - raw/hardware/numerics/quantization/quantized-reasoning-models-overthinking--arxiv-2606.00206v1.pdf
  - derived/pdf-markdown/hardware/numerics/quantization/quantized-reasoning-models-overthinking/quantized-reasoning-models-overthinking.md
updated: 2026-12-17
---

# Quantized Reasoning Models Think They Need to Think Longer, but They Do Not

**Paper:** Quantized Reasoning Models Think They Need to Think Longer, but They Do Not
**Authors:** Sanae Lotfi (FAIR at Meta), Polina Kirichenko (FAIR at Meta), Steven Li (Meta AI), Zechun Liu (Meta AI)
**arXiv:** [2606.00206v1 (2 June 2026)](https://arxiv.org/abs/2606.00206) · Blog: [sanaelotfi.github.io/blog/quantized-reasoning-models](https://sanaelotfi.github.io/blog/quantized-reasoning-models/)

**Related pages:** [Quantization hub](../index.md) · [FlatQuant](../flatquant/index.md) · [GPTQ](../gptq/index.md) · [QuaRot](../quarot/index.md) · [Post-Training Quantization](../../../../terms/post-training-quantization.md) · [Overthinking](../../../../terms/overthinking.md)

## TL;DR

**What:** Aggressive [post-training quantization](../../../../terms/post-training-quantization.md) (PTQ) hurts reasoning models partly by causing [overthinking](../../../../terms/overthinking.md): in up to 52% of quantized failures, the model reaches the correct answer in an intermediate step but keeps branching and never commits to a final answer.
**How:** The paper measures token-level KL divergence between full-precision and 3-bit output distributions, finds that quantization noise most affects hesitation tokens such as “Wait” and “But” at high-entropy positions, and applies a training-free logit penalty to 50 curated overthinking markers during decoding.
**The number:** The penalty cuts chain-of-thought (CoT) length by 12–23% on average while preserving or improving accuracy across 5 models (1.5B–32B), 3 quantization methods, and 5 benchmarks, and reduces overthinking errors by up to 58%.

## The Big Picture

![Quantized reasoning models overthink: a model reaches 255, then keeps saying Wait and never terminates; penalizing overthinking markers restores a short answer and improves accuracy versus length.](assets/overview.jpg)

*Source: [paper, Figure 1](https://arxiv.org/abs/2606.00206). ① A quantized reasoning model solves the 8-digit base-2 question to an intermediate correct answer of 255, then samples “Wait” and opens new reasoning branches instead of terminating. ② The intervention subtracts a fixed logit penalty from a curated set of overthinking markers at every decoding step. ③ On Qwen-1.5B 3-bit AWQ MATH-500, the penalty raises accuracy from 47.0% to 61.2% and cuts response length from 23.4K to 12.9K tokens.*

The central claim is that **quantization frequently breaks commitment rather than computation**: the correct reasoning is already present, but quantization noise makes path-forking tokens more likely and the model talks past its own answer.

## Why This Exists

Take the MATH-500 prompt: *“What’s the largest eight-digit base 2 integer? Express your answer in base 10.”* In BF16, DeepSeek-R1-Distill-Qwen-1.5B writes a short chain of thought: the largest 8-digit binary number is `11111111₂`, which is `128 + 64 + 32 + 16 + 8 + 4 + 2 + 1 = 255`, and stops. The trace is about 1,124 tokens.

After 3-bit AWQ quantization, the same model also reaches `255` — but then it keeps going: *“Wait, but maybe ‘eight-digit’ means something else? … Wait, maybe it means eight digits in base 10 restricted to 0s and 1s? … Wait, what if the phrasing is tricky?”* The trace runs to about 5,494 tokens and never emits a clean final answer.

![The quantized model reaches 255, then emits consecutive path-forking and overthinking text and never terminates.](assets/overthinking-trace-example.jpg)

*Source: [paper, Figure 6](https://arxiv.org/abs/2606.00206). A representative MATH-500 trace: the 3-bit quantized model reaches the correct intermediate value, then repeated “Wait…” branches displace it.*

The natural assumption is that quantization eroded the model’s capability. This paper shows a different failure mode: **the model already found the answer and then fails to stop thinking**. That distinction matters because it suggests an inference-time fix can recover accuracy without changing the quantized weights.

## The Landscape

```mermaid
flowchart TD
    subgraph PTQ["PTQ methods studied"]
        GPTQ["GPTQ<br/>second-order weight-only"]
        AWQ["AWQ<br/>activation-aware weight-only"]
        FQ["FlatQuant<br/>W4A4KV4 / W8A8KV8"]
    end

    subgraph OT["Reasoning-efficiency context"]
        O1["Overthinking studies<br/>Chen et al. 2024; Pipis et al. 2025"]
        O2["Training or sample-time mitigation<br/>self-braking, early exit, shortest chain"]
        O3["Quantized-reasoning studies<br/>accuracy drop + longer CoT"]
    end

    DIAG["This paper: token-level KL diagnosis<br/>quantization noise amplifies high-entropy branching tokens"]
    PEN["Training-free logit penalty on 50 overthinking markers"]
    FRONT["Better accuracy–reasoning-cost Pareto frontier"]

    GPTQ --> DIAG
    AWQ --> DIAG
    FQ --> DIAG
    O1 --> DIAG
    O3 --> DIAG
    O2 -. "training-free alternative" .-> PEN
    DIAG --> PEN
    PEN --> FRONT
```

*Editable source: [landscape.mmd](assets/landscape.mmd). The diagram places the paper between two lineages: PTQ methods that compress reasoning models and efficient-reasoning work that already identified overthinking. Prior mitigations mostly require training, early-exit machinery, or multiple samples; this paper diagnoses the quantization-specific token mechanism and tests a training-free decoding penalty.*

## The Core Idea

Quantization does not usually destroy the reasoning content; it changes which token gets sampled at moments of uncertainty. Full-precision models are least confident at high-entropy positions, and those are exactly the positions where quantization noise moves the output distribution most. If the nearby alternatives at such a position include branching words like “Wait” or “But,” the quantized model takes the fork, abandons a correct intermediate answer, and talks longer while getting worse. **Penalize those branching tokens at decode time, and the model commits to the answer it already had.**

## Symbol Map

Subscripts index the decoding step `t` and the vocabulary item `v`; `p` is the full-precision reference distribution, `q` is the quantized model, and a prime marks the logits after the penalty. `WbAcKVd` is the paper’s shorthand for precision settings (for example, W4A4KV4 means 4-bit weights, activations, and KV cache).

| Symbol                           | Human name                    | Shape / scope                      | Plain meaning                                                                           |
| -------------------------------- | ----------------------------- | ---------------------------------- | --------------------------------------------------------------------------------------- |
| $p_t(v)$                         | full-precision distribution   | per decoding step, over vocabulary | BF16 next-token probabilities used as the reference                                     |
| $q_t(v)$                         | quantized distribution        | per decoding step, over vocabulary | Quantized-model next-token probabilities under the same prefix                          |
| $D_{\mathrm{KL}}(p_t \Vert q_t)$ | token-level KL divergence     | per decoding position              | How far quantization moves the output distribution from BF16                            |
| $H_t$                            | next-token entropy            | per decoding position              | How uncertain the BF16 model is at step `t`                                             |
| $z_t(v)$, $z'_t(v)$              | original and penalized logits | per decoding step, over vocabulary | Logits before and after the intervention                                                |
| $\mathcal{S}$                    | overthinking marker set       | 50 token IDs                       | Curated hesitation and branching tokens such as “Wait” and “But”                        |
| $\lambda$                        | penalty strength              | scalar, $\lambda > 0$              | Fixed logit amount subtracted from tokens in $\mathcal{S}$                              |
| $\rho$                           | Spearman correlation          | dataset-level                      | Rank correlation reported for accuracy vs. length and KL vs. entropy                    |
| `WbAcKVd`                        | precision shorthand           | model-level setting                | `b`-bit weights, `c`-bit activations, `d`-bit [KV cache](../../../../terms/kv-cache.md) |

## Deep Dive

### Quantization trades accuracy for longer chains of thought

**What it does:** Quantifies how accuracy and CoT length move together as precision drops from BF16 to 8-bit, 4-bit, and 3-bit PTQ.

**Why it matters:** It establishes that aggressive quantization is not only a capability loss; it is also a **reasoning-efficiency loss** that makes the model generate more tokens for worse answers.

**How it works:** The paper evaluates five reasoning models (DeepSeek-R1-Distill-Qwen 1.5B, 7B, 14B; DeepSeek-R1-Distill-Llama 8B; QwQ-32B) under GPTQ and AWQ weight-only quantization at 3 and 4 bits, plus FlatQuant at W4A4KV4 and W8A8KV8. On Qwen-1.5B, MATH-500 accuracy falls from 85.6% (BF16, 5.2K tokens) to 47.0% (AWQ 3-bit, 23.4K tokens), a 4.5× length increase. GPTQ 3-bit is more robust (71.6%, 6.8K tokens) but still produces 32% longer traces than BF16; FlatQuant W4A4KV4 lands between them (66.4%, 8.0K tokens). Across all 28 model–quantization pairs, the Spearman correlation between accuracy degradation and CoT length increase is ρ = −0.73.

![Accuracy across MATH-500, GPQA-Diamond, and LiveCodeBench drops as quantization becomes more aggressive.](assets/accuracy-drops-under-ptq.jpg)

*Source: [paper, Figure 2(a)](https://arxiv.org/abs/2606.00206). On DeepSeek-R1-Distill-Qwen-1.5B, 3-bit AWQ drops MATH-500 accuracy from 85.6% to 47.0%, while milder FlatQuant W8A8KV8 and 4-bit weight-only settings stay much closer to BF16.*

![CoT length grows as precision drops, especially under 3-bit AWQ.](assets/cot-length-increases-under-ptq.jpg)

*Source: [paper, Figure 2(b)](https://arxiv.org/abs/2606.00206). The same Qwen-1.5B evaluation shows MATH-500 CoT rising from 5.2K to 23.4K tokens under 3-bit AWQ.*

**The intuition:** If the longer trace were useful deliberation, accuracy would improve; instead, longer traces correlate with *worse* accuracy, so much of the extra text is unproductive branching.

**A concrete example:** On the eight-digit base-2 question, BF16 spends about 1.1K tokens and answers 255; AWQ 3-bit spends about 5.5K tokens and never commits.

**Remember:** **Aggressive PTQ lowers accuracy while increasing CoT length**; the extra tokens are not free thinking.

### Overthinking errors dominate the failure budget

**What it does:** Categorizes each incorrect generation into overthinking, logical error, arithmetic error, or formatting/hallucination/other.

**Why it matters:** If quantization mainly destroyed arithmetic or logic, a decoding-time penalty would not help; the error breakdown shows how much of the damage is failure to commit.

**How it works:** The authors manually label a subset of MATH-500 failures, then use GPT-5 as a judge after tuning the prompt to achieve over 95% agreement with human labels. “Overthinking” means the correct solution appears somewhere in the CoT but is not the final answer; instead, the model opens new paths, questions its assumptions, or reverses a correct conclusion. On MATH-500 with Qwen-1.5B, BF16 makes 72 errors, 19 of them overthinking (26%). Under AWQ 3-bit, total errors rise to 265 and overthinking errors rise from 19 to 139 — a 7.3× absolute increase and 52% of all failures. GPTQ 3-bit doubles overthinking errors (19 → 39), and FlatQuant W4A4KV4 more than triples them (19 → 64).

![AWQ 3-bit error categories on MATH-500: overthinking is the largest category, and penalizing overthinking markers reduces it substantially.](assets/awq3-error-types-penalty.jpg)

*Source: [paper, Figure 3(b)](https://arxiv.org/abs/2606.00206). Under 3-bit AWQ, overthinking errors fall from 139 to 58 with the penalty, total errors fall from 265 to 194, and MATH-500 accuracy improves by up to 14.2 points.*

**The intuition:** The model did not forget how to reach 255; it failed to stop adding branches after reaching it.

**A concrete example:** In the base-2 trace, the overthinking label is applied because `255` appears in the intermediate reasoning, then the quantized model continues with “Wait…” branches and never returns a clean final answer.

**Remember:** **Overthinking is the dominant quantized failure mode**, and quantization amplifies an error type that already exists in BF16.

### Where quantized and full-precision distributions diverge

**What it does:** Measures token-level KL divergence between BF16 and AWQ 3-bit output distributions under identical generation prefixes.

**Why it matters:** Aggregate accuracy tells you *that* the model diverges; token-level KL tells you *which tokens* and *which positions* drive the divergence.

**How it works:** At each decoding position `t`, the paper computes $D_{\mathrm{KL}}(p_t \Vert q_t)$ between the BF16 and quantized next-token distributions, associates that value with the token the quantized model sampled, and averages over all positions where each token appeared (filtering to tokens seen at least 50 times on MATH-500). The highest-average-KL tokens are hesitation and branching words such as “Wait,” “But,” “Alternatively,” “if,” “maybe,” “verify,” and “think.” The lowest-KL tokens are mathematical and formatting tokens that carry the computational content. The ratio of high-KL to low-KL token density flips from 0.57 in BF16 to 1.15 under AWQ 3-bit, so quantized traces contain more hesitation per unit of mathematical work.

![Highest-KL tokens between BF16 and AWQ 3-bit are hesitation and branching words.](assets/highest-kl-tokens.jpg)

*Source: [paper, Figure 4(a)](https://arxiv.org/abs/2606.00206). The 20 tokens with the highest average KL divergence are dominated by “Wait,” “But,” “Alternatively,” and similar branching markers; the lowest-KL list is mathematics and formatting tokens.*

**The intuition:** Quantization noise is not spread uniformly over the vocabulary; it is concentrated on **path-forking tokens** that change the shape of the reasoning trace.

**A concrete example:** In the quantized base-2 trace, the sentence around the correct value `255` uses math tokens whose distributions barely moved, but “Wait” is a high-KL token whose probability did move enough to change the sampled continuation.

**Remember:** **Quantization mainly shifts hesitation and branching tokens, not the arithmetic content tokens.**

### High-entropy positions turn quantization noise into branching

**What it does:** Explains *why* the high-KL tokens appear where they do, using next-token entropy and logit margin.

**Why it matters:** The correlation between KL and entropy turns the token list from a descriptive finding into a mechanism: quantization noise matters most where the model is already uncertain.

**How it works:** The paper connects the findings to the logit-margin argument from Yayla and Kumar (2026): when the gap between the top-1 and top-2 logits is small, a weight perturbation is more likely to flip the argmax. In the autoregressive setting, position-level KL divergence correlates strongly with BF16 next-token entropy, with Spearman ρ = 0.92. Overthinking markers are 2–4× more likely to appear among the top-20 next-token predictions at high-entropy positions than at low-entropy positions; for Qwen-1.5B BF16 the average top-20 count is 1.08 at high entropy versus 0.34 at low entropy, and the gap persists for AWQ 3-bit (1.11 vs. 0.36) and GPTQ 3-bit (0.96 vs. 0.37). A high-entropy position is therefore both where quantization perturbs the distribution most and where a branching marker is most likely to be nearby.

![KL divergence correlates strongly with next-token entropy.](assets/kl-vs-entropy.jpg)

*Source: [paper, Figure 4(c)](https://arxiv.org/abs/2606.00206). Position-level KL between BF16 and AWQ 3-bit output distributions versus BF16 next-token entropy on MATH-500; Spearman ρ = 0.92.*

![Thinking tokens appear in the top-20 predictions far more often at high-entropy positions.](assets/thinking-tokens-high-entropy.jpg)

*Source: [paper, Figure 7](https://arxiv.org/abs/2606.00206). Average number of 50-marker thinking tokens in the top-20 next-token probabilities at high- versus low-entropy positions (threshold `τ` set to the 80th percentile of each model’s entropy distribution).*

**The intuition:** At an uncertain step, a small quantization perturbation can flip the sampled token; if the runner-up is “Wait,” the trace forks instead of finishing.

**A concrete example:** After reaching `255`, the model is at a high-entropy position where “Wait” and the correct continuation are both plausible; quantization noise shifts the decision toward “Wait,” which opens the branch shown in Figure 6.

**Remember:** **Quantization amplifies branching at high-entropy positions**, where the model is already uncertain and the marker tokens are nearby.

### The fix: subtract a fixed penalty from overthinking logits

**What it does:** Applies a training-free decoding intervention that lowers the logits of a curated 50-token set of overthinking markers.

**Why it matters:** The diagnosis predicts that suppressing branching tokens at uncertain positions should shorten traces without retraining the model or changing the quantized weights.

**How it works:** The paper curates a set $\mathcal{S}$ of 50 tokens that express hesitation, self-doubt, or redirection (for example, “Wait,” “But,” “Alternatively,” “perhaps,” “maybe,” “however,” “reconsider,” “backtrack,” “wrong”). At each decoding step it computes

$$
z_t'(v) = \begin{cases}
z_t(v) - \lambda & \text{if } v \in \mathcal{S}, \\
z_t(v) & \text{otherwise.}
\end{cases}
$$

The penalty adds no forward pass and has a single hyperparameter $\lambda$; the paper sweeps $\lambda \in \{0.5, 0.7, 1.0, 1.5, 2.0, 2.6, 3.0, 4.0\}$ (and a symmetric negative sweep). The main ablation compares four 50-token lists on Qwen-1.5B: overthinking markers, the highest-KL tokens, the lowest-KL tokens, and random tokens. Penalizing overthinking markers reduces CoT length by 12–23% across all $\lambda$ values while maintaining or slightly improving accuracy; random tokens have negligible effect; high-KL tokens reduce length at low $\lambda$ but hurt accuracy at higher values because the list includes helpful connectives such as “So”; low-KL tokens are catastrophic, increasing CoT by up to 41% and dropping accuracy by up to 9.5%. Boosting the markers with negative $\lambda$ increases CoT by up to 445% and drops accuracy by up to 34%, confirming the direction of the effect.

![Token-list Pareto frontier: overthinking markers yield shorter CoT and better accuracy, while low-KL tokens move into the worse-both region.](assets/token-list-pareto.jpg)

*Source: [paper, Figure 5(c)](https://arxiv.org/abs/2606.00206). Average change in accuracy and CoT length on Qwen-1.5B across six quantization configurations and five benchmarks. Blue circles are overthinking markers, orange squares high-KL tokens, grey triangles random tokens, green diamonds low-KL tokens; the black star is the no-penalty baseline. Marker labels show penalty strength $\lambda$.*

**The intuition:** The intervention does not teach the model to reason better; it removes the specific tokens that were derailing reasoning at the moments when quantization noise made them likely.

**A concrete example:** On the base-2 trace, subtracting $\lambda$ from “Wait” and “But” lowers their logits at the high-entropy post-`255` position; the correct continuation remains competitive, so the model emits the final answer instead of the repeated branch.

**Remember:** **A single logit penalty on 50 overthinking markers is enough to shorten CoT while preserving or improving accuracy**, and the ablation shows the effect is specific to the curated markers rather than arbitrary token suppression.

### The penalty transfers across models, methods, and benchmarks

**What it does:** Tests the penalty on all five models and the most aggressive quantization settings, and repeats the error analysis on GSM8K.

**Why it matters:** A decoding trick that only works for one 1.5B model would be a curiosity; consistency across scales and quantization families makes it a practical inference-time add-on.

**How it works:** With the best $\lambda$ per configuration, the penalty reduces average CoT length by 4.1–28.0% across the reported model–quantization configurations, with the largest reductions on the most aggressive settings. On Qwen-1.5B, AWQ 3-bit improves from 29.0% / 28.0K to 35.2% / 21.6K (ΔAcc +6.2 ± 1.7, ΔLen −28.0% ± 7.5); GPTQ 3-bit moves from 37.8% / 15.0K to 39.7% / 11.8K; FlatQuant W4A4KV4 moves from 38.2% / 15.0K to 40.5% / 13.3K. The penalty also reduces CoT length for BF16 models by 5.6–10.0% depending on the model, showing that quantization amplifies an existing tendency rather than creating a brand-new one. On GSM8K, overthinking errors drop from 344 to 237 across the three extreme quantization configurations (31%), and on AWQ 3-bit from 197 to 128 (35%) while accuracy improves by 6.1%. Larger models (Qwen-14B, QwQ-32B) show smaller absolute reductions, while Qwen-1.5B and 3-bit settings show the largest gains.

**The intuition:** If the penalty targets the branch-forcing tokens rather than the task-specific answer, it should help wherever quantization raises the probability of those tokens.

**A concrete example:** The same intervention that fixes the Qwen-1.5B base-2 trace also cuts average CoT length for Qwen-14B and QwQ-32B, though by a smaller amount because their longer traces start from a stronger reasoning baseline.

**Remember:** **The benefit is largest where overthinking is worst** — small models and aggressive 3-bit or W4A4KV4 settings — and it persists as a smaller efficiency gain even in BF16.

## Putting It Together

This trace follows one concrete request — the MATH-500 eight-digit base-2 question — through the quantized model and the penalty. It is reconstructed from Figure 6, Figure 1, and Equation (1); the paper does not report the exact per-token logits for this prompt.

| Step | Actor                         | Input state                                   | Action                                                                                                           | Output state                                                                                        |
| ---: | ----------------------------- | --------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
|    1 | Qwen-1.5B AWQ 3-bit           | Prompt: “largest eight-digit base 2 integer”  | Generates a CoT that reaches `11111111₂ = 255`                                                                   | Correct intermediate answer present; trace has not terminated                                       |
|    2 | Diagnostic analysis           | Same generation prefix for BF16 and AWQ 3-bit | Computes $D_{\mathrm{KL}}(p_t \Vert q_t)$ and $H_t$ at the next position                                         | High-entropy position with large KL; “Wait”/“But” are high-KL markers present in the top-20         |
|    3 | Quantized model, no penalty   | High-entropy distribution over the next token | Samples a marker such as “Wait” because quantization noise shifted its logit upward relative to the continuation | Model opens a new branch: “maybe ‘eight-digit’ means something else?”                               |
|    4 | Quantized model, no penalty   | New branch state                              | Repeats hesitation and path-forking tokens                                                                       | About 5.5K-token trace; overthinking error, no clean final answer                                   |
|    5 | Quantized model, with penalty | Same high-entropy position                    | Subtracts $\lambda$ from all tokens in $\mathcal{S}$ ($\mathcal{S}$ includes “Wait”, “But”, “Alternatively”, …)  | Marker logits drop; the continuation toward the final answer is sampled                             |
|    6 | Quantized model, with penalty | Post-`255` state                              | Continues without opening a spurious branch                                                                      | Shorter trace (paper reports 12.9K vs. 23.4K tokens on MATH-500 average) and a correct final answer |

**Takeaway:** the quantized model and the penalized quantized model have the same weights and the same reasoning capability; the difference is whether the high-entropy step after `255` is allowed to sample a branch-forcing marker.

## What This Buys You

### The headline claim

**Aggressive PTQ increases overthinking errors, and a training-free logit penalty on 50 overthinking markers recovers a better accuracy–reasoning-cost Pareto frontier.**

### How we know: the Qwen-1.5B average result

| Configuration     | Base accuracy / CoT |  With penalty |  ΔAccuracy |  ΔCoT length |
| ----------------- | ------------------: | ------------: | ---------: | -----------: |
| BF16              |       48.5% / 11.2K | 50.7% / 10.1K | +2.1 ± 1.6 |  −9.2% ± 5.7 |
| GPTQ 3-bit        |       37.8% / 15.0K | 39.7% / 11.8K | +1.9 ± 1.1 | −22.6% ± 6.2 |
| AWQ 3-bit         |       29.0% / 28.0K | 35.2% / 21.6K | +6.2 ± 1.7 | −28.0% ± 7.5 |
| FlatQuant W4A4KV4 |       38.2% / 15.0K | 40.5% / 13.3K | +2.3 ± 1.3 | −17.6% ± 4.9 |

Averages over five benchmarks (AIME-120, MATH-500, GSM8K, GPQA-Diamond, LiveCodeBench) with the best $\lambda$ per configuration; `±` is the standard deviation across $\lambda$ values. Source: [paper, Table 1 and Tables 3–7](https://arxiv.org/abs/2606.00206).

### The mechanism behind the numbers

The accuracy gains and length reductions are not separate effects. Under AWQ 3-bit, overthinking errors fall from **139 to 58** (−58%) and total errors fall from 265 to 194, so much of the accuracy recovery comes directly from converting “abandoned correct intermediate answer” failures back into correct final answers. On FlatQuant W4A4KV4, overthinking errors drop from 64 to 34 (−47%) and total errors from 168 to 143. On GSM8K, overthinking errors drop 31% across the three extreme settings. The penalty shortens the trace by removing the branch-forcing tokens at the high-entropy positions identified by the KL analysis.

> **Important:** “Overthinking accounts for 52% of errors” is a **failure-share** statistic, not a 52-point accuracy drop. The corresponding accuracy changes come from the configuration tables, and the overthinking counts come from the GPT-5-judge error categorization.

### ⚠️ How to read these numbers

- **12–23% vs. 4.1–28.0%:** the 12–23% figure is the average CoT reduction across all $\lambda$ values on Qwen-1.5B across configurations and benchmarks; 4.1–28.0% is the range of per-configuration averages at each configuration’s best $\lambda$ across all five models. Both are reported in the paper but answer different questions.
- **± is across $\lambda$, not across random seeds or benchmarks.** The tables report the standard deviation with respect to the penalty-strength sweep.
- **Results use sampled decoding** (`T = 0.6`, top-p = 0.95), so the exact tokens are stochastic; the paper does not claim that a fixed penalty is optimal for greedy decoding or other temperatures.
- **Accuracy is “preserved or improved on average,” not for every cell.** Some configurations show small negative average accuracy changes even while CoT shrinks; check the per-model tables before assuming a free gain.
- **The error categories use an LLM judge** (GPT-5) tuned to over 95% agreement with a manually annotated subset; the counts are model- and prompt-dependent.

## Where It Breaks

| Failure mode                                        | When it happens                                                                                                                                                             | Impact                                                                                                             |
| --------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| Fixed penalty is miscalibrated for local difficulty | $\lambda$ is constant at every decoding step; the paper notes entropy-adaptive $\lambda$ as future work                                                                     | Too-weak $\lambda$ leaves overthinking intact; too-strong $\lambda$ may suppress useful revision and hurt accuracy |
| Marker list depends on English tokenization         | The 50 markers are manually curated English tokens, and leading-space variants are separate token IDs                                                                       | A token lacking the exact spacing/encoding is not penalized; another language or tokenizer may need a new list     |
| Domain transfer is untested                         | Evaluation covers math, coding, and science QA benchmarks only                                                                                                              | Planning, agentic, or open-ended reasoning may have different marker vocabularies and branch patterns              |
| Larger models see smaller gains                     | Qwen-14B and QwQ-32B have shorter, stronger baselines                                                                                                                       | The overhead reduction shrinks; the penalty may be less worth the tuning effort                                    |
| Mild quantization has little problem to solve       | W8A8KV8 and 4-bit weight-only settings are already close to BF16                                                                                                            | Little length savings and no accuracy gain to recover                                                              |
| Some configurations lose slight accuracy            | Per-model tables contain small negative ΔAcc cells, and high-KL token lists degrade accuracy at large $\lambda$                                                             | Do not assume the penalty is universally accuracy-improving without per-model validation                           |
| Causal story is partial                             | The entropy–KL correlation (ρ = 0.92) is observational, and the authors state their argument gives intuition for one failure mode rather than a complete causal explanation | Other PTQ degradations may not be fixed by marker suppression                                                      |
| Reproducibility gap                                 | The paper links a blog post but no public code repository was found; token lists are in Appendix C                                                                          | Replication requires re-implementing the GPTQ/AWQ/FlatQuant recipes, judge prompt, and sweep                       |

> **Inference:** The most likely practical integration is not a universal “make quantized models faster” switch but a **reasoning-model serving policy**: use it for aggressive PTQ deployments where overthinking errors are visible, and tune $\lambda$ for the target model and decoding settings.

## One Thing to Remember

**Quantized reasoning models often fail because they cannot stop thinking, not because they cannot think.** A single training-free logit penalty on the 50 tokens that open new reasoning branches — applied at the high-entropy positions where quantization noise matters most — shortens the trace by 12–23% on average and recovers a better accuracy-versus-reasoning-cost Pareto frontier.

## Go Deeper

- **Read:** [arXiv:2606.00206v1](https://arxiv.org/abs/2606.00206) · [Blog post](https://sanaelotfi.github.io/blog/quantized-reasoning-models/)
- **Build on:** [GPTQ](../gptq/index.md) · [FlatQuant](../flatquant/index.md) · [QuaRot](../quarot/index.md) · [Quantization hub](../index.md)
- **Understand the context:** [Post-Training Quantization](../../../../terms/post-training-quantization.md) · [Overthinking](../../../../terms/overthinking.md) · [KV Cache](../../../../terms/kv-cache.md)
- **Reproduce:** No public code link is included in the paper; the 50-marker list is in Appendix C (Table 8), the GPTQ/AWQ/FlatQuant calibration setup is in Appendix A, and decoding uses `T = 0.6`, top-p = 0.95.
