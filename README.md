# From 128K to 4M Tokens: How UltraLong-8B Stretches an LLM's Context

Learn how UltraLong-8B extends LLM context from 128K to 4M tokens, with an interactive RoPE/YaRN explorer.

**Quick links:** [Interactive explorer](#) *(coming soon)* · [Video presentation](#) *(coming soon)* · [Paper](https://aclanthology.org/2026.findings-acl.640/)

> **Planned (TL;DR):** 3 bullets a reader can take away in 30 seconds: what changed, how it works, why it matters.

---

## Contents

1. [Background: how a transformer knows word order](#1-background-how-a-transformer-knows-word-order)
2. [The problem: why models break past their training length](#2-the-problem-why-models-break-past-their-training-length)
3. [What this paper adds](#3-what-this-paper-adds)
4. [How it works](#4-how-it-works)
5. [Try it yourself](#5-try-it-yourself)
6. [Results](#6-results)
7. [Critique and open questions](#7-critique-and-open-questions)
8. [A question to think about](#8-a-question-to-think-about)
9. [What's in this repo](#9-whats-in-this-repo)
10. [References](#10-references)

---

## 1. Background: how a transformer knows word order

> **Planned:** A short refresher, not a full lesson. Self-attention on its own ignores word order, so position has to be added. RoPE (covered briefly in class) adds it by rotating the query and key vectors, so attention scores depend on the distance between tokens. One diagram: a pair of dimensions rotating, fast and slow frequencies.

## 2. The problem: why models break past their training length

> **Planned:** Llama-3.1-8B is trained up to 128K tokens. Beyond that, RoPE's slow-rotating dimensions reach angles the model never saw, and quality falls off. Then a quick tour of earlier fixes: Position Interpolation, NTK-aware scaling, and the long-context models ProLong and Gradient, with what each cost (training tokens, lost general ability).

## 3. What this paper adds

> **Planned:** The contribution in 3–4 bullets: a cheap two-stage recipe (about 1B training tokens and 1.25K GPU-hours) that reaches 1M, 2M and 4M tokens while keeping short-context skills.

## 4. How it works

### 4.1 Stretching RoPE with YaRN

> **Planned:** Plain-language explanation first, then the key equations, each with a one-line "what this means." Fast dimensions are left alone, slow ones are compressed by a scale factor *s*, and a ramp blends the two. Comparison with NTK-aware scaling.

### 4.2 Preparing the training data

> **Planned:** Long documents are upsampled, then joined with a separator token; attention is allowed across documents.

### 4.3 The two-stage recipe

> **Planned:** Diagram of Stage 1 (continued pretraining at the target length) and Stage 2 (short instruction tuning). Key settings in one small table.

### 4.4 Pseudocode for the core step

> **Planned:** About 15 lines of pseudocode for computing YaRN-scaled frequencies, matching the runnable file in `code/`.

## 5. Try it yourself

> **Planned:** Link to the interactive explorer on GitHub Pages, with 2–3 guided things to try and what to notice.

## 6. Results

> **Planned:** 3–4 charts built from the paper's tables, each with a one-line takeaway: long-context benchmarks, standard benchmarks, and the two ablations (separator and YaRN vs NTK; one-step vs multi-step).

## 7. Critique and open questions

> **Planned:** Short-context tradeoff, untested design choices, how far the 4M claim really goes, inference memory cost, and limits the authors acknowledge.

## 8. A question to think about

> **Planned:** One reasoning question (not recall), with the answer in a collapsible section so readers can think first.

## 9. What's in this repo

| Path | What's there |
|---|---|
| `README.md` | This guide; read top to bottom |
| `code/` | Documented Python for the core YaRN step *(coming soon)* |
| `docs/` | The interactive explorer, served by GitHub Pages *(coming soon)* |
| `figures/` | Diagrams and charts used in this README *(coming soon)* |

## 10. References

> **Planned:** Full citation of the paper, plus 1–2 extra references, each with one sentence on why it's useful.

---

**Video presentation:** *(link coming soon)*
