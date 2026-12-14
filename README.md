# From 128K to 4M Tokens: How UltraLong-8B Stretches an LLM's Context

A standalone guide to *From 128K to 4M: Efficient Training of Ultra-Long Context Large Language Models* (Xu et al., Findings of ACL 2026), written for readers who know the transformer basics.

**Quick links:** [Interactive explorer](https://kennypra.github.io/ultralong-context-explained/) · [Video presentation](https://youtu.be/BOEFt1eXlOc) · [Paper](https://aclanthology.org/2026.findings-acl.640/)

> **TL;DR**
> - **What changed:** an 8B Llama model goes from a 128K to a **1M, 2M or 4M-token** context with only ~1B training tokens and ~1.25K GPU-hours, without changing the architecture.
> - **How:** stretch RoPE with **YaRN** (leave fast-rotating pairs alone, slow down the slow ones), train once at the target length on joined long documents, then briefly instruction-tune on short data.
> - **Why it matters:** the best long-context scores among open Llama-based models, with everyday skills kept at the base model's level. The catch: the 2M–4M claims rest on synthetic tests, and running a 4M-token prompt needs huge memory.

---

## Contents

1. [Background: how a transformer knows word order](#1-background-how-a-transformer-knows-word-order)
2. [The problem: why models break past their training length](#2-the-problem-why-models-break-past-their-training-length)
3. [What this paper adds](#3-what-this-paper-adds)
4. [How it works](#4-how-it-works)
5. [Try it yourself](#5-try-it-yourself)
6. [Results](#6-results)
7. [Critique and where it leads](#7-critique-and-where-it-leads)
8. [A question to think about](#8-a-question-to-think-about)
9. [What's in this repo](#9-whats-in-this-repo)
10. [References](#10-references)

---

## 1. Background: how a transformer knows word order

This paper changes only one transformer component: **the positional encoding**. Attention, feed-forward layers and the rest of the architecture stay as studied in class. We start with a quick RoPE refresher.

**Attention alone ignores order.** Attention scores token pairs with a dot product $q \cdot k$, and nothing in it says which token came first: "dog bites man" and "man bites dog" look alike. Position has to be added.

**RoPE adds it inside attention**, right after the query and key projections. Values are left untouched.

![Where RoPE sits in one attention head: the query and key are rotated by position before their dot product; the value is not rotated](figures/rope_in_attention.png)

**How the rotation works.** RoPE splits each $d$-dimensional query and key into $d/2$ **pairs** and treats each pair as a 2D arrow. At position $m$, pair $i$ is rotated by the angle $m\,\theta_i$:

```math
\begin{pmatrix} x_1' \\ x_2' \end{pmatrix}
=
\begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix}
\begin{pmatrix} x_1 \\ x_2 \end{pmatrix},
\qquad
\theta_i = b^{-2i/d}
```

*In words:* each pair turns like a clock hand, a bit more for each later position, at its own speed $\theta_i$ (set by a constant $b$, the **base**). The key property: the dot product of a query at position $m$ and a key at position $n$ depends only on $(m-n)\,\theta_i$, so attention sees **how far apart** tokens are.

![Three RoPE dimension pairs rotating at different speeds over token positions 0 to 7](figures/rope_clocks.png)

**Fast hands and slow hands.** Fast pairs (left) tell neighboring tokens apart but wrap around quickly. Slow pairs (right) barely move between neighbors and carry the "near or far?" signal. In Llama-3.1-8B (head size 128, base 500,000) the fastest pair turns once every ~6 tokens; the slowest needs ~2.5 million tokens for one turn.\*

<sub>\* Before Llama 3.1's own built-in frequency adjustment. The figure uses made-up speeds that are easy to see. Every figure in this README is drawn by a script in [`code/`](code/).</sub>

## 2. The problem: why models break past their training length

**Llama-3.1-8B-Instruct** handles up to **128K tokens** (about a 300-page book). Past that it falls apart: its RULER long-context score drops from **88.3** (inputs under 128K) to **61.3** (inputs up to 1M).

![A fast RoPE pair has seen every angle during training; a slow pair only swept a small arc, and a longer input pushes it into unseen angles](figures/rope_unseen_angles.png)

**Why:** fast pairs already went around their circle many times during training, so longer inputs show them nothing new. Slow pairs only swept a small arc, and a 1M-token input pushes them **~8× further**, into angles the attention weights were never trained on. The fix must handle the **slow** pairs without disturbing the **fast** ones the model uses to read nearby words.

**What earlier work tried:** change RoPE's speeds so long inputs land back in familiar territory, then train a bit more.

| Method | Idea | Weak spot |
|---|---|---|
| **Position Interpolation** (Chen et al., 2023) | Slow **every** pair by a factor $s$ | Also squeezes fast pairs, blurring nearby tokens |
| **NTK-aware scaling** (bloc97, 2023) | Raise the base $b$: slow pairs slowed a lot, fast pairs a little | One knob for all pairs |
| **YaRN** (Peng et al., 2023) | Per pair: keep fast, slow down slow, blend in between | Little tested at millions of tokens |

The leading open Llama-based long-context models used NTK-aware scaling and paid for it. **ProLong** (512K) needed **41B** training tokens; **Gradient** (1M) needed four training rounds. Both saw their general-skill average (MMLU, MMLU-Pro, MATH, GSM-8K, HumanEval) fall from the base model's 61.5 to about **40.8** and **37.4**.

**The gap:** no open recipe was cheap, reached millions of tokens, *and* kept everyday skills.

## 3. What this paper adds

Same 8B Llama architecture, new **training recipe**:

- **Two stages:** continued pretraining on **1B tokens** directly at 1M/2M/4M with YaRN, then ~30 minutes of instruction tuning on **short** data only.
- **Two simple choices,** each tested by removing it: a separator token between joined documents, and YaRN instead of NTK-aware scaling.
- **One step beats several:** jumping straight to the target length beats extending in stages, for the same budget.
- **Cheap:** ~**1.25K GPU-hours**, about 40× less than ProLong by the authors' count.

| | RULER, inputs up to 1M | General-skill average |
|---|---|---|
| Llama-3.1-8B-Instruct (start) | 61.3 | 61.5 |
| **UltraLong-8B-1M-Instruct** | **79.1** | **62.5** |

## 4. How it works

The method has two parts: a smarter way to stretch RoPE (**YaRN**), and a simple **two-stage training recipe** that teaches the model to use the stretched positions.

### 4.1 Stretching RoPE with YaRN

YaRN treats each pair by type: fast pairs stay as they are, slow pairs are slowed by a **scale factor** $s$, and pairs in between are blended. It decides the type by counting how many **full turns** pair $i$ made during original pretraining on sequences of length $L$ (8K for Llama 3):

```math
r_i = \frac{L\,\theta_i}{2\pi}
\qquad\qquad
\gamma_i = \text{clamp}\!\left(\frac{r_i - \alpha}{\beta - \alpha},\; 0,\; 1\right)
\qquad\qquad
\theta_i' = \gamma_i\,\theta_i + (1 - \gamma_i)\,\frac{\theta_i}{s}
```

*In words:* $r_i$ counts full turns; $\gamma_i$ is 1 for pairs that turned plenty and 0 for pairs that barely turned; the new speed $\theta_i'$ mixes "unchanged" and "slowed by $s$" by that weight. With the paper's $\alpha = 1$, $\beta = 4$:

| Pair made... | $\gamma_i$ | New speed | Llama-3.1-8B pairs |
|---|---|---|---|
| more than 4 full turns | 1 | unchanged | 29 of 64 |
| between 1 and 4 turns | between 0 and 1 | blend | 6 of 64 |
| less than 1 full turn | 0 | slowed by $s$ | 29 of 64 |

![Slowdown applied to each of Llama's 64 RoPE pairs by Position Interpolation, NTK-aware scaling and YaRN, with s = 128](figures/rope_scaling_comparison.png)

Position Interpolation (gray) slows every pair; NTK-aware (blue) touches every pair a little; **YaRN (orange) leaves the fast pairs exactly as trained.**

**Two last details.** YaRN multiplies attention scores by a temperature $t = (0.1 \ln s + 1)^2$ (~2.2 at $s = 128$) so the softmax doesn't spread too thin over millions of tokens. The paper's $s$ = 128, 256, 512 is just the target length (1M, 2M, 4M) divided by 8K.

> **Connection:** Llama 3.1 already uses this same scheme internally with $s = 8$. UltraLong turns the dial up to 128–512 and retrains.

### 4.2 Training data and the two-stage recipe

Stage 1 uses ordinary text, reweighted toward long documents, joined end to end:

```
[ document A ............ ] <s> [ document B ... ] <s> [ document C ................ ] <s> ...   (up to 4M tokens)
```

Documents are separated by a plain `<s>` token, and **no cross-document mask** is used, so every token can attend to everything before it.

![The UltraLong training pipeline: continued pretraining on long sequences, then short instruction tuning](figures/two_stage_recipe.png)

| | Stage 1: continued pretraining | Stage 2: instruction tuning |
|---|---|---|
| **Goal** | use positions out to 1M–4M | follow instructions again |
| **Data** | 1B tokens of long documents | ~100K chat, math and code examples |
| **Sequence length** | 1M, 2M or 4M tokens | under 8K tokens |
| **Learning rate** | 3 × 10⁻⁵ | 5 × 10⁻⁶ |

Stage 1 does all the long-context learning, so Stage 2 needs **no** long examples. A 4M-token sequence doesn't fit on one GPU, so each one is split across up to 16 GPUs (*context parallelism*).

### 4.3 Pseudocode for the core step

Only lines 1–6 and the temperature in line 8 differ from standard RoPE attention.

```text
Algorithm: YaRN-scaled RoPE (computed once, used in every attention layer)

Inputs: head dimension d, RoPE base b, original length L, scale factor s, α, β
Paper's settings for Llama-3.1-8B: d = 128, b = 500,000, L = 8192, s = 128, α = 1, β = 4

 1  for i = 0, 1, ..., d/2 − 1:                       # one speed per pair
 2      θ_i  ← b^(−2i/d)                              # original RoPE speed
 3      r_i  ← L · θ_i / (2π)                         # full turns during pretraining
 4      γ_i  ← clamp((r_i − α) / (β − α), 0, 1)       # 1 = keep, 0 = rescale
 5      θ'_i ← γ_i · θ_i + (1 − γ_i) · θ_i / s        # new speed
 6  t ← (0.1 · ln(s) + 1)²                            # attention temperature

Inside attention, for a query at position m and a key at position n:
 7  q̃ ← Rotate(q, m, θ′)   ;   k̃ ← Rotate(k, n, θ′)
 8  score ← t · (q̃ · k̃) / √d
 9  softmax over keys (causal mask) → weighted sum of values   # unchanged

Rotate(x, pos, θ′):  for each pair i, rotate (x_2i, x_2i+1) by angle pos · θ′_i   # Section 1
```

A runnable version with the same line numbers is in [`code/yarn_rope.py`](code/yarn_rope.py) (NumPy only). It prints three checks: the 29/6/29 split, the slowest pair pulled back to familiar angles, and attention depending only on distance.

```bash
pip install -r requirements.txt
python code/yarn_rope.py
```

> **Using this yourself:** Hugging Face `transformers` supports YaRN via a model's `rope_scaling` config, e.g. `{"rope_type": "yarn", "factor": 128, "original_max_position_embeddings": 8192, "beta_fast": 4, "beta_slow": 1}`. Without Stage 1 training, scaling alone only gets you part of the way.

## 5. Try it yourself

### [Open the RoPE Stretcher &rarr;](https://kennypra.github.io/ultralong-context-explained/)

A one-page tool (desktop or phone, nothing to install). Pick a **context length** (128K–4M) and a **method** (Plain RoPE, Position Interpolation, NTK-aware, YaRN), and watch two scores: how many of Llama's 64 pairs are pushed into unseen angles, and how much nearby-word detail survives. A clock view and a 64-pair bar chart show why, and three "predict first" questions guide you. The takeaway: **only YaRN keeps every angle familiar *and* the fast pairs untouched.**

*Offline: open [`docs/index.html`](docs/index.html) in any browser.*

## 6. Results

The paper makes three claims. Here is the evidence for each, and how strong it is.

### Claim 1: the models really use 1M–4M tokens

![RULER scores for six models at inputs up to 128K, 512K and 1M tokens](figures/results_ruler_by_length.png)

- **Needle in a Haystack** (find a hidden number in a long text): UltraLong is **100% at every length up to 4M**. But Gradient also passes and still does poorly on real tasks, so this is a minimum bar.
- **RULER** (harder synthetic tasks): base Llama falls from 88 to 61; UltraLong declines gently and is best at 512K and 1M. Under 128K, though, it is **2–4 points *worse*** than base Llama.
- **Real long documents:** UltraLong leads on LV-Eval (27–29 vs. 23–25 for the best baselines) and InfiniteBench (30–32 vs. 24–29). But scores around 30/100 mean the task is far from solved, and these benchmarks stop around 256K. **The 2M and 4M claims rest only on synthetic tests.**

### Claim 2: everyday skills are preserved

![Average general-skill score for the base model, three UltraLong models and two earlier long-context models](figures/results_general_skills.png)

The strongest result: all UltraLong models stay **within about one point of the base model**, while Gradient and ProLong lose 20+ points (ProLong scores 10.4 on HumanEval vs. 69.5 for base Llama). One caveat: Stage 2 uses a different, GPT-4o-polished fine-tuning set from base Llama's own, so part of this reflects the data, not only the recipe.

### Claim 3: each design choice matters

![Ablation results: removing the separator or using NTK-aware scaling lowers RULER at 1M; one-step extension beats two-step for both 1M and 2M models](figures/results_ablations.png)

YaRN beats NTK-aware by **+3.6** at 1M (NTK-aware is slightly better under 128K, as the RoPE Stretcher predicts). One step beats two by **+2.6**. The separator adds **+1.0**. **How strong is this?** Each variant is a single run with no error bars, so ~1-point gaps may be noise. The ablations seem to be measured before instruction tuning. And "one step wins on all benchmarks" has one exception in Table 4 (InfiniteBench, 26.8 vs. 26.3).

**Bottom line:** strong support for "much better long context, everyday skills intact, cheap"; weaker support for "works at 2M–4M."

## 7. Critique and where it leads

**What it gets right:** a simple, cheap, reproducible recipe with public weights that beats earlier open models without wrecking everyday skills, and ablations that test each choice.

| Issue | Why it matters | What you could do |
|---|---|---|
| **Short context dips** 1.7 (1M model) to 4.1 points (4M model) on RULER under 128K | You pay for context you may not use | Pick the smallest length you need; the 1M model is the best all-rounder |
| **Inference memory:** one 4M-token prompt needs ~**512 GB** of stored keys/values in Llama-3.1-8B (128 KB per token), and attention cost grows with length² | The paper never discusses it; 4M is out of reach on normal hardware | Add KV-cache compression or quantization, or use retrieval when only a few passages matter |
| **Untested choice:** no cross-document mask, but the ablation never compares masked vs. unmasked | We can't tell if full attention helps or hurts | Run that ablation (Section 8) |
| **2M–4M only checked synthetically** | "Works at 4M" mostly means "finds a hidden number at 4M" | Test on real inputs past 1M (codebases, book series, long transcripts) |
| **Reporting gaps:** instruction tuning is "~100K examples, ~30 min" in the text but "1B tokens" in the appendix; single runs | Harder to reproduce | Treat ~1-point gaps as suggestive |
| **Narrow scope:** one model (Llama 8B); no RL or safety tuning (acknowledged) | Unknown if it transfers or is safe | It's cheap enough to try on another open model |

**Open question:** for most tasks, does a 4M context beat retrieving a few relevant passages? The paper doesn't compare against retrieval.

### Since the preprint (April 2025)

The paper first appeared on arXiv in April 2025 and was published at ACL 2026. Since then:
- **The weights are public** on Hugging Face as **Nemotron-UltraLong** ([collection](https://huggingface.co/collections/nvidia/nemotron-ultralong)), so you can test the claims yourself.
- **A different route to long context:** Meta's **Llama 4 Scout** (April 2025) advertises a **10M**-token context using "iRoPE". Instead of stretching RoPE, it drops positional encoding entirely from every fourth attention layer, and limits the other layers to 8K-token chunks ([Hugging Face write-up](https://huggingface.co/blog/llama4-release)). UltraLong *rescales* positions; Scout *removes* them from some layers. Which approach scales better is an open question.

## 8. A question to think about

> During Stage 1, UltraLong joins unrelated documents and lets every token attend across document boundaries, with no mask (Section 4.2).
>
> **Predict one way this could *hurt* the model in use, and describe a quick experiment to check.**

*Hint: when the model learns to predict document B, what is it allowed to look at?*

<details>
<summary><strong>Show a possible answer</strong></summary>

**Likely failure: mixing up sources.** While predicting document B, the model can attend to unrelated document A, so training rewards treating *anything earlier* as possibly relevant. In use, with many unrelated documents in one prompt (retrieved passages, a long chat that switches topics, several contracts), it might blend facts across documents or be distracted by text it should ignore.

**Why the authors might still choose it:** the same freedom gives the model lots of practice looking far back, which is the skill being trained, and the `<s>` separator may be enough to mark boundaries. The paper only shows the *separator* helps, not that dropping the mask does.

**Experiment:** train two models identical except for the mask, then test both on multi-document QA where distractor documents hold *conflicting* facts. Measure accuracy and how often the answer comes from the wrong document.

</details>

## 9. What's in this repo

| Path | What's there |
|---|---|
| `README.md` | This guide; read top to bottom |
| `code/yarn_rope.py` | Runnable, commented YaRN RoPE attention (matches Section 4.3) |
| `code/make_*_figure*.py` | Scripts that draw every figure in `figures/` |
| `requirements.txt` | NumPy and Matplotlib |
| `docs/index.html` | The interactive RoPE Stretcher (GitHub Pages) |
| `figures/` | Diagrams and charts used in this README |

## 10. References

**The paper**

Chejian Xu, Wei Ping, Peng Xu, Zihan Liu, Boxin Wang, Mohammad Shoeybi, Bo Li, and Bryan Catanzaro. 2026. **From 128K to 4M: Efficient Training of Ultra-Long Context Large Language Models.** In *Findings of the Association for Computational Linguistics: ACL 2026*, pages 13122–13133. [ACL Anthology](https://aclanthology.org/2026.findings-acl.640/) · Preprint: [arXiv:2504.06214](https://arxiv.org/abs/2504.06214) (April 2025) · [Project page](https://research.nvidia.com/labs/adlr/ultralong)

**Further reading**

- **Peng, Quesnelle, Fan, and Shippole (2023). *YaRN: Efficient Context Window Extension of Large Language Models.*** [arXiv:2309.00071](https://arxiv.org/abs/2309.00071). *Why it's useful:* the original YaRN paper, which derives the per-pair ramp and the attention temperature used in Section 4.
- **Su et al. (2024). *RoFormer: Enhanced Transformer with Rotary Position Embedding.*** [arXiv:2104.09864](https://arxiv.org/abs/2104.09864). *Why it's useful:* the original RoPE paper, with the proof that rotated dot products depend only on relative position.
- **EleutherAI (2021). *Rotary Embeddings: A Relative Revolution.*** [Blog post](https://blog.eleuther.ai/rotary-embeddings/). *Why it's useful:* an intuitive, visual walkthrough of RoPE with code; a good bridge between class notes and Section 1.
- **Hsieh et al. (2024). *RULER: What's the Real Context Size of Your Long-Context Language Models?*** [arXiv:2404.06654](https://arxiv.org/abs/2404.06654). *Why it's useful:* explains why "find the needle" tests overstate long-context ability, which matters for reading Section 6.

---

**Video presentation:** [Watch on YouTube](https://youtu.be/BOEFt1eXlOc) (about 15 minutes)
