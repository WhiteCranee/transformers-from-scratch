![Lesson 2 Cover](../assets/covers/lesson2_cover.png)

# Lesson 2: Pretraining From Scratch — How Next-Token Training Works

*Running 1,600 training steps from random weights on an English-only dataset (~1.4 GB memory) and measuring held-out loss and outputs.*

## 0. Visual Guide to Training Acronyms (Lessons 2–4)

Before looking at any curves, here is what **Cross-Entropy Loss**, **BPB** (Bits-Per-Byte), **PPL** (Perplexity), **Gradient / AdamW**, **Catastrophic Forgetting**, **Replay + KL Anchor**, and **SFT `−100` Mask** mean visually:

![Figure 6: Visual plain-English guide to training acronyms](../assets/figures/figure6_training_acronyms.png)

*Figure 6: Visual plain-English guide to all training and post-training acronyms used across Lessons 2, 3, and 4 (`src/render_visual_acronyms.py`).*

## 1. How Pretraining Runs Step by Step

At every training step, the loop runs four operations:

1. Take a batch of text sequences (`16` sequences of `256` tokens).
2. Run the forward pass to predict the next token at every position.
3. Compute cross-entropy loss (higher penalty when the model assigns low probability to the actual next token).
4. Run backpropagation and an AdamW optimizer step with cosine learning-rate decay to update all `15,733,632` weights.

## 2. Measured Results: Step 0 → Step 1,600 (English-Only Corpus)

We trained on 22,000 English stories filtered to exclude STEM terms:

- **Held-out English Perplexity:** `4484 → 7.5` (`BPB 3.0541 → 0.732`).
- **Weight displacement (Step 0 → Stage 1):** Embeddings moved `386%`; Layers 0–5 averaged `116%`.

**Prompt:** `"Once upon a time, a little girl named Lily found a"`

- **Step 0** (top token `~0.1%`): `"cartil cartil cartil cartil cartil cartil cartil cartil..."`
- **Stage 1** (top tokens: `" big"` `9.8%`, `" shiny"` `9.1%`, `" toy"` `3.0%`): `"big, red ball. She was so happy and wanted to play with it. But then, she saw a big, scary dog. The dog was scared "`

![Figure 3: Autoregressive pretraining loop and held-out BPB](../assets/figures/figure3_pretraining_loop.png)

*Figure 3: Autoregressive pretraining loop (left), held-out English vs. STEM BPB curves (top right), and relative weight movement (bottom right).*

## 3. Testing Out-of-Domain Prompts (STEM Held Out)

Because STEM text was excluded from Stage 1, held-out STEM metrics remain near baseline:

- **Held-out STEM BPB:** `3.1456 → 2.8995`
- **Held-out SciQ-200 multiple-choice accuracy:** `24.0%` (4-choice baseline = `25%`).
- `"Photosynthesis is the process plants use to"` → `"make the world happy."`
- `"What is photosynthesis?"` → `"?" The little girl smiled and said, "I'm so glad I could help." The little girl smiled and said"`

## Summary

Next-token pretraining fits the model's probability distribution to the training corpus. On in-domain text, perplexity drops sharply; on unseen domains, completions follow the distribution learned from the training set.

**Previous:** [Lesson 1: 6-Layer Architecture](lesson1_six_layer_architecture.md) · **Next:** [Lesson 3: Continual STEM With Replay + KL](lesson3_continual_replay_kl.md)

---

<details>
<summary><strong>University / Formal Edition (Click to expand)</strong></summary>

![Lesson 2 Cover](../assets/covers/lesson2_cover.png)

# Lesson 2: Scratch Pretraining on Topic A (Pure English) — Cross-Entropy, Probabilities & Weight Displacement

*Reproducible 1,600-step pretraining on 4.25M clean English tokens (0 STEM keywords) in ~1.4 GB memory.*

## 1. Optimization Setup

- **Objective:** Autoregressive negative log-likelihood `L = -(1/T) sum_t log p_theta(x_t | x_<t)`, reported in UTF-8 Bits-Per-Byte (`BPB = NLL / (ln 2 * bytes)`).
- **Optimizer:** AdamW with warmup + cosine learning-rate schedule, `B=16`, `T=256`, BF16 mixed precision.

## 2. Exact Held-Out Measurements (Step 0 → Stage 1)

- **English Val BPB:** `3.0541 → 0.732` (`PPL 4484.2 → 7.5`).
- **STEM Val BPB:** `3.1456 → 2.8995` (`PPL 4472.9 → 2317.1`).
- **Official Held-Out SciQ-200 MC:** `24.0%` (4-option uniform baseline = `25.0%`).
- **Relative L2 displacement `||W_1 - W_0|| / ||W_0||`:** Embedding = `386.4%`, Layers 0–5 mean = `116.1%`.

![Figure 3: Autoregressive pretraining loop and held-out BPB](../assets/figures/figure3_pretraining_loop.png)

*Figure 3: Autoregressive pretraining loop (left), held-out English vs. STEM BPB curves (top right), and relative weight movement (bottom right).*

## 3. Distribution Fit & Out-of-Domain Prior

On `"Once upon a time, a little girl named Lily found a"`, top-token probability concentrates on story adjectives (`' big'` `9.8%`, `' shiny'` `9.1%`, `' toy'` `3.0%`). On the unseen STEM prefix `"Photosynthesis is the process plants use to"`, the model samples from its English story prior (`"make the world happy."`).

**Previous:** [Lesson 1: Forward-Pass Mechanics](lesson1_six_layer_architecture.md) · **Next:** [Lesson 3: Continual Pretraining](lesson3_continual_replay_kl.md)

</details>
