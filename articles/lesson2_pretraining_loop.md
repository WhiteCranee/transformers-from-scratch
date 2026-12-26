![Lesson 2 Cover](../assets/covers/lesson2_cover.png)

# Lesson 2: Pretraining From Scratch — How a Model Learns From Fill-in-the-Blank Quizzes

*Starting from pure random numbers (Step 0), we run 1,600 simple fill-in-the-blank training steps on everyday English stories (~1.4 GB memory) and watch coherent language emerge.*

## 1. Visual Guide to Every Training Acronym (Lessons 2–4)

Before looking at any curves, scan this 6-panel visual cheat sheet so **Cross-Entropy Loss**, **BPB**, **PPL**, **Gradient & AdamW**, **Catastrophic Forgetting**, **Replay + KL**, and **SFT `−100` Mask** make instant visual sense:

![Figure 6: Visual plain-English guide to training acronyms](../assets/figures/figure6_training_acronyms.png)

*Figure 6: Visual plain-English guide to every training and post-training acronym used across Lessons 2, 3, and 4 (`src/render_visual_acronyms.py`).*

## 2. How Pretraining Actually Works (Giant Fill-in-the-Blank Quiz)

At **Step 0**, all `15,733,632` weights inside our 6-layer Transformer are small random numbers — so it only outputs gibberish (`"cartil cartil cartil cartil cartil carti..."`).

To train it, we simply repeat **four steps 1,600 times** on 22,000 English stories from [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (with every science word removed):

1. **Guess the next word (Forward Pass):** Feed `16` short stories (`256` tokens each) through all 6 layers and guess the next token at every position.
2. **Score the surprise (Cross-Entropy Loss):** Compare every guess against the real next word in the story — guessing the true word at `90%` gives a tiny penalty (`0.11`), while guessing at `1%` gives a huge penalty (`4.61`).
3. **Find which weights to nudge (Backprop / Gradient):** Calculus traces backward from the penalty to measure whether nudging each weight slightly up or down lowers the loss.
4. **Take one small step downhill (AdamW Optimizer):** Nudge all `15,733,632` weights a tiny fraction downhill (controlled by the Learning Rate, `LR`).

![Figure 3c: Real 1,600-step scratch pretraining loop and BPB drop](../assets/figures/lesson2_pretraining_live.gif)

*Figure 3c: Live 1,600-step scratch pretraining loop — English BPB drops from `3.05 → 0.73` while unseen STEM stays near `2.90`.*

## 3. Reading the Real Scoreboard: Trained English vs. Unseen STEM

After 1,600 fill-in-the-blank rounds on English stories alone:

- **English Perplexity (`PPL` — how many words it's torn between):** plunges from **`4484`** (clueless) down to **`7.5`** (sharp)! English `BPB` (compression per letter, lower = better) drops `3.0541 → 0.732`.
- **How much did the weights move?** Embeddings moved `386%` from Step 0, and Layers 0–5 averaged `116%`.
- **On an unseen English story prompt (`"...a little girl named Lily found a"`):** Step 0 prints `"cartil cartil cartil cartil cartil carti..."`, while Stage 1 writes fluent English: `"big, red ball. She was so happy and wanted to play with it. But then, she saw a big, scary dog. The dog w"` (top guesses: `" big"` `9.8%`, `" shiny"` `9.1%`).
- **On an unseen STEM prompt (`"Photosynthesis is the process plants use to"`):** Because science was excluded from Stage 1, STEM `BPB` stays stuck near `2.8995` (`SciQ-200 = 24.0%`, equal to random 4-way guessing) and Stage 1 answers in story style: `"make the world happy."`!

![Figure 3: Autoregressive pretraining loop and held-out BPB](../assets/figures/figure3_pretraining_loop.png)

*Figure 3: Static summary of the pretraining loop (left), held-out English vs. STEM BPB curves (top right), and relative weight movement (bottom right).*

## 4. Hands-On PowerShell Lab 2: Watch Loss Drop Live on Your Machine

Run the 1-second Lab 2 mini-trainer first (zero GPU or downloads needed), then optionally run the full 5-stage dataset and trainer from [src/train_all_stages.py](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/train_all_stages.py):

```powershell
# Inside your transformer-lab folder from Lesson 0:
.\.venv\Scripts\Activate.ps1

# 1. Watch Forward -> Cross-Entropy -> Backprop -> AdamW lower loss live in <1 second
python src/lab_training_demos.py --lesson 2

# 2. Compare Step 0 (random) vs. Stage 1 (English pretrained) on any prompt (with v1.0.0 checkpoints)
python src/chat_compare.py --prompt "Once upon a time, a little girl named Lily found a"

# 3. Optional: download TinyStories + SciQ from Hugging Face and train all stages yourself
python src/dataset.py
python src/train_all_stages.py
```

- **Instant PyTorch Lab 2 code:** [src/lab_training_demos.py](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/lab_training_demos.py)
- **Full 5-stage training script:** [src/train_all_stages.py](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/train_all_stages.py)

## Summary

Pretraining is just a repeated next-word quiz: guess → measure surprise (Cross-Entropy) → nudge weights downhill (Backprop + AdamW). The model learns whatever patterns live in its training data — fluent English stories here, and zero science until we teach it STEM in Lesson 3.

**Previous:** [Lesson 1: Inside a Modern Transformer](lesson1_six_layer_architecture.md) · **Next:** [Lesson 3: Continual STEM + Replay & KL](lesson3_continual_replay_kl.md)

---

<details>
<summary><strong>University / Formal Edition (Click to expand)</strong></summary>

![Lesson 2 Cover](../assets/covers/lesson2_cover.png)

# Lesson 2: Scratch Pretraining on Topic A (Pure English) — Cross-Entropy, Probabilities & Weight Displacement

*Reproducible 1,600-step pretraining on 4.25M clean English tokens (0 STEM keywords) in ~1.4 GB memory.*

## 1. Optimization Setup

- **Objective:** Autoregressive negative log-likelihood `L = -(1/T) sum_t log p_theta(x_t | x_<t)`, reported in UTF-8 Bits-Per-Byte (`BPB = NLL / (ln 2 * bytes)`).
- **Optimizer:** AdamW with warmup + cosine learning-rate schedule, `B=16`, `T=256`, BF16 mixed precision (`src/train_all_stages.py`).

## 2. Exact Held-Out Measurements (Step 0 → Stage 1)

- **English Val BPB:** `3.0541 → 0.732` (`PPL 4484.2 → 7.5`).
- **STEM Val BPB:** `3.1456 → 2.8995` (`PPL 4472.9 → 2317.1`).
- **Official Held-Out SciQ-200 MC:** `24.0%` (4-option uniform baseline = `25.0%`).
- **Relative L2 displacement `||W_1 - W_0|| / ||W_0||`:** Embedding = `386.4%`, Layers 0–5 mean = `116.1%`.

![Figure 3c: Real 1,600-step scratch pretraining loop and BPB drop](../assets/figures/lesson2_pretraining_live.gif)

*Figure 3c: Animated 1,600-step scratch pretraining loop and held-out BPB curves.*

![Figure 3: Autoregressive pretraining loop and held-out BPB](../assets/figures/figure3_pretraining_loop.png)

*Figure 3: Autoregressive pretraining loop (left), held-out English vs. STEM BPB curves (top right), and relative weight movement (bottom right).*

## 3. Distribution Fit & Out-of-Domain Prior

On `"Once upon a time, a little girl named Lily found a"`, top-token probability concentrates on story adjectives (`' big'` `9.8%`, `' shiny'` `9.1%`, `' toy'` `3.0%`). On the unseen STEM prefix `"Photosynthesis is the process plants use to"`, the model samples from its English story prior (`"make the world happy."`).

```powershell
python src/lab_training_demos.py --lesson 2
python src/train_all_stages.py
```

**Previous:** [Lesson 1: Forward-Pass Mechanics](lesson1_six_layer_architecture.md) · **Next:** [Lesson 3: Continual Pretraining](lesson3_continual_replay_kl.md)

</details>
