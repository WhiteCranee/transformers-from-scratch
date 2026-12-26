![Lesson 4 Cover](../assets/covers/lesson4_cover.png)

# Lesson 4: Post-Training (SFT) — Turning a Text Completer Into a Q&A Model

*After Lesson 3, our Stage 2B model knows both English stories and science facts — yet if you ask it a direct question, it fails to answer cleanly. Here is the simple trick called Supervised Fine-Tuning (SFT) that turns a base model into a clean Q&A model.*

## 1. The Problem: A Base Model Only Knows How to Continue Text

Pretraining only taught our Stage 2B model to finish documents — NOT to stop and answer a user's question. Look what happens when we ask Stage 2B directly:

- `"Question: What is photosynthesis? Answer:"` → `"a."`
- `"Question: What is gravity? Answer:"` → `"."`

It is not missing science knowledge — it just does not recognize the `Question: ... Answer:` format yet!

## 2. The Fix: SFT With Completion-Only Loss Masking (`−100`)

Think of **Supervised Fine-Tuning (SFT)** like grading a written exam: **a teacher only grades your written answer — never the question printed at the top of the page.**

In [src/polish_stage3_sft.py](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/polish_stage3_sft.py), we feed `Question: ... Answer: ... <|eos|>` pairs into the exact same training loop, with one key rule:

- **Every Question token gets target label `−100`:** PyTorch skips `−100` (`0.000` loss, `0.000` gradient), so the model never wastes capacity memorizing user questions.
- **Only the Answer tokens + `<|eos|>` (End-of-Sequence stop token) get graded:** The model learns *how* to answer clearly and *when* to stop talking!
- **Balanced mixture + `0.25×` English replay:** We balance explanatory science answers, factual SciQ items, and everyday English Q&A so the model keeps fluent English (`PPL = 8.1`) while nudging weights gently (`18.5%` mean layer drift vs `116%` during scratch pretraining).

![Figure 5c: Completion-only -100 SFT mask and Base vs SFT Logit Lens](../assets/figures/lesson4_sft_mask_and_lens.gif)

*Figure 5c: Watch the `−100` exam-grading scanner skip Question tokens and train Answer + `<eos>` (top), while Stage 3's Logit Lens locks onto `"P"` (start of `"Photosynthesis"`) at Layer 2 (`47.7% → 99.2%`, bottom).*

![Figure 5: Completion-only SFT masking and Logit Lens](../assets/figures/figure5_sft_completion_mask.png)

*Figure 5: Static summary of completion-only SFT masking (top), Base vs. SFT Logit Lens (bottom left), and 5-stage evaluation scoreboard (bottom right).*

## 3. Real Stage 3 Answers After Post-Training

Compare Stage 2B (`"a."`) against Stage 3 on the exact same questions:

- `"What is photosynthesis?"` → `"Photosynthesis is the process plants use to turn sunlight, water, and carbon dioxide into sugar (food) and oxygen."`
- `"What is gravity?"` → `"Gravity is the attractive force between objects with mass. Earth's gravity pulls objects downward and keeps planets orbiting the Sun."`
- `"What is an atom?"` → `"An atom is the basic building block of matter, made of protons and neutrons in a central nucleus with electrons orbiting around it."`
- **Official Held-Out SciQ-200:** climbs from `24.0%` (Stage 1) → **`35.5%`** (Stage 3), while English Val PPL remains fluent at **`8.1`**.

## 4. Hands-On PowerShell Lab 4: Verify `-100` Masking & Chat With All 5 Models Live!

Run Lab 4 to see exact `0.0000` gradients on Question tokens in 1 second, then chat live with all 5 progressive checkpoints side by side:

```powershell
# Inside your transformer-lab folder from Lesson 0:
.\.venv\Scripts\Activate.ps1

# 1. Verify exact 0.0000 gradient on Question tokens (-100) vs. active gradient on Answer tokens
python src/lab_training_demos.py --lesson 4

# 2. Download all 5 trained checkpoints from GitHub Release v1.0.0 (if not downloaded yet)
gh release download v1.0.0 -R WhiteCranee/transformers-from-scratch --dir checkpoints

# 3. Ask ANY question and watch all 5 checkpoints (Step 0 -> Stage 3 SFT) answer side by side!
python src/chat_compare.py --qa "What is photosynthesis?"
python src/chat_compare.py --interactive

# 4. Optional: re-run Stage 3 SFT yourself (~60s on GPU)
python src/polish_stage3_sft.py
```

- **Instant PyTorch Lab 4 code:** [src/lab_training_demos.py](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/lab_training_demos.py)
- **Full Stage 3 SFT script:** [src/polish_stage3_sft.py](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/polish_stage3_sft.py)
- **5-Checkpoint Chat CLI:** [src/chat_compare.py](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/chat_compare.py)
- **Pretrained Checkpoints (Release v1.0.0):** [github.com/WhiteCranee/transformers-from-scratch/releases/tag/v1.0.0](https://github.com/WhiteCranee/transformers-from-scratch/releases/tag/v1.0.0)

## Summary

You have now seen — and can run locally in `~1.4 GB` memory — every single stage of a modern LLM lifecycle: **Tokenization & Embeddings (Lesson 0) → 6-Layer Architecture (Lesson 1) → Scratch Pretraining (Lesson 2) → Continual Pretraining with Replay + KL (Lesson 3) → Completion-Only SFT Post-Training (Lesson 4)**.

**Previous:** [Lesson 3: Continual STEM + Replay & KL](lesson3_continual_replay_kl.md) · **Index:** [All Lessons](README.md)

---

<details>
<summary><strong>University / Formal Edition (Click to expand)</strong></summary>

![Lesson 4 Cover](../assets/covers/lesson4_cover.png)

# Lesson 4: Supervised Fine-Tuning (SFT) — Completion-Only Loss Masking & Layer-2 Logit Lens

*Comparing Stage 2B (Base) against Stage 3 (SFT) across 6-layer Logit Lens trajectories, parameter drift, and held-out evaluations.*

## 1. Completion-Only Cross-Entropy Objective

During SFT (`src/polish_stage3_sft.py`), prompt tokens (`Question: q\nAnswer:`) are assigned target index `y_t = -100` so cross-entropy computes gradients exclusively over completion tokens `p_theta(a_t | q, a_<t)`, paired with a `0.25×` English LM replay regularizer.

## 2. Data Mixture Balance & Logit Lens Comparison

Balancing explanatory STEM Q&A, factual SciQ items, and English Q&A prevents short-template collapse and produces clear conditional completions:

- **Stage 2B (Base)** on `"Question: What is photosynthesis?\nAnswer:"`: L5 entropy = `6.14`, top token `'a'` (`6.0%`).
- **Stage 3 (SFT)** on the same prompt: probability on `' P'` rises across depth — `L1 (5.4%) → L2 (47.7%) → L3 (74.7%) → L4 (91.8%) → L5 (99.2%)`, reducing entropy from `7.48 → 0.09`.
- **Relative weight drift (Stage 2B → Stage 3):** Embed = `18.3%`, Layers 0–5 mean = `18.5%` (vs. `116.1%` in scratch pretraining), while `SciQ-200` reaches `35.5%` and English Val BPB stays at `0.7609` (`PPL 8.1`).

![Figure 5c: Completion-only -100 SFT mask and Base vs SFT Logit Lens](../assets/figures/lesson4_sft_mask_and_lens.gif)

*Figure 5c: Animated `−100` completion-only mask and Stage 2B vs. Stage 3 Logit Lens comparison.*

![Figure 5: Completion-only SFT masking and Logit Lens](../assets/figures/figure5_sft_completion_mask.png)

*Figure 5: Completion-only SFT masking (top), Base vs. SFT Logit Lens (bottom left), and 5-stage evaluation summary (bottom right).*

```powershell
python src/lab_training_demos.py --lesson 4
python src/chat_compare.py --interactive
```

**Previous:** [Lesson 3: Continual Pretraining](lesson3_continual_replay_kl.md) · **Index:** [All Lessons](README.md)

</details>
