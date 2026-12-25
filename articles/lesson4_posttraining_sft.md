![Lesson 4 Cover](../assets/covers/lesson4_cover.png)

# Lesson 4: Post-Training (SFT) — Turning a Base Model Into a Q&A Model

*How modern post-training uses completion-only loss masking (`-100` on prompt tokens) to train question answering without erasing pretraining.*

## 1. Why Pretraining Alone Produces Raw Completion

After Stage 2B, the model has been pretrained on both English and STEM documents, so its objective is still unconditional text continuation. When prompted with:

- `"Question: What is photosynthesis? Answer:"` → `"a."`
- `"Question: What is gravity? Answer:"` → `"."`

## 2. How Modern Supervised Fine-Tuning (SFT) Works

In Stage 3, we format training examples as `Question: ... Answer: ... <eos>` and apply **Completion-Only Loss Masking**:

- Every token in `Question: ... Answer:` receives label `-100` (ignored by cross-entropy; zero gradient).
- Only the `Answer:` tokens and `<eos>` receive loss and gradient updates.
- We balance explanatory STEM answers, factual SciQ items, English Q&A, and a `0.25×` English language-modeling replay term.

![Figure 5: Completion-only SFT masking and Logit Lens](../assets/figures/figure5_sft_completion_mask.png)

*Figure 5: Completion-only SFT masking (top), Base vs. SFT Logit Lens (bottom left), and 5-stage evaluation summary (bottom right).*

## 3. Layer-by-Layer Logit Lens: Stage 2B (Base) vs Stage 3 (SFT)

Comparing both checkpoints on `"Question: What is photosynthesis?\nAnswer:"`:

**Stage 2B (Base):** remains high-entropy through Layer 5 (top token `"a"` at `6.0%`, entropy = `6.14`).

**Stage 3 (SFT):**

- Layers 0–1: `" The"` (`~5%`)
- Layer 2: shifts to `" P"` (start of `"Photosynthesis"`) at `47.7%`
- Layer 3 → `74.7%` · Layer 4 → `91.8%` · Layer 5 → `99.2%` (entropy = `0.09`)
- Average layer weight change from Stage 2B → Stage 3 is `18.5%` (compared to `116%` during pretraining).

## 4. Measured Stage 3 Outputs & Full 5-Stage Scoreboard

- `"What is photosynthesis?"` → `"Photosynthesis is the process plants use to turn sunlight, water, and carbon dioxide into sugar (food) and oxygen."`
- `"What is gravity?"` → `"Gravity is the attractive force between objects with mass. Earth's gravity pulls objects downward and keeps planets orbiting the Sun."`
- `"What is an atom?"` → `"An atom is the basic building block of matter, made of protons and neutrons in a central nucleus with electrons orbiting around it."`
- **Held-out SciQ-200:** `35.5%` (up from `24.0%` in Stage 1), with English Val PPL = `8.1`.

All 5 checkpoints, training scripts, and the offline browser course fit in `~1.4 GB` memory and can be run locally on any machine.

**Previous:** [Lesson 3: Continual STEM + Replay & KL](lesson3_continual_replay_kl.md) · **Index:** [All Lessons](README.md)

---

<details>
<summary><strong>University / Formal Edition (Click to expand)</strong></summary>

![Lesson 4 Cover](../assets/covers/lesson4_cover.png)

# Lesson 4: Supervised Fine-Tuning (SFT) — Completion-Only Loss Masking & Layer-2 Logit Lens

*Comparing Stage 2B (Base) against Stage 3 (SFT) across 6-layer Logit Lens trajectories, parameter drift, and held-out evaluations.*

## 1. Completion-Only Cross-Entropy Objective

During SFT, prompt tokens (`Question: q\nAnswer:`) are assigned target index `y_t = -100` so cross-entropy computes gradients exclusively over completion tokens `p_theta(a_t | q, a_<t)`, paired with a `0.25×` English LM replay regularizer.

## 2. Data Mixture Balance & Logit Lens Comparison

Balancing explanatory STEM Q&A, factual SciQ items, and English Q&A prevents short-template collapse and produces clear conditional completions:

- **Stage 2B (Base)** on `"Question: What is photosynthesis?\nAnswer:"`: L5 entropy = `6.14`, top token `'a'` (`6.0%`).
- **Stage 3 (SFT)** on the same prompt: probability on `' P'` rises across depth — `L1 (5.4%) → L2 (47.7%) → L3 (74.7%) → L4 (91.8%) → L5 (99.2%)`, reducing entropy from `7.48 → 0.09`.
- **Relative weight drift (Stage 2B → Stage 3):** Embed = `18.3%`, Layers 0–5 mean = `18.5%` (vs. `116.1%` in scratch pretraining), while `SciQ-200` reaches `35.5%` and English Val BPB stays at `0.7609` (`PPL 8.1`).

![Figure 5: Completion-only SFT masking and Logit Lens](../assets/figures/figure5_sft_completion_mask.png)

*Figure 5: Completion-only SFT masking (top), Base vs. SFT Logit Lens (bottom left), and 5-stage evaluation summary (bottom right).*

**Previous:** [Lesson 3: Continual Pretraining](lesson3_continual_replay_kl.md) · **Index:** [All Lessons](README.md)

</details>
