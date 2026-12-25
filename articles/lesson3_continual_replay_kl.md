![Lesson 3 Cover](../assets/covers/lesson3_cover.png)

# Lesson 3: Continual Pretraining — Adding STEM With and Without Replay + KL

*Starting from the exact same Stage 1 checkpoint, we compare training on STEM alone versus mixing English replay with a KL anchor.*

## 1. Run 2A: Training on STEM Only (No Replay, No Anchor)

We take Stage 1 and run 450 steps using only 11,800 STEM passages:

- **Held-out STEM BPB:** drops from `2.8995 → 1.4948` (`SciQ-200`: `24.0% → 34.0%`).
- **Held-out English Perplexity:** increases 13× (`7.5 → 98.2`, `BPB 0.732 → 1.6661`).
- **Weight Drift:** Embeddings shift `35.6%` and Layers 0–5 shift `38.4%` from Stage 1.
- On the English story prompt, the top probability shifts from `" big"` (`9.8%`) to `" person"` (`4.4%`): `"person with a person. The person whose is, a person, a person, a person, a person, a person, a "`

![Figure 4: Continual pretraining graphs and weight drift](../assets/figures/figure4_continual_replay_kl.png)

*Figure 4: Continual pretraining graphs (top), held-out BPB trajectories (bottom left), and per-layer L2 weight drift (bottom right).*

## 2. Run 2B: STEM + 35% English Replay + Stage-1 KL Anchor

Reset to Stage 1 and train for 600 steps while mixing 35% English sequences into every batch and adding a KL penalty against Stage 1's English output distribution:

- **Held-out STEM BPB:** drops from `2.8995 → 1.5914`.
- **Held-out English Perplexity:** remains stable (`7.5 → 7.55`, `BPB 0.7344`).
- **Weight Drift:** Embeddings shift `16.6%` (vs `35.6%`) and Layers 0–5 shift `22.2%` (vs `38.4%`).
- English story continuation stays fluent: `"big, red ball. She wanted to play with it, but her mom said no. Lily was sad, but her mom said they could have it. "`

## 3. Watching 3D Embedding Displacement From Stage 1 (Replay + KL)

Plotting each word's 3D displacement vector `Δe(t) = e(t) − e(Stage 1)` from Step 0 to Step 600 of Stage 2B shows the selective effect of English Replay + KL regularization:

- The 6 English story words (`cat`, `dog`, `girl`, `boy`, `happy`, `sad`) stay tightly anchored near the origin (mean L2 drift `0.107`; `cos("cat", "dog") = +0.427`).
- The 4 STEM words (`gravity`, `atom`, `oxygen`, `energy`) branch outward in distinct 3D directions with `2.8×` larger mean displacement (`0.295`) as STEM training loss drops from `7.52 → 3.78`.

![Figure 4c: Real 3D embedding displacement from Stage 1 during continual STEM + Replay & KL](../assets/figures/embedding_3d_continual_stem.gif)

*Figure 4c: Real 3D embedding displacement `Δe(t)` from the Stage 1 anchor during continual STEM + Replay & KL (`Step 0` to `Step 600`).*

## Summary

When a dense model trains on a new domain in isolation, gradient updates overwrite shared parameters used by earlier domains (catastrophic forgetting). Data replay plus a KL anchor against the previous checkpoint preserves prior domain metrics while adding the new domain.

**Previous:** [Lesson 2: Pretraining From Scratch](lesson2_pretraining_loop.md) · **Next:** [Lesson 4: Post-Training (SFT)](lesson4_posttraining_sft.md)

---

<details>
<summary><strong>University / Formal Edition (Click to expand)</strong></summary>

![Lesson 3 Cover](../assets/covers/lesson3_cover.png)

# Lesson 3: Continual Pretraining on Topic B (STEM) — Isolated Fine-Tuning vs. Replay + KL Regularization

*Computational graphs, held-out BPB curves, and per-layer L2 parameter drift comparing Stage 2A (STEM only) against Stage 2B (Replay + KL).*

## 1. Controlled A/B From Identical Stage 1 Weights

Both runs train on 1.60M clean STEM tokens (SciQ train split, asserted 0% overlap with held-out `sciq_test.parquet`):

- **Arm 2A (Isolated STEM, 450 steps, `lr=5e-4`):** Eng BPB `0.732 → 1.6661` (`PPL 98.2`, 13× increase), STEM BPB `2.8995 → 1.4948`, `SciQ-200 = 34.0%`.
- **Arm 2B (Replay + KL, 600 steps):** minimizes `L = L_stem + 0.65·L_eng + 0.15·KL(p_stage1 || p_theta)` on mixed `62%` STEM / `38%` English batches → Eng BPB = `0.7344` (`PPL 7.55`), STEM BPB = `1.5914`.

## 2. Measured Per-Layer Weight Drift (`||W_new - W_stage1|| / ||W_stage1||`)

- **Arm 2A drift:** Embed = `35.6%`, Layers 0–5 mean = `38.4%`.
- **Arm 2B drift:** Embed = `16.6%` (2.1× lower), Layers 0–5 mean = `22.2%` (1.7× lower), retaining the English top-k distribution (`' big'` `12.8%`, `' shiny'` `9.4%`).

![Figure 4: Continual pretraining graphs and weight drift](../assets/figures/figure4_continual_replay_kl.png)

*Figure 4: Continual pretraining graphs (top), held-out BPB trajectories (bottom left), and per-layer L2 weight drift (bottom right).*

![Figure 4c: Real 3D embedding displacement from Stage 1 during continual STEM + Replay & KL](../assets/figures/embedding_3d_continual_stem.gif)

*Figure 4c: Real 3D PCA of `Δe(t) = e(t) − e(Stage 1)` across 600 steps of Arm 2B: STEM tokens displace `2.8×` farther (`0.295` mean L2) than KL-anchored English tokens (`0.107` mean L2).*

**Previous:** [Lesson 2: Scratch Pretraining](lesson2_pretraining_loop.md) · **Next:** [Lesson 4: Supervised Fine-Tuning (SFT)](lesson4_posttraining_sft.md)

</details>
