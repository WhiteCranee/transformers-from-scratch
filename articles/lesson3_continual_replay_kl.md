![Lesson 3 Cover](../assets/covers/lesson3_cover.png)

# Lesson 3: Continual Pretraining — How to Teach Science Without Erasing English

*Imagine cramming physics notes onto the same small whiteboard that already holds your English notes. Starting from identical Stage 1 weights, we run a head-to-head race to show why naive training erases old skills — and how Replay + a KL bungee cord fixes it.*

## 1. The Head-to-Head Race: Isolated STEM (Run 2A) vs. Replay + KL (Run 2B)

Both experiments start from the **exact same Stage 1 checkpoint** (fluent English, `PPL = 7.5`, zero science) and train on 11,800 science passages from [allenai/sciq](https://huggingface.co/datasets/allenai/sciq) (strictly excluding the held-out test set):

- **Run 2A (100% STEM Only — No Protection):** Every batch is 100% science. STEM improves fast (`BPB 2.8995 → 1.4948`), **BUT English Perplexity explodes 13× (`7.5 → 98.2`)**! Why? All words share the same weight matrices (`+38.4%` drift), so big science updates overwrite English grammar. On Lily's story prompt, Run 2A breaks into loops: `"person with a person. The person whose is, a person, a person, a person, a person, a perso"` — this is called **Catastrophic Forgetting**.
- **Run 2B (65% STEM + 35% English Replay + KL Bungee Cord):** We mix **35% English stories** back into every batch (*Replay*) AND attach a **KL Anchor** (a mathematical bungee cord that penalizes the model if its English predictions drift far from a frozen copy of Stage 1). Result: STEM improves (`BPB 2.8995 → 1.5914`), **AND English Perplexity stays rock-solid (`7.5 → 7.55`)**! Lily's story stays fluent: `"big, red ball. She wanted to play with it, but her mom said no. Lily was sad, but her mom said they could"`

![Figure 4d: Controlled A/B race — isolated STEM forgets English 13x while Replay + KL keeps both](../assets/figures/lesson3_forgetting_vs_replay.gif)

*Figure 4d: Controlled A/B race across Steps 0 to 600 — Run 2A forgets English 13× (left) while Run 2B keeps English flat inside the green safety band (right).*

![Figure 4: Continual pretraining graphs and weight drift](../assets/figures/figure4_continual_replay_kl.png)

*Figure 4: Static summary of the Run 2A vs. Run 2B training graphs (top), BPB curves (bottom left), and per-layer weight drift (`38.4%` vs `22.2%`, bottom right).*

## 2. Seeing the KL Anchor in 3D Embedding Space (Step 0 → Step 600)

What does English Replay + KL actually do to the word vectors inside the embedding table? Every word below starts at `(0, 0, 0)` (its frozen Stage-1 position):

- The 6 **English story words** (`cat`, `dog`, `girl`, `boy`, `happy`, `sad`) stay calmly pinned inside the blue origin sphere (mean movement `0.107`; `cos("cat", "dog") = +0.427`).
- The 4 **STEM words** (`gravity`, `atom`, `oxygen`, `energy`) shoot outward in separate 3D directions with **`2.8×` larger movement** (`0.295`) as STEM loss drops from `7.52 → 3.78`!

![Figure 4c: Real 3D embedding displacement from Stage 1 during continual STEM + Replay & KL](../assets/figures/embedding_3d_continual_stem.gif)

*Figure 4c: Real 3D embedding displacement `Δe(t)` from the Stage 1 anchor during Run 2B (`Step 0` to `Step 600`).*

## 3. Hands-On PowerShell Lab 3: Trigger Forgetting & Fix It in 1 Second

Run the 1-second PyTorch forgetting-vs-replay demo, then prompt all 5 real checkpoints side by side to watch Stage 2A break while Stage 2B stays fluent:

```powershell
# Inside your transformer-lab folder from Lesson 0:
.\.venv\Scripts\Activate.ps1

# 1. Watch Catastrophic Forgetting vs. Replay + KL live on a tiny shared network (<1 second)
python src/lab_training_demos.py --lesson 3

# 2. See Stage 2A forget English vs. Stage 2B stay fluent on our real 15.73M checkpoints
python src/chat_compare.py --prompt "Once upon a time, a little girl named Lily found a"
```

- **Instant PyTorch Lab 3 code:** [src/lab_training_demos.py](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/lab_training_demos.py)
- **Full Stage 2A / 2B code:** [src/train_all_stages.py](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/train_all_stages.py)

## Summary

Training on a new topic alone overwrites old shared weights (**Catastrophic Forgetting**). Mixing in **35% Replay** of old data plus a **KL Anchor** against the previous checkpoint lets the model move STEM weights freely while holding earlier English skills steady.

**Previous:** [Lesson 2: Pretraining From Scratch](lesson2_pretraining_loop.md) · **Next:** [Lesson 4: Post-Training (SFT)](lesson4_posttraining_sft.md)

---

<details>
<summary><strong>University / Formal Edition (Click to expand)</strong></summary>

![Lesson 3 Cover](../assets/covers/lesson3_cover.png)

# Lesson 3: Continual Pretraining on Topic B (STEM) — Isolated Fine-Tuning vs. Replay + KL Regularization

*Computational graphs, held-out BPB curves, and per-layer L2 parameter drift comparing Stage 2A (STEM only) against Stage 2B (Replay + KL).*

## 1. Controlled A/B From Identical Stage 1 Weights

Both runs train on 1.60M clean STEM tokens (`allenai/sciq` train split, asserted 0% overlap with held-out `allenai/sciq` test split):

- **Arm 2A (Isolated STEM, 450 steps, `lr=5e-4`):** Eng BPB `0.732 → 1.6661` (`PPL 98.2`, 13× increase), STEM BPB `2.8995 → 1.4948`, `SciQ-200 = 34.0%`.
- **Arm 2B (Replay + KL, 600 steps):** minimizes `L = L_stem + 0.65·L_eng + 0.15·KL(p_stage1 || p_theta)` on mixed `62%` STEM / `38%` English batches → Eng BPB = `0.7344` (`PPL 7.55`), STEM BPB = `1.5914`.

## 2. Measured Per-Layer Weight Drift (`||W_new - W_stage1|| / ||W_stage1||`)

- **Arm 2A drift:** Embed = `35.6%`, Layers 0–5 mean = `38.4%`.
- **Arm 2B drift:** Embed = `16.6%` (2.1× lower), Layers 0–5 mean = `22.2%` (1.7× lower), retaining the English top-k distribution (`' big'` `12.8%`, `' shiny'` `9.4%`).

![Figure 4d: Controlled A/B race — isolated STEM forgets English 13x while Replay + KL keeps both](../assets/figures/lesson3_forgetting_vs_replay.gif)

*Figure 4d: Controlled A/B trajectory comparing Arm 2A against Arm 2B across Steps 0 to 600.*

![Figure 4: Continual pretraining graphs and weight drift](../assets/figures/figure4_continual_replay_kl.png)

*Figure 4: Continual pretraining graphs (top), held-out BPB trajectories (bottom left), and per-layer L2 weight drift (bottom right).*

![Figure 4c: Real 3D embedding displacement from Stage 1 during continual STEM + Replay & KL](../assets/figures/embedding_3d_continual_stem.gif)

*Figure 4c: Real 3D PCA of `Δe(t) = e(t) − e(Stage 1)` across 600 steps of Arm 2B: STEM tokens displace `2.8×` farther (`0.295` mean L2) than KL-anchored English tokens (`0.107` mean L2).*

```powershell
python src/lab_training_demos.py --lesson 3
python src/chat_compare.py --prompt "Once upon a time, a little girl named Lily found a"
```

**Previous:** [Lesson 2: Scratch Pretraining](lesson2_pretraining_loop.md) · **Next:** [Lesson 4: Supervised Fine-Tuning (SFT)](lesson4_posttraining_sft.md)

</details>
