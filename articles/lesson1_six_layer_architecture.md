![Lesson 1 Cover](../assets/covers/lesson1_cover.png)

# Lesson 1: Inside a Modern Transformer — Every Acronym & Step Explained Simply

*A plain-English, zero-mystery tour of what actually happens inside a 6-layer Transformer when it reads `"Plants use sunlight to make ___"` and predicts `"food"`.*

## 1. The Big Picture: Just Two Jobs Repeated 6 Times

At the end of Lesson 0, every token in `"Plants use sunlight to make"` has been converted into a list of `384` decimal numbers (called a **vector**).

A modern Transformer passes those vectors up through a stack of identical **blocks** (6 blocks in our teaching model; 24 to 128 blocks in larger models). Think of the main wire running vertically through the stack as a **conveyor belt** (called the **residual stream**):

- **Job 1 — Talk Sideways to Earlier Words (Causal Self-Attention):** Each word looks backward at earlier words in the sentence and copies helpful clues onto its own vector (for example, `"make"` pulls context from `"sunlight"` and `"Plants"`).
- **Job 2 — Process Each Word on Its Own (SwiGLU MLP):** Now that `"make"` carries those clues, it passes through learned weight tables independently (no talking to other words) to refine its vector toward the right next word.

Notice the key trick: neither job erases the conveyor belt. Each job simply **adds** a small update (`x = x + update`) onto what was already there. After repeating those two jobs 6 times, a final scoring step compares the finished vector against all `4,096` vocabulary words and outputs probabilities.

![Figure 2: Modern Pre-Norm 6-layer decoder architecture](../assets/figures/figure2_modern_transformer_arch.png)

*Figure 2: Modern Pre-Norm 6-layer decoder (left), Causal Attention & SwiGLU sub-layers (center), and measured Logit Lens readout (right).*

## 2. Visual Acronym Guide — Part 1 (Vectors, Residual Stream, RMSNorm, Q/K/V & RoPE)

Every scary acronym below is just a simple picture. Look at each mini-diagram first, then skim the one-line analogy:

![Figure 2d: Visual plain-English guide to Lesson 1 terms Part 1](../assets/figures/figure2d_acronyms_part1.png)

*Figure 2d: Visual guide to Vector & Forward Pass, Residual Stream (`x + Δ`), `RMSNorm`, `Q/K/V`, Dot Product & 6 Heads, and `RoPE`.*

- **1. Vector (`d = 384`) & Forward Pass:** A token's list of `384` numbers riding an elevator bottom-to-top once to predict the next word (weights stay frozen).
- **2. Residual Stream (`x = x + Δ`):** Adding sticky notes (`+ Δ`) onto a folder (`x`) instead of throwing the old folder away.
- **3. `RMSNorm` (Root Mean Square Normalization) & Pre-Norm:** Auto-volume leveling applied *before* Attention and *before* MLP so numbers stay calm (`RMS = 1.0`) and never blow up.
- **4. `Q`, `K`, `V` (Query, Key, Value):** Like YouTube search — `Q` is what you type (`"make"` searching for clues), `K` is each earlier word's title (`"sunlight"` = match!), and `V` is the actual content copied back.
- **5. Dot Product (`Q · K`) & Multi-Head (`6 Heads`):** Multiply pairs and add (`[2,1]·[3,2] = +8` = strong match), run across 6 parallel detective teams of 64 numbers each.
- **6. `RoPE` (Rotary Position Embeddings):** Two clock hands rotated by word position (`pos 4` vs `pos 6`) — even as both spin forward, the angle gap (`dist = 2`) stays exact.

## 3. Visual Acronym Guide — Part 2 (Causal Mask, Softmax, MLP, SwiGLU, Tied Head & Logit Lens)

![Figure 2e: Visual plain-English guide to Lesson 1 terms Part 2](../assets/figures/figure2e_acronyms_part2.png)

*Figure 2e: Visual guide to Causal Mask (`−∞`), Logits → `Softmax`, `MLP`, `SwiGLU` & `SiLU`, Tied Output Head (`Eᵀ`), and Logit Lens.*

- **7. Causal Mask (`−∞`):** Covering every word to the right with a sheet of paper (`−∞ → 0%` weight) so the model can only read backward and never cheat by peeking ahead.
- **8. Logits → `Softmax` (`%`):** Turning messy raw judge scores (`+2.1, +1.9, −4.0`) into clean winning probabilities (`55%, 45%, 0.1%`) that always sum to `100%`.
- **9. `MLP` (Multi-Layer Perceptron / Feed-Forward):** Each word sits at its own private desk (`384 → 1,536 → 384`) to look up learned patterns without talking to other words.
- **10. `SwiGLU` (Swish-Gated Linear Unit) & `SiLU`:** A smart dimmer switch (`SiLU(W_gate) × W_up`) that turns negative irrelevant signals OFF (`~60%` closed near `0`) and lets relevant facts shine through (`~40%` ON).
- **11. Tied Output Head (`Eᵀ`):** Reusing the exact same `4,096 × 384` dictionary from Lesson 0 in reverse at the top of Layer 5 to score every candidate next word.
- **12. Logit Lens:** Opening the oven door on Floors 0, 2, and 5 (applying `Eᵀ` early) to peek at what the model's current top guess is at each depth.

## 4. Animated Walkthrough: Watch All 6 Steps Move Inside One Block

Watch all 6 steps animate in order — `RMSNorm` → `Q, K, V` → `RoPE` → `Causal Mask + Softmax` → `Residual Add` → `SwiGLU MLP` — paired with the exact one-line PyTorch code from [src/model.py](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/model.py):

![Figure 2c: Plain-English 6-step walkthrough of every operation inside one Transformer block](../assets/figures/lesson1_attention_and_swiglu.gif)

*Figure 2c: Plain-English 6-step walkthrough of every operation and acronym inside one modern Transformer block (`src/render_lesson1_gifs.py`, `src/model.py`).*

## 5. Animated Trace: Watch One Real Sentence Climb All 6 Layers

Now watch our trained `15.73M` Stage 2B model process `"Plants use sunlight to make ___"` floor by floor from bottom to top:

- **Embed (before Layer 0):** `" make"` has not seen any other word yet, so the Logit Lens just reads back `" make"` (`100%`).
- **Layer 0:** Attention looks mostly next door at `" to"` (`31.5%`) and barely touches `" sunlight"` (`5.7%`). Top guess is generic English: `"make sure"` (`26.5%`) or `"make up"` (`22.4%`).
- **Layer 1:** Attention begins reaching back to `" sunlight"` (`35.2%`), starting to pull science context sideways into `" make"`.
- **Layer 2:** Attention fires strongly (`‖ΔAttn‖ = 9.46 > ‖ΔMLP‖ = 6.08`), combining `" sunlight"` (`32.7%`) and `"ants"` (`14.7%`) to move away from generic `"make up"`.
- **Layers 3–4:** Attention keeps blending `" sunlight"` (`28.0%`, `23.6%`) while the SwiGLU MLP narrows the phrasing (`" a"`, `" the"`).
- **Layer 5 (Final Floor):** Attention locks `38.4%` onto `" sunlight"` and the SwiGLU MLP fires hard (`‖ΔMLP‖ = 20.35`, with `40.8%` of its 1,536 gates open and `~59%` closed near zero), pushing `" food"` to `#1` (`12.1%`)!

![Figure 2b: Real 6-layer forward pass on Plants use sunlight to make](../assets/figures/lesson1_forward_pass_flow.gif)

*Figure 2b: Real 6-layer forward pass on `"Plants use sunlight to make ___"` showing live attention arcs, residual update sizes, and Logit Lens predictions.*

## 6. Hands-On PowerShell Lab 1: Verify Every Equation & Trace All 6 Layers

Run [src/trace_forward_pass.py](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/trace_forward_pass.py) inside your `transformer-lab` folder from Lesson 0. Part 1 checks `RMSNorm`, `RoPE`, `Causal Mask`, `Softmax`, `Residual Add`, and `SwiGLU` on tiny 4-number vectors you can verify by hand; Part 2 prints the real 6-layer trace:

```powershell
# Inside your transformer-lab folder from Lesson 0:
.\.venv\Scripts\Activate.ps1

# 1. Verify every acronym on tiny 4-number vectors + print the real 6-layer trace
python src/trace_forward_pass.py

# 2. Optional: download the 5 pretrained checkpoints (v1.0.0) and trace ANY sentence live
gh release download v1.0.0 -R WhiteCranee/transformers-from-scratch --dir checkpoints
python src/trace_forward_pass.py --prompt "Gravity pulls Earth around the"
```

- **Read the full 6-layer model in 190 lines of PyTorch:** [src/model.py](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/model.py)
- **Read & run Lab 1:** [src/trace_forward_pass.py](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/trace_forward_pass.py)

## Summary

A modern Transformer is not magic — it is a clean loop repeated 6 times over a residual conveyor belt: **normalize (`RMSNorm`) → talk to earlier words (`RoPE` Causal Self-Attention with `Q, K, V` + `-∞` mask + `Softmax`) → add onto the belt → normalize (`RMSNorm`) → filter learned patterns (`SwiGLU` MLP with `SiLU` gate) → add onto the belt**.

**Previous:** [Lesson 0: Tokens & Embeddings](lesson0_tokens_and_embeddings.md) · **Next:** [Lesson 2: Pretraining From Scratch](lesson2_pretraining_loop.md)

---

<details>
<summary><strong>University / Formal Edition (Click to expand)</strong></summary>

![Lesson 1 Cover](../assets/covers/lesson1_cover.png)

# Lesson 1: Forward-Pass Mechanics — RMSNorm, RoPE Causal Attention, SwiGLU & Logit Lens

*Layer-by-layer mechanistic telemetry from a 15.73M Pre-Norm decoder-only Transformer (6L, `d=384`, 6 heads, RoPE, SwiGLU).*

## 1. Pre-Norm Residual Block Architecture (`src/model.py`)

Each layer `l ∈ {0..5}` applies two additive residual updates over `x ∈ R^(T × 384)`:

- **Causal Self-Attention with RoPE:** `h_attn = x + W_o · Softmax((RoPE(Q) RoPE(K)^T) / sqrt(d_k) + M_causal) V`
- **SwiGLU Feed-Forward MLP:** `x_next = h_attn + W_down (SiLU(RMSNorm(h_attn) W_gate) * (RMSNorm(h_attn) W_up))`
- **RMSNorm:** `RMSNorm(x) = x / sqrt(mean(x^2) + eps) * gamma`, applied pre-sublayer for gradient stability without mean-centering.
- **RoPE:** 2D orthogonal rotation on `(2k, 2k+1)` head-dimension pairs by angle `m · theta_k`, making `RoPE(q_m) · RoPE(k_n)` depend strictly on relative offset `(m - n)`.

![Figure 2c: Plain-English 6-step walkthrough of every operation inside one Transformer block](../assets/figures/lesson1_attention_and_swiglu.gif)

*Figure 2c: Step-by-step decomposition of all 6 operations inside one modern Transformer block.*

## 2. Measured Layer Norms, Attention Routing & Gate Sparsity (`"Plants use sunlight to make"`)

Tracing `||Delta_Attn||`, `||Delta_MLP||`, head-averaged attention from `" make"`, and SwiGLU positive activation rate (`W_gate(h) > 0`):

- **Layer 0:** `||MLP|| = 9.78` vs `||Attn|| = 0.87`; attention focuses locally on `" to"` (`31.5%`) and `" make"` (`19.3%`).
- **Layer 1:** attention shifts `35.2%` onto `" sunlight"` (`||Attn|| = 2.62`, `||MLP|| = 8.97`).
- **Layer 2:** `||Attn|| = 9.46 > ||MLP|| = 6.08`, routing `32.7%` weight from `" sunlight"` and `14.7%` from `"ants"`.
- **Layer 5:** attention reaches `38.4%` on `" sunlight"` (`||Attn|| = 10.78`) and `||MLP|| = 20.35`, projecting the final state to `#1 ' food'` (`12.1%`).
- Across all 6 layers, `34.0%–41.1%` of the `1,536` SwiGLU gate pre-activations exceed `0` while `~59%–66%` remain suppressed near `0`.

## 3. Intermediate Logit Lens Readout & Runnable Lab

Applying `Softmax(E · RMSNorm(x_l))` at every depth yields: `Embed (' make', 100%) → L0 (' sure', 26.5%) → L1 ('up', 48.3%) → L2–L4 (' a', 25–36%) → L5 (' food', 12.1%)`.

![Figure 2: Modern Pre-Norm 6-layer decoder architecture](../assets/figures/figure2_modern_transformer_arch.png)

*Figure 2: Modern Pre-Norm 6-layer decoder (left), Causal Attention & SwiGLU sub-layers (center), and measured Logit Lens readout (right).*

![Figure 2b: Real 6-layer forward pass on Plants use sunlight to make](../assets/figures/lesson1_forward_pass_flow.gif)

*Figure 2b: Animated 6-layer forward pass showing real attention weights, update norms, and Logit Lens predictions (`src/trace_forward_pass.py`).*

```powershell
python src/trace_forward_pass.py
python src/trace_forward_pass.py --prompt "Gravity pulls Earth around the"
```

**Previous:** [Lesson 0: Tokens & Embeddings](lesson0_tokens_and_embeddings.md) · **Next:** [Lesson 2: Scratch Pretraining](lesson2_pretraining_loop.md)

</details>
