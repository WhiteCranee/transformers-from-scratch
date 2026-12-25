![Lesson 1 Cover](../assets/covers/lesson1_cover.png)

# Lesson 1: Inside One Forward Pass Across All 6 Transformer Layers

*Tracing the exact operations modern LLMs run today (`RMSNorm`, `RoPE Causal Attention`, `SwiGLU`, `Residual Add`) on a real 15.73M model.*

## 1. Repeating One Block 6 Times (Logit Lens)

A modern Transformer passes every token vector through a stack of identical Pre-Norm blocks (6 in this teaching model; 24–128 in larger models). Each block updates the vector by adding two changes: Attention and Feed-Forward MLP.

Projecting the vector back to vocabulary probabilities after each layer on `"Plants use sunlight to make ___"` (Stage 2B):

- **Embed** → `" make"` (input token before any layer runs)
- **Layer 0** → `" sure"` (short local pattern: `"make sure"`)
- **Layer 1** → `"up"` (short local pattern: `"make up"`)
- **Layer 2** → `" a"` (in this layer, Attention routes `32.7%` weight from `"sunlight"` and `14.7%` from `"Plants"` into `"make"`)
- **Layers 3–4** → intermediate refinement
- **Layer 5** → `" food"` (final output distribution)

![Figure 2: Modern Pre-Norm 6-layer decoder architecture](../assets/figures/figure2_modern_transformer_arch.png)

*Figure 2: Modern Pre-Norm 6-layer decoder (left), Causal Attention & SwiGLU sub-layers (center), and measured Logit Lens readout (right).*

## 2. The Two Sub-Layers Inside Every Modern Block

**1. Causal Self-Attention with RoPE**

- Projects each vector into Query (`Q`), Key (`K`), and Value (`V`) across 6 parallel heads.
- Applies Rotary Position Embeddings (`RoPE`) so dot products encode relative token distance.
- Masks all future positions (upper-right triangle = `-infinity`) and computes weighted averages of earlier Value vectors.

**2. SwiGLU Feed-Forward MLP**

- Runs two matrix multiplications (`W_gate` and `W_up`), applies `SiLU` to `W_gate`, multiplies them elementwise, and projects back with `W_down`.
- Across Layers 0–5 in our trace, `34%–41%` of the 1,536 gate units are positive (`> 0`) for a given token while `~60%` stay near zero.

## Summary

Every modern decoder-only Transformer repeats the same residual loop: `RMSNorm → RoPE Causal Attention → Add → RMSNorm → SwiGLU MLP → Add`.

**Previous:** [Lesson 0: Tokens & Embeddings](lesson0_tokens_and_embeddings.md) · **Next:** [Lesson 2: Pretraining From Scratch](lesson2_pretraining_loop.md)

---

<details>
<summary><strong>University / Formal Edition (Click to expand)</strong></summary>

![Lesson 1 Cover](../assets/covers/lesson1_cover.png)

# Lesson 1: Forward-Pass Mechanics — RMSNorm, RoPE Causal Attention, SwiGLU & Logit Lens

*Layer-by-layer mechanistic telemetry from a 15.73M Pre-Norm decoder-only Transformer (6L, `d=384`, 6 heads, RoPE, SwiGLU).*

## 1. Pre-Norm Residual Block Architecture (Standard in Modern LLMs)

Each layer `l ∈ {0..5}` applies two additive residual updates:

- `h_attn = x + W_o · Softmax((RoPE(Q) RoPE(K)^T) / sqrt(d_k) + M_causal) V`
- `x_next = h_attn + W_down (SiLU(RMSNorm(h_attn) W_gate) * (RMSNorm(h_attn) W_up))`

## 2. Measured Layer Norms & Gate Sparsity (`"Plants use sunlight to make"`)

Tracing `||Delta_Attn||`, `||Delta_MLP||`, and SwiGLU positive activation rate:

- **Layer 0:** `||MLP|| = 9.78` vs `||Attn|| = 0.87` (early token-level expansion).
- **Layer 2:** `||Attn|| = 9.46 > ||MLP|| = 6.08`, placing `32.7%` head-averaged weight on `" sunlight"` and `14.7%` on `"Plants"`.
- **Layer 5:** `||MLP|| = 20.35` (final projection toward output vocabulary coordinates).
- Across all 6 layers, `34.0%–41.1%` of SwiGLU gate pre-activations exceed `0`.

## 3. Intermediate Logit Lens Readout

Applying `Softmax(E · RMSNorm(x_l))` at every depth yields:
`Embed (' make', 100%) → L0 (' sure', 26.5%) → L1 ('up', 48.3%) → L2–L4 (' a', 25–36%) → L5 (' food', 12.1%)`.

![Figure 2: Modern Pre-Norm 6-layer decoder architecture](../assets/figures/figure2_modern_transformer_arch.png)

*Figure 2: Modern Pre-Norm 6-layer decoder (left), Causal Attention & SwiGLU sub-layers (center), and measured Logit Lens readout (right).*

**Previous:** [Lesson 0: Tokens & Embeddings](lesson0_tokens_and_embeddings.md) · **Next:** [Lesson 2: Scratch Pretraining](lesson2_pretraining_loop.md)

</details>
