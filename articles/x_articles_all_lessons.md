![Modern Transformers From Scratch](../assets/covers/course_cover.png)

# Modern Transformers From Scratch — All Lessons (Lesson 0 to Lesson 4)

> **Fastest X Articles copy-paste:** Open [`../web/index.html`](../web/index.html) → **Tab 5 (Copy & Paste Hub)** and click **Copy Formatted (X Articles)** for any lesson. Or open individual lessons: [Lesson 0: Tokens & Embeddings](lesson0_tokens_and_embeddings.md) · [Lesson 1: 6-Layer Architecture](lesson1_six_layer_architecture.md) · [Lesson 2: Pretraining Loop](lesson2_pretraining_loop.md) · [Lesson 3: Continual STEM + Replay & KL](lesson3_continual_replay_kl.md) · [Lesson 4: Post-Training (SFT)](lesson4_posttraining_sft.md)


---

![Lesson 0 Cover](../assets/covers/lesson0_cover.png)

# Lesson 0: How Modern Transformers Turn Text Into Vectors

*Step-by-step tokenization and embedding lookup measured directly from a reproducible 15.73M model (~1.4 GB memory).*

## 1. Step 1 Today: ByteLevel BPE Tokenization

Modern language models do not read characters one by one. First, a ByteLevel BPE tokenizer splits text into common pieces (tokens) and maps each piece to an integer ID from `0` to `4095`:

- `"The cat sat on the warm mat."` → `[844, 770, 1574, 242, 161, 1182, 2190, 16]`
- `"Photosynthesis turns sunlight into oxygen."` → `[49, 71, 215, 1249, 1667, 3453, 2776, 506, 1097, 16]`

Frequent words like `" cat"` become a single ID. Longer, rarer terms like `"Photosynthesis"` split into multiple subword IDs. Read and run the complete pure-Python + production ByteLevel BPE walkthrough in [src/tokenizer_from_scratch.py](../src/tokenizer_from_scratch.py) (trained vocabulary: [data/tokenizer.json](../data/tokenizer.json)).

## 2. Step 2 Today: Embedding Table Lookup

Each token ID selects one row of `384` floating-point numbers from an embedding table `E` (shape `4096 × 384`).

**At Step 0 (random initialization):** each row holds small random numbers.

- `cos("cat", "dog") = -0.05`
- `cos("girl", "boy") = +0.04`

**After 1,600 next-token training steps on English stories (no STEM text):**

- `cos("cat", "dog")` moves to `+0.45`
- `cos("girl", "boy")` moves to `+0.54`
- Tokens absent from the training set (`"gravity"`, `"atom"`, `"oxygen"`) stay grouped away from the trained English words because they never appeared as positive targets.

![Figure 1: ByteLevel BPE tokenization and embedding lookup](../assets/figures/figure1_tokens_embeddings.png)

*Figure 1: ByteLevel BPE tokenization, embedding table lookup `E[i]`, and measured 384-D embedding geometry (`src/dataset.py`, `src/model.py`).*

## 3. Watching Embeddings Move in 3D During Training (Step 0 → Step 1,600)

Projecting the unit-normalized `384`-D embedding vectors into a fixed 3D PCA coordinate frame across 25 real training snapshots shows how gradient updates reshape the table step by step:

- `cat` and `dog`, `girl` and `boy`, and `happy` and `sad` start near-orthogonal (`cos ≈ 0`) and move into paired neighborhoods as English loss drops from `8.43 → 2.19`.
- Bridge words (`sun`, `water`, `plant`, `earth`) settle in their own region of the 3D space.
- Unseen STEM tokens (`gravity`, `atom`, `oxygen`) drift together away from trained English tokens because they never appear as positive targets in Stage 1.

![Figure 1c: Real 3D unit-sphere PCA trajectory of 384-D embeddings during pretraining](../assets/figures/embedding_3d_pretrain.gif)

*Figure 1c: Real 3D unit-sphere PCA trajectory of `384`-D embeddings during scratch pretraining (`Step 0` to `Step 1,600`, `src/render_3d_embedding_gifs.py`).*

## 4. Hands-On PowerShell Lab: Build Your Own Tokenizer From Scratch

Follow this step-by-step PowerShell lab from an empty folder to train and test your own Byte-Level BPE tokenizer using either the included text file or real datasets from Hugging Face.

**Course Repository, Sample Text & Hugging Face Sources:**

- **GitHub Repository (all code, lessons & figures):** [WhiteCranee/transformers-from-scratch](https://github.com/WhiteCranee/transformers-from-scratch)
- **Tokenizer Lab Script (pure Python + production BPE):** [src/tokenizer_from_scratch.py](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/tokenizer_from_scratch.py)
- **Ready-to-Edit Sample Text File (`.txt`):** [data/sample_corpus.txt](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/data/sample_corpus.txt)
- **Trained 4,096-Token Vocabulary:** [data/tokenizer.json](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/data/tokenizer.json)
- **Hugging Face Dataset — Topic A (English):** [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
- **Hugging Face Dataset — Topic B (STEM):** [allenai/sciq](https://huggingface.co/datasets/allenai/sciq)
- **Hugging Face Tokenizers Library:** [huggingface.co/docs/tokenizers](https://huggingface.co/docs/tokenizers/index)

**Step-by-Step PowerShell Commands (Start From `mkdir`):**

```powershell
# 1. Create a fresh lab directory and clone the course repository
mkdir transformer-lab
cd transformer-lab
git clone https://github.com/WhiteCranee/transformers-from-scratch.git .

# 2. Create a local Python environment and install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Run Lab 0 on the included sample text file (pure-Python BPE + 4,096 vocab inspection)
python src/tokenizer_from_scratch.py

# 4. Drop in your own .txt file (or edit data/sample_corpus.txt) and train a custom tokenizer
python src/tokenizer_from_scratch.py --text-file data/sample_corpus.txt --vocab-size 512 --save-out data/my_bpe.json

# 5. Stream real English + STEM passages directly from Hugging Face and train live
python src/tokenizer_from_scratch.py --from-huggingface --vocab-size 1024 --save-out data/hf_bpe.json

# 6. Build the full zero-leak training corpus & 4,096-token vocabulary from Hugging Face
python src/dataset.py
```

## Summary

Modern Transformers begin every forward pass with two operations: subword tokenization (`text → integer IDs`) and row lookup in an embedding table (`IDs → vectors`). During training, words used in similar contexts receive similar gradient updates and move closer together in vector space.

**Next:** [Lesson 1: Inside One Forward Pass Across All 6 Layers](lesson1_six_layer_architecture.md)


<details>
<summary><strong>Lesson 0: Tokens & Embeddings — University / Formal Edition</strong></summary>

![Lesson 0 Cover](../assets/covers/lesson0_cover.png)

# Lesson 0: ByteLevel BPE Tokenization & Embedding Geometry (15.73M Modern Transformer)

*Empirical 384-D cosine matrices, embedding vectors, and PCA projections from a reproducible 6-layer Transformer (~1.4 GB memory).*

## 1. ByteLevel BPE Tokenization (`V = 4096`)

Current decoder-only LLMs convert raw UTF-8 text into subword token indices via ByteLevel BPE:

- High-frequency tokens (`" cat"`, `" warm"`, `" oxygen"`) map to single indices.
- Lower-frequency terms (`"Photosynthesis"`) split into subwords: `['P', 'h', 'ot', 'osy', 'nthesis', ' turns', ' sunlight', ' into', ' oxygen', '.']`.
- Full pure-Python BPE implementation and production `tokenizers` pipeline: [src/tokenizer_from_scratch.py](../src/tokenizer_from_scratch.py) and [src/dataset.py](../src/dataset.py).

## 2. Embedding Lookup & Gradient-Driven Geometry

Each index `i` retrieves row `E[i]` in `R^384` (initialized i.i.d. `~ N(0, 0.02)`). Measuring exact 384-D cosine similarity across 14 probe words shows how next-token training organizes the table:

- **Step 0 (random init):** near-orthogonal isotropic vectors (`cos(cat, dog) = -0.048`, `cos(girl, boy) = +0.043`).
- **Stage 1 (English-only pretraining, 0 STEM tokens):** tokens sharing distributional context align (`cos(cat, dog) = +0.449`, `cos(girl, boy) = +0.544`).
- **Unvisited token effect:** unseen STEM tokens (`"atom"`, `"oxygen"`) align at `cos = +0.992` in Stage 1 because weight decay and negative unembedding gradients shift unvisited tied rows in the same direction, then separate once STEM training runs in Stage 2B.

![Figure 1: ByteLevel BPE tokenization and embedding lookup](../assets/figures/figure1_tokens_embeddings.png)

*Figure 1: ByteLevel BPE tokenization, embedding table lookup `E[i]`, and measured 384-D embedding geometry (`src/dataset.py`, `src/model.py`).*

![Figure 1c: Real 3D unit-sphere PCA trajectory of 384-D embeddings during pretraining](../assets/figures/embedding_3d_pretrain.gif)

*Figure 1c: Real 3D unit-sphere PCA trajectory of L2-normalized `384`-D embeddings (`e / ||e||`) across 25 snapshots from Step 0 to Step 1,600.*

## 3. Reproducible Lab Setup (PowerShell + GitHub + Hugging Face)

- **Repository & Lab Scripts:** [WhiteCranee/transformers-from-scratch](https://github.com/WhiteCranee/transformers-from-scratch) · [src/tokenizer_from_scratch.py](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/tokenizer_from_scratch.py) · [data/sample_corpus.txt](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/data/sample_corpus.txt) · [data/tokenizer.json](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/data/tokenizer.json)
- **Hugging Face Sources:** [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (English), [allenai/sciq](https://huggingface.co/datasets/allenai/sciq) (STEM), and [Hugging Face Tokenizers](https://huggingface.co/docs/tokenizers/index).

```powershell
mkdir transformer-lab; cd transformer-lab
git clone https://github.com/WhiteCranee/transformers-from-scratch.git .
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt
python src/tokenizer_from_scratch.py --text-file data/sample_corpus.txt --vocab-size 512 --save-out data/my_bpe.json
python src/tokenizer_from_scratch.py --from-huggingface --vocab-size 1024 --save-out data/hf_bpe.json
```

**Next:** [Lesson 1: Forward-Pass Mechanics](lesson1_six_layer_architecture.md)

</details>


---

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


<details>
<summary><strong>Lesson 1: 6-Layer Architecture — University / Formal Edition</strong></summary>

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


---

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


<details>
<summary><strong>Lesson 2: Pretraining Loop — University / Formal Edition</strong></summary>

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


---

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


<details>
<summary><strong>Lesson 3: Continual STEM + Replay & KL — University / Formal Edition</strong></summary>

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


---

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


<details>
<summary><strong>Lesson 4: Post-Training (SFT) — University / Formal Edition</strong></summary>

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
