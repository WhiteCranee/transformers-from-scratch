"""Builds the Bissolux-Covered, Vaswani-Paper-Diagrammed, Neutral Chrome Course (`web/index.html`),
Lesson-by-Lesson Markdown Articles with Inline Media (`articles/lesson0..4.md` + `x_articles_all_lessons.md`),
and `README.md` directly from measured telemetry (`export/teacher_studio_data.json` + `export/teacher_xray_data.json`).

Permanent Course Visual & Editorial Standards:
  1. Neutral, Mechanistic Teaching Only: Teach modern Transformer mechanics as they run today
     (ByteLevel BPE, RoPE, RMSNorm, Causal Attention, SwiGLU, Cross-Entropy, Replay+KL, SFT).
  2. Built for Everyone (Hardware-Agnostic): ~1.4 GB footprint runnable on any laptop, CPU, or GPU.
  3. Cover Images ONLY (`assets/covers/*.png`): Pure text-free Bissolux architectural studio art
     (porcelain white #F8FAFF, frosted glass, cobalt #245BF1, periwinkle violet #6D5CE7).
  4. All Architecture, Code & Data Visualizations (`assets/figures/*.png` + interactive course):
     Strictly Vaswani et al. (2017) academic paper style — pure white paper (#FFFFFF), crisp black
     ink lines/arrows (#111827), soft academic pastel blocks, and classic serif "Figure N:" captions.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from generate_covers import COVER_ITEMS, get_cover_data_uris, list_existing_covers  # noqa: E402
from render_paper_figures import FIGURE_ITEMS, get_figure_data_uris, render_all_figures  # noqa: E402

TEACHER_DIR = SRC_DIR.parent
FIG_DIR = TEACHER_DIR / "assets" / "figures"
GIF_FILES = [
    "embedding_3d_pretrain.gif",
    "lesson1_attention_and_swiglu.gif",
    "lesson1_forward_pass_flow.gif",
    "lesson2_pretraining_live.gif",
    "lesson3_forgetting_vs_replay.gif",
    "embedding_3d_continual_stem.gif",
    "lesson4_sft_mask_and_lens.gif",
]
EXTRA_FIG_FILES = [
    "figure2d_acronyms_part1.png",
    "figure2e_acronyms_part2.png",
    "figure6_training_acronyms.png",
]


def get_gif_data_uris() -> dict[str, str]:
    """Map each animated GIF filename to an offline base64 data URI."""
    uris: dict[str, str] = {}
    for fname in GIF_FILES:
        p = FIG_DIR / fname
        if p.is_file():
            uris[fname] = "data:image/gif;base64," + base64.b64encode(p.read_bytes()).decode("ascii")
    return uris


def get_extra_figure_data_uris() -> dict[str, str]:
    """Map each visual acronym guide PNG filename to an offline base64 data URI."""
    uris: dict[str, str] = {}
    for fname in EXTRA_FIG_FILES:
        p = FIG_DIR / fname
        if p.is_file():
            uris[fname] = "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")
    return uris
EXPORT_PATH = TEACHER_DIR / "export" / "teacher_studio_data.json"
XRAY_PATH = TEACHER_DIR / "export" / "teacher_xray_data.json"
WEB_OUT = TEACHER_DIR / "web" / "index.html"
ARTICLES_DIR = TEACHER_DIR / "articles"
ARTICLES_OUT = ARTICLES_DIR / "x_articles_all_lessons.md"
README_OUT = TEACHER_DIR / "README.md"

LESSON_META = [
    {
        "id": "0",
        "slug": "lesson0_tokens_and_embeddings.md",
        "short": "Lesson 0: Tokens & Embeddings",
        "cover": "lesson0_cover.png",
        "figure": "figure1_tokens_embeddings.png",
        "fig_caption": "Figure 1: ByteLevel BPE tokenization, embedding table lookup E[i], and measured 384-D embedding geometry.",
        "gifs": [
            {
                "file": "embedding_3d_pretrain.gif",
                "label": "Animated 3D GIF · Pretraining Motion (Figure 1c)",
                "caption": "Figure 1c: Real 3D unit-sphere PCA trajectory of 384-D embeddings during scratch pretraining (Step 0 to Step 1,600).",
            },
        ],
    },
    {
        "id": "1",
        "slug": "lesson1_six_layer_architecture.md",
        "short": "Lesson 1: 6-Layer Architecture",
        "cover": "lesson1_cover.png",
        "figure": "figure2_modern_transformer_arch.png",
        "fig_caption": "Figure 2: Modern Pre-Norm 6-layer decoder, Causal Attention & SwiGLU sub-layers, and measured Logit Lens readout.",
        "extra_figures": [
            {
                "file": "figure2d_acronyms_part1.png",
                "label": "Visual Acronym Guide · Part 1 (Vectors, RMSNorm, Q/K/V, RoPE)",
                "caption": "Figure 2d: Visual plain-English guide to Lesson 1 terms (Part 1).",
            },
            {
                "file": "figure2e_acronyms_part2.png",
                "label": "Visual Acronym Guide · Part 2 (Mask, Softmax, MLP, SwiGLU, Lens)",
                "caption": "Figure 2e: Visual plain-English guide to Lesson 1 terms (Part 2).",
            },
        ],
        "gifs": [
            {
                "file": "lesson1_attention_and_swiglu.gif",
                "label": "Animated GIF · 6-Step Acronym & Block Walkthrough (Figure 2c)",
                "caption": "Figure 2c: Plain-English 6-step walkthrough of every operation and acronym inside one modern Transformer block.",
            },
            {
                "file": "lesson1_forward_pass_flow.gif",
                "label": "Animated GIF · 6-Layer Forward Pass Flow (Figure 2b)",
                "caption": "Figure 2b: Real 6-layer forward pass on 'Plants use sunlight to make ___' showing live attention arcs and Logit Lens guesses.",
            },
        ],
    },
    {
        "id": "2",
        "slug": "lesson2_pretraining_loop.md",
        "short": "Lesson 2: Pretraining Loop",
        "cover": "lesson2_cover.png",
        "figure": "figure3_pretraining_loop.png",
        "fig_caption": "Figure 3: Autoregressive pretraining loop, held-out English vs. STEM BPB curves, and relative weight movement.",
        "extra_figures": [
            {
                "file": "figure6_training_acronyms.png",
                "label": "Visual Training Acronym Guide (Loss, BPB/PPL, AdamW, KL, SFT Mask)",
                "caption": "Figure 6: Visual plain-English guide to training acronyms across Lessons 2–4.",
            },
        ],
        "gifs": [
            {
                "file": "lesson2_pretraining_live.gif",
                "label": "Animated GIF · Live 1,600-Step Pretraining Loop & BPB Drop (Figure 3c)",
                "caption": "Figure 3c: Real 1,600-step scratch pretraining loop — English BPB drops 3.05 to 0.73 while unseen STEM stays near 2.90.",
            },
        ],
    },
    {
        "id": "3",
        "slug": "lesson3_continual_replay_kl.md",
        "short": "Lesson 3: Continual STEM + Replay & KL",
        "cover": "lesson3_cover.png",
        "figure": "figure4_continual_replay_kl.png",
        "fig_caption": "Figure 4: Continual pretraining graphs, held-out BPB trajectories, and per-layer L2 weight drift.",
        "gifs": [
            {
                "file": "lesson3_forgetting_vs_replay.gif",
                "label": "Animated GIF · Stage 2A Forgetting vs. Stage 2B Replay + KL Race (Figure 4d)",
                "caption": "Figure 4d: Controlled A/B race — isolated STEM training forgets English 13× while Replay + KL keeps both domains.",
            },
            {
                "file": "embedding_3d_continual_stem.gif",
                "label": "Animated 3D GIF · Stage 2B Replay + KL Displacement (Figure 4c)",
                "caption": "Figure 4c: Real 3D embedding displacement from Stage 1 during continual STEM + Replay & KL (Step 0 to Step 600).",
            },
        ],
    },
    {
        "id": "4",
        "slug": "lesson4_posttraining_sft.md",
        "short": "Lesson 4: Post-Training (SFT)",
        "cover": "lesson4_cover.png",
        "figure": "figure5_sft_completion_mask.png",
        "fig_caption": "Figure 5: Completion-only SFT masking, Base vs. SFT Logit Lens, and 5-stage evaluation summary.",
        "gifs": [
            {
                "file": "lesson4_sft_mask_and_lens.gif",
                "label": "Animated GIF · SFT −100 Mask Scanner & Base vs. SFT Logit Lens (Figure 5c)",
                "caption": "Figure 5c: Completion-only −100 SFT mask and Stage 2B vs. Stage 3 Logit Lens locking onto 'Photosynthesis' at Layer 2.",
            },
        ],
    },
]


def build_articles_dict(d: dict, xr: dict) -> dict:
    """Return structured articles with real Markdown PNG embeds (relative to `teacher/articles/`)."""
    s0 = d["stages"]["step0_random"]
    s1 = d["stages"]["stage1_english"]
    s2a = d["stages"]["stage2a_stem_naive"]
    s2b = d["stages"]["stage2b_stem_clean"]
    s3 = d["stages"]["stage3_posttrain_sft"]
    cfg = d["model_config"]

    def qa_map(stage):
        return {r["question"]: r["output"] for r in stage["qa_samples"]}

    q1 = qa_map(s1)
    q2b = qa_map(s2b)
    q3 = qa_map(s3)

    def cos_pair(stage_key: str, w1: str, w2: str) -> float:
        ex = xr["embedding_xray"][stage_key]
        return ex["cosine_matrix"][ex["words"].index(w1)][ex["words"].index(w2)]

    cd0, cd1 = cos_pair("step0_random", "cat", "dog"), cos_pair("stage1_english", "cat", "dog")
    gb0, gb1 = cos_pair("step0_random", "girl", "boy"), cos_pair("stage1_english", "girl", "boy")

    def avg_layer_drift(key: str) -> tuple[float, float]:
        rows = xr["drifts"][key]
        return rows[0]["total_pct"], sum(r["total_pct"] for r in rows[1:]) / 6.0

    pre_e, pre_l = avg_layer_drift("pretrain_s0_to_s1")
    naiv_e, naiv_l = avg_layer_drift("naive_s1_to_s2a")
    cln_e, cln_l = avg_layer_drift("clean_s1_to_s2b")
    sft_e, sft_l = avg_layer_drift("sft_s2b_to_s3")

    s3_lens = xr["traces"]["stage3_posttrain_sft"]["qa_photo"]["logit_lens"]
    s2b_lens = xr["traces"]["stage2b_stem_clean"]["qa_photo"]["logit_lens"]
    s3_l2_p = s3_lens[3]["top"][0]["p"] * 100.0
    s3_l5_p = s3_lens[-1]["top"][0]["p"] * 100.0
    s2b_l5_tok = s2b_lens[-1]["top"][0]["tok"]
    s2b_l5_p = s2b_lens[-1]["top"][0]["p"] * 100.0

    return {
        "0": {
            "title_kids": "Lesson 0: How Modern Transformers Turn Text Into Vectors",
            "title_uni": f"Lesson 0: ByteLevel BPE Tokenization & Embedding Geometry ({cfg['params_m']}M Modern Transformer)",
            "kids": f"""![Lesson 0 Cover](../assets/covers/lesson0_cover.png)

# Lesson 0: How Modern Transformers Turn Text Into Vectors

*Step-by-step tokenization and embedding lookup measured directly from a reproducible {cfg['params_m']}M model (~1.4 GB memory).*

## 1. Step 1 Today: ByteLevel BPE Tokenization

Modern language models do not read characters one by one. First, a ByteLevel BPE tokenizer splits text into common pieces (tokens) and maps each piece to an integer ID from `0` to `{cfg['vocab_size'] - 1}`:

- `"The cat sat on the warm mat."` → `{d['tokenizer_demos'][0]['ids']}`
- `"Photosynthesis turns sunlight into oxygen."` → `{d['tokenizer_demos'][1]['ids']}`

Frequent words like `" cat"` become a single ID. Longer, rarer terms like `"Photosynthesis"` split into multiple subword IDs. Read and run the complete pure-Python + production ByteLevel BPE walkthrough in [src/tokenizer_from_scratch.py](../src/tokenizer_from_scratch.py) (trained vocabulary: [data/tokenizer.json](../data/tokenizer.json)).

## 2. Step 2 Today: Embedding Table Lookup

Each token ID selects one row of `{cfg['d_model']}` floating-point numbers from an embedding table `E` (shape `{cfg['vocab_size']} × {cfg['d_model']}`).

**At Step 0 (random initialization):** each row holds small random numbers.

- `cos("cat", "dog") = {cd0:+.2f}`
- `cos("girl", "boy") = {gb0:+.2f}`

**After 1,600 next-token training steps on English stories (no STEM text):**

- `cos("cat", "dog")` moves to `{cd1:+.2f}`
- `cos("girl", "boy")` moves to `{gb1:+.2f}`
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
.\\.venv\\Scripts\\Activate.ps1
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

**Next:** [Lesson 1: Inside One Forward Pass Across All 6 Layers](lesson1_six_layer_architecture.md)""",
            "uni": f"""![Lesson 0 Cover](../assets/covers/lesson0_cover.png)

# Lesson 0: ByteLevel BPE Tokenization & Embedding Geometry ({cfg['params_m']}M Modern Transformer)

*Empirical 384-D cosine matrices, embedding vectors, and PCA projections from a reproducible {cfg['layers']}-layer Transformer (~1.4 GB memory).*

## 1. ByteLevel BPE Tokenization (`V = {cfg['vocab_size']}`)

Current decoder-only LLMs convert raw UTF-8 text into subword token indices via ByteLevel BPE:

- High-frequency tokens (`" cat"`, `" warm"`, `" oxygen"`) map to single indices.
- Lower-frequency terms (`"Photosynthesis"`) split into subwords: `{d['tokenizer_demos'][1]['tokens']}`.
- Full pure-Python BPE implementation and production `tokenizers` pipeline: [src/tokenizer_from_scratch.py](../src/tokenizer_from_scratch.py) and [src/dataset.py](../src/dataset.py).

## 2. Embedding Lookup & Gradient-Driven Geometry

Each index `i` retrieves row `E[i]` in `R^{cfg['d_model']}` (initialized i.i.d. `~ N(0, 0.02)`). Measuring exact 384-D cosine similarity across 14 probe words shows how next-token training organizes the table:

- **Step 0 (random init):** near-orthogonal isotropic vectors (`cos(cat, dog) = {cd0:+.3f}`, `cos(girl, boy) = {gb0:+.3f}`).
- **Stage 1 (English-only pretraining, 0 STEM tokens):** tokens sharing distributional context align (`cos(cat, dog) = {cd1:+.3f}`, `cos(girl, boy) = {gb1:+.3f}`).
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
python -m venv .venv; .\\.venv\\Scripts\\Activate.ps1; pip install -r requirements.txt
python src/tokenizer_from_scratch.py --text-file data/sample_corpus.txt --vocab-size 512 --save-out data/my_bpe.json
python src/tokenizer_from_scratch.py --from-huggingface --vocab-size 1024 --save-out data/hf_bpe.json
```

**Next:** [Lesson 1: Forward-Pass Mechanics](lesson1_six_layer_architecture.md)""",
        },
        "1": {
            "title_kids": "Lesson 1: Inside a Modern Transformer — Every Acronym & Step Explained Simply",
            "title_uni": "Lesson 1: Forward-Pass Mechanics — RMSNorm, RoPE Causal Attention, SwiGLU & Logit Lens",
            "kids": f"""![Lesson 1 Cover](../assets/covers/lesson1_cover.png)

# Lesson 1: Inside a Modern Transformer — Every Acronym & Step Explained Simply

*A plain-English, zero-mystery tour of what actually happens inside a 6-layer Transformer when it reads `"Plants use sunlight to make ___"` and predicts `"food"`.*

## 1. The Big Picture: Just Two Jobs Repeated 6 Times

At the end of Lesson 0, every token in `"Plants use sunlight to make"` has been converted into a list of `{cfg['d_model']}` decimal numbers (called a **vector**).

A modern Transformer passes those vectors up through a stack of identical **blocks** (6 blocks in our teaching model; 24 to 128 blocks in larger models). Think of the main wire running vertically through the stack as a **conveyor belt** (called the **residual stream**):

- **Job 1 — Talk Sideways to Earlier Words (Causal Self-Attention):** Each word looks backward at earlier words in the sentence and copies helpful clues onto its own vector (for example, `"make"` pulls context from `"sunlight"` and `"Plants"`).
- **Job 2 — Process Each Word on Its Own (SwiGLU MLP):** Now that `"make"` carries those clues, it passes through learned weight tables independently (no talking to other words) to refine its vector toward the right next word.

Notice the key trick: neither job erases the conveyor belt. Each job simply **adds** a small update (`x = x + update`) onto what was already there. After repeating those two jobs 6 times, a final scoring step compares the finished vector against all `{cfg['vocab_size']:,}` vocabulary words and outputs probabilities.

![Figure 2: Modern Pre-Norm 6-layer decoder architecture](../assets/figures/figure2_modern_transformer_arch.png)

*Figure 2: Modern Pre-Norm 6-layer decoder (left), Causal Attention & SwiGLU sub-layers (center), and measured Logit Lens readout (right).*

## 2. Visual Acronym Guide — Part 1 (Vectors, Residual Stream, RMSNorm, Q/K/V & RoPE)

Every scary acronym below is just a simple picture. Look at each mini-diagram first, then skim the one-line analogy:

![Figure 2d: Visual plain-English guide to Lesson 1 terms Part 1](../assets/figures/figure2d_acronyms_part1.png)

*Figure 2d: Visual guide to Vector & Forward Pass, Residual Stream (`x + Δ`), `RMSNorm`, `Q/K/V`, Dot Product & 6 Heads, and `RoPE`.*

- **1. Vector (`d = {cfg['d_model']}`) & Forward Pass:** A token's list of `{cfg['d_model']}` numbers riding an elevator bottom-to-top once to predict the next word (weights stay frozen).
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
- **11. Tied Output Head (`Eᵀ`):** Reusing the exact same `{cfg['vocab_size']:,} × {cfg['d_model']}` dictionary from Lesson 0 in reverse at the top of Layer 5 to score every candidate next word.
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
.\\.venv\\Scripts\\Activate.ps1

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

**Previous:** [Lesson 0: Tokens & Embeddings](lesson0_tokens_and_embeddings.md) · **Next:** [Lesson 2: Pretraining From Scratch](lesson2_pretraining_loop.md)""",
            "uni": f"""![Lesson 1 Cover](../assets/covers/lesson1_cover.png)

# Lesson 1: Forward-Pass Mechanics — RMSNorm, RoPE Causal Attention, SwiGLU & Logit Lens

*Layer-by-layer mechanistic telemetry from a {cfg['params_m']}M Pre-Norm decoder-only Transformer (6L, `d={cfg['d_model']}`, 6 heads, RoPE, SwiGLU).*

## 1. Pre-Norm Residual Block Architecture (`src/model.py`)

Each layer `l ∈ {{0..5}}` applies two additive residual updates over `x ∈ R^(T × {cfg['d_model']})`:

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

**Previous:** [Lesson 0: Tokens & Embeddings](lesson0_tokens_and_embeddings.md) · **Next:** [Lesson 2: Scratch Pretraining](lesson2_pretraining_loop.md)""",
        },
        "2": {
            "title_kids": "Lesson 2: Pretraining From Scratch — How a Model Learns From Fill-in-the-Blank Quizzes",
            "title_uni": "Lesson 2: Scratch Pretraining on Topic A (Pure English) — Cross-Entropy, Probabilities & Weight Displacement",
            "kids": f"""![Lesson 2 Cover](../assets/covers/lesson2_cover.png)

# Lesson 2: Pretraining From Scratch — How a Model Learns From Fill-in-the-Blank Quizzes

*Starting from pure random numbers (Step 0), we run 1,600 simple fill-in-the-blank training steps on everyday English stories (~1.4 GB memory) and watch coherent language emerge.*

## 1. Visual Guide to Every Training Acronym (Lessons 2–4)

Before looking at any curves, scan this 6-panel visual cheat sheet so **Cross-Entropy Loss**, **BPB**, **PPL**, **Gradient & AdamW**, **Catastrophic Forgetting**, **Replay + KL**, and **SFT `−100` Mask** make instant visual sense:

![Figure 6: Visual plain-English guide to training acronyms](../assets/figures/figure6_training_acronyms.png)

*Figure 6: Visual plain-English guide to every training and post-training acronym used across Lessons 2, 3, and 4 (`src/render_visual_acronyms.py`).*

## 2. How Pretraining Actually Works (Giant Fill-in-the-Blank Quiz)

At **Step 0**, all `{cfg['params']:,}` weights inside our 6-layer Transformer are small random numbers — so it only outputs gibberish (`"{s0['english_samples'][0]['output'][:40]}..."`).

To train it, we simply repeat **four steps 1,600 times** on 22,000 English stories from [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (with every science word removed):

1. **Guess the next word (Forward Pass):** Feed `16` short stories (`256` tokens each) through all 6 layers and guess the next token at every position.
2. **Score the surprise (Cross-Entropy Loss):** Compare every guess against the real next word in the story — guessing the true word at `90%` gives a tiny penalty (`0.11`), while guessing at `1%` gives a huge penalty (`4.61`).
3. **Find which weights to nudge (Backprop / Gradient):** Calculus traces backward from the penalty to measure whether nudging each weight slightly up or down lowers the loss.
4. **Take one small step downhill (AdamW Optimizer):** Nudge all `{cfg['params']:,}` weights a tiny fraction downhill (controlled by the Learning Rate, `LR`).

![Figure 3c: Real 1,600-step scratch pretraining loop and BPB drop](../assets/figures/lesson2_pretraining_live.gif)

*Figure 3c: Live 1,600-step scratch pretraining loop — English BPB drops from `3.05 → 0.73` while unseen STEM stays near `2.90`.*

## 3. Reading the Real Scoreboard: Trained English vs. Unseen STEM

After 1,600 fill-in-the-blank rounds on English stories alone:

- **English Perplexity (`PPL` — how many words it's torn between):** plunges from **`{s0['english_val']['ppl']:.0f}`** (clueless) down to **`{s1['english_val']['ppl']:.1f}`** (sharp)! English `BPB` (compression per letter, lower = better) drops `{s0['english_val']['bpb']} → {s1['english_val']['bpb']}`.
- **How much did the weights move?** Embeddings moved `{pre_e:.0f}%` from Step 0, and Layers 0–5 averaged `{pre_l:.0f}%`.
- **On an unseen English story prompt (`"...a little girl named Lily found a"`):** Step 0 prints `"{s0['english_samples'][0]['output'][:40]}..."`, while Stage 1 writes fluent English: `"{s1['english_samples'][0]['output'][:105]}"` (top guesses: `" big"` `9.8%`, `" shiny"` `9.1%`).
- **On an unseen STEM prompt (`"Photosynthesis is the process plants use to"`):** Because science was excluded from Stage 1, STEM `BPB` stays stuck near `{s1['stem_val']['bpb']}` (`SciQ-200 = {s1['sciq_mc_200']['acc_pct']}%`, equal to random 4-way guessing) and Stage 1 answers in story style: `"{s1['stem_base_samples'][0]['output']}"`!

![Figure 3: Autoregressive pretraining loop and held-out BPB](../assets/figures/figure3_pretraining_loop.png)

*Figure 3: Static summary of the pretraining loop (left), held-out English vs. STEM BPB curves (top right), and relative weight movement (bottom right).*

## 4. Hands-On PowerShell Lab 2: Watch Loss Drop Live on Your Machine

Run the 1-second Lab 2 mini-trainer first (zero GPU or downloads needed), then optionally run the full 5-stage dataset and trainer from [src/train_all_stages.py](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/train_all_stages.py):

```powershell
# Inside your transformer-lab folder from Lesson 0:
.\\.venv\\Scripts\\Activate.ps1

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

**Previous:** [Lesson 1: Inside a Modern Transformer](lesson1_six_layer_architecture.md) · **Next:** [Lesson 3: Continual STEM + Replay & KL](lesson3_continual_replay_kl.md)""",
            "uni": f"""![Lesson 2 Cover](../assets/covers/lesson2_cover.png)

# Lesson 2: Scratch Pretraining on Topic A (Pure English) — Cross-Entropy, Probabilities & Weight Displacement

*Reproducible 1,600-step pretraining on 4.25M clean English tokens (0 STEM keywords) in ~1.4 GB memory.*

## 1. Optimization Setup

- **Objective:** Autoregressive negative log-likelihood `L = -(1/T) sum_t log p_theta(x_t | x_<t)`, reported in UTF-8 Bits-Per-Byte (`BPB = NLL / (ln 2 * bytes)`).
- **Optimizer:** AdamW with warmup + cosine learning-rate schedule, `B=16`, `T=256`, BF16 mixed precision (`src/train_all_stages.py`).

## 2. Exact Held-Out Measurements (Step 0 → Stage 1)

- **English Val BPB:** `{s0['english_val']['bpb']} → {s1['english_val']['bpb']}` (`PPL {s0['english_val']['ppl']:.1f} → {s1['english_val']['ppl']:.1f}`).
- **STEM Val BPB:** `{s0['stem_val']['bpb']} → {s1['stem_val']['bpb']}` (`PPL {s0['stem_val']['ppl']:.1f} → {s1['stem_val']['ppl']:.1f}`).
- **Official Held-Out SciQ-200 MC:** `{s1['sciq_mc_200']['acc_pct']}%` (4-option uniform baseline = `25.0%`).
- **Relative L2 displacement `||W_1 - W_0|| / ||W_0||`:** Embedding = `{pre_e:.1f}%`, Layers 0–5 mean = `{pre_l:.1f}%`.

![Figure 3c: Real 1,600-step scratch pretraining loop and BPB drop](../assets/figures/lesson2_pretraining_live.gif)

*Figure 3c: Animated 1,600-step scratch pretraining loop and held-out BPB curves.*

![Figure 3: Autoregressive pretraining loop and held-out BPB](../assets/figures/figure3_pretraining_loop.png)

*Figure 3: Autoregressive pretraining loop (left), held-out English vs. STEM BPB curves (top right), and relative weight movement (bottom right).*

## 3. Distribution Fit & Out-of-Domain Prior

On `"Once upon a time, a little girl named Lily found a"`, top-token probability concentrates on story adjectives (`' big'` `9.8%`, `' shiny'` `9.1%`, `' toy'` `3.0%`). On the unseen STEM prefix `"Photosynthesis is the process plants use to"`, the model samples from its English story prior (`"{s1['stem_base_samples'][0]['output']}"`).

```powershell
python src/lab_training_demos.py --lesson 2
python src/train_all_stages.py
```

**Previous:** [Lesson 1: Forward-Pass Mechanics](lesson1_six_layer_architecture.md) · **Next:** [Lesson 3: Continual Pretraining](lesson3_continual_replay_kl.md)""",
        },
        "3": {
            "title_kids": "Lesson 3: Continual Pretraining — How to Teach Science Without Erasing English",
            "title_uni": "Lesson 3: Continual Pretraining on Topic B (STEM) — Isolated Fine-Tuning vs. Replay + KL Regularization",
            "kids": f"""![Lesson 3 Cover](../assets/covers/lesson3_cover.png)

# Lesson 3: Continual Pretraining — How to Teach Science Without Erasing English

*Imagine cramming physics notes onto the same small whiteboard that already holds your English notes. Starting from identical Stage 1 weights, we run a head-to-head race to show why naive training erases old skills — and how Replay + a KL bungee cord fixes it.*

## 1. The Head-to-Head Race: Isolated STEM (Run 2A) vs. Replay + KL (Run 2B)

Both experiments start from the **exact same Stage 1 checkpoint** (fluent English, `PPL = {s1['english_val']['ppl']:.1f}`, zero science) and train on 11,800 science passages from [allenai/sciq](https://huggingface.co/datasets/allenai/sciq) (strictly excluding the held-out test set):

- **Run 2A (100% STEM Only — No Protection):** Every batch is 100% science. STEM improves fast (`BPB {s1['stem_val']['bpb']} → {s2a['stem_val']['bpb']}`), **BUT English Perplexity explodes 13× (`{s1['english_val']['ppl']:.1f} → {s2a['english_val']['ppl']:.1f}`)**! Why? All words share the same weight matrices (`+38.4%` drift), so big science updates overwrite English grammar. On Lily's story prompt, Run 2A breaks into loops: `"{s2a['english_samples'][0]['output'][:90]}"` — this is called **Catastrophic Forgetting**.
- **Run 2B (65% STEM + 35% English Replay + KL Bungee Cord):** We mix **35% English stories** back into every batch (*Replay*) AND attach a **KL Anchor** (a mathematical bungee cord that penalizes the model if its English predictions drift far from a frozen copy of Stage 1). Result: STEM improves (`BPB {s1['stem_val']['bpb']} → {s2b['stem_val']['bpb']}`), **AND English Perplexity stays rock-solid (`{s1['english_val']['ppl']:.1f} → {s2b['english_val']['ppl']:.2f}`)**! Lily's story stays fluent: `"{s2b['english_samples'][0]['output'][:105]}"`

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
.\\.venv\\Scripts\\Activate.ps1

# 1. Watch Catastrophic Forgetting vs. Replay + KL live on a tiny shared network (<1 second)
python src/lab_training_demos.py --lesson 3

# 2. See Stage 2A forget English vs. Stage 2B stay fluent on our real 15.73M checkpoints
python src/chat_compare.py --prompt "Once upon a time, a little girl named Lily found a"
```

- **Instant PyTorch Lab 3 code:** [src/lab_training_demos.py](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/lab_training_demos.py)
- **Full Stage 2A / 2B code:** [src/train_all_stages.py](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/train_all_stages.py)

## Summary

Training on a new topic alone overwrites old shared weights (**Catastrophic Forgetting**). Mixing in **35% Replay** of old data plus a **KL Anchor** against the previous checkpoint lets the model move STEM weights freely while holding earlier English skills steady.

**Previous:** [Lesson 2: Pretraining From Scratch](lesson2_pretraining_loop.md) · **Next:** [Lesson 4: Post-Training (SFT)](lesson4_posttraining_sft.md)""",
            "uni": f"""![Lesson 3 Cover](../assets/covers/lesson3_cover.png)

# Lesson 3: Continual Pretraining on Topic B (STEM) — Isolated Fine-Tuning vs. Replay + KL Regularization

*Computational graphs, held-out BPB curves, and per-layer L2 parameter drift comparing Stage 2A (STEM only) against Stage 2B (Replay + KL).*

## 1. Controlled A/B From Identical Stage 1 Weights

Both runs train on 1.60M clean STEM tokens (`allenai/sciq` train split, asserted 0% overlap with held-out `allenai/sciq` test split):

- **Arm 2A (Isolated STEM, 450 steps, `lr=5e-4`):** Eng BPB `{s1['english_val']['bpb']} → {s2a['english_val']['bpb']}` (`PPL {s2a['english_val']['ppl']:.1f}`, 13× increase), STEM BPB `{s1['stem_val']['bpb']} → {s2a['stem_val']['bpb']}`, `SciQ-200 = {s2a['sciq_mc_200']['acc_pct']}%`.
- **Arm 2B (Replay + KL, 600 steps):** minimizes `L = L_stem + 0.65·L_eng + 0.15·KL(p_stage1 || p_theta)` on mixed `62%` STEM / `38%` English batches → Eng BPB = `{s2b['english_val']['bpb']}` (`PPL {s2b['english_val']['ppl']:.2f}`), STEM BPB = `{s2b['stem_val']['bpb']}`.

## 2. Measured Per-Layer Weight Drift (`||W_new - W_stage1|| / ||W_stage1||`)

- **Arm 2A drift:** Embed = `{naiv_e:.1f}%`, Layers 0–5 mean = `{naiv_l:.1f}%`.
- **Arm 2B drift:** Embed = `{cln_e:.1f}%` (2.1× lower), Layers 0–5 mean = `{cln_l:.1f}%` (1.7× lower), retaining the English top-k distribution (`' big'` `12.8%`, `' shiny'` `9.4%`).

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

**Previous:** [Lesson 2: Scratch Pretraining](lesson2_pretraining_loop.md) · **Next:** [Lesson 4: Supervised Fine-Tuning (SFT)](lesson4_posttraining_sft.md)""",
        },
        "4": {
            "title_kids": "Lesson 4: Post-Training (SFT) — Turning a Text Completer Into a Q&A Model",
            "title_uni": "Lesson 4: Supervised Fine-Tuning (SFT) — Completion-Only Loss Masking & Layer-2 Logit Lens",
            "kids": f"""![Lesson 4 Cover](../assets/covers/lesson4_cover.png)

# Lesson 4: Post-Training (SFT) — Turning a Text Completer Into a Q&A Model

*After Lesson 3, our Stage 2B model knows both English stories and science facts — yet if you ask it a direct question, it fails to answer cleanly. Here is the simple trick called Supervised Fine-Tuning (SFT) that turns a base model into a clean Q&A model.*

## 1. The Problem: A Base Model Only Knows How to Continue Text

Pretraining only taught our Stage 2B model to finish documents — NOT to stop and answer a user's question. Look what happens when we ask Stage 2B directly:

- `"Question: What is photosynthesis? Answer:"` → `"{q2b['What is photosynthesis?']}"`
- `"Question: What is gravity? Answer:"` → `"{q2b['What is gravity?']}"`

It is not missing science knowledge — it just does not recognize the `Question: ... Answer:` format yet!

## 2. The Fix: SFT With Completion-Only Loss Masking (`−100`)

Think of **Supervised Fine-Tuning (SFT)** like grading a written exam: **a teacher only grades your written answer — never the question printed at the top of the page.**

In [src/polish_stage3_sft.py](https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/polish_stage3_sft.py), we feed `Question: ... Answer: ... <|eos|>` pairs into the exact same training loop, with one key rule:

- **Every Question token gets target label `−100`:** PyTorch skips `−100` (`0.000` loss, `0.000` gradient), so the model never wastes capacity memorizing user questions.
- **Only the Answer tokens + `<|eos|>` (End-of-Sequence stop token) get graded:** The model learns *how* to answer clearly and *when* to stop talking!
- **Balanced mixture + `0.25×` English replay:** We balance explanatory science answers, factual SciQ items, and everyday English Q&A so the model keeps fluent English (`PPL = {s3['english_val']['ppl']:.1f}`) while nudging weights gently (`{sft_l:.1f}%` mean layer drift vs `{pre_l:.0f}%` during scratch pretraining).

![Figure 5c: Completion-only -100 SFT mask and Base vs SFT Logit Lens](../assets/figures/lesson4_sft_mask_and_lens.gif)

*Figure 5c: Watch the `−100` exam-grading scanner skip Question tokens and train Answer + `<eos>` (top), while Stage 3's Logit Lens locks onto `"P"` (start of `"Photosynthesis"`) at Layer 2 (`47.7% → 99.2%`, bottom).*

![Figure 5: Completion-only SFT masking and Logit Lens](../assets/figures/figure5_sft_completion_mask.png)

*Figure 5: Static summary of completion-only SFT masking (top), Base vs. SFT Logit Lens (bottom left), and 5-stage evaluation scoreboard (bottom right).*

## 3. Real Stage 3 Answers After Post-Training

Compare Stage 2B (`"a."`) against Stage 3 on the exact same questions:

- `"What is photosynthesis?"` → `"{q3['What is photosynthesis?']}"`
- `"What is gravity?"` → `"{q3['What is gravity?']}"`
- `"What is an atom?"` → `"{q3['What is an atom?']}"`
- **Official Held-Out SciQ-200:** climbs from `{s1['sciq_mc_200']['acc_pct']}%` (Stage 1) → **`{s3['sciq_mc_200']['acc_pct']}%`** (Stage 3), while English Val PPL remains fluent at **`{s3['english_val']['ppl']:.1f}`**.

## 4. Hands-On PowerShell Lab 4: Verify `-100` Masking & Chat With All 5 Models Live!

Run Lab 4 to see exact `0.0000` gradients on Question tokens in 1 second, then chat live with all 5 progressive checkpoints side by side:

```powershell
# Inside your transformer-lab folder from Lesson 0:
.\\.venv\\Scripts\\Activate.ps1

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

**Previous:** [Lesson 3: Continual STEM + Replay & KL](lesson3_continual_replay_kl.md) · **Index:** [All Lessons](README.md)""",
            "uni": f"""![Lesson 4 Cover](../assets/covers/lesson4_cover.png)

# Lesson 4: Supervised Fine-Tuning (SFT) — Completion-Only Loss Masking & Layer-2 Logit Lens

*Comparing Stage 2B (Base) against Stage 3 (SFT) across 6-layer Logit Lens trajectories, parameter drift, and held-out evaluations.*

## 1. Completion-Only Cross-Entropy Objective

During SFT (`src/polish_stage3_sft.py`), prompt tokens (`Question: q\\nAnswer:`) are assigned target index `y_t = -100` so cross-entropy computes gradients exclusively over completion tokens `p_theta(a_t | q, a_<t)`, paired with a `0.25×` English LM replay regularizer.

## 2. Data Mixture Balance & Logit Lens Comparison

Balancing explanatory STEM Q&A, factual SciQ items, and English Q&A prevents short-template collapse and produces clear conditional completions:

- **Stage 2B (Base)** on `"Question: What is photosynthesis?\\nAnswer:"`: L5 entropy = `6.14`, top token `'{s2b_l5_tok}'` (`{s2b_l5_p:.1f}%`).
- **Stage 3 (SFT)** on the same prompt: probability on `' P'` rises across depth — `L1 (5.4%) → L2 ({s3_l2_p:.1f}%) → L3 (74.7%) → L4 (91.8%) → L5 ({s3_l5_p:.1f}%)`, reducing entropy from `7.48 → 0.09`.
- **Relative weight drift (Stage 2B → Stage 3):** Embed = `{sft_e:.1f}%`, Layers 0–5 mean = `{sft_l:.1f}%` (vs. `{pre_l:.1f}%` in scratch pretraining), while `SciQ-200` reaches `{s3['sciq_mc_200']['acc_pct']}%` and English Val BPB stays at `{s3['english_val']['bpb']}` (`PPL {s3['english_val']['ppl']:.1f}`).

![Figure 5c: Completion-only -100 SFT mask and Base vs SFT Logit Lens](../assets/figures/lesson4_sft_mask_and_lens.gif)

*Figure 5c: Animated `−100` completion-only mask and Stage 2B vs. Stage 3 Logit Lens comparison.*

![Figure 5: Completion-only SFT masking and Logit Lens](../assets/figures/figure5_sft_completion_mask.png)

*Figure 5: Completion-only SFT masking (top), Base vs. SFT Logit Lens (bottom left), and 5-stage evaluation summary (bottom right).*

```powershell
python src/lab_training_demos.py --lesson 4
python src/chat_compare.py --interactive
```

**Previous:** [Lesson 3: Continual Pretraining](lesson3_continual_replay_kl.md) · **Index:** [All Lessons](README.md)""",
        },
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Modern Transformers From Scratch — Paper-Diagram Course</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; }
    html, body {
      margin: 0; padding: 0;
      background: #F8FAFF; color: #111827;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, Helvetica, Arial, sans-serif;
      font-size: 15px; line-height: 1.6;
      -webkit-font-smoothing: antialiased;
    }
    .wrap { max-width: 980px; margin: 0 auto; padding: 24px 16px 72px; display: flex; flex-direction: column; gap: 20px; }
    .card { background: #FFFFFF; border: 1px solid #DCE4F4; border-radius: 18px; padding: 22px 24px; box-shadow: 0 2px 14px rgba(36,91,241,0.04); }
    .topbar { display: flex; flex-wrap: wrap; align-items: flex-start; justify-content: space-between; gap: 16px; }
    .bissolux-grad {
      background: linear-gradient(90deg, #245BF1 0%, #6D5CE7 100%);
      -webkit-background-clip: text; background-clip: text; color: transparent;
    }
    h1 { margin: 4px 0 6px; font-size: 28px; font-weight: 850; letter-spacing: -0.025em; line-height: 1.15; }
    h2 { margin: 0 0 8px; font-size: 20px; font-weight: 800; letter-spacing: -0.015em; }
    h3 { margin: 0 0 4px; font-size: 15.5px; font-weight: 750; }
    p { margin: 0 0 10px; }
    code { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 0.88em; background: #F3F4F6; padding: 1px 6px; border-radius: 5px; border: 1px solid #E5E7EB; }
    .muted { color: #4B5563; }
    .small { font-size: 13px; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }
    .row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
    .between { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }
    .col { display: flex; flex-direction: column; gap: 14px; }
    .grid2 { display: grid; grid-template-columns: 1fr; gap: 14px; }
    .grid3 { display: grid; grid-template-columns: 1fr; gap: 14px; }
    @media (min-width: 720px) { .grid2 { grid-template-columns: 1fr 1fr; } .grid3 { grid-template-columns: 1fr 1fr 1fr; } }

    .cover-frame {
      width: 100%; aspect-ratio: 16 / 9; overflow: hidden;
      border-radius: 14px; border: 1px solid #DCE4F4; background: #EEF2FF;
    }
    .cover-frame img { display: block; width: 100%; height: 100%; object-fit: cover; }
    .cover-strip {
      width: 100%; max-height: 260px; overflow: hidden;
      border-radius: 14px; border: 1px solid #DCE4F4; background: #EEF2FF;
    }
    .cover-strip img { display: block; width: 100%; height: 260px; object-fit: cover; }

    .paper-fig {
      background: #FFFFFF; border: 1.5px solid #111827; border-radius: 10px;
      padding: 12px 12px 10px; display: flex; flex-direction: column; gap: 8px;
    }
    .paper-fig img { display: block; width: 100%; height: auto; }
    .paper-cap {
      text-align: center; font-family: Georgia, "Times New Roman", serif;
      font-size: 13.5px; color: #111827; padding: 2px 6px 4px;
    }
    .paper-cap strong { font-weight: 700; }
    .fig-pill {
      display: inline-flex; align-items: center;
      padding: 2px 9px; border-radius: 6px;
      background: #F3F4F6; color: #111827; border: 1.2px solid #111827;
      font-size: 11px; font-weight: 750; letter-spacing: 0.04em; text-transform: uppercase;
      vertical-align: middle; margin-right: 6px;
    }

    .steps { display: flex; gap: 8px; overflow-x: auto; padding-bottom: 4px; }
    .step-btn {
      flex-shrink: 0; white-space: nowrap;
      padding: 9px 15px; border-radius: 99px;
      border: 1px solid #DCE4F4; background: #FFFFFF; color: #111827;
      font-size: 13px; font-weight: 650; cursor: pointer;
    }
    .step-btn.active { background: #245BF1; color: #FFFFFF; border-color: #245BF1; }

    button {
      font-family: inherit; font-size: 13px; font-weight: 650;
      padding: 7px 13px; border-radius: 9px;
      border: 1.2px solid #D1D5DB; background: #FFFFFF; color: #111827;
      cursor: pointer; transition: opacity 0.14s;
    }
    button:hover { opacity: 0.86; }
    .btn-primary { background: #245BF1; color: #FFFFFF; border-color: #245BF1; }
    .btn-soft { background: #F3F4F6; color: #111827; border-color: #D1D5DB; }
    .btn-outline { background: #FFFFFF; color: #111827; border-color: #111827; }
    .btn-xs { padding: 4px 9px; font-size: 12px; border-radius: 7px; }

    .seg { display: inline-flex; flex-wrap: wrap; background: #F3F4F6; border: 1px solid #D1D5DB; border-radius: 9px; padding: 3px; gap: 3px; }
    .seg button { border: none; padding: 5px 11px; border-radius: 6px; background: transparent; color: #4B5563; font-size: 12.5px; }
    .seg button.active { background: #111827; color: #FFFFFF; }

    .box { background: #FFFFFF; border: 1.2px solid #D1D5DB; border-radius: 12px; padding: 14px 16px; }
    .uni-box {
      background: #FBF8CC; border: 1.4px solid #111827;
      border-radius: 8px; padding: 12px 14px; font-size: 13.5px; color: #111827;
    }
    .tok-chip {
      display: inline-flex; flex-direction: column; align-items: center;
      padding: 6px 10px; border-radius: 7px; border: 1.4px solid #111827;
      background: #FBE2E5; min-width: 44px;
    }
    .tok-txt { font-weight: 700; font-size: 14px; color: #111827; }
    .tok-id { font-size: 11px; color: #374151; font-family: ui-monospace, monospace; }
    .quote-box {
      padding: 13px 15px; border-radius: 10px; border: 1.4px solid #111827;
      background: #FFFFFF; font-size: 14px;
    }
    .step-guide {
      display: grid; grid-template-columns: 1fr; gap: 10px;
      padding: 12px 14px; border-radius: 12px; background: #F3F4F6; border: 1.2px solid #111827;
      font-size: 13px;
    }
    @media (min-width: 720px) { .step-guide { grid-template-columns: 1fr 1fr 1fr; } }
    .art-preview {
      padding: 18px 20px; border-radius: 12px; border: 1.2px solid #D1D5DB;
      background: #FFFFFF; font-size: 14.5px; line-height: 1.65;
    }
    .art-preview h1 { font-size: 22px; margin: 12px 0 6px; }
    .art-preview h2 { font-size: 17px; margin: 16px 0 6px; }
    .art-preview ul, .art-preview ol { margin: 6px 0 10px; padding-left: 22px; }
    .art-preview img { max-width: 100%; border-radius: 10px; border: 1px solid #D1D5DB; margin: 10px 0; display: block; }
    .art-preview pre, .lab-pre {
      background: #F8FAFC; border: 1.2px solid #111827; border-radius: 9px;
      padding: 12px 14px; overflow-x: auto; margin: 8px 0 12px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 12.3px; line-height: 1.52; color: #111827; white-space: pre;
    }
    .art-preview pre code, .lab-pre code { background: transparent; border: none; padding: 0; font-size: inherit; }
    .art-preview a { color: #245BF1; font-weight: 600; text-decoration: underline; }
    .tag-good { color: #047857; font-weight: 700; }
    .tag-bad { color: #B91C1C; font-weight: 700; }
    .tag-warn { color: #B45309; font-weight: 700; }
    canvas { display: block; width: 100%; height: auto; border-radius: 6px; background: #FFFFFF; }
    textarea {
      width: 100%; padding: 14px; border-radius: 10px;
      border: 1.2px solid #D1D5DB; background: #FFFFFF; color: #111827;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 12.5px; line-height: 1.55; resize: vertical;
    }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { padding: 8px 10px; border-bottom: 1px solid #E5E7EB; text-align: left; }
    th { color: #111827; font-weight: 700; border-bottom: 1.8px solid #111827; }
    .num { text-align: right; font-family: ui-monospace, monospace; }
    .hidden { display: none !important; }
    .nav-footer { display: flex; justify-content: space-between; gap: 10px; padding-top: 6px; }
  </style>
</head>
<body>
  <div class="wrap">

    <header class="card col">
      <div class="topbar">
        <div>
          <div class="small mono" style="color:#245BF1; font-weight:700;" id="hwMeta"></div>
          <h1>Modern Transformers <span class="bissolux-grad">From Scratch</span></h1>
          <p class="small muted" style="margin:0; max-width:620px;">Step-by-step course explaining ByteLevel BPE, RMSNorm, RoPE Causal Attention, SwiGLU, Pretraining, Replay+KL, and SFT using classic paper schematics backed by a reproducible 15.7M model (~1.4 GB memory).</p>
        </div>
        <div class="row">
          <div class="seg" role="group">
            <button id="btnSimple" type="button" class="active">Simple / Plain</button>
            <button id="btnUni" type="button">University Math</button>
          </div>
        </div>
      </div>
      <div class="cover-strip">
        <img id="heroCoverImg" alt="Modern Transformers 6-layer architectural glass cover" />
      </div>
    </header>

    <nav class="steps" aria-label="Course Lessons">
      <button class="step-btn active" data-step="0">0. Tokens &amp; Vectors</button>
      <button class="step-btn" data-step="1">1. 6-Layer Architecture</button>
      <button class="step-btn" data-step="2">2. Pretraining (English)</button>
      <button class="step-btn" data-step="3">3. Continual STEM + KL</button>
      <button class="step-btn" data-step="4">4. Post-Training (SFT)</button>
      <button class="step-btn" data-step="5">5. Copy &amp; Paste Hub</button>
    </nav>

    <!-- LESSON 0 -->
    <section id="pane-0" class="pane col">
      <div class="card col">
        <div class="cover-strip"><img id="l0-coverImg" alt="Lesson 0 cover" /></div>
        <div class="between">
          <h2>Lesson 0: Tokenization &amp; Embedding Lookup (Text → Vectors)</h2>
          <a id="l0-dlFig1" download="figure1_tokens_embeddings.png" style="text-decoration:none;"><button type="button" class="btn-outline">Save Figure 1 PNG</button></a>
        </div>
        <p>Every modern Transformer begins by splitting UTF-8 text into subword pieces with ByteLevel BPE (<code>V = 4,096</code>) and looking up each piece's row in the embedding table <code>E</code> (<code>4,096 × 384</code>):</p>
        <div class="paper-fig"><img id="l0-fig1Img" alt="Figure 1: ByteLevel BPE tokenization and embedding lookup" /></div>
        <div class="row" style="padding-top:4px;">
          <span class="small muted" style="font-weight:700;">Try live tokenization:</span>
          <div id="l0-sentBtns" class="row"></div>
        </div>
        <div id="l0-tokRow" class="row" style="padding:12px; border-radius:10px; background:#F9FAFB; border:1.2px solid #D1D5DB;"></div>
      </div>

      <div class="card col">
        <div class="between">
          <h3><span class="fig-pill">Animated 3D · Fig. 1c</span>Real 3D Embedding Motion During Pretraining (Step 0 → Step 1,600)</h3>
          <a id="l0-dlGif0" download="embedding_3d_pretrain.gif" style="text-decoration:none;"><button type="button" class="btn-outline">Download 3D GIF</button></a>
        </div>
        <p class="small muted" style="margin:0;">Measured directly from 25 real weight snapshots projected onto a fixed 3D unit-sphere PCA basis: semantic English pairs converge while unseen STEM tokens drift to an isolated corner.</p>
        <div class="paper-fig"><img id="l0-gifImg" alt="Figure 1c: Animated 3D embedding trajectory during pretraining" /></div>
      </div>

      <div class="card col">
        <div class="between">
          <h3><span class="fig-pill">Interactive Fig. 1b</span>384-D Cosine Similarity Matrix &amp; Embedding Vector Inspector</h3>
          <div class="row">
            <div class="seg">
              <button id="l0-mapStep0" type="button" class="active">Step 0 (Init)</button>
              <button id="l0-mapStage1" type="button">Stage 1 (English)</button>
              <button id="l0-mapStage2b" type="button">Stage 2B (+STEM)</button>
            </div>
            <button id="l0-saveDnaPng" type="button" class="btn-outline">Save PNG</button>
          </div>
        </div>
        <div class="row"><span class="small muted" style="font-weight:700;">Word A:</span><div id="l0-wordABtns" class="row"></div></div>
        <div class="row"><span class="small muted" style="font-weight:700;">Word B:</span><div id="l0-wordBBtns" class="row"></div></div>
        <div class="paper-fig">
          <canvas id="l0-dnaCanvas"></canvas>
          <div class="paper-cap" id="l0-dnaNote"></div>
        </div>
        <div id="l0-uni" class="uni-box hidden">
          <strong>Formal Definition:</strong> ByteLevel BPE maps text to indices <code>i ∈ {0,…,4095}</code>, retrieving <code>e_i = E[i] ∈ ℝ^384</code>. Similarity is <code>cos(u, v) = (u·v)/(‖u‖‖v‖)</code>. In Stage 1, unvisited STEM rows (<code>atom</code>, <code>oxygen</code>) align at <code>cos = +0.992</code> under weight decay and negative unembedding gradients until STEM updates begin in Stage 2B.
        </div>
      </div>

      <div class="card col">
        <div class="between">
          <h3><span class="fig-pill">Hands-On Lab 0</span>PowerShell Setup (From <code>mkdir</code>) · GitHub &amp; Hugging Face</h3>
          <div class="row">
            <a href="https://github.com/WhiteCranee/transformers-from-scratch" target="_blank" rel="noopener" style="text-decoration:none;"><button type="button" class="btn-xs btn-primary">GitHub Repo</button></a>
            <a href="https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/tokenizer_from_scratch.py" target="_blank" rel="noopener" style="text-decoration:none;"><button type="button" class="btn-xs btn-outline">tokenizer_from_scratch.py</button></a>
            <a href="https://github.com/WhiteCranee/transformers-from-scratch/blob/main/data/sample_corpus.txt" target="_blank" rel="noopener" style="text-decoration:none;"><button type="button" class="btn-xs btn-outline">sample_corpus.txt</button></a>
            <a href="https://huggingface.co/datasets/roneneldan/TinyStories" target="_blank" rel="noopener" style="text-decoration:none;"><button type="button" class="btn-xs btn-soft">HF: TinyStories</button></a>
            <a href="https://huggingface.co/datasets/allenai/sciq" target="_blank" rel="noopener" style="text-decoration:none;"><button type="button" class="btn-xs btn-soft">HF: SciQ</button></a>
          </div>
        </div>
        <p class="small muted" style="margin:0;">Run the complete Lab 0 tokenizer pipeline in PowerShell using either the included text file (<code>data/sample_corpus.txt</code>), your own <code>.txt</code> file, or live Hugging Face datasets:</p>
        <pre class="lab-pre"><code># 1. Create a fresh folder and clone the open-source course repo
mkdir transformer-lab
cd transformer-lab
git clone https://github.com/WhiteCranee/transformers-from-scratch.git .

# 2. Set up Python and install dependencies
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt

# 3. Run Lab 0 on the included sample text file (pure-Python BPE + 4,096 vocab)
python src/tokenizer_from_scratch.py

# 4. Train on your own .txt file (or edit data/sample_corpus.txt)
python src/tokenizer_from_scratch.py --text-file data/sample_corpus.txt --vocab-size 512 --save-out data/my_bpe.json

# 5. Or pull real English + STEM passages live from Hugging Face (TinyStories + SciQ)
python src/tokenizer_from_scratch.py --from-huggingface --vocab-size 1024 --save-out data/hf_bpe.json</code></pre>
      </div>
    </section>

    <!-- LESSON 1 -->
    <section id="pane-1" class="pane col hidden">
      <div class="card col">
        <div class="cover-strip"><img id="l1-coverImg" alt="Lesson 1 cover" /></div>
        <div class="between">
          <h2>Lesson 1: Inside a Modern Transformer — Every Acronym Explained Simply</h2>
          <a id="l1-dlFig2" download="figure2_modern_transformer_arch.png" style="text-decoration:none;"><button type="button" class="btn-outline">Save Figure 2 PNG</button></a>
        </div>
        <p>Every Transformer layer repeats <strong>just two jobs</strong> on top of a vertical conveyor belt (the <strong>residual stream</strong>): <strong>(1) Causal Self-Attention</strong> lets words look backward and copy clues like <code>"sunlight"</code>, and <strong>(2) SwiGLU MLP</strong> processes each word's updated vector through learned weight tables. Neither step overwrites the vector — each simply adds an update (<code>x = x + Δ</code>).</p>
        <div class="paper-fig"><img id="l1-fig2Img" alt="Figure 2: Modern Pre-Norm 6-layer decoder architecture" /></div>
      </div>

      <div class="card col">
        <div class="between">
          <h3><span class="fig-pill">Visual Glossary · Part 1</span>Every Acronym Explained Visually (Vectors, Residual, RMSNorm, Q/K/V, Heads &amp; RoPE)</h3>
          <a id="l1-dlAcro1" download="figure2d_acronyms_part1.png" style="text-decoration:none;"><button type="button" class="btn-outline">Save Guide 1 PNG</button></a>
        </div>
        <p class="small muted" style="margin:0;">Every term below has its own mini-diagram, real tiny numbers, and a one-line everyday analogy:</p>
        <div class="paper-fig"><img id="l1-acro1Img" alt="Figure 2d: Visual plain-English acronym guide Part 1" /></div>
      </div>

      <div class="card col">
        <div class="between">
          <h3><span class="fig-pill">Visual Glossary · Part 2</span>Every Acronym Explained Visually (Causal Mask, Softmax, MLP, SwiGLU, Tied Head &amp; Logit Lens)</h3>
          <a id="l1-dlAcro2" download="figure2e_acronyms_part2.png" style="text-decoration:none;"><button type="button" class="btn-outline">Save Guide 2 PNG</button></a>
        </div>
        <div class="paper-fig"><img id="l1-acro2Img" alt="Figure 2e: Visual plain-English acronym guide Part 2" /></div>
      </div>

      <div class="card col">
        <div class="between">
          <h3><span class="fig-pill">Animated · Fig. 2c</span>6-Step Walkthrough Inside One Block (Every Acronym Visualized)</h3>
          <a id="l1-dlGifBlock" download="lesson1_attention_and_swiglu.gif" style="text-decoration:none;"><button type="button" class="btn-outline">Download Block GIF</button></a>
        </div>
        <p class="small muted" style="margin:0;">Watch RMSNorm, Q/K/V, RoPE, the real Layer 2 Causal Mask, Residual Add, and SwiGLU MLP animate in order with plain-English meanings and exact lines from <code>src/model.py</code>:</p>
        <div class="paper-fig"><img id="l1-gifBlockImg" alt="Figure 2c: 6-step animated walkthrough of one Transformer block" /></div>
      </div>

      <div class="card col">
        <div class="between">
          <h3><span class="fig-pill">Animated · Fig. 2b</span>Watch One Real Sentence Climb All 6 Layers (Embed → L5)</h3>
          <a id="l1-dlGifFlow" download="lesson1_forward_pass_flow.gif" style="text-decoration:none;"><button type="button" class="btn-outline">Download 6-Layer GIF</button></a>
        </div>
        <p class="small muted" style="margin:0;">Measured directly from our 15.73M Stage 2B checkpoint on <code>"Plants use sunlight to make ___"</code>: watch attention lock onto <code>"sunlight"</code> (5.7% → 38.4%) as the Logit Lens shifts from <code>"make"</code> → <code>"sure"</code> → <code>"a"</code> → <code>"food"</code>:</p>
        <div class="paper-fig"><img id="l1-gifFlowImg" alt="Figure 2b: Animated 6-layer forward pass flow" /></div>
      </div>

      <div class="card col">
        <div class="between">
          <h3><span class="fig-pill">Interactive Fig. 2b</span>Inspect Measured Forward-Pass Tensors (Paper Format)</h3>
          <div class="row">
            <button class="l1-sub btn-primary" data-sub="0">Logit Lens (L0–L5)</button>
            <button class="l1-sub" data-sub="1">Causal Attention (6L × 6H)</button>
            <button class="l1-sub" data-sub="2">Layer Norms &amp; SwiGLU</button>
            <button class="l1-sub" data-sub="3">16×16 Weight Slice</button>
          </div>
        </div>

        <div id="l1-sub0" class="col">
          <div class="between">
            <div class="seg">
              <button class="l1-lensPrompt active" data-p="stem_attn">"Plants use sunlight to make ___"</button>
              <button class="l1-lensPrompt" data-p="qa_photo">"Q: What is photosynthesis? A:"</button>
              <button class="l1-lensPrompt" data-p="eng_story">"...Lily found a ___"</button>
            </div>
            <div class="row">
              <div class="seg">
                <button class="l1-lensStage" data-s="step0_random">Step 0</button>
                <button class="l1-lensStage" data-s="stage1_english">Stage 1</button>
                <button class="l1-lensStage active" data-s="stage2b_stem_clean">Stage 2B</button>
                <button class="l1-lensStage" data-s="stage3_posttrain_sft">Stage 3</button>
              </div>
              <button id="l1-saveLensPng" type="button" class="btn-outline">Save PNG</button>
            </div>
          </div>
          <div class="paper-fig"><canvas id="l1-lensCanvas"></canvas><div class="paper-cap" id="l1-lensNote"></div></div>
        </div>

        <div id="l1-sub1" class="col hidden">
          <div class="between">
            <div class="seg">
              <button class="l1-attStage" data-s="step0_random">Step 0</button>
              <button class="l1-attStage" data-s="stage1_english">Stage 1</button>
              <button class="l1-attStage active" data-s="stage2b_stem_clean">Stage 2B</button>
              <button class="l1-attStage" data-s="stage3_posttrain_sft">Stage 3</button>
            </div>
            <div class="row">
              <span class="small muted">Layer:</span>
              <div class="seg">
                <button class="l1-lay" data-l="0">L0</button><button class="l1-lay" data-l="1">L1</button>
                <button class="l1-lay active" data-l="2">L2</button><button class="l1-lay" data-l="3">L3</button>
                <button class="l1-lay" data-l="4">L4</button><button class="l1-lay" data-l="5">L5</button>
              </div>
              <span class="small muted">Head:</span>
              <div class="seg">
                <button class="l1-hd active" data-h="-1">Avg</button>
                <button class="l1-hd" data-h="0">H0</button><button class="l1-hd" data-h="1">H1</button>
                <button class="l1-hd" data-h="2">H2</button><button class="l1-hd" data-h="3">H3</button>
                <button class="l1-hd" data-h="4">H4</button><button class="l1-hd" data-h="5">H5</button>
              </div>
              <button id="l1-saveAttPng" type="button" class="btn-outline">Save PNG</button>
            </div>
          </div>
          <div class="paper-fig"><canvas id="l1-attCanvas"></canvas><div class="paper-cap" id="l1-attNote"></div></div>
        </div>

        <div id="l1-sub2" class="col hidden">
          <div class="between">
            <span class="small muted">Measured residual update norms (<code>‖Δ_Attn‖</code>, <code>‖Δ_MLP‖</code>) and SwiGLU positive activation rate per layer.</span>
            <button id="l1-saveEnergyPng" type="button" class="btn-outline">Save PNG</button>
          </div>
          <div class="paper-fig">
            <canvas id="l1-energyCanvas"></canvas>
            <div class="paper-cap"><strong>Figure 2c:</strong> Measured attention vs. MLP update norms and SwiGLU gate firing rate across Layers 0–5 (Stage 2B).</div>
          </div>
          <div class="between" style="padding-top:4px;">
            <span class="small muted"><strong>3-element dot product + SiLU gate example:</strong></span>
            <div class="row">
              <button class="l1-word btn-primary" data-w="cat">Vector A [+0.8, +0.2, -0.5]</button>
              <button class="l1-word" data-w="sun">Vector B [-0.6, +0.9, +0.4]</button>
            </div>
          </div>
          <div id="l1-matmulView" class="col" style="gap:8px;"></div>
        </div>

        <div id="l1-sub3" class="col hidden">
          <div class="between">
            <div class="seg">
              <button class="l1-matKind active" data-k="l0_wgate">Layer 0 W_gate</button>
              <button class="l1-matKind" data-k="l0_wq">Layer 0 W_q</button>
            </div>
            <div class="row">
              <div class="seg">
                <button class="l1-wStage active" data-s="stage1_english">vs Stage 1</button>
                <button class="l1-wStage" data-s="stage2b_stem_clean">vs Stage 2B</button>
                <button class="l1-wStage" data-s="stage3_posttrain_sft">vs Stage 3</button>
              </div>
              <button id="l1-saveWeightPng" type="button" class="btn-outline">Save PNG</button>
            </div>
          </div>
          <div class="paper-fig"><canvas id="l1-weightCanvas"></canvas><div class="paper-cap" id="l1-weightNote"></div></div>
        </div>

        <div id="l1-uni" class="uni-box hidden">
          <strong>Block Equations:</strong> <code>h_attn = x + W_o · Softmax((RoPE(Q) RoPE(K)ᵀ)/√d_k + M_causal) V</code> and <code>x_next = h_attn + W_down(SiLU(RMSNorm(h_attn) W_gate) ⊙ (RMSNorm(h_attn) W_up))</code>.
        </div>
      </div>

      <div class="card col">
        <div class="between">
          <h3><span class="fig-pill">Hands-On Lab 1</span>Verify Every Acronym &amp; Trace All 6 Layers in PowerShell</h3>
          <div class="row">
            <a href="https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/trace_forward_pass.py" target="_blank" rel="noopener" style="text-decoration:none;"><button type="button" class="btn-xs btn-primary">trace_forward_pass.py</button></a>
            <a href="https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/model.py" target="_blank" rel="noopener" style="text-decoration:none;"><button type="button" class="btn-xs btn-outline">model.py</button></a>
          </div>
        </div>
        <p class="small muted" style="margin:0;">Run Lab 1 inside your <code>transformer-lab</code> folder to check every formula on tiny 4-number vectors and print the real 6-layer trace:</p>
        <pre class="lab-pre"><code># Inside your transformer-lab folder from Lesson 0:
.\.venv\Scripts\Activate.ps1
python src/trace_forward_pass.py

# Optional: download Release v1.0.0 checkpoints and trace any custom sentence live
gh release download v1.0.0 -R WhiteCranee/transformers-from-scratch --dir checkpoints
python src/trace_forward_pass.py --prompt "Gravity pulls Earth around the"</code></pre>
      </div>
    </section>

    <!-- LESSON 2 -->
    <section id="pane-2" class="pane col hidden">
      <div class="card col">
        <div class="cover-strip"><img id="l2-coverImg" alt="Lesson 2 cover" /></div>
        <div class="between">
          <h2>Lesson 2: Autoregressive Pretraining Loop (<code>src/train_all_stages.py</code>)</h2>
          <a id="l2-dlFig3" download="figure3_pretraining_loop.png" style="text-decoration:none;"><button type="button" class="btn-outline">Save Figure 3 PNG</button></a>
        </div>
        <p>1,600 next-token cross-entropy steps (~1.4 GB memory) on 22,000 English stories filtered to exclude STEM vocabulary:</p>
        <div class="paper-fig"><img id="l2-fig3Img" alt="Figure 3: Autoregressive pretraining loop and BPB convergence" /></div>
        <div id="l2-uni" class="uni-box hidden">
          <strong>Objective:</strong> <code>L = −(1/T) Σ log p_θ(x_t | x_&lt;t)</code>, reported in UTF-8 Bits-Per-Byte <code>BPB = NLL / (ln 2 · bytes)</code>. Held-out English BPB drops <code>3.05 → 0.73</code> while held-out STEM BPB stays near <code>2.90</code> (SciQ-200 = <code>24.0%</code>).
        </div>
      </div>

      <div class="card col">
        <div class="between">
          <h3><span class="fig-pill">Visual Glossary · Fig. 6</span>Training Acronyms Explained Visually (Loss, BPB/PPL, AdamW, Forgetting, KL &amp; SFT)</h3>
          <a id="l2-dlAcro6" download="figure6_training_acronyms.png" style="text-decoration:none;"><button type="button" class="btn-outline">Save Guide PNG</button></a>
        </div>
        <div class="paper-fig"><img id="l2-acro6Img" alt="Figure 6: Visual plain-English guide to training acronyms" /></div>
      </div>

      <div class="card col">
        <div class="between">
          <h3><span class="fig-pill">Animated · Fig. 3c</span>Watch the 1,600-Step Fill-in-the-Blank Pretraining Loop Live</h3>
          <a id="l2-dlGif2" download="lesson2_pretraining_live.gif" style="text-decoration:none;"><button type="button" class="btn-outline">Download Pretraining GIF</button></a>
        </div>
        <p class="small muted" style="margin:0;">Watch Forward → Loss → Backprop → AdamW lower English BPB from <code>3.05 → 0.73</code> while unseen STEM stays near <code>2.90</code>:</p>
        <div class="paper-fig"><img id="l2-gifImg" alt="Figure 3c: Animated 1,600-step scratch pretraining loop" /></div>
      </div>

      <div class="card col">
        <div class="between">
          <h3><span class="fig-pill">Interactive Fig. 3b</span>Measured Next-Token Probabilities &amp; Completions</h3>
          <div class="row">
            <div class="seg">
              <button id="l2-probEng" type="button" class="active">In-Domain English</button>
              <button id="l2-probStem" type="button">Out-of-Domain STEM</button>
            </div>
            <button id="l2-saveProbPng" type="button" class="btn-outline">Save PNG</button>
          </div>
        </div>
        <div class="paper-fig">
          <canvas id="l2-probCanvas"></canvas>
          <div class="paper-cap"><strong>Figure 3b:</strong> Stage 1 top-6 next-token probabilities (left) and Step 0 → Stage 1 relative layer weight movement (right).</div>
        </div>
        <div id="l2-compareBox" class="grid2"></div>
      </div>

      <div class="card col">
        <div class="between">
          <h3><span class="fig-pill">Hands-On Lab 2</span>Watch Loss Drop Live in PowerShell</h3>
          <div class="row">
            <a href="https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/lab_training_demos.py" target="_blank" rel="noopener" style="text-decoration:none;"><button type="button" class="btn-xs btn-primary">lab_training_demos.py</button></a>
            <a href="https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/train_all_stages.py" target="_blank" rel="noopener" style="text-decoration:none;"><button type="button" class="btn-xs btn-outline">train_all_stages.py</button></a>
          </div>
        </div>
        <pre class="lab-pre"><code># 1. Watch Forward -> Cross-Entropy -> Backprop -> AdamW lower loss live (<1 second, any CPU)
python src/lab_training_demos.py --lesson 2

# 2. Or build TinyStories + SciQ from Hugging Face and train all 5 stages yourself
python src/dataset.py
python src/train_all_stages.py</code></pre>
      </div>
    </section>

    <!-- LESSON 3 -->
    <section id="pane-3" class="pane col hidden">
      <div class="card col">
        <div class="cover-strip"><img id="l3-coverImg" alt="Lesson 3 cover" /></div>
        <div class="between">
          <h2>Lesson 3: Continual Pretraining — Teach Science Without Erasing English</h2>
          <a id="l3-dlFig4" download="figure4_continual_replay_kl.png" style="text-decoration:none;"><button type="button" class="btn-outline">Save Figure 4 PNG</button></a>
        </div>
        <p>Starting from identical Stage 1 weights, Run 2A crams 100% STEM alone (forgetting English 13×), while Run 2B mixes <strong>35% English Replay</strong> with a <strong>KL bungee-cord anchor</strong> to keep both domains fluent:</p>
        <div class="paper-fig"><img id="l3-fig4Img" alt="Figure 4: Continual pretraining graphs and weight drift" /></div>
        <div id="l3-uni" class="uni-box hidden">
          <strong>Regularized Objective (Stage 2B):</strong> <code>L = L_STEM + 0.65·L_Eng_replay + 0.15·KL(p_stage1 ‖ p_θ)</code>. Reduces Embedding drift 2.1× (<code>35.6% → 16.6%</code>) and maintains English Val PPL at <code>7.55</code> (vs. <code>98.2</code> in Stage 2A).
        </div>
      </div>

      <div class="card col">
        <div class="between">
          <h3><span class="fig-pill">Animated · Fig. 4d</span>Live A/B Race: Run 2A (Forgets English 13×) vs. Run 2B (Replay + KL)</h3>
          <a id="l3-dlGifRace" download="lesson3_forgetting_vs_replay.gif" style="text-decoration:none;"><button type="button" class="btn-outline">Download Race GIF</button></a>
        </div>
        <p class="small muted" style="margin:0;">Watch Run 2A's English BPB spike into red forgetting while Run 2B stays flat inside the green protected band:</p>
        <div class="paper-fig"><img id="l3-gifRaceImg" alt="Figure 4d: Animated A/B race comparing Stage 2A forgetting vs Stage 2B Replay + KL" /></div>
      </div>

      <div class="card col">
        <div class="between">
          <h3><span class="fig-pill">Animated 3D · Fig. 4c</span>Real 3D Displacement From Stage 1 (Replay + KL Anchoring)</h3>
          <a id="l3-dlGif3" download="embedding_3d_continual_stem.gif" style="text-decoration:none;"><button type="button" class="btn-outline">Download 3D GIF</button></a>
        </div>
        <p class="small muted" style="margin:0;">Each word starts at the Stage-1 anchor origin <code>(0,0,0)</code>: during 600 steps of Replay + KL, STEM tokens branch outward <code>2.8×</code> farther (<code>0.295</code> mean L2) while English words remain anchored inside the origin sphere (<code>0.107</code>).</p>
        <div class="paper-fig"><img id="l3-gifImg" alt="Figure 4c: Animated 3D embedding displacement during continual STEM + Replay + KL" /></div>
      </div>

      <div class="card col">
        <div class="between">
          <h3><span class="fig-pill">Interactive Fig. 4b</span>Layer-0 Parameter-Diff Slice &amp; Completions (Stage 2A vs 2B)</h3>
          <div class="row">
            <div class="seg">
              <button id="l3-btnNaive" type="button" class="active">Stage 2A · STEM Only</button>
              <button id="l3-btnClean" type="button">Stage 2B · Replay + KL</button>
            </div>
            <button id="l3-saveDriftPng" type="button" class="btn-outline">Save PNG</button>
          </div>
        </div>
        <div class="paper-fig">
          <canvas id="l3-driftCanvas"></canvas>
          <div class="paper-cap"><strong>Figure 4b:</strong> Per-layer L2 weight drift from Stage 1 (left) and 16×16 Layer 0 <code>W_gate</code> difference slices (right).</div>
        </div>
        <div id="l3-outBox" class="grid2"></div>
      </div>

      <div class="card col">
        <div class="between">
          <h3><span class="fig-pill">Hands-On Lab 3</span>Trigger Catastrophic Forgetting &amp; Fix It in PowerShell</h3>
          <div class="row">
            <a href="https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/lab_training_demos.py" target="_blank" rel="noopener" style="text-decoration:none;"><button type="button" class="btn-xs btn-primary">lab_training_demos.py</button></a>
            <a href="https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/chat_compare.py" target="_blank" rel="noopener" style="text-decoration:none;"><button type="button" class="btn-xs btn-outline">chat_compare.py</button></a>
          </div>
        </div>
        <pre class="lab-pre"><code># 1. Watch Catastrophic Forgetting vs. Replay + KL live in <1 second
python src/lab_training_demos.py --lesson 3

# 2. See Stage 2A break English vs. Stage 2B stay fluent on our real 15.73M checkpoints
python src/chat_compare.py --prompt "Once upon a time, a little girl named Lily found a"</code></pre>
      </div>
    </section>

    <!-- LESSON 4 -->
    <section id="pane-4" class="pane col hidden">
      <div class="card col">
        <div class="cover-strip"><img id="l4-coverImg" alt="Lesson 4 cover" /></div>
        <div class="between">
          <h2>Lesson 4: Post-Training (SFT) — Turning a Text Completer Into Q&amp;A</h2>
          <a id="l4-dlFig5" download="figure5_sft_completion_mask.png" style="text-decoration:none;"><button type="button" class="btn-outline">Save Figure 5 PNG</button></a>
        </div>
        <p>Like a teacher who grades only your written answer and never the printed question, SFT assigns label <code>−100</code> (0 gradient) to prompt tokens and trains strictly on answer tokens + <code>&lt;|eos|&gt;</code> (<code>src/polish_stage3_sft.py</code>):</p>
        <div class="paper-fig"><img id="l4-fig5Img" alt="Figure 5: Completion-only SFT masking and Logit Lens" /></div>
        <div id="l4-uni" class="uni-box hidden">
          <strong>SFT Objective:</strong> <code>L_SFT = -Σ_{t ∈ Answer} log p_θ(y_t | q, y_&lt;t) + 0.25·L_Eng_replay</code>. Mean layer drift from Stage 2B → Stage 3 is <code>18.5%</code> (vs. <code>116.1%</code> in scratch pretraining), reducing L5 Q&amp;A entropy from <code>6.14</code> to <code>0.09</code>.
        </div>
      </div>

      <div class="card col">
        <div class="between">
          <h3><span class="fig-pill">Animated · Fig. 5c</span>SFT <code>−100</code> Mask Scanner &amp; Base vs. SFT 6-Layer Logit Lens Race</h3>
          <a id="l4-dlGif4" download="lesson4_sft_mask_and_lens.gif" style="text-decoration:none;"><button type="button" class="btn-outline">Download SFT GIF</button></a>
        </div>
        <p class="small muted" style="margin:0;">Watch Question tokens get skipped (<code>−100</code>) while Answer + <code>&lt;eos&gt;</code> train — and see Stage 3 lock onto <code>"Photosynthesis"</code> starting right at Layer 2 (<code>47.7% → 99.2%</code>):</p>
        <div class="paper-fig"><img id="l4-gifImg" alt="Figure 5c: Animated SFT -100 mask scanner and Base vs SFT Logit Lens" /></div>
      </div>

      <div class="card col">
        <div class="between">
          <h3><span class="fig-pill">Interactive Fig. 5b</span>Base (Stage 2B) vs SFT (Stage 3) Logit Lens &amp; Q&amp;A Outputs</h3>
          <div class="row">
            <div class="seg">
              <button id="l4-qPhoto" type="button" class="active">What is photosynthesis?</button>
              <button id="l4-qGrav" type="button">What is gravity?</button>
            </div>
            <button id="l4-saveLensPng" type="button" class="btn-outline">Save PNG</button>
          </div>
        </div>
        <div class="paper-fig">
          <canvas id="l4-lensCanvas"></canvas>
          <div class="paper-cap"><strong>Figure 5b:</strong> Layer-by-layer Logit Lens top-token probability and entropy H comparing Stage 2B (Base) and Stage 3 (SFT).</div>
        </div>

        <div class="between" style="padding-top:6px;">
          <h3>Evaluation Questions: Stage 2B (Base) vs Stage 3 (SFT)</h3>
          <div class="seg">
            <button id="l4-btnBase" type="button">Stage 2B (Base)</button>
            <button id="l4-btnSft" type="button" class="active">Stage 3 (SFT)</button>
          </div>
        </div>
        <div id="l4-qaGrid" class="grid2"></div>

        <div style="overflow-x:auto; padding-top:6px;">
          <table>
            <thead>
              <tr>
                <th>Stage</th>
                <th class="num">English BPB (↓)</th>
                <th class="num">English PPL (↓)</th>
                <th class="num">STEM BPB (↓)</th>
                <th class="num">Held-Out SciQ-200 (↑)</th>
              </tr>
            </thead>
            <tbody id="l4-scoreBody"></tbody>
          </table>
        </div>
      </div>

      <div class="card col">
        <div class="between">
          <h3><span class="fig-pill">Hands-On Lab 4</span>Verify <code>−100</code> Masking &amp; Chat With All 5 Checkpoints Live</h3>
          <div class="row">
            <a href="https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/lab_training_demos.py" target="_blank" rel="noopener" style="text-decoration:none;"><button type="button" class="btn-xs btn-primary">lab_training_demos.py</button></a>
            <a href="https://github.com/WhiteCranee/transformers-from-scratch/blob/main/src/polish_stage3_sft.py" target="_blank" rel="noopener" style="text-decoration:none;"><button type="button" class="btn-xs btn-outline">polish_stage3_sft.py</button></a>
            <a href="https://github.com/WhiteCranee/transformers-from-scratch/releases/tag/v1.0.0" target="_blank" rel="noopener" style="text-decoration:none;"><button type="button" class="btn-xs btn-soft">Release v1.0.0 Weights</button></a>
          </div>
        </div>
        <pre class="lab-pre"><code># 1. Verify exact 0.0000 gradient on Question tokens (-100) vs. Answer tokens (<1 second)
python src/lab_training_demos.py --lesson 4

# 2. Download all 5 checkpoints (v1.0.0) and chat side-by-side across all 5 stages!
gh release download v1.0.0 -R WhiteCranee/transformers-from-scratch --dir checkpoints
python src/chat_compare.py --qa "What is photosynthesis?"
python src/chat_compare.py --interactive</code></pre>
      </div>
    </section>

    <!-- =============================================================== -->
    <!-- LESSON 5: 1-CLICK COPY & PASTE PUBLISHING HUB (LESSON BY LESSON)-->
    <!-- =============================================================== -->
    <section id="pane-5" class="pane col hidden">
      <div class="card col">
        <div class="between">
          <div>
            <h2><span class="fig-pill">Copy &amp; Paste Hub</span>Lesson-by-Lesson Articles + PNGs</h2>
            <p class="small muted" style="margin:0;">Pick any lesson below. Click <strong>Copy Formatted (X Articles)</strong> to paste clean Headings &amp; bold directly with <code>Ctrl+V</code>, or <strong>Copy Markdown (.md)</strong> with inline PNG links.</p>
          </div>
          <div class="row">
            <button id="btnCopyRich" type="button" class="btn-primary">Copy Formatted (X Articles)</button>
            <button id="btnCopyMd" type="button" class="btn-outline">Copy Markdown (.md)</button>
          </div>
        </div>

        <div class="step-guide">
          <div><strong>Step 1 · Upload Cover:</strong> Click <em>Download Cover PNG</em> below and set it as your X Article header image.</div>
          <div><strong>Step 2 · Paste Text:</strong> Click <em>Copy Formatted (X Articles)</em> and press <code>Ctrl+V</code> — headings &amp; bullets paste cleanly.</div>
          <div><strong>Step 3 · Drop Paper Figure:</strong> Click <em>Download Figure PNG</em> and drop it right where the figure line appears.</div>
        </div>

        <div class="between">
          <div class="row" id="l5-artBtns">
            <button class="art-pick btn-primary" data-art="0">Lesson 0</button>
            <button class="art-pick" data-art="1">Lesson 1</button>
            <button class="art-pick" data-art="2">Lesson 2</button>
            <button class="art-pick" data-art="3">Lesson 3</button>
            <button class="art-pick" data-art="4">Lesson 4</button>
          </div>
          <div class="seg">
            <button id="l5-viewPreview" type="button" class="active">Visual Preview (With PNGs)</button>
            <button id="l5-viewRaw" type="button">Raw Markdown (.md)</button>
          </div>
        </div>

        <!-- Matched Pair of PNGs for the Selected Lesson -->
        <div id="l5-lessonAssets" class="grid2"></div>

        <!-- Rendered Preview (Default) or Raw Markdown Textarea -->
        <div id="l5-previewBox" class="art-preview"></div>
        <textarea id="artTextarea" rows="20" class="hidden"></textarea>
      </div>
    </section>

    <div class="nav-footer">
      <button id="btnPrev" type="button">← Previous Lesson</button>
      <button id="btnNext" type="button" class="btn-primary">Next Lesson →</button>
    </div>

  </div>

  <script>
    const PAYLOAD = __PAYLOAD_JSON__;
    const D = PAYLOAD.data;
    const XR = PAYLOAD.xray;
    const ARTICLES = PAYLOAD.articles;
    const LESSON_META = PAYLOAD.lesson_meta;
    const COVER_URIS = PAYLOAD.cover_uris;
    const FIGURE_URIS = PAYLOAD.figure_uris;
    const EXTRA_FIG_URIS = PAYLOAD.extra_fig_uris || {};
    const GIF_URIS = PAYLOAD.gif_uris || {};

    const P = {
      bg: '#FFFFFF', ink: '#111827', muted: '#4B5563', grid: '#E5E7EB',
      rose: '#FBE2E5', peach: '#FCE4C2', lemon: '#FBF8CC', sky: '#CBE8F6',
      lavender: '#DDE2F5', mint: '#D5F0DB', gray: '#F3F4F6',
      blueInk: '#1D4ED8', redInk: '#B91C1C', greenInk: '#047857', amberInk: '#B45309',
    };

    function bindStaticAssets() {
      [['heroCoverImg','course'],['l0-coverImg','0'],['l1-coverImg','1'],['l2-coverImg','2'],['l3-coverImg','3'],['l4-coverImg','4']]
        .forEach(([id, k]) => { const el = document.getElementById(id); if (el && COVER_URIS[k]) el.src = COVER_URIS[k]; });
      [['l0-fig1Img','l0-dlFig1','0'],['l1-fig2Img','l1-dlFig2','1'],['l2-fig3Img','l2-dlFig3','2'],['l3-fig4Img','l3-dlFig4','3'],['l4-fig5Img','l4-dlFig5','4']]
        .forEach(([imgId, dlId, k]) => {
          const im = document.getElementById(imgId), dl = document.getElementById(dlId);
          if (im && FIGURE_URIS[k]) im.src = FIGURE_URIS[k];
          if (dl && FIGURE_URIS[k]) dl.href = FIGURE_URIS[k];
        });
      [
        ['l1-acro1Img','l1-dlAcro1','figure2d_acronyms_part1.png'],
        ['l1-acro2Img','l1-dlAcro2','figure2e_acronyms_part2.png'],
        ['l2-acro6Img','l2-dlAcro6','figure6_training_acronyms.png'],
      ].forEach(([imgId, dlId, fname]) => {
          const im = document.getElementById(imgId), dl = document.getElementById(dlId);
          if (im && EXTRA_FIG_URIS[fname]) im.src = EXTRA_FIG_URIS[fname];
          if (dl && EXTRA_FIG_URIS[fname]) dl.href = EXTRA_FIG_URIS[fname];
        });
      [
        ['l0-gifImg','l0-dlGif0','embedding_3d_pretrain.gif'],
        ['l1-gifBlockImg','l1-dlGifBlock','lesson1_attention_and_swiglu.gif'],
        ['l1-gifFlowImg','l1-dlGifFlow','lesson1_forward_pass_flow.gif'],
        ['l2-gifImg','l2-dlGif2','lesson2_pretraining_live.gif'],
        ['l3-gifRaceImg','l3-dlGifRace','lesson3_forgetting_vs_replay.gif'],
        ['l3-gifImg','l3-dlGif3','embedding_3d_continual_stem.gif'],
        ['l4-gifImg','l4-dlGif4','lesson4_sft_mask_and_lens.gif'],
      ].forEach(([imgId, dlId, fname]) => {
          const im = document.getElementById(imgId), dl = document.getElementById(dlId);
          if (im && GIF_URIS[fname]) im.src = GIF_URIS[fname];
          if (dl && GIF_URIS[fname]) dl.href = GIF_URIS[fname];
        });
    }

    function esc(s) { return String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }
    function rrect(ctx, x, y, w, h, r) {
      if (ctx.roundRect) { ctx.beginPath(); ctx.roundRect(x, y, w, h, r); return; }
      ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r);
      ctx.arcTo(x + w, y + h, x, y + h, r); ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
    }

    function prepPaperCanvas(id, W, H) {
      const cvs = document.getElementById(id);
      const scale = 2;
      cvs.width = W * scale; cvs.height = H * scale;
      const ctx = cvs.getContext('2d');
      ctx.setTransform(scale, 0, 0, scale, 0, 0);
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = P.bg; ctx.fillRect(0, 0, W, H);
      return { cvs, ctx, W, H };
    }

    function paperDivColor(v, maxAbs) {
      const n = Math.max(-1, Math.min(1, v / Math.max(maxAbs, 1e-6)));
      const t = Math.pow(Math.abs(n), 0.72);
      const tgt = n >= 0 ? [59, 130, 246] : [220, 38, 38];
      return `rgb(${Math.round(255+(tgt[0]-255)*t*0.72)},${Math.round(255+(tgt[1]-255)*t*0.72)},${Math.round(255+(tgt[2]-255)*t*0.72)})`;
    }

    function paperAttnColor(v) {
      const t = Math.max(0, Math.min(1, v));
      return `rgb(${Math.round(255-22*t)},${Math.round(255-125*Math.pow(t,0.8))},${Math.round(255-205*Math.pow(t,0.72))})`;
    }

    const st = {
      step: 0, uni: false,
      l0Sent: 0, l0Stage: 'step0_random', l0WordA: 0, l0WordB: 1,
      l1Sub: 0, l1LensPrompt: 'stem_attn', l1LensStage: 'stage2b_stem_clean',
      l1AttStage: 'stage2b_stem_clean', l1AttLayer: 2, l1AttHead: -1,
      l1Word: 'cat', l1MatKind: 'l0_wgate', l1WStage: 'stage1_english',
      l2ProbKind: 'eng_story', l3Tab: 'stage2a_stem_naive',
      l4LensPrompt: 'qa_photo', l4Tab: 'stage3_posttrain_sft',
      l5Art: '0', l5Raw: false,
    };

    document.getElementById('hwMeta').textContent = `OPEN-SOURCE TRANSFORMER COURSE · ${D.model_config.params_m}M MODEL · RUNS LOCALLY (~1.4 GB MEMORY)`;

    // Minimal clean Markdown -> HTML converter (for both visual preview & rich X Articles paste!)
    function mdToHtml(md, lessonId, forClipboard) {
      const lines = md.split('\n');
      let out = [], inUl = false, inOl = false, inCode = false, codeBuf = [];
      function closeLists() {
        if (inUl) { out.push('</ul>'); inUl = false; }
        if (inOl) { out.push('</ol>'); inOl = false; }
      }
      function inlineFmt(s) {
        return esc(s)
          .replace(/\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>')
          .replace(/\[([^\]]+)\]\(([^)]+)\)/g, '$1')
          .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
          .replace(/\*([^*]+)\*/g, '<em>$1</em>')
          .replace(/`([^`]+)`/g, '<code>$1</code>');
      }
      lines.forEach(raw => {
        const line = raw.trim();
        if (line.startsWith('```')) {
          closeLists();
          if (!inCode) {
            inCode = true; codeBuf = [];
          } else {
            out.push(`<pre><code>${esc(codeBuf.join('\n'))}</code></pre>`);
            inCode = false; codeBuf = [];
          }
          return;
        }
        if (inCode) { codeBuf.push(raw); return; }
        if (!line) { closeLists(); return; }
        const imgM = line.match(/^!\[([^\]]*)\]\(([^)]+)\)$/);
        if (imgM) {
          closeLists();
          const alt = imgM[1], src = imgM[2];
          const fname = src.split('/').pop();
          if (forClipboard) {
            if (src.includes('covers/')) return; // Cover is uploaded in X Articles header slot
            const tag = fname.endsWith('.gif') ? 'Drop animated GIF here' : 'Drop image here';
            out.push(`<p><em>[${tag}: ${esc(fname)}]</em></p>`);
          } else {
            const uri = src.includes('covers/')
              ? COVER_URIS[lessonId]
              : (fname.endsWith('.gif') ? GIF_URIS[fname] : (EXTRA_FIG_URIS[fname] || FIGURE_URIS[lessonId]));
            if (uri) out.push(`<img src="${uri}" alt="${esc(alt)}" />`);
          }
          return;
        }
        if (line.startsWith('# '))  { closeLists(); out.push(`<h1>${inlineFmt(line.slice(2))}</h1>`); return; }
        if (line.startsWith('## ')) { closeLists(); out.push(`<h2>${inlineFmt(line.slice(3))}</h2>`); return; }
        if (line.startsWith('- ')) {
          if (inOl) { out.push('</ol>'); inOl = false; }
          if (!inUl) { out.push('<ul>'); inUl = true; }
          out.push(`<li>${inlineFmt(line.slice(2))}</li>`);
          return;
        }
        const olM = line.match(/^\d+\.\s+(.*)$/);
        if (olM) {
          if (inUl) { out.push('</ul>'); inUl = false; }
          if (!inOl) { out.push('<ol>'); inOl = true; }
          out.push(`<li>${inlineFmt(olM[1])}</li>`);
          return;
        }
        closeLists();
        out.push(`<p>${inlineFmt(line)}</p>`);
      });
      if (inCode && codeBuf.length) out.push(`<pre><code>${esc(codeBuf.join('\n'))}</code></pre>`);
      closeLists();
      return out.join('\n');
    }

    function mdToPlainPaste(md) {
      return md
        .replace(/^!\[[^\]]*\]\([^)]*covers\/[^)]*\)\s*\n+/gm, '')
        .replace(/^!\[[^\]]*\]\(([^)]+)\)$/gm, (_, p) => `[Drop ${p.endsWith('.gif') ? 'animated GIF' : 'image'} here: ${p.split('/').pop()}]`)
        .replace(/^```[a-zA-Z0-9_-]*\s*$/gm, '')
        .replace(/\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g, '$1 ($2)')
        .replace(/\[([^\]]+)\]\(([^)]+)\)/g, '$1')
        .replace(/^#\s+/gm, '')
        .replace(/^##\s+/gm, '\n')
        .replace(/\*\*([^*]+)\*\*/g, '$1')
        .replace(/`([^`]+)`/g, '$1')
        .trim();
    }

    // =========================================================================
    // LESSON 0
    // =========================================================================
    function renderL0() {
      const sBtns = document.getElementById('l0-sentBtns');
      sBtns.innerHTML = '';
      D.tokenizer_demos.forEach((demo, i) => {
        const b = document.createElement('button');
        b.textContent = demo.text;
        b.className = i === st.l0Sent ? 'btn-primary' : 'btn-soft';
        b.onclick = () => { st.l0Sent = i; renderL0(); };
        sBtns.appendChild(b);
      });

      const cur = D.tokenizer_demos[st.l0Sent];
      document.getElementById('l0-tokRow').innerHTML = cur.ids.map((id, i) => `
        <div class="tok-chip">
          <span class="tok-txt">${esc(cur.tokens[i] === '' ? '<space>' : cur.tokens[i].replace(/ /g, '␣'))}</span>
          <span class="tok-id">ID ${id}</span>
        </div>
      `).join('');

      document.getElementById('l0-mapStep0').classList.toggle('active', st.l0Stage === 'step0_random');
      document.getElementById('l0-mapStage1').classList.toggle('active', st.l0Stage === 'stage1_english');
      document.getElementById('l0-mapStage2b').classList.toggle('active', st.l0Stage === 'stage2b_stem_clean');

      const ex = XR.embedding_xray[st.l0Stage];
      const wPick = [0, 1, 2, 3, 4, 5, 10, 11, 12, 13];
      const boxA = document.getElementById('l0-wordABtns');
      const boxB = document.getElementById('l0-wordBBtns');
      boxA.innerHTML = ''; boxB.innerHTML = '';
      wPick.forEach(idx => {
        const w = ex.words[idx];
        const bA = document.createElement('button');
        bA.textContent = w;
        bA.className = 'btn-xs ' + (idx === st.l0WordA ? 'btn-primary' : 'btn-soft');
        bA.onclick = () => { st.l0WordA = idx; renderL0(); };
        boxA.appendChild(bA);

        const bB = document.createElement('button');
        bB.textContent = w;
        bB.className = 'btn-xs ' + (idx === st.l0WordB ? 'btn-primary' : 'btn-soft');
        bB.onclick = () => { st.l0WordB = idx; renderL0(); };
        boxB.appendChild(bB);
      });
      drawWordDNA();
    }

    function drawWordDNA() {
      const { ctx, W, H } = prepPaperCanvas('l0-dnaCanvas', 860, 325);
      const ex = XR.embedding_xray[st.l0Stage];
      const wA = ex.words[st.l0WordA], wB = ex.words[st.l0WordB];
      const sA = ex.strips_64[st.l0WordA], sB = ex.strips_64[st.l0WordB];
      const sim = ex.cosine_matrix[st.l0WordA][st.l0WordB];

      const lx = 24, lw = 475;
      ctx.fillStyle = P.ink; ctx.font = 'bold 13px "Segoe UI", Arial, sans-serif';
      ctx.fillText('First 64 of 384 Embedding Coordinates (E[i])', lx, 24);

      const maxAbs = Math.max(0.06, ...sA.map(Math.abs), ...sB.map(Math.abs));
      function drawStrip(word, grp, vals, y, norm) {
        rrect(ctx, lx, y, 88, 22, 5);
        ctx.fillStyle = grp === 'english' ? P.sky : P.rose; ctx.fill();
        ctx.strokeStyle = P.ink; ctx.lineWidth = 1.2; ctx.stroke();
        ctx.fillStyle = P.ink; ctx.font = 'bold 12px ui-monospace, monospace';
        ctx.fillText(`"${word}"`, lx + 8, y + 15);
        ctx.fillStyle = P.muted; ctx.font = '11px ui-monospace, monospace';
        ctx.fillText(`‖e‖ = ${norm.toFixed(2)}`, lx + 98, y + 15);
        const bh = 36, cw = lw / vals.length;
        vals.forEach((v, i) => {
          ctx.fillStyle = paperDivColor(v, maxAbs);
          ctx.fillRect(lx + i * cw, y + 27, Math.ceil(cw), bh);
        });
        ctx.strokeStyle = P.ink; ctx.lineWidth = 1.4;
        ctx.strokeRect(lx, y + 27, lw, bh);
      }
      drawStrip(wA, ex.groups[st.l0WordA], sA, 38, ex.norms[st.l0WordA]);
      drawStrip(wB, ex.groups[st.l0WordB], sB, 118, ex.norms[st.l0WordB]);

      ctx.font = '11px ui-monospace, monospace';
      ctx.fillStyle = P.redInk; ctx.fillText(`■ Negative (-${maxAbs.toFixed(2)})`, lx, 198);
      ctx.fillStyle = P.muted; ctx.fillText('□ 0.00', lx + 152, 198);
      ctx.fillStyle = P.blueInk; ctx.fillText(`■ Positive (+${maxAbs.toFixed(2)})`, lx + 220, 198);

      rrect(ctx, lx, 214, lw, 88, 10);
      ctx.fillStyle = P.gray; ctx.fill();
      ctx.strokeStyle = P.ink; ctx.lineWidth = 1.5; ctx.stroke();
      ctx.fillStyle = P.ink; ctx.font = 'bold 12.5px "Segoe UI", Arial, sans-serif';
      ctx.fillText(`384-D Cosine Similarity: cos("${wA}", "${wB}")`, lx + 14, 238);
      ctx.font = 'bold 21px ui-monospace, monospace';
      ctx.fillStyle = sim > 0.30 ? P.blueInk : (sim < -0.1 ? P.redInk : P.ink);
      ctx.fillText(`${sim >= 0 ? '+' : ''}${sim.toFixed(3)}`, lx + lw - 96, 241);

      const gx = lx + 14, gy = 256, gw = lw - 28, gh = 16;
      rrect(ctx, gx, gy, gw, gh, 5);
      ctx.fillStyle = P.bg; ctx.fill();
      ctx.strokeStyle = P.ink; ctx.lineWidth = 1.2; ctx.stroke();
      const mid = gx + gw / 2, barW = sim * (gw / 2);
      ctx.fillStyle = sim >= 0 ? P.sky : P.rose;
      if (barW >= 0) ctx.fillRect(mid, gy + 1, barW, gh - 2);
      else ctx.fillRect(mid + barW, gy + 1, -barW, gh - 2);
      ctx.strokeStyle = P.ink; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(mid, gy - 3); ctx.lineTo(mid, gy + gh + 3); ctx.stroke();
      ctx.fillStyle = P.muted; ctx.font = '11px ui-monospace, monospace';
      ctx.fillText('-1.0', gx, 289); ctx.fillText('0.0', mid - 10, 289); ctx.fillText('+1.0', gx + gw - 28, 289);

      const idxList = [0, 1, 2, 3, 4, 5, 10, 11, 12, 13];
      const rx = 582, ry = 44, cell = 23.5;
      ctx.fillStyle = P.ink; ctx.font = 'bold 13px "Segoe UI", Arial, sans-serif';
      ctx.fillText('10×10 Cosine Matrix (384-D)', rx - 6, 24);

      idxList.forEach((ri, r) => {
        ctx.fillStyle = P.ink; ctx.font = '11px ui-monospace, monospace'; ctx.textAlign = 'right';
        ctx.fillText(ex.words[ri].slice(0, 7), rx - 6, ry + r * cell + 15);
        idxList.forEach((ci, c) => {
          const val = ex.cosine_matrix[ri][ci];
          ctx.fillStyle = paperDivColor(val, 1.0);
          ctx.fillRect(rx + c * cell, ry + r * cell, cell, cell);
          ctx.strokeStyle = '#D1D5DB'; ctx.lineWidth = 0.6;
          ctx.strokeRect(rx + c * cell, ry + r * cell, cell, cell);
          if ((ri === st.l0WordA && ci === st.l0WordB) || (ri === st.l0WordB && ci === st.l0WordA)) {
            ctx.strokeStyle = P.ink; ctx.lineWidth = 2.4;
            ctx.strokeRect(rx + c * cell + 1, ry + r * cell + 1, cell - 2, cell - 2);
          }
        });
      });
      ctx.strokeStyle = P.ink; ctx.lineWidth = 1.5;
      ctx.strokeRect(rx, ry, idxList.length * cell, idxList.length * cell);
      ctx.textAlign = 'left';
      idxList.forEach((ci, c) => {
        ctx.save();
        ctx.translate(rx + c * cell + 11, ry + idxList.length * cell + 8);
        ctx.rotate(Math.PI / 3);
        ctx.fillStyle = P.ink; ctx.font = '10.5px ui-monospace, monospace';
        ctx.fillText(ex.words[ci].slice(0, 7), 0, 0);
        ctx.restore();
      });

      document.getElementById('l0-dnaNote').innerHTML =
        `<strong>Figure 1b:</strong> ${esc(D.stages[st.l0Stage].title)} — <code>cos("${esc(wA)}", "${esc(wB)}") = ${sim >= 0 ? '+' : ''}${sim.toFixed(3)}</code> (outlined cells in 384-D cosine matrix).`;
    }

    // =========================================================================
    // LESSON 1
    // =========================================================================
    function renderL1() {
      document.querySelectorAll('.l1-sub').forEach((b, i) => { b.className = 'l1-sub' + (i === st.l1Sub ? ' btn-primary' : ''); });
      [0, 1, 2, 3].forEach(i => document.getElementById('l1-sub' + i).classList.toggle('hidden', i !== st.l1Sub));
      if (st.l1Sub === 0) drawLogitLens('l1-lensCanvas', st.l1LensStage, st.l1LensPrompt);
      if (st.l1Sub === 1) drawFullAttention();
      if (st.l1Sub === 2) { drawLayerEnergy(); renderTinyGate(); }
      if (st.l1Sub === 3) drawWeightMicroscope();
    }

    function drawLogitLens(canvasId, stageKey, promptKey) {
      const { ctx, W, H } = prepPaperCanvas(canvasId, 860, 350);
      const tr = XR.traces[stageKey][promptKey];
      const steps = tr.logit_lens;

      ctx.fillStyle = P.ink; ctx.font = 'bold 13px "Segoe UI", Arial, sans-serif';
      ctx.fillText(`Prompt: "${tr.prompt.replace(/\\n/g, ' ')}"   |   Stage: ${D.stages[stageKey].title}`, 20, 24);

      const startY = 44, rowH = 42, colL = 82, barX = 170, barW = 305;
      steps.forEach((s, i) => {
        const y = startY + i * rowH;
        const t0 = s.top[0], t1 = s.top[1], t2 = s.top[2];
        const isLast = (i === steps.length - 1);

        rrect(ctx, 18, y + 4, 54, 28, 6);
        ctx.fillStyle = i === 0 ? P.rose : (isLast ? P.mint : P.gray); ctx.fill();
        ctx.strokeStyle = P.ink; ctx.lineWidth = 1.4; ctx.stroke();
        ctx.fillStyle = P.ink; ctx.font = 'bold 11.5px ui-monospace, monospace'; ctx.textAlign = 'center';
        ctx.fillText(s.layer, 45, y + 22);

        if (i < steps.length - 1) {
          ctx.strokeStyle = P.ink; ctx.lineWidth = 1.4;
          ctx.beginPath(); ctx.moveTo(45, y + 32); ctx.lineTo(45, y + rowH + 4); ctx.stroke();
        }

        ctx.textAlign = 'left';
        rrect(ctx, colL, y + 4, 80, 28, 6);
        ctx.fillStyle = isLast ? P.mint : P.bg; ctx.fill();
        ctx.strokeStyle = P.ink; ctx.lineWidth = 1.2; ctx.stroke();
        ctx.fillStyle = P.ink; ctx.font = 'bold 12px ui-monospace, monospace';
        const lbl = t0.tok.trim() === '' ? '␣' : t0.tok.replace(/^ /, '␣').slice(0, 9);
        ctx.fillText(lbl, colL + 8, y + 22);

        rrect(ctx, barX, y + 8, barW, 20, 4);
        ctx.fillStyle = P.bg; ctx.fill();
        ctx.strokeStyle = P.ink; ctx.lineWidth = 1.2; ctx.stroke();
        rrect(ctx, barX, y + 8, Math.max(4, Math.min(barW, t0.p * barW)), 20, 4);
        ctx.fillStyle = isLast ? P.mint : (i === 3 ? P.peach : P.sky);
        ctx.fill(); ctx.strokeStyle = P.ink; ctx.lineWidth = 1.1; ctx.stroke();

        ctx.fillStyle = P.ink; ctx.font = 'bold 11.5px ui-monospace, monospace';
        ctx.fillText(`${(t0.p * 100).toFixed(1)}%`, barX + barW + 10, y + 22);
        ctx.fillStyle = P.muted; ctx.font = '11px ui-monospace, monospace';
        ctx.fillText(`#2 "${t1.tok.replace(/^ /, '␣').slice(0,7)}" ${(t1.p*100).toFixed(0)}%  ·  #3 "${t2.tok.replace(/^ /, '␣').slice(0,7)}" ${(t2.p*100).toFixed(0)}%`, barX + barW + 66, y + 22);
        ctx.fillStyle = P.ink; ctx.font = 'bold 11px ui-monospace, monospace';
        ctx.fillText(`H=${s.entropy.toFixed(2)}`, W - 88, y + 22);
      });

      if (canvasId === 'l1-lensCanvas') {
        document.querySelectorAll('.l1-lensPrompt').forEach(b => b.classList.toggle('active', b.dataset.p === st.l1LensPrompt));
        document.querySelectorAll('.l1-lensStage').forEach(b => b.classList.toggle('active', b.dataset.s === st.l1LensStage));
        const lastT = steps[steps.length - 1].top[0];
        document.getElementById('l1-lensNote').innerHTML =
          `<strong>Figure 2b:</strong> Intermediate Logit Lens readout (Embed → L5). Final L5 prediction: <code>"${esc(lastT.tok.trim() || lastT.tok)}"</code> (${(lastT.p*100).toFixed(1)}%, entropy H = ${steps[steps.length-1].entropy.toFixed(2)} nats).`;
      }
    }

    function drawFullAttention() {
      document.querySelectorAll('.l1-attStage').forEach(b => b.classList.toggle('active', b.dataset.s === st.l1AttStage));
      document.querySelectorAll('.l1-lay').forEach(b => b.classList.toggle('active', parseInt(b.dataset.l, 10) === st.l1AttLayer));
      document.querySelectorAll('.l1-hd').forEach(b => b.classList.toggle('active', parseInt(b.dataset.h, 10) === st.l1AttHead));

      const { ctx, W, H } = prepPaperCanvas('l1-attCanvas', 860, 340);
      const tr = XR.traces[st.l1AttStage].stem_attn;
      const toks = tr.tokens;
      const lay = tr.attn_layers[st.l1AttLayer];
      const mat = st.l1AttHead === -1 ? lay.avg : lay.heads[st.l1AttHead];
      const n = toks.length;
      const headLabel = st.l1AttHead === -1 ? 'Head-Avg' : `Head ${st.l1AttHead}`;

      const mx = 96, my = 56, cell = 34;
      ctx.fillStyle = P.ink; ctx.font = 'bold 13px "Segoe UI", Arial, sans-serif';
      ctx.fillText(`${n}×${n} Causal Attention Matrix (L${st.l1AttLayer} · ${headLabel})`, 22, 24);

      for (let r = 0; r < n; r++) {
        ctx.fillStyle = P.ink; ctx.font = 'bold 11.5px ui-monospace, monospace'; ctx.textAlign = 'right';
        ctx.fillText((toks[r].trim() || toks[r]).slice(0, 8), mx - 8, my + r * cell + 21);
        for (let c = 0; c < n; c++) {
          const cx = mx + c * cell, cy = my + r * cell;
          if (c > r) {
            ctx.fillStyle = P.gray; ctx.fillRect(cx, cy, cell, cell);
            ctx.strokeStyle = '#9CA3AF'; ctx.lineWidth = 1;
            ctx.beginPath(); ctx.moveTo(cx + 5, cy + 5); ctx.lineTo(cx + cell - 5, cy + cell - 5); ctx.stroke();
          } else {
            const v = mat[r][c];
            ctx.fillStyle = paperAttnColor(v); ctx.fillRect(cx, cy, cell, cell);
            ctx.fillStyle = P.ink; ctx.font = 'bold 10.5px ui-monospace, monospace'; ctx.textAlign = 'center';
            ctx.fillText(`${Math.round(v * 100)}`, cx + cell / 2, cy + 21);
          }
          ctx.strokeStyle = P.ink; ctx.lineWidth = 0.9; ctx.strokeRect(cx, cy, cell, cell);
        }
      }
      for (let c = 0; c < n; c++) {
        ctx.fillStyle = P.ink; ctx.font = '11px ui-monospace, monospace'; ctx.textAlign = 'center';
        ctx.fillText((toks[c].trim() || toks[c]).slice(0, 6), mx + c * cell + cell / 2, my - 8);
      }
      ctx.textAlign = 'left';
      ctx.fillStyle = P.muted; ctx.font = '11px "Segoe UI", Arial, sans-serif';
      ctx.fillText('╲ Upper triangle masked to -∞ (causal mask)', mx, my + n * cell + 20);

      const ax0 = 408, aw = W - ax0 - 24;
      const lastRow = mat[n - 1];
      ctx.fillStyle = P.ink; ctx.font = 'bold 13px "Segoe UI", Arial, sans-serif';
      ctx.fillText(`Attention Weights Into Final Query "${toks[n - 1].trim()}"`, ax0, 24);

      const xs = toks.map((_, i) => ax0 + 28 + (i * (aw - 56)) / (n - 1));
      const yTop = 104, yBot = H - 62, qx = xs[n - 1];

      lastRow.forEach((w, j) => {
        ctx.strokeStyle = P.ink; ctx.lineWidth = Math.max(1.0, w * 14);
        ctx.globalAlpha = Math.max(0.22, Math.min(1, w * 2.6));
        ctx.beginPath(); ctx.moveTo(xs[j], yTop + 16);
        ctx.bezierCurveTo(xs[j], (yTop + yBot) / 2, qx, (yTop + yBot) / 2, qx, yBot - 16);
        ctx.stroke(); ctx.globalAlpha = 1;
        ctx.fillStyle = w > 0.22 ? P.ink : P.muted;
        ctx.font = 'bold 11.5px ui-monospace, monospace'; ctx.textAlign = 'center';
        ctx.fillText(`${Math.round(w * 100)}%`, xs[j], yTop - 22);
      });

      toks.forEach((t, j) => {
        rrect(ctx, xs[j] - 28, yTop - 14, 56, 30, 6);
        ctx.fillStyle = lastRow[j] > 0.22 ? P.peach : P.bg; ctx.fill();
        ctx.strokeStyle = P.ink; ctx.lineWidth = 1.4; ctx.stroke();
        ctx.fillStyle = P.ink; ctx.font = 'bold 11px "Segoe UI", Arial, sans-serif'; ctx.textAlign = 'center';
        ctx.fillText((t.trim() || t).slice(0, 7), xs[j], yTop + 5);
      });

      rrect(ctx, qx - 56, yBot - 16, 112, 34, 7);
      ctx.fillStyle = P.lavender; ctx.fill(); ctx.strokeStyle = P.ink; ctx.lineWidth = 1.6; ctx.stroke();
      ctx.fillStyle = P.ink; ctx.font = 'bold 12px "Segoe UI", Arial, sans-serif';
      ctx.fillText(`Query: "${toks[n - 1].trim()}"`, qx, yBot + 5);
      ctx.textAlign = 'left';

      const maxIdx = lastRow.indexOf(Math.max(...lastRow));
      document.getElementById('l1-attNote').innerHTML =
        `<strong>Figure 2b:</strong> ${esc(D.stages[st.l1AttStage].title)} · L${st.l1AttLayer} (${headLabel}) — peak weight ${(lastRow[maxIdx] * 100).toFixed(1)}% from <code>"${esc(toks[n - 1].trim())}"</code> to <code>"${esc(toks[maxIdx].trim() || toks[maxIdx])}"</code>.`;
    }

    function drawLayerEnergy() {
      const { ctx, W, H } = prepPaperCanvas('l1-energyCanvas', 860, 285);
      const en = XR.traces.stage2b_stem_clean.stem_attn.energy;
      ctx.fillStyle = P.ink; ctx.font = 'bold 13px "Segoe UI", Arial, sans-serif';
      ctx.fillText('Measured Residual Update Norms (Stage 2B on "Plants use sunlight to make")', 22, 22);

      const padL = 54, padR = 24, padT = 52, padB = 44;
      const chartW = W - padL - padR, chartH = H - padT - padB, maxV = 24;

      ctx.strokeStyle = P.grid; ctx.lineWidth = 1;
      [0, 6, 12, 18, 24].forEach(g => {
        const y = padT + chartH - (g / maxV) * chartH;
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
        ctx.fillStyle = P.ink; ctx.font = '11px ui-monospace, monospace'; ctx.textAlign = 'right';
        ctx.fillText(String(g), padL - 8, y + 4);
      });
      ctx.strokeStyle = P.ink; ctx.lineWidth = 1.4; ctx.strokeRect(padL, padT, chartW, chartH);
      ctx.textAlign = 'left';

      const grpW = chartW / en.length, bw = 28;
      en.forEach((e, i) => {
        const gx = padL + i * grpW + grpW * 0.16;
        const hA = Math.min(chartH, (e.attn_norm / maxV) * chartH);
        const hM = Math.min(chartH, (e.mlp_norm / maxV) * chartH);

        ctx.fillStyle = P.peach; ctx.fillRect(gx, padT + chartH - hA, bw, hA);
        ctx.strokeStyle = P.ink; ctx.lineWidth = 1.2; ctx.strokeRect(gx, padT + chartH - hA, bw, hA);
        ctx.fillStyle = P.ink; ctx.font = 'bold 10.5px ui-monospace, monospace'; ctx.textAlign = 'center';
        ctx.fillText(e.attn_norm.toFixed(1), gx + bw / 2, padT + chartH - hA - 5);

        ctx.fillStyle = P.sky; ctx.fillRect(gx + bw + 6, padT + chartH - hM, bw, hM);
        ctx.strokeStyle = P.ink; ctx.strokeRect(gx + bw + 6, padT + chartH - hM, bw, hM);
        ctx.fillStyle = P.ink;
        ctx.fillText(e.mlp_norm.toFixed(1), gx + bw + 6 + bw / 2, padT + chartH - hM - 5);

        ctx.fillStyle = P.ink; ctx.font = 'bold 12px ui-monospace, monospace';
        ctx.fillText(e.layer, gx + bw + 3, H - 24);
        ctx.fillStyle = P.muted; ctx.font = '10.5px ui-monospace, monospace';
        ctx.fillText(`SiLU ${e.swiglu_active_pct}%`, gx + bw + 3, H - 8);
      });
      ctx.textAlign = 'left';

      ctx.fillStyle = P.peach; ctx.fillRect(padL, 33, 14, 11); ctx.strokeStyle = P.ink; ctx.strokeRect(padL, 33, 14, 11);
      ctx.fillStyle = P.ink; ctx.font = 'bold 11.5px "Segoe UI", Arial, sans-serif';
      ctx.fillText('‖Δ_Attention‖ (Cross-Token Mixing)', padL + 20, 42);
      ctx.fillStyle = P.sky; ctx.fillRect(padL + 265, 33, 14, 11); ctx.strokeStyle = P.ink; ctx.strokeRect(padL + 265, 33, 14, 11);
      ctx.fillStyle = P.ink; ctx.fillText('‖Δ_MLP‖ (SwiGLU Feed-Forward)', padL + 285, 42);
    }

    function renderTinyGate() {
      document.querySelectorAll('.l1-word').forEach(b => { b.className = 'l1-word' + (b.dataset.w === st.l1Word ? ' btn-primary' : ''); });
      const x = st.l1Word === 'cat' ? [0.8, 0.2, -0.5] : [-0.6, 0.9, 0.4];
      const detectors = [
        { name: 'Column 1 · w = [+1.0, +0.3, -1.0]', w: [1.0, 0.3, -1.0] },
        { name: 'Column 2 · w = [-0.8, +1.0, +0.6]', w: [-0.8, 1.0, 0.6] },
        { name: 'Column 3 · w = [-0.2, -0.5, -0.3]', w: [-0.2, -0.5, -0.3] },
      ];
      document.getElementById('l1-matmulView').innerHTML = detectors.map(det => {
        const z = x[0] * det.w[0] + x[1] * det.w[1] + x[2] * det.w[2];
        const y = z / (1 + Math.exp(-z));
        const on = y > 0.1;
        const pct = Math.min(100, Math.max(4, Math.abs(y) * 65));
        return `<div class="quote-box" style="padding:10px 14px; background:${on ? '#D5F0DB' : '#F3F4F6'};">
          <div class="between">
            <strong class="mono small">${det.name}</strong>
            <span class="mono small">x·w = <strong>${z.toFixed(2)}</strong> → SiLU = <strong>${y.toFixed(2)} ${on ? '(active)' : '(near 0)'}</strong></span>
          </div>
          <div style="margin-top:6px; height:8px; border-radius:4px; background:#FFFFFF; border:1px solid #111827; overflow:hidden;">
            <div style="width:${pct}%; height:100%; background:${on ? '#111827' : '#9CA3AF'};"></div>
          </div>
        </div>`;
      }).join('');
    }

    function drawWeightMicroscope() {
      document.querySelectorAll('.l1-matKind').forEach(b => b.classList.toggle('active', b.dataset.k === st.l1MatKind));
      document.querySelectorAll('.l1-wStage').forEach(b => b.classList.toggle('active', b.dataset.s === st.l1WStage));

      const { ctx, W, H } = prepPaperCanvas('l1-weightCanvas', 860, 320);
      const m0 = XR.weights_16.step0_random[st.l1MatKind];
      const m1 = XR.weights_16[st.l1WStage][st.l1MatKind];
      const flat0 = m0.flat().map(Math.abs), flat1 = m1.flat().map(Math.abs);
      const maxAbs = Math.max(0.05, ...flat0, ...flat1);
      const mean0 = flat0.reduce((a, b) => a + b, 0) / flat0.length;
      const mean1 = flat1.reduce((a, b) => a + b, 0) / flat1.length;

      function drawGrid(mat, ox, oy, title, sub) {
        const cell = 14;
        ctx.fillStyle = P.ink; ctx.font = 'bold 13px "Segoe UI", Arial, sans-serif'; ctx.fillText(title, ox, oy - 22);
        ctx.fillStyle = P.muted; ctx.font = '11.5px ui-monospace, monospace'; ctx.fillText(sub, ox, oy - 7);
        for (let r = 0; r < 16; r++) for (let c = 0; c < 16; c++) {
          ctx.fillStyle = paperDivColor(mat[r][c], maxAbs);
          ctx.fillRect(ox + c * cell, oy + r * cell, cell, cell);
        }
        ctx.strokeStyle = P.ink; ctx.lineWidth = 1.6; ctx.strokeRect(ox, oy, 16 * cell, 16 * cell);
      }

      const nm = st.l1MatKind === 'l0_wgate' ? 'Layer 0 W_gate' : 'Layer 0 W_q';
      drawGrid(m0, 48, 56, `Step 0 (Gaussian Init N(0, 0.02)) · ${nm}`, `mean |w| = ${mean0.toFixed(4)}`);
      drawGrid(m1, 492, 56, `${D.stages[st.l1WStage].title} · ${nm}`, `mean |w| = ${mean1.toFixed(4)} (${(mean1 / mean0).toFixed(1)}×)`);

      ctx.strokeStyle = P.ink; ctx.lineWidth = 2.0;
      ctx.beginPath(); ctx.moveTo(322, 168); ctx.lineTo(448, 168); ctx.stroke();
      ctx.fillStyle = P.ink;
      ctx.beginPath(); ctx.moveTo(454, 168); ctx.lineTo(442, 161); ctx.lineTo(442, 175); ctx.closePath(); ctx.fill();
      ctx.font = 'bold 11.5px "Segoe UI", Arial, sans-serif'; ctx.textAlign = 'center';
      ctx.fillText('AdamW Updates', 385, 155); ctx.textAlign = 'left';

      const lx = 48, ly = 294, lw = 224;
      for (let i = 0; i < lw; i++) {
        ctx.fillStyle = paperDivColor(((i / lw) * 2 - 1) * maxAbs, maxAbs);
        ctx.fillRect(lx + i, ly, 1.5, 10);
      }
      ctx.strokeStyle = P.ink; ctx.lineWidth = 1; ctx.strokeRect(lx, ly, lw, 10);
      ctx.fillStyle = P.ink; ctx.font = '11px ui-monospace, monospace';
      ctx.fillText(`-${maxAbs.toFixed(3)}`, lx, ly + 22);
      ctx.fillText('0.000', lx + lw / 2 - 18, ly + 22);
      ctx.fillText(`+${maxAbs.toFixed(3)}`, lx + lw - 46, ly + 22);

      document.getElementById('l1-weightNote').innerHTML =
        `<strong>Figure 2d:</strong> Top-left 16×16 parameter slice of <code>${nm}</code> comparing Step 0 initialization with ${esc(D.stages[st.l1WStage].title)}.`;
    }

    // =========================================================================
    // LESSON 2
    // =========================================================================
    function renderL2() {
      document.getElementById('l2-probEng').classList.toggle('active', st.l2ProbKind === 'eng_story');
      document.getElementById('l2-probStem').classList.toggle('active', st.l2ProbKind === 'stem_prefix');

      const s0 = D.stages.step0_random, s1 = D.stages.stage1_english;
      const box = document.getElementById('l2-compareBox');
      if (st.l2ProbKind === 'eng_story') {
        box.innerHTML = `
          <div class="quote-box" style="background:#FBE2E5;">
            <div class="small tag-bad">Step 0 (Random Init) · Eng PPL = ${s0.english_val.ppl}</div>
            <p class="small muted" style="margin-top:6px;">Prompt: "${esc(s0.english_samples[0].prompt)}"</p>
            <p class="mono small">→ "${esc(s0.english_samples[0].output.slice(0, 120))}"</p>
          </div>
          <div class="quote-box" style="background:#D5F0DB;">
            <div class="small tag-good">Stage 1 (English-Only Pretrain) · Eng PPL = ${s1.english_val.ppl}</div>
            <p class="small muted" style="margin-top:6px;">Prompt: "${esc(s1.english_samples[0].prompt)}"</p>
            <p class="small" style="font-weight:600;">→ "${esc(s1.english_samples[0].output)}"</p>
          </div>`;
      } else {
        box.innerHTML = `
          <div class="quote-box" style="background:#FCE4C2;">
            <div class="small tag-warn">Stage 1 on Held-Out STEM Prefixes (SciQ-200 = ${s1.sciq_mc_200.acc_pct}%)</div>
            <p class="small muted" style="margin-top:6px;">Prompt: "${esc(s1.stem_base_samples[0].prompt)}"</p>
            <p class="small" style="font-weight:700;">→ "${esc(s1.stem_base_samples[0].output)}"</p>
            <p class="small muted" style="margin-top:8px;">Prompt: "${esc(s1.stem_base_samples[1].prompt)}"</p>
            <p class="small" style="font-weight:700;">→ "${esc(s1.stem_base_samples[1].output)}"</p>
          </div>
          <div class="quote-box" style="background:#F3F4F6;">
            <div class="small tag-warn">Stage 1 on "Question: What is photosynthesis?"</div>
            <p class="small" style="margin-top:6px; font-weight:700;">→ "${esc(s1.qa_samples[2].output)}"</p>
            <p class="small muted" style="margin-top:10px;">With no STEM data in Stage 1, completions follow the story distribution learned during pretraining.</p>
          </div>`;
      }
      drawL2ProbAndDrift();
    }

    function drawL2ProbAndDrift() {
      const { ctx, W, H } = prepPaperCanvas('l2-probCanvas', 860, 285);
      const t0 = XR.traces.step0_random[st.l2ProbKind].final_top8.slice(0, 6);
      const t1 = XR.traces.stage1_english[st.l2ProbKind].final_top8.slice(0, 6);

      ctx.fillStyle = P.ink; ctx.font = 'bold 13px "Segoe UI", Arial, sans-serif';
      const pLbl = st.l2ProbKind === 'eng_story' ? '"...Lily found a ___"' : '"Photosynthesis is the process plants use to ___"';
      ctx.fillText(`Stage 1 Top-6 Next Tokens: ${pLbl}`, 20, 24);

      const maxP = Math.max(0.15, ...t1.map(x => x.p));
      const lx = 20, barX = 112, barW = 245;
      t1.forEach((item, i) => {
        const y = 46 + i * 36;
        ctx.fillStyle = P.ink; ctx.font = 'bold 12px ui-monospace, monospace';
        ctx.fillText(item.tok.replace(/^ /, '␣').slice(0, 10), lx, y + 18);
        ctx.fillStyle = P.bg; ctx.fillRect(barX, y + 4, barW, 18);
        ctx.strokeStyle = P.ink; ctx.lineWidth = 1.1; ctx.strokeRect(barX, y + 4, barW, 18);
        ctx.fillStyle = st.l2ProbKind === 'eng_story' ? P.mint : P.peach;
        const fw = Math.max(4, (item.p / maxP) * barW);
        ctx.fillRect(barX, y + 4, fw, 18); ctx.strokeRect(barX, y + 4, fw, 18);
        ctx.fillStyle = P.ink; ctx.font = 'bold 11.5px ui-monospace, monospace';
        ctx.fillText(`${(item.p * 100).toFixed(1)}%`, barX + barW + 8, y + 17);
      });
      ctx.fillStyle = P.muted; ctx.font = '11px ui-monospace, monospace';
      ctx.fillText(`Step 0 baseline max probability: ${(t0[0].p * 100).toFixed(2)}% across 4,096 tokens.`, lx, H - 12);

      const rx = 455, rw = W - rx - 24;
      ctx.fillStyle = P.ink; ctx.font = 'bold 13px "Segoe UI", Arial, sans-serif';
      ctx.fillText('Relative Weight Movement (Step 0 → Stage 1)', rx, 24);
      const dr = XR.drifts.pretrain_s0_to_s1, maxD = 420;
      dr.forEach((r, i) => {
        const y = 46 + i * 32;
        ctx.fillStyle = P.ink; ctx.font = 'bold 12px ui-monospace, monospace'; ctx.fillText(r.name, rx, y + 16);
        const bx = rx + 58, bw = rw - 118;
        ctx.fillStyle = P.bg; ctx.fillRect(bx, y + 4, bw, 16);
        ctx.strokeStyle = P.ink; ctx.lineWidth = 1.1; ctx.strokeRect(bx, y + 4, bw, 16);
        const fw = Math.max(4, (Math.min(maxD, r.total_pct) / maxD) * bw);
        ctx.fillStyle = i === 0 ? P.rose : P.sky;
        ctx.fillRect(bx, y + 4, fw, 16); ctx.strokeRect(bx, y + 4, fw, 16);
        ctx.fillStyle = P.ink; ctx.font = 'bold 11.5px ui-monospace, monospace';
        ctx.fillText(`+${r.total_pct.toFixed(0)}%`, bx + bw + 8, y + 16);
      });
    }

    // =========================================================================
    // LESSON 3
    // =========================================================================
    function renderL3() {
      document.getElementById('l3-btnNaive').classList.toggle('active', st.l3Tab === 'stage2a_stem_naive');
      document.getElementById('l3-btnClean').classList.toggle('active', st.l3Tab === 'stage2b_stem_clean');

      const s = D.stages[st.l3Tab], isNaive = st.l3Tab === 'stage2a_stem_naive';
      const topEng = XR.traces[st.l3Tab].eng_story.final_top8.slice(0, 3)
        .map(t => `"${t.tok.trim()}" ${(t.p * 100).toFixed(1)}%`).join(' · ');

      document.getElementById('l3-outBox').innerHTML = `
        <div class="quote-box" style="background:${isNaive ? '#FBE2E5' : '#D5F0DB'};">
          <div class="small ${isNaive ? 'tag-bad' : 'tag-good'}">English Held-Out · Eng BPB = ${s.english_val.bpb} (PPL ${s.english_val.ppl})</div>
          <p class="small muted" style="margin-top:4px;">Top-3 Next Tokens: <span class="mono">${esc(topEng)}</span></p>
          <p class="small muted" style="margin-top:6px;">Prompt: "${esc(s.english_samples[0].prompt)}"</p>
          <p class="small" style="font-weight:700;">→ "${esc(s.english_samples[0].output)}"</p>
        </div>
        <div class="quote-box" style="background:#CBE8F6;">
          <div class="small tag-good">STEM Held-Out · STEM BPB = ${s.stem_val.bpb} (PPL ${s.stem_val.ppl})</div>
          <p class="small muted" style="margin-top:6px;">Prompt: "${esc(s.stem_base_samples[0].prompt)}"</p>
          <p class="small" style="font-weight:700;">→ "${esc(s.stem_base_samples[0].output)}"</p>
        </div>`;
      drawDriftShockwave();
    }

    function drawDriftShockwave() {
      const { ctx, W, H } = prepPaperCanvas('l3-driftCanvas', 860, 305);
      const dNaive = XR.drifts.naive_s1_to_s2a, dClean = XR.drifts.clean_s1_to_s2b;

      ctx.fillStyle = P.ink; ctx.font = 'bold 13px "Segoe UI", Arial, sans-serif';
      ctx.fillText('Relative L2 Weight Drift From Stage 1', 20, 22);
      ctx.fillStyle = P.rose; ctx.fillRect(20, 32, 13, 10); ctx.strokeStyle = P.ink; ctx.strokeRect(20, 32, 13, 10);
      ctx.fillStyle = P.ink; ctx.font = 'bold 11px "Segoe UI", Arial, sans-serif'; ctx.fillText('Stage 2A (STEM Only)', 38, 41);
      ctx.fillStyle = P.sky; ctx.fillRect(185, 32, 13, 10); ctx.strokeStyle = P.ink; ctx.strokeRect(185, 32, 13, 10);
      ctx.fillStyle = P.ink; ctx.fillText('Stage 2B (Replay + KL)', 203, 41);

      const maxD = 50, bx = 76, bw = 290;
      dNaive.forEach((rn, i) => {
        const rc = dClean[i], y = 58 + i * 33;
        ctx.fillStyle = P.ink; ctx.font = 'bold 11.5px ui-monospace, monospace'; ctx.fillText(rn.name, 20, y + 16);
        const wn = Math.max(4, (Math.min(maxD, rn.total_pct) / maxD) * bw);
        ctx.fillStyle = P.rose; ctx.fillRect(bx, y + 2, wn, 11); ctx.strokeStyle = P.ink; ctx.lineWidth = 1; ctx.strokeRect(bx, y + 2, wn, 11);
        ctx.fillStyle = P.redInk; ctx.font = 'bold 10.5px ui-monospace, monospace'; ctx.fillText(`${rn.total_pct.toFixed(1)}%`, bx + wn + 5, y + 11);
        const wc = Math.max(4, (Math.min(maxD, rc.total_pct) / maxD) * bw);
        ctx.fillStyle = P.sky; ctx.fillRect(bx, y + 15, wc, 11); ctx.strokeStyle = P.ink; ctx.strokeRect(bx, y + 15, wc, 11);
        ctx.fillStyle = P.blueInk; ctx.fillText(`${rc.total_pct.toFixed(1)}%`, bx + wc + 5, y + 24);
      });

      const diffA = XR.diffs_16.naive_s2a_minus_s1, diffB = XR.diffs_16.clean_s2b_minus_s1;
      const maxAbs = Math.max(0.02, ...diffA.flat().map(Math.abs), ...diffB.flat().map(Math.abs));
      ctx.fillStyle = P.ink; ctx.font = 'bold 13px "Segoe UI", Arial, sans-serif';
      ctx.fillText('16×16 Weight-Diff Slice (Layer 0 W_gate)', 458, 22);

      function drawDiff(mat, ox, oy, label) {
        const cell = 11.5;
        ctx.fillStyle = P.ink; ctx.font = 'bold 11.5px "Segoe UI", Arial, sans-serif'; ctx.fillText(label, ox, oy - 8);
        for (let r = 0; r < 16; r++) for (let c = 0; c < 16; c++) {
          ctx.fillStyle = paperDivColor(mat[r][c], maxAbs);
          ctx.fillRect(ox + c * cell, oy + r * cell, cell, cell);
        }
        ctx.strokeStyle = P.ink; ctx.lineWidth = 1.5; ctx.strokeRect(ox, oy, 16 * cell, 16 * cell);
      }
      drawDiff(diffA, 458, 66, 'Stage 2A (W_2A − W_1)');
      drawDiff(diffB, 660, 66, 'Stage 2B (W_2B − W_1)');
      ctx.fillStyle = P.muted; ctx.font = '11px "Segoe UI", Arial, sans-serif';
      ctx.fillText('Stronger red/blue tint indicates larger per-parameter shift on shared weights.', 458, 282);
    }

    // =========================================================================
    // LESSON 4
    // =========================================================================
    function renderL4() {
      document.getElementById('l4-qPhoto').classList.toggle('active', st.l4LensPrompt === 'qa_photo');
      document.getElementById('l4-qGrav').classList.toggle('active', st.l4LensPrompt === 'qa_gravity');
      document.getElementById('l4-btnBase').classList.toggle('active', st.l4Tab === 'stage2b_stem_clean');
      document.getElementById('l4-btnSft').classList.toggle('active', st.l4Tab === 'stage3_posttrain_sft');
      drawBaseVsSftLens();

      const s = D.stages[st.l4Tab];
      document.getElementById('l4-qaGrid').innerHTML = s.qa_samples.slice(0, 8).map(r => `
        <div class="quote-box" style="background:${st.l4Tab === 'stage3_posttrain_sft' ? '#FFFFFF' : '#F9FAFB'};">
          <div class="small muted mono">${esc(r.domain.toUpperCase())} · Question:</div>
          <div style="font-weight:700; margin-bottom:4px;">${esc(r.question)}</div>
          <div class="small ${st.l4Tab === 'stage3_posttrain_sft' ? 'tag-good' : 'tag-warn'}">→ ${esc(r.output || '(empty)')}</div>
        </div>
      `).join('');

      const order = ['step0_random', 'stage1_english', 'stage2a_stem_naive', 'stage2b_stem_clean', 'stage3_posttrain_sft'];
      document.getElementById('l4-scoreBody').innerHTML = order.map(k => {
        const x = D.stages[k];
        return `<tr>
          <td><strong>${esc(x.title)}</strong></td>
          <td class="num">${x.english_val.bpb.toFixed(3)}</td>
          <td class="num">${x.english_val.ppl.toFixed(1)}</td>
          <td class="num">${x.stem_val.bpb.toFixed(3)}</td>
          <td class="num"><strong>${x.sciq_mc_200.acc_pct.toFixed(1)}%</strong></td>
        </tr>`;
      }).join('');
    }

    function drawBaseVsSftLens() {
      const { ctx, W, H } = prepPaperCanvas('l4-lensCanvas', 860, 320);
      const baseSteps = XR.traces.stage2b_stem_clean[st.l4LensPrompt].logit_lens;
      const sftSteps = XR.traces.stage3_posttrain_sft[st.l4LensPrompt].logit_lens;

      const qTitle = st.l4LensPrompt === 'qa_photo' ? '"Question: What is photosynthesis? Answer:"' : '"Question: What is gravity? Answer:"';
      ctx.fillStyle = P.ink; ctx.font = 'bold 13px "Segoe UI", Arial, sans-serif';
      ctx.fillText(`Prompt: ${qTitle}`, 20, 22);

      function drawSide(steps, ox, title, barFill) {
        ctx.fillStyle = P.ink; ctx.font = 'bold 12px "Segoe UI", Arial, sans-serif'; ctx.fillText(title, ox, 44);
        steps.forEach((s, i) => {
          const y = 60 + i * 35, t0 = s.top[0];
          ctx.fillStyle = P.muted; ctx.font = 'bold 11.5px ui-monospace, monospace'; ctx.fillText(s.layer, ox, y + 17);
          const lbl = (t0.tok.trim() === '' ? '␣' : t0.tok.replace(/^ /, '␣')).slice(0, 9);
          ctx.fillStyle = P.ink; ctx.font = 'bold 11.5px ui-monospace, monospace'; ctx.fillText(lbl, ox + 48, y + 17);

          const bx = ox + 128, bw = 180;
          ctx.fillStyle = P.bg; ctx.fillRect(bx, y + 4, bw, 17);
          ctx.strokeStyle = P.ink; ctx.lineWidth = 1.1; ctx.strokeRect(bx, y + 4, bw, 17);
          const fw = Math.max(4, t0.p * bw);
          ctx.fillStyle = barFill; ctx.fillRect(bx, y + 4, fw, 17); ctx.strokeRect(bx, y + 4, fw, 17);
          ctx.fillStyle = P.ink; ctx.font = 'bold 11px ui-monospace, monospace';
          ctx.fillText(`${(t0.p * 100).toFixed(1)}%`, bx + bw + 7, y + 17);
          ctx.fillStyle = P.muted; ctx.font = '10.5px ui-monospace, monospace';
          ctx.fillText(`H=${s.entropy.toFixed(1)}`, bx + bw + 56, y + 17);
        });
      }

      drawSide(baseSteps, 20, 'Stage 2B (Base — High Entropy Across Layers)', P.peach);
      ctx.strokeStyle = P.ink; ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(432, 38); ctx.lineTo(432, H - 14); ctx.stroke();
      drawSide(sftSteps, 450, 'Stage 3 (SFT — Concentration Begins at Layer 2)', P.mint);
    }

    // =========================================================================
    // LESSON 5: 1-Click Copy & Paste Hub (Rich X Paste + Inline-PNG Preview)
    // =========================================================================
    function renderL5() {
      document.querySelectorAll('.art-pick').forEach(b => {
        b.className = 'art-pick' + (b.dataset.art === st.l5Art ? ' btn-primary' : '');
      });
      document.getElementById('l5-viewPreview').classList.toggle('active', !st.l5Raw);
      document.getElementById('l5-viewRaw').classList.toggle('active', st.l5Raw);

      const meta = LESSON_META.find(m => m.id === st.l5Art) || LESSON_META[0];
      const md = ARTICLES[st.l5Art][st.uni ? 'uni' : 'kids'];

      const extraFigs = (meta.extra_figures || []).filter(f => EXTRA_FIG_URIS[f.file]);
      const extraCards = extraFigs.map((f, fi) => `
        <div class="paper-fig" style="padding:12px; gap:8px;">
          <div class="between">
            <span class="small" style="font-weight:700;">${3 + fi}. ${esc(f.label)}</span>
            <a href="${EXTRA_FIG_URIS[f.file]}" download="${esc(f.file)}" style="text-decoration:none;">
              <button type="button" class="btn-xs btn-outline">Download Guide PNG</button>
            </a>
          </div>
          <img src="${EXTRA_FIG_URIS[f.file]}" alt="${esc(f.caption || f.file)}" />
          <div class="small muted mono">assets/figures/${esc(f.file)}</div>
        </div>`).join('');

      const gifCards = (meta.gifs || []).filter(g => GIF_URIS[g.file]).map((g, gi) => `
        <div class="paper-fig" style="padding:12px; gap:8px; grid-column:1 / -1;">
          <div class="between">
            <span class="small" style="font-weight:700;">${3 + extraFigs.length + gi}. ${esc(g.label)}</span>
            <a href="${GIF_URIS[g.file]}" download="${esc(g.file)}" style="text-decoration:none;">
              <button type="button" class="btn-xs btn-primary">Download GIF</button>
            </a>
          </div>
          <img src="${GIF_URIS[g.file]}" alt="${esc(g.caption || g.file)}" />
          <div class="small muted mono">assets/figures/${esc(g.file)}</div>
        </div>`).join('');

      document.getElementById('l5-lessonAssets').innerHTML = `
        <div class="box col" style="padding:12px; gap:8px;">
          <div class="between">
            <span class="small" style="font-weight:700;">1. Header Cover (Text-Free Bissolux Art)</span>
            <a href="${COVER_URIS[meta.id] || '#'}" download="${esc(meta.cover.replace('.png','.jpg'))}" style="text-decoration:none;">
              <button type="button" class="btn-xs btn-outline">Download Cover</button>
            </a>
          </div>
          <div class="cover-frame"><img src="${COVER_URIS[meta.id] || ''}" alt="${esc(meta.short)} cover" /></div>
          <div class="small muted mono">assets/covers/${esc(meta.cover)}</div>
        </div>
        <div class="paper-fig" style="padding:12px; gap:8px;">
          <div class="between">
            <span class="small" style="font-weight:700;">2. Paper Diagram (Vaswani Style)</span>
            <a href="${FIGURE_URIS[meta.id] || '#'}" download="${esc(meta.figure)}" style="text-decoration:none;">
              <button type="button" class="btn-xs btn-outline">Download Figure PNG</button>
            </a>
          </div>
          <img src="${FIGURE_URIS[meta.id] || ''}" alt="${esc(meta.fig_caption)}" />
          <div class="small muted mono">assets/figures/${esc(meta.figure)}</div>
        </div>
        ${extraCards}
        ${gifCards}
      `;

      document.getElementById('l5-previewBox').innerHTML = mdToHtml(md, meta.id, false);
      document.getElementById('artTextarea').value = md;
      document.getElementById('l5-previewBox').classList.toggle('hidden', st.l5Raw);
      document.getElementById('artTextarea').classList.toggle('hidden', !st.l5Raw);
    }

    function flashBtn(id, msg, orig) {
      const btn = document.getElementById(id);
      btn.textContent = msg;
      setTimeout(() => { btn.textContent = orig; }, 1600);
    }

    function copyRichForX() {
      const md = ARTICLES[st.l5Art][st.uni ? 'uni' : 'kids'];
      const htmlStr = mdToHtml(md, st.l5Art, true);
      const plainStr = mdToPlainPaste(md);
      if (navigator.clipboard && navigator.clipboard.write && typeof ClipboardItem !== 'undefined') {
        const item = new ClipboardItem({
          'text/html': new Blob([htmlStr], { type: 'text/html' }),
          'text/plain': new Blob([plainStr], { type: 'text/plain' }),
        });
        navigator.clipboard.write([item]).then(
          () => flashBtn('btnCopyRich', 'Copied Formatted! (Press Ctrl+V)', 'Copy Formatted (X Articles)'),
          () => fallbackCopy(plainStr, 'btnCopyRich', 'Copy Formatted (X Articles)')
        );
      } else {
        fallbackCopy(plainStr, 'btnCopyRich', 'Copy Formatted (X Articles)');
      }
    }

    function copyRawMd() {
      const md = ARTICLES[st.l5Art][st.uni ? 'uni' : 'kids'];
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(md).then(
          () => flashBtn('btnCopyMd', 'Copied Markdown!', 'Copy Markdown (.md)'),
          () => fallbackCopy(md, 'btnCopyMd', 'Copy Markdown (.md)')
        );
      } else {
        fallbackCopy(md, 'btnCopyMd', 'Copy Markdown (.md)');
      }
    }

    function fallbackCopy(text, btnId, origLabel) {
      const ta = document.createElement('textarea');
      ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
      document.body.appendChild(ta); ta.select();
      try { document.execCommand('copy'); } catch (e) {}
      document.body.removeChild(ta);
      flashBtn(btnId, 'Copied!', origLabel);
    }

    function saveCanvasPng(id, filename, captionText) {
      const src = document.getElementById(id);
      const pad = 40, footH = 74;
      const out = document.createElement('canvas');
      out.width = src.width + pad * 2; out.height = src.height + pad * 2 + footH;
      const ctx = out.getContext('2d');
      ctx.fillStyle = '#FFFFFF'; ctx.fillRect(0, 0, out.width, out.height);
      ctx.drawImage(src, pad, pad);
      ctx.fillStyle = '#111827'; ctx.font = 'bold 26px Georgia, "Times New Roman", serif';
      ctx.textAlign = 'center';
      ctx.fillText(captionText, out.width / 2, src.height + pad + 46);
      const a = document.createElement('a');
      a.download = filename; a.href = out.toDataURL('image/png'); a.click();
    }

    function render() {
      document.getElementById('btnSimple').classList.toggle('active', !st.uni);
      document.getElementById('btnUni').classList.toggle('active', st.uni);
      document.querySelectorAll('.uni-box').forEach(el => el.classList.toggle('hidden', !st.uni));
      document.querySelectorAll('.step-btn').forEach(b => b.classList.toggle('active', parseInt(b.dataset.step, 10) === st.step));
      document.querySelectorAll('.pane').forEach((p, i) => p.classList.toggle('hidden', i !== st.step));

      document.getElementById('btnPrev').disabled = st.step === 0;
      document.getElementById('btnNext').disabled = st.step === 5;
      document.getElementById('btnPrev').style.opacity = st.step === 0 ? '0.4' : '1';
      document.getElementById('btnNext').style.opacity = st.step === 5 ? '0.4' : '1';

      if (st.step === 0) renderL0();
      if (st.step === 1) renderL1();
      if (st.step === 2) renderL2();
      if (st.step === 3) renderL3();
      if (st.step === 4) renderL4();
      if (st.step === 5) renderL5();
    }

    document.getElementById('btnSimple').onclick = () => { st.uni = false; render(); };
    document.getElementById('btnUni').onclick = () => { st.uni = true; render(); };
    document.querySelectorAll('.step-btn').forEach(b => { b.onclick = () => { st.step = parseInt(b.dataset.step, 10); render(); }; });
    document.getElementById('btnPrev').onclick = () => { if (st.step > 0) { st.step--; render(); } };
    document.getElementById('btnNext').onclick = () => { if (st.step < 5) { st.step++; render(); } };

    document.getElementById('l0-mapStep0').onclick = () => { st.l0Stage = 'step0_random'; renderL0(); };
    document.getElementById('l0-mapStage1').onclick = () => { st.l0Stage = 'stage1_english'; renderL0(); };
    document.getElementById('l0-mapStage2b').onclick = () => { st.l0Stage = 'stage2b_stem_clean'; renderL0(); };
    document.getElementById('l0-saveDnaPng').onclick = () => saveCanvasPng('l0-dnaCanvas', 'figure1b_embedding_cosine.png', 'Figure 1b: 64-D Embedding Coordinates & 384-D Cosine Matrix.');

    document.querySelectorAll('.l1-sub').forEach(b => { b.onclick = () => { st.l1Sub = parseInt(b.dataset.sub, 10); renderL1(); }; });
    document.querySelectorAll('.l1-lensPrompt').forEach(b => { b.onclick = () => { st.l1LensPrompt = b.dataset.p; renderL1(); }; });
    document.querySelectorAll('.l1-lensStage').forEach(b => { b.onclick = () => { st.l1LensStage = b.dataset.s; renderL1(); }; });
    document.querySelectorAll('.l1-attStage').forEach(b => { b.onclick = () => { st.l1AttStage = b.dataset.s; renderL1(); }; });
    document.querySelectorAll('.l1-lay').forEach(b => { b.onclick = () => { st.l1AttLayer = parseInt(b.dataset.l, 10); renderL1(); }; });
    document.querySelectorAll('.l1-hd').forEach(b => { b.onclick = () => { st.l1AttHead = parseInt(b.dataset.h, 10); renderL1(); }; });
    document.querySelectorAll('.l1-word').forEach(b => { b.onclick = () => { st.l1Word = b.dataset.w; renderTinyGate(); }; });
    document.querySelectorAll('.l1-matKind').forEach(b => { b.onclick = () => { st.l1MatKind = b.dataset.k; drawWeightMicroscope(); }; });
    document.querySelectorAll('.l1-wStage').forEach(b => { b.onclick = () => { st.l1WStage = b.dataset.s; drawWeightMicroscope(); }; });
    document.getElementById('l1-saveLensPng').onclick = () => saveCanvasPng('l1-lensCanvas', 'figure2b_logit_lens.png', 'Figure 2b: Intermediate 6-Layer Logit Lens Readout.');
    document.getElementById('l1-saveAttPng').onclick = () => saveCanvasPng('l1-attCanvas', 'figure2b_causal_attention.png', 'Figure 2b: Multi-Head Causal Self-Attention Weights.');
    document.getElementById('l1-saveEnergyPng').onclick = () => saveCanvasPng('l1-energyCanvas', 'figure2c_layer_norms.png', 'Figure 2c: Residual Update Norms and SwiGLU Activation Rate.');
    document.getElementById('l1-saveWeightPng').onclick = () => saveCanvasPng('l1-weightCanvas', 'figure2d_weight_slice.png', 'Figure 2d: Layer-0 16x16 Parameter Matrix Comparison.');

    document.getElementById('l2-probEng').onclick = () => { st.l2ProbKind = 'eng_story'; renderL2(); };
    document.getElementById('l2-probStem').onclick = () => { st.l2ProbKind = 'stem_prefix'; renderL2(); };
    document.getElementById('l2-saveProbPng').onclick = () => saveCanvasPng('l2-probCanvas', 'figure3b_probs_and_drift.png', 'Figure 3b: Next-Token Probabilities and Relative Weight Movement.');

    document.getElementById('l3-btnNaive').onclick = () => { st.l3Tab = 'stage2a_stem_naive'; renderL3(); };
    document.getElementById('l3-btnClean').onclick = () => { st.l3Tab = 'stage2b_stem_clean'; renderL3(); };
    document.getElementById('l3-saveDriftPng').onclick = () => saveCanvasPng('l3-driftCanvas', 'figure4b_weight_drift_diff.png', 'Figure 4b: Per-Layer Weight Drift and 16x16 Parameter Difference.');

    document.getElementById('l4-qPhoto').onclick = () => { st.l4LensPrompt = 'qa_photo'; renderL4(); };
    document.getElementById('l4-qGrav').onclick = () => { st.l4LensPrompt = 'qa_gravity'; renderL4(); };
    document.getElementById('l4-btnBase').onclick = () => { st.l4Tab = 'stage2b_stem_clean'; renderL4(); };
    document.getElementById('l4-btnSft').onclick = () => { st.l4Tab = 'stage3_posttrain_sft'; renderL4(); };
    document.getElementById('l4-saveLensPng').onclick = () => saveCanvasPng('l4-lensCanvas', 'figure5b_base_vs_sft_lens.png', 'Figure 5b: Stage 2B (Base) vs. Stage 3 (SFT) 6-Layer Logit Lens.');

    document.querySelectorAll('.art-pick').forEach(b => { b.onclick = () => { st.l5Art = b.dataset.art; renderL5(); }; });
    document.getElementById('l5-viewPreview').onclick = () => { st.l5Raw = false; renderL5(); };
    document.getElementById('l5-viewRaw').onclick = () => { st.l5Raw = true; renderL5(); };
    document.getElementById('btnCopyRich').onclick = copyRichForX;
    document.getElementById('btnCopyMd').onclick = copyRawMd;

    bindStaticAssets();
    render();
  </script>
</body>
</html>
"""


def build_html(
    d: dict,
    xr: dict,
    articles: dict,
    cover_uris: dict[str, str],
    figure_uris: dict[str, str],
    extra_fig_uris: dict[str, str],
    gif_uris: dict[str, str],
) -> str:
    payload = {
        "data": d,
        "xray": xr,
        "articles": articles,
        "lesson_meta": LESSON_META,
        "cover_uris": cover_uris,
        "figure_uris": figure_uris,
        "extra_fig_uris": extra_fig_uris,
        "gif_uris": gif_uris,
    }
    payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)


def write_lesson_markdown_files(articles: dict) -> list[Path]:
    ARTICLES_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # 1. Individual lesson-by-lesson Markdown files with REAL inline PNG embeds!
    for meta in LESSON_META:
        idx = meta["id"]
        out_p = ARTICLES_DIR / meta["slug"]
        content = (
            f"{articles[idx]['kids']}\n\n"
            f"---\n\n"
            f"<details>\n<summary><strong>University / Formal Edition (Click to expand)</strong></summary>\n\n"
            f"{articles[idx]['uni']}\n\n"
            f"</details>\n"
        )
        out_p.write_text(content, encoding="utf-8")
        written.append(out_p)

    # 2. Clean Lesson-by-Lesson Index & Copy-Paste Guide (`teacher/articles/README.md`)
    idx_lines = [
        "![Modern Transformers From Scratch](../assets/covers/course_cover.png)\n",
        "# Lesson-by-Lesson Articles (Inline Covers + Paper Figures)\n",
        "Each lesson below is a standalone Markdown file with its **pure text-free Bissolux cover** and **Vaswani-style paper schematic** embedded inline.\n",
        "## How to Copy & Paste Into X Articles (3 Fast Steps)\n",
        "1. Open [`../web/index.html`](../web/index.html) in Chrome and click **Tab 5 · Copy & Paste Hub**.",
        "2. Pick your lesson (`Lesson 0`–`4`) and click **Copy Formatted (X Articles)** — then press `Ctrl+V` inside X Articles so headings, bold text, and lists paste cleanly without raw `##` symbols.",
        "3. Upload the lesson's **2 PNGs** right from `assets/covers/` (header cover) and `assets/figures/` (paper diagram).\n",
        "## Lessons (Start at Lesson 0 and Go in Order)\n",
        "| Lesson | Markdown File (With Inline Media) | Cover PNG | Paper Figure PNG | Animated 3D GIF |",
        "| --- | --- | --- | --- | --- |",
    ]
    for m in LESSON_META:
        figs_all = [m["figure"]] + [f["file"] for f in (m.get("extra_figures") or [])]
        fig_col = " · ".join(f"[`{fn}`](../assets/figures/{fn})" for fn in figs_all)
        gifs_list = m.get("gifs") or []
        gif_col = " · ".join(f"[`{g['file']}`](../assets/figures/{g['file']})" for g in gifs_list) if gifs_list else "—"
        idx_lines.append(
            f"| **{m['short']}** | [{m['slug']}]({m['slug']}) | [`{m['cover']}`](../assets/covers/{m['cover']}) | {fig_col} | {gif_col} |"
        )
    idx_p = ARTICLES_DIR / "README.md"
    idx_p.write_text("\n".join(idx_lines) + "\n", encoding="utf-8")
    written.append(idx_p)

    # 3. Single combined Markdown file (`x_articles_all_lessons.md`) WITH real inline PNG embeds!
    all_parts = [
        "![Modern Transformers From Scratch](../assets/covers/course_cover.png)\n",
        "# Modern Transformers From Scratch — All Lessons (Lesson 0 to Lesson 4)\n",
        "> **Fastest X Articles copy-paste:** Open [`../web/index.html`](../web/index.html) → **Tab 5 (Copy & Paste Hub)** and click **Copy Formatted (X Articles)** for any lesson. Or open individual lessons: "
        + " · ".join(f"[{m['short']}]({m['slug']})" for m in LESSON_META)
        + "\n",
    ]
    for m in LESSON_META:
        idx = m["id"]
        all_parts.append(f"\n---\n\n{articles[idx]['kids']}\n")
        all_parts.append(
            f"\n<details>\n<summary><strong>{m['short']} — University / Formal Edition</strong></summary>\n\n"
            f"{articles[idx]['uni']}\n\n</details>\n"
        )
    ARTICLES_OUT.write_text("\n".join(all_parts), encoding="utf-8")
    written.append(ARTICLES_OUT)
    return written


def main() -> None:
    d = json.loads(EXPORT_PATH.read_text(encoding="utf-8"))
    xr = json.loads(XRAY_PATH.read_text(encoding="utf-8"))
    articles = build_articles_dict(d, xr)

    fig_paths = render_all_figures()
    covers = list_existing_covers()
    cover_uris = get_cover_data_uris()
    figure_uris = get_figure_data_uris()
    extra_fig_uris = get_extra_figure_data_uris()
    gif_uris = get_gif_data_uris()

    WEB_OUT.parent.mkdir(parents=True, exist_ok=True)
    WEB_OUT.write_text(build_html(d, xr, articles, cover_uris, figure_uris, extra_fig_uris, gif_uris), encoding="utf-8")

    md_files = write_lesson_markdown_files(articles)

    s0 = d["stages"]["step0_random"]
    s1 = d["stages"]["stage1_english"]
    s2a = d["stages"]["stage2a_stem_naive"]
    s2b = d["stages"]["stage2b_stem_clean"]
    s3 = d["stages"]["stage3_posttrain_sft"]
    cfg = d["model_config"]
    readme = f"""![Modern Transformers From Scratch](assets/covers/course_cover.png)

# Modern Transformers From Scratch

A neutral, open-source, step-by-step course and codebase teaching **how modern decoder-only Transformers work today** — from writing a ByteLevel BPE tokenizer from scratch, through `RMSNorm`, `RoPE` causal self-attention, `SwiGLU` MLPs, next-token pretraining, continual pretraining with Replay + KL regularization, and completion-only SFT — backed by a reproducible `{cfg['params_m']}M` model (`~1.4 GB` memory; runs locally on ordinary laptops, Apple Silicon, CPU, or entry-level GPUs).

- **Live Interactive Course (No Install):** [whitecranee.github.io/transformers-from-scratch](https://whitecranee.github.io/transformers-from-scratch/) (or open [`web/index.html`](web/index.html) offline in Chrome)
- **Pretrained Checkpoints (All 5 Stages):** [GitHub Release v1.0.0](https://github.com/WhiteCranee/transformers-from-scratch/releases/tag/v1.0.0) · [checkpoints/README.md](checkpoints/README.md)
- **Hugging Face Datasets & Tokenizers:** [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (English) · [allenai/sciq](https://huggingface.co/datasets/allenai/sciq) (STEM) · [Hugging Face Tokenizers](https://huggingface.co/docs/tokenizers/index)

![Figure 2: Modern Pre-Norm 6-Layer Decoder Architecture](assets/figures/figure2_modern_transformer_arch.png)

## Student Code Map (Read Every Component Line by Line)

| Topic | Source File | What Students Learn |
| --- | --- | --- |
| **1. Tokenizer Lab (From Scratch)** | [`src/tokenizer_from_scratch.py`](src/tokenizer_from_scratch.py) · [`data/sample_corpus.txt`](data/sample_corpus.txt) | 60-line pure-Python Byte-Level BPE + production `huggingface/tokenizers` CLI supporting custom `.txt` files, Hugging Face Hub streaming, and inspecting [`data/tokenizer.json`](data/tokenizer.json) |
| **2. Dataset & Zero-Leak Split** | [`src/dataset.py`](src/dataset.py) | Builds pure-English (TinyStories, 0 STEM words) & STEM (`allenai/sciq` train, 0% held-out test overlap) splits and trains the `4,096`-token BPE tokenizer |
| **3. 6-Layer Modern Transformer & Lab 1** | [`src/model.py`](src/model.py) · [`src/trace_forward_pass.py`](src/trace_forward_pass.py) | Clean PyTorch implementation of `TeacherGPT` (`RMSNorm`, `RoPE`, causal attention, `SwiGLU`) + hands-on Lab 1 verifying every acronym on 4-number vectors and tracing all 6 layers |
| **4. Instant Labs 2–4 & 5-Stage Training** | [`src/lab_training_demos.py`](src/lab_training_demos.py) · [`src/train_all_stages.py`](src/train_all_stages.py) | Instant 1-second CPU PyTorch labs for Cross-Entropy, Replay+KL, and `−100` SFT masking + full 5-stage training & held-out SciQ-200 evaluation |
| **5. Balanced SFT Post-Training** | [`src/polish_stage3_sft.py`](src/polish_stage3_sft.py) | Completion-only loss masking (`y_t = -100` on prompt tokens) + balanced explanatory STEM / SciQ / English Q&A mixture + `0.25×` replay |
| **6. Compare All 5 Models Live** | [`src/chat_compare.py`](src/chat_compare.py) | CLI to prompt all 5 progressive checkpoints side by side on any English or STEM question |
| **7. Internal Tensor X-Ray** | [`src/extract_xray_data.py`](src/extract_xray_data.py) | Extracts 6-layer Logit Lens, `6L × 6H` attention matrices, `384`-D cosine similarity matrices, and per-layer L2 weight drift |
| **8. Paper Diagrams, Visual Glossaries & 7 GIFs** | [`src/render_paper_figures.py`](src/render_paper_figures.py) · [`src/render_visual_acronyms.py`](src/render_visual_acronyms.py) · [`src/render_lesson1_gifs.py`](src/render_lesson1_gifs.py) · [`src/render_lessons234_gifs.py`](src/render_lessons234_gifs.py) · [`src/render_3d_embedding_gifs.py`](src/render_3d_embedding_gifs.py) | Renders all 5 Vaswani paper schematics, all 3 visual acronym posters (18 terms), and all **7 animated GIFs** (at least 1 GIF per lesson!) |
| **9. Offline Course Builder** | [`src/build_web_and_articles.py`](src/build_web_and_articles.py) | Builds [`web/index.html`](web/index.html) (zero external CDNs) and every lesson Markdown file from measured JSON telemetry |

## Read Lesson by Lesson (Inline Covers, Paper Figures, Visual Glossaries & 7 Animated GIFs)

| Step | Lesson Markdown (With Inline Media) | Cover Art | Paper Figures & Visual Glossaries | Animated GIFs |
| --- | --- | --- | --- | --- |
| **0** | [Lesson 0: Tokens & Embeddings](articles/lesson0_tokens_and_embeddings.md) | [`lesson0_cover.png`](assets/covers/lesson0_cover.png) | [`figure1_tokens_embeddings.png`](assets/figures/figure1_tokens_embeddings.png) | [`embedding_3d_pretrain.gif`](assets/figures/embedding_3d_pretrain.gif) |
| **1** | [Lesson 1: 6-Layer Architecture](articles/lesson1_six_layer_architecture.md) | [`lesson1_cover.png`](assets/covers/lesson1_cover.png) | [`figure2_modern_transformer_arch.png`](assets/figures/figure2_modern_transformer_arch.png) · [`figure2d_acronyms_part1.png`](assets/figures/figure2d_acronyms_part1.png) · [`figure2e_acronyms_part2.png`](assets/figures/figure2e_acronyms_part2.png) | [`lesson1_attention_and_swiglu.gif`](assets/figures/lesson1_attention_and_swiglu.gif) · [`lesson1_forward_pass_flow.gif`](assets/figures/lesson1_forward_pass_flow.gif) |
| **2** | [Lesson 2: Pretraining Loop](articles/lesson2_pretraining_loop.md) | [`lesson2_cover.png`](assets/covers/lesson2_cover.png) | [`figure3_pretraining_loop.png`](assets/figures/figure3_pretraining_loop.png) · [`figure6_training_acronyms.png`](assets/figures/figure6_training_acronyms.png) | [`lesson2_pretraining_live.gif`](assets/figures/lesson2_pretraining_live.gif) |
| **3** | [Lesson 3: Continual STEM + Replay & KL](articles/lesson3_continual_replay_kl.md) | [`lesson3_cover.png`](assets/covers/lesson3_cover.png) | [`figure4_continual_replay_kl.png`](assets/figures/figure4_continual_replay_kl.png) | [`lesson3_forgetting_vs_replay.gif`](assets/figures/lesson3_forgetting_vs_replay.gif) · [`embedding_3d_continual_stem.gif`](assets/figures/embedding_3d_continual_stem.gif) |
| **4** | [Lesson 4: Post-Training (SFT)](articles/lesson4_posttraining_sft.md) | [`lesson4_cover.png`](assets/covers/lesson4_cover.png) | [`figure5_sft_completion_mask.png`](assets/figures/figure5_sft_completion_mask.png) | [`lesson4_sft_mask_and_lens.gif`](assets/figures/lesson4_sft_mask_and_lens.gif) |

Or read all 5 lessons in one page: [articles/x_articles_all_lessons.md](articles/x_articles_all_lessons.md) · Publishing guide: [articles/README.md](articles/README.md).

## Measured Progression (All 5 Reproducible Checkpoints)

| Checkpoint | Held-Out English BPB (↓) | English PPL (↓) | Held-Out STEM BPB (↓) | Official SciQ-200 MC (↑) | Measured Internal Observation |
| --- | ---: | ---: | ---: | ---: | --- |
| **Step 0 · Random Init** | `{s0['english_val']['bpb']:.3f}` | `{s0['english_val']['ppl']:.1f}` | `{s0['stem_val']['bpb']:.3f}` | `{s0['sciq_mc_200']['acc_pct']:.1f}%` | Uniform `~0.1%` logits; `cos(cat,dog) = -0.05` |
| **Stage 1 · English-Only Pretrain** | **`{s1['english_val']['bpb']:.3f}`** | **`{s1['english_val']['ppl']:.1f}`** | `{s1['stem_val']['bpb']:.3f}` | `{s1['sciq_mc_200']['acc_pct']:.1f}%` | `cos(cat,dog) = +0.45`; Embeds shift `+386%` |
| **Stage 2A · STEM Only (No Replay)** | `{s2a['english_val']['bpb']:.3f}` | `{s2a['english_val']['ppl']:.1f}` *(13× higher)* | **`{s2a['stem_val']['bpb']:.3f}`** | `{s2a['sciq_mc_200']['acc_pct']:.1f}%` | Mean layer drift `38.4%`; English distribution shifts |
| **Stage 2B · STEM + Replay + KL** | **`{s2b['english_val']['bpb']:.3f}`** | **`{s2b['english_val']['ppl']:.2f}`** | `{s2b['stem_val']['bpb']:.3f}` | `{s2b['sciq_mc_200']['acc_pct']:.1f}%` | Mean layer drift `22.2%`; L2 Attn `32.7%` → `"sunlight"` |
| **Stage 3 · Completion-Only SFT** | `{s3['english_val']['bpb']:.3f}` | `{s3['english_val']['ppl']:.1f}` | `{s3['stem_val']['bpb']:.3f}` | **`{s3['sciq_mc_200']['acc_pct']:.1f}%`** | Mean layer drift `18.5%`; L2–L5 Logit Lens `47.7% → 99.2%` |

## Hands-On PowerShell Lab (Start From `mkdir`)

Follow every step from an empty directory on Windows PowerShell (works identically in bash/zsh with `source .venv/bin/activate`):

```powershell
# 1. Create a fresh lab folder and clone the repository
mkdir transformer-lab
cd transformer-lab
git clone https://github.com/WhiteCranee/transformers-from-scratch.git .

# 2. Create a local Python environment and install dependencies
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt

# 3. Lab 0A — Run pure-Python BPE on data/sample_corpus.txt + inspect the 4,096-token vocab
python src/tokenizer_from_scratch.py

# 4. Lab 0B — Train your own ByteLevel BPE on any .txt file (edit data/sample_corpus.txt or pass your own)
python src/tokenizer_from_scratch.py --text-file data/sample_corpus.txt --vocab-size 512 --save-out data/my_bpe.json

# 5. Lab 0C — Stream real texts directly from Hugging Face (TinyStories + SciQ) and train live
python src/tokenizer_from_scratch.py --from-huggingface --vocab-size 1024 --save-out data/hf_bpe.json

# 6. Download all 5 pretrained checkpoints (v1.0.0) and compare them live
gh release download v1.0.0 -R WhiteCranee/transformers-from-scratch --dir checkpoints
python src/chat_compare.py --qa "What is photosynthesis?"
python src/chat_compare.py --interactive

# 7. Or build the full Hugging Face datasets & train all 5 checkpoints yourself (~1.4 GB memory)
python src/dataset.py
python src/train_all_stages.py
python src/polish_stage3_sft.py

# 8. Regenerate paper figures, 3D embedding GIFs, Markdown lessons, and offline course
python src/render_3d_embedding_gifs.py
python src/build_web_and_articles.py
```

## License

Released under the [MIT License](LICENSE).
"""
    README_OUT.write_text(readme, encoding="utf-8")

    # Keep checkpoints/README.md 100% synced with measured teacher_studio_data.json metrics!
    ckpt_readme = f"""# Checkpoints (5 Progressive Training Stages)

All 5 trained `{cfg['params_m']}M`-parameter PyTorch checkpoints (`~60 MB` each) are hosted as assets on **GitHub Release `v1.0.0`** so `git clone` stays fast and lightweight:

| Checkpoint | Stage | Held-Out English BPB (↓) | English PPL (↓) | Held-Out STEM BPB (↓) | Official SciQ-200 (↑) |
| --- | --- | ---: | ---: | ---: | ---: |
| `step0_random.pt` | Step 0 · Random Init | `{s0['english_val']['bpb']:.3f}` | `{s0['english_val']['ppl']:.1f}` | `{s0['stem_val']['bpb']:.3f}` | `{s0['sciq_mc_200']['acc_pct']:.1f}%` |
| `stage1_english.pt` | Stage 1 · English-Only Pretrain | `{s1['english_val']['bpb']:.3f}` | `{s1['english_val']['ppl']:.1f}` | `{s1['stem_val']['bpb']:.3f}` | `{s1['sciq_mc_200']['acc_pct']:.1f}%` |
| `stage2a_stem_naive.pt` | Stage 2A · Isolated STEM (No Replay) | `{s2a['english_val']['bpb']:.3f}` | `{s2a['english_val']['ppl']:.1f}` | `{s2a['stem_val']['bpb']:.3f}` | `{s2a['sciq_mc_200']['acc_pct']:.1f}%` |
| `stage2b_stem_clean.pt` | Stage 2B · STEM + Replay + KL | `{s2b['english_val']['bpb']:.3f}` | `{s2b['english_val']['ppl']:.2f}` | `{s2b['stem_val']['bpb']:.3f}` | `{s2b['sciq_mc_200']['acc_pct']:.1f}%` |
| `stage3_posttrain_sft.pt` | Stage 3 · Completion-Only SFT | `{s3['english_val']['bpb']:.3f}` | `{s3['english_val']['ppl']:.1f}` | `{s3['stem_val']['bpb']:.3f}` | `{s3['sciq_mc_200']['acc_pct']:.1f}%` |

## Option A: Download Pretrained Checkpoints (Fastest)

```powershell
gh release download v1.0.0 -R WhiteCranee/transformers-from-scratch --dir checkpoints
python src/chat_compare.py --qa "What is photosynthesis?"
python src/chat_compare.py --interactive
```

Or download the `.pt` files manually from the [v1.0.0 Release page](https://github.com/WhiteCranee/transformers-from-scratch/releases/tag/v1.0.0) into this `checkpoints/` folder.

## Option B: Train All 5 Checkpoints Yourself From Scratch

```powershell
python src/dataset.py
python src/train_all_stages.py
python src/polish_stage3_sft.py
```
"""
    (TEACHER_DIR / "checkpoints" / "README.md").write_text(ckpt_readme, encoding="utf-8")
    print(f"Built:\n  - {len(fig_paths)} Vaswani paper figures\n  - {len(covers)} pure Bissolux covers\n  - {len(md_files)} lesson Markdown files in {ARTICLES_DIR}\n  - {WEB_OUT} ({WEB_OUT.stat().st_size // 1024} KB)\n  - {README_OUT}", flush=True)


if __name__ == "__main__":
    main()
