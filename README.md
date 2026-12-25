![Modern Transformers From Scratch](assets/covers/course_cover.png)

# Modern Transformers From Scratch

A neutral, open-source, step-by-step course and codebase teaching **how modern decoder-only Transformers work today** — from writing a ByteLevel BPE tokenizer from scratch, through `RMSNorm`, `RoPE` causal self-attention, `SwiGLU` MLPs, next-token pretraining, continual pretraining with Replay + KL regularization, and completion-only SFT — backed by a reproducible `15.73M` model (`~1.4 GB` memory; runs locally on ordinary laptops, Apple Silicon, CPU, or entry-level GPUs).

- **Live Interactive Course (No Install):** [whitecranee.github.io/transformers-from-scratch](https://whitecranee.github.io/transformers-from-scratch/) (or open [`web/index.html`](web/index.html) offline in Chrome)
- **Pretrained Checkpoints (All 5 Stages):** [GitHub Release v1.0.0](https://github.com/WhiteCranee/transformers-from-scratch/releases/tag/v1.0.0) · [checkpoints/README.md](checkpoints/README.md)

![Figure 2: Modern Pre-Norm 6-Layer Decoder Architecture](assets/figures/figure2_modern_transformer_arch.png)

## Student Code Map (Read Every Component Line by Line)

| Topic | Source File | What Students Learn |
| --- | --- | --- |
| **1. Tokenizer From Scratch** | [`src/tokenizer_from_scratch.py`](src/tokenizer_from_scratch.py) | 60-line pure-Python Byte-Level BPE (`count_adjacent_pairs`, `merge_pair`, `encode`/`decode`) + production `tokenizers` setup inspecting [`data/tokenizer.json`](data/tokenizer.json) |
| **2. Dataset & Zero-Leak Split** | [`src/dataset.py`](src/dataset.py) | Builds pure-English (TinyStories, 0 STEM words) & STEM (`allenai/sciq` train, 0% held-out test overlap) splits and trains the `4,096`-token BPE tokenizer |
| **3. 6-Layer Modern Transformer** | [`src/model.py`](src/model.py) | Clean PyTorch implementation of `TeacherGPT`: tied embeddings, `RMSNorm`, `RoPE`, causal multi-head attention, `SwiGLU` MLP, `forward_with_trace()`, and `generate()` |
| **4. 5-Stage Training Pipeline** | [`src/train_all_stages.py`](src/train_all_stages.py) | Full Step 0 → Stage 1 (English) → Stage 2A (Isolated STEM) → Stage 2B (STEM + English Replay + KL Anchor) → Stage 3 (SFT) training & held-out SciQ-200 evaluation |
| **5. Balanced SFT Post-Training** | [`src/polish_stage3_sft.py`](src/polish_stage3_sft.py) | Completion-only loss masking (`y_t = -100` on prompt tokens) + balanced explanatory STEM / SciQ / English Q&A mixture + `0.25×` replay |
| **6. Compare All 5 Models Live** | [`src/chat_compare.py`](src/chat_compare.py) | CLI to prompt all 5 progressive checkpoints side by side on any English or STEM question |
| **7. Internal Tensor X-Ray** | [`src/extract_xray_data.py`](src/extract_xray_data.py) | Extracts 6-layer Logit Lens, `6L × 6H` attention matrices, `384`-D cosine similarity matrices, and per-layer L2 weight drift |
| **8. Paper Diagrams & 3D GIFs** | [`src/render_paper_figures.py`](src/render_paper_figures.py) · [`src/render_3d_embedding_gifs.py`](src/render_3d_embedding_gifs.py) | Renders all 5 Vaswani-style paper schematics and both real 3D embedding trajectory GIFs |
| **9. Offline Course Builder** | [`src/build_web_and_articles.py`](src/build_web_and_articles.py) | Builds [`web/index.html`](web/index.html) (zero external CDNs) and every lesson Markdown file from measured JSON telemetry |

## Read Lesson by Lesson (Inline Covers, Paper Figures & 3D Animated GIFs)

| Step | Lesson Markdown (With Inline Media) | Cover Art | Paper Figure | Animated 3D GIF |
| --- | --- | --- | --- | --- |
| **0** | [Lesson 0: Tokens & Embeddings](articles/lesson0_tokens_and_embeddings.md) | [`lesson0_cover.png`](assets/covers/lesson0_cover.png) | [`figure1_tokens_embeddings.png`](assets/figures/figure1_tokens_embeddings.png) | [`embedding_3d_pretrain.gif`](assets/figures/embedding_3d_pretrain.gif) |
| **1** | [Lesson 1: 6-Layer Architecture](articles/lesson1_six_layer_architecture.md) | [`lesson1_cover.png`](assets/covers/lesson1_cover.png) | [`figure2_modern_transformer_arch.png`](assets/figures/figure2_modern_transformer_arch.png) | — |
| **2** | [Lesson 2: Pretraining Loop](articles/lesson2_pretraining_loop.md) | [`lesson2_cover.png`](assets/covers/lesson2_cover.png) | [`figure3_pretraining_loop.png`](assets/figures/figure3_pretraining_loop.png) | — |
| **3** | [Lesson 3: Continual STEM + Replay & KL](articles/lesson3_continual_replay_kl.md) | [`lesson3_cover.png`](assets/covers/lesson3_cover.png) | [`figure4_continual_replay_kl.png`](assets/figures/figure4_continual_replay_kl.png) | [`embedding_3d_continual_stem.gif`](assets/figures/embedding_3d_continual_stem.gif) |
| **4** | [Lesson 4: Post-Training (SFT)](articles/lesson4_posttraining_sft.md) | [`lesson4_cover.png`](assets/covers/lesson4_cover.png) | [`figure5_sft_completion_mask.png`](assets/figures/figure5_sft_completion_mask.png) | — |

Or read all 5 lessons in one page: [articles/x_articles_all_lessons.md](articles/x_articles_all_lessons.md) · Publishing guide: [articles/README.md](articles/README.md).

## Measured Progression (All 5 Reproducible Checkpoints)

| Checkpoint | Held-Out English BPB (↓) | English PPL (↓) | Held-Out STEM BPB (↓) | Official SciQ-200 MC (↑) | Measured Internal Observation |
| --- | ---: | ---: | ---: | ---: | --- |
| **Step 0 · Random Init** | `3.054` | `4484.2` | `3.146` | `27.0%` | Uniform `~0.1%` logits; `cos(cat,dog) = -0.05` |
| **Stage 1 · English-Only Pretrain** | **`0.732`** | **`7.5`** | `2.900` | `24.0%` | `cos(cat,dog) = +0.45`; Embeds shift `+386%` |
| **Stage 2A · STEM Only (No Replay)** | `1.666` | `98.2` *(13× higher)* | **`1.495`** | `34.0%` | Mean layer drift `38.4%`; English distribution shifts |
| **Stage 2B · STEM + Replay + KL** | **`0.734`** | **`7.55`** | `1.591` | `27.5%` | Mean layer drift `22.2%`; L2 Attn `32.7%` → `"sunlight"` |
| **Stage 3 · Completion-Only SFT** | `0.761` | `8.1` | `1.794` | **`35.5%`** | Mean layer drift `18.5%`; L2–L5 Logit Lens `47.7% → 99.2%` |

## Quickstart (macOS / Linux / Windows)

```bash
# 1. Clone the repository and install dependencies
git clone https://github.com/WhiteCranee/transformers-from-scratch.git
cd transformers-from-scratch
pip install -r requirements.txt

# 2. Run the pure-Python + ByteLevel BPE tokenizer tutorial (~2 seconds)
python src/tokenizer_from_scratch.py

# 3. Download the 5 pretrained checkpoints (v1.0.0) and compare all 5 stages live
gh release download v1.0.0 -R WhiteCranee/transformers-from-scratch --dir checkpoints
python src/chat_compare.py --qa "What is photosynthesis?"
python src/chat_compare.py --interactive

# 4. Or train all 5 checkpoints yourself from scratch (~1.4 GB memory)
python src/dataset.py
python src/train_all_stages.py
python src/polish_stage3_sft.py

# 5. Regenerate paper figures, 3D embedding GIFs, Markdown articles, and offline course
python src/render_3d_embedding_gifs.py
python src/build_web_and_articles.py
```

## License

Released under the [MIT License](LICENSE).
