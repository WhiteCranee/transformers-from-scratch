![Modern Transformers From Scratch](assets/covers/course_cover.png)

# Modern Transformers From Scratch

A neutral, open-source, step-by-step course and codebase teaching **how modern decoder-only Transformers work today** — from writing a ByteLevel BPE tokenizer from scratch, through `RMSNorm`, `RoPE` causal self-attention, `SwiGLU` MLPs, next-token pretraining, continual pretraining with Replay + KL regularization, and completion-only SFT — backed by a reproducible `15.73M` model (`~1.4 GB` memory; runs locally on ordinary laptops, Apple Silicon, CPU, or entry-level GPUs).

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
| **Step 0 · Random Init** | `3.054` | `4484.2` | `3.146` | `27.0%` | Uniform `~0.1%` logits; `cos(cat,dog) = -0.05` |
| **Stage 1 · English-Only Pretrain** | **`0.732`** | **`7.5`** | `2.900` | `24.0%` | `cos(cat,dog) = +0.45`; Embeds shift `+386%` |
| **Stage 2A · STEM Only (No Replay)** | `1.666` | `98.2` *(13× higher)* | **`1.495`** | `34.0%` | Mean layer drift `38.4%`; English distribution shifts |
| **Stage 2B · STEM + Replay + KL** | **`0.734`** | **`7.55`** | `1.591` | `27.5%` | Mean layer drift `22.2%`; L2 Attn `32.7%` → `"sunlight"` |
| **Stage 3 · Completion-Only SFT** | `0.761` | `8.1` | `1.794` | **`35.5%`** | Mean layer drift `18.5%`; L2–L5 Logit Lens `47.7% → 99.2%` |

## Hands-On PowerShell Lab (Start From `mkdir`)

Follow every step from an empty directory on Windows PowerShell (works identically in bash/zsh with `source .venv/bin/activate`):

```powershell
# 1. Create a fresh lab folder and clone the repository
mkdir transformer-lab
cd transformer-lab
git clone https://github.com/WhiteCranee/transformers-from-scratch.git .

# 2. Create a local Python environment and install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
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
