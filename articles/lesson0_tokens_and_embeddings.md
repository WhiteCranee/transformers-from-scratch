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

---

<details>
<summary><strong>University / Formal Edition (Click to expand)</strong></summary>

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
