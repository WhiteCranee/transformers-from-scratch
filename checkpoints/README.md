# Checkpoints (5 Progressive Training Stages)

All 5 trained `15.73M`-parameter PyTorch checkpoints (`~60 MB` each) are hosted as assets on **GitHub Release `v1.0.0`** so `git clone` stays fast and lightweight:

| Checkpoint | Stage | Held-Out English BPB (↓) | English PPL (↓) | Held-Out STEM BPB (↓) | Official SciQ-200 (↑) |
| --- | --- | ---: | ---: | ---: | ---: |
| `step0_random.pt` | Step 0 · Random Init | `3.054` | `4484.2` | `3.146` | `27.0%` |
| `stage1_english.pt` | Stage 1 · English-Only Pretrain | `0.732` | `7.5` | `2.900` | `24.0%` |
| `stage2a_stem_naive.pt` | Stage 2A · Isolated STEM (No Replay) | `1.666` | `98.2` | `1.495` | `34.0%` |
| `stage2b_stem_clean.pt` | Stage 2B · STEM + Replay + KL | `0.734` | `7.55` | `1.591` | `27.5%` |
| `stage3_posttrain_sft.pt` | Stage 3 · Completion-Only SFT | `0.761` | `8.1` | `1.794` | `35.5%` |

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
