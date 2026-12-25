# Checkpoints (5 Progressive Training Stages)

All 5 trained `15.73M`-parameter PyTorch checkpoints (`~61 MB` each) are hosted as assets on **GitHub Release `v1.0.0`** so `git clone` stays fast and lightweight:

| Checkpoint | Stage | Held-Out English BPB (↓) | Held-Out STEM BPB (↓) | Official SciQ-200 (↑) |
| --- | --- | ---: | ---: | ---: |
| `step0_random.pt` | Step 0 · Random Init | `3.050` | `3.214` | `26.5%` |
| `stage1_english.pt` | Stage 1 · English-Only Pretrain | `0.731` | `2.898` | `24.0%` |
| `stage2a_stem_naive.pt` | Stage 2A · Isolated STEM (No Replay) | `1.653` | `1.448` | `46.5%` |
| `stage2b_stem_clean.pt` | Stage 2B · STEM + Replay + KL | `0.739` | `1.491` | `47.5%` |
| `stage3_posttrain_sft.pt` | Stage 3 · Completion-Only SFT | `0.819` | `1.610` | `51.0%` |

## Option A: Download Pretrained Checkpoints (Fastest)

Using GitHub CLI:

```bash
gh release download v1.0.0 -R WhiteCranee/transformers-from-scratch --dir checkpoints
```

Or download the `.pt` files manually from the [v1.0.0 Release page](https://github.com/WhiteCranee/transformers-from-scratch/releases/tag/v1.0.0) into this `checkpoints/` folder, then compare all 5 checkpoints live:

```bash
python src/chat_compare.py --qa "What is photosynthesis?"
python src/chat_compare.py --interactive
```

## Option B: Train All 5 Checkpoints Yourself From Scratch

```bash
python src/train_all_stages.py
python src/polish_stage3_sft.py
```
