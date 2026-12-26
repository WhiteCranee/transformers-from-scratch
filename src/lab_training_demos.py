"""Hands-On Labs 2, 3 & 4: Instant Runnable PyTorch Labs for Pretraining, Replay+KL & SFT.

Runs in <1 second on ANY laptop (CPU, Apple Silicon, or GPU) with ZERO dataset downloads:
  python src/lab_training_demos.py --lesson 2   # Lab 2: Cross-Entropy Loss + Backprop + AdamW step by step
  python src/lab_training_demos.py --lesson 3   # Lab 3: Catastrophic Forgetting vs. Replay + KL Bungee Cord
  python src/lab_training_demos.py --lesson 4   # Lab 4: Completion-Only SFT Loss Masking (ignore_index = -100)
  python src/lab_training_demos.py              # Run all three mini-labs in order
"""
from __future__ import annotations

import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# LAB 2: Watch Next-Token Pretraining Lower Cross-Entropy Loss Step by Step
# =============================================================================

def lab2_pretraining_step() -> None:
    print("=" * 74)
    print("LAB 2 · PRETRAINING LOOP (FORWARD -> CROSS-ENTROPY -> BACKPROP -> ADAMW)")
    print("=" * 74)
    torch.manual_seed(42)

    vocab = ["cat", "dog", "sat", "on", "the", "warm", "mat", "sun", "ball", "park"]
    # Toy task: predict the next word in "the cat sat on the warm -> mat"
    # Represent each context with a tiny 8-dim vector and train a linear readout head
    x_ctx = torch.randn(1, 8)
    target = torch.tensor([vocab.index("mat")])  # True next word = "mat" (ID 6)

    head = nn.Linear(8, len(vocab), bias=False)
    nn.init.normal_(head.weight, 0.0, 0.1)
    opt = torch.optim.AdamW(head.parameters(), lr=0.18)

    print("Target next word: 'mat' (true ID = 6)\n")
    print(f"{'Step':>4s} | {'P(mat)':>8s} | {'Loss (↓)':>9s} | {'PPL (↓)':>8s} | Top Predicted Word")
    print("-" * 62)
    for step in range(11):
        logits = head(x_ctx)
        loss = F.cross_entropy(logits, target)
        probs = F.softmax(logits.detach(), dim=-1)[0]
        top_id = int(probs.argmax().item())
        p_mat = float(probs[target.item()].item())
        ppl = math.exp(float(loss.item()))
        if step in (0, 1, 2, 4, 7, 10):
            print(f"{step:4d} | {p_mat*100:7.1f}% | {loss.item():9.3f} | {ppl:8.2f} | '{vocab[top_id]}' ({probs[top_id]*100:.1f}%)")
        if step < 10:
            opt.zero_grad()
            loss.backward()   # Backprop: compute exact gradient for every weight
            opt.step()        # AdamW: nudge every weight slightly downhill

    print("\nTakeaway: That exact 4-step loop repeated 1,600x on 22,000 stories is Stage 1 in `src/train_all_stages.py`!\n")


# =============================================================================
# LAB 3: Catastrophic Forgetting (Run 2A) vs. Replay + KL Anchor (Run 2B)
# =============================================================================

def lab3_forgetting_vs_replay_kl() -> None:
    print("=" * 74)
    print("LAB 3 · CONTINUAL PRETRAINING: ISOLATED STEM (2A) vs. REPLAY + KL (2B)")
    print("=" * 74)
    torch.manual_seed(7)

    # Tiny shared 2-layer network trained first on Topic A (English) -> then Topic B (STEM)
    def make_net() -> nn.Sequential:
        return nn.Sequential(nn.Linear(6, 12), nn.SiLU(), nn.Linear(12, 4))

    # Topic A (English): classes 0 & 1 | Topic B (STEM): classes 2 & 3
    x_eng = torch.tensor([[1.0, 0.8, 0.0, 0.0, 0.2, 0.1], [0.8, 1.0, 0.1, 0.0, 0.1, 0.3]])
    y_eng = torch.tensor([0, 1])
    x_stem = torch.tensor([[0.0, 0.1, 1.0, 0.9, 0.2, 0.0], [0.1, 0.0, 0.9, 1.0, 0.0, 0.2]])
    y_stem = torch.tensor([2, 3])

    # Stage 1: Train on English ONLY
    base = make_net()
    opt1 = torch.optim.AdamW(base.parameters(), lr=0.08)
    for _ in range(80):
        opt1.zero_grad()
        F.cross_entropy(base(x_eng), y_eng).backward()
        opt1.step()

    def eval_pair(m: nn.Module) -> tuple[float, float]:
        with torch.no_grad():
            le = float(F.cross_entropy(m(x_eng), y_eng).item())
            ls = float(F.cross_entropy(m(x_stem), y_stem).item())
        return le, ls

    s1_e, s1_s = eval_pair(base)
    print(f"Stage 1 (English Only)      | Eng Loss = {s1_e:.3f} (good!) | STEM Loss = {s1_s:.3f} (untrained)")

    # Run 2A: Isolated STEM Only (NO English Replay, NO KL Anchor)
    m_2a = make_net()
    m_2a.load_state_dict(base.state_dict())
    opt2a = torch.optim.AdamW(m_2a.parameters(), lr=0.08)
    for _ in range(80):
        opt2a.zero_grad()
        F.cross_entropy(m_2a(x_stem), y_stem).backward()
        opt2a.step()
    a_e, a_s = eval_pair(m_2a)
    print(f"Run 2A (100% STEM Only)     | Eng Loss = {a_e:.3f} (FORGOT!)| STEM Loss = {a_s:.3f} (learned)")

    # Run 2B: STEM + English Replay + Frozen Stage-1 KL Anchor
    m_2b = make_net()
    m_2b.load_state_dict(base.state_dict())
    ref = make_net()
    ref.load_state_dict(base.state_dict())
    ref.eval()
    opt2b = torch.optim.AdamW(m_2b.parameters(), lr=0.08)
    for _ in range(80):
        opt2b.zero_grad()
        loss_stem = F.cross_entropy(m_2b(x_stem), y_stem)
        lg_eng = m_2b(x_eng)
        loss_eng = F.cross_entropy(lg_eng, y_eng)
        with torch.no_grad():
            ref_lp = F.log_softmax(ref(x_eng), dim=-1)
        cur_lp = F.log_softmax(lg_eng, dim=-1)
        kl = (torch.exp(ref_lp) * (ref_lp - cur_lp)).sum(dim=-1).mean()
        (loss_stem + 0.65 * loss_eng + 0.15 * kl).backward()
        opt2b.step()
    b_e, b_s = eval_pair(m_2b)
    print(f"Run 2B (STEM + Replay + KL) | Eng Loss = {b_e:.3f} (KEPT!)  | STEM Loss = {b_s:.3f} (learned!)")
    print("\nTakeaway: Exact same Replay + KL formula (`loss_stem + 0.65*loss_eng + 0.15*kl`) runs in Stage 2B!\n")


# =============================================================================
# LAB 4: Completion-Only SFT Loss Masking (`ignore_index = -100`)
# =============================================================================

def lab4_sft_completion_mask() -> None:
    print("=" * 74)
    print("LAB 4 · POST-TRAINING (SFT): COMPLETION-ONLY LOSS MASKING (-100)")
    print("=" * 74)
    torch.manual_seed(11)

    seq_tokens = ["Question:", "What", "is", "photosynthesis?", "Answer:", "Plants", "use", "sunlight.", "<|eos|>"]
    prompt_len = 5  # First 5 tokens are the printed question ("Question: ... Answer:")
    vocab_size = 20

    # Dummy random logits for each position predicting the next token
    logits = torch.randn(len(seq_tokens) - 1, vocab_size, requires_grad=True)
    raw_targets = torch.arange(1, len(seq_tokens))  # Next-token IDs

    # Build Completion-Only SFT labels: set ALL prompt positions to -100!
    sft_labels = raw_targets.clone()
    for i in range(prompt_len - 1):
        sft_labels[i] = -100

    loss = F.cross_entropy(logits, sft_labels, ignore_index=-100)
    loss.backward()

    print(f"{'Pos':>3s} | {'Input Token':16s} -> {'Next Token':16s} | {'Label':>6s} | {'Grad Norm':>9s} | Status")
    print("-" * 82)
    for i in range(len(seq_tokens) - 1):
        gnorm = float(logits.grad[i].norm().item())
        lbl = int(sft_labels[i].item())
        status = "MASKED (0 gradient!)" if lbl == -100 else "GRADED & LEARNED!"
        print(f"{i:3d} | {seq_tokens[i]:16s} -> {seq_tokens[i+1]:16s} | {lbl:6d} | {gnorm:9.4f} | {status}")

    print("\nTakeaway: Every Question token has EXACTLY 0.0000 gradient; only the Answer + <|eos|> teach the model!\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Instant hands-on PyTorch labs for Lessons 2, 3, and 4")
    ap.add_argument("--lesson", type=int, choices=[2, 3, 4], default=None, help="Run a specific lesson lab (2, 3, or 4)")
    args = ap.parse_args()

    if args.lesson == 2:
        lab2_pretraining_step()
    elif args.lesson == 3:
        lab3_forgetting_vs_replay_kl()
    elif args.lesson == 4:
        lab4_sft_completion_mask()
    else:
        lab2_pretraining_step()
        lab3_forgetting_vs_replay_kl()
        lab4_sft_completion_mask()


if __name__ == "__main__":
    main()
