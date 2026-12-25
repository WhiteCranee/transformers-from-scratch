"""Hands-On Lab 1: Trace Every Operation Inside a 6-Layer Modern Transformer.

Run directly in PowerShell (works right after `git clone`, even before downloading checkpoints):
  python src/trace_forward_pass.py

Or trace ANY custom sentence live once `checkpoints/stage2b_stem_clean.pt` is downloaded:
  python src/trace_forward_pass.py --prompt "Gravity pulls Earth around the"

What this lab prints step by step:
  Part 1 — Tiny 4-Number Hand-Checkable Walkthrough (Pure Math):
    • RMSNorm (Root Mean Square Normalization)
    • RoPE (Rotary Position Embeddings — proves dot product depends only on relative distance!)
    • Scaled Dot-Product Attention (Q, K, V) + Causal Mask (-inf) + Softmax
    • Residual Add (x = x + delta)
    • SwiGLU MLP (SiLU dimmer gate * Up projection)

  Part 2 — Real 6-Layer Trace Across All 6 Floors (Embed -> L0..L5 -> Final Softmax):
    • Which earlier tokens the last token attends to at every layer
    • Real residual update norms (||Delta_Attn|| vs ||Delta_MLP||) and SwiGLU gate open %
    • Real Logit Lens top-3 predictions at every layer
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
REPO_DIR = SRC_DIR.parent
DATA_DIR = REPO_DIR / "data"
CKPT_DIR = REPO_DIR / "checkpoints"
XRAY_PATH = REPO_DIR / "export" / "teacher_xray_data.json"


# =============================================================================
# PART 1: Pure-Python 4-Number Walkthrough (Verify Every Acronym By Hand!)
# =============================================================================

def tiny_rmsnorm(vec: list[float], eps: float = 1e-5) -> list[float]:
    rms = math.sqrt(sum(v * v for v in vec) / len(vec) + eps)
    return [v / rms for v in vec]


def tiny_rope_2d(vec2: tuple[float, float], pos: int, theta: float = 0.5) -> tuple[float, float]:
    ang = pos * theta
    c, s = math.cos(ang), math.sin(ang)
    return (vec2[0] * c - vec2[1] * s, vec2[0] * s + vec2[1] * c)


def tiny_softmax(scores: list[float]) -> list[float]:
    m = max(scores)
    exps = [0.0 if v == float("-inf") else math.exp(v - m) for v in scores]
    tot = sum(exps)
    return [e / tot for e in exps]


def tiny_silu(x: float) -> float:
    return x / (1.0 + math.exp(-x))


def run_tiny_math_demo() -> None:
    print("=" * 72)
    print("PART 1 · TINY 4-NUMBER WALKTHROUGH (EVERY ACRONYM IN PLAIN MATH)")
    print("=" * 72)

    # 1. RMSNorm
    raw_x = [3.4, -2.5, 1.8, -0.9]
    norm_x = tiny_rmsnorm(raw_x)
    rms_before = math.sqrt(sum(v * v for v in raw_x) / len(raw_x))
    rms_after = math.sqrt(sum(v * v for v in norm_x) / len(norm_x))
    print("\n1) RMSNorm (Root Mean Square Normalization):")
    print(f"   Before: {[round(v, 2) for v in raw_x]}  (RMS = {rms_before:.2f})")
    print(f"   After : {[round(v, 2) for v in norm_x]}  (RMS = {rms_after:.2f} -> calm, stable scale)")

    # 2. RoPE relative-distance proof
    q_base, k_base = (1.0, 0.5), (0.8, -0.3)
    dot_pos_4_6 = sum(a * b for a, b in zip(tiny_rope_2d(q_base, 6), tiny_rope_2d(k_base, 4)))
    dot_pos_10_12 = sum(a * b for a, b in zip(tiny_rope_2d(q_base, 12), tiny_rope_2d(k_base, 10)))
    print("\n2) RoPE (Rotary Position Embeddings):")
    print(f"   Dot product at (pos 6 vs pos 4, gap = 2)  : {dot_pos_4_6:+.6f}")
    print(f"   Dot product at (pos 12 vs pos 10, gap = 2): {dot_pos_10_12:+.6f}  (IDENTICAL!)")

    # 3. Causal Mask (-inf) + Softmax
    raw_scores = [0.4, 1.8, 0.9, 2.5]  # Imagine token at index 2 looking at tokens 0, 1, 2, and future token 3
    masked = [0.4, 1.8, 0.9, float("-inf")]  # Index 3 is in the future -> stamped with -inf!
    probs = tiny_softmax(masked)
    print("\n3) Causal Mask (-inf) + Softmax (token at pos 2 looking at pos 0..3):")
    print(f"   Raw dot-product scores : {raw_scores}")
    print(f"   After Causal Mask      : [0.4, 1.8, 0.9, -inf]  (future pos 3 blocked!)")
    print(f"   After Softmax (%)      : {[f'{p*100:.1f}%' for p in probs]}  (sum = {sum(probs)*100:.0f}%)")

    # 4. Residual Add
    delta_attn = [0.15, -0.20, 0.45, 0.10]
    updated = [a + b for a, b in zip(norm_x, delta_attn)]
    print("\n4) Residual Add (x_new = x + delta):")
    print(f"   Skip highway x         : {[round(v, 2) for v in norm_x]}")
    print(f"   + Attention clue delta : {[round(v, 2) for v in delta_attn]}")
    print(f"   = Updated vector       : {[round(v, 2) for v in updated]}  (nothing erased!)")

    # 5. SwiGLU Gate
    gate_vals = [1.8, -1.5, 0.9, -2.2]
    up_vals = [1.0, 2.0, 1.5, 3.0]
    silu_g = [tiny_silu(g) for g in gate_vals]
    gated = [sg * u for sg, u in zip(silu_g, up_vals)]
    print("\n5) SwiGLU MLP Gate (SiLU(W_gate) * W_up):")
    print(f"   Gate pre-activations   : {gate_vals}")
    print(f"   After SiLU dimmer      : {[round(v, 2) for v in silu_g]}  (negatives closed near 0!)")
    print(f"   Multiplied by W_up     : {[round(v, 2) for v in gated]}  (only positive features pass)")


# =============================================================================
# PART 2: Real 6-Layer Trace (Live PyTorch Checkpoint OR Cached Telemetry)
# =============================================================================

def print_trace_table(prompt: str, tokens: list[str], logit_lens: list[dict], energy: list[dict], attn_rows: list[list[float]]) -> None:
    print("\n" + "=" * 72)
    print(f"PART 2 · REAL 6-LAYER FORWARD PASS TRACE (15.73M MODEL · STAGE 2B)")
    print("=" * 72)
    print(f"Prompt : {prompt!r}")
    print(f"Tokens : {tokens}\n")

    print(f"{'Depth':7s} | {'Top Attended Earlier Token':28s} | {'||Attn||':8s} | {'||MLP||':7s} | {'SwiGLU>0':8s} | Top-3 Guesses (Logit Lens)")
    print("-" * 108)
    for i, step in enumerate(logit_lens):
        layer = step["layer"]
        top3 = ", ".join(f"{t['tok']!r} {t['p']*100:.1f}%" for t in step["top"][:3])
        if i == 0:
            print(f"{layer:7s} | {'(raw embedding lookup)':28s} | {'—':>8s} | {'—':>7s} | {'—':>8s} | {top3}")
        else:
            row = attn_rows[i - 1]
            best_idx = max(range(len(row)), key=lambda k: row[k])
            best_lbl = f"{tokens[best_idx]!r} ({row[best_idx]*100:.1f}%)"
            e = energy[i - 1]
            print(
                f"{layer:7s} | {best_lbl:28s} | {e['attn_norm']:8.2f} | {e['mlp_norm']:7.2f} | "
                f"{e['swiglu_active_pct']:7.1f}% | {top3}"
            )


def trace_live_checkpoint(prompt: str, ckpt_name: str = "stage2b_stem_clean.pt") -> None:
    import torch
    import torch.nn.functional as F
    from tokenizers import Tokenizer

    sys.path.insert(0, str(SRC_DIR))
    from model import TeacherConfig, TeacherGPT, apply_rope, rms_norm  # noqa: E402

    meta = json.loads((DATA_DIR / "dataset_meta.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(DATA_DIR / "tokenizer.json"))
    dev = (
        torch.device("cuda")
        if torch.cuda.is_available()
        else (torch.device("mps") if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else torch.device("cpu"))
    )
    cfg = TeacherConfig(vocab_size=meta["vocab_size"], d_model=384, n_layers=6, n_heads=6, d_ffn=1536, max_seq_len=256)
    model = TeacherGPT(cfg).to(dev)
    model.load_state_dict(torch.load(CKPT_DIR / ckpt_name, map_location=dev, weights_only=True))
    model.eval()

    ids = tok.encode(prompt).ids
    tokens = [tok.decode([i], skip_special_tokens=False) for i in ids]
    bx = torch.tensor([ids], dtype=torch.long, device=dev)

    with torch.inference_mode():
        T = bx.size(1)
        x = model.tok_emb(bx)
        cos = model.cos[:T].unsqueeze(0).unsqueeze(0)
        sin = model.sin[:T].unsqueeze(0).unsqueeze(0)

        def decode_lens(h_vec: torch.Tensor, name: str) -> dict:
            logits = F.linear(rms_norm(h_vec, model.final_norm, cfg.rms_eps), model.tok_emb.weight)[0, -1].float()
            probs = F.softmax(logits, dim=-1)
            vals, idxs = torch.topk(probs, 3)
            return {
                "layer": name,
                "top": [{"tok": tok.decode([int(ix)], skip_special_tokens=False), "p": float(v)} for v, ix in zip(vals, idxs)],
            }

        logit_lens = [decode_lens(x, "Embed")]
        energy = []
        attn_rows = []
        for li, blk in enumerate(model.blocks):
            h1 = rms_norm(x, blk.norm1, blk.eps)
            q = apply_rope(blk.w_q(h1).view(1, T, blk.n_heads, blk.head_dim).transpose(1, 2), cos, sin)
            k = apply_rope(blk.w_k(h1).view(1, T, blk.n_heads, blk.head_dim).transpose(1, 2), cos, sin)
            v = blk.w_v(h1).view(1, T, blk.n_heads, blk.head_dim).transpose(1, 2)
            scores = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(blk.head_dim)
            mask = torch.triu(torch.ones((T, T), device=dev, dtype=torch.bool), diagonal=1)
            probs = F.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
            attn_rows.append(probs[0].mean(dim=0)[-1].cpu().tolist())
            da = blk.w_o((probs.to(v.dtype) @ v).transpose(1, 2).contiguous().view(1, T, cfg.d_model))
            x = x + da

            h2 = rms_norm(x, blk.norm2, blk.eps)
            g = blk.w_gate(h2)
            dm = blk.w_down(F.silu(g) * blk.w_up(h2))
            x = x + dm

            energy.append({
                "attn_norm": float(da[0, -1].float().norm().item()),
                "mlp_norm": float(dm[0, -1].float().norm().item()),
                "swiglu_active_pct": float((g[0, -1] > 0).float().mean().item() * 100.0),
            })
            logit_lens.append(decode_lens(x, f"L{li}"))

    print_trace_table(prompt, tokens, logit_lens, energy, attn_rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Lab 1: Trace a modern 6-layer Transformer forward pass step by step")
    ap.add_argument("--prompt", type=str, default=None, help="Custom prompt (requires downloaded checkpoints/*.pt)")
    ap.add_argument("--checkpoint", type=str, default="stage2b_stem_clean.pt", help="Checkpoint filename inside checkpoints/")
    ap.add_argument("--tiny-only", action="store_true", help="Run only Part 1 (pure-Python 4-number walkthrough)")
    args = ap.parse_args()

    run_tiny_math_demo()
    if args.tiny_only:
        return

    ckpt_path = CKPT_DIR / args.checkpoint
    if args.prompt is not None:
        if not ckpt_path.is_file():
            print(
                f"\nCheckpoint `{ckpt_path}` not downloaded yet. Download v1.0.0 checkpoints with:\n"
                "  gh release download v1.0.0 -R WhiteCranee/transformers-from-scratch --dir checkpoints"
            )
            return
        trace_live_checkpoint(args.prompt, args.checkpoint)
        return

    if ckpt_path.is_file():
        trace_live_checkpoint("Plants use sunlight to make", args.checkpoint)
    elif XRAY_PATH.is_file():
        xr = json.loads(XRAY_PATH.read_text(encoding="utf-8"))
        tr = xr["traces"]["stage2b_stem_clean"]["stem_attn"]
        attn_rows = [layer["avg"][-1] for layer in tr["attn_layers"]]
        print_trace_table(tr["prompt"], tr["tokens"], tr["logit_lens"], tr["energy"], attn_rows)
        print("\n(Tip: download Release v1.0.0 checkpoints into `checkpoints/` to trace ANY custom `--prompt` live!)")


if __name__ == "__main__":
    main()
