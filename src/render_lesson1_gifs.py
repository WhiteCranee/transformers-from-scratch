"""Render Two Publication-Grade Vaswani-Style Animated GIFs for Lesson 1.

Uses 100% REAL measured Stage 2B forward-pass tensors from `export/teacher_xray_data.json`:
  1. `assets/figures/lesson1_forward_pass_flow.gif` (Figure 2b):
     Watch the token `"make"` travel up through Embed -> Layer 0 -> ... -> Layer 5 -> Softmax,
     with live curved attention arcs, real residual update norms, and live Logit Lens guesses.
  2. `assets/figures/lesson1_attention_and_swiglu.gif` (Figure 2c):
     6-step plain-English visual walkthrough of every single acronym inside one modern block:
     RMSNorm -> Q/K/V -> RoPE -> Causal Mask + Softmax -> Residual Add -> SwiGLU MLP.

Visual standard: Pure white paper (#FFFFFF), crisp black ink (#111827), soft Vaswani pastels,
classic serif "Figure N:" bottom captions, zero overlapping text.
"""
from __future__ import annotations

import io
import json
import math
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image

SRC_DIR = Path(__file__).resolve().parent
REPO_DIR = SRC_DIR.parent
XRAY_PATH = REPO_DIR / "export" / "teacher_xray_data.json"
FIG_DIR = REPO_DIR / "assets" / "figures"

WHITE = "#FFFFFF"
INK = "#111827"
MUTED = "#4B5563"
GRAY = "#F3F4F6"
BORDER_SOFT = "#D1D5DB"
ROSE = "#FBE2E5"
PEACH = "#FCE4C2"
LEMON = "#FBF8CC"
SKY = "#CBE8F6"
LAVENDER = "#DDE2F5"
MINT = "#D5F0DB"
BLUE_INK = "#1D4ED8"
RED_INK = "#B91C1C"
GREEN_INK = "#047857"


def _pbox(ax, x: float, y: float, w: float, h: float, fc: str, ec: str = INK, lw: float = 1.35, r: float = 0.16, z: int = 2) -> None:
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
    ))


def _arrow(ax, x1: float, y1: float, x2: float, y2: float, color: str = INK, lw: float = 1.35, rad: float = 0.0, z: int = 3) -> None:
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5,head_width=3.2",
        color=color, linewidth=lw, zorder=z,
    ))


def _fig_to_pil(fig, dpi: int = 115) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=WHITE)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB").quantize(colors=128, method=Image.Quantize.MEDIANCUT)


# =============================================================================
# GIF 1: Real 6-Layer Forward Pass Walkthrough (Figure 2b)
# =============================================================================

def render_forward_pass_gif(xr: dict) -> Path:
    tr = xr["traces"]["stage2b_stem_clean"]["stem_attn"]
    toks = [t.strip() if t.strip() else t for t in tr["tokens"]]  # ['P','l','ants','use','sunlight','to','make']
    lens = tr["logit_lens"]  # 7 items: Embed, L0..L5
    energy = tr["energy"]    # 6 items: L0..L5
    attns = [row["avg"][-1] for row in tr["attn_layers"]]  # 6 x 7 weights from "make"

    stage_notes = [
        ("Raw Embedding Lookup", "Before Layer 0 runs, the vector only holds the dictionary entry for 'make'. It has not seen 'Plants' or 'sunlight' yet."),
        ("Layer 0 · Local Context", "Attention stays mostly next door ('to' 31.5%). The model guesses common everyday pairs like 'make sure' or 'make up'."),
        ("Layer 1 · Reaching Back", "Attention locks 35.2% onto 'sunlight', starting to pull science context sideways into the 'make' vector."),
        ("Layer 2 · Big Attention Shift", "Attention norm surges (9.46 > MLP 6.08), combining 'sunlight' (32.7%) + 'ants' (14.7%) to drop generic 'make up'."),
        ("Layer 3 · Topic Refinement", "Attention mixes 'use' (20.0%) and 'sunlight' (28.0%) while MLP narrows the phrasing toward a noun object."),
        ("Layer 4 · Pre-Output Setup", "Both Attention (8.19) and MLP (7.32) balance 'sunlight' (23.6%) and 'ants' (15.7%) to prepare the final answer."),
        ("Layer 5 · Final Prediction!", "Attention hits 38.4% on 'sunlight' and MLP fires hard (20.35), pushing 'food' to #1 in the final Softmax readout."),
    ]

    # Build smooth keyframes + 2 intermediate blend frames between consecutive layers
    key_states = []
    for idx in range(7):  # 0=Embed, 1=L0 .. 6=L5
        attn_vec = np.zeros(7, dtype=np.float64) if idx == 0 else np.array(attns[idx - 1], dtype=np.float64)
        attn_n = 0.0 if idx == 0 else float(energy[idx - 1]["attn_norm"])
        mlp_n = 0.0 if idx == 0 else float(energy[idx - 1]["mlp_norm"])
        gate_pct = 0.0 if idx == 0 else float(energy[idx - 1]["swiglu_active_pct"])
        key_states.append({
            "idx": idx,
            "layer_name": lens[idx]["layer"],
            "entropy": float(lens[idx]["entropy"]),
            "top3": [(t["tok"], float(t["p"])) for t in lens[idx]["top"][:3]],
            "attn": attn_vec,
            "attn_norm": attn_n,
            "mlp_norm": mlp_n,
            "gate_pct": gate_pct,
            "title": stage_notes[idx][0],
            "note": stage_notes[idx][1],
        })

    # Construct frame sequence: hold on each layer + 3 smooth transition frames between layers
    seq: list[tuple[dict, int]] = []
    for i, ks in enumerate(key_states):
        hold_ms = 2600 if i == len(key_states) - 1 else (1650 if i == 0 else 1550)
        seq.append((ks, hold_ms))
        if i < len(key_states) - 1:
            nxt = key_states[i + 1]
            for k in (1, 2, 3):
                t = k / 4.0
                te = t * t * (3.0 - 2.0 * t)
                blend = {
                    "idx": ks["idx"] + te,
                    "layer_name": nxt["layer_name"] if t >= 0.5 else ks["layer_name"],
                    "entropy": ks["entropy"] * (1 - te) + nxt["entropy"] * te,
                    "top3": nxt["top3"] if t >= 0.5 else ks["top3"],
                    "attn": ks["attn"] * (1 - te) + nxt["attn"] * te,
                    "attn_norm": ks["attn_norm"] * (1 - te) + nxt["attn_norm"] * te,
                    "mlp_norm": ks["mlp_norm"] * (1 - te) + nxt["mlp_norm"] * te,
                    "gate_pct": ks["gate_pct"] * (1 - te) + nxt["gate_pct"] * te,
                    "title": nxt["title"] if t >= 0.5 else ks["title"],
                    "note": nxt["note"] if t >= 0.5 else ks["note"],
                }
                seq.append((blend, 85))

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "figure.facecolor": WHITE,
    })

    pil_frames: list[Image.Image] = []
    durations: list[int] = []

    stack_labels = [
        ("Embed",  "Token Lookup E[i]",      ROSE),
        ("L0",     "Layer 0 · Attn + MLP",   GRAY),
        ("L1",     "Layer 1 · Attn + MLP",   GRAY),
        ("L2",     "Layer 2 · Attn + MLP",   GRAY),
        ("L3",     "Layer 3 · Attn + MLP",   GRAY),
        ("L4",     "Layer 4 · Attn + MLP",   GRAY),
        ("L5",     "Layer 5 · Attn + MLP",   GRAY),
    ]

    for st, dur in seq:
        fig = plt.figure(figsize=(10.6, 6.2), dpi=115, facecolor=WHITE)
        ax = fig.add_axes([0.015, 0.075, 0.97, 0.89])
        ax.set_xlim(0, 10.6)
        ax.set_ylim(0, 6.2)
        ax.axis("off")

        # Title banner
        _pbox(ax, 0.1, 5.56, 10.4, 0.54, GRAY, lw=1.25, r=0.14)
        ax.text(0.32, 5.83, 'Prompt: "Plants use sunlight to make ___"', ha="left", va="center", fontsize=10.2, fontweight="bold", color=INK)
        ax.text(10.28, 5.83, f"Active Depth: {st['layer_name']}   |   Stage 2B (15.73M Model)", ha="right", va="center", fontsize=8.8, fontweight="bold", color=BLUE_INK)

        # ---- LEFT COLUMN: 6-Layer Vertical Stack ----
        _pbox(ax, 0.1, 0.18, 2.55, 5.22, WHITE, lw=1.35, r=0.16)
        ax.text(1.375, 5.18, "6-Layer Residual Stack", ha="center", va="center", fontsize=9.0, fontweight="bold", color=INK)

        # Softmax cap at top
        is_top = st["idx"] >= 5.7
        _pbox(ax, 0.34, 4.58, 2.07, 0.40, MINT if is_top else WHITE, lw=1.5 if is_top else 1.1, r=0.10)
        ax.text(1.375, 4.78, "Final Norm → Softmax", ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK)

        ys = [0.36 + i * 0.58 for i in range(7)]
        active_i = int(round(st["idx"]))
        for i, (code, desc, base_fc) in enumerate(stack_labels):
            y = ys[i]
            if i == active_i:
                fc = ROSE if i == 0 else (MINT if i == 6 else PEACH)
                lw = 2.0
            elif i < active_i:
                fc = LAVENDER
                lw = 1.15
            else:
                fc = WHITE
                lw = 1.0
            _pbox(ax, 0.34, y, 2.07, 0.42, fc, lw=lw, r=0.10)
            ax.text(1.375, y + 0.21, desc, ha="center", va="center", fontsize=7.8, fontweight="bold" if i == active_i else "normal", color=INK)
            # Upward arrow to next box
            if i < 6:
                _arrow(ax, 1.375, y + 0.42, 1.375, ys[i + 1], lw=1.15)
            else:
                _arrow(ax, 1.375, y + 0.42, 1.375, 4.58, lw=1.15)

        # Smooth sliding pointer triangle showing exact current vector height
        ptr_y = ys[0] + 0.21 + (ys[-1] - ys[0]) * (st["idx"] / 6.0)
        ax.scatter(0.22, ptr_y, marker=">", s=70, c=BLUE_INK, edgecolors=INK, linewidths=0.7, zorder=6)

        # ---- MIDDLE COLUMN TOP: Live Causal Attention Arcs ----
        _pbox(ax, 2.85, 2.48, 4.55, 2.92, WHITE, lw=1.35, r=0.16)
        ax.text(5.125, 5.18, "Step A · Causal Self-Attention (Talking Sideways)", ha="center", va="center", fontsize=8.9, fontweight="bold", color=INK)
        ax.text(5.125, 4.90, "Arc width = real % attention weight pulled into 'make'", ha="center", va="center", fontsize=7.5, color=MUTED)

        # 7 token boxes across middle panel
        txs = np.linspace(3.22, 7.03, 7)
        ty = 2.82
        attn_w = st["attn"]
        top_two = set(np.argsort(attn_w)[-2:].tolist()) if attn_w.sum() > 0.05 else set()
        for ti, tok_lbl in enumerate(toks):
            bw = 0.56 if tok_lbl == "sunlight" else (0.48 if tok_lbl in ("ants", "make", "use") else 0.38)
            if ti == 6:
                fc_t = PEACH
            elif ti == 4 and attn_w[4] >= 0.20:
                fc_t = LEMON
            elif attn_w[ti] >= 0.14:
                fc_t = SKY
            else:
                fc_t = GRAY
            _pbox(ax, txs[ti] - bw / 2, ty, bw, 0.36, fc_t, lw=1.25 if ti in (4, 6) else 1.0, r=0.08, z=4)
            ax.text(txs[ti], ty + 0.18, tok_lbl, ha="center", va="center", fontsize=7.6, fontweight="bold" if ti in (4, 6) else "normal", color=INK, zorder=5)
            # Show numeric % underneath each token
            pct_txt = "—" if attn_w.sum() < 0.02 else f"{attn_w[ti]*100:.0f}%"
            ax.text(txs[ti], ty - 0.17, pct_txt, ha="center", va="center", fontsize=7.1,
                    fontweight="bold" if ti in top_two else "normal", color=BLUE_INK if ti == 4 and attn_w[4] > 0.2 else MUTED)

        # Curved arcs from "make" (ti=6) back to tokens 0..5
        if attn_w.sum() > 0.02:
            x_src = txs[6]
            for ti in range(6):
                w = float(attn_w[ti])
                if w < 0.03:
                    continue
                rad = 0.38 + 0.055 * (6 - ti)
                col = BLUE_INK if ti == 4 else INK
                lw = 0.7 + 7.5 * w
                al = min(0.95, 0.22 + 1.8 * w)
                ax.add_patch(FancyArrowPatch(
                    (x_src, ty + 0.37), (txs[ti], ty + 0.37),
                    connectionstyle=f"arc3,rad={rad}",
                    arrowstyle="-|>,head_length=4.5,head_width=2.8",
                    color=col, linewidth=lw, alpha=al, zorder=3,
                ))
            # Highlight badge on "sunlight" once it becomes strong
            if attn_w[4] >= 0.15:
                _pbox(ax, 5.10, 4.18, 1.75, 0.38, LEMON, ec=BLUE_INK, lw=1.25, r=0.10, z=6)
                ax.text(5.975, 4.37, f"sunlight → {attn_w[4]*100:.1f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color=BLUE_INK, zorder=7)
        else:
            ax.text(5.125, 3.92, "Before Layer 0: no tokens have exchanged info yet", ha="center", va="center", fontsize=8.3, style="italic", color=MUTED)

        # ---- MIDDLE COLUMN BOTTOM: Residual Highway Norms + Plain-English Takeaway ----
        _pbox(ax, 2.85, 0.18, 4.55, 2.12, WHITE, lw=1.35, r=0.16)
        ax.text(5.125, 2.08, "Step B · Update Size Added to Residual Stream", ha="center", va="center", fontsize=8.7, fontweight="bold", color=INK)

        bar_rows = [
            ("Attention update ‖ΔAttn‖", st["attn_norm"], 22.0, PEACH, f"{st['attn_norm']:.2f}"),
            ("SwiGLU MLP update ‖ΔMLP‖", st["mlp_norm"], 22.0, SKY, f"{st['mlp_norm']:.2f}"),
            ("SwiGLU gates open (> 0)", st["gate_pct"], 100.0, MINT, f"{st['gate_pct']:.1f}%"),
        ]
        for bi, (blbl, bval, bmax, bfc, btxt) in enumerate(bar_rows):
            by = 1.66 - bi * 0.34
            ax.text(3.02, by, blbl, ha="left", va="center", fontsize=7.6, color=INK)
            _pbox(ax, 5.02, by - 0.10, 1.72, 0.20, GRAY, lw=0.8, r=0.05)
            fw = max(0.06, 1.72 * min(1.0, bval / bmax))
            if bval > 0.01:
                _pbox(ax, 5.02, by - 0.10, fw, 0.20, bfc, lw=0.8, r=0.05)
            ax.text(7.24, by, btxt, ha="right", va="center", fontsize=7.8, fontweight="bold", color=INK)

        # Plain-English 2-line takeaway box
        _pbox(ax, 3.00, 0.28, 4.25, 0.58, GRAY, lw=0.9, r=0.10)
        ax.text(3.12, 0.70, st["title"], ha="left", va="center", fontsize=7.8, fontweight="bold", color=INK)
        wrapped = "\n".join(textwrap.wrap(st["note"], width=68)[:2])
        ax.text(3.12, 0.45, wrapped, ha="left", va="center", fontsize=6.9, color=MUTED, linespacing=1.18)

        # ---- RIGHT COLUMN: Live Logit Lens Readout ----
        _pbox(ax, 7.60, 0.18, 2.90, 5.22, WHITE, lw=1.35, r=0.16)
        ax.text(9.05, 5.18, "Logit Lens (Top 3 Guesses)", ha="center", va="center", fontsize=8.9, fontweight="bold", color=INK)
        ax.text(9.05, 4.90, "If we stopped at this layer:", ha="center", va="center", fontsize=7.5, color=MUTED)

        for ti, (tok_p, prob) in enumerate(st["top3"]):
            ry = 4.18 - ti * 1.05
            tok_disp = repr(tok_p)
            card_fc = MINT if (ti == 0 and active_i == 6) else (LEMON if ti == 0 else GRAY)
            _pbox(ax, 7.78, ry - 0.36, 2.54, 0.84, card_fc, lw=1.3 if ti == 0 else 0.95, r=0.12)
            ax.text(7.92, ry + 0.24, f"#{ti + 1}  {tok_disp}", ha="left", va="center", fontsize=9.2 if ti == 0 else 8.4, fontweight="bold", color=INK)
            ax.text(10.18, ry + 0.24, f"{prob*100:.1f}%", ha="right", va="center", fontsize=8.8, fontweight="bold", color=GREEN_INK if (ti == 0 and active_i == 6) else INK)
            # Probability bar
            _pbox(ax, 7.92, ry - 0.18, 2.26, 0.20, WHITE, lw=0.8, r=0.05)
            pw = max(0.06, 2.26 * min(1.0, prob))
            _pbox(ax, 7.92, ry - 0.18, pw, 0.20, MINT if ti == 0 else SKY, lw=0.8, r=0.05)

        # Entropy + Residual Highway legend card at bottom-right
        _pbox(ax, 7.78, 0.34, 2.54, 1.18, GRAY, lw=1.0, r=0.12)
        ax.text(9.05, 1.28, f"Uncertainty (Entropy H): {st['entropy']:.2f}", ha="center", va="center", fontsize=7.8, fontweight="bold", color=INK)
        ax.text(9.05, 0.90, "Lower H = more confident.\nNotice 'make' starts at 100%\n(itself) then shifts to 'food'.", ha="center", va="center", fontsize=7.1, color=MUTED, linespacing=1.28)

        fig.text(
            0.5, 0.028,
            "Figure 2b: Real 6-layer forward pass on 'Plants use sunlight to make ___' showing live attention arcs and Logit Lens guesses.",
            ha="center", va="center", fontfamily="serif", fontsize=9.3, fontweight="bold", color=INK,
        )

        pil_frames.append(_fig_to_pil(fig, dpi=115))
        durations.append(dur)

    out_path = FIG_DIR / "lesson1_forward_pass_flow.gif"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=durations, loop=0, optimize=True)
    print(f"Rendered {out_path.name}: {len(pil_frames)} frames, {pil_frames[0].size}, {out_path.stat().st_size // 1024} KB", flush=True)
    return out_path


# =============================================================================
# GIF 2: Inside One Transformer Block — 6-Step Acronym Walkthrough (Figure 2c)
# =============================================================================

def render_block_mechanics_gif(xr: dict) -> Path:
    tr = xr["traces"]["stage2b_stem_clean"]["stem_attn"]
    toks = [t.strip() if t.strip() else t for t in tr["tokens"]]
    l2_mat = np.array(tr["attn_layers"][2]["avg"], dtype=np.float64)  # real 7x7 Layer 2 causal attention

    steps = [
        {
            "num": 1, "tab": "1. RMSNorm", "color": LEMON,
            "acronym": "RMSNorm",
            "full": "Root Mean Square Normalization",
            "plain": "Rescales the 384 numbers in a vector\nby their average size (root-mean-square)\nso values stay steady and never explode.",
            "why": "Applied BEFORE Attention and BEFORE\nMLP ('Pre-Norm') to keep deep 6-layer\nto 128-layer training stable.",
            "code": "y = x * rsqrt(mean(x**2) + eps) * w",
        },
        {
            "num": 2, "tab": "2. Q, K, V", "color": PEACH,
            "acronym": "Q, K, V",
            "full": "Query, Key, and Value Vectors",
            "plain": "Each word makes 3 small copies of itself:\n• Q (Query): What info am I looking for?\n• K (Key): What topic/clue do I hold?\n• V (Value): The message I share if matched.",
            "why": "Dot product Q · K scores how well\n'make' matches every earlier word like\n'sunlight', then blends their Values.",
            "code": "q, k, v = W_q(h), W_k(h), W_v(h)",
        },
        {
            "num": 3, "tab": "3. RoPE", "color": LAVENDER,
            "acronym": "RoPE",
            "full": "Rotary Position Embeddings",
            "plain": "Rotates pairs of numbers in Q and K\nby an angle based on word position\n(pos 0, 1, 2, ...).",
            "why": "When Q and K take a dot product, only\nthe angle DIFFERENCE matters — so the\nmodel knows exact word distance!",
            "code": "q, k = apply_rope(q, pos), apply_rope(k, pos)",
        },
        {
            "num": 4, "tab": "4. Mask+Softmax", "color": ROSE,
            "acronym": "Causal Mask + Softmax",
            "full": "Block Future Words & Turn Into %",
            "plain": "Sets all future word scores (upper-right\ntriangle) to -infinity before Softmax\nso future tokens get 0.0% weight.",
            "why": "Prevents cheating during next-word\nprediction and turns remaining scores\ninto clean % weights summing to 100%.",
            "code": "probs = softmax(scores.masked_fill(fut, -inf))",
        },
        {
            "num": 5, "tab": "5. Residual Add", "color": MINT,
            "acronym": "Residual Add (x + Δ)",
            "full": "Skip-Connection Conveyor Belt",
            "plain": "Adds Attention's output directly onto\nthe original vector x instead of\nreplacing or erasing it.",
            "why": "Gives both signals and gradients a clean\nhighway straight across all 6 layers\nwith zero vanishing-signal collapse.",
            "code": "x = x + W_o(attn_out)",
        },
        {
            "num": 6, "tab": "6. SwiGLU MLP", "color": SKY,
            "acronym": "SwiGLU MLP",
            "full": "Swish-Gated Linear Unit (Feed-Forward)",
            "plain": "Expands each word's vector 4x (384→1536)\nthrough TWO lanes: Gate (SiLU dimmer\nswitch) × Up, then shrinks back to 384.",
            "why": "~60% of gate units stay near 0 (closed)\nwhile ~40% open to retrieve learned\nfacts & grammar patterns per token.",
            "code": "ff = W_down(silu(W_gate(h)) * W_up(h))",
        },
    ]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "figure.facecolor": WHITE,
    })

    # Render 4 smooth animation sub-frames per step (24 total frames) so motion feels crisp & alive!
    pil_frames: list[Image.Image] = []
    durations: list[int] = []

    for s_idx, sd in enumerate(steps):
        for sub in range(4):
            phase = sub / 3.0  # 0.0 -> 1.0 within step
            fig = plt.figure(figsize=(10.6, 6.2), dpi=115, facecolor=WHITE)
            ax = fig.add_axes([0.015, 0.075, 0.97, 0.89])
            ax.set_xlim(0, 10.6)
            ax.set_ylim(0, 6.2)
            ax.axis("off")

            # ---- TOP STEPPER BAR (Steps 1..6) ----
            tab_w = 1.62
            gap = 0.13
            for ti, st_item in enumerate(steps):
                tx = 0.12 + ti * (tab_w + gap)
                is_cur = (ti == s_idx)
                fc = st_item["color"] if is_cur else (GRAY if ti < s_idx else WHITE)
                _pbox(ax, tx, 5.56, tab_w, 0.50, fc, lw=1.9 if is_cur else 1.0, r=0.12)
                ax.text(tx + tab_w / 2, 5.81, st_item["tab"], ha="center", va="center",
                        fontsize=8.2, fontweight="bold" if is_cur else "normal", color=INK)
                if ti < 5:
                    _arrow(ax, tx + tab_w, 5.81, tx + tab_w + gap, 5.81, lw=1.0)

            # ---- LEFT VISUAL CANVAS (x = 0.12..6.22, y = 0.22..5.34) ----
            _pbox(ax, 0.12, 0.22, 6.10, 5.12, WHITE, lw=1.35, r=0.16, z=1)

            if s_idx == 0:
                # STEP 1: RMSNorm visual (raw huge numbers -> calm scaled numbers)
                ax.text(3.17, 5.04, "Step 1 · RMSNorm Keeps Vector Numbers Steady", ha="center", va="center", fontsize=9.6, fontweight="bold", color=INK)
                raw_v = [3.4, -2.5, 1.8, -0.9]
                rms = math.sqrt(sum(v * v for v in raw_v) / 4.0)
                norm_v = [v / rms for v in raw_v]
                cur_v = [a * (1 - phase) + b * phase for a, b in zip(raw_v, norm_v)]

                # Draw zero axis
                ax.plot([0.55, 5.80], [2.75, 2.75], color=INK, lw=1.2, ls="--")
                ax.text(0.45, 2.75, "0", ha="right", va="center", fontsize=8.0, color=MUTED)
                bx_list = [1.05, 2.30, 3.55, 4.80]
                for i, val in enumerate(cur_v):
                    h = val * 0.45
                    by = 2.75 if h >= 0 else 2.75 + h
                    fc_b = SKY if val >= 0 else ROSE
                    _pbox(ax, bx_list[i], by, 0.72, abs(h), fc_b, lw=1.25, r=0.06)
                    lbl_y = (2.75 + h + 0.18) if h >= 0 else (2.75 + h - 0.20)
                    ax.text(bx_list[i] + 0.36, lbl_y, f"{val:+.2f}", ha="center", va="center", fontsize=8.6, fontweight="bold", color=INK)
                    ax.text(bx_list[i] + 0.36, 0.92, f"dim {i}", ha="center", va="center", fontsize=7.8, color=MUTED)

                cur_rms = math.sqrt(sum(v * v for v in cur_v) / 4.0)
                _pbox(ax, 1.25, 0.38, 3.84, 0.40, LEMON, lw=1.1, r=0.10)
                ax.text(3.17, 0.58, f"Vector RMS size:  {rms:.2f}  →  {cur_rms:.2f}  (target = 1.00)", ha="center", va="center", fontsize=8.5, fontweight="bold", color=INK)

            elif s_idx == 1:
                # STEP 2: Q, K, V Matching Diagram
                ax.text(3.17, 5.04, "Step 2 · Query (Q) Searches Keys (K), Copies Values (V)", ha="center", va="center", fontsize=9.4, fontweight="bold", color=INK)
                # Source word on left: "make" -> Q
                _pbox(ax, 0.42, 2.35, 1.30, 0.90, PEACH, lw=1.5, r=0.12)
                ax.text(1.07, 2.95, 'Token: "make"', ha="center", va="center", fontsize=8.2, fontweight="bold", color=INK)
                ax.text(1.07, 2.60, "Query (Q)\n'What do I make?'", ha="center", va="center", fontsize=7.2, color=INK)

                # Three candidate earlier words on right: K + V
                cands = [
                    ('"Plants"',   "K: living thing", "V: biology clue",  0.15, 3.95),
                    ('"sunlight"', "K: solar energy", "V: photo→food!",   0.33, 2.35),
                    ('"to"',       "K: grammar word", "V: verb link",     0.26, 0.75),
                ]
                for nm, ktxt, vtxt, score, cy in cands:
                    is_best = (nm == '"sunlight"')
                    _pbox(ax, 2.70, cy, 1.55, 0.92, LEMON if is_best else GRAY, lw=1.6 if is_best else 1.1, r=0.10)
                    ax.text(3.475, cy + 0.68, nm, ha="center", va="center", fontsize=8.3, fontweight="bold", color=INK)
                    ax.text(3.475, cy + 0.30, f"Key (K)\n{ktxt}", ha="center", va="center", fontsize=7.1, color=MUTED)

                    # Animated Q -> K matching arrow
                    _arrow(ax, 1.74, 2.80, 2.68, cy + 0.46, color=BLUE_INK if is_best else INK, lw=1.1 + 3.2 * score * (0.4 + 0.6 * phase))
                    if phase >= 0.35:
                        sc_pct = score * 100 * min(1.0, (phase - 0.2) / 0.6)
                        ax.text(2.22, (2.80 + cy + 0.46) / 2 + 0.14, f"{sc_pct:.0f}%", ha="center", va="center",
                                fontsize=7.8, fontweight="bold", color=BLUE_INK if is_best else INK)

                    # Value box
                    _pbox(ax, 4.55, cy, 1.42, 0.92, MINT if (is_best and phase > 0.6) else WHITE, lw=1.4 if is_best else 1.0, r=0.10)
                    ax.text(5.26, cy + 0.46, f"Value (V)\n{vtxt}", ha="center", va="center", fontsize=7.3, fontweight="bold" if is_best else "normal", color=INK)
                    _arrow(ax, 4.26, cy + 0.46, 4.53, cy + 0.46, color=GREEN_INK if is_best else INK, lw=1.2)

            elif s_idx == 2:
                # STEP 3: RoPE 2D Rotation Diagram
                ax.text(3.17, 5.04, "Step 3 · RoPE Rotates Pairs of Numbers by Position", ha="center", va="center", fontsize=9.4, fontweight="bold", color=INK, zorder=5)
                cx, cy, rad = 3.17, 2.68, 1.50
                ax.add_patch(Circle((cx, cy), rad, facecolor=GRAY, edgecolor=INK, lw=1.25, ls="--", zorder=2))
                ax.plot([cx - rad - 0.18, cx + rad + 0.18], [cy, cy], color=BORDER_SOFT, lw=1.0, zorder=2)
                ax.plot([cx, cx], [cy - rad - 0.18, cy + rad + 0.18], color=BORDER_SOFT, lw=1.0, zorder=2)

                # Animate rotating angle for pos 4 ("sunlight") and pos 6 ("make")
                ang4 = math.radians(24 + 34 * phase)
                ang6 = ang4 + math.radians(48)  # relative distance (6 - 4 = 2 steps) stays CONSTANT!
                x4, y4 = cx + rad * 0.90 * math.cos(ang4), cy + rad * 0.90 * math.sin(ang4)
                x6, y6 = cx + rad * 0.90 * math.cos(ang6), cy + rad * 0.90 * math.sin(ang6)

                _arrow(ax, cx, cy, x4, y4, color=GREEN_INK, lw=2.4, z=4)
                _arrow(ax, cx, cy, x6, y6, color=BLUE_INK, lw=2.4, z=4)

                # Arc showing constant relative angle Δθ
                arc_t = np.linspace(ang4, ang6, 30)
                ax.plot(cx + 0.62 * np.cos(arc_t), cy + 0.62 * np.sin(arc_t), color=RED_INK, lw=2.0, zorder=5)
                mid_a = 0.5 * (ang4 + ang6)
                ax.text(cx + 0.96 * math.cos(mid_a), cy + 0.96 * math.sin(mid_a), "Δθ = dist 2", ha="center", va="center", fontsize=8.2, fontweight="bold", color=RED_INK, zorder=6)

                _pbox(ax, x4 + 0.10, y4 - 0.16, 1.44, 0.38, MINT, ec=GREEN_INK, lw=1.1, r=0.08, z=6)
                ax.text(x4 + 0.82, y4 + 0.03, 'pos 4: "sunlight"', ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK, zorder=7)
                _pbox(ax, x6 - 1.38, y6 + 0.04, 1.30, 0.38, SKY, ec=BLUE_INK, lw=1.1, r=0.08, z=6)
                ax.text(x6 - 0.73, y6 + 0.23, 'pos 6: "make"', ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK, zorder=7)

                _pbox(ax, 0.68, 0.38, 4.98, 0.44, LAVENDER, lw=1.1, r=0.10, z=3)
                ax.text(3.17, 0.60, "Both arrows rotate with position, but the gap Δθ = (6 − 4) stays exact!", ha="center", va="center", fontsize=8.0, fontweight="bold", color=INK, zorder=4)

            elif s_idx == 3:
                # STEP 4: Real 7x7 Causal Mask + Softmax Matrix (Stage 2B Layer 2)
                ax.text(3.17, 5.04, "Step 4 · Causal Mask (-∞) + Softmax (Real Layer 2 Weights)", ha="center", va="center", fontsize=9.1, fontweight="bold", color=INK, zorder=5)
                ox, oy, cell = 1.42, 0.90, 0.50
                for r in range(7):
                    ax.text(ox - 0.12, oy + (6 - r) * cell + cell / 2, toks[r], ha="right", va="center", fontsize=7.8, fontweight="bold" if r == 6 else "normal", color=INK, zorder=4)
                    ax.text(ox + r * cell + cell / 2, oy + 7 * cell + 0.12, toks[r], ha="center", va="bottom", fontsize=7.5, rotation=24, fontweight="bold" if r == 4 else "normal", color=INK, zorder=4)
                    for c in range(7):
                        rx, ry = ox + c * cell, oy + (6 - r) * cell
                        if c > r:
                            ax.add_patch(plt.Rectangle((rx, ry), cell, cell, facecolor=GRAY, edgecolor=BORDER_SOFT, lw=0.8, zorder=3))
                            if phase >= 0.33:
                                ax.text(rx + cell / 2, ry + cell / 2, "-∞", ha="center", va="center", fontsize=7.6, color=RED_INK, fontweight="bold", zorder=4)
                        else:
                            val = float(l2_mat[r, c])
                            t_c = min(1.0, val * (0.4 + 0.6 * phase) * 1.45)
                            fc_c = (1.0 - 0.72 * t_c, 1.0 - 0.35 * t_c, 1.0 - 0.05 * t_c)
                            ax.add_patch(plt.Rectangle((rx, ry), cell, cell, facecolor=fc_c, edgecolor=INK, lw=0.8, zorder=3))
                            if val >= 0.12:
                                ax.text(rx + cell / 2, ry + cell / 2, f"{val*100:.0f}", ha="center", va="center", fontsize=7.2, fontweight="bold", color=INK, zorder=4)
                ax.add_patch(plt.Rectangle((ox, oy), 7 * cell, cell, facecolor="none", edgecolor=BLUE_INK, lw=2.2, zorder=5))
                _pbox(ax, 0.45, 0.32, 5.44, 0.40, ROSE, lw=1.0, r=0.08, z=3)
                ax.text(3.17, 0.52, "Upper-right = -∞ (0% weight, no peeking ahead!)   |   Bottom row ('make') sums to 100%.", ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK, zorder=4)

            elif s_idx == 4:
                # STEP 5: Residual Highway Add (x + ΔAttn)
                ax.text(3.17, 5.04, "Step 5 · Residual Add Keeps the Original Signal Intact", ha="center", va="center", fontsize=9.3, fontweight="bold", color=INK, zorder=5)
                _pbox(ax, 0.42, 2.35, 1.15, 0.72, ROSE, lw=1.4, r=0.10, z=3)
                ax.text(0.995, 2.71, "Original\nvector x", ha="center", va="center", fontsize=8.0, fontweight="bold", color=INK, zorder=4)

                # Top straight skip highway: Original x -> Skip box -> cleanly into top of '+' circle!
                _pbox(ax, 2.08, 3.68, 1.98, 0.46, MINT, ec=GREEN_INK, lw=1.3, r=0.10, z=3)
                ax.text(3.07, 3.91, "Direct Skip Highway (x)", ha="center", va="center", fontsize=7.9, fontweight="bold", color=GREEN_INK, zorder=4)
                _arrow(ax, 1.58, 2.95, 2.06, 3.91, color=GREEN_INK, lw=2.1, rad=-0.20, z=4)
                _arrow(ax, 4.07, 3.91, 4.58, 3.04, color=GREEN_INK, lw=2.1, rad=-0.22, z=4)

                # Bottom branch through Attention -> cleanly into bottom of '+' circle!
                _arrow(ax, 1.58, 2.52, 2.28, 1.65, color=INK, lw=1.5, rad=0.15, z=4)
                _pbox(ax, 2.30, 1.25, 1.65, 0.80, PEACH, lw=1.4, r=0.10, z=3)
                ax.text(3.125, 1.65, "Attention Output\n+ ΔAttn (new clue)", ha="center", va="center", fontsize=7.8, fontweight="bold", color=INK, zorder=4)
                _arrow(ax, 3.96, 1.65, 4.54, 2.40, color=INK, lw=1.5, rad=0.18, z=4)

                # Plus circle merging both
                pulse = 0.28 + 0.04 * math.sin(phase * math.pi)
                ax.add_patch(Circle((4.58, 2.71), pulse, facecolor=LEMON, edgecolor=INK, lw=1.8, zorder=5))
                ax.text(4.58, 2.71, "+", ha="center", va="center", fontsize=15, fontweight="bold", color=INK, zorder=6)

                _arrow(ax, 4.88, 2.71, 5.08, 2.71, color=INK, lw=1.8, z=4)
                _pbox(ax, 5.10, 2.30, 0.94, 0.82, SKY, lw=1.5, r=0.10, z=3)
                ax.text(5.57, 2.71, "Updated\nx + Δ", ha="center", va="center", fontsize=8.0, fontweight="bold", color=INK, zorder=4)

                _pbox(ax, 0.55, 0.42, 5.24, 0.44, GRAY, lw=1.0, r=0.10, z=3)
                ax.text(3.17, 0.64, "Nothing is overwritten: Attention simply ADDS 'sunlight' context onto 'make'.", ha="center", va="center", fontsize=8.0, fontweight="bold", color=INK, zorder=4)

            else:
                # STEP 6: SwiGLU MLP Two-Branch Gate Diagram
                ax.text(3.17, 5.04, "Step 6 · SwiGLU MLP Filters Features With a Smooth Gate", ha="center", va="center", fontsize=9.1, fontweight="bold", color=INK, zorder=5)
                _pbox(ax, 0.32, 2.35, 0.82, 0.72, GRAY, lw=1.3, r=0.10, z=3)
                ax.text(0.73, 2.71, "x\n(384)", ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK, zorder=4)

                # Top lane: W_gate -> SiLU dimmer switch
                _arrow(ax, 1.15, 2.86, 1.56, 3.62, lw=1.3, z=4)
                _pbox(ax, 1.58, 3.30, 1.18, 0.70, PEACH, lw=1.3, r=0.10, z=3)
                ax.text(2.17, 3.65, "W_gate\n(→ 1,536)", ha="center", va="center", fontsize=7.8, fontweight="bold", color=INK, zorder=4)
                _arrow(ax, 2.77, 3.65, 3.06, 3.65, lw=1.3, z=4)
                _pbox(ax, 3.08, 3.16, 1.24, 0.96, MINT, lw=1.4, r=0.10, z=3)
                ax.text(3.70, 3.92, "SiLU Switch", ha="center", va="center", fontsize=7.7, fontweight="bold", color=INK, zorder=4)
                # Visible green (open) vs gray (closed) bars rendered ABOVE the Mint box (zorder=5)!
                bars_g = [0.85, 0.08, 0.72, 0.07, 0.09, 0.92, 0.07, 0.08]
                for gi, gv in enumerate(bars_g):
                    gx = 3.19 + gi * 0.13
                    gh = gv * 0.44 * (0.35 + 0.65 * phase)
                    ax.add_patch(plt.Rectangle((gx, 3.24), 0.095, max(0.04, gh), facecolor=GREEN_INK if gv > 0.2 else BORDER_SOFT, edgecolor=INK, lw=0.6, zorder=5))

                # Bottom lane: W_up
                _arrow(ax, 1.15, 2.55, 1.56, 1.80, lw=1.3, z=4)
                _pbox(ax, 1.58, 1.45, 2.74, 0.70, SKY, lw=1.3, r=0.10, z=3)
                ax.text(2.95, 1.80, "W_up (1,536 candidate features)", ha="center", va="center", fontsize=7.8, fontweight="bold", color=INK, zorder=4)

                # Multiply circle (elementwise *)
                _arrow(ax, 4.33, 3.55, 4.66, 2.95, lw=1.3, z=4)
                _arrow(ax, 4.33, 1.88, 4.66, 2.48, lw=1.3, z=4)
                ax.add_patch(Circle((4.78, 2.71), 0.24, facecolor=LEMON, edgecolor=INK, lw=1.6, zorder=5))
                ax.text(4.78, 2.71, "×", ha="center", va="center", fontsize=14, fontweight="bold", color=INK, zorder=6)

                _arrow(ax, 5.03, 2.71, 5.20, 2.71, lw=1.4, z=4)
                _pbox(ax, 5.22, 2.28, 0.86, 0.86, LAVENDER, lw=1.4, r=0.10, z=3)
                ax.text(5.65, 2.71, "W_down\n(→ 384)", ha="center", va="center", fontsize=7.8, fontweight="bold", color=INK, zorder=4)

                _pbox(ax, 0.45, 0.40, 5.44, 0.44, GRAY, lw=1.0, r=0.10, z=3)
                ax.text(3.17, 0.62, "Measured across Layers 0–5: 34%–41% of gates open (> 0); ~60% stay closed near 0.", ha="center", va="center", fontsize=7.8, fontweight="bold", color=INK, zorder=4)

            # ---- RIGHT ACRONYM DECODER CARD (x = 6.42..10.48, y = 0.22..5.34) ----
            _pbox(ax, 6.42, 0.22, 4.06, 5.12, WHITE, lw=1.35, r=0.16)
            _pbox(ax, 6.60, 4.30, 3.70, 0.86, sd["color"], lw=1.35, r=0.12)
            ax.text(8.45, 4.86, f"Step {sd['num']} / 6 · {sd['acronym']}", ha="center", va="center", fontsize=10.0, fontweight="bold", color=INK)
            ax.text(8.45, 4.50, sd["full"], ha="center", va="center", fontsize=8.0, color=INK)

            ax.text(6.66, 3.96, "In Plain English:", ha="left", va="center", fontsize=8.4, fontweight="bold", color=INK)
            ax.text(6.66, 3.22, sd["plain"], ha="left", va="center", fontsize=8.1, color=INK, linespacing=1.42)

            ax.text(6.66, 2.24, "Why It Matters:", ha="left", va="center", fontsize=8.4, fontweight="bold", color=INK)
            ax.text(6.66, 1.58, sd["why"], ha="left", va="center", fontsize=8.0, color=MUTED, linespacing=1.40)

            _pbox(ax, 6.60, 0.40, 3.70, 0.68, GRAY, lw=1.0, r=0.10)
            ax.text(6.74, 0.90, "Exact line in src/model.py:", ha="left", va="center", fontsize=7.2, fontweight="bold", color=MUTED)
            ax.text(8.45, 0.59, sd["code"], ha="center", va="center", fontfamily="monospace", fontsize=7.2, fontweight="bold", color=BLUE_INK)

            fig.text(
                0.5, 0.028,
                "Figure 2c: Plain-English 6-step walkthrough of every operation and acronym inside one modern Transformer block.",
                ha="center", va="center", fontfamily="serif", fontsize=9.3, fontweight="bold", color=INK,
            )

            pil_frames.append(_fig_to_pil(fig, dpi=115))
            durations.append(2450 if sub == 3 else 170)

    out_path = FIG_DIR / "lesson1_attention_and_swiglu.gif"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=durations, loop=0, optimize=True)
    print(f"Rendered {out_path.name}: {len(pil_frames)} frames, {pil_frames[0].size}, {out_path.stat().st_size // 1024} KB", flush=True)
    return out_path


def main() -> None:
    xr = json.loads(XRAY_PATH.read_text(encoding="utf-8"))
    render_forward_pass_gif(xr)
    render_block_mechanics_gif(xr)


if __name__ == "__main__":
    main()
