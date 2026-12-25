"""Render Visual Plain-English Acronym Posters in Vaswani et al. (2017) Academic Paper Style.

Every acronym gets its own dedicated mini-diagram, real tiny numbers, and 1-line everyday analogy
so complete beginners understand every term visually at a glance (zero walls of text):

  1. `assets/figures/figure2d_acronyms_part1.png` (Lesson 1 · Part 1):
       Vector & Forward Pass · Residual Stream (x+Δ) · RMSNorm · Q/K/V · Dot Product & Heads · RoPE
  2. `assets/figures/figure2e_acronyms_part2.png` (Lesson 1 · Part 2):
       Causal Mask (-∞) · Logits → Softmax · MLP · SwiGLU & SiLU · Tied Head (Eᵀ) · Logit Lens
  3. `assets/figures/figure6_training_acronyms.png` (Lessons 2–4 · Training Terms):
       Cross-Entropy Loss · BPB & PPL · Gradient & AdamW · Forgetting · Replay + KL · SFT (-100 Mask)
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
REPO_DIR = SRC_DIR.parent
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


def _box(ax, x: float, y: float, w: float, h: float, fc: str, ec: str = INK, lw: float = 1.25, r: float = 0.16, z: int = 2) -> None:
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
    ))


def _arr(ax, x1: float, y1: float, x2: float, y2: float, col: str = INK, lw: float = 1.35, rad: float = 0.0, z: int = 4) -> None:
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=4.5,head_width=2.8",
        color=col, linewidth=lw, zorder=z,
    ))


def _setup_grid_fig(caption: str):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "figure.facecolor": WHITE,
    })
    fig = plt.figure(figsize=(11.6, 7.6), dpi=200, facecolor=WHITE)
    axes = []
    # 2 rows x 3 cols with clean generous margins
    xs = [0.025, 0.352, 0.679]
    ys = [0.515, 0.085]
    pw, ph = 0.302, 0.405
    for y in ys:
        for x in xs:
            ax = fig.add_axes([x, y, pw, ph])
            ax.set_xlim(0, 10)
            ax.set_ylim(0, 8.2)
            ax.axis("off")
            axes.append(ax)
    fig.text(0.5, 0.032, caption, ha="center", va="center", fontfamily="serif", fontsize=10.0, fontweight="bold", color=INK)
    return fig, axes


def _card_shell(ax, num: int, title: str, full_name: str, header_fc: str, analogy: str) -> None:
    # Outer white card
    _box(ax, 0.12, 0.12, 9.76, 7.96, WHITE, ec=INK, lw=1.45, r=0.30, z=1)
    # Pastel header strip
    _box(ax, 0.32, 6.52, 9.36, 1.36, header_fc, ec=INK, lw=1.2, r=0.22, z=2)
    ax.text(5.0, 7.45, f"{num}. {title}", ha="center", va="center", fontsize=9.8, fontweight="bold", color=INK, zorder=3)
    ax.text(5.0, 6.86, full_name, ha="center", va="center", fontsize=7.6, color=INK, zorder=3)
    # Bottom analogy pill
    _box(ax, 0.32, 0.30, 9.36, 1.18, GRAY, ec=BORDER_SOFT, lw=1.0, r=0.18, z=2)
    ax.text(5.0, 0.89, analogy, ha="center", va="center", fontsize=7.5, color=INK, linespacing=1.28, zorder=3)


# =============================================================================
# POSTER 1: Lesson 1 Part 1 Visual Acronym Guide (Figure 2d)
# =============================================================================

def render_acronyms_part1() -> Path:
    fig, axes = _setup_grid_fig(
        "Figure 2d: Visual plain-English guide to Lesson 1 terms (Part 1) — Vectors, Residual Stream, RMSNorm, Q/K/V, Dot Product & RoPE."
    )

    # --- 1. Vector & Forward Pass ---
    ax = axes[0]
    _card_shell(
        ax, 1, "Vector & Forward Pass", "Token List of Numbers Riding Up 6 Floors", ROSE,
        "Analogy: A character's stat sheet riding an elevator\nfrom Floor 0 to Floor 5 until the final guess comes out.",
    )
    _box(ax, 0.60, 2.00, 2.25, 1.15, ROSE, lw=1.2, r=0.16, z=3)
    ax.text(1.725, 2.75, '"make"', ha="center", va="center", fontsize=8.8, fontweight="bold", color=INK, zorder=4)
    ax.text(1.725, 2.30, "[0.4, -0.8, ...]\n(384 numbers)", ha="center", va="center", fontsize=6.8, color=MUTED, zorder=4)
    _arr(ax, 2.88, 2.58, 3.68, 2.58, lw=1.4)

    # Mini elevator stack
    for i, (lbl, fc) in enumerate([("Floor 0", GRAY), ("Floor 1..4", LAVENDER), ("Floor 5", SKY)]):
        fy = 1.95 + i * 1.32
        _box(ax, 3.72, fy, 2.55, 0.96, fc, lw=1.2, r=0.14, z=3)
        ax.text(4.995, fy + 0.48, lbl, ha="center", va="center", fontsize=8.0, fontweight="bold", color=INK, zorder=4)
        if i < 2:
            _arr(ax, 4.995, fy + 0.98, 4.995, fy + 1.30, lw=1.25)

    _arr(ax, 6.30, 5.05, 7.05, 5.05, col=GREEN_INK, lw=1.6)
    _box(ax, 7.10, 4.35, 2.35, 1.40, MINT, ec=GREEN_INK, lw=1.4, r=0.16, z=3)
    ax.text(8.275, 5.26, "Next Word", ha="center", va="center", fontsize=7.8, fontweight="bold", color=GREEN_INK, zorder=4)
    ax.text(8.275, 4.74, '"food" #1', ha="center", va="center", fontsize=9.2, fontweight="bold", color=INK, zorder=4)
    ax.text(8.275, 3.15, "One trip bottom→top\n= 1 Forward Pass\n(weights stay frozen)", ha="center", va="center", fontsize=7.0, color=MUTED, linespacing=1.25)

    # --- 2. Residual Stream (x = x + Δ) ---
    ax = axes[1]
    _card_shell(
        ax, 2, "Residual Stream (x + Δ)", "Skip-Connection Conveyor Belt", MINT,
        "Analogy: Sticking new notes onto a folder instead of\nthrowing the old folder in the trash.",
    )
    _box(ax, 0.55, 3.45, 1.85, 1.25, ROSE, lw=1.25, r=0.16, z=3)
    ax.text(1.475, 4.08, "Old x\n(folder)", ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK, zorder=4)

    # Straight green highway
    _box(ax, 2.75, 4.90, 3.80, 0.88, MINT, ec=GREEN_INK, lw=1.25, r=0.14, z=3)
    ax.text(4.65, 5.34, "Direct Highway (keeps x)", ha="center", va="center", fontsize=6.9, fontweight="bold", color=GREEN_INK, zorder=4)
    _arr(ax, 2.42, 4.42, 2.73, 5.30, col=GREEN_INK, lw=1.9, rad=-0.18)
    _arr(ax, 6.57, 5.30, 7.15, 4.50, col=GREEN_INK, lw=1.9, rad=-0.20)

    # Bottom detour adding +Δ
    _box(ax, 2.85, 2.02, 3.60, 1.18, PEACH, lw=1.2, r=0.14, z=3)
    ax.text(4.65, 2.61, "Attn or MLP\ncreates sticky note +Δ", ha="center", va="center", fontsize=6.9, fontweight="bold", color=INK, zorder=4)
    _arr(ax, 2.42, 3.72, 2.83, 2.61, lw=1.35, rad=0.18)
    _arr(ax, 6.47, 2.61, 7.12, 3.66, lw=1.35, rad=0.20)

    ax.add_patch(Circle((7.20, 4.08), 0.42, facecolor=LEMON, edgecolor=INK, lw=1.5, zorder=5))
    ax.text(7.20, 4.08, "+", ha="center", va="center", fontsize=14, fontweight="bold", color=INK, zorder=6)
    _arr(ax, 7.64, 4.08, 7.98, 4.08, lw=1.5)
    _box(ax, 8.02, 3.42, 1.50, 1.32, SKY, lw=1.3, r=0.16, z=3)
    ax.text(8.77, 4.08, "New\nx + Δ", ha="center", va="center", fontsize=8.0, fontweight="bold", color=INK, zorder=4)

    # --- 3. RMSNorm (Pre-Norm) ---
    ax = axes[2]
    _card_shell(
        ax, 3, "RMSNorm (Pre-Norm)", "Root Mean Square Normalization", LEMON,
        "Analogy: Auto-volume leveling on a microphone so\nnumbers stay calm and never blow out the speakers.",
    )
    # Left side: Wild spiky bars
    ax.text(2.45, 5.88, "Before (Wild)", ha="center", va="center", fontsize=8.0, fontweight="bold", color=RED_INK)
    ax.plot([0.75, 4.15], [3.55, 3.55], color=INK, lw=1.0, ls="--", zorder=2)
    for i, (v, bx) in enumerate([(1.95, 1.00), (-1.45, 2.05), (1.10, 3.10)]):
        by = 3.55 if v >= 0 else 3.55 + v
        _box(ax, bx, by, 0.68, abs(v), ROSE if v < 0 else PEACH, lw=1.1, r=0.06, z=3)
    ax.text(2.45, 1.75, "RMS = 2.34 (too big)", ha="center", va="center", fontsize=7.2, color=RED_INK, fontweight="bold")

    # Center arrow
    _arr(ax, 4.30, 3.75, 5.55, 3.75, col=BLUE_INK, lw=2.0)
    ax.text(4.92, 4.28, "÷ RMS", ha="center", va="center", fontsize=8.2, fontweight="bold", color=BLUE_INK)

    # Right side: Calm leveled bars
    ax.text(7.55, 5.88, "After (Calm)", ha="center", va="center", fontsize=8.0, fontweight="bold", color=GREEN_INK)
    ax.plot([5.85, 9.25], [3.55, 3.55], color=INK, lw=1.0, ls="--", zorder=2)
    for i, (v, bx) in enumerate([(0.88, 6.10), (-0.65, 7.15), (0.50, 8.20)]):
        by = 3.55 if v >= 0 else 3.55 + v
        _box(ax, bx, by, 0.68, abs(v), MINT if v >= 0 else SKY, lw=1.1, r=0.06, z=3)
    ax.text(7.55, 1.75, "RMS = 1.00 (steady!)", ha="center", va="center", fontsize=7.2, color=GREEN_INK, fontweight="bold")

    # --- 4. Q, K, V (Query, Key, Value) ---
    ax = axes[3]
    _card_shell(
        ax, 4, "Q, K, V (Attention)", "Query · Key · Value", PEACH,
        "Analogy: YouTube search — Q is what you type,\nK is the video title, and V is the actual video.",
    )
    _box(ax, 0.55, 3.25, 2.20, 1.65, PEACH, lw=1.35, r=0.16, z=3)
    ax.text(1.65, 4.46, "Query (Q)", ha="center", va="center", fontsize=8.4, fontweight="bold", color=INK, zorder=4)
    ax.text(1.65, 3.78, '"make" asks:\nWhat clue\ndo I need?', ha="center", va="center", fontsize=7.0, color=INK, zorder=4)

    _arr(ax, 2.78, 4.08, 3.72, 4.82, col=BLUE_INK, lw=1.9)
    _arr(ax, 2.78, 3.88, 3.72, 2.78, col=MUTED, lw=1.1)

    _box(ax, 3.62, 4.30, 2.72, 1.38, LEMON, ec=BLUE_INK, lw=1.4, r=0.14, z=3)
    ax.text(4.98, 5.28, "Key (K) · MATCH!", ha="center", va="center", fontsize=6.9, fontweight="bold", color=BLUE_INK, zorder=4)
    ax.text(4.98, 4.68, '"sunlight"\n(solar energy)', ha="center", va="center", fontsize=6.9, color=INK, zorder=4)

    _box(ax, 3.62, 2.02, 2.72, 1.32, GRAY, lw=1.0, r=0.14, z=3)
    ax.text(4.98, 2.94, "Key (K) · weak", ha="center", va="center", fontsize=7.0, color=MUTED, zorder=4)
    ax.text(4.98, 2.38, '"use"\n(generic verb)', ha="center", va="center", fontsize=6.8, color=MUTED, zorder=4)

    _arr(ax, 6.36, 4.98, 6.96, 4.98, col=GREEN_INK, lw=1.8)
    _box(ax, 7.02, 4.18, 2.45, 1.62, MINT, ec=GREEN_INK, lw=1.4, r=0.16, z=3)
    ax.text(8.245, 5.36, "Value (V)", ha="center", va="center", fontsize=8.4, fontweight="bold", color=GREEN_INK, zorder=4)
    ax.text(8.245, 4.66, "Passes message:\n'plants make\nfood!'", ha="center", va="center", fontsize=7.0, color=INK, zorder=4)
    ax.text(8.245, 2.68, "Stronger Q·K match\n= more of V copied!", ha="center", va="center", fontsize=7.1, fontweight="bold", color=INK)

    # --- 5. Dot Product & Multi-Head (6 Heads) ---
    ax = axes[4]
    _card_shell(
        ax, 5, "Dot Product & 6 Heads", "Multiply + Add Match Score × 6 Parallel Teams", SKY,
        "Analogy: 6 detectives reading the same sentence at once,\neach checking a different clue (grammar, topic, distance).",
    )
    # Top mini equation box
    _box(ax, 0.48, 4.42, 9.04, 1.76, WHITE, ec=INK, lw=1.2, r=0.16, z=3)
    ax.text(5.0, 5.80, "Dot Product (Q · K) = multiply pairs, then add up:", ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK, zorder=4)
    ax.text(5.0, 5.20, "[2, 1] · [3, 2]  =  (2×3) + (1×2)  =  +8", ha="center", va="center", fontfamily="monospace", fontsize=7.4, fontweight="bold", color=BLUE_INK, zorder=4)
    ax.text(5.0, 4.68, "Higher score = stronger match!", ha="center", va="center", fontsize=7.1, color=GREEN_INK, fontweight="bold", zorder=4)

    # Bottom 6 parallel head badges
    ax.text(5.0, 3.98, "384 numbers split into 6 parallel Heads (64 numbers each):", ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK)
    head_cols = [ROSE, PEACH, LEMON, MINT, SKY, LAVENDER]
    head_jobs = ["H0\nLocal", "H1\nVerb", "H2\nTopic", "H3\nSun!", "H4\nPair", "H5\nEnd"]
    for hi in range(6):
        hx = 0.58 + hi * 1.50
        _box(ax, hx, 2.02, 1.32, 1.48, head_cols[hi], lw=1.15, r=0.14, z=3)
        ax.text(hx + 0.66, 2.76, head_jobs[hi], ha="center", va="center", fontsize=7.4, fontweight="bold", color=INK, zorder=4)

    # --- 6. RoPE (Rotary Position Embeddings) ---
    ax = axes[5]
    _card_shell(
        ax, 6, "RoPE (Position Clocks)", "Rotary Position Embeddings", LAVENDER,
        "Analogy: Two hands on a clock — even if both spin ahead\nby 5 words, the gap between them stays exact!",
    )
    cx, cy, rad = 3.15, 3.95, 1.85
    ax.add_patch(Circle((cx, cy), rad, facecolor=GRAY, edgecolor=INK, lw=1.2, ls="--", zorder=2))
    a1, a2 = math.radians(24), math.radians(78)
    _arr(ax, cx, cy, cx + 1.68 * math.cos(a1), cy + 1.68 * math.sin(a1), col=GREEN_INK, lw=2.3, z=4)
    _arr(ax, cx, cy, cx + 1.68 * math.cos(a2), cy + 1.68 * math.sin(a2), col=BLUE_INK, lw=2.3, z=4)
    tt = np.linspace(a1, a2, 25)
    ax.plot(cx + 0.85 * np.cos(tt), cy + 0.85 * np.sin(tt), color=RED_INK, lw=2.0, zorder=5)
    ax.text(cx + 1.25 * math.cos(0.5 * (a1 + a2)), cy + 1.25 * math.sin(0.5 * (a1 + a2)), "Δθ", ha="center", va="center", fontsize=9.0, fontweight="bold", color=RED_INK, zorder=6)

    _box(ax, 5.55, 4.78, 3.85, 1.10, SKY, ec=BLUE_INK, lw=1.15, r=0.14, z=3)
    ax.text(7.475, 5.33, 'pos 6 ("make")\nrotated by 6 × θ', ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK, zorder=4)
    _box(ax, 5.55, 3.30, 3.85, 1.10, MINT, ec=GREEN_INK, lw=1.15, r=0.14, z=3)
    ax.text(7.475, 3.85, 'pos 4 ("sunlight")\nrotated by 4 × θ', ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK, zorder=4)
    _box(ax, 5.55, 1.90, 3.85, 1.02, LAVENDER, lw=1.1, r=0.14, z=3)
    ax.text(7.475, 2.41, "Gap = 6 − 4 = 2 words", ha="center", va="center", fontsize=7.9, fontweight="bold", color=RED_INK, zorder=4)

    out_path = FIG_DIR / "figure2d_acronyms_part1.png"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=WHITE)
    plt.close(fig)
    print(f"Rendered {out_path.name} ({out_path.stat().st_size // 1024} KB)", flush=True)
    return out_path


# =============================================================================
# POSTER 2: Lesson 1 Part 2 Visual Acronym Guide (Figure 2e)
# =============================================================================

def render_acronyms_part2() -> Path:
    fig, axes = _setup_grid_fig(
        "Figure 2e: Visual plain-English guide to Lesson 1 terms (Part 2) — Causal Mask, Softmax, MLP, SwiGLU, Tied Head & Logit Lens."
    )

    # --- 7. Causal Mask (-inf) ---
    ax = axes[0]
    _card_shell(
        ax, 7, "Causal Mask (−∞)", "Block All Future Words (No Cheating!)", ROSE,
        "Analogy: Reading a mystery book with a sheet of paper\ncovering every page to the right so you can't peek ahead.",
    )
    words = ["Plants", "use", "sun", "make"]
    ox, oy, c = 2.65, 2.00, 0.94
    for r in range(4):
        ax.text(ox - 0.18, oy + (3 - r) * c + c / 2, words[r], ha="right", va="center", fontsize=7.6, fontweight="bold", color=INK)
        ax.text(ox + r * c + c / 2, oy + 4 * c + 0.22, words[r], ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=INK)
        for col in range(4):
            rx, ry = ox + col * c, oy + (3 - r) * c
            if col > r:
                ax.add_patch(plt.Rectangle((rx, ry), c, c, facecolor=GRAY, edgecolor=BORDER_SOFT, lw=1.0, zorder=3))
                ax.text(rx + c / 2, ry + c / 2, "−∞", ha="center", va="center", fontsize=8.8, fontweight="bold", color=RED_INK, zorder=4)
            else:
                ax.add_patch(plt.Rectangle((rx, ry), c, c, facecolor=SKY, edgecolor=INK, lw=1.0, zorder=3))
                ax.text(rx + c / 2, ry + c / 2, "OK", ha="center", va="center", fontsize=7.6, fontweight="bold", color=BLUE_INK, zorder=4)
    ax.text(8.10, 4.75, "Future\n= −∞\n→ 0%", ha="center", va="center", fontsize=7.6, fontweight="bold", color=RED_INK)
    ax.text(8.10, 2.75, "Past\n= visible", ha="center", va="center", fontsize=7.6, fontweight="bold", color=BLUE_INK)

    # --- 8. Logits -> Softmax (%) ---
    ax = axes[1]
    _card_shell(
        ax, 8, "Logits → Softmax", "Raw Scores Turned Into Clean % Probabilities", MINT,
        "Analogy: Converting messy judge scores (+2.1, +1.9, −4.0)\ninto clean winning chances that add up to 100%.",
    )
    # Left column: raw logits
    ax.text(2.15, 5.95, "Raw Logits", ha="center", va="center", fontsize=8.0, fontweight="bold", color=INK)
    left_rows = [('"food":  +2.1', PEACH), ('"the":   +1.9', PEACH), ('"car":   -4.0', ROSE)]
    for i, (txt, fc) in enumerate(left_rows):
        ry = 4.65 - i * 1.25
        _box(ax, 0.55, ry, 3.15, 0.88, fc, lw=1.1, r=0.14, z=3)
        ax.text(2.125, ry + 0.44, txt, ha="center", va="center", fontfamily="monospace", fontsize=7.8, fontweight="bold", color=INK, zorder=4)

    # Softmax funnel arrow
    _arr(ax, 3.80, 3.85, 5.88, 3.85, col=GREEN_INK, lw=2.2)
    _box(ax, 4.08, 4.18, 1.56, 0.64, MINT, ec=GREEN_INK, lw=1.2, r=0.12, z=4)
    ax.text(4.86, 4.50, "Softmax", ha="center", va="center", fontsize=7.8, fontweight="bold", color=GREEN_INK, zorder=5)

    # Right column: clean %
    ax.text(7.75, 5.95, "Probabilities", ha="center", va="center", fontsize=8.0, fontweight="bold", color=GREEN_INK)
    right_rows = [('"food":  55%', MINT), ('"the":   45%', SKY), ('"car":  0.1%', GRAY)]
    for i, (txt, fc) in enumerate(right_rows):
        ry = 4.65 - i * 1.25
        _box(ax, 6.00, ry, 3.45, 0.88, fc, lw=1.15 if i == 0 else 1.0, r=0.14, z=3)
        ax.text(7.725, ry + 0.44, txt, ha="center", va="center", fontfamily="monospace", fontsize=7.8, fontweight="bold", color=INK, zorder=4)
    ax.text(7.725, 1.78, "Always adds up to 100%", ha="center", va="center", fontsize=7.3, fontweight="bold", color=GREEN_INK)

    # --- 9. MLP (Multi-Layer Perceptron / Feed-Forward) ---
    ax = axes[2]
    _card_shell(
        ax, 9, "MLP (Feed-Forward)", "Multi-Layer Perceptron (Per-Word Thinking)", SKY,
        "Analogy: After group discussion (Attention), each word sits\nat its own private desk to check its memorized notes.",
    )
    _box(ax, 0.65, 3.15, 1.80, 1.75, GRAY, lw=1.25, r=0.16, z=3)
    ax.text(1.55, 4.02, "Input\n384\nnums", ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK, zorder=4)
    _arr(ax, 2.48, 4.02, 3.32, 4.02, lw=1.6)
    ax.text(2.90, 4.55, "×4", ha="center", va="center", fontsize=8.4, fontweight="bold", color=BLUE_INK)

    _box(ax, 3.38, 1.92, 3.20, 4.18, SKY, ec=BLUE_INK, lw=1.45, r=0.20, z=3)
    ax.text(4.98, 4.75, "Wide Hidden\nWorkspace", ha="center", va="center", fontsize=8.6, fontweight="bold", color=INK, zorder=4)
    ax.text(4.98, 3.40, "1,536 neurons\n(pattern & fact\nlookup tables)", ha="center", va="center", fontsize=7.5, color=INK, zorder=4)

    _arr(ax, 6.62, 4.02, 7.45, 4.02, lw=1.6)
    ax.text(7.04, 4.55, "÷4", ha="center", va="center", fontsize=8.4, fontweight="bold", color=BLUE_INK)
    _box(ax, 7.50, 3.15, 1.85, 1.75, LAVENDER, lw=1.25, r=0.16, z=3)
    ax.text(8.425, 4.02, "Output\n384\nnums", ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK, zorder=4)

    # --- 10. SwiGLU & SiLU Gate ---
    ax = axes[3]
    _card_shell(
        ax, 10, "SwiGLU & SiLU Gate", "Swish-Gated Linear Unit (Smart Dimmer Switch)", PEACH,
        "Analogy: A smart dimmer switch — negative signals get\nturned OFF (~60%) while useful facts shine through (~40%).",
    )
    # Mini SiLU curve on left
    ax.plot([0.75, 4.15], [3.25, 3.25], color=BORDER_SOFT, lw=1.0, zorder=2)
    ax.plot([2.45, 2.45], [2.10, 5.80], color=BORDER_SOFT, lw=1.0, zorder=2)
    xs = np.linspace(-3.0, 3.0, 60)
    ys = xs / (1.0 + np.exp(-xs))
    px = 2.45 + xs * 0.48
    py = 3.25 + ys * 0.72
    ax.plot(px, py, color=BLUE_INK, lw=2.5, zorder=4)
    ax.text(1.48, 4.10, "Negative\n→ ~0 (OFF)", ha="center", va="center", fontsize=6.9, fontweight="bold", color=RED_INK)
    ax.text(3.25, 5.65, "Positive → ON!", ha="center", va="center", fontsize=6.9, fontweight="bold", color=GREEN_INK)
    ax.text(2.45, 1.80, "SiLU dimmer curve", ha="center", va="center", fontsize=7.2, fontweight="bold", color=INK)

    # Right side: Gate x Up
    _box(ax, 4.82, 4.42, 4.65, 1.38, MINT, lw=1.2, r=0.14, z=3)
    ax.text(7.145, 5.34, "SiLU(W_gate)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=GREEN_INK, zorder=4)
    ax.text(7.145, 4.78, "40% ON / 60% OFF", ha="center", va="center", fontsize=7.2, fontweight="bold", color=INK, zorder=4)
    ax.text(7.145, 3.92, "×  (elementwise filter)", ha="center", va="center", fontsize=7.2, fontweight="bold", color=INK)
    _box(ax, 4.82, 2.15, 4.65, 1.32, SKY, lw=1.2, r=0.14, z=3)
    ax.text(7.145, 3.04, "W_up", ha="center", va="center", fontsize=7.6, fontweight="bold", color=BLUE_INK, zorder=4)
    ax.text(7.145, 2.50, "1,536 candidate features", ha="center", va="center", fontsize=7.1, color=INK, zorder=4)

    # --- 11. Tied Output Head (E^T) ---
    ax = axes[4]
    _card_shell(
        ax, 11, "Tied Output Head (Eᵀ)", "Same Embedding Table Used Both Ways", LAVENDER,
        "Analogy: Using the same dictionary at the start (word→numbers)\nand in reverse at the end (numbers→best matching word).",
    )
    _box(ax, 0.60, 2.48, 2.45, 1.45, ROSE, lw=1.25, r=0.16, z=3)
    ax.text(1.825, 3.21, "Bottom\nID 770\n→ vector", ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK, zorder=4)

    _box(ax, 3.65, 3.05, 2.70, 2.25, LAVENDER, ec=BLUE_INK, lw=1.45, r=0.18, z=3)
    ax.text(5.00, 4.52, "ONE Table E", ha="center", va="center", fontsize=8.6, fontweight="bold", color=BLUE_INK, zorder=4)
    ax.text(5.00, 3.70, "4,096 words\n× 384 dims\n(reused!)", ha="center", va="center", fontsize=7.3, color=INK, zorder=4)

    _box(ax, 6.90, 4.45, 2.55, 1.45, MINT, ec=GREEN_INK, lw=1.25, r=0.16, z=3)
    ax.text(8.175, 5.18, "Top (Eᵀ)\nvector →\n4,096 scores", ha="center", va="center", fontsize=7.6, fontweight="bold", color=GREEN_INK, zorder=4)

    _arr(ax, 3.08, 3.42, 3.62, 3.85, lw=1.5)
    _arr(ax, 6.38, 4.62, 6.88, 5.05, col=GREEN_INK, lw=1.6)
    ax.text(5.00, 1.92, "Saves 1.57M duplicate parameters!", ha="center", va="center", fontsize=7.3, fontweight="bold", color=MUTED)

    # --- 12. Logit Lens ---
    ax = axes[5]
    _card_shell(
        ax, 12, "Logit Lens", "Early-Exit Microscope Inside Every Floor", LEMON,
        "Analogy: Opening the oven door every 10 minutes to peek\nat how the cake is baking before it finishes.",
    )
    lens_rows = [
        ("Layer 5 (done)",  '"food"  12.1%',  MINT,   4.95),
        ("Layer 2 (mid)",   '"a"     33.1%',  LEMON,  3.52),
        ("Layer 0 (early)", '"sure"  26.5%',  PEACH,  2.08),
    ]
    for l_lbl, g_lbl, fc, ry in lens_rows:
        _box(ax, 0.65, ry, 3.25, 0.96, GRAY, lw=1.1, r=0.14, z=3)
        ax.text(2.275, ry + 0.48, l_lbl, ha="center", va="center", fontsize=7.8, fontweight="bold", color=INK, zorder=4)
        _arr(ax, 3.95, ry + 0.48, 5.10, ry + 0.48, col=BLUE_INK, lw=1.5)
        ax.text(4.52, ry + 0.76, "Eᵀ", ha="center", va="center", fontsize=7.4, fontweight="bold", color=BLUE_INK)
        _box(ax, 5.16, ry, 4.20, 0.96, fc, lw=1.25, r=0.14, z=3)
        ax.text(7.26, ry + 0.48, g_lbl, ha="center", va="center", fontfamily="monospace", fontsize=8.0, fontweight="bold", color=INK, zorder=4)

    out_path = FIG_DIR / "figure2e_acronyms_part2.png"
    fig.savefig(out_path, dpi=200, facecolor=WHITE)
    plt.close(fig)
    print(f"Rendered {out_path.name} ({out_path.stat().st_size // 1024} KB)", flush=True)
    return out_path


# =============================================================================
# POSTER 3: Lessons 2-4 Training & Post-Training Visual Acronym Guide (Figure 6)
# =============================================================================

def render_training_acronyms() -> Path:
    fig, axes = _setup_grid_fig(
        "Figure 6: Visual plain-English guide to training acronyms (Lessons 2–4) — Cross-Entropy, BPB/PPL, Gradients, Forgetting, KL & SFT Mask."
    )

    # --- 1. Cross-Entropy Loss ---
    ax = axes[0]
    _card_shell(
        ax, 1, "Cross-Entropy Loss", "How Surprised Was the Model by the True Word?", ROSE,
        "Analogy: A penalty score — guess the right word at 90%\n→ tiny penalty (0.1); guess at 1% → huge penalty (4.6)!",
    )
    items = [("90% right", 0.11, MINT, 4.95), ("25% right", 1.39, LEMON, 3.55), ("1% right", 4.61, ROSE, 2.15)]
    for lbl, loss_v, fc, ry in items:
        ax.text(0.65, ry + 0.42, lbl, ha="left", va="center", fontsize=7.8, fontweight="bold", color=INK)
        bw = max(0.35, (loss_v / 5.0) * 5.2)
        _box(ax, 2.85, ry + 0.08, bw, 0.68, fc, lw=1.15, r=0.10, z=3)
        ax.text(2.85 + bw + 0.22, ry + 0.42, f"Loss = {loss_v:.2f}", ha="left", va="center", fontsize=7.6, fontweight="bold", color=INK)

    # --- 2. BPB & PPL (Perplexity) ---
    ax = axes[1]
    _card_shell(
        ax, 2, "BPB & PPL", "Bits-Per-Byte & Perplexity (Lower = Better)", SKY,
        "Analogy: PPL = how many equally likely words the model is\nguessing between (PPL 220 = clueless; PPL 7.3 = sharp!).",
    )
    _box(ax, 0.65, 4.10, 4.10, 1.85, ROSE, lw=1.2, r=0.16, z=3)
    ax.text(2.70, 5.38, "Step 0 (Random)", ha="center", va="center", fontsize=8.0, fontweight="bold", color=RED_INK, zorder=4)
    ax.text(2.70, 4.62, "BPB = 3.05\nPPL = 220.4", ha="center", va="center", fontfamily="monospace", fontsize=8.0, fontweight="bold", color=INK, zorder=4)

    _arr(ax, 4.82, 5.02, 5.36, 5.02, col=GREEN_INK, lw=2.0)

    _box(ax, 5.42, 4.10, 3.98, 1.85, MINT, ec=GREEN_INK, lw=1.35, r=0.16, z=3)
    ax.text(7.41, 5.38, "Stage 1 (Trained)", ha="center", va="center", fontsize=8.0, fontweight="bold", color=GREEN_INK, zorder=4)
    ax.text(7.41, 4.62, "BPB = 0.73\nPPL = 7.3", ha="center", va="center", fontfamily="monospace", fontsize=8.0, fontweight="bold", color=INK, zorder=4)

    _box(ax, 0.65, 2.02, 8.75, 1.50, WHITE, ec=BORDER_SOFT, lw=1.0, r=0.14, z=3)
    ax.text(5.02, 2.77, "BPB measures compression per UTF-8 byte so different\ntokenizers can be compared fairly (lower = better).", ha="center", va="center", fontsize=7.5, color=MUTED, linespacing=1.3)

    # --- 3. Backprop, Gradient & AdamW ---
    ax = axes[2]
    _card_shell(
        ax, 3, "Gradient & AdamW", "Tiny Uphill/Downhill Nudges on Every Weight", LEMON,
        "Analogy: Rolling a marble downhill toward lower loss;\nLR (Learning Rate) controls how big each step is.",
    )
    xs = np.linspace(1.3, 8.7, 60)
    ys = 2.35 + 0.16 * (xs - 5.0) ** 2
    ax.plot(xs, ys, color=INK, lw=2.2, zorder=3)
    # Marble stepping downhill
    pts = [(2.0, 2.35 + 0.16 * (2.0 - 5.0) ** 2), (3.3, 2.35 + 0.16 * (3.3 - 5.0) ** 2), (4.6, 2.35 + 0.16 * (4.6 - 5.0) ** 2)]
    for i, (mx, my) in enumerate(pts):
        ax.add_patch(Circle((mx, my + 0.24), 0.24, facecolor=PEACH if i < 2 else MINT, edgecolor=INK, lw=1.3, zorder=5))
        if i < 2:
            _arr(ax, mx + 0.22, my + 0.16, pts[i + 1][0] - 0.18, pts[i + 1][1] + 0.30, col=BLUE_INK, lw=1.6, z=6)
    ax.text(5.0, 1.85, "Lowest Loss (Better Predictions)", ha="center", va="center", fontsize=7.4, fontweight="bold", color=GREEN_INK)
    _box(ax, 5.55, 4.82, 3.85, 1.25, WHITE, ec=BLUE_INK, lw=1.1, r=0.14, z=4)
    ax.text(7.475, 5.44, "AdamW = smart stepper\n(w ← w − LR · grad)", ha="center", va="center", fontsize=7.0, fontweight="bold", color=BLUE_INK, zorder=5)

    # --- 4. Catastrophic Forgetting ---
    ax = axes[3]
    _card_shell(
        ax, 4, "Catastrophic Forgetting", "Training on Topic B Alone Overwrites Topic A", ROSE,
        "Analogy: Cramming only physics all night on the same\nsmall whiteboard — you accidentally erase your English notes.",
    )
    _box(ax, 0.52, 4.30, 8.96, 1.56, ROSE, lw=1.25, r=0.14, z=3)
    ax.text(5.0, 5.42, "Stage 2A (100% STEM Only — No Replay):", ha="center", va="center", fontsize=7.7, fontweight="bold", color=RED_INK, zorder=4)
    ax.text(5.0, 4.74, "STEM improves  |  English PPL 13× worse (7.3 → 98.2)", ha="center", va="center", fontsize=7.0, fontweight="bold", color=INK, zorder=4)

    _box(ax, 0.52, 2.10, 8.96, 1.82, WHITE, ec=INK, lw=1.1, r=0.14, z=3)
    ax.text(5.0, 3.40, "Shared Layer Weights Overwritten (+38.4% L2 drift)", ha="center", va="center", fontsize=7.4, fontweight="bold", color=INK, zorder=4)
    ax.text(5.0, 2.64, "Because all tokens share the same weight matrices, big STEM\nupdates shift English weights unless English is protected.", ha="center", va="center", fontsize=7.0, color=MUTED, zorder=4)

    # --- 5. Replay + KL Anchor ---
    ax = axes[4]
    _card_shell(
        ax, 5, "Replay + KL Anchor", "Mix Old Data + Kullback-Leibler Penalty", MINT,
        "Analogy: Practicing 35% English alongside 65% STEM\nwith a bungee cord (KL) keeping old English answers close.",
    )
    _box(ax, 0.65, 4.55, 4.10, 1.25, SKY, lw=1.2, r=0.14, z=3)
    ax.text(2.70, 5.18, "65% New STEM\n+ 35% English Replay", ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK, zorder=4)

    _box(ax, 5.25, 4.55, 4.15, 1.25, LAVENDER, ec=BLUE_INK, lw=1.2, r=0.14, z=3)
    ax.text(7.325, 5.18, "KL Anchor (Bungee)\nStay close to Stage 1", ha="center", va="center", fontsize=7.6, fontweight="bold", color=BLUE_INK, zorder=4)

    _arr(ax, 2.70, 4.52, 4.45, 3.55, lw=1.5)
    _arr(ax, 7.325, 4.52, 5.55, 3.55, col=BLUE_INK, lw=1.5)

    _box(ax, 0.52, 1.98, 8.96, 1.54, MINT, ec=GREEN_INK, lw=1.35, r=0.16, z=3)
    ax.text(5.0, 3.02, "Stage 2B Result: Keeps BOTH Domains!", ha="center", va="center", fontsize=8.0, fontweight="bold", color=GREEN_INK, zorder=4)
    ax.text(5.0, 2.42, "English PPL stays 7.55  |  STEM BPB drops 2.90 → 1.49", ha="center", va="center", fontsize=7.1, fontweight="bold", color=INK, zorder=4)

    # --- 6. SFT & Completion-Only Mask (-100) ---
    ax = axes[5]
    _card_shell(
        ax, 6, "SFT & −100 Loss Mask", "Supervised Fine-Tuning (Grade Only the Answer!)", PEACH,
        "Analogy: A teacher only grades your written answer —\nnever the exam question printed at the top of the page.",
    )
    toks = [("Q:", GRAY, "-100"), ("What is", GRAY, "-100"), ("atom?", GRAY, "-100"), ("A:", GRAY, "-100"), ("Basic", MINT, "GRADE"), ("unit.", MINT, "GRADE"), ("<eos>", MINT, "STOP")]
    for i, (t, fc, tag) in enumerate(toks):
        tx = 0.45 + i * 1.32
        _box(ax, tx, 3.85, 1.18, 1.15, fc, ec=GREEN_INK if fc == MINT else BORDER_SOFT, lw=1.25 if fc == MINT else 1.0, r=0.12, z=3)
        ax.text(tx + 0.59, 4.42, t, ha="center", va="center", fontsize=7.2, fontweight="bold", color=INK, zorder=4)
        ax.text(tx + 0.59, 3.35, tag, ha="center", va="center", fontsize=6.8, fontweight="bold", color=GREEN_INK if fc == MINT else MUTED)

    _box(ax, 0.48, 2.05, 4.75, 0.85, GRAY, lw=1.0, r=0.12, z=3)
    ax.text(2.855, 2.48, "Prompt = −100 (0 gradient)", ha="center", va="center", fontsize=7.0, fontweight="bold", color=MUTED, zorder=4)
    _box(ax, 5.42, 2.05, 4.10, 0.85, MINT, ec=GREEN_INK, lw=1.2, r=0.12, z=3)
    ax.text(7.47, 2.48, "Answer + <eos> = trained!", ha="center", va="center", fontsize=7.0, fontweight="bold", color=GREEN_INK, zorder=4)

    out_path = FIG_DIR / "figure6_training_acronyms.png"
    fig.savefig(out_path, dpi=200, facecolor=WHITE)
    plt.close(fig)
    print(f"Rendered {out_path.name} ({out_path.stat().st_size // 1024} KB)", flush=True)
    return out_path


def render_all_acronym_posters() -> list[Path]:
    return [
        render_acronyms_part1(),
        render_acronyms_part2(),
        render_training_acronyms(),
    ]


if __name__ == "__main__":
    render_all_acronym_posters()
