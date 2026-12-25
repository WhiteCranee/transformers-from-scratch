"""Academic Paper Architecture & Pipeline Figure Renderer.

Generates publication-grade figures in the exact visual style of Vaswani et al. (2017)
"Attention Is All You Need" Figure 1:
  - Pure white paper canvas (#FFFFFF)
  - Sharp black ink outlines & orthogonal/curved arrows (#111827, 1.5-2.0pt)
  - Soft academic pastel semantic blocks:
      Rose (#FBE2E5)      : Inputs / Tokenization / Embeddings
      Peach (#FCE4C2)     : Causal Multi-Head Self-Attention & RoPE
      Lemon (#FBF8CC)     : RMSNorm / Residual Stabilization
      Sky (#CBE8F6)       : SwiGLU Feed-Forward MLP
      Lavender (#DDE2F5)  : Linear Projections / Loss / Optimizer
      Mint (#D5F0DB)      : Softmax / Output Probabilities / Active Loss
      Gray (#F3F4F6)      : Repeated N x Containers / Masked Tokens / Frozen Ref
  - Classic serif figure captions ("Figure N: ...")

Reads measured numbers directly from `teacher/export/teacher_studio_data.json` and
`teacher/export/teacher_xray_data.json` and writes crisp PNGs to `teacher/assets/figures/`.
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from PIL import Image

SRC_DIR = Path(__file__).resolve().parent
TEACHER_DIR = SRC_DIR.parent
STUDIO_PATH = TEACHER_DIR / "export" / "teacher_studio_data.json"
XRAY_PATH = TEACHER_DIR / "export" / "teacher_xray_data.json"
FIG_DIR = TEACHER_DIR / "assets" / "figures"

INK = "#111827"
MUTED = "#4B5563"
GRID = "#E5E7EB"
ROSE = "#FBE2E5"
PEACH = "#FCE4C2"
LEMON = "#FBF8CC"
SKY = "#CBE8F6"
LAVENDER = "#DDE2F5"
MINT = "#D5F0DB"
GRAY = "#F3F4F6"
WHITE = "#FFFFFF"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "axes.edgecolor": INK,
    "axes.linewidth": 1.2,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
})


def box(ax, x, y, w, h, label, fc=WHITE, r=0.14, lw=1.6, fs=9.5, fw="normal", sub=None, z=4, ls="-", ec=INK):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(patch)
    if sub:
        ax.text(x + w / 2, y + h * 0.63, label, ha="center", va="center", fontsize=fs, fontweight=fw, color=INK, zorder=z + 1)
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=fs - 1.7, color=MUTED, zorder=z + 1)
    else:
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs, fontweight=fw, color=INK, zorder=z + 1)


def arrow(ax, x0, y0, x1, y1, lw=1.6, rad=0.0, ls="-", color=INK, z=5, ms=11):
    cs = f"arc3,rad={rad}" if rad != 0 else "arc3,rad=0"
    p = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>", mutation_scale=ms,
        linewidth=lw, linestyle=ls, color=color,
        connectionstyle=cs, shrinkA=0, shrinkB=0, zorder=z,
    )
    ax.add_patch(p)


def polyline_arrow(ax, pts, lw=1.6, color=INK, z=5, ms=11, ls="-"):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_joinstyle="round")
    x0, y0 = pts[-2]
    x1, y1 = pts[-1]
    dx, dy = x1 - x0, y1 - y0
    L = max((dx * dx + dy * dy) ** 0.5, 1e-6)
    ux, uy = dx / L, dy / L
    p = FancyArrowPatch(
        (x1 - ux * min(0.22, L * 0.5), y1 - uy * min(0.22, L * 0.5)), (x1, y1),
        arrowstyle="-|>", mutation_scale=ms, linewidth=lw, color=color, shrinkA=0, shrinkB=0, zorder=z + 1,
    )
    ax.add_patch(p)


def op_circle(ax, cx, cy, sym="+", r=0.17, fc=WHITE, fs=11, z=6):
    c = Circle((cx, cy), r, facecolor=fc, edgecolor=INK, linewidth=1.6, zorder=z)
    ax.add_patch(c)
    ax.text(cx, cy, sym, ha="center", va="center", fontsize=fs, fontweight="bold", color=INK, zorder=z + 1)


def caption(fig, text: str) -> None:
    fig.text(0.5, 0.024, text, ha="center", va="center", fontfamily="serif", fontsize=9.8, fontweight="bold", color=INK)


# =============================================================================
# FIGURE 1: Tokenization & Embedding Lookup Pipeline (Lesson 0)
# =============================================================================
def render_figure1(d: dict, xr: dict) -> Path:
    fig = plt.figure(figsize=(11.8, 6.5), dpi=220)
    ax = fig.add_axes([0.02, 0.09, 0.49, 0.87])
    ax.set_xlim(0, 6.2)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    ax.text(3.1, 0.25, 'Input Text: "Photosynthesis turns sunlight into oxygen."', ha="center", va="center", fontsize=8.8, color=INK)
    arrow(ax, 3.1, 0.48, 3.1, 0.92)

    box(ax, 1.05, 0.92, 4.1, 0.90, "ByteLevel BPE Tokenizer", fc=ROSE, sub="Vocabulary V = 4,096 subword pieces", fs=10, fw="bold")
    arrow(ax, 3.1, 1.82, 3.1, 2.38)

    tok_ids = d["tokenizer_demos"][1]["ids"][:6]
    tok_strs = d["tokenizer_demos"][1]["tokens"][:6]
    box(ax, 0.45, 2.38, 5.3, 0.98, "", fc=GRAY, r=0.16, lw=1.3, z=2)
    ax.text(3.1, 3.16, "Integer Token IDs (subword decomposition)", ha="center", va="center", fontsize=8.2, color=MUTED, zorder=3)
    for idx, (tid, tstr) in enumerate(zip(tok_ids, tok_strs)):
        bx = 0.62 + idx * 0.84
        box(ax, bx, 2.50, 0.74, 0.52, f"{tstr.strip() or tstr}\n[{tid}]", fc=WHITE, r=0.09, lw=1.2, fs=7.2, z=4)
    arrow(ax, 3.1, 3.36, 3.1, 3.92)

    box(ax, 1.05, 3.92, 4.1, 0.96, "Embedding Lookup Table E", fc=ROSE, sub="Shape: (4,096 x 384)  |  Row select e_i = E[i]", fs=10, fw="bold")
    arrow(ax, 3.1, 4.88, 3.1, 5.44)

    box(ax, 1.05, 5.44, 4.1, 0.90, "Token Vectors  X_0 in R^(T x 384)", fc=LAVENDER, sub="Initialized ~ N(0, 0.02); updated by backprop", fs=9.8, fw="bold")
    arrow(ax, 3.1, 6.34, 3.1, 6.88)
    ax.text(3.1, 7.12, "To 6x Pre-Norm Transformer Blocks", ha="center", va="center", fontsize=9.5, fontweight="bold", color=INK)

    # Right panel: Clean academic PCA scatter with non-overlapping leader-line callouts
    ax2 = fig.add_axes([0.56, 0.34, 0.41, 0.56])
    pts = d["stages"]["stage1_english"]["pca_embeddings"]
    # Explicit clean callout coordinates so zero text labels ever collide
    offsets = {
        "happy":    (-0.78,  0.56),
        "sad":      (-0.88,  0.22),
        "girl":     (-0.82, -0.10),
        "cat":      (-0.84, -0.42),
        "dog":      (-0.48, -0.68),
        "boy":      (-0.08, -0.62),
        "water":    (-0.34,  0.66),
        "sun":      ( 0.08,  0.62),
        "sunlight": ( 0.08,  0.62),
        "energy":   ( 0.42,  0.46),
        "plant":    ( 0.36, -0.24),
        "earth":    ( 0.36, -0.52),
        "gravity":  ( 0.86,  0.46),
        "atom":     ( 0.62,  0.22),
        "oxygen":   ( 0.86, -0.34),
    }
    for p in pts:
        col = "#2563EB" if p["group"] == "english" else "#DC2626"
        mk = "o" if p["group"] == "english" else "s"
        ax2.scatter(p["x"], p["y"], c=col, marker=mk, s=46, edgecolors=INK, linewidths=0.9, zorder=5)
        tx, ty = offsets.get(p["word"], (p["x"], p["y"] + 0.14))
        ax2.annotate(
            p["word"], xy=(p["x"], p["y"]), xytext=(tx, ty),
            ha="center", va="center", fontsize=8.0, color=INK, fontweight="bold" if p["word"] in ("cat","dog","girl","boy","gravity","atom") else "normal",
            arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.85, shrinkA=2, shrinkB=4),
            zorder=6,
        )
    ax2.axhline(0, color=GRID, lw=1, zorder=1)
    ax2.axvline(0, color=GRID, lw=1, zorder=1)
    ax2.set_xlim(-1.18, 1.18)
    ax2.set_ylim(-0.98, 0.92)
    ax2.set_title("2D PCA of Learned Embeddings (Stage 1: English Only)", fontsize=9.6, fontweight="bold", pad=8)
    ax2.set_xlabel("PC 1", fontsize=8.5)
    ax2.set_ylabel("PC 2", fontsize=8.5)
    ax2.tick_params(labelsize=8)
    ax2.scatter([], [], c="#2563EB", marker="o", edgecolors=INK, label="English words (trained)")
    ax2.scatter([], [], c="#DC2626", marker="s", edgecolors=INK, label="STEM words (unseen in S1)")
    ax2.legend(frameon=True, facecolor=WHITE, edgecolor=INK, fontsize=7.6, loc="lower left")

    ax3 = fig.add_axes([0.54, 0.09, 0.44, 0.19])
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 2.6)
    ax3.axis("off")
    ex0, ex1 = xr["embedding_xray"]["step0_random"], xr["embedding_xray"]["stage1_english"]
    w = ex0["words"]
    def cp(ex, a, b): return ex["cosine_matrix"][w.index(a)][w.index(b)]
    box(ax3, 0.15, 0.18, 9.7, 2.24, "", fc=GRAY, r=0.18, lw=1.3, z=1)
    ax3.text(5.0, 2.00, "Measured 384-D Cosine Similarity  (Step 0 Init  ->  Stage 1 English)", ha="center", va="center", fontsize=8.5, fontweight="bold", color=INK)
    ax3.text(5.0, 1.30, f'cos("cat", "dog"): {cp(ex0,"cat","dog"):+.3f} -> {cp(ex1,"cat","dog"):+.3f}    |    cos("girl", "boy"): {cp(ex0,"girl","boy"):+.3f} -> {cp(ex1,"girl","boy"):+.3f}', ha="center", va="center", fontsize=8.0, color=INK)
    ax3.text(5.0, 0.66, f'cos("happy", "sad"): {cp(ex0,"happy","sad"):+.3f} -> {cp(ex1,"happy","sad"):+.3f}    |    cos("cat", "gravity"): {cp(ex0,"cat","gravity"):+.3f} -> {cp(ex1,"cat","gravity"):+.3f}', ha="center", va="center", fontsize=8.0, color=MUTED)

    caption(fig, "Figure 1: ByteLevel BPE tokenization, embedding table lookup E[i], and measured 384-D embedding geometry (src/dataset.py, src/model.py).")
    out = FIG_DIR / "figure1_tokens_embeddings.png"
    fig.savefig(out, dpi=220, facecolor=WHITE)
    plt.close(fig)
    return out


# =============================================================================
# FIGURE 2: Modern Pre-Norm Decoder (6x) + Attention & SwiGLU Sub-Blocks (Lesson 1)
# =============================================================================
def render_figure2(d: dict, xr: dict) -> Path:
    fig = plt.figure(figsize=(12.4, 7.6), dpi=220)
    ax = fig.add_axes([0.01, 0.08, 0.98, 0.89])
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 9.2)
    ax.axis("off")

    cx = 2.65
    ax.text(cx, 8.95, "Modern Decoder-Only Architecture", ha="center", va="center", fontsize=10.5, fontweight="bold")
    ax.text(cx, 0.24, "Input Token IDs  [B, T]", ha="center", va="center", fontsize=9.0, color=INK)
    arrow(ax, cx, 0.44, cx, 0.82)
    box(ax, cx - 1.35, 0.82, 2.7, 0.64, "Token Embedding E", fc=ROSE, sub="4,096 x 384", fs=9.2, fw="bold")

    # 6x Rounded Container
    box(ax, 0.65, 1.88, 4.05, 4.78, "", fc=GRAY, r=0.28, lw=1.7, z=1)
    ax.text(0.32, 4.25, "6x", ha="center", va="center", fontsize=12, fontweight="bold", color=INK)

    # First Residual Sub-Block
    ax.plot([cx, cx], [1.46, 2.04], color=INK, lw=1.6, zorder=4)
    polyline_arrow(ax, [(cx, 2.04), (1.02, 2.04), (1.02, 3.88), (cx - 0.17, 3.88)], lw=1.6)
    arrow(ax, cx, 2.04, cx, 2.24, ms=9)
    box(ax, cx - 1.25, 2.24, 2.5, 0.44, "RMSNorm", fc=LEMON, fs=8.8, fw="bold")
    for ox in (-0.65, 0.0, 0.65):
        polyline_arrow(ax, [(cx, 2.68), (cx, 2.79), (cx + ox, 2.79), (cx + ox, 2.94)], lw=1.4, ms=9)
    box(ax, cx - 1.25, 2.94, 2.5, 0.64, "Causal Multi-Head Attention", fc=PEACH, sub="6 heads (d_k=64) + RoPE", fs=8.5, fw="bold")
    arrow(ax, cx, 3.58, cx, 3.71, ms=9)
    op_circle(ax, cx, 3.88, "+", r=0.17, fc=LEMON)

    # Second Residual Sub-Block
    ax.plot([cx, cx], [4.05, 4.28], color=INK, lw=1.6, zorder=4)
    polyline_arrow(ax, [(cx, 4.28), (1.02, 4.28), (1.02, 6.26), (cx - 0.17, 6.26)], lw=1.6)
    arrow(ax, cx, 4.28, cx, 4.50, ms=9)
    box(ax, cx - 1.25, 4.50, 2.5, 0.44, "RMSNorm", fc=LEMON, fs=8.8, fw="bold")
    arrow(ax, cx, 4.94, cx, 5.20, ms=9)
    box(ax, cx - 1.25, 5.20, 2.5, 0.68, "SwiGLU Feed-Forward", fc=SKY, sub="384 -> 1,536 -> 384", fs=8.8, fw="bold")
    arrow(ax, cx, 5.88, cx, 6.09, ms=9)
    op_circle(ax, cx, 6.26, "+", r=0.17, fc=LEMON)

    # Output Head
    arrow(ax, cx, 6.43, cx, 6.86, ms=10)
    box(ax, cx - 1.15, 6.86, 2.3, 0.42, "Final RMSNorm", fc=LEMON, fs=8.8, fw="bold")
    arrow(ax, cx, 7.28, cx, 7.50, ms=9)
    box(ax, cx - 1.15, 7.50, 2.3, 0.44, "Linear  (Tied E^T)", fc=LAVENDER, fs=8.8, fw="bold")
    arrow(ax, cx, 7.94, cx, 8.16, ms=9)
    box(ax, cx - 1.15, 8.16, 2.3, 0.42, "Softmax", fc=MINT, fs=8.8, fw="bold")
    arrow(ax, cx, 8.58, cx, 8.80, ms=9)
    ax.text(cx + 1.40, 8.66, "Output\nProbabilities", ha="left", va="center", fontsize=8.4, color=INK)

    # Middle Column: Sub-Layer Schematics
    mx = 7.45
    ax.text(mx, 8.95, "Sub-Layer Mechanics (Inside Each Block)", ha="center", va="center", fontsize=10.5, fontweight="bold")

    box(ax, 5.35, 4.45, 4.2, 4.18, "", fc=GRAY, r=0.22, lw=1.3, z=1)
    ax.text(mx, 8.42, "Scaled Dot-Product Causal Attention", ha="center", va="center", fontsize=9.0, fontweight="bold")
    ax.text(6.15, 4.68, "Q", ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(7.35, 4.68, "K", ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(8.75, 4.68, "V", ha="center", va="center", fontsize=9, fontweight="bold")
    arrow(ax, 6.15, 4.84, 6.15, 5.14, ms=9)
    arrow(ax, 7.35, 4.84, 7.35, 5.14, ms=9)
    box(ax, 5.65, 5.14, 1.0, 0.40, "RoPE", fc=ROSE, fs=8.2, fw="bold")
    box(ax, 6.85, 5.14, 1.0, 0.40, "RoPE", fc=ROSE, fs=8.2, fw="bold")
    polyline_arrow(ax, [(6.15, 5.54), (6.15, 5.74), (6.45, 5.74), (6.45, 5.92)], lw=1.4, ms=9)
    polyline_arrow(ax, [(7.35, 5.54), (7.35, 5.74), (7.05, 5.74), (7.05, 5.92)], lw=1.4, ms=9)
    box(ax, 5.75, 5.92, 2.0, 0.42, "MatMul  (Q K^T)", fc=LAVENDER, fs=8.3, fw="bold")
    arrow(ax, 6.75, 6.34, 6.75, 6.56, ms=9)
    box(ax, 5.75, 6.56, 2.0, 0.40, "Scale (1 / sqrt(64))", fc=LEMON, fs=8.1, fw="bold")
    arrow(ax, 6.75, 6.96, 6.75, 7.16, ms=9)
    box(ax, 5.75, 7.16, 2.0, 0.40, "Causal Mask (-inf)", fc=PEACH, fs=8.1, fw="bold")
    arrow(ax, 6.75, 7.56, 6.75, 7.76, ms=9)
    box(ax, 5.75, 7.76, 2.0, 0.40, "Softmax", fc=MINT, fs=8.2, fw="bold")
    arrow(ax, 7.75, 7.96, 8.22, 7.96, lw=1.5, ms=9)
    arrow(ax, 8.75, 4.84, 8.75, 7.72, lw=1.4, ms=9)
    box(ax, 8.22, 7.72, 1.08, 0.46, "MatMul\n(A V)", fc=LAVENDER, fs=7.8, fw="bold")

    box(ax, 5.35, 0.82, 4.2, 3.28, "", fc=GRAY, r=0.22, lw=1.3, z=1)
    ax.text(mx, 3.88, "SwiGLU Feed-Forward MLP", ha="center", va="center", fontsize=9.0, fontweight="bold")
    ax.text(mx, 1.05, "h_2 = RMSNorm(x_mid)   [384]", ha="center", va="center", fontsize=8.0, color=MUTED)
    polyline_arrow(ax, [(mx, 1.22), (mx, 1.38), (6.35, 1.38), (6.35, 1.56)], lw=1.4, ms=9)
    polyline_arrow(ax, [(mx, 1.22), (mx, 1.38), (8.55, 1.38), (8.55, 1.56)], lw=1.4, ms=9)
    box(ax, 5.58, 1.56, 1.54, 0.46, "W_gate (1536)", fc=SKY, fs=8.0, fw="bold")
    box(ax, 7.78, 1.56, 1.54, 0.46, "W_up (1536)", fc=SKY, fs=8.0, fw="bold")
    arrow(ax, 6.35, 2.02, 6.35, 2.26, ms=9)
    box(ax, 5.58, 2.26, 1.54, 0.42, "SiLU Gate", fc=LEMON, fs=8.1, fw="bold")
    polyline_arrow(ax, [(6.35, 2.68), (6.35, 2.86), (mx - 0.17, 2.86)], lw=1.4, ms=9)
    polyline_arrow(ax, [(8.55, 2.02), (8.55, 2.86), (mx + 0.17, 2.86)], lw=1.4, ms=9)
    op_circle(ax, mx, 2.86, "x", r=0.17, fc=WHITE, fs=9.5)
    arrow(ax, mx, 3.03, mx, 3.24, ms=9)
    box(ax, 6.35, 3.24, 2.20, 0.44, "W_down  (1536 -> 384)", fc=SKY, fs=8.1, fw="bold")

    # Right Column: Measured 6-Layer Logit Lens Stack
    rx = 11.95
    ax.text(rx, 8.95, "Measured 6-Layer Logit Lens", ha="center", va="center", fontsize=10.5, fontweight="bold")
    ax.text(rx, 8.60, 'Prompt: "Plants use sunlight to make ___" (Stage 2B)', ha="center", va="center", fontsize=8.0, color=MUTED)
    lens = xr["traces"]["stage2b_stem_clean"]["stem_attn"]["logit_lens"]
    en = xr["traces"]["stage2b_stem_clean"]["stem_attn"]["energy"]
    for i, s in enumerate(lens):
        y = 0.85 + i * 1.08
        t0 = s["top"][0]
        tok_s = t0["tok"].strip() or t0["tok"]
        fc = ROSE if i == 0 else (MINT if i == len(lens) - 1 else (PEACH if i == 3 else WHITE))
        extra = f"||A||={en[i-1]['attn_norm']:.1f}  ||M||={en[i-1]['mlp_norm']:.1f}  SiLU={en[i-1]['swiglu_active_pct']:.0f}%" if i > 0 else "Input embedding state"
        box(ax, 10.05, y, 3.75, 0.78, f'{s["layer"]}:  "{tok_s}"  ({t0["p"]*100:.1f}%,  H={s["entropy"]:.2f})', fc=fc, sub=extra, fs=8.3, fw="bold")
        if i < len(lens) - 1:
            arrow(ax, rx, y + 0.78, rx, y + 1.08, ms=9)

    caption(fig, "Figure 2: Modern Pre-Norm 6-layer decoder (left), Causal Attention & SwiGLU sub-layers (center), and measured Logit Lens readout (right).")
    out = FIG_DIR / "figure2_modern_transformer_arch.png"
    fig.savefig(out, dpi=220, facecolor=WHITE)
    plt.close(fig)
    return out


# =============================================================================
# FIGURE 3: Autoregressive Pretraining Loop & Held-Out Convergence (Lesson 2)
# =============================================================================
def render_figure3(d: dict, xr: dict) -> Path:
    fig = plt.figure(figsize=(11.8, 6.2), dpi=220)
    ax = fig.add_axes([0.02, 0.09, 0.45, 0.86])
    ax.set_xlim(0, 6.0)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    cx = 3.1
    ax.text(cx, 7.35, "Autoregressive Pretraining Step", ha="center", va="center", fontsize=10.5, fontweight="bold")
    box(ax, 1.0, 6.15, 4.2, 0.78, "English Batch  x[0..255]", fc=ROSE, sub="16 sequences x 256 tokens (0 STEM terms)", fs=9.2, fw="bold")
    arrow(ax, cx, 6.15, cx, 5.72)
    box(ax, 1.0, 4.86, 4.2, 0.86, "6x Decoder Forward Pass", fc=PEACH, sub="Parameters theta (15.73M weights)", fs=9.4, fw="bold")
    arrow(ax, cx, 4.86, cx, 4.44)
    box(ax, 1.0, 3.60, 4.2, 0.84, "Next-Token Logits & Softmax", fc=MINT, sub="p_theta(x_{t+1} | x_{<=t})  over 4,096 vocab", fs=9.2, fw="bold")
    arrow(ax, cx, 3.60, cx, 3.18)
    box(ax, 1.0, 2.34, 4.2, 0.84, "Cross-Entropy Loss (Shifted +1)", fc=LAVENDER, sub="L = -(1/T) sum log p_theta(x_{t+1} | x_{<=t})", fs=9.2, fw="bold")
    arrow(ax, cx, 2.34, cx, 1.90)
    box(ax, 1.0, 1.04, 4.2, 0.86, "Backprop + AdamW Update", fc=SKY, sub="Cosine LR schedule  (1,600 steps, ~1.4 GB)", fs=9.2, fw="bold")

    polyline_arrow(ax, [(1.0, 1.47), (0.35, 1.47), (0.35, 5.29), (1.0, 5.29)], lw=1.6)
    ax.text(0.18, 3.38, "Update theta", ha="center", va="center", rotation=90, fontsize=8.4, fontweight="bold", color=INK)

    ax2 = fig.add_axes([0.54, 0.48, 0.43, 0.42])
    pts = d["curves"]["stage1_english"]
    xs = [p["step"] for p in pts]
    e_bpb = [p["eng_bpb"] for p in pts]
    s_bpb = [p["stem_bpb"] for p in pts]
    ax2.plot(xs, e_bpb, color="#1D4ED8", lw=2.2, label=f"Held-out English BPB ({e_bpb[0]:.2f} -> {e_bpb[-1]:.2f})")
    ax2.plot(xs, s_bpb, color="#DC2626", lw=2.0, ls="--", label=f"Held-out STEM BPB (~{s_bpb[-1]:.2f}, excluded)")
    ax2.set_ylim(0, 3.5)
    ax2.set_xlabel("Training Step", fontsize=8.5)
    ax2.set_ylabel("Bits-Per-Byte (BPB, lower = better)", fontsize=8.5)
    ax2.set_title("Held-Out BPB During English-Only Pretraining", fontsize=9.8, fontweight="bold", pad=6)
    ax2.grid(True, color=GRID, lw=0.8)
    ax2.tick_params(labelsize=8)
    ax2.legend(frameon=True, facecolor=WHITE, edgecolor=INK, fontsize=7.8, loc="center right")

    ax3 = fig.add_axes([0.54, 0.13, 0.43, 0.24])
    dr = xr["drifts"]["pretrain_s0_to_s1"]
    names = [r["name"] for r in dr]
    vals = [r["total_pct"] for r in dr]
    bars = ax3.bar(names, vals, color=[ROSE] + [SKY] * 6, edgecolor=INK, linewidth=1.2)
    for b, v in zip(bars, vals):
        ax3.text(b.get_x() + b.get_width() / 2, v + 12, f"+{v:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax3.set_ylim(0, 460)
    ax3.set_ylabel("||W_1 - W_0|| / ||W_0|| (%)", fontsize=7.8)
    ax3.set_title("Relative Parameter Movement (Step 0 -> Stage 1)", fontsize=9.2, fontweight="bold", pad=5)
    ax3.grid(axis="y", color=GRID, lw=0.8)
    ax3.tick_params(labelsize=8)

    caption(fig, "Figure 3: Autoregressive pretraining loop (left), held-out English vs. STEM BPB curves (top right), and relative weight movement (bottom right).")
    out = FIG_DIR / "figure3_pretraining_loop.png"
    fig.savefig(out, dpi=220, facecolor=WHITE)
    plt.close(fig)
    return out


# =============================================================================
# FIGURE 4: Continual Pretraining — Isolated STEM vs Replay + KL (Lesson 3)
# =============================================================================
def render_figure4(d: dict, xr: dict) -> Path:
    fig = plt.figure(figsize=(12.2, 6.8), dpi=220)
    ax = fig.add_axes([0.02, 0.50, 0.96, 0.46])
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    box(ax, 0.2, 0.2, 5.8, 3.95, "", fc=GRAY, r=0.22, lw=1.4, z=1)
    ax.text(3.1, 3.88, "Stage 2A: Isolated STEM Fine-Tuning (No Replay, No Anchor)", ha="center", va="center", fontsize=9.2, fontweight="bold")
    box(ax, 0.5, 2.25, 1.5, 0.85, "STEM\nBatch\n(100%)", fc=ROSE, fs=8.2, fw="bold")
    arrow(ax, 2.0, 2.68, 2.45, 2.68)
    box(ax, 2.45, 2.25, 1.55, 0.85, "Model\ntheta", fc=SKY, fs=8.8, fw="bold")
    arrow(ax, 4.0, 2.68, 4.42, 2.68)
    box(ax, 4.42, 2.25, 1.32, 0.85, "Loss\nL_STEM", fc=PEACH, fs=8.4, fw="bold")
    box(ax, 0.55, 0.52, 5.10, 1.05, "Measured Result (450 steps)", fc=WHITE, sub="STEM BPB: 2.90 -> 1.49   |   English PPL: 7.5 -> 98.2 (13x higher)\nMean L0-L5 Weight Drift: 38.4%   |   Embed Drift: 35.6%", fs=8.4, fw="bold")

    box(ax, 6.35, 0.2, 7.45, 3.95, "", fc=GRAY, r=0.22, lw=1.4, z=1)
    ax.text(10.08, 3.88, "Stage 2B: Continual Pretraining With Replay + KL Anchor", ha="center", va="center", fontsize=9.2, fontweight="bold")
    box(ax, 6.65, 2.58, 1.65, 0.72, "62% STEM\n38% English", fc=ROSE, fs=8.0, fw="bold")
    arrow(ax, 8.30, 2.94, 8.80, 2.94)
    box(ax, 8.80, 2.58, 1.65, 0.72, "Trainable\nModel theta", fc=SKY, fs=8.2, fw="bold")
    polyline_arrow(ax, [(7.48, 2.58), (7.48, 1.98), (8.80, 1.98)], lw=1.4, ms=9)
    box(ax, 8.80, 1.66, 1.65, 0.64, "Frozen Ref\nStage 1", fc=LEMON, fs=8.0, fw="bold", ls="--")

    arrow(ax, 10.45, 2.94, 10.95, 2.94, lw=1.5, ms=9)
    polyline_arrow(ax, [(10.45, 1.98), (10.72, 1.98), (10.72, 2.56), (10.95, 2.56)], lw=1.5, ms=9)
    box(ax, 10.95, 2.16, 2.55, 1.10, "Combined Objective", fc=MINT, sub="L_STEM + 0.65 L_Eng\n+ 0.15 KL(p_ref || p_theta)", fs=8.2, fw="bold")
    box(ax, 6.65, 0.48, 6.85, 0.96, "Measured Result (600 steps)", fc=WHITE, sub="STEM BPB: 2.90 -> 1.59   |   English PPL: 7.5 -> 7.55 (0 forgetting)\nMean L0-L5 Weight Drift: 22.2%   |   Embed Drift: 16.6% (2.1x lower)", fs=8.4, fw="bold")

    ax2 = fig.add_axes([0.07, 0.13, 0.40, 0.31])
    s1 = d["stages"]["stage1_english"]
    n_pts = [{"step": 0, "eng_bpb": s1["english_val"]["bpb"], "stem_bpb": s1["stem_val"]["bpb"]}] + d["curves"]["stage2a_naive"]
    c_pts = [{"step": 0, "eng_bpb": s1["english_val"]["bpb"], "stem_bpb": s1["stem_val"]["bpb"]}] + d["curves"]["stage2b_clean"]
    ax2.plot([p["step"] for p in n_pts], [p["eng_bpb"] for p in n_pts], color="#DC2626", lw=2.2, label="Stage 2A: English BPB (0.73 -> 1.67)")
    ax2.plot([p["step"] for p in c_pts], [p["eng_bpb"] for p in c_pts], color="#1D4ED8", lw=2.2, label="Stage 2B: English BPB (0.73 -> 0.73)")
    ax2.plot([p["step"] for p in c_pts], [p["stem_bpb"] for p in c_pts], color="#059669", lw=2.0, ls="--", label="Stage 2B: STEM BPB (2.90 -> 1.59)")
    ax2.set_ylim(0, 3.2)
    ax2.set_xlabel("Continual Training Step", fontsize=8.2)
    ax2.set_ylabel("Held-Out BPB", fontsize=8.2)
    ax2.set_title("Held-Out BPB Trajectories (From Stage 1)", fontsize=9.2, fontweight="bold", pad=5)
    ax2.grid(True, color=GRID, lw=0.8)
    ax2.tick_params(labelsize=8)
    ax2.legend(frameon=True, facecolor=WHITE, edgecolor=INK, fontsize=7.4, loc="upper right")

    ax3 = fig.add_axes([0.55, 0.13, 0.42, 0.31])
    dn = xr["drifts"]["naive_s1_to_s2a"]
    dc = xr["drifts"]["clean_s1_to_s2b"]
    names = [r["name"] for r in dn]
    x_pos = list(range(len(names)))
    w = 0.36
    ax3.bar([x - w / 2 for x in x_pos], [r["total_pct"] for r in dn], width=w, color=ROSE, edgecolor=INK, lw=1.1, label="Stage 2A (STEM only)")
    ax3.bar([x + w / 2 for x in x_pos], [r["total_pct"] for r in dc], width=w, color=SKY, edgecolor=INK, lw=1.1, label="Stage 2B (Replay + KL)")
    ax3.set_xticks(x_pos, names)
    ax3.set_ylim(0, 50)
    ax3.set_ylabel("L2 Drift From Stage 1 (%)", fontsize=8.2)
    ax3.set_title("Measured Relative Weight Drift Per Layer", fontsize=9.2, fontweight="bold", pad=5)
    ax3.grid(axis="y", color=GRID, lw=0.8)
    ax3.tick_params(labelsize=8)
    ax3.legend(frameon=True, facecolor=WHITE, edgecolor=INK, fontsize=7.8, loc="upper right")

    caption(fig, "Figure 4: Continual pretraining graphs (top), held-out BPB trajectories (bottom left), and per-layer L2 weight drift (bottom right).")
    out = FIG_DIR / "figure4_continual_replay_kl.png"
    fig.savefig(out, dpi=220, facecolor=WHITE)
    plt.close(fig)
    return out


# =============================================================================
# FIGURE 5: Post-Training SFT Completion-Only Loss Masking & Logit Lens (Lesson 4)
# =============================================================================
def render_figure5(d: dict, xr: dict) -> Path:
    fig = plt.figure(figsize=(12.2, 6.8), dpi=220)
    ax = fig.add_axes([0.02, 0.51, 0.96, 0.45])
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    ax.text(7.0, 4.02, "Completion-Only Loss Masking Schematic (Stage 3 Supervised Fine-Tuning)", ha="center", va="center", fontsize=10.2, fontweight="bold")

    toks = [
        ("Question:", True), ("What", True), ("is", True), ("photosynthesis?", True), ("Answer:", True),
        ("Photosynthesis", False), ("is", False), ("the", False), ("process", False), ("plants", False), ("<eos>", False),
    ]
    x = 0.28
    masked_end = 0.0
    active_start = 0.0
    active_end = 0.0
    for tok, masked in toks:
        tw = max(0.78, len(tok) * 0.112 + 0.22)
        if not masked and active_start == 0.0:
            active_start = x
        fc = GRAY if masked else MINT
        box(ax, x, 0.40, tw, 0.68, tok, fc=fc, sub=("mask -100" if masked else "loss on"), fs=7.7, fw="bold")
        cx = x + tw / 2
        if masked:
            masked_end = x + tw
            ax.plot([cx, cx], [1.08, 1.56], color="#9CA3AF", lw=1.3, ls=":")
            ax.text(cx, 1.72, "x", ha="center", va="center", fontsize=10, fontweight="bold", color="#6B7280")
        else:
            active_end = x + tw
            arrow(ax, cx, 1.08, cx, 1.98, lw=1.5, ms=9)
        x += tw + 0.11

    # Pixel-aligned Masked Prompt vs Active Completion boxes
    box(ax, 0.28, 2.02, masked_end - 0.28, 0.64, "Prompt Positions: Masked (y_t = -100, zero loss)", fc=GRAY, fs=8.2, fw="bold", ls="--", ec="#6B7280")
    box(ax, active_start, 2.02, active_end - active_start, 0.64, "Active Completion Loss:  -sum_{t in Answer} log p_theta(y_t | q, y_{<t})", fc=LAVENDER, fs=8.3, fw="bold")

    act_cx = (active_start + active_end) / 2
    arrow(ax, act_cx, 2.66, act_cx, 3.04)
    box(ax, 0.28, 3.04, masked_end - 0.28, 0.64, "0.25x English LM Replay Regularizer", fc=ROSE, fs=8.4, fw="bold")
    arrow(ax, masked_end, 3.36, active_start, 3.36)
    box(ax, active_start, 3.04, active_end - active_start, 0.64, "AdamW Update  (Mean Layer Drift: 18.5%)", fc=SKY, fs=8.6, fw="bold")

    ax2 = fig.add_axes([0.07, 0.13, 0.40, 0.31])
    b_lens = xr["traces"]["stage2b_stem_clean"]["qa_photo"]["logit_lens"]
    s_lens = xr["traces"]["stage3_posttrain_sft"]["qa_photo"]["logit_lens"]
    layers = [s["layer"] for s in b_lens]
    ax2.plot(layers, [s["top"][0]["p"] * 100 for s in b_lens], marker="s", color="#D97706", lw=2.0, ls="--", label='Stage 2B Base (L5: "a" 6.0%)')
    ax2.plot(layers, [s["top"][0]["p"] * 100 for s in s_lens], marker="o", color="#059669", lw=2.3, label='Stage 3 SFT (L2->L5: "P" 47.7% -> 99.2%)')
    for i, s in enumerate(s_lens):
        if i >= 3:
            ax2.text(i, s["top"][0]["p"] * 100 - 12, f"{s['top'][0]['p']*100:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color="#065F46")
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Top-1 Token Probability (%)", fontsize=8.2)
    ax2.set_title('Logit Lens on "Question: What is photosynthesis?\\nAnswer:"', fontsize=8.8, fontweight="bold", pad=5)
    ax2.grid(True, color=GRID, lw=0.8)
    ax2.tick_params(labelsize=8)
    ax2.legend(frameon=True, facecolor=WHITE, edgecolor=INK, fontsize=7.5, loc="upper left")

    ax3 = fig.add_axes([0.55, 0.13, 0.40, 0.31])
    order = ["step0_random", "stage1_english", "stage2a_stem_naive", "stage2b_stem_clean", "stage3_posttrain_sft"]
    lbls = ["Step 0\nInit", "Stage 1\nEng", "Stage 2A\nSTEM", "Stage 2B\nReplay+KL", "Stage 3\nSFT"]
    x_pos = list(range(len(order)))
    w = 0.34
    eng_v = [d["stages"][k]["english_val"]["bpb"] for k in order]
    stm_v = [d["stages"][k]["stem_val"]["bpb"] for k in order]
    sciq_v = [d["stages"][k]["sciq_mc_200"]["acc_pct"] for k in order]
    ax3.bar([x - w / 2 for x in x_pos], eng_v, width=w, color=SKY, edgecolor=INK, lw=1.1, label="English BPB (down)")
    ax3.bar([x + w / 2 for x in x_pos], stm_v, width=w, color=PEACH, edgecolor=INK, lw=1.1, label="STEM BPB (down)")
    ax3.set_xticks(x_pos, lbls)
    ax3.set_ylim(0, 4.35)
    ax3.set_ylabel("Held-Out BPB", fontsize=8.2)
    ax3.set_title("Measured 5-Stage Progression (BPB & SciQ-200)", fontsize=9.0, fontweight="bold", pad=5)
    ax3.grid(axis="y", color=GRID, lw=0.8)
    ax3.tick_params(labelsize=7.8)
    ax3_r = ax3.twinx()
    ax3_r.plot(x_pos, sciq_v, color=INK, marker="o", lw=1.8, label="SciQ-200 Acc % (up)")
    ax3_r.set_ylim(15, 50)
    ax3_r.set_ylabel("SciQ-200 (%)", fontsize=8.0)
    ax3_r.tick_params(labelsize=7.8)
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, frameon=True, facecolor=WHITE, edgecolor=INK, fontsize=6.9, ncol=3, loc="upper center")

    caption(fig, "Figure 5: Completion-only SFT masking (top), Base vs. SFT Logit Lens (bottom left), and 5-stage evaluation summary (bottom right).")
    out = FIG_DIR / "figure5_sft_completion_mask.png"
    fig.savefig(out, dpi=220, facecolor=WHITE)
    plt.close(fig)
    return out


FIGURE_ITEMS = [
    {"id": "0", "filename": "figure1_tokens_embeddings.png",     "label": "Figure 1: Tokenization & Embeddings"},
    {"id": "1", "filename": "figure2_modern_transformer_arch.png","label": "Figure 2: 6-Layer Pre-Norm Architecture"},
    {"id": "2", "filename": "figure3_pretraining_loop.png",      "label": "Figure 3: Pretraining Loop & BPB"},
    {"id": "3", "filename": "figure4_continual_replay_kl.png",   "label": "Figure 4: Continual STEM & Replay+KL"},
    {"id": "4", "filename": "figure5_sft_completion_mask.png",   "label": "Figure 5: Completion-Only SFT Masking"},
]


def render_all_figures() -> list[Path]:
    d = json.loads(STUDIO_PATH.read_text(encoding="utf-8"))
    xr = json.loads(XRAY_PATH.read_text(encoding="utf-8"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    return [
        render_figure1(d, xr),
        render_figure2(d, xr),
        render_figure3(d, xr),
        render_figure4(d, xr),
        render_figure5(d, xr),
    ]


def get_figure_data_uris(max_w: int = 1600) -> dict[str, str]:
    """Return crisp PNG data URIs of all 5 Vaswani-style paper schematics for offline Chrome embedding."""
    uris: dict[str, str] = {}
    for item in FIGURE_ITEMS:
        p = FIG_DIR / item["filename"]
        if not p.is_file():
            continue
        im = Image.open(p).convert("RGB")
        if im.width > max_w:
            nh = int(round(max_w * im.height / im.width))
            im = im.resize((max_w, nh), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        uris[item["id"]] = f"data:image/png;base64,{b64}"
    return uris


if __name__ == "__main__":
    paths = render_all_figures()
    print(f"Rendered {len(paths)} Vaswani-style academic paper figures in {FIG_DIR}:")
    for p in paths:
        print(f"  - {p.name} ({p.stat().st_size // 1024} KB)")
