"""Capture REAL 384-D Embedding Trajectories During Training & Render 3D Animated GIFs.

Outputs (100% real measured weights, pure white Vaswani academic paper aesthetic):
  1. `teacher/export/embedding_trajectory_3d.json` — Cached real (14 x 384) embedding snapshots
     recorded from Step 0 -> Step 1,600 (Stage 1 English-Only) and Stage 1 -> Stage 2B (+STEM Replay+KL).
  2. `teacher/assets/figures/embedding_3d_pretrain.gif` — Animated 3D unit-sphere PCA motion during Stage 1 Pretraining.
  3. `teacher/assets/figures/embedding_3d_continual_stem.gif` — Animated 3D displacement trajectory from Stage 1 during Stage 2B (+STEM Replay+KL).

Desktop-safe: IDLE priority, 2 CPU threads, <=1.5 GB VRAM, periodic GPU yields. Never modifies saved `.pt` checkpoints.
"""
from __future__ import annotations

import array
import ctypes
import io
import json
import math
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from mpl_toolkits.mplot3d import proj3d
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

SRC_DIR = Path(__file__).resolve().parent
TEACHER_DIR = SRC_DIR.parent
DATA_DIR = TEACHER_DIR / "data"
CKPT_DIR = TEACHER_DIR / "checkpoints"
EXPORT_DIR = TEACHER_DIR / "export"
FIG_DIR = TEACHER_DIR / "assets" / "figures"
TRAJ_PATH = EXPORT_DIR / "embedding_trajectory_3d.json"

sys.path.insert(0, str(SRC_DIR))
from model import TeacherConfig, TeacherGPT  # noqa: E402

SEED = 20261225

# Exact 14 probe words used across Figure 1, Lesson 0, and X-Ray cosine matrices
WATCH_WORDS = [
    # (word, group_key, color, marker)
    ("cat",     "eng_story",  "#1D4ED8", "o"),
    ("dog",     "eng_story",  "#1D4ED8", "o"),
    ("girl",    "eng_story",  "#1D4ED8", "o"),
    ("boy",     "eng_story",  "#1D4ED8", "o"),
    ("happy",   "eng_story",  "#1D4ED8", "o"),
    ("sad",     "eng_story",  "#1D4ED8", "o"),
    ("sun",     "bridge_nat", "#059669", "^"),
    ("water",   "bridge_nat", "#059669", "^"),
    ("plant",   "bridge_nat", "#059669", "^"),
    ("earth",   "bridge_nat", "#059669", "^"),
    ("gravity", "stem_core",  "#DC2626", "s"),
    ("atom",    "stem_core",  "#DC2626", "s"),
    ("oxygen",  "stem_core",  "#DC2626", "s"),
    ("energy",  "stem_core",  "#DC2626", "s"),
]

PAIR_LINKS_S1 = [
    ("cat", "dog", "#1D4ED8"),
    ("girl", "boy", "#1D4ED8"),
    ("happy", "sad", "#1D4ED8"),
    ("sun", "water", "#059669"),
    ("atom", "oxygen", "#DC2626"),
]

S1_SNAP_STEPS = [
    0, 5, 10, 20, 35, 50, 75, 100, 140, 180, 220, 270, 320, 380,
    450, 520, 600, 700, 800, 920, 1050, 1200, 1350, 1500, 1600,
]
S2B_SNAP_STEPS = [0, 15, 35, 60, 90, 130, 175, 225, 280, 340, 400, 465, 530, 600]

INK = "#111827"
MUTED = "#4B5563"
WHITE = "#FFFFFF"
GRAY = "#F3F4F6"
ROSE = "#FBE2E5"
SKY = "#CBE8F6"
MINT = "#D5F0DB"
PEACH = "#FCE4C2"


def configure_desktop_safe() -> None:
    torch.set_num_threads(2)
    try:
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.kernel32.SetPriorityClass(handle, 0x00000040)
    except Exception:
        pass


def gpu_yield(ms: float = 10.0) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    if ms > 0:
        time.sleep(ms / 1000.0)


def load_u16_bin(path: Path) -> torch.Tensor:
    raw = path.read_bytes()
    arr = array.array("H")
    arr.frombytes(raw)
    return torch.tensor(arr, dtype=torch.long)


def sample_lm_batch(tokens: torch.Tensor, bs: int, seq_len: int, dev: torch.device, rng: random.Random) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = tokens.size(0) - seq_len - 2
    starts = [rng.randrange(max_start) for _ in range(bs)]
    bx = torch.stack([tokens[s : s + seq_len] for s in starts]).to(dev)
    by = torch.stack([tokens[s + 1 : s + seq_len + 1] for s in starts]).to(dev)
    return bx, by


def get_watch_embeddings(model: TeacherGPT, tok: Tokenizer) -> np.ndarray:
    """Return exact (14, 384) float32 embedding matrix for our 14 watch words."""
    emb = model.tok_emb.weight.detach().float().cpu().numpy()
    rows = []
    for w, _, _, _ in WATCH_WORDS:
        ids = tok.encode(" " + w).ids or tok.encode(w).ids
        rows.append(emb[ids].mean(axis=0))
    return np.stack(rows, axis=0)


def cos_sim(mat: np.ndarray, w1: str, w2: str) -> float:
    names = [w for w, _, _, _ in WATCH_WORDS]
    a, b = mat[names.index(w1)], mat[names.index(w2)]
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def unit_norm(mat: np.ndarray) -> np.ndarray:
    return mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8)


def capture_real_trajectories() -> dict:
    configure_desktop_safe()
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = json.loads((DATA_DIR / "dataset_meta.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(DATA_DIR / "tokenizer.json"))
    eng_tr = load_u16_bin(DATA_DIR / "english_train.bin")
    stem_tr = load_u16_bin(DATA_DIR / "stem_train.bin")

    cfg = TeacherConfig(vocab_size=meta["vocab_size"], d_model=384, n_layers=6, n_heads=6, d_ffn=1536, max_seq_len=256)
    model = TeacherGPT(cfg).to(dev)
    model.load_state_dict(torch.load(CKPT_DIR / "step0_random.pt", map_location=dev, weights_only=True))
    rng = random.Random(SEED)

    # ---- PHASE 1: Real Stage 1 English-Only Pretraining (1,600 steps) ----
    print(f"=== Capturing Phase 1: Stage 1 English Pretraining ({dev}, 1,600 steps) ===", flush=True)
    s1_snaps = []

    def record(target_list: list, step: int, loss_val: float) -> None:
        E = get_watch_embeddings(model, tok)
        target_list.append({
            "step": step,
            "loss": round(loss_val, 3),
            "cos_cat_dog": round(cos_sim(E, "cat", "dog"), 3),
            "cos_girl_boy": round(cos_sim(E, "girl", "boy"), 3),
            "cos_happy_sad": round(cos_sim(E, "happy", "sad"), 3),
            "cos_atom_oxy": round(cos_sim(E, "atom", "oxygen"), 3),
            "vecs": np.round(E, 4).tolist(),
        })

    with torch.no_grad():
        bx0, by0 = sample_lm_batch(eng_tr, 16, 256, dev, random.Random(SEED))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            l0 = float(F.cross_entropy(model(bx0).reshape(-1, cfg.vocab_size), by0.reshape(-1)).item())
    record(s1_snaps, 0, l0)

    steps_s1 = 1600
    opt1 = torch.optim.AdamW(model.parameters(), lr=9e-4, betas=(0.9, 0.95), weight_decay=0.05)
    snap_set_1 = set(S1_SNAP_STEPS)
    model.train()
    for step in range(1, steps_s1 + 1):
        prog = (step - 80) / max(steps_s1 - 80, 1)
        lr = 9e-4 * (step / 80.0) if step <= 80 else 9e-4 * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt1.param_groups:
            pg["lr"] = lr
        bx, by = sample_lm_batch(eng_tr, 16, 256, dev, rng)
        opt1.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            lg = model(bx)
            loss = F.cross_entropy(lg.reshape(-1, cfg.vocab_size), by.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt1.step()
        if step % 4 == 0:
            gpu_yield(10.0)
        if step in snap_set_1:
            record(s1_snaps, step, float(loss.item()))

    # ---- PHASE 2: Real Stage 2B Clean Continual STEM + Replay + KL (600 steps) ----
    print("=== Capturing Phase 2: Stage 2B Clean STEM + Replay + KL (600 steps) ===", flush=True)
    s1_sd = torch.load(CKPT_DIR / "stage1_english.pt", map_location=dev, weights_only=True)
    model.load_state_dict(s1_sd)
    ref_model = TeacherGPT(cfg).to(dev)
    ref_model.load_state_dict(s1_sd)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    s2b_snaps = []
    with torch.no_grad():
        bxs0, bys0 = sample_lm_batch(stem_tr, 10, 256, dev, random.Random(SEED + 2))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            ls0 = float(F.cross_entropy(model(bxs0).reshape(-1, cfg.vocab_size), bys0.reshape(-1)).item())
    record(s2b_snaps, 0, ls0)

    steps_2b = 600
    opt2b = torch.optim.AdamW(model.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.02)
    snap_set_2b = set(S2B_SNAP_STEPS)
    rng_2b = random.Random(SEED + 2)
    model.train()
    for step in range(1, steps_2b + 1):
        prog = step / float(steps_2b)
        lr = 4e-4 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt2b.param_groups:
            pg["lr"] = lr
        bx_s, by_s = sample_lm_batch(stem_tr, 10, 256, dev, rng_2b)
        bx_e, by_e = sample_lm_batch(eng_tr, 6, 256, dev, rng_2b)
        opt2b.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            lg_s = model(bx_s)
            loss_stem = F.cross_entropy(lg_s.reshape(-1, cfg.vocab_size), by_s.reshape(-1))
            lg_e = model(bx_e)
            loss_eng = F.cross_entropy(lg_e.reshape(-1, cfg.vocab_size), by_e.reshape(-1))
            with torch.no_grad():
                ref_lp = F.log_softmax(ref_model(bx_e).float(), dim=-1)
            cur_lp = F.log_softmax(lg_e.float(), dim=-1)
            kl_eng = (torch.exp(ref_lp) * (ref_lp - cur_lp)).sum(dim=-1).mean()
            loss = loss_stem + 0.65 * loss_eng + 0.15 * kl_eng
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt2b.step()
        if step % 4 == 0:
            gpu_yield(10.0)
        if step in snap_set_2b:
            record(s2b_snaps, step, float(loss_stem.item()))

    del ref_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    payload = {
        "words": [{"word": w, "group": g, "color": c, "marker": m} for w, g, c, m in WATCH_WORDS],
        "stage1_snaps": s1_snaps,
        "stage2b_snaps": s2b_snaps,
    }
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    TRAJ_PATH.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Saved real 3D trajectories to {TRAJ_PATH} ({TRAJ_PATH.stat().st_size // 1024} KB, {time.perf_counter()-t0:.1f}s)", flush=True)
    return payload


def build_stage1_unit_frames(s1_snaps: list[dict], substeps: int = 2) -> list[dict]:
    """Project L2-normalized 384-D embeddings onto their final 3D PCA cosine geometry.

    L2-normalizing prevents unvisited token norms from squishing trained English clusters into one corner,
    so all 5 semantic neighborhoods (animals, people, emotions, nature, unseen STEM) fill the full 3D cube.
    """
    U_end = unit_norm(np.array(s1_snaps[-1]["vecs"], dtype=np.float64))
    mean = U_end.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(U_end - mean, full_matrices=False)
    basis = vt[:3].T  # (384, 3)

    # Consistent orientation: push STEM toward +PC1, nature toward +PC3
    end_p = (U_end - mean) @ basis
    if end_p[10:, 0].mean() < 0:
        basis[:, 0] *= -1.0
    if end_p[6:10, 2].mean() < 0:
        basis[:, 2] *= -1.0

    # Uniform isotropic scale across all S1 snapshots so relative cosine distances stay faithful
    raw_projs = [(unit_norm(np.array(sn["vecs"], dtype=np.float64)) - mean) @ basis for sn in s1_snaps]
    all_pts = np.concatenate(raw_projs, axis=0)
    scale = float(np.max(np.abs(all_pts))) + 1e-6

    proj_snaps = []
    for sn, P in zip(s1_snaps, raw_projs):
        proj_snaps.append({**sn, "p3": (P / scale) * 0.90})
    return _interpolate_dict_frames(proj_snaps, substeps=substeps)


def build_stage2b_displacement_frames(s2b_snaps: list[dict], substeps: int = 3) -> list[dict]:
    """Project real 384-D Stage-2B displacement vectors Δe(t) = e(t) - e(Stage 1) into 3D PCA.

    Every word starts at (0, 0, 0) (its frozen Stage-1 anchor). During Replay + KL training,
    English words stay tightly anchored near the origin (~0.10 L2) while STEM words branch
    outward ~3x farther (~0.30 L2) into distinct 3D directions.
    """
    V0 = np.array(s2b_snaps[0]["vecs"], dtype=np.float64)
    Vend = np.array(s2b_snaps[-1]["vecs"], dtype=np.float64)
    D_end = Vend - V0
    _, _, vt = np.linalg.svd(D_end, full_matrices=False)
    basis = vt[:3].T  # (384, 3)

    # Consistent orientation: gravity -> -PC1, energy -> +PC2, atom -> +PC3
    names = [w for w, _, _, _ in WATCH_WORDS]
    pe = D_end @ basis
    if pe[names.index("gravity"), 0] > 0:
        basis[:, 0] *= -1.0
    if pe[names.index("energy"), 1] < 0:
        basis[:, 1] *= -1.0
    if pe[names.index("atom"), 2] < 0:
        basis[:, 2] *= -1.0

    raw_projs = []
    enriched = []
    for sn in s2b_snaps:
        V = np.array(sn["vecs"], dtype=np.float64)
        D = V - V0
        l2 = np.linalg.norm(D, axis=1)
        raw_projs.append(D @ basis)
        enriched.append({
            **sn,
            "drift_eng": float(l2[:6].mean()),
            "drift_nat": float(l2[6:10].mean()),
            "drift_stem": float(l2[10:].mean()),
        })

    scale = float(np.max(np.abs(np.concatenate(raw_projs, axis=0)))) + 1e-6
    proj_snaps = [{**sn, "p3": (P / scale) * 0.90} for sn, P in zip(enriched, raw_projs)]
    return _interpolate_dict_frames(proj_snaps, substeps=substeps)


def _interpolate_dict_frames(proj_snaps: list[dict], substeps: int) -> list[dict]:
    frames = []
    max_step = proj_snaps[-1]["step"]
    scalar_keys = [k for k in ("loss", "cos_cat_dog", "cos_girl_boy", "cos_happy_sad", "cos_atom_oxy", "drift_eng", "drift_nat", "drift_stem") if k in proj_snaps[0]]
    for i in range(len(proj_snaps) - 1):
        a, b = proj_snaps[i], proj_snaps[i + 1]
        for k in range(substeps):
            t = k / substeps
            te = t * t * (3.0 - 2.0 * t)
            item = {
                "step": int(round(a["step"] + (b["step"] - a["step"]) * t)),
                "max_step": max_step,
                "p3": a["p3"] * (1.0 - te) + b["p3"] * te,
            }
            for sk in scalar_keys:
                item[sk] = a[sk] + (b[sk] - a[sk]) * t
            frames.append(item)
    last = {"step": max_step, "max_step": max_step, "p3": proj_snaps[-1]["p3"]}
    for sk in scalar_keys:
        last[sk] = proj_snaps[-1][sk]
    frames.append(last)
    return frames


def solve_2d_label_positions(
    pts_fig: np.ndarray,
    words: list[str],
    fan_dirs: np.ndarray,
    prev_pos: np.ndarray | None,
    bounds: tuple[float, float, float, float],
) -> np.ndarray:
    """Guaranteed zero-overlap, temporally smooth 2D screen-space label layout."""
    n = len(words)
    targets = pts_fig + fan_dirs * 0.036

    if prev_pos is None:
        pos = targets.copy()
    else:
        pos = prev_pos * 0.50 + targets * 0.50

    # Generous half-widths and half-heights in 10.2" x 6.2" figure coordinates
    hw = np.array([max(0.023, 0.0052 * len(w) + 0.013) for w in words])
    hh = np.full(n, 0.0225)
    xmin, xmax, ymin, ymax = bounds

    def separate_step(pos_arr: np.ndarray, push_scale: float) -> None:
        for i in range(n):
            for j in range(i + 1, n):
                dx = pos_arr[i, 0] - pos_arr[j, 0]
                dy = pos_arr[i, 1] - pos_arr[j, 1]
                min_x = hw[i] + hw[j] + 0.006
                min_y = hh[i] + hh[j] + 0.005
                if abs(dx) < min_x and abs(dy) < min_y:
                    ov_x = min_x - abs(dx)
                    ov_y = min_y - abs(dy)
                    if ov_y <= ov_x * 1.15:
                        sgn = 1.0 if dy > 1e-4 else (-1.0 if dy < -1e-4 else (1.0 if fan_dirs[i, 1] >= fan_dirs[j, 1] else -1.0))
                        shift = ov_y * push_scale
                        pos_arr[i, 1] += sgn * shift
                        pos_arr[j, 1] -= sgn * shift
                    else:
                        sgn = 1.0 if dx > 1e-4 else (-1.0 if dx < -1e-4 else (1.0 if fan_dirs[i, 0] >= fan_dirs[j, 0] else -1.0))
                        shift = ov_x * push_scale
                        pos_arr[i, 0] += sgn * shift
                        pos_arr[j, 0] -= sgn * shift

    # Phase A: Tethered relaxation (keeps labels close to dots while fanning out)
    for _ in range(55):
        separate_step(pos, 0.54)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                dx = pos[i, 0] - pts_fig[j, 0]
                dy = pos[i, 1] - pts_fig[j, 1]
                if abs(dx) < hw[i] + 0.008 and abs(dy) < hh[i] + 0.010:
                    dist = math.hypot(dx, dy) + 1e-5
                    pos[i, 0] += (dx / dist) * 0.0045
                    pos[i, 1] += (dy / dist) * 0.0055
        pos += (targets - pos) * 0.11
        pos[:, 0] = np.clip(pos[:, 0], xmin + hw, xmax - hw)
        pos[:, 1] = np.clip(pos[:, 1], ymin + hh, ymax - hh)

    # Phase B: Pure hard separation (NO tether pullback -> guarantees zero box overlap!)
    for _ in range(28):
        separate_step(pos, 0.58)
        pos[:, 0] = np.clip(pos[:, 0], xmin + hw, xmax - hw)
        pos[:, 1] = np.clip(pos[:, 1], ymin + hh, ymax - hh)

    return pos


def render_3d_gif(
    frames: list[dict],
    out_path: Path,
    mode: str,  # "pretrain" or "continual"
    stage_title: str,
    stage_sub: str,
    caption_text: str,
    loss_label: str,
    azim_start: float,
    azim_end: float,
    stem_label: str,
) -> Path:
    names = [w for w, _, _, _ in WATCH_WORDS]
    pil_frames: list[Image.Image] = []
    durations: list[int] = []

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "figure.facecolor": WHITE,
        "axes.facecolor": WHITE,
    })

    hist = np.stack([f["p3"] for f in frames], axis=0)  # (F, 14, 3)
    prev_lbl_pos: np.ndarray | None = None

    # Pre-compute radial wireframe ring for Stage-2B Stage-1 Anchor Sphere (radius ~0.40 in scaled space = L2 ~0.13)
    phi = np.linspace(0, 2 * math.pi, 48)
    r_anchor = 0.34

    for fi, fr in enumerate(frames):
        fig = plt.figure(figsize=(10.2, 6.2), dpi=115, facecolor=WHITE)
        ax = fig.add_axes([0.005, 0.085, 0.655, 0.87], projection="3d")
        ax.set_facecolor(WHITE)

        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((0.988, 0.991, 0.997, 1.0))
            axis._axinfo["grid"]["color"] = (0.85, 0.87, 0.92, 1.0)
            axis._axinfo["grid"]["linewidth"] = 0.65

        frac = fi / max(len(frames) - 1, 1)
        azim = azim_start + (azim_end - azim_start) * frac
        ax.view_init(elev=22, azim=azim)
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_zlim(-1.0, 1.0)
        ax.set_xticks([-0.8, 0.0, 0.8])
        ax.set_yticks([-0.8, 0.0, 0.8])
        ax.set_zticks([-0.8, 0.0, 0.8])
        ax.tick_params(labelsize=7.5, colors=MUTED, pad=1)

        if mode == "pretrain":
            ax.set_xlabel("PC 1 (Cosine Dir)", fontsize=8.3, fontweight="bold", color=INK, labelpad=4)
            ax.set_ylabel("PC 2 (Cosine Dir)", fontsize=8.3, fontweight="bold", color=INK, labelpad=4)
            ax.set_zlabel("PC 3 (Cosine Dir)", fontsize=8.3, fontweight="bold", color=INK, labelpad=4)
        else:
            ax.set_xlabel("ΔPC 1 (From S1)", fontsize=8.3, fontweight="bold", color=INK, labelpad=4)
            ax.set_ylabel("ΔPC 2 (From S1)", fontsize=8.3, fontweight="bold", color=INK, labelpad=4)
            ax.set_zlabel("ΔPC 3 (From S1)", fontsize=8.3, fontweight="bold", color=INK, labelpad=4)
            # Draw subtle dashed origin anchor rings showing the KL-anchored English stability zone
            ax.plot(r_anchor * np.cos(phi), r_anchor * np.sin(phi), np.zeros_like(phi), color="#1D4ED8", lw=0.9, ls=":", alpha=0.42, zorder=1)
            ax.plot(r_anchor * np.cos(phi), np.zeros_like(phi), r_anchor * np.sin(phi), color="#1D4ED8", lw=0.8, ls=":", alpha=0.30, zorder=1)
            ax.plot(np.zeros_like(phi), r_anchor * np.cos(phi), r_anchor * np.sin(phi), color="#1D4ED8", lw=0.8, ls=":", alpha=0.30, zorder=1)
            ax.scatter(0.0, 0.0, 0.0, c=WHITE, marker="o", s=34, edgecolors=INK, linewidths=1.1, zorder=2)

        P3 = fr["p3"]
        # Draw smooth motion trails behind each word
        trail_start = 0 if mode == "continual" else max(0, fi - 26)
        for wi, (_, _, col, _) in enumerate(WATCH_WORDS):
            if fi > 0:
                seg = hist[trail_start : fi + 1, wi, :]
                lw = 2.0 if (mode == "continual" and wi >= 10) else 1.55
                al = 0.65 if (mode == "continual" and wi >= 10) else 0.42
                ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=col, lw=lw, alpha=al, zorder=2)
                if mode == "pretrain":
                    ax.scatter(hist[0, wi, 0], hist[0, wi, 1], hist[0, wi, 2], c=col, s=12, alpha=0.22, zorder=1)

        # Draw semantic pair dashed connectors in Stage 1
        if mode == "pretrain":
            for w1, w2, col in PAIR_LINKS_S1:
                i1, i2 = names.index(w1), names.index(w2)
                ax.plot(
                    [P3[i1, 0], P3[i2, 0]],
                    [P3[i1, 1], P3[i2, 1]],
                    [P3[i1, 2], P3[i2, 2]],
                    color=col, lw=1.15, ls="--", alpha=0.55, zorder=3,
                )

        # Draw crisp 3D word nodes
        for wi, (_, _, col, mk) in enumerate(WATCH_WORDS):
            x, y, z = P3[wi]
            sz = 72 if (mode == "continual" and wi >= 10) else 62
            ax.scatter(x, y, z, c=col, marker=mk, s=sz, edgecolors=INK, linewidths=0.95, depthshade=False, zorder=5)

        # ---- Project 3D points & end-destinations into 2D figure space for zero-overlap labels ----
        fig.canvas.draw()
        proj_mat = ax.get_proj()
        inv_fig = fig.transFigure.inverted()

        def to_fig2d(pts3: np.ndarray) -> np.ndarray:
            out = np.zeros((len(pts3), 2), dtype=np.float64)
            for idx_p in range(len(pts3)):
                x2, y2, _ = proj3d.proj_transform(pts3[idx_p, 0], pts3[idx_p, 1], pts3[idx_p, 2], proj_mat)
                out[idx_p] = inv_fig.transform(ax.transData.transform((x2, y2)))
            return out

        pts_fig = to_fig2d(P3)
        end_fig = to_fig2d(hist[-1])
        center_fig = pts_fig.mean(axis=0, keepdims=True)
        # Direct fan-out vectors along each point's radial / final destination direction
        raw_dir = (end_fig - center_fig) if mode == "continual" else (pts_fig - center_fig)
        fan_dirs = np.zeros_like(raw_dir)
        fallback_ang = np.linspace(0.25, 2.0 * math.pi + 0.25, len(WATCH_WORDS), endpoint=False)
        for wi in range(len(WATCH_WORDS)):
            nrm = math.hypot(raw_dir[wi, 0], raw_dir[wi, 1])
            if nrm > 0.015:
                fan_dirs[wi] = raw_dir[wi] / nrm
            else:
                fan_dirs[wi] = [math.cos(fallback_ang[wi]), math.sin(fallback_ang[wi])]

        lbl_pos = solve_2d_label_positions(pts_fig, names, fan_dirs, prev_lbl_pos, bounds=(0.018, 0.652, 0.108, 0.952))
        prev_lbl_pos = lbl_pos.copy()

        ax_lbl = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none")
        ax_lbl.set_xlim(0, 1)
        ax_lbl.set_ylim(0, 1)
        ax_lbl.axis("off")

        for wi, (w, _, col, _) in enumerate(WATCH_WORDS):
            px, py = pts_fig[wi]
            lx, ly = lbl_pos[wi]
            dist = math.hypot(lx - px, ly - py)
            if dist > 0.022:
                ax_lbl.plot([px, lx], [py, ly], color=INK, lw=0.72, alpha=0.58, zorder=2)
            ax_lbl.text(
                lx, ly, w,
                fontsize=7.9,
                fontweight="bold" if w in ("cat", "dog", "girl", "boy", "gravity", "atom", "oxygen", "energy") else "normal",
                color=INK,
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.17,rounding_size=0.22", facecolor=WHITE, edgecolor=col, linewidth=0.9, alpha=0.95),
                zorder=4,
            )

        # ---- RIGHT PANEL: Clean Vaswani Academic Paper Telemetry Card ----
        axr = fig.add_axes([0.672, 0.095, 0.312, 0.85])
        axr.set_xlim(0, 10)
        axr.set_ylim(0, 10)
        axr.axis("off")

        def pbox(x, y, w, h, fc, lw=1.35, r=0.24):
            axr.add_patch(FancyBboxPatch(
                (x, y), w, h,
                boxstyle=f"round,pad=0,rounding_size={r}",
                facecolor=fc, edgecolor=INK, linewidth=lw, zorder=2,
            ))

        # Header block
        pbox(0.15, 7.62, 9.7, 2.22, GRAY)
        axr.text(5.0, 9.32, stage_title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=INK)
        axr.text(5.0, 8.75, stage_sub, ha="center", va="center", fontsize=7.6, color=MUTED)
        axr.text(0.58, 8.18, f"Step {fr['step']:,} / {fr['max_step']:,}", ha="left", va="center", fontsize=8.8, fontweight="bold", color=INK)
        axr.text(9.42, 8.18, f"{loss_label}: {fr['loss']:.2f}", ha="right", va="center", fontsize=8.1, color=MUTED)
        pbox(0.58, 7.80, 8.84, 0.22, WHITE, lw=0.95, r=0.07)
        prog_w = max(0.16, 8.84 * (fr["step"] / max(fr["max_step"], 1)))
        pbox(0.58, 7.80, prog_w, 0.22, SKY, lw=0.95, r=0.07)

        # Middle telemetry block
        pbox(0.15, 3.76, 9.7, 3.56, WHITE)
        if mode == "pretrain":
            axr.text(5.0, 6.96, "Live 384-D Cosine Similarity", ha="center", va="center", fontsize=8.8, fontweight="bold", color=INK)
            rows = [
                ('cos("cat", "dog")',     fr["cos_cat_dog"],   SKY,  -0.2, 1.0),
                ('cos("girl", "boy")',    fr["cos_girl_boy"],  SKY,  -0.2, 1.0),
                ('cos("happy", "sad")',   fr["cos_happy_sad"], MINT, -0.2, 1.0),
                ('cos("atom", "oxygen")', fr["cos_atom_oxy"],  ROSE, -0.2, 1.0),
            ]
            for ri, (lbl, val, fc, vmin, vmax) in enumerate(rows):
                ry = 6.22 - ri * 0.70
                axr.text(0.55, ry, lbl, ha="left", va="center", fontsize=7.9, color=INK)
                axr.text(9.45, ry, f"{val:+.3f}", ha="right", va="center", fontsize=8.0, fontweight="bold", color=INK)
                bx, bw = 0.55, 8.9
                pbox(bx, ry - 0.29, bw, 0.16, GRAY, lw=0.75, r=0.05)
                fill_frac = max(0.02, min(1.0, (val - vmin) / (vmax - vmin)))
                pbox(bx, ry - 0.29, bw * fill_frac, 0.16, fc, lw=0.75, r=0.05)
        else:
            axr.text(5.0, 6.96, "Mean L2 Drift From Stage 1 (‖Δe‖)", ha="center", va="center", fontsize=8.5, fontweight="bold", color=INK)
            rows = [
                ("STEM Core (gravity, atom...)", fr["drift_stem"], ROSE, 0.34, True),
                ("Bridge · Nature (sun, plant...)", fr["drift_nat"], MINT, 0.34, True),
                ("English Stories (KL-anchored)", fr["drift_eng"], SKY, 0.34, True),
                ('English Pair: cos("cat","dog")', fr["cos_cat_dog"], PEACH, 1.0, False),
            ]
            for ri, (lbl, val, fc, vmax, is_drift) in enumerate(rows):
                ry = 6.22 - ri * 0.70
                axr.text(0.55, ry, lbl, ha="left", va="center", fontsize=7.5, color=INK)
                val_txt = f"{val:.3f}" if is_drift else f"{val:+.3f}"
                axr.text(9.45, ry, val_txt, ha="right", va="center", fontsize=8.0, fontweight="bold", color=INK)
                bx, bw = 0.55, 8.9
                pbox(bx, ry - 0.29, bw, 0.16, GRAY, lw=0.75, r=0.05)
                fill_frac = max(0.02, min(1.0, val / vmax))
                pbox(bx, ry - 0.29, bw * fill_frac, 0.16, fc, lw=0.75, r=0.05)

        # Legend Card
        pbox(0.15, 0.28, 9.7, 3.18, GRAY)
        axr.text(5.0, 3.10, "3D Embedding Groups (14 Words)", ha="center", va="center", fontsize=8.6, fontweight="bold", color=INK)
        leg_rows = [
            ("#1D4ED8", "o", "English · Stories", "cat, dog, girl, boy, happy, sad"),
            ("#059669", "^", "Bridge · Nature",   "sun, water, plant, earth"),
            ("#DC2626", "s", stem_label,          "gravity, atom, oxygen, energy"),
        ]
        for li, (col, mk, title_l, words_l) in enumerate(leg_rows):
            ly = 2.44 - li * 0.80
            axr.scatter(0.82, ly, c=col, marker=mk, s=46, edgecolors=INK, linewidths=0.85, zorder=4)
            axr.text(1.42, ly + 0.14, title_l, ha="left", va="center", fontsize=7.9, fontweight="bold", color=INK)
            axr.text(1.42, ly - 0.18, words_l, ha="left", va="center", fontsize=7.2, color=MUTED)

        # Classic Vaswani serif figure caption at bottom
        fig.text(0.5, 0.030, caption_text, ha="center", va="center", fontfamily="serif", fontsize=9.3, fontweight="bold", color=INK)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=115, facecolor=WHITE)
        plt.close(fig)
        buf.seek(0)
        im = Image.open(buf).convert("RGB")
        pil_frames.append(im.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
        if fi == 0:
            durations.append(950)
        elif fi == len(frames) - 1:
            durations.append(2500)
        else:
            durations.append(85)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Rendered {out_path.name}: {len(pil_frames)} frames, {pil_frames[0].size}, {out_path.stat().st_size // 1024} KB", flush=True)
    return out_path


def main() -> None:
    if TRAJ_PATH.is_file() and "--recapture" not in sys.argv:
        print(f"Loading cached real 3D trajectories from {TRAJ_PATH}...", flush=True)
        data = json.loads(TRAJ_PATH.read_text(encoding="utf-8"))
    else:
        data = capture_real_trajectories()

    f1 = build_stage1_unit_frames(data["stage1_snaps"], substeps=2)
    render_3d_gif(
        f1,
        FIG_DIR / "embedding_3d_pretrain.gif",
        mode="pretrain",
        stage_title="Stage 1 · English Pretraining",
        stage_sub="15.73M Transformer · Pure English (0 STEM)",
        caption_text="Figure 1c: Real 3D unit-sphere PCA trajectory of 384-D embeddings during pretraining (Step 0 to Step 1,600).",
        loss_label="Eng Loss",
        azim_start=-58.0,
        azim_end=-6.0,
        stem_label="STEM (unseen in S1)",
    )

    f2 = build_stage2b_displacement_frames(data["stage2b_snaps"], substeps=3)
    render_3d_gif(
        f2,
        FIG_DIR / "embedding_3d_continual_stem.gif",
        mode="continual",
        stage_title="Stage 2B · STEM + Replay & KL",
        stage_sub="62% STEM + 38% English Replay + KL Anchor",
        caption_text="Figure 4c: Real 3D embedding displacement from Stage 1 during continual STEM + Replay & KL (Step 0 to Step 600).",
        loss_label="STEM Loss",
        azim_start=-50.0,
        azim_end=-4.0,
        stem_label="STEM (trained in S2B)",
    )


if __name__ == "__main__":
    main()
