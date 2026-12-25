"""Bissolux-Style Pure Text-Free Cover Asset Manager.

Manages the 6 clean 16:9 editorial cover artworks (`teacher/assets/covers/*.png`):
  - course_cover.png  (6-layer frosted-glass stack)
  - lesson0_cover.png (Token prisms -> cobalt/violet crystal constellations)
  - lesson1_cover.png (Stepped triangular causal prism -> vertical louver gates)
  - lesson2_cover.png (Scattered cubes -> aligned cobalt/violet architectural columns)
  - lesson3_cover.png (Cobalt & violet glass ribbons weaving around a frosted anchor)
  - lesson4_cover.png (Veiled left blocks -> illuminated right blocks + crystal lens)

Design rule: Covers are ALWAYS pure, text-free Bissolux architectural studio artwork
(porcelain white #F8FAFF, frosted glass, Bissolux cobalt #245BF1, periwinkle violet #6D5CE7).
Never stamp text, badges, or overlays onto cover images.
"""
from __future__ import annotations

import base64
import io
from pathlib import Path

from PIL import Image

SRC_DIR = Path(__file__).resolve().parent
TEACHER_DIR = SRC_DIR.parent
ASSETS_DIR = TEACHER_DIR / "assets"
COVERS_DIR = ASSETS_DIR / "covers"

COVER_ITEMS = [
    {"id": "course", "filename": "course_cover.png",  "label": "Course Hero Cover"},
    {"id": "0",      "filename": "lesson0_cover.png", "label": "Lesson 0 · Tokens & Embeddings"},
    {"id": "1",      "filename": "lesson1_cover.png", "label": "Lesson 1 · 6-Layer Forward Pass"},
    {"id": "2",      "filename": "lesson2_cover.png", "label": "Lesson 2 · Pretraining"},
    {"id": "3",      "filename": "lesson3_cover.png", "label": "Lesson 3 · Continual Replay + KL"},
    {"id": "4",      "filename": "lesson4_cover.png", "label": "Lesson 4 · Post-Training (SFT)"},
]


def list_existing_covers() -> list[Path]:
    paths: list[Path] = []
    for item in COVER_ITEMS:
        p = COVERS_DIR / item["filename"]
        if p.is_file():
            paths.append(p)
    return paths


def get_cover_data_uris(max_w: int = 960, quality: int = 84) -> dict[str, str]:
    """Encode all pure text-free cover PNGs as offline JPEG data URIs for zero-CORS Chrome display."""
    uris: dict[str, str] = {}
    for item in COVER_ITEMS:
        p = COVERS_DIR / item["filename"]
        if not p.is_file():
            continue
        im = Image.open(p).convert("RGB")
        if im.width > max_w:
            nh = int(round(max_w * im.height / im.width))
            im = im.resize((max_w, nh), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        uris[item["id"]] = f"data:image/jpeg;base64,{b64}"
    return uris


if __name__ == "__main__":
    found = list_existing_covers()
    print(f"Verified {len(found)}/{len(COVER_ITEMS)} pure text-free Bissolux cover PNGs in {COVERS_DIR}:")
    for p in found:
        im = Image.open(p)
        print(f"  - {p.name:18s} {im.size} ({p.stat().st_size // 1024} KB)")
