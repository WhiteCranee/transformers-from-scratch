"""Side-by-Side 5-Stage Checkpoint Comparison CLI.

Type any English prompt or STEM question and compare all 5 trained checkpoints live:
  0. step0_random         (Untrained random initialization)
  1. stage1_english       (Pretrained on pure English only — zero STEM)
  2. stage2a_stem_naive   (Isolated STEM fine-tuning — learns STEM, forgets English)
  3. stage2b_stem_clean   (STEM + English replay + KL anchor — retains both)
  4. stage3_posttrain_sft (Completion-only SFT Q&A model)

Usage:
  python src/chat_compare.py --qa "What is photosynthesis?"
  python src/chat_compare.py --prompt "Once upon a time, a little cat"
  python src/chat_compare.py --interactive
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

SRC_DIR = Path(__file__).resolve().parent
TEACHER_DIR = SRC_DIR.parent
DATA_DIR = TEACHER_DIR / "data"
CKPT_DIR = TEACHER_DIR / "checkpoints"

sys.path.insert(0, str(SRC_DIR))
from model import TeacherConfig, TeacherGPT

STAGE_FILES = [
    ("Step 0 · Random Noise", CKPT_DIR / "step0_random.pt"),
    ("Stage 1 · English-Only Pretrain", CKPT_DIR / "stage1_english.pt"),
    ("Stage 2A · Naive STEM (Forgets Eng)", CKPT_DIR / "stage2a_stem_naive.pt"),
    ("Stage 2B · Clean Eng+STEM Base", CKPT_DIR / "stage2b_stem_clean.pt"),
    ("Stage 3 · Post-Trained Q&A (SFT)", CKPT_DIR / "stage3_posttrain_sft.pt"),
]


def load_all_models(dev: torch.device) -> tuple[Tokenizer, int, list[tuple[str, TeacherGPT]]]:
    meta = json.loads((DATA_DIR / "dataset_meta.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(DATA_DIR / "tokenizer.json"))
    cfg = TeacherConfig(vocab_size=meta["vocab_size"], d_model=384, n_layers=6, n_heads=6, d_ffn=1536, max_seq_len=256)
    loaded = []
    for label, path in STAGE_FILES:
        if not path.is_file():
            continue
        m = TeacherGPT(cfg).to(dev)
        m.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
        m.eval()
        loaded.append((label, m))
    return tok, meta["eos_id"], loaded


def run_prompt(prompt: str, tok: Tokenizer, eos_id: int, models: list[tuple[str, TeacherGPT]], max_new: int = 64) -> None:
    pids = tok.encode(prompt).ids
    print(f"\n=== Prompt: {prompt!r} ===")
    for label, m in models:
        gids = m.generate(pids, max_new=max_new, temp=0.0, eos_id=eos_id)
        out = tok.decode(gids).replace("\n", " ").strip()
        print(f"  [{label:36s}] {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare all 5 TeacherGPT checkpoints side by side")
    ap.add_argument("--prompt", type=str, default=None, help="Raw text completion prompt")
    ap.add_argument("--qa", type=str, default=None, help="Question formatted as `Question: ...\\nAnswer:`")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()

    dev = (
        torch.device("cuda")
        if torch.cuda.is_available()
        else (torch.device("mps") if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else torch.device("cpu"))
    )
    tok, eos_id, models = load_all_models(dev)
    if not models:
        print(
            f"No checkpoint files found in {CKPT_DIR}.\n"
            "Download the 5 pretrained checkpoints from the GitHub Release (v1.0.0) into `checkpoints/`,\n"
            "or train them locally from scratch with:\n"
            "  python src/train_all_stages.py && python src/polish_stage3_sft.py"
        )
        return
    print(f"Loaded {len(models)} checkpoints on {dev} (~{len(models)*60} MB total).")

    if args.qa:
        run_prompt(f"Question: {args.qa.strip()}\nAnswer:", tok, eos_id, models, args.max_new)
        return
    if args.prompt:
        run_prompt(args.prompt, tok, eos_id, models, args.max_new)
        return
    if args.interactive:
        print("Type a question (or prefix with `raw:` for raw text completion). Type `/quit` to exit.")
        while True:
            try:
                line = input("\nAsk> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line or line == "/quit":
                break
            if line.startswith("raw:"):
                run_prompt(line[4:].strip(), tok, eos_id, models, args.max_new)
            else:
                run_prompt(f"Question: {line}\nAnswer:", tok, eos_id, models, args.max_new)
        return

    ap.print_help()


if __name__ == "__main__":
    main()
