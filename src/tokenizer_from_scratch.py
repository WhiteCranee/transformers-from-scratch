"""Hands-On Lab 0: Build a Byte-Pair Encoding (BPE) Tokenizer From Scratch.

Designed as a clean, runnable student lab with three modes:

  1. Default Lab (reads `data/sample_corpus.txt` + inspects `data/tokenizer.json`):
       python src/tokenizer_from_scratch.py

  2. Train on ANY `.txt` file you create or upload (saves a reusable JSON tokenizer):
       python src/tokenizer_from_scratch.py --text-file data/sample_corpus.txt --vocab-size 512 --save-out data/my_bpe.json

  3. Stream real texts straight from Hugging Face (`roneneldan/TinyStories` + `allenai/sciq`):
       python src/tokenizer_from_scratch.py --from-huggingface --vocab-size 1024 --save-out data/hf_demo_bpe.json

  4. Test your own sentence against the tokenizer:
       python src/tokenizer_from_scratch.py --text "Photosynthesis turns sunlight into oxygen."

Part 1 — Pure Python Byte-Level BPE (~60 lines, zero external libraries):
  - Starts from raw UTF-8 bytes (token IDs 0..255).
  - Counts every adjacent pair of token IDs and merges the most frequent pair into a new ID.
  - Implements exact `encode(text)` and `decode(ids)` with lossless UTF-8 round-trip.

Part 2 — Production ByteLevel BPE (`huggingface/tokenizers`, used by GPT / Llama / Qwen):
  - Trains a fast Rust-backed ByteLevel BPE tokenizer on a `.txt` file or Hugging Face datasets.
  - Inspects special tokens (`<|eos|>`, `<|pad|>`, `Question:`, `Answer:`) and live token IDs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_DIR / "data"
DEFAULT_SAMPLE_TXT = DATA_DIR / "sample_corpus.txt"
COURSE_TOK_PATH = DATA_DIR / "tokenizer.json"


# =============================================================================
# PART 1: Pure-Python Byte-Level BPE From Scratch (Zero External Dependencies)
# =============================================================================

def count_adjacent_pairs(ids: list[int]) -> Counter[tuple[int, int]]:
    """Count how often each neighboring token pair (a, b) appears in the sequence."""
    counts: Counter[tuple[int, int]] = Counter()
    for a, b in zip(ids, ids[1:]):
        counts[(a, b)] += 1
    return counts


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of `pair` with `new_id`."""
    out: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i + 1 < n and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class MinimalByteBPE:
    """Educational 100% transparent Byte-Level BPE tokenizer written in pure Python."""

    def __init__(self) -> None:
        # Base vocabulary: every possible raw UTF-8 byte 0..255 maps to itself
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        # Ordered merge rules learned during training: ((id_a, id_b), new_id)
        self.merges: list[tuple[tuple[int, int], int]] = []

    def train(self, text: str, num_merges: int = 32, verbose: bool = True) -> None:
        ids = list(text.encode("utf-8"))
        if verbose:
            print(f"[Part 1 · Pure Python BPE] Starting bytes: {len(ids):,} tokens (base vocab = 256)")

        for step in range(num_merges):
            counts = count_adjacent_pairs(ids)
            if not counts:
                break
            best_pair, freq = counts.most_common(1)[0]
            if freq < 2:
                break
            new_id = 256 + step
            ids = merge_pair(ids, best_pair, new_id)
            self.merges.append((best_pair, new_id))
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            if verbose and (step < 10 or step == num_merges - 1):
                piece = self.vocab[new_id].decode("utf-8", errors="replace")
                print(f"  merge {step + 1:2d}: {best_pair} -> ID {new_id:3d} ({piece!r}, count={freq})")

        if verbose:
            raw_len = len(text.encode("utf-8"))
            ratio = raw_len / max(len(ids), 1)
            print(
                f"  Compressed text: {raw_len:,} bytes -> {len(ids):,} tokens "
                f"({ratio:.2f}x compression, vocab = {len(self.vocab)})"
            )

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        # Apply learned merges strictly in training order
        for pair, new_id in self.merges:
            ids = merge_pair(ids, pair, new_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")


# =============================================================================
# PART 2: Production ByteLevel BPE (`huggingface/tokenizers`)
# =============================================================================

def train_production_bpe(corpus: list[str], vocab_size: int = 512, save_out: Path | None = None):
    """Exact Hugging Face `tokenizers` setup used by `src/dataset.py`."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|eos|>", "<|pad|>", "Question:", "Answer:"],
    )
    tok.train_from_iterator(corpus, trainer=trainer)
    if save_out is not None:
        save_out.parent.mkdir(parents=True, exist_ok=True)
        tok.save(str(save_out))
        print(f"  Saved trained ByteLevel BPE tokenizer -> {save_out} (vocab = {tok.get_vocab_size():,})")
    return tok


def load_hf_demo_corpus(limit_per_dataset: int = 300) -> list[str]:
    """Stream clean English + STEM samples directly from Hugging Face Hub."""
    from datasets import load_dataset

    print(
        f"\n[Hugging Face Hub] Streaming {limit_per_dataset} English stories (`roneneldan/TinyStories`) "
        f"+ {limit_per_dataset} STEM passages (`allenai/sciq`)..."
    )
    lines: list[str] = []
    ds_eng = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    for row in ds_eng:
        txt = (row.get("text") or "").strip()
        if len(txt) >= 60:
            lines.append(txt)
            if len(lines) >= limit_per_dataset:
                break

    ds_stem = load_dataset("allenai/sciq", split="train")
    added = 0
    for row in ds_stem:
        sup = (row.get("support") or "").strip()
        q = (row.get("question") or "").strip()
        a = (row.get("correct_answer") or "").strip()
        if sup and q and a:
            lines.append(f"{sup} Question: {q} Answer: {a}")
            added += 1
            if added >= limit_per_dataset:
                break
    print(f"  Loaded {len(lines):,} real passages from Hugging Face.")
    return lines


def print_tokenization_samples(tok, label: str, samples: list[str]) -> None:
    print(f"\n[{label}] vocab_size = {tok.get_vocab_size():,}")
    for sp in ["<|eos|>", "<|pad|>", "Question:", "Answer:"]:
        tid = tok.token_to_id(sp)
        if tid is not None:
            print(f"  special token {sp:12s} -> ID {tid}")

    print("\n  Live tokenization examples:")
    for s in samples:
        enc = tok.encode(s)
        pieces = [tok.decode([i], skip_special_tokens=False) for i in enc.ids]
        decoded = tok.decode(enc.ids, skip_special_tokens=False)
        print(f"    Text   : {s!r}")
        print(f"    Pieces : {pieces}")
        print(f"    IDs    : {enc.ids}")
        print(f"    Decode : {decoded!r}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Lab 0: Build and inspect a Byte-Level BPE tokenizer from scratch")
    ap.add_argument("--text-file", type=Path, default=None, help="Path to any UTF-8 .txt file to train BPE on")
    ap.add_argument("--from-huggingface", action="store_true", help="Stream real English + STEM texts from Hugging Face Hub")
    ap.add_argument("--merges", type=int, default=32, help="Number of merges for Part 1 pure-Python BPE")
    ap.add_argument("--vocab-size", type=int, default=512, help="Target vocabulary size when training Part 2 BPE")
    ap.add_argument("--save-out", type=Path, default=None, help="Optional output path for the newly trained JSON tokenizer")
    ap.add_argument("--text", type=str, default=None, help="Optional custom sentence to tokenize live")
    ap.add_argument("--train-demo", action="store_true", help="Also train a quick production ByteLevel BPE on the loaded text")
    args = ap.parse_args()

    # Load clean text from user --text-file, default data/sample_corpus.txt, or fallback
    src_path = args.text_file or (DEFAULT_SAMPLE_TXT if DEFAULT_SAMPLE_TXT.is_file() else None)
    if src_path is not None:
        if not src_path.is_file():
            raise FileNotFoundError(f"Text file not found: {src_path}")
        raw_text = src_path.read_text(encoding="utf-8")
        print(f"[Input Text] Loaded `{src_path}` ({len(raw_text):,} chars)")
    else:
        raw_text = (
            "The cat sat on the warm mat. The dog sat on the warm mat. "
            "Plants use sunlight and water during photosynthesis to make oxygen. "
            "Gravity pulls Earth around the Sun. An atom has protons and electrons. "
        ) * 4

    # Part 1: Pure Python BPE walkthrough on the loaded text
    bpe = MinimalByteBPE()
    bpe.train(raw_text, num_merges=args.merges, verbose=True)

    probe = args.text or "The little cat saw sunlight."
    ids = bpe.encode(probe)
    decoded = bpe.decode(ids)
    pieces = [bpe.vocab[i].decode("utf-8", errors="replace") for i in ids]
    print(f"\n  Pure-Python round-trip test on {probe!r}:")
    print(f"    Tokens ({len(ids)}): {pieces}")
    print(f"    IDs          : {ids}")
    print(f"    Decoded OK   : {decoded == probe}")

    samples = [
        "The cat sat on the warm mat.",
        "Photosynthesis turns sunlight into oxygen.",
        "Gravity pulls Earth around the Sun.",
        "Question: What is an atom? Answer:",
    ]
    if args.text and args.text not in samples:
        samples.append(args.text)

    # Part 2A: Train a fresh production ByteLevel BPE from Hugging Face or the student's .txt file
    if args.from_huggingface:
        hf_lines = load_hf_demo_corpus(limit_per_dataset=300)
        hf_tok = train_production_bpe(hf_lines, vocab_size=args.vocab_size, save_out=args.save_out)
        print_tokenization_samples(hf_tok, "Part 2 · Trained Live From Hugging Face Hub", samples)
    elif args.text_file is not None or args.save_out is not None or args.train_demo:
        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        custom_tok = train_production_bpe(lines, vocab_size=args.vocab_size, save_out=args.save_out)
        print_tokenization_samples(custom_tok, "Part 2 · Trained From Local .txt File", samples)

    # Part 2B: Inspect this course's full 4,096-token vocabulary trained on TinyStories + SciQ
    if COURSE_TOK_PATH.is_file():
        from tokenizers import Tokenizer

        course_tok = Tokenizer.from_file(str(COURSE_TOK_PATH))
        print_tokenization_samples(
            course_tok,
            "Part 2 · Course 4,096-Token Tokenizer (data/tokenizer.json)",
            samples,
        )
    else:
        print(f"\n[Course Tokenizer] {COURSE_TOK_PATH} not found — run `python src/dataset.py` to build it from Hugging Face.")


if __name__ == "__main__":
    main()
