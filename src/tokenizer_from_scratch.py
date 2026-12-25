"""How to Build a Byte-Pair Encoding (BPE) Tokenizer From Scratch — Two Ways.

Run this file directly to learn modern LLM tokenization step by step:
  python src/tokenizer_from_scratch.py

Part 1 — Pure Python BPE (~60 lines, zero external libraries):
  - Starts from raw UTF-8 bytes (token IDs 0..255).
  - Repeatedly counts every adjacent pair of token IDs and merges the most frequent pair
    into a new token ID (256, 257, ...).
  - Implements exact `encode(text)` and `decode(ids)` with lossless UTF-8 round-trip.

Part 2 — Production ByteLevel BPE (`tokenizers` library, used by GPT / Llama / Qwen):
  - Demonstrates the exact Rust-backed ByteLevel BPE setup used in `src/dataset.py` to train
    our 4,096-token vocabulary (`data/tokenizer.json`).
  - Inspects special tokens, learned merge rules, and live tokenization on English & STEM text.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path


# =============================================================================
# PART 1: Pure-Python Byte-Level BPE From Scratch (Zero Dependencies!)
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
        # Base vocabulary: every possible raw byte 0..255 maps to itself
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        # Ordered list of merge rules: ((id_a, id_b), new_id)
        self.merges: list[tuple[tuple[int, int], int]] = []

    def train(self, text: str, num_merges: int = 24, verbose: bool = True) -> None:
        ids = list(text.encode("utf-8"))
        if verbose:
            print(f"[Part 1 · Pure Python BPE] Starting bytes: {len(ids)} tokens (vocab = 256)")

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
            print(f"  Compressed corpus: {len(text.encode('utf-8'))} bytes -> {len(ids)} tokens (vocab = {len(self.vocab)})")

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
# PART 2: Fast Production ByteLevel BPE (`tokenizers` library, 4,096 vocab)
# =============================================================================

def train_production_bpe_demo(corpus: list[str], vocab_size: int = 512):
    """Exact HuggingFace `tokenizers` pattern used by `src/dataset.py`."""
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
    return tok


def inspect_course_tokenizer() -> None:
    """Load and inspect this course's real 4,096-token `data/tokenizer.json`."""
    from tokenizers import Tokenizer

    tok_path = Path(__file__).resolve().parent.parent / "data" / "tokenizer.json"
    if not tok_path.is_file():
        print(f"\n[Part 2] {tok_path} not found yet — run `python src/dataset.py` to build it.")
        return

    tok = Tokenizer.from_file(str(tok_path))
    print(f"\n[Part 2 · Production ByteLevel BPE] Loaded `{tok_path.name}` (vocab_size = {tok.get_vocab_size():,})")
    for sp in ["<|eos|>", "<|pad|>", "Question:", "Answer:"]:
        print(f"  special token {sp:12s} -> ID {tok.token_to_id(sp)}")

    samples = [
        "The cat sat on the warm mat.",
        "Photosynthesis turns sunlight into oxygen.",
        "Gravity pulls Earth around the Sun.",
        "Question: What is an atom? Answer:",
    ]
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
    ap = argparse.ArgumentParser(description="Learn & run Byte-Pair Encoding (BPE) tokenization from scratch")
    ap.add_argument("--merges", type=int, default=24, help="Number of BPE merges for Part 1 demo")
    ap.add_argument("--train-demo", action="store_true", help="Also train a quick 512-vocab HuggingFace BPE demo")
    args = ap.parse_args()

    # Part 1: Pure Python BPE walkthrough
    sample_corpus = (
        "The cat sat on the warm mat. The dog sat on the warm mat. "
        "The little cat and the little dog ran across the sunny park. "
        "Plants use sunlight and water during photosynthesis to make oxygen. "
        "Gravity pulls Earth around the Sun. An atom has protons and electrons. "
    ) * 4

    bpe = MinimalByteBPE()
    bpe.train(sample_corpus, num_merges=args.merges, verbose=True)

    probe = "The little cat saw sunlight."
    ids = bpe.encode(probe)
    decoded = bpe.decode(ids)
    pieces = [bpe.vocab[i].decode("utf-8", errors="replace") for i in ids]
    print(f"\n  Round-trip test on {probe!r}:")
    print(f"    Tokens ({len(ids)}): {pieces}")
    print(f"    IDs          : {ids}")
    print(f"    Decoded OK   : {decoded == probe}")

    # Part 2: Inspect the real 4,096-vocab tokenizer used by all 5 course checkpoints
    inspect_course_tokenizer()

    if args.train_demo:
        demo_tok = train_production_bpe_demo([sample_corpus], vocab_size=320)
        enc = demo_tok.encode(probe)
        print(f"[Train Demo] Trained temporary 320-vocab ByteLevel BPE -> {probe!r} -> {enc.ids}")


if __name__ == "__main__":
    main()
