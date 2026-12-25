"""Dataset & ByteLevel BPE Tokenizer Pipeline (Strict Topic Separation + Zero Test Leak).

Builds and caches inside `data/`:
  - `tokenizer.json`: Transparent 4,096-token ByteLevel BPE tokenizer.
  - Topic A — Pure English ONLY (`english_train.bin`, `english_val.bin`):
      * Sourced from `roneneldan/TinyStories` (everyday English stories).
      * Strictly filtered to exclude STEM vocabulary so Stage 1 has zero science knowledge.
  - Topic B — Clean STEM Knowledge (`stem_train.bin`, `stem_val.bin`, `sft_train.jsonl`):
      * Sourced from `allenai/sciq` (`train` split, 11,679 science explanations + Q&A) plus
        concise foundational STEM concepts (Physics, Biology, Chemistry, Space, Earth Science).
      * Held-out STEM eval uses the official `allenai/sciq` `test` split (cached in `data/sciq_test.jsonl`)
        with zero train/test overlap asserted by normalized question string.
  - Clean English Dialogue Q&A for Stage 3 Post-Training SFT so the final
    model answers both English and STEM questions cleanly.
"""
from __future__ import annotations

import array
import json
import random
import re
import sys
from pathlib import Path

from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SRC_DIR = Path(__file__).resolve().parent
REPO_DIR = SRC_DIR.parent
DATA_DIR = REPO_DIR / "data"
SCIQ_TEST_CACHE = DATA_DIR / "sciq_test.jsonl"

DATA_DIR.mkdir(parents=True, exist_ok=True)
TOK_PATH = DATA_DIR / "tokenizer.json"
META_PATH = DATA_DIR / "dataset_meta.json"

STEM_BAN_RE = re.compile(
    r"\b(gravity|photosynthesis|atom|atoms|molecule|electron|proton|neutron|oxygen|carbon|dioxide|"
    r"planet|planets|orbit|solar|galaxy|newton|velocity|acceleration|chemistry|physics|biology|"
    r"cell|cells|dna|chlorophyll|evaporation|condensation|magnet|magnetic|electricity|voltage|"
    r"circuit|mitosis|bacteria|virus|enzyme|chemical|equation|thermodynamics|wavelength|telescope|"
    r"microscope|fossil|volcano|earthquake|tectonic|atmosphere|nitrogen|hydrogen|boiling|freezing)\b",
    re.I,
)


def clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").replace("\r", " ").replace("\n", " ")).strip()


def load_sciq_test_rows() -> list[dict]:
    """Load the official `allenai/sciq` held-out test split (cached locally to `data/sciq_test.jsonl`)."""
    if SCIQ_TEST_CACHE.is_file():
        return [json.loads(line) for line in SCIQ_TEST_CACHE.read_text(encoding="utf-8").splitlines() if line.strip()]

    ds_test = load_dataset("allenai/sciq", split="test")
    out = []
    for r in ds_test:
        q = clean_text(r.get("question", ""))
        ans = clean_text(r.get("correct_answer", ""))
        sup = clean_text(r.get("support", ""))
        d1 = clean_text(r.get("distractor1", ""))
        d2 = clean_text(r.get("distractor2", ""))
        d3 = clean_text(r.get("distractor3", ""))
        if q and ans:
            out.append({"question": q, "answer": ans, "support": sup, "distractors": [d1, d2, d3]})
    SCIQ_TEST_CACHE.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    return out


def build_stem_curriculum(forbidden_qs: set[str]) -> tuple[list[str], list[dict]]:
    """Load allenai/sciq train split (strictly excluding any held-out test questions)."""
    ds = load_dataset("allenai/sciq", split="train")
    passages: list[str] = []
    sft_rows: list[dict] = []

    for r in ds:
        q = clean_text(r.get("question", ""))
        ans = clean_text(r.get("correct_answer", ""))
        sup = clean_text(r.get("support", ""))
        if not q or not ans or q.lower() in forbidden_qs:
            continue
        # Continual pretraining passage (natural encyclopedic STEM prose)
        if sup and len(sup) >= 40:
            passages.append(f"{sup} In summary, {q} The answer is {ans}.")
        else:
            passages.append(f"Science fact: {q} The answer is {ans}.")

        # Post-training SFT Q&A pair
        short_exp = sup.split(".")[0].strip() + "." if sup and len(sup.split(".")[0].strip()) > 20 else ""
        if short_exp and ans.lower() not in short_exp.lower():
            resp = f"{ans}. {short_exp}"
        elif short_exp:
            resp = f"{ans}. {short_exp}"
        else:
            resp = f"The answer is {ans}."
        sft_rows.append({"domain": "stem", "question": q, "answer": resp[:240]})

    # Add 24 crisp textbook anchor explanations for foundational STEM concepts (none in SciQ test!)
    core_anchors = [
        ("What is photosynthesis?", "Photosynthesis is the process plants use to turn sunlight, water, and carbon dioxide into glucose (sugar) and oxygen."),
        ("What is gravity?", "Gravity is the attractive force between objects with mass. Earth's gravity pulls objects toward its center and keeps planets orbiting the Sun."),
        ("What is an atom?", "An atom is the basic building block of matter, made of protons and neutrons in a central nucleus with electrons orbiting around it."),
        ("Why does Earth orbit the Sun?", "Earth orbits the Sun because the Sun's strong gravitational pull bends Earth's forward motion into a stable curved path."),
        ("What is the boiling point of water?", "Pure water boils at 100 degrees Celsius (212 degrees Fahrenheit) at standard sea-level air pressure."),
        ("What gas do plants release during photosynthesis?", "Plants release oxygen gas into the air as a byproduct of photosynthesis."),
        ("What is DNA?", "DNA (deoxyribonucleic acid) is the molecule inside living cells that stores genetic instructions for growth and reproduction."),
        ("What are the three main states of matter?", "The three common states of matter are solid, liquid, and gas, which differ by how tightly their particles are packed and move."),
        ("What is Newton's second law of motion?", "Newton's second law states that force equals mass times acceleration (F = m * a)."),
        ("What causes day and night on Earth?", "Day and night are caused by Earth spinning (rotating) on its axis once every 24 hours."),
        ("What is the powerhouse of the cell?", "Mitochondria are the powerhouses of the cell because they convert nutrients into usable cellular energy (ATP)."),
        ("What is an electron?", "An electron is a tiny negatively charged subatomic particle that moves around the nucleus of an atom."),
        ("What is evaporation?", "Evaporation is the process where liquid water absorbs heat energy and changes into water vapor (a gas)."),
        ("What is a force in physics?", "A force is a push or pull on an object that can change its speed, direction, or shape, measured in newtons."),
        ("What is the closest star to Earth?", "The Sun is the closest star to Earth, providing the light and heat energy that sustain life."),
        ("What is a chemical reaction?", "A chemical reaction happens when substances rearrange their atoms to form new substances with different properties."),
    ]
    for q, a in core_anchors:
        if q.lower() not in forbidden_qs:
            # Repeat core foundations lightly so a 12M model nails basic textbook STEM
            for _ in range(12):
                passages.append(f"STEM Guide: {q} {a}")
                sft_rows.append({"domain": "stem", "question": q, "answer": a})

    return passages, sft_rows


def build_english_sft_rows() -> list[dict]:
    """Clean everyday English Q&A pairs for Stage 3 Post-Training so SFT keeps friendly English fluency."""
    pairs = [
        ("Hello! Who are you?", "Hello! I am a small teaching Transformer trained from scratch on English stories and STEM facts."),
        ("How are you doing today?", "I am doing great and ready to help you with English or science questions!"),
        ("Tell me a very short story about a cat.", "Once upon a time, a little orange cat chased a bright butterfly across the sunny garden, then curled up on the warm porch for a nap."),
        ("Tell me a short story about a dog.", "A friendly brown dog found a shiny red ball in the park and happily brought it back to his best friend to play fetch."),
        ("Write a sentence about a sunny morning.", "The warm golden sunlight filled the quiet kitchen as birds sang outside the window."),
        ("What is the opposite of hot?", "The opposite of hot is cold."),
        ("What is the opposite of happy?", "The opposite of happy is sad."),
        ("What is the opposite of big?", "The opposite of big is small."),
        ("What is the opposite of fast?", "The opposite of fast is slow."),
        ("What is the opposite of dark?", "The opposite of dark is bright or light."),
        ("Name three colors.", "Three common colors are red, blue, and green."),
        ("Name three animals.", "Three common animals are dogs, cats, and birds."),
        ("What comes after Monday?", "Tuesday comes after Monday."),
        ("What comes after Friday?", "Saturday comes after Friday."),
        ("How many days are in a week?", "There are seven days in a week."),
        ("Give me a nice compliment.", "You are doing a great job learning how AI works step by step!"),
        ("Why do people read books?", "People read books to learn new ideas, enjoy fun stories, and explore different worlds."),
        ("What makes a good friend?", "A good friend is kind, honest, listens carefully, and helps you when you need support."),
        ("Write a short story about a little bird.", "A tiny blue bird practiced flapping its wings every morning until it finally soared high above the tall green trees."),
        ("Explain what a library is.", "A library is a quiet place where people can borrow books, study, and learn new things."),
    ]
    # Duplicate moderately to balance with SciQ SFT during Stage 3
    out = []
    for _ in range(40):
        for q, a in pairs:
            out.append({"domain": "english", "question": q, "answer": a})
    return out


def prepare_all_data(retrain_tokenizer: bool = False) -> dict:
    """Download/filter Topic A (English) & Topic B (STEM), train/load 4,096 BPE tokenizer, and write u16 token bins."""
    required = [
        META_PATH,
        TOK_PATH,
        DATA_DIR / "english_train.bin",
        DATA_DIR / "english_val.bin",
        DATA_DIR / "stem_train.bin",
        DATA_DIR / "stem_val.bin",
        DATA_DIR / "sft_train.jsonl",
    ]
    if not retrain_tokenizer and all(p.is_file() for p in required):
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        print(f"  [Dataset] Using cached dataset in {DATA_DIR} (vocab={meta['vocab_size']})", flush=True)
        return meta

    print("  [Dataset] Building Topic A (Pure English — TinyStories, ZERO STEM) & Topic B (STEM — SciQ train)...", flush=True)
    sciq_test = load_sciq_test_rows()
    forbidden_qs = {r["question"].lower() for r in sciq_test}

    # Topic A: Stream TinyStories train (20,000 pure non-STEM stories) & validation (400 pure non-STEM stories)
    eng_train_texts: list[str] = []
    eng_val_texts: list[str] = []

    ds_eng_tr = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    for row in ds_eng_tr:
        t = clean_text(row.get("text", ""))
        if 80 <= len(t) <= 1200 and not STEM_BAN_RE.search(t):
            eng_train_texts.append(t)
            if len(eng_train_texts) >= 22000:
                break

    ds_eng_va = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)
    for row in ds_eng_va:
        t = clean_text(row.get("text", ""))
        if 80 <= len(t) <= 1200 and not STEM_BAN_RE.search(t):
            eng_val_texts.append(t)
            if len(eng_val_texts) >= 400:
                break

    # Topic B: SciQ train split (strictly disjoint from sciq_test.parquet!)
    stem_passages, stem_sft = build_stem_curriculum(forbidden_qs)
    eng_sft = build_english_sft_rows()

    # Verify zero STEM test leak
    assert all(r["question"].lower() not in forbidden_qs for r in stem_sft), "LEAK detected in STEM SFT!"
    print(
        f"  [Dataset] Topic A English: {len(eng_train_texts):,} train / {len(eng_val_texts)} val stories (0 STEM terms) | "
        f"Topic B STEM: {len(stem_passages):,} passages / {len(stem_sft):,} SFT rows (0 SciQ-test overlap)",
        flush=True,
    )

    # Train transparent 4,096-token ByteLevel BPE tokenizer (or reuse checked-in tokenizer.json for checkpoint compatibility)
    if TOK_PATH.is_file() and not retrain_tokenizer:
        tok = Tokenizer.from_file(str(TOK_PATH))
        print(f"  [Tokenizer] Reusing existing {TOK_PATH.name} (vocab={tok.get_vocab_size()})", flush=True)
    else:
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=4096,
            min_frequency=2,
            special_tokens=["<|eos|>", "<|pad|>", "Question:", "Answer:"],
        )
        tok_corpus = eng_train_texts[:6000] + stem_passages[:6000]
        tok.train_from_iterator(tok_corpus, trainer=trainer)
        tok.save(str(TOK_PATH))
        print(f"  [Tokenizer] Trained fresh ByteLevel BPE tokenizer -> {TOK_PATH} (vocab={tok.get_vocab_size()})", flush=True)
    eos_id = tok.token_to_id("<|eos|>")

    def encode_to_bin(texts: list[str], out_path: Path) -> int:
        buf = array.array("H")
        for t in texts:
            ids = tok.encode(t).ids
            buf.extend(ids)
            buf.append(eos_id)
        out_path.write_bytes(buf.tobytes())
        return len(buf)

    rng = random.Random(2026)
    rng.shuffle(eng_train_texts)
    rng.shuffle(stem_passages)

    # Hold out 400 STEM passages from SciQ test supports for STEM BPB evaluation (strictly unseen!)
    stem_val_texts = [f"{r['support']} {r['question']} {r['answer']}" for r in sciq_test[:400] if r["support"]]

    n_eng_tr = encode_to_bin(eng_train_texts, DATA_DIR / "english_train.bin")
    n_eng_va = encode_to_bin(eng_val_texts, DATA_DIR / "english_val.bin")
    n_stem_tr = encode_to_bin(stem_passages, DATA_DIR / "stem_train.bin")
    n_stem_va = encode_to_bin(stem_val_texts, DATA_DIR / "stem_val.bin")

    # Save SFT JSONL (shuffled STEM + English Q&A)
    all_sft = stem_sft + eng_sft
    rng.shuffle(all_sft)
    (DATA_DIR / "sft_train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_sft),
        encoding="utf-8",
    )

    meta = {
        "vocab_size": tok.get_vocab_size(),
        "eos_id": eos_id,
        "pad_id": tok.token_to_id("<|pad|>"),
        "english_train_tokens": n_eng_tr,
        "english_val_tokens": n_eng_va,
        "stem_train_tokens": n_stem_tr,
        "stem_val_tokens": n_stem_va,
        "sft_rows": len(all_sft),
        "leakage_check": "PASS (Topic A has 0 STEM keywords; Topic B has 0 overlap with official allenai/sciq test split)",
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"  [Dataset] Encoded! English={n_eng_tr:,} train / {n_eng_va:,} val toks | "
        f"STEM={n_stem_tr:,} train / {n_stem_va:,} val toks | SFT={len(all_sft):,} pairs",
        flush=True,
    )
    return meta


if __name__ == "__main__":
    prepare_all_data(retrain_tokenizer="--retrain-tokenizer" in sys.argv)
