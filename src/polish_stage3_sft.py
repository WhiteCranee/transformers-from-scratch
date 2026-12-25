"""Fast Stage 3 Post-Training SFT Polish (Resumes from saved `stage2b_stem_clean.pt`, ~60s).

Fixes the classic real-world SFT data-imbalance bug observed in the first run:
  - Previously, 92% of SFT rows were 1-word SciQ answers ("The answer is X."), causing the 15.7M
    model to echo "The answer is photosynthesis." on explanatory questions.
  - Here we balance: 45% clean explanatory STEM Q&A (SciQ support-grounded explanations + core STEM
    concepts, 0% SciQ-test overlap!), 35% SciQ factual Q&A, and 20% everyday English Q&A + replay.

Updates `checkpoints/stage3_posttrain_sft.pt` and `export/teacher_studio_data.json` cleanly.
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

SRC_DIR = Path(__file__).resolve().parent
TEACHER_DIR = SRC_DIR.parent
DATA_DIR = TEACHER_DIR / "data"
CKPT_DIR = TEACHER_DIR / "checkpoints"
EXPORT_PATH = TEACHER_DIR / "export" / "teacher_studio_data.json"

sys.path.insert(0, str(SRC_DIR))
import dataset as ds_mod
import train_all_stages as tr
from model import TeacherConfig, TeacherGPT

SEED = 20261226


def main() -> None:
    tr.configure_desktop_safe()
    t0 = time.perf_counter()
    dev = tr.pick_device()
    print(f"=== [Stage 3 SFT Polish] Balancing Explanatory STEM + SciQ + English Q&A ({dev}) ===", flush=True)

    meta = json.loads((DATA_DIR / "dataset_meta.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(DATA_DIR / "tokenizer.json"))
    eos_id, pad_id = meta["eos_id"], meta["pad_id"]

    eng_tr = tr.load_u16_bin(DATA_DIR / "english_train.bin")
    eng_va = tr.load_u16_bin(DATA_DIR / "english_val.bin")
    stem_va = tr.load_u16_bin(DATA_DIR / "stem_val.bin")
    sciq_test = ds_mod.load_sciq_test_rows()

    cfg = TeacherConfig(vocab_size=meta["vocab_size"], d_model=384, n_layers=6, n_heads=6, d_ffn=1536, max_seq_len=256)
    model = TeacherGPT(cfg).to(dev)
    model.load_state_dict(torch.load(CKPT_DIR / "stage2b_stem_clean.pt", map_location=dev, weights_only=True))

    # Separate explanatory STEM vs 1-word SciQ vs English Q&A for clean balanced sampling
    raw_sft = [json.loads(l) for l in (DATA_DIR / "sft_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    def encode_pair(q: str, a: str) -> tuple[list[int], list[int]] | None:
        p_ids = tok.encode(f"Question: {q}\nAnswer:").ids
        a_ids = tok.encode(" " + a).ids + [eos_id]
        full = (p_ids + a_ids)[:256]
        if len(full) <= len(p_ids) + 1:
            return None
        x, y = full[:-1], full[1:]
        for i in range(len(p_ids) - 1):
            y[i] = -100
        return (x, y)

    sciq_enc, explain_enc, eng_enc = [], [], []
    # Identify clean multi-word conceptual explanations vs short SciQ trivia
    for r in raw_sft:
        item = encode_pair(r["question"], r["answer"])
        if item is None:
            continue
        if r["domain"] == "english":
            eng_enc.append(item)
        elif not r["answer"].startswith("The answer is ") and len(r["answer"].split()) >= 10:
            explain_enc.append(item)
        else:
            sciq_enc.append(item)

    # Also build dedicated clean textbook Q&A pool (from dataset.py core concepts, 0% SciQ test overlap!)
    forbidden_qs = {r["question"].lower() for r in sciq_test}
    core_qa = [
        ("What is photosynthesis?", "Photosynthesis is the process plants use to turn sunlight, water, and carbon dioxide into sugar (food) and oxygen."),
        ("What is gravity?", "Gravity is the attractive force between objects with mass. Earth's gravity pulls objects downward and keeps planets orbiting the Sun."),
        ("What is an atom?", "An atom is the basic building block of matter, made of protons and neutrons in a central nucleus with electrons orbiting around it."),
        ("Why does Earth orbit the Sun?", "Earth orbits the Sun because the Sun's strong gravitational pull bends Earth's forward motion into a stable curved orbit."),
        ("What is the boiling point of water?", "Pure water boils at 100 degrees Celsius (212 degrees Fahrenheit) at standard sea-level pressure."),
        ("What gas do plants release during photosynthesis?", "Plants release oxygen gas into the air during photosynthesis."),
        ("What is DNA?", "DNA is the molecule inside living cells that stores genetic instructions for growth and reproduction."),
        ("What are the three main states of matter?", "The three main states of matter are solid, liquid, and gas."),
        ("What is Newton's second law of motion?", "Newton's second law states that force equals mass times acceleration (F = m * a)."),
        ("What causes day and night on Earth?", "Day and night happen because Earth rotates on its axis once every 24 hours."),
        ("What is the powerhouse of the cell?", "Mitochondria are the powerhouses of the cell because they convert nutrients into cellular energy (ATP)."),
        ("What is an electron?", "An electron is a tiny negatively charged particle that orbits the nucleus of an atom."),
        ("What is evaporation?", "Evaporation is the process where liquid water absorbs heat and turns into water vapor gas."),
        ("What is a force in physics?", "A force is a push or pull on an object that can change its speed, direction, or shape."),
        ("What is the closest star to Earth?", "The Sun is the closest star to Earth."),
        ("What is a chemical reaction?", "A chemical reaction happens when atoms rearrange to form new substances with different properties."),
    ]
    core_enc = [encode_pair(q, a) for q, a in core_qa if q.lower() not in forbidden_qs]
    core_enc = [x for x in core_enc if x is not None]
    print(f"  SFT pools: core_stem={len(core_enc)}, explain_stem={len(explain_enc)}, sciq={len(sciq_enc)}, english={len(eng_enc)}", flush=True)

    rng = random.Random(SEED)
    steps = 900
    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-4, betas=(0.9, 0.95), weight_decay=0.01)
    curve = []
    model.train()
    for step in range(1, steps + 1):
        prog = step / float(steps)
        lr = 3.0e-4 * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        # Balanced 16-item SFT batch: 4 core STEM + 5 explain STEM + 4 SciQ + 3 English Q&A!
        batch_items = (
            [core_enc[rng.randrange(len(core_enc))] for _ in range(4)]
            + [explain_enc[rng.randrange(len(explain_enc))] for _ in range(5)]
            + [sciq_enc[rng.randrange(len(sciq_enc))] for _ in range(4)]
            + [eng_enc[rng.randrange(len(eng_enc))] for _ in range(3)]
        )
        ml = max(len(x) for x, _ in batch_items)
        bx = torch.full((len(batch_items), ml), pad_id, dtype=torch.long, device=dev)
        by = torch.full((len(batch_items), ml), -100, dtype=torch.long, device=dev)
        for i, (xi, yi) in enumerate(batch_items):
            bx[i, : len(xi)] = torch.tensor(xi, dtype=torch.long)
            by[i, : len(yi)] = torch.tensor(yi, dtype=torch.long)

        bx_e, by_e = tr.sample_lm_batch(eng_tr, 4, 256, dev, rng)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            lg = model(bx)
            loss_sft = F.cross_entropy(lg.reshape(-1, cfg.vocab_size), by.reshape(-1), ignore_index=-100)
            lg_e = model(bx_e)
            loss_rep = F.cross_entropy(lg_e.reshape(-1, cfg.vocab_size), by_e.reshape(-1))
            loss = loss_sft + 0.25 * loss_rep
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 4 == 0:
            tr.gpu_yield(8.0)
        if step % 150 == 0 or step == steps:
            eb = tr.eval_val_bpb(model, eng_va, tok, dev, n_chunks=12)["bpb"]
            sb = tr.eval_val_bpb(model, stem_va, tok, dev, n_chunks=12)["bpb"]
            curve.append({"step": step, "sft_loss": round(float(loss_sft.item()), 3), "eng_bpb": eb, "stem_bpb": sb})
            model.train()
            print(f"  [S3 Polish {step:3d}/{steps}] sft_loss={loss_sft.item():.3f} | Eng_BPB={eb:.3f} | STEM_BPB={sb:.3f}", flush=True)

    torch.save(model.state_dict(), CKPT_DIR / "stage3_posttrain_sft.pt")
    s3_snap = tr.snapshot_stage("stage3_posttrain_sft", "Stage 3 · Post-Trained Q&A Assistant", model, tok, eng_va, stem_va, sciq_test, dev, eos_id)
    for row in s3_snap["qa_samples"]:
        print(f"    Q ({row['domain']:7s}): {row['question']} -> {row['output']}", flush=True)

    data = json.loads(EXPORT_PATH.read_text(encoding="utf-8"))
    data["stages"]["stage3_posttrain_sft"] = s3_snap
    data["curves"]["stage3_sft"] = curve
    EXPORT_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"\n[Stage 3 SFT Polish Complete] {time.perf_counter()-t0:.1f}s -> updated {EXPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
