"""End-to-End Teaching Trainer (Step 0 -> Stage 1 -> Stage 2A/2B -> Stage 3 SFT).

Runs locally (~1.4 GB memory on CUDA GPU, Apple Silicon MPS, or CPU) and produces
real, verified telemetry across all 5 checkpoints:

  Checkpoint 0 (`step0_random.pt`):
    Random Gaussian weights (15.73M params) -> uniform logits, random SciQ (~25%), high BPB.
  Checkpoint 1 (`stage1_english.pt`):
    Pretrained from scratch on Topic A (Pure English ONLY — 0 STEM) -> fluent English, baseline STEM.
  Checkpoint 2A (`stage2a_stem_naive.pt`):
    Isolated continual training on Topic B (STEM ONLY — no replay, no KL) -> learns STEM, forgets English.
  Checkpoint 2B (`stage2b_stem_clean.pt`):
    Clean continual pretraining (STEM + 35% English replay + Stage-1 KL anchor) -> learns STEM, keeps English.
  Checkpoint 3 (`stage3_posttrain_sft.pt`):
    Post-training SFT (completion-only loss on Question:/Answer: pairs) -> base autocomplete to Q&A model.

Exports all loss curves, 2D PCA embeddings, Layer-0 weights, Self-Attention maps,
held-out BPB/SciQ accuracy, and generated text across all 5 checkpoints to:
  `export/teacher_studio_data.json`
"""
from __future__ import annotations

import array
import copy
import ctypes
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

SRC_DIR = Path(__file__).resolve().parent
TEACHER_DIR = SRC_DIR.parent
DATA_DIR = TEACHER_DIR / "data"
CKPT_DIR = TEACHER_DIR / "checkpoints"
EXPORT_DIR = TEACHER_DIR / "export"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SRC_DIR))
import dataset as ds_mod
from model import TeacherConfig, TeacherGPT

SEED = 20261225

# Fixed prompts evaluated across ALL 5 stages so readers see exact real evolution!
ENGLISH_PROBES = [
    "Once upon a time, a little girl named Lily found a",
    "The happy dog ran across the green park and",
    "One sunny morning, Tom and his mom went to",
]
STEM_PROBES_BASE = [
    "Photosynthesis is the process plants use to",
    "Gravity is the force that pulls objects",
    "An atom is made of protons, neutrons, and",
]
QA_PROBES = [
    ("english", "Tell me a very short story about a cat."),
    ("english", "What is the opposite of hot?"),
    ("stem", "What is photosynthesis?"),
    ("stem", "What is gravity?"),
    ("stem", "What is an atom?"),
    ("stem", "What is the boiling point of water?"),
    ("stem", "What gas do plants release during photosynthesis?"),
    ("stem", "What is the powerhouse of the cell?"),
]
EMBED_WATCH_WORDS = [
    ("cat", "english"), ("dog", "english"), ("girl", "english"), ("boy", "english"),
    ("happy", "english"), ("sad", "english"), ("sun", "stem"), ("water", "stem"),
    ("plant", "stem"), ("earth", "stem"), ("gravity", "stem"), ("atom", "stem"),
    ("oxygen", "stem"), ("energy", "stem"),
]


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def configure_desktop_safe() -> None:
    torch.set_num_threads(2)
    try:
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.kernel32.SetPriorityClass(handle, 0x00000040)  # IDLE_PRIORITY_CLASS
    except Exception:
        pass


def gpu_yield(ms: float = 15.0) -> None:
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


@torch.inference_mode()
def eval_val_bpb(model: TeacherGPT, val_tokens: torch.Tensor, tok: Tokenizer, dev: torch.device, n_chunks: int = 32, seq_len: int = 256) -> dict:
    model.eval()
    tot_nll, tot_bytes, tot_toks = 0.0, 0, 0
    stride = max(seq_len, (val_tokens.size(0) - seq_len - 2) // max(n_chunks, 1))
    for i in range(n_chunks):
        s = i * stride
        if s + seq_len + 1 >= val_tokens.size(0):
            break
        bx = val_tokens[s : s + seq_len].unsqueeze(0).to(dev)
        by = val_tokens[s + 1 : s + seq_len + 1].unsqueeze(0).to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            lg = model(bx).float()
        nll = float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), by.reshape(-1), reduction="sum").item())
        tgt_text = tok.decode(by[0].tolist())
        tot_nll += nll
        tot_bytes += max(len(tgt_text.encode("utf-8")), 1)
        tot_toks += seq_len
    return {
        "bpb": round(tot_nll / (math.log(2.0) * max(tot_bytes, 1)), 4),
        "nll": round(tot_nll / max(tot_toks, 1), 4),
        "ppl": round(math.exp(min(20.0, tot_nll / max(tot_toks, 1))), 2),
    }


@torch.inference_mode()
def eval_sciq_mc_200(model: TeacherGPT, sciq_test: list[dict], tok: Tokenizer, dev: torch.device, limit: int = 200) -> dict:
    """Strictly held-out official SciQ test 4-way multiple choice accuracy."""
    model.eval()
    rng = random.Random(42)
    ok, tot = 0, 0
    for r in sciq_test[:limit]:
        cands = [r["answer"]] + r["distractors"]
        if any(not c for c in cands):
            continue
        order = [0, 1, 2, 3]
        rng.shuffle(order)
        gold = order.index(0)
        p_ids = tok.encode(f"Question: {r['question']}\nAnswer:").ids[-180:]
        scores = []
        for idx in order:
            c_txt = " " + cands[idx]
            c_ids = tok.encode(c_txt).ids or [0]
            seq = p_ids + c_ids
            bx = torch.tensor([seq], dtype=torch.long, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                lg = model(bx)[0, len(p_ids) - 1 : len(p_ids) - 1 + len(c_ids)].float()
            tgt = bx[0, len(p_ids) : len(p_ids) + len(c_ids)]
            nll = float(F.cross_entropy(lg, tgt, reduction="sum").item())
            scores.append(-nll / max(len(c_txt.encode("utf-8")), 1))
        if max(range(4), key=lambda i: scores[i]) == gold:
            ok += 1
        tot += 1
    return {"acc_pct": round(100.0 * ok / max(tot, 1), 2), "correct": ok, "total": tot}


def extract_real_pca_2d(model: TeacherGPT, tok: Tokenizer) -> list[dict]:
    """Project REAL learned embeddings of our 14 English + STEM watch-words into 2D via exact SVD/PCA."""
    emb = model.tok_emb.weight.detach().float().cpu().numpy()
    vecs = []
    meta = []
    for word, group in EMBED_WATCH_WORDS:
        # Use space-prefixed token if single token, else mean of subword tokens
        ids = tok.encode(" " + word).ids or tok.encode(word).ids
        v = emb[ids].mean(axis=0)
        vecs.append(v)
        meta.append((word, group, ids[0]))
    X = np.stack(vecs, axis=0)
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    proj = Xc @ vt[:2].T
    scale = float(np.max(np.abs(proj))) + 1e-6
    proj = proj / scale * 0.88
    return [
        {
            "word": word,
            "group": group,
            "token_id": int(tid),
            "x": round(float(proj[i, 0]), 3),
            "y": round(float(proj[i, 1]), 3),
        }
        for i, (word, group, tid) in enumerate(meta)
    ]


def snapshot_stage(
    stage_key: str,
    title: str,
    model: TeacherGPT,
    tok: Tokenizer,
    eng_val: torch.Tensor,
    stem_val: torch.Tensor,
    sciq_test: list[dict],
    dev: torch.device,
    eos_id: int,
) -> dict:
    eng_m = eval_val_bpb(model, eng_val, tok, dev)
    stem_m = eval_val_bpb(model, stem_val, tok, dev)
    sciq_m = eval_sciq_mc_200(model, sciq_test, tok, dev, limit=200)

    def gen_clean(prompt: str, max_new: int = 44) -> str:
        pids = tok.encode(prompt).ids
        gids = model.generate(pids, max_new=max_new, temp=0.0, eos_id=eos_id)
        txt = tok.decode(gids).replace("\n", " ").strip()
        return txt[:220]

    eng_samples = [{"prompt": p, "output": gen_clean(p, 44)} for p in ENGLISH_PROBES]
    stem_base_samples = [{"prompt": p, "output": gen_clean(p, 44)} for p in STEM_PROBES_BASE]
    qa_samples = [
        {"domain": dom, "question": q, "output": gen_clean(f"Question: {q}\nAnswer:", 48)}
        for dom, q in QA_PROBES
    ]

    # Real 4x4 slice of Layer-0 w_gate weights so Lesson 1 shows real weights moving!
    w_slice = [[round(float(v), 4) for v in row] for row in model.blocks[0].w_gate.weight[:4, :4].detach().float().cpu()]

    # Real Self-Attention trace on a STEM sentence!
    attn_prompt = "Plants use sunlight to make"
    attn_ids = tok.encode(attn_prompt).ids
    attn_toks = [tok.decode([i]) for i in attn_ids]
    trace = model.forward_with_trace(torch.tensor([attn_ids], dtype=torch.long, device=dev))
    # Average Layer 2 attention across heads -> clean (T x T) matrix
    a_avg = trace["attns"][2].mean(dim=0).numpy()
    attn_mat = [[round(float(v), 4) for v in row] for row in a_avg]

    print(
        f"  [{stage_key:18s}] Eng_BPB={eng_m['bpb']:.3f} (PPL={eng_m['ppl']:6.1f}) | "
        f"STEM_BPB={stem_m['bpb']:.3f} (PPL={stem_m['ppl']:6.1f}) | SciQ_200={sciq_m['acc_pct']:5.1f}%",
        flush=True,
    )
    print(f"    Eng sample : {eng_samples[0]['prompt']} -> {eng_samples[0]['output'][:90]!r}", flush=True)
    print(f"    STEM Q&A   : {qa_samples[2]['question']} -> {qa_samples[2]['output'][:90]!r}", flush=True)

    return {
        "key": stage_key,
        "title": title,
        "english_val": eng_m,
        "stem_val": stem_m,
        "sciq_mc_200": sciq_m,
        "english_samples": eng_samples,
        "stem_base_samples": stem_base_samples,
        "qa_samples": qa_samples,
        "pca_embeddings": extract_real_pca_2d(model, tok),
        "layer0_w_slice_4x4": w_slice,
        "real_attention": {"prompt": attn_prompt, "tokens": attn_toks, "matrix": attn_mat},
    }


def make_sft_batch(sft_enc: list[tuple[list[int], list[int]]], bs: int, pad_id: int, dev: torch.device, rng: random.Random):
    items = [sft_enc[rng.randrange(len(sft_enc))] for _ in range(bs)]
    ml = max(len(x) for x, _ in items)
    bx = torch.full((bs, ml), pad_id, dtype=torch.long, device=dev)
    by = torch.full((bs, ml), -100, dtype=torch.long, device=dev)
    for i, (xi, yi) in enumerate(items):
        bx[i, : len(xi)] = torch.tensor(xi, dtype=torch.long)
        by[i, : len(yi)] = torch.tensor(yi, dtype=torch.long)
    return bx, by


def main() -> None:
    configure_desktop_safe()
    t0 = time.perf_counter()
    dev = pick_device()
    print(f"=== [Modern Transformers From Scratch] Full 5-Stage Training Run ({dev}) ===", flush=True)

    meta = ds_mod.prepare_all_data()
    tok = Tokenizer.from_file(str(ds_mod.TOK_PATH))
    eos_id = meta["eos_id"]
    pad_id = meta["pad_id"]

    eng_tr = load_u16_bin(DATA_DIR / "english_train.bin")
    eng_va = load_u16_bin(DATA_DIR / "english_val.bin")
    stem_tr = load_u16_bin(DATA_DIR / "stem_train.bin")
    stem_va = load_u16_bin(DATA_DIR / "stem_val.bin")
    sciq_test = ds_mod.load_sciq_test_rows()

    cfg = TeacherConfig(vocab_size=meta["vocab_size"], d_model=384, n_layers=6, n_heads=6, d_ffn=1536, max_seq_len=256)
    torch.manual_seed(SEED)
    model = TeacherGPT(cfg).to(dev)
    print(f"  [Model] TeacherGPT: {model.param_count():,} params (~{model.param_count()/1e6:.2f}M) | 6L d=384 h=6 vocab={cfg.vocab_size}", flush=True)

    stages = {}
    curves = {"stage1_english": [], "stage2a_naive": [], "stage2b_clean": [], "stage3_sft": []}
    rng = random.Random(SEED)

    # ==================================================================
    # STAGE 0: Brand-New Random Weights
    # ==================================================================
    print("\n--- [Stage 0] Untrained Random Initialization ---", flush=True)
    torch.save(model.state_dict(), CKPT_DIR / "step0_random.pt")
    stages["step0_random"] = snapshot_stage("step0_random", "Step 0 · Random Noise", model, tok, eng_va, stem_va, sciq_test, dev, eos_id)

    # ==================================================================
    # STAGE 1: Pretraining From Scratch on Topic A (Pure English ONLY!)
    # ==================================================================
    print("\n--- [Stage 1] Pretraining From Scratch on Pure English ONLY (Zero STEM!) ---", flush=True)
    steps_s1 = 1600
    bs_s1 = 16
    opt1 = torch.optim.AdamW(model.parameters(), lr=9e-4, betas=(0.9, 0.95), weight_decay=0.05)
    t_s1 = time.perf_counter()
    model.train()
    for step in range(1, steps_s1 + 1):
        prog = (step - 80) / max(steps_s1 - 80, 1)
        lr = 9e-4 * (step / 80.0) if step <= 80 else 9e-4 * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt1.param_groups:
            pg["lr"] = lr
        bx, by = sample_lm_batch(eng_tr, bs_s1, 256, dev, rng)
        opt1.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            lg = model(bx)
            loss = F.cross_entropy(lg.reshape(-1, cfg.vocab_size), by.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt1.step()
        if step % 4 == 0:
            gpu_yield(10.0)
        if step % 100 == 0 or step == 1:
            eb = eval_val_bpb(model, eng_va, tok, dev, n_chunks=12)["bpb"]
            sb = eval_val_bpb(model, stem_va, tok, dev, n_chunks=12)["bpb"]
            curves["stage1_english"].append({"step": step, "train_loss": round(float(loss.item()), 3), "eng_bpb": eb, "stem_bpb": sb})
            model.train()
            if step % 400 == 0 or step == steps_s1:
                print(f"  [S1 step {step:4d}/{steps_s1}] loss={loss.item():.3f} | Eng_BPB={eb:.3f} | STEM_BPB={sb:.3f} ({time.perf_counter()-t_s1:.0f}s)", flush=True)

    torch.save(model.state_dict(), CKPT_DIR / "stage1_english.pt")
    s1_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    stages["stage1_english"] = snapshot_stage("stage1_english", "Stage 1 · English-Only Pretrain", model, tok, eng_va, stem_va, sciq_test, dev, eos_id)

    # ==================================================================
    # STAGE 2A: Naive Fine-Tuning on Topic B (STEM ONLY -> Live Forgetting!)
    # ==================================================================
    print("\n--- [Stage 2A] Naive STEM Training (NO English Replay, NO KL Anchor -> Catastrophic Forgetting Demo) ---", flush=True)
    steps_2a = 450
    opt2a = torch.optim.AdamW(model.parameters(), lr=5e-4, betas=(0.9, 0.95), weight_decay=0.02)
    model.train()
    for step in range(1, steps_2a + 1):
        bx, by = sample_lm_batch(stem_tr, 16, 256, dev, rng)
        opt2a.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            lg = model(bx)
            loss = F.cross_entropy(lg.reshape(-1, cfg.vocab_size), by.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt2a.step()
        if step % 4 == 0:
            gpu_yield(10.0)
        if step % 50 == 0:
            eb = eval_val_bpb(model, eng_va, tok, dev, n_chunks=12)["bpb"]
            sb = eval_val_bpb(model, stem_va, tok, dev, n_chunks=12)["bpb"]
            curves["stage2a_naive"].append({"step": step, "eng_bpb": eb, "stem_bpb": sb})
            model.train()
            if step % 150 == 0 or step == steps_2a:
                print(f"  [S2A Naive {step:3d}/{steps_2a}] Eng_BPB={eb:.3f} (forgetting!) | STEM_BPB={sb:.3f}", flush=True)

    torch.save(model.state_dict(), CKPT_DIR / "stage2a_stem_naive.pt")
    stages["stage2a_stem_naive"] = snapshot_stage("stage2a_stem_naive", "Stage 2A · Naive STEM (Forgets English!)", model, tok, eng_va, stem_va, sciq_test, dev, eos_id)

    # ==================================================================
    # STAGE 2B: Clean Continual Pretraining (STEM + 35% English Replay + KL Anchor!)
    # ==================================================================
    print("\n--- [Stage 2B] Clean STEM Continual Pretraining (STEM + English Replay + Stage-1 KL Anchor) ---", flush=True)
    model.load_state_dict({k: v.to(dev) for k, v in s1_state.items()})
    ref_model = TeacherGPT(cfg).to(dev)
    ref_model.load_state_dict({k: v.to(dev) for k, v in s1_state.items()})
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    steps_2b = 600
    opt2b = torch.optim.AdamW(model.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.02)
    model.train()
    for step in range(1, steps_2b + 1):
        prog = step / float(steps_2b)
        lr = 4e-4 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt2b.param_groups:
            pg["lr"] = lr
        bx_s, by_s = sample_lm_batch(stem_tr, 10, 256, dev, rng)
        bx_e, by_e = sample_lm_batch(eng_tr, 6, 256, dev, rng)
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
        if step % 60 == 0:
            eb = eval_val_bpb(model, eng_va, tok, dev, n_chunks=12)["bpb"]
            sb = eval_val_bpb(model, stem_va, tok, dev, n_chunks=12)["bpb"]
            curves["stage2b_clean"].append({"step": step, "eng_bpb": eb, "stem_bpb": sb})
            model.train()
            if step % 200 == 0 or step == steps_2b:
                print(f"  [S2B Clean {step:3d}/{steps_2b}] Eng_BPB={eb:.3f} (preserved!) | STEM_BPB={sb:.3f} | KL={kl_eng.item():.4f}", flush=True)

    del ref_model
    torch.cuda.empty_cache()
    torch.save(model.state_dict(), CKPT_DIR / "stage2b_stem_clean.pt")
    stages["stage2b_stem_clean"] = snapshot_stage("stage2b_stem_clean", "Stage 2B · Clean English + STEM Base", model, tok, eng_va, stem_va, sciq_test, dev, eos_id)

    # ==================================================================
    # STAGE 3: Post-Training (SFT — Turn Base Autocomplete Into Q&A Assistant!)
    # ==================================================================
    print("\n--- [Stage 3] Post-Training SFT (Completion-Only Loss on English + STEM Q&A) ---", flush=True)
    raw_sft = [json.loads(l) for l in (DATA_DIR / "sft_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sft_enc: list[tuple[list[int], list[int]]] = []
    for r in raw_sft:
        p_ids = tok.encode(f"Question: {r['question']}\nAnswer:").ids
        a_ids = tok.encode(" " + r["answer"]).ids + [eos_id]
        full = (p_ids + a_ids)[:256]
        if len(full) <= len(p_ids) + 1:
            continue
        x, y = full[:-1], full[1:]
        for i in range(len(p_ids) - 1):
            y[i] = -100  # Completion-only loss mask: ONLY grade the Answer tokens!
        sft_enc.append((x, y))

    steps_s3 = 450
    opt3 = torch.optim.AdamW(model.parameters(), lr=2.5e-4, betas=(0.9, 0.95), weight_decay=0.01)
    model.train()
    for step in range(1, steps_s3 + 1):
        prog = step / float(steps_s3)
        lr = 2.5e-4 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt3.param_groups:
            pg["lr"] = lr
        bx, by = make_sft_batch(sft_enc, 16, pad_id, dev, rng)
        bx_e, by_e = sample_lm_batch(eng_tr, 4, 256, dev, rng)
        opt3.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            lg = model(bx)
            loss_sft = F.cross_entropy(lg.reshape(-1, cfg.vocab_size), by.reshape(-1), ignore_index=-100)
            lg_e = model(bx_e)
            loss_rep = F.cross_entropy(lg_e.reshape(-1, cfg.vocab_size), by_e.reshape(-1))
            loss = loss_sft + 0.20 * loss_rep
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt3.step()
        if step % 4 == 0:
            gpu_yield(10.0)
        if step % 90 == 0 or step == steps_s3:
            eb = eval_val_bpb(model, eng_va, tok, dev, n_chunks=12)["bpb"]
            sb = eval_val_bpb(model, stem_va, tok, dev, n_chunks=12)["bpb"]
            curves["stage3_sft"].append({"step": step, "sft_loss": round(float(loss_sft.item()), 3), "eng_bpb": eb, "stem_bpb": sb})
            model.train()
            print(f"  [S3 SFT   {step:3d}/{steps_s3}] sft_loss={loss_sft.item():.3f} | Eng_BPB={eb:.3f} | STEM_BPB={sb:.3f}", flush=True)

    torch.save(model.state_dict(), CKPT_DIR / "stage3_posttrain_sft.pt")
    stages["stage3_posttrain_sft"] = snapshot_stage("stage3_posttrain_sft", "Stage 3 · Post-Trained Q&A Assistant", model, tok, eng_va, stem_va, sciq_test, dev, eos_id)

    # Export tokenizer demos for Lesson 0
    tok_demos = []
    for sent in [
        "The cat sat on the warm mat.",
        "Photosynthesis turns sunlight into oxygen.",
        "Gravity pulls Earth around the Sun.",
        "Question: What is an atom?",
    ]:
        enc = tok.encode(sent)
        tok_demos.append({"text": sent, "ids": enc.ids, "tokens": [tok.decode([i]) for i in enc.ids]})

    peak_mb = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 1) if dev.type == "cuda" else 0.0
    export_payload = {
        "project": "transformers-from-scratch — Modern Transformers From Scratch",
        "memory_footprint": "~1.4 GB (CPU / Apple Silicon / Entry GPU)",
        "peak_vram_mb": peak_mb,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "model_config": {
            "params": model.param_count(),
            "params_m": round(model.param_count() / 1e6, 2),
            "layers": cfg.n_layers,
            "d_model": cfg.d_model,
            "n_heads": cfg.n_heads,
            "d_ffn": cfg.d_ffn,
            "vocab_size": cfg.vocab_size,
        },
        "dataset_meta": meta,
        "tokenizer_demos": tok_demos,
        "curves": curves,
        "stages": stages,
    }
    out_path = EXPORT_DIR / "teacher_studio_data.json"
    out_path.write_text(json.dumps(export_payload, indent=2), encoding="utf-8")
    print(f"\n[Teacher GPU Run Complete] Peak VRAM={peak_mb} MB | {export_payload['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
