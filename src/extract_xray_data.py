"""Extract deep X-Ray telemetry from all 5 trained checkpoints (zero retraining).

Outputs `teacher/export/teacher_xray_data.json` containing 100% REAL tensors from
our 15.73M GPU Transformer across Step 0 -> Stage 1 -> Stage 2A -> Stage 2B -> Stage 3:
  1. Lesson 0: 64-dim real embedding strips + exact 384-dim cosine similarity matrix (14 words)
  2. Lesson 1: 6-Layer Logit Lens (Embed -> L0..L5), Residual/Attn/MLP energy & SwiGLU fire rate,
               ALL 6 layers x (Avg + 6 Heads) causal attention maps, and 16x16 real weight heatmaps
  3. Lesson 2: Real Top-8 next-token probability distributions (English vs STEM) + pretrain drift
  4. Lesson 3: Per-layer Weight Drift X-Ray (Stage 2A Naive vs Stage 2B Clean) + 16x16 Diff heatmaps
  5. Lesson 4: Base (2B) vs Post-Trained SFT (3) Logit Lens & probability shift + SFT surgical drift
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

TEACHER_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TEACHER_ROOT / "src"))

from model import TeacherConfig, TeacherGPT, apply_rope, rms_norm  # noqa: E402

CKPT_DIR = TEACHER_ROOT / "checkpoints"
DATA_DIR = TEACHER_ROOT / "data"
OUT_PATH = TEACHER_ROOT / "export" / "teacher_xray_data.json"

STAGE_ORDER = [
    ("step0_random", "Step 0 · Random"),
    ("stage1_english", "Stage 1 · English"),
    ("stage2a_stem_naive", "Stage 2A · Naive STEM"),
    ("stage2b_stem_clean", "Stage 2B · Clean STEM"),
    ("stage3_posttrain_sft", "Stage 3 · Post-Train SFT"),
]

PROBE_WORDS = [
    ("cat", "english"),
    ("dog", "english"),
    ("girl", "english"),
    ("boy", "english"),
    ("happy", "english"),
    ("sad", "english"),
    ("run", "english"),
    ("play", "english"),
    ("ball", "english"),
    ("mom", "english"),
    ("gravity", "stem"),
    ("atom", "stem"),
    ("oxygen", "stem"),
    ("sunlight", "stem"),
]

XRAY_PROMPTS = {
    "stem_attn": "Plants use sunlight to make",
    "eng_story": "Once upon a time, a little girl named Lily found a",
    "stem_prefix": "Photosynthesis is the process plants use to",
    "qa_photo": "Question: What is photosynthesis?\nAnswer:",
    "qa_gravity": "Question: What is gravity?\nAnswer:",
}


def clean_tok(tok: Tokenizer, tid: int) -> str:
    s = tok.decode([tid], skip_special_tokens=False)
    return s.replace("\n", "\\n")


def load_ckpt(name: str, dev: torch.device, vocab_size: int = 4096) -> TeacherGPT:
    cfg = TeacherConfig(vocab_size=vocab_size, d_model=384, n_layers=6, n_heads=6, d_ffn=1536, max_seq_len=256)
    m = TeacherGPT(cfg).to(dev)
    sd = torch.load(CKPT_DIR / f"{name}.pt", map_location=dev, weights_only=True)
    m.load_state_dict(sd)
    m.eval()
    return m


def get_word_vec(model: TeacherGPT, tok: Tokenizer, word: str) -> torch.Tensor:
    ids = tok.encode(" " + word).ids
    if not ids:
        ids = tok.encode(word).ids
    with torch.no_grad():
        vecs = model.tok_emb.weight[ids].float()
        return vecs.mean(dim=0).cpu()


@torch.inference_mode()
def trace_prompt(model: TeacherGPT, tok: Tokenizer, text: str, save_all_heads: bool = False) -> dict:
    dev = model.tok_emb.weight.device
    ids = tok.encode(text).ids
    toks = [clean_tok(tok, i) for i in ids]
    bx = torch.tensor([ids], dtype=torch.long, device=dev)
    T = bx.size(1)
    cos = model.cos[:T].unsqueeze(0).unsqueeze(0)
    sin = model.sin[:T].unsqueeze(0).unsqueeze(0)

    x = model.tok_emb(bx).float()

    def logit_lens_step(h_state: torch.Tensor) -> dict:
        hn = rms_norm(h_state[:, -1:, :], model.final_norm.float(), model.cfg.rms_eps)
        lg = F.linear(hn, model.tok_emb.weight.float())[0, 0]
        probs = F.softmax(lg, dim=-1)
        ent = float(-(probs * torch.clamp(probs, min=1e-12).log()).sum().item())
        top_p, top_i = torch.topk(probs, 8)
        top = [
            {"tok": clean_tok(tok, int(i.item())), "p": round(float(p.item()), 4)}
            for p, i in zip(top_p, top_i)
        ]
        return {"entropy": round(ent, 3), "top": top}

    lens = [{"layer": "Embed", **logit_lens_step(x)}]
    energy = []
    attn_layers = []

    for li, blk in enumerate(model.blocks):
        B, T_cur, D = x.shape
        h1 = rms_norm(x, blk.norm1.float(), blk.eps)
        q = apply_rope(blk.w_q(h1).view(B, T_cur, blk.n_heads, blk.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(blk.w_k(h1).view(B, T_cur, blk.n_heads, blk.head_dim).transpose(1, 2), cos, sin)
        v = blk.w_v(h1).view(B, T_cur, blk.n_heads, blk.head_dim).transpose(1, 2)

        scores = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(blk.head_dim)
        mask = torch.triu(torch.ones((T_cur, T_cur), device=dev, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        ap = F.softmax(scores, dim=-1)  # (1, H, T, T)
        at = ap @ v
        d_attn = blk.w_o(at.transpose(1, 2).contiguous().view(B, T_cur, D))
        x_mid = x + d_attn

        h2 = rms_norm(x_mid, blk.norm2.float(), blk.eps)
        gate_pre = blk.w_gate(h2)
        gate_act = F.silu(gate_pre)
        up_val = blk.w_up(h2)
        d_mlp = blk.w_down(gate_act * up_val)
        x = x_mid + d_mlp

        # Energy stats on the final predicting token
        en_h = float(x[0, -1].norm().item())
        en_a = float(d_attn[0, -1].norm().item())
        en_m = float(d_mlp[0, -1].norm().item())
        fire_rate = float((gate_pre[0, -1] > 0).float().mean().item())
        energy.append({
            "layer": f"L{li}",
            "resid_norm": round(en_h, 3),
            "attn_norm": round(en_a, 3),
            "mlp_norm": round(en_m, 3),
            "swiglu_active_pct": round(fire_rate * 100.0, 1),
        })
        lens.append({"layer": f"L{li}", **logit_lens_step(x)})

        if save_all_heads:
            ap0 = ap[0].cpu()  # (H, T, T)
            avg_m = ap0.mean(dim=0)
            layer_pack = {
                "avg": [[round(float(v), 3) for v in row] for row in avg_m.tolist()],
                "heads": [
                    [[round(float(v), 3) for v in row] for row in ap0[h].tolist()]
                    for h in range(ap0.size(0))
                ],
            }
            attn_layers.append(layer_pack)

    out = {
        "prompt": text,
        "tokens": toks,
        "logit_lens": lens,
        "energy": energy,
        "final_top8": lens[-1]["top"],
    }
    if save_all_heads:
        out["attn_layers"] = attn_layers
    return out


def compute_layer_drift(m_ref: TeacherGPT, m_tgt: TeacherGPT) -> list[dict]:
    """Relative L2 drift per component: ||W_tgt - W_ref|| / ||W_ref||."""
    rows = []
    with torch.no_grad():
        e0 = m_ref.tok_emb.weight.float()
        e1 = m_tgt.tok_emb.weight.float()
        e_rel = float((e1 - e0).norm().item() / max(e0.norm().item(), 1e-8))
        rows.append({"name": "Embed", "attn_pct": round(e_rel * 100.0, 2), "mlp_pct": round(e_rel * 100.0, 2), "total_pct": round(e_rel * 100.0, 2)})

        for li in range(len(m_ref.blocks)):
            b0, b1 = m_ref.blocks[li], m_tgt.blocks[li]
            a_diff, a_ref = 0.0, 0.0
            for nm in ("w_q", "w_k", "w_v", "w_o"):
                w0 = getattr(b0, nm).weight.float()
                w1 = getattr(b1, nm).weight.float()
                a_diff += float((w1 - w0).pow(2).sum().item())
                a_ref += float(w0.pow(2).sum().item())
            m_diff, m_ref_s = 0.0, 0.0
            for nm in ("w_gate", "w_up", "w_down"):
                w0 = getattr(b0, nm).weight.float()
                w1 = getattr(b1, nm).weight.float()
                m_diff += float((w1 - w0).pow(2).sum().item())
                m_ref_s += float(w0.pow(2).sum().item())
            a_pct = math.sqrt(a_diff) / max(math.sqrt(a_ref), 1e-8) * 100.0
            m_pct = math.sqrt(m_diff) / max(math.sqrt(m_ref_s), 1e-8) * 100.0
            t_pct = math.sqrt(a_diff + m_diff) / max(math.sqrt(a_ref + m_ref_s), 1e-8) * 100.0
            rows.append({
                "name": f"L{li}",
                "attn_pct": round(a_pct, 2),
                "mlp_pct": round(m_pct, 2),
                "total_pct": round(t_pct, 2),
            })
    return rows


def mat16(t: torch.Tensor) -> list[list[float]]:
    sub = t[:16, :16].float().cpu().tolist()
    return [[round(float(v), 4) for v in row] for row in sub]


def main() -> None:
    torch.set_num_threads(2)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(DATA_DIR / "tokenizer.json"))

    models: dict[str, TeacherGPT] = {}
    for key, _ in STAGE_ORDER:
        models[key] = load_ckpt(key, dev)
    print(f"Loaded all {len(models)} checkpoints on {dev}. Extracting X-Ray telemetry...", flush=True)

    # 1. Lesson 0: Real 64-dim embedding fingerprints + 14x14 exact 384-dim cosine similarity
    emb_xray = {}
    for key, _ in STAGE_ORDER:
        m = models[key]
        vecs = [get_word_vec(m, tok, w) for w, _ in PROBE_WORDS]
        mat = torch.stack(vecs, dim=0)  # (14, 384)
        normed = F.normalize(mat, dim=-1)
        cos_m = (normed @ normed.T).tolist()
        emb_xray[key] = {
            "words": [w for w, _ in PROBE_WORDS],
            "groups": [g for _, g in PROBE_WORDS],
            "strips_64": [[round(float(v), 3) for v in vec[:64].tolist()] for vec in vecs],
            "norms": [round(float(vec.norm().item()), 3) for vec in vecs],
            "cosine_matrix": [[round(float(v), 3) for v in row] for row in cos_m],
        }

    # 2. Full 6-layer Logit Lens, Residual/Attn/MLP energy, SwiGLU fire rate & Multi-Head Attention
    traces = {}
    for key, _ in STAGE_ORDER:
        m = models[key]
        traces[key] = {}
        for pkey, ptext in XRAY_PROMPTS.items():
            # Save all 6 layers x 6 heads on the core attention prompt for Lesson 1 X-Ray
            save_heads = (pkey == "stem_attn" and key in ("step0_random", "stage1_english", "stage2b_stem_clean", "stage3_posttrain_sft"))
            traces[key][pkey] = trace_prompt(m, tok, ptext, save_all_heads=save_heads)

    # 3. Real 16x16 Weight Heatmaps & Diff Heatmaps
    weights_16 = {}
    for key, _ in STAGE_ORDER:
        m = models[key]
        weights_16[key] = {
            "l0_wq": mat16(m.blocks[0].w_q.weight),
            "l0_wgate": mat16(m.blocks[0].w_gate.weight),
        }

    diffs_16 = {
        "pretrain_s1_minus_s0": mat16(models["stage1_english"].blocks[0].w_gate.weight - models["step0_random"].blocks[0].w_gate.weight),
        "naive_s2a_minus_s1": mat16(models["stage2a_stem_naive"].blocks[0].w_gate.weight - models["stage1_english"].blocks[0].w_gate.weight),
        "clean_s2b_minus_s1": mat16(models["stage2b_stem_clean"].blocks[0].w_gate.weight - models["stage1_english"].blocks[0].w_gate.weight),
        "sft_s3_minus_s2b": mat16(models["stage3_posttrain_sft"].blocks[0].w_gate.weight - models["stage2b_stem_clean"].blocks[0].w_gate.weight),
    }

    # 4. Per-Layer Weight Drift Profiles
    drifts = {
        "pretrain_s0_to_s1": compute_layer_drift(models["step0_random"], models["stage1_english"]),
        "naive_s1_to_s2a": compute_layer_drift(models["stage1_english"], models["stage2a_stem_naive"]),
        "clean_s1_to_s2b": compute_layer_drift(models["stage1_english"], models["stage2b_stem_clean"]),
        "sft_s2b_to_s3": compute_layer_drift(models["stage2b_stem_clean"], models["stage3_posttrain_sft"]),
    }

    payload = {
        "embedding_xray": emb_xray,
        "traces": traces,
        "weights_16": weights_16,
        "diffs_16": diffs_16,
        "drifts": drifts,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    # Quick console highlights
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size // 1024} KB)")
    for nm, rows in drifts.items():
        avg = sum(r["total_pct"] for r in rows[1:]) / 6.0
        print(f"  Drift {nm:20s}: Embed={rows[0]['total_pct']:5.1f}% | Avg L0-L5={avg:5.1f}%")
    print("  Logit Lens (Stage 2B on 'Plants use sunlight to make'):")
    for stp in traces["stage2b_stem_clean"]["stem_attn"]["logit_lens"]:
        t0 = stp["top"][0]
        print(f"    {stp['layer']:5s} -> {t0['tok']!r:14s} ({t0['p']*100:5.1f}%) | ent={stp['entropy']:.2f}")
    print("  Logit Lens (Stage 3 SFT on 'Question: What is photosynthesis?\\nAnswer:'):")
    for stp in traces["stage3_posttrain_sft"]["qa_photo"]["logit_lens"]:
        t0 = stp["top"][0]
        print(f"    {stp['layer']:5s} -> {t0['tok']!r:18s} ({t0['p']*100:5.1f}%) | ent={stp['entropy']:.2f}")


if __name__ == "__main__":
    main()
