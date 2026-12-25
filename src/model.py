"""Transparent Modern Transformer (~12.2M params) Written for Learning From Zero.

Every block mirrors real modern LLMs (Llama 3 / SmolLM2 / Qwen2.5):
  1. Token Embedding Lookup Table E (vocab_size x d_model)
  2. RMSNorm (keeps activation magnitudes stable)
  3. Multi-Head Causal Self-Attention with RoPE (2D geometric position rotations)
  4. SwiGLU Feed-Forward MLP (expand 4x -> SiLU gate -> shrink back)
  5. Residual Connections (x = x + delta) + Tied Output Un-Embedding Head

Also includes `forward_with_trace()` to extract REAL attention matrices, embeddings,
and MLP gate activations directly for the interactive Lesson 0-5 visual guide.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TeacherConfig:
    vocab_size: int = 4096
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    d_ffn: int = 1536
    max_seq_len: int = 256
    rms_eps: float = 1e-5
    rope_theta: float = 10000.0


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """2D rotation per head-dim pair so Q · K depends cleanly on relative token distance."""
    half = x.size(-1) // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x.float() * cos.float() + rot.float() * sin.float()).to(x.dtype)


class TeacherBlock(nn.Module):
    def __init__(self, cfg: TeacherConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.eps = cfg.rms_eps

        self.norm1 = nn.Parameter(torch.ones(cfg.d_model))
        self.norm2 = nn.Parameter(torch.ones(cfg.d_model))

        # Horizontal Engine: Self-Attention (Q, K, V, O)
        self.w_q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_v = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        # Vertical Engine: SwiGLU MLP (gate, up, down)
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ffn, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ffn, bias=False)
        self.w_down = nn.Linear(cfg.d_ffn, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, D = x.shape

        # 1. Self-Attention (words copy info sideways)
        h1 = rms_norm(x, self.norm1, self.eps)
        q = apply_rope(self.w_q(h1).view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(self.w_k(h1).view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = self.w_v(h1).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        attn_probs = None
        if return_attn:
            scores = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
            mask = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
            attn_probs = F.softmax(scores, dim=-1)
            at = (attn_probs.to(v.dtype) @ v)
        else:
            at = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        x = x + self.w_o(at.transpose(1, 2).contiguous().view(B, T, D))

        # 2. SwiGLU MLP (static weight memory + nonlinear gates)
        h2 = rms_norm(x, self.norm2, self.eps)
        ff = self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        x = x + ff
        return x, attn_probs


class TeacherGPT(nn.Module):
    def __init__(self, cfg: TeacherConfig):
        super().__init__()
        self.cfg = cfg
        self.head_dim = cfg.d_model // cfg.n_heads

        # Step 2: Embedding table E (vocab_size x d_model), tied to output projection
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TeacherBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = nn.Parameter(torch.ones(cfg.d_model))

        # Precompute RoPE cos/sin table
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        pos = torch.arange(cfg.max_seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        # Step 0: Small Gaussian random initialization (~N(0, 0.02)) so sums stay stable!
        std = 0.02
        nn.init.normal_(self.tok_emb.weight, 0.0, std)
        resid_std = std / math.sqrt(2.0 * self.cfg.n_layers)
        for blk in self.blocks:
            for lin in (blk.w_q, blk.w_k, blk.w_v, blk.w_gate, blk.w_up):
                nn.init.normal_(lin.weight, 0.0, std)
            nn.init.normal_(blk.w_o.weight, 0.0, resid_std)
            nn.init.normal_(blk.w_down.weight, 0.0, resid_std)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        T = ids.size(1)
        x = self.tok_emb(ids)
        cos = self.cos[:T].unsqueeze(0).unsqueeze(0)
        sin = self.sin[:T].unsqueeze(0).unsqueeze(0)
        for blk in self.blocks:
            x, _ = blk(x, cos, sin, return_attn=False)
        h = rms_norm(x, self.final_norm, self.cfg.rms_eps)
        return F.linear(h, self.tok_emb.weight)

    @torch.inference_mode()
    def forward_with_trace(self, ids: torch.Tensor) -> dict:
        """Return real logits + real attention maps + layer-0 MLP sample for visualization."""
        self.eval()
        T = ids.size(1)
        x0 = self.tok_emb(ids)
        cos = self.cos[:T].unsqueeze(0).unsqueeze(0)
        sin = self.sin[:T].unsqueeze(0).unsqueeze(0)
        x = x0
        attns = []
        for blk in self.blocks:
            x, a = blk(x, cos, sin, return_attn=True)
            attns.append(a[0].cpu())  # (n_heads, T, T)
        h = rms_norm(x, self.final_norm, self.cfg.rms_eps)
        logits = F.linear(h, self.tok_emb.weight)
        return {
            "logits": logits[0].cpu(),
            "attns": attns,
            "emb_first_tok_8": x0[0, 0, :8].float().cpu().tolist(),
        }

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: list[int],
        max_new: int = 80,
        temp: float = 0.0,
        top_k: int = 20,
        eos_id: int | None = None,
        stop_ids: list[int] | None = None,
        seed: int = 42,
    ) -> list[int]:
        self.eval()
        dev = self.tok_emb.weight.device
        rng = torch.Generator(device=dev).manual_seed(seed)
        seq = list(prompt_ids)
        gen: list[int] = []
        for _ in range(max_new):
            ctx = seq[-self.cfg.max_seq_len :]
            bx = torch.tensor([ctx], dtype=torch.long, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                lg = self.forward(bx)[0, -1].float()
            if temp <= 1e-5:
                nxt = int(lg.argmax().item())
            else:
                lg = lg / temp
                if top_k > 0:
                    v, ix = torch.topk(lg, min(top_k, lg.size(-1)))
                    probs = F.softmax(v, dim=-1)
                    nxt = int(ix[torch.multinomial(probs, 1, generator=rng)].item())
                else:
                    probs = F.softmax(lg, dim=-1)
                    nxt = int(torch.multinomial(probs, 1, generator=rng).item())
            if eos_id is not None and nxt == eos_id:
                break
            seq.append(nxt)
            gen.append(nxt)
            if stop_ids and len(gen) >= len(stop_ids) and gen[-len(stop_ids) :] == stop_ids:
                break
        return gen
