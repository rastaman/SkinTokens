"""PyTorch SDPA stand-in for Dao-AILab flash-attn.

NVIDIA flash-attn is CUDA-only. On ROCm/HIP (and older NVIDIA GPUs) this module
exposes the same `flash_attn_func` layout the SkinTokens sources already call:
input `[B, S, H, D]`, output `([B, S, H, D], None)`.

The permutes match `src/model/skin_vae/attention_processor.py`'s own fallback.
`repeat_interleave` covers grouped-query attention (K/V heads < Q heads).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def flash_attn_func(q, k, v, *args, **kwargs):
    """flash-attn layout in, (tensor, lse=None) out."""
    q = q.permute(0, 2, 1, 3)
    k = k.permute(0, 2, 1, 3)
    v = v.permute(0, 2, 1, 3)

    if q.shape[1] != k.shape[1]:
        repeat = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)

    out = F.scaled_dot_product_attention(
        q, k, v, is_causal=bool(kwargs.get("causal", False))
    )
    return out.permute(0, 2, 1, 3), None


def transformers_attn_implementation() -> str:
    """Qwen3 `from_config` / `from_pretrained` attention backend."""
    try:
        import flash_attn  # noqa: F401

        return "flash_attention_2"
    except Exception:
        return "sdpa"


__all__ = ["flash_attn_func", "transformers_attn_implementation"]
