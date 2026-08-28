"""Top-level name SkinTokens imports first: `from flash_attn_interface import flash_attn_func`.

On NVIDIA with flash-attn installed this file is unused (the real package wins if
it is earlier on sys.path). On ROCm this repo-root module is the fallback so
the try-branch in tokenrig / skin VAE / Michelangelo succeeds without CUDA kernels.
"""
from src.sdpa_attention import flash_attn_func

__all__ = ["flash_attn_func"]
