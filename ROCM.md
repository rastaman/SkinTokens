# SkinTokens on ROCm / HIP (no flash-attn)

This fork (`rastaman/SkinTokens`, branch `feat/rocm-sdpa`) runs TokenRig
inference when Dao-AILab `flash-attn` is **not** installed.

Status legend: `OK` / `KO` / `WARN` / `PENDING` / `BLOCKED` / `DEFER` / `NA`.

## Why

Upstream SkinTokens documents NVIDIA, CUDA >= 12.1, Ampere+, and a required
`flash-attn` install. The Python sources have **no `.cu` files**. The CUDA-shaped
blockers are:

1. `from flash_attn_interface import flash_attn_func` with no third fallback
   (except in `attention_processor.py`, which already uses SDPA).
2. Qwen3 `attn_implementation="flash_attention_2"` / `_attn_implementation=...`
   which `transformers` refuses when `flash-attn` is absent.

## What changed

| File | Change |
|------|--------|
| `src/sdpa_attention.py` | SDPA `flash_attn_func` + `transformers_attn_implementation()` |
| `flash_attn_interface.py` | Repo-root name the existing try-imports already look for |
| `src/model/tokenrig.py` | SDPA last-resort import; `attn_implementation` auto `sdpa` |
| `src/model/skin_vae_model.py` | SDPA last-resort import |
| `src/server/spec.py` | `get_model()` uses `transformers_attn_implementation()` |

NVIDIA + `flash-attn` still takes the original path. ROCm / CPU torch without
that package uses SDPA (slower: `WARN`).

Do **not** set `HSA_OVERRIDE_GFX_VERSION` on RDNA 3.5 (`gfx1150`). Native arch
only. Do **not** `pip install flash-attn` or `spconv-cu*` on AMD (CUDA wheels).

## Validated

`PENDING` until giraffe smoke JSON is `OK` on zlab (Radeon 890M, gfx1150,
ROCm 7.2, PyTorch 2.12+rocm). Homelab notes:
`comfyui` repo `docs/UNIRIG_ROCM_PORT_HANDOFF.md`.

## Credits

Upstream: Tsinghua / VAST-AI-Research / Tripo. SDPA shim idea matches the
fallback already in `attention_processor.py` and the PYTHONPATH shim in
[hec-ovi/text-to-3D-skill](https://github.com/hec-ovi/text-to-3D-skill)
(gfx1151). This fork inlines that so a clone works without a sidecar path.

Human + AI-assisted bring-up: see `ATTRIBUTION-ROCM.md`.
