# Attribution (ROCm / SDPA fork)

Prepared by **Rastaman** (Expansible / iWars homelab) with assistance from
**AI coding agents** (Cursor). Validated on AMD Radeon 890M (gfx1150), ROCm 7.2,
PyTorch 2.12+rocm — see smoke JSON in the homelab `comfyui` repo when status
is `OK`.

SkinTokens / TokenRig are upstream work by Tsinghua /
[VAST-AI-Research](https://github.com/VAST-AI-Research) and
[Tripo](https://www.tripo3d.ai). This fork only adds a PyTorch SDPA attention
path so inference can run without NVIDIA `flash-attn`.

The SDPA `flash_attn_func` layout is the same as the fallback already present
in upstream `src/model/skin_vae/attention_processor.py`. A PYTHONPATH-only
variant of that idea was documented by
[hec-ovi/text-to-3D-skill](https://github.com/hec-ovi/text-to-3D-skill).
