#!/usr/bin/env python3
"""Skeleton-only smoke without bpy. Run from the SkinTokens repo root.

  python scripts/smoke_skeleton.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XFORMERS_IGNORE_FLASH_VERSION_CHECK", "1")

import numpy as np
import torch
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.rig_package.info.asset import Asset
from src.server.spec import get_model
from src.data.transform import Transform
from src.sdpa_attention import transformers_attn_implementation


def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load_glb(path: Path) -> Asset:
    mesh = trimesh.load(str(path), force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    asset = Asset(vertices=verts, faces=faces, path=str(path), cls="articulation")
    asset.build_normals()
    return asset


def main() -> int:
    t0 = time.time()
    device = _device()
    hip = getattr(getattr(torch, "version", None), "hip", None)
    report = {
        "status": "PENDING",
        "device": device,
        "hip": hip,
        "torch": torch.__version__,
        "attn": transformers_attn_implementation(),
        "gpu": None,
        "elapsed_s": None,
        "n_joints": None,
        "output": None,
        "error": None,
    }
    if device == "cuda":
        report["gpu"] = torch.cuda.get_device_name(0)

    ckpt = ROOT / "experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt"
    glb = ROOT / "examples/giraffe.glb"
    out_json = ROOT / "results" / "giraffe_skeleton.json"
    try:
        if not ckpt.is_file():
            raise FileNotFoundError("missing checkpoint — run python download.py --model")
        model = get_model(str(ckpt), device=device)
        transform = Transform.parse(**model.transform_config["predict_transform"])
        asset = _load_glb(glb)
        transform.apply(asset)
        batch = {
            "vertices": torch.from_numpy(asset.sampled_vertices).float().to(device),
            "normals": torch.from_numpy(asset.sampled_normals).float().to(device),
            "cls": ["articulation"],
            "generate_kwargs": dict(
                max_length=2048,
                top_k=5,
                top_p=0.95,
                temperature=1.0,
                repetition_penalty=2.0,
                num_return_sequences=1,
                num_beams=int(os.environ.get("SKINTOKENS_NUM_BEAMS", "2")),
                do_sample=True,
            ),
        }
        preds = model.predict_step(batch, make_asset=False)
        det = preds["results"][0].detokenize_output
        joints = np.asarray(det.joints, dtype=np.float32)
        parents = np.asarray(det.parents)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_joints": int(joints.shape[0]),
            "joints": joints.tolist(),
            "parents": parents.tolist(),
            "attn": report["attn"],
            "device": device,
            "hip": hip,
        }
        out_json.write_text(json.dumps(payload, indent=2))
        report["status"] = "OK"
        report["n_joints"] = payload["n_joints"]
        report["output"] = str(out_json)
    except Exception as exc:
        report["status"] = "KO"
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(json.dumps(report, indent=2), file=sys.stderr)
        raise
    finally:
        report["elapsed_s"] = round(time.time() - t0, 1)
        print(json.dumps(report, indent=2))
    return 0 if report["status"] == "OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
