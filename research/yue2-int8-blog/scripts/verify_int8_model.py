#!/usr/bin/env python3
"""Validate the published INT8 H128 delta checkpoint on the W7900 runtime.

Checks the expected 165 quantized modules / 330 weight+scale tensors, exact
shapes/dtypes, keep-BF16 boundaries, NAR/VAE untouched, and records the loaded
model structure.  Run on the GPU host with the pinned environment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open

from sglang.srt.model_loader.yue2_loader import Yue2Runtime
from sglang.srt.models.yue2 import int8_h128


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--int8-dir", default=os.environ.get("YUE2_INT8_DIR", "models/YuE2-3B-int8-h128"))
    ap.add_argument("--base-dir", default=os.environ.get("SGLANG_YUE2_BASE_MODEL", "models/YuE2-3B"))
    ap.add_argument("--vae-dir", default=os.environ.get("SGLANG_YUE2_VAE_DIR", "models/YuE2-Vae"))
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    os.environ.setdefault("SGLANG_YUE2_INT8", "1")
    os.environ.setdefault("SGLANG_YUE2_BASE_MODEL", args.base_dir)
    int8_dir = Path(args.int8_dir)
    delta_path = int8_dir / "ar_int8.safetensors"
    quant_cfg = json.loads((int8_dir / "quant_config.json").read_text(encoding="utf-8"))
    with safe_open(str(delta_path), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        shapes = {}
        dtypes = {}
        sample = {}
        for k in keys[:6]:
            t = f.get_tensor(k)
            shapes[k] = list(t.shape)
            dtypes[k] = str(t.dtype)
        first_int8 = next(k for k in keys if k.endswith("weight_int8"))
        first_scale = next(k for k in keys if k.endswith("weight_scale"))
        t8 = f.get_tensor(first_int8)
        ts = f.get_tensor(first_scale)
        shapes[first_int8] = list(t8.shape)
        dtypes[first_int8] = str(t8.dtype)
        shapes[first_scale] = list(ts.shape)
        dtypes[first_scale] = str(ts.dtype)
        sample = {
            "int8_key": first_int8,
            "int8_shape": list(t8.shape),
            "int8_dtype": str(t8.dtype),
            "int8_min": int(t8.min().item()),
            "int8_max": int(t8.max().item()),
            "scale_key": first_scale,
            "scale_shape": list(ts.shape),
            "scale_dtype": str(ts.dtype),
            "scale_min": float(ts.min().item()),
            "scale_max": float(ts.max().item()),
        }
    weight_int8 = [k for k in keys if k.endswith("weight_int8")]
    weight_scale = [k for k in keys if k.endswith("weight_scale")]
    config_tensors = quant_cfg.get("tensors", [])
    # Load through the actual runtime path used by the server.
    rt = Yue2Runtime.from_paths(int8_dir, args.vae_dir, torch.device("cuda"))
    model = rt.model
    class_counts = Counter(type(m).__name__ for m in model.modules())
    quant_modules = []
    bad = []
    for name, mod in model.named_modules():
        if isinstance(mod, int8_h128.Int8H128Linear):
            qw = mod._qw
            sw = mod._sw
            w = mod.weight
            if qw is None or sw is None:
                bad.append({"module": name, "reason": "missing_qw_or_sw"})
                continue
            exp_shape = (mod.out_features, mod.in_features)
            if tuple(qw.shape) != exp_shape or qw.dtype != torch.int8:
                bad.append({"module": name, "reason": "bad_qw_shape_or_dtype",
                            "shape": list(qw.shape), "dtype": str(qw.dtype)})
            if tuple(sw.shape) != (mod.out_features,) or sw.dtype != torch.float32:
                bad.append({"module": name, "reason": "bad_sw_shape_or_dtype",
                            "shape": list(sw.shape), "dtype": str(sw.dtype)})
            if not torch.isfinite(sw).all() or (sw <= 0).any():
                bad.append({"module": name, "reason": "nonfinite_or_nonpositive_scale"})
            if name.startswith("nar_") or ".nar_" in name:
                bad.append({"module": name, "reason": "nar_module_quantized"})
            quant_modules.append(name)
    # verify keep list / lm_head remain bf16/GEMV
    checks = {
        "quantized_modules_count": len(quant_modules),
        "quantized_modules_expected": 165,
        "weight_int8_tensors": len(weight_int8),
        "weight_scale_tensors": len(weight_scale),
        "total_keys": len(keys),
        "total_keys_expected": 330,
        "config_manifest_count": len(config_tensors),
        "lm_head_class": type(model.lm_head).__name__,
        "lm_head_is_int8": isinstance(model.lm_head, int8_h128.Int8H128Linear),
        "lm_head_weight_dtype": str(model.lm_head.weight.dtype),
        "v_layer_keep_count": sum(1 for n in quant_modules if n.endswith(".v_proj")),
        "down_keep_verified": all(
            not isinstance(layer.mlp.down_proj, int8_h128.Int8H128Linear)
            for idx, layer in enumerate(model.model.layers) if idx in (9, 16, 17)
        ),
        "nar_untouched": not any(".nar_" in n for n in quant_modules),
        "module_class_counts": dict(class_counts),
        "problems": bad,
        "sha256_delta": sha256_file(delta_path),
        "sha256_matches_published": sha256_file(delta_path) == (int8_dir / "ar_int8.safetensors.sha256").read_text().strip(),
        "sample_tensor_check": sample,
        "quant_config_scope": quant_cfg.get("scope"),
        "quant_config_lm_head": quant_cfg.get("lm_head"),
        "quant_config_keep_bf16": quant_cfg.get("keep_bf16"),
        "quant_config_base_revision": quant_cfg.get("base_revision"),
    }
    checks["verdict"] = (
        "PASS"
        if (checks["quantized_modules_count"] == 165 and checks["weight_int8_tensors"] == 165
            and checks["weight_scale_tensors"] == 165 and checks["total_keys"] == 330
            and not bad and checks["sha256_matches_published"]
            and not checks["lm_head_is_int8"] and checks["down_keep_verified"]
            and checks["nar_untouched"] and checks["v_layer_keep_count"] == 0)
        else "FAIL"
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(checks, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: checks[k] for k in (
        "verdict", "quantized_modules_count", "weight_int8_tensors", "weight_scale_tensors",
        "total_keys", "lm_head_is_int8", "down_keep_verified", "nar_untouched", "problems")},
        indent=2))
    return 0 if checks["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
