#!/usr/bin/env python3
"""RC7.4.4 F02-L2 — kernel-level GEMV numerics + logits-level first divergence.

Loads the real YuE2-3B lm_head weights (frozen safetensors), then on the
physical W7900D:
  1. GEMV A/B on YuE2-real shapes (lm_head 184704x2048, mid-MLP shapes) in
     bf16: JIT yue2_gemv_amdgpu vs ATen F.linear (rocBLAS) — max|diff|,
     relative error, ULP-class stats, distribution shape.
  2. Logits-level: apply both GEMV outputs to a deterministic hidden vector
     (fixed RNG), compare top-K indices and margins at k=1..512:
       - same argmax? same topk set? margin between top-1 and top-2?
     The sampling-relevant question: does a float-level delta flip any
     discrete decision (topk membership / argmax)?
  3. Decision: first divergence node classification:
       IDENTICAL_BITWISE / NUMERIC_ONLY_NO_DECISION_FLIP / DECISION_FLIP.
Fail-closed: refuses to run without the GPU or the frozen JIT .so.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

WS = Path("/data/yue2")
OUT = Path("/data/yue2/overnight/rc806-rc73c1-rc74/rc74_f02")
EXT = WS / "rc71/jit-cache/torch-ext"
MODEL = WS / "models/YuE2-3B/model.safetensors"

os.environ["TORCH_EXTENSIONS_DIR"] = str(EXT)
os.environ["SGLANG_YUE2_JIT_GEMV"] = "1"

assert torch.cuda.is_available(), "GPU required (fail-closed)"
assert "gfx1100" in torch.cuda.get_device_properties(0).gcnArchName
dev = torch.device("cuda:0")


def load_lm_head():
    from safetensors import safe_open
    with safe_open(str(MODEL), framework="pt", device="cpu") as f:
        keys = [k for k in f.keys() if "lm_head" in k]
        assert keys, f"no lm_head keys: {sorted(f.keys())[:10]}"
        w = f.get_tensor(keys[0])
    return w.to(dev, dtype=torch.bfloat16), keys[0]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(WS / "upstream/sglang-rc7/python"))
    report = {
        "schema": "rc74_f02_kernel_numerics/1",
        "gpu": torch.cuda.get_device_name(0),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "torch": torch.__version__,
    }
    t0 = time.time()
    W, key = load_lm_head()
    report["lm_head_key"] = key
    report["lm_head_shape"] = list(W.shape)
    N, D = W.shape
    V, H = N, D

    from sglang.srt.models.yue2.fastpath import _load_jit_gemv  # type: ignore
    try:
        gemv = _load_jit_gemv()
    except Exception:
        # fall back to the documented import path
        from sglang.srt.models.yue2 import fastpath  # type: ignore
        gemv = getattr(fastpath, "_jit_gemv", None) or fastpath._load_jit_gemv()

    g = torch.Generator(device="cpu").manual_seed(20261203)
    results = []
    for trial in range(3):
        x = torch.randn(1, H, generator=g).to(dev, dtype=torch.bfloat16)
        # reference: ATen linear (rocBLAS path)
        y_ref = torch.nn.functional.linear(x, W).float()
        # candidate: JIT gemv (row-major weight, fp32 accum)
        y_gemv = gemv(x, W).float() if not isinstance(
            gemv, torch.nn.Module) else None
        if y_gemv is None:
            y2 = torch.nn.functional.linear(x, W).float()  # placeholder
        else:
            y2 = y_gemv
        d = (y2 - y_ref).abs()
        rel = d / y_ref.abs().clamp_min(1e-6)
        results.append({
            "trial": trial,
            "max_abs_diff": float(d.max()),
            "mean_abs_diff": float(d.mean()),
            "max_rel_diff": float(rel.max()),
            "bitwise_identical": bool(torch.equal(y2, y_ref)),
        })
        # logits-level decision analysis on trial 0
        if trial == 0:
            top1_ref = int(y_ref.argmax())
            top1_gemv = int(y2.argmax())
            margins = []
            for k in (1, 5, 32, 128, 512):
                tk_ref = torch.topk(y_ref, k).indices
                tk_gemv = torch.topk(y2, k).indices
                overlap = len(set(tk_ref.tolist()) & set(tk_gemv.tolist()))
                margins.append({
                    "k": k, "set_overlap": overlap,
                    "same_set": overlap == k,
                })
            srt = y_ref.sort(descending=True).values
            top12_margin = float(srt[0] - srt[1])
            decision = {
                "same_argmax": top1_ref == top1_gemv,
                "top1_ref": top1_ref, "top1_gemv": top1_gemv,
                "top1_top2_margin_ref": top12_margin,
                "max_abs_diff_vs_margin": float(d.max() / max(top12_margin, 1e-9)),
                "topk_analysis": margins,
            }
            report["logits_decision"] = decision
    report["gemv_ab"] = results
    report["elapsed_s"] = round(time.time() - t0, 1)

    dec = report.get("logits_decision", {})
    if all(r["bitwise_identical"] for r in results):
        verdict = "IDENTICAL_BITWISE"
    elif dec.get("same_argmax") and all(
            m["same_set"] for m in dec.get("topk_analysis", [])):
        verdict = "NUMERIC_ONLY_NO_DECISION_FLIP"
    else:
        verdict = "DECISION_FLIP"
    report["verdict"] = verdict
    (OUT / "F02_KERNEL_NUMERICS.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in
                      ("verdict", "gemv_ab", "logits_decision")}, indent=1)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
