#!/usr/bin/env python3
"""RC7.4-PERF.3-SAFE SAFE-03: real-weight GEMV performance, rows4 vs rows1.

Measures warm- and cold-cache latency per production shape on the actual
YuE2-3B weights, plus a calls-per-token weighted aggregate. Bandwidth is
*b logical* (bytes moved / wall time); no hardware counters are read, so this
is not a claim about physical GDDR6 utilization.
"""
from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path

import torch

os.environ.setdefault("SGLANG_YUE2_JIT_GEMV", "1")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/data/yue2/jit-cache")
os.environ.setdefault("CPATH", "/opt/rocm/include")
MODEL = os.environ.get("YUE2_MODEL_DIR", "/data/yue2/models/YuE2-3B")
VAE = os.environ.get("YUE2_VAE_DIR", "/data/yue2/models/YuE2-Vae-legacy")
OUT = Path(os.environ.get("RC74SAFE_OUT", "/data/yue2/experiments/out"))

BENCH_SHAPES = [
    ("q_proj", 2048, 2048), ("k_proj", 1024, 2048), ("v_proj", 1024, 2048),
    ("o_proj", 2048, 2048), ("gate_proj", 6144, 2048), ("up_proj", 6144, 2048),
    ("down_proj", 2048, 6144), ("lm_head", 184704, 2048),
    ("fused_qkv", 4096, 2048), ("fused_gate_up", 12288, 2048),
]
# per decoded token in the unfused layout: 28 layers x {q,k,v,o,gate,up,down} + lm_head
CALLS_UNFUSED = {"q_proj": 28, "k_proj": 28, "v_proj": 28, "o_proj": 28,
                 "gate_proj": 28, "up_proj": 28, "down_proj": 28, "lm_head": 1}
CALLS_FUSED = {"fused_qkv": 28, "o_proj": 28, "fused_gate_up": 28,
               "down_proj": 28, "lm_head": 1}


def bench(fn, flush, reps, cold):
    times = []
    for _ in range(reps):
        if cold and flush is not None:
            flush.zero_()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return out, times


def main() -> int:
    from sglang.srt.model_loader.yue2_loader import Yue2Runtime
    from sglang.srt.models.yue2 import gemv_amdgpu

    rt = Yue2Runtime.from_paths(MODEL, VAE, torch.device("cuda:0"))
    model = rt.model.eval()
    torch.set_grad_enabled(False)
    gemv_amdgpu._module()
    flush = torch.empty(64 * 1024 * 1024 // 4, dtype=torch.float32, device="cuda:0")
    # L2 flush on this GPU is 6MB; 64MB streaming write is sufficient.
    shapes = {}
    for name, n, k in BENCH_SHAPES:
        w = torch.empty((n, k), dtype=torch.bfloat16, device="cuda:0")
        if name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            src = getattr(model.model.layers[0].self_attn, name).weight
            w[:] = src
        elif name in ("gate_proj", "up_proj", "down_proj"):
            src = getattr(model.model.layers[0].mlp, name).weight
            w[:] = src
        elif name == "lm_head":
            w[:] = model.lm_head.weight
        elif name == "fused_qkv":
            layer = model.model.layers[0]
            w[:] = torch.cat([layer.self_attn.q_proj.weight, layer.self_attn.k_proj.weight,
                              layer.self_attn.v_proj.weight], dim=0)
        elif name == "fused_gate_up":
            layer = model.model.layers[0]
            w[:] = torch.cat([layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight], dim=0)
        shapes[name] = w
    x = {kk: torch.randn(1, kk, dtype=torch.bfloat16, device="cuda:0")
         for _, _, kk in BENCH_SHAPES}

    results = {}
    for name, n, k in BENCH_SHAPES:
        w = shapes[name]
        wx = x[k]
        entry = {"shape": [n, k], "weight_bytes": w.numel() * 2,
                 "logical_bytes": (w.numel() + k + n) * 2}
        for mode, rows1 in (("rows4", False), ("rows1", True)):
            os.environ["SGLANG_YUE2_JIT_GEMV_ROWS1"] = "1" if rows1 else "0"
            gemv_amdgpu.linear(wx, w)
            cold_out, cold = bench(lambda: gemv_amdgpu.linear(wx, w), flush, 5, True)
            warm_out, warm = bench(lambda: gemv_amdgpu.linear(wx, w), None, 30, False)
            entry[mode] = {
                "cold_ms_median": statistics.median(cold),
                "cold_ms_min": min(cold),
                "cold_ms_max": max(cold),
                "warm_ms_median": statistics.median(warm),
                "warm_ms_p95": sorted(warm)[int(len(warm) * 0.95) - 1],
                "warm_cv": statistics.pstdev(warm) / statistics.mean(warm),
                "logical_gbps_cold": entry["logical_bytes"] / (statistics.median(cold) * 1e6),
                "logical_gbps_warm": entry["logical_bytes"] / (statistics.median(warm) * 1e6),
            }
        entry["cold_speedup_rows1"] = entry["rows4"]["cold_ms_median"] / entry["rows1"]["cold_ms_median"]
        entry["warm_speedup_rows1"] = entry["rows4"]["warm_ms_median"] / entry["rows1"]["warm_ms_median"]
        results[name] = entry
        print(f"{name:15} {n}x{k} cold {entry['rows4']['cold_ms_median']:.3f} -> "
              f"{entry['rows1']['cold_ms_median']:.3f} ms "
              f"({entry['cold_speedup_rows1']:.3f}x)", flush=True)

    def weighted(calls, field):
        total = sum(results[name][field]["cold_ms_median"] * count for name, count in calls.items())
        return total

    unfused_r4 = weighted(CALLS_UNFUSED, "rows4")
    unfused_r1 = weighted(CALLS_UNFUSED, "rows1")
    fused_r4 = weighted(CALLS_FUSED, "rows4")
    fused_r1 = weighted(CALLS_FUSED, "rows1")
    payload = {
        "schema": "rc74safe-kernel-perf/1",
        "device": torch.cuda.get_device_name(0),
        "gcn_arch": torch.cuda.get_device_properties(0).gcnArchName,
        "l2_cache_bytes": torch.cuda.get_device_properties(0).L2_cache_size,
        "torch": torch.__version__, "hip": torch.version.hip,
        "method": "CUDA events avoided; perf_counter around synchronized call; "
                  "cold = 64MB L2-flush write before each rep; warm = 30 back-to-back",
        "shapes": results,
        "weighted_unfused_ms_per_token": {
            "rows4": unfused_r4, "rows1": unfused_r1,
            "speedup": unfused_r4 / unfused_r1},
        "weighted_fused_ms_per_token": {
            "rows4": fused_r4, "rows1": fused_r1,
            "speedup": fused_r4 / fused_r1},
        "calls_per_token": {"unfused": CALLS_UNFUSED, "fused": CALLS_FUSED},
        "bandwidth_scope": "logical bytes/time; hardware counters NOT read; "
                           "not a physical GDDR6 utilization claim",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "B4_SAFE_KERNEL_PERFORMANCE.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps({"unfused": payload["weighted_unfused_ms_per_token"],
                      "fused": payload["weighted_fused_ms_per_token"]}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
