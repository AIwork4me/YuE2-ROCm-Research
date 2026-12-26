#!/usr/bin/env python3
"""Same-shape BF16 vs author-Python-INT8 (R) vs fused-INT8 (B) layer bench.

Loads the actual deployed A and B extensions and real model weights. Reports
single GEMV kernel, full linear layer (including activation quantization for
R/B) and numerical differences. Standalone timing evidence; does not modify
any formal generation artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

Q = Path(__file__).resolve().parents[1]


def load_ext(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def time_fn(fn, warmup=10, repeats=50, rounds=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    round_medians, allv = [], []
    for _ in range(rounds):
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
        for i in range(repeats):
            starts[i].record(); fn(); ends[i].record()
        torch.cuda.synchronize()
        vals = [s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends)]
        round_medians.append(float(np.median(vals))); allv.extend(vals)
    arr = np.asarray(allv)
    return {"median_us": float(np.median(round_medians)),
            "round_medians_us": round_medians,
            "mean_us": float(arr.mean()),
            "p05_us": float(np.percentile(arr, 5)),
            "p95_us": float(np.percentile(arr, 95)),
            "samples": len(arr), "warmup": warmup, "rounds": rounds}


def interleaved_time(funcs: dict, repeats=100, rounds=5, warmup=20):
    """Measure all functions interleaved in rotating order so GPU clock drift
    and warmup order affect every variant equally."""
    names = list(funcs)
    for _ in range(warmup):
        for n in names:
            funcs[n]()
    torch.cuda.synchronize()
    per = {n: [] for n in names}
    round_medians = {n: [] for n in names}
    for rnd in range(rounds):
        starts = {n: [] for n in names}; ends = {n: [] for n in names}
        for rep in range(repeats):
            shift = (rnd + rep) % len(names)
            order = names[shift:] + names[:shift]
            for n in order:
                s_ev = torch.cuda.Event(enable_timing=True); e_ev = torch.cuda.Event(enable_timing=True)
                s_ev.record(); funcs[n](); e_ev.record()
                starts[n].append(s_ev); ends[n].append(e_ev)
        torch.cuda.synchronize()
        for n in names:
            vals = [s_ev.elapsed_time(e_ev) * 1000.0 for s_ev, e_ev in zip(starts[n], ends[n])]
            per[n].extend(vals); round_medians[n].append(float(np.median(vals)))
    out = {}
    for n in names:
        arr = np.asarray(per[n])
        out[n] = {"median_us": float(np.median(round_medians[n])),
                  "round_medians_us": round_medians[n],
                  "mean_us": float(arr.mean()),
                  "p05_us": float(np.percentile(arr, 5)),
                  "p95_us": float(np.percentile(arr, 95)),
                  "samples": len(arr), "warmup": warmup, "rounds": rounds,
                  "order": "interleaved rotating order"}
    return out


def bench_shape(a_mod, b_mod, W_bf, W_int8, ws, x_bf, H, repeats=50, rounds=5):
    N, K = W_bf.shape
    y_bf = torch.empty((1, N), dtype=torch.bfloat16, device="cuda")
    y_dot = torch.empty((1, N), dtype=torch.bfloat16, device="cuda")
    y_r = torch.empty((1, N), dtype=torch.bfloat16, device="cuda")
    y_b = torch.empty((1, N), dtype=torch.bfloat16, device="cuda")
    hcoeff = float(torch.tensor(1.0 / math.sqrt(128), dtype=torch.bfloat16).item())

    # Reference quantized activation for prepacked single-DOT4 kernel timing.
    q_ref = torch.empty((1, K), dtype=torch.int8, device="cuda")
    s_ref = torch.empty((K // 128,), dtype=torch.float32, device="cuda")
    b_mod.quantize_act_h128(x_bf, q_ref, s_ref, hcoeff)

    def bf16_gemv():
        a_mod.linear(y_bf, x_bf, W_bf)

    def dot4_gemv():
        b_mod.linear(y_dot, q_ref, W_int8, s_ref, ws)

    def quant_python():
        xb = x_bf.to(torch.bfloat16)
        rotated = (xb.view(1, -1, 128) @ H).view(1, -1)
        blocks = rotated.view(1, -1, 128)
        scale = blocks.float().abs().amax(dim=2, keepdim=True).clamp_min(1e-8) / 127.0
        q = torch.round(blocks.float() / scale).clamp(-127, 127).to(torch.int8).view(1, -1)
        return q, scale.view(-1).float()

    def bf16_linear_full():
        out = torch.empty((1, N), dtype=torch.bfloat16, device="cuda")
        a_mod.linear(out, x_bf, W_bf)
        return out

    def r_linear_full():
        q, s = quant_python()
        out = torch.empty((1, N), dtype=torch.bfloat16, device="cuda")
        b_mod.linear(out, q, W_int8, s, ws)
        return out

    def b_linear_full():
        q = torch.empty((1, K), dtype=torch.int8, device="cuda")
        s = torch.empty((K // 128,), dtype=torch.float32, device="cuda")
        b_mod.quantize_act_h128(x_bf, q, s, hcoeff)
        out = torch.empty((1, N), dtype=torch.bfloat16, device="cuda")
        b_mod.linear(out, q, W_int8, s, ws)
        return out

    bf16_linear_full(); r_linear_full(); b_linear_full(); torch.cuda.synchronize()
    y_bf_ref = bf16_linear_full().float().cpu()
    y_r_ref = r_linear_full().float().cpu()
    y_b_ref = b_linear_full().float().cpu()
    def metrics(u, v):
        diff = u - v
        rel = float(torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(u).clamp_min(1e-12))
        return {"max_abs": float(diff.abs().max()), "rel_l2": rel,
                "exact_equal_fraction": float((u == v).float().mean())}
    timings = interleaved_time({
        "A_bf16_single_gemv_kernel": bf16_gemv,
        "B_dot4_single_gemv_kernel_prepacked": dot4_gemv,
        "R_python_quant_only": quant_python,
        "A_bf16_linear_full": bf16_linear_full,
        "R_int8_python_quant_linear_full": r_linear_full,
        "B_int8_fused_quant_linear_full": b_linear_full,
    }, repeats=repeats, rounds=rounds)
    ratios = {
        "single_kernel_A_over_B": timings["A_bf16_single_gemv_kernel"]["median_us"] /
                                 timings["B_dot4_single_gemv_kernel_prepacked"]["median_us"],
        "full_linear_A_over_B": timings["A_bf16_linear_full"]["median_us"] /
                                timings["B_int8_fused_quant_linear_full"]["median_us"],
        "full_linear_A_over_R": timings["A_bf16_linear_full"]["median_us"] /
                                timings["R_int8_python_quant_linear_full"]["median_us"],
        "full_linear_R_over_B": timings["R_int8_python_quant_linear_full"]["median_us"] /
                                timings["B_int8_fused_quant_linear_full"]["median_us"],
    }
    return {
        "N": N, "K": K, "timings": timings, "ratios": ratios,
        "numerics": {"R_vs_A": metrics(y_r_ref, y_bf_ref),
                     "B_vs_A": metrics(y_b_ref, y_bf_ref),
                     "B_vs_R": metrics(y_b_ref, y_r_ref)},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-ext", type=Path, required=True)
    ap.add_argument("--b-ext", type=Path, required=True)
    ap.add_argument("--bf16-model", type=Path, required=True)
    ap.add_argument("--int8-delta", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Q / "evidence/performance/layer_bench.json")
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--rounds", type=int, default=5)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("GPU unavailable")
    a_mod = load_ext(args.a_ext, "yue2_gemv")
    b_mod = load_ext(args.b_ext, "yue2_int8_block_gemv_12c4e7fc6b19df56")
    # Raise and stabilize GPU clocks before microbenchmarking tiny kernels;
    # otherwise the first timed function runs at idle clocks and is biased slow.
    warm = torch.randn(1024, 1024, dtype=torch.bfloat16, device="cuda")
    t_end = time.monotonic() + 2.0
    while time.monotonic() < t_end:
        warm = (warm @ warm) * 0.0001
    torch.cuda.synchronize()
    del warm
    torch.cuda.empty_cache()
    from safetensors import safe_open
    specs = [
        ("self_attn.q_proj", "model.layers.0.self_attn.q_proj", 2048, 2048),
        ("mlp.gate_proj", "model.layers.0.mlp.gate_proj", 6144, 2048),
        ("mlp.down_proj", "model.layers.0.mlp.down_proj", 2048, 6144),
        ("self_attn.k_proj", "model.layers.0.self_attn.k_proj", 1024, 2048),
    ]
    report = {
        "schema": "yue2-qual-layer-bench/1",
        "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(0),
        "gpu_arch": torch.cuda.get_device_properties(0).gcnArchName,
        "torch": torch.__version__, "hip": torch.version.hip,
        "scope": "same-shape controlled layer benchmark with deployed A/B extensions; no formal artifacts changed",
        "shapes": [],
    }
    with safe_open(str(args.bf16_model), framework="pt", device="cpu") as bf16_f, \
            safe_open(str(args.int8_delta), framework="pt", device="cpu") as i8_f:
        for label, prefix, N, K in specs:
            W_bf = bf16_f.get_tensor(prefix + ".weight").to("cuda")
            W_i8 = i8_f.get_tensor(prefix + ".weight_int8").to("cuda").contiguous()
            ws = i8_f.get_tensor(prefix + ".weight_scale").float().to("cuda").contiguous()
            torch.manual_seed(74074)
            x_bf = (torch.randn(1, K, device="cuda", dtype=torch.float32) * 1.3).to(torch.bfloat16)
            h = torch.ones((1, 1), dtype=torch.float32)
            while h.shape[0] < 128:
                h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
            H = (h / math.sqrt(128)).to(torch.bfloat16).to("cuda")
            row = bench_shape(a_mod, b_mod, W_bf, W_i8, ws, x_bf, H,
                              repeats=args.repeats, rounds=args.rounds)
            row["label"] = label
            report["shapes"].append(row)
            print(label, row["ratios"], flush=True)
            del W_bf, W_i8, ws, x_bf, H
            torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"out": str(args.out), "shapes": len(report["shapes"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
