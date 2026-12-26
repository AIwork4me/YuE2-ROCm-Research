#!/usr/bin/env python3
"""Run standalone INT8 WMMA hardware validation and DOT4 comparison.

This experiment is isolated from formal arm B. It verifies signed INT8 x INT8
-> INT32 WMMA boundaries against CPU integer reference, checks actual YuE2
matrix shapes, and times DOT4 vs padded WMMA for M=1 plus WMMA throughput at
M>1 separately. Raw results are written to JSON for evidence packaging.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.cpp_extension import load

HERE = Path(__file__).resolve().parent
Q = HERE.parents[1]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_ext(build_dir: Path):
    build_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx1100")
    return load(name="yue2_wmma_probe", sources=[str(HERE / "wmma_probe.cu")],
                build_directory=str(build_dir),
                extra_cflags=["-O3", "-std=c++20"], extra_ldflags=["-O3"],
                verbose=False)


def time_fn(fn, warmup=10, repeats=50, rounds=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    round_medians = []
    all_samples = []
    for _ in range(rounds):
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
        for i in range(repeats):
            starts[i].record()
            fn()
            ends[i].record()
        torch.cuda.synchronize()
        vals = np.array([s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends)])
        all_samples.extend(vals.tolist())
        round_medians.append(float(np.median(vals)))
    arr = np.asarray(all_samples)
    return {
        "median_us": float(statistics.median(round_medians)),
        "round_medians_us": round_medians,
        "mean_us": float(arr.mean()),
        "p05_us": float(np.percentile(arr, 5)),
        "p95_us": float(np.percentile(arr, 95)),
        "samples": len(arr),
        "warmup": warmup,
        "rounds": rounds,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", type=Path,
                    default=Path(os.environ.get("WMMA_PROBE_BUILD", "wmma_probe_build_local")))
    ap.add_argument("--out", type=Path, default=Q / "evidence/isa/wmma_probe.json")
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("GPU unavailable")
    props = torch.cuda.get_device_properties(0)
    mod = build_ext(args.build_dir)
    torch.cuda.set_device(0)
    report = {
        "schema": "yue2-qual-wmma-probe/1",
        "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": {"name": torch.cuda.get_device_name(0),
                   "gcn_arch": props.gcnArchName,
                   "multi_processor_count": props.multi_processor_count,
                   "torch": torch.__version__, "hip": torch.version.hip},
        "source": {"path": "scripts/wmma_probe/wmma_probe.cu",
                   "sha256": sha(HERE / "wmma_probe.cu")},
        "scope": "standalone hardware/operator experiment; not mixed into formal B",
        "signed_int8_wmma": {},
        "real_shapes": [],
        "m_gt_1_throughput": [],
    }
    # 1) Signed boundary and random exact integer checks (16x16x16 tiles).
    patterns = {
        "min_x_min": (-128, -128),
        "max_x_max": (127, 127),
        "min_x_max": (-128, 127),
        "max_x_min": (127, -128),
    }
    signed = {}
    for name, (av, bv) in patterns.items():
        A = torch.full((16, 16), av, dtype=torch.int8, device="cuda")
        Bt = torch.full((16, 16), bv, dtype=torch.int8, device="cuda")
        got = mod.wmma_matmul_ref(A, Bt).cpu().to(torch.int64).numpy()
        expected = A.cpu().to(torch.int64).numpy() @ Bt.cpu().to(torch.int64).numpy().T
        ok = bool(np.array_equal(got, expected))
        signed[name] = {"a": av, "b": bv, "expected": int(expected[0, 0]),
                        "got": int(got[0, 0]), "exact_match": ok}
    rng = np.random.default_rng(831001)
    rand_ok = True
    rand_max_abs = 0
    for trial in range(5):
        A = torch.from_numpy(rng.integers(-128, 128, size=(16, 64), dtype=np.int16).astype(np.int8)).cuda()
        Bt = torch.from_numpy(rng.integers(-128, 128, size=(16, 64), dtype=np.int16).astype(np.int8)).cuda()
        got = mod.wmma_matmul_ref(A, Bt).cpu().to(torch.int64).numpy()
        # Kernel treats Bt as N x K col-major B; true B is Bt.T -> A @ Bt.T
        expected = A.cpu().to(torch.int64).numpy() @ Bt.cpu().to(torch.int64).numpy().T
        diff = int(np.max(np.abs(got - expected)))
        rand_max_abs = max(rand_max_abs, diff)
        rand_ok = rand_ok and np.array_equal(got, expected)
    signed["random_5x_16x16x64"] = {"exact_match": bool(rand_ok),
                                   "max_abs_error": rand_max_abs,
                                   "trials": 5}
    report["signed_int8_wmma"] = {"all_exact": all(
        x.get("exact_match", True) for x in signed.values()), "checks": signed}

    # 2) Actual YuE2 linear shapes from quant_config / weight file.
    from safetensors import safe_open
    delta_path = Path(os.environ.get("YUE2_INT8_DELTA_DIR",
                                     "models/YuE2-3B-int8-h128")) / "ar_int8.safetensors"
    shape_specs = [
        ("self_attn.q_proj", 2048, 2048, "model.layers.0.self_attn.q_proj"),
        ("mlp.gate_proj", 6144, 2048, "model.layers.0.mlp.gate_proj"),
        ("mlp.down_proj", 2048, 6144, "model.layers.0.mlp.down_proj"),
        ("self_attn.k_proj", 1024, 2048, "model.layers.0.self_attn.k_proj"),
    ]
    with safe_open(str(delta_path), framework="pt", device="cpu") as sf:
        weights = {}
        for _, N, K, prefix in shape_specs:
            weights[(N, K, prefix)] = (
                sf.get_tensor(prefix + ".weight_int8"),
                sf.get_tensor(prefix + ".weight_scale").float())
    torch.manual_seed(74074)
    for label, N, K, prefix in shape_specs:
        W_cpu, ws_cpu = weights[(N, K, prefix)]
        W = W_cpu.cuda().contiguous()
        ws = ws_cpu.cuda().contiguous()
        x_bf = (torch.randn(1, K, device="cuda", dtype=torch.float32) * 1.3).to(torch.bfloat16)
        # Quantize once; all three entry points share identical quantized input.
        q = torch.empty((16, K), dtype=torch.int8, device="cuda")
        xs = torch.empty((K // 128,), dtype=torch.float32, device="cuda")
        mod.quantize(x_bf, q, xs)
        y_dot = torch.empty((N,), dtype=torch.bfloat16, device="cuda")
        y_wmma = torch.empty((N,), dtype=torch.bfloat16, device="cuda")
        mod.dot4_gemv_prepacked(q[:1].contiguous(), W, xs, ws, y_dot)
        mod.wmma_gemv_prepacked(q, W, xs, ws, y_wmma)
        torch.cuda.synchronize()
        a = y_dot.float().cpu()
        b = y_wmma.float().cpu()
        max_abs = float((a - b).abs().max())
        rel_l2 = float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(a).clamp_min(1e-12))
        # CPU int32 reference for a sample of 8 output rows (full K dot).
        q_cpu = q[0].cpu().to(torch.int64).numpy()
        W_cpu_i64 = W_cpu.to(torch.int64).numpy()
        idx = np.linspace(0, N - 1, 8, dtype=np.int64)
        cpu_dot = (W_cpu_i64[idx] @ q_cpu)[:, None]
        ref_float = np.zeros(len(idx), dtype=np.float64)
        xs_cpu = xs.cpu().numpy()
        for kk in range(K // 128):
            ref_float += cpu_dot[:, kk * 128:(kk + 1) * 128].sum(axis=1).astype(np.float64) * xs_cpu[kk]
        ref_float *= ws_cpu.numpy()[idx]
        ref_bf = torch.from_numpy(ref_float).to(torch.bfloat16).float().numpy()
        # Compare to dot4 at sampled rows (bf16 rounding tolerance)
        dot_s = y_dot.float().cpu().numpy()[idx]
        dot_ref_max = float(np.max(np.abs(dot_s - ref_bf)))
        row = {
            "label": label, "N": N, "K": K, "prefix": prefix,
            "dot4_vs_wmma_max_abs": max_abs, "dot4_vs_wmma_rel_l2": rel_l2,
            "dot4_vs_cpu_int32_sample_max_abs_after_bf16": dot_ref_max,
            "same_bf16_output": bool(torch.equal(y_dot.cpu(), y_wmma.cpu())),
        }
        q1 = q[:1].contiguous()
        row["timings"] = {
            "dot4_gemv_prepacked": time_fn(
                lambda: mod.dot4_gemv_prepacked(q1, W, xs, ws, y_dot),
                repeats=args.repeats, rounds=args.rounds),
            "wmma_gemv_padded_m1": time_fn(
                lambda: mod.wmma_gemv_prepacked(q, W, xs, ws, y_wmma),
                repeats=args.repeats, rounds=args.rounds),
            "dot4_linear_full_quant_plus_gemv": time_fn(
                lambda: mod.dot4_linear_fused(x_bf, W, ws),
                repeats=args.repeats, rounds=args.rounds),
            "wmma_linear_full_quant_plus_padded_gemv": time_fn(
                lambda: mod.wmma_linear_fused(x_bf, W, ws),
                repeats=args.repeats, rounds=args.rounds),
        }
        td = row["timings"]["dot4_gemv_prepacked"]["median_us"]
        tw = row["timings"]["wmma_gemv_padded_m1"]["median_us"]
        fd = row["timings"]["dot4_linear_full_quant_plus_gemv"]["median_us"]
        fw = row["timings"]["wmma_linear_full_quant_plus_padded_gemv"]["median_us"]
        row["ratios"] = {
            "single_kernel_dot4_over_wmma": td / tw,
            "single_kernel_wmma_time_increase_pct": 100.0 * (tw / td - 1.0),
            "full_linear_dot4_over_wmma": fd / fw,
            "full_linear_wmma_time_increase_pct": 100.0 * (fw / fd - 1.0),
        }
        row["wasted_compute_fraction_m1"] = 15.0 / 16.0
        report["real_shapes"].append(row)

    # 3) M>1 WMMA throughput (explicitly separate from M=1 request latency).
    for M, N, K in ((16, 2048, 2048), (64, 2048, 2048), (256, 2048, 2048),
                    (16, 6144, 2048), (64, 6144, 2048)):
        A = torch.randint(-128, 128, (M, K), dtype=torch.int8, device="cuda")
        Bt = torch.randint(-128, 128, (N, K), dtype=torch.int8, device="cuda")
        t = time_fn(lambda: mod.wmma_matmul_ref(A, Bt),
                    warmup=5, repeats=max(10, args.repeats // 2), rounds=args.rounds)
        ops = 2.0 * M * N * K
        report["m_gt_1_throughput"].append({
            "M": M, "N": N, "K": K, "median_us": t["median_us"],
            "tops_effective": ops / (t["median_us"] * 1e-6) / 1e12,
            "note": "batched M>1 microbenchmark; not a single-request gain"})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"out": str(args.out),
                      "signed_exact": report["signed_int8_wmma"]["all_exact"],
                      "shapes": [{"label": r["label"],
                                  "single_dot4_wmma": r["ratios"]["single_kernel_dot4_over_wmma"],
                                  "full_dot4_wmma": r["ratios"]["full_linear_dot4_over_wmma"]}
                                 for r in report["real_shapes"]]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
