#!/usr/bin/env python3
"""GPU preflight for the Q3O judge on Radeon 8060S (gfx1151) under WSL2.

Runs the seven mandatory real-execution tests (not just torch.cuda.is_available()):
  1 BF16 GEMM              2 BF16 SDPA              3 MoE routing (frozen deterministic_topk)
  4 GPU alloc/free         5 CPU<->GPU transfer     6 long-sequence attention (full-song scale)
  7 consecutive inference stability
and captures the environment (WSL + Windows side supplied by the caller via --windows-json).
Writes ENVIRONMENT.json, GPU_PREFLIGHT.json, requirements.lock.
Exit code 0 only if every test passes AND the executing device is gfx1151 (no arch override).
"""
from __future__ import annotations

import argparse, importlib.metadata as im, json, math, os, platform, subprocess, sys, time
from pathlib import Path


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"error: {exc}"


def proc_mem():
    out = {}
    for l in open("/proc/meminfo"):
        if l.startswith(("MemTotal", "MemAvailable", "SwapTotal", "SwapFree", "Cached")):
            k, v = l.split(":", 1); out[k + "_kB"] = int(v.split()[0])
    return out


def wsl_env():
    env = {
        "uname": sh("uname -a"), "os_release": sh("cat /etc/os-release | head -4"),
        "dev_dxg": sh("ls -la /dev/dxg"), "wsl_lib": sh("ls /usr/lib/wsl/lib"),
        "amd_wsl_driver_dir": sh("ls /usr/lib/wsl/drivers | grep -iE 'amdwin|u0' | head -5"),
        "dxcore_lib": sh("find /usr/lib/wsl/drivers -maxdepth 3 -name 'libdxcore.so' 2>/dev/null | head -2"),
        "meminfo": proc_mem(), "free": sh("free -h"), "df_root": sh("df -h / | tail -1"),
        "python": sys.version.split()[0], "python_executable": sys.executable.replace("/root/", "alias:wsl-8060s/"),
        "cpu": sh("lscpu | grep -E 'Model name|^CPU\\(s\\)' | head -2"),
        "wslconfig_present": any(Path("/mnt/c/Users").glob("*/.wslconfig")),  # any Windows user profile
        "env_rocm": {k: v for k, v in os.environ.items() if any(s in k.upper() for s in ("ROCM", "HIP", "HSA", "PYTORCH_CUDA_ALLOC", "FLASH_ATTENTION"))},
        "hsa_override_gfx_version": os.environ.get("HSA_OVERRIDE_GFX_VERSION"),
    }
    try:
        import torch
        env["torch"] = {"version": torch.__version__, "hip": torch.version.hip, "cuda": torch.version.cuda,
                        "cxx11abi": torch._C._GLIBCXX_USE_CXX11_ABI, "file": torch.__file__.replace("/root/", "alias:wsl-8060s/")}
        p = torch.cuda.get_device_properties(0)
        env["gpu"] = {"name": p.name, "gcnArchName": p.gcnArchName, "total_memory_bytes": p.total_memory,
                      "total_memory_gib": round(p.total_memory / 2**30, 3), "multi_processor_count": p.multi_processor_count,
                      "is_integrated": getattr(p, "is_integrated", None), "max_threads_per_multi_processor": getattr(p, "max_threads_per_multi_processor", None),
                      "l2_cache_size": getattr(p, "L2_cache_size", getattr(p, "l2_cache_size", None))}
        free, total = torch.cuda.mem_get_info()
        env["mem_get_info"] = {"free_bytes": int(free), "total_bytes": int(total), "free_gib": round(free / 2**30, 3), "total_gib": round(total / 2**30, 3)}
        env["cuda_available"] = torch.cuda.is_available()
        env["device_count"] = torch.cuda.device_count()
        env["sdpa_backends"] = [b for b in ("flash", "mem_efficient", "math", "cuda") ]
    except Exception as exc:  # noqa: BLE001
        env["torch_error"] = f"{type(exc).__name__}: {exc}"
    env["rocminfo_gfx"] = sh("rocminfo 2>/dev/null | grep -E 'Name:|Marketing Name' | head -8")
    env["rocm_sdk_version"] = sh("rocm-sdk version 2>/dev/null")
    env["hipcc"] = sh("hipcc --version 2>/dev/null | head -1")
    env["mapped_rocm_libs"] = sorted({l.split()[-1] for l in Path("/proc/self/maps").read_text().splitlines()
                                      if "/_rocm_sdk" in l or "libhsakmt" in l or "libamdhip64" in l})[:20]
    return env


def run_tests():
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import q3o_rocm_engine_v15 as frozen
    res = {}
    dev = "cuda"
    torch.manual_seed(1234)
    # 1 BF16 GEMM
    a = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16); b = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    c = a @ b; torch.cuda.synchronize()
    ref = a.float() @ b.float()
    rel = ((c.float() - ref).abs().mean() / ref.abs().mean()).item()
    res["1_bf16_gemm"] = {"status": "PASS" if torch.isfinite(c).all().item() and rel < 0.05 else "FAIL",
                          "shape": [4096, 4096], "mean_abs_rel_err_vs_fp32": round(rel, 6), "finite": bool(torch.isfinite(c).all().item()),
                          "device": str(c.device), "dtype": str(c.dtype)}
    del a, b, c, ref
    # 2 BF16 SDPA
    q = torch.randn(1, 32, 2048, 128, device=dev, dtype=torch.bfloat16); k = torch.randn(1, 8, 2048, 128, device=dev, dtype=torch.bfloat16); v = torch.randn(1, 8, 2048, 128, device=dev, dtype=torch.bfloat16)
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True); torch.cuda.synchronize()
    qf, kf, vf = q.float(), k.float(), v.float()
    oref = F.scaled_dot_product_attention(qf, kf, vf, is_causal=True, enable_gqa=True)
    d = (o.float() - oref).abs().max().item()
    res["2_bf16_sdpa"] = {"status": "PASS" if torch.isfinite(o).all().item() and d < 0.1 else "FAIL", "shape_qkv": [list(q.shape), list(k.shape), list(v.shape)],
                          "is_causal": True, "enable_gqa": True, "max_abs_diff_vs_fp32": round(d, 5), "finite": bool(torch.isfinite(o).all().item())}
    del q, k, v, o, oref, qf, kf, vf
    # 3 MoE routing: exact ties -> lowest index; deterministic across repeats; equals torch.topk when no ties
    torch.manual_seed(7)
    w = torch.softmax(torch.randn(64, 128, device=dev, dtype=torch.bfloat16).float(), dim=-1)
    # craft exact ties: set the top-8/9 boundary equal for every row
    vals = torch.linspace(0.9, 0.1, 128, device=dev)
    w = torch.softmax(torch.log(vals).expand(64, 128).contiguous(), dim=-1)
    w[:, 7] = w[:, 8]  # exact tie at the k boundary (equal logits -> equal softmax)
    w = w / w.sum(-1, keepdim=True)
    v1, i1 = frozen.deterministic_topk(w, 8)
    boundary_is_7 = bool((i1[:, 7] == 7).all().item())
    tv, ti = torch.topk(w, 8, dim=-1)
    # compare selected sets to a float64 reference with explicit lowest-index tie rule
    srt = torch.sort(w.double(), dim=-1, descending=True, stable=True)
    ref_idx = srt[1][:, :8]
    same_as_ref = bool(torch.equal(i1.long().cpu(), ref_idx.long().cpu()))
    reps = [frozen.deterministic_topk(w, 8)[1].cpu() for _ in range(20)]
    det = all(torch.equal(reps[0], r) for r in reps)
    # bf16 router path through the frozen make_moe_forward on a synthetic block
    block = type("B", (), {})()
    H, I, E, K = 256, 128, 16, 4
    import torch.nn as nn
    block.gate = nn.Linear(H, E, bias=False, dtype=torch.bfloat16, device=dev).eval()
    block.top_k, block.num_experts, block.norm_topk_prob = K, E, True
    class Expert(nn.Module):
        def __init__(s):
            super().__init__(); s.gate_proj = nn.Linear(H, I, bias=False, dtype=torch.bfloat16, device=dev)
            s.up_proj = nn.Linear(H, I, bias=False, dtype=torch.bfloat16, device=dev); s.down_proj = nn.Linear(I, H, bias=False, dtype=torch.bfloat16, device=dev)
        def forward(s, x):
            return s.down_proj(F.silu(s.gate_proj(x)) * s.up_proj(x))
    experts = [Expert().eval() for _ in range(E)]
    block.experts = experts
    fwd = frozen.make_moe_forward(block, lambda idx, x: block.experts[idx](x))
    x = torch.randn(3, 17, H, device=dev, dtype=torch.bfloat16)
    outs = [fwd(block, x)[0] for _ in range(10)]; torch.cuda.synchronize()
    moe_det = all(torch.equal(outs[0], o) for o in outs)
    # numeric parity of the frozen forward vs a plain fp32 reference (softmax -> topk -> weighted experts, same op order)
    def ref_moe(x):
        flat = x.view(-1, H).float()
        rw = torch.softmax(block.gate(flat.to(torch.bfloat16)).float(), dim=1)
        tw, ti_ = torch.topk(rw, K, dim=-1)
        tw = tw / tw.sum(-1, keepdim=True)
        out = torch.zeros_like(flat)
        for ei in range(E):
            hit = (ti_ == ei)
            if hit.any():
                rows = hit.nonzero(as_tuple=True)[0]
                slot = hit.nonzero(as_tuple=True)[1]
                ex = block.experts[ei](flat[rows].to(torch.bfloat16)).float()
                out.index_add_(0, rows, (ex * tw[rows, slot].unsqueeze(-1)).to(torch.bfloat16).float())
        return out.view(*x.shape)
    r = ref_moe(x)
    # bf16 arithmetic vs an fp32-accumulating reference: expected agreement is at bf16 resolution
    # (relative mean error ~1e-3), not bit-exact; the gate is relative and generous (2%).
    moe_parity = float((outs[0].float() - r).abs().max().item())
    moe_rel = float((outs[0].float() - r).abs().mean().item() / r.abs().mean().item())
    # no-tie case: deterministic_topk selects the same set as torch.topk
    w2 = torch.softmax(torch.randn(256, 128, device=dev).double(), dim=-1)
    v2, i2 = frozen.deterministic_topk(w2, 8); tv2, ti2 = torch.topk(w2, 8, dim=-1)
    same_set_noties = bool(torch.equal(torch.sort(i2, -1).values.cpu(), torch.sort(ti2, -1).values.cpu()))
    res["3_moe_routing"] = {"status": "PASS" if (boundary_is_7 and same_as_ref and det and moe_det and same_set_noties and moe_rel < 0.02) else "FAIL",
                            "exact_tie_at_k_boundary_selects_lowest_index": boundary_is_7, "matches_float64_stable_sort_reference": same_as_ref,
                            "deterministic_over_20_repeats": det, "frozen_make_moe_forward_deterministic_over_10_runs": moe_det,
                            "equals_torch_topk_set_when_no_ties": same_set_noties,
                            "frozen_forward_vs_fp32_reference_max_abs_diff": round(moe_parity, 6),
                            "frozen_forward_vs_fp32_reference_mean_rel_err": round(moe_rel, 6), "parity_gate_rel": 0.02,
                            "routing_variant": "STABLE_SORT_TOPK_LOWEST_INDEX_TIES",
                            "router_dtype": "bfloat16", "selected_experts_shape": list(i1.shape)}
    # 4 alloc / free
    torch.cuda.empty_cache(); torch.cuda.synchronize(); free0, _ = torch.cuda.mem_get_info()
    peaks = []
    for it in range(8):
        ts = [torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device=dev) for _ in range(4)]
        peaks.append(sum(t.numel() for t in ts)); del ts; torch.cuda.empty_cache(); torch.cuda.synchronize()
    free1, _ = torch.cuda.mem_get_info()
    res["4_gpu_alloc_free"] = {"status": "PASS" if abs(free0 - free1) < 256 * 2**20 else "FAIL", "iterations": 8, "per_iter_gib": 2.0,
                               "free_before_gib": round(free0 / 2**30, 3), "free_after_gib": round(free1 / 2**30, 3)}
    # 5 H2D / D2H
    n = 256 * 1024 * 1024 // 2
    h = torch.randn(n, dtype=torch.bfloat16)
    torch.cuda.synchronize(); t0 = time.perf_counter(); g = h.to(dev, non_blocking=False); torch.cuda.synchronize(); t1 = time.perf_counter()
    back = g.cpu(); t2 = time.perf_counter()
    res["5_cpu_gpu_transfer"] = {"status": "PASS" if torch.equal(h, back) else "FAIL", "bytes_each_way": n * 2, "bit_exact_roundtrip": bool(torch.equal(h, back)),
                                 "h2d_gbps": round(n * 2 / (t1 - t0) / 1e9, 3), "d2h_gbps": round(n * 2 / (t2 - t1) / 1e9, 3), "pageable": True}
    del h, g, back
    # 6 long-sequence attention at full-song scale (360 s -> ~8000 audio frames + text; test 16384 tokens)
    L = 16384
    q = torch.randn(1, 32, L, 128, device=dev, dtype=torch.bfloat16); k = torch.randn(1, 8, L, 128, device=dev, dtype=torch.bfloat16); v = torch.randn(1, 8, L, 128, device=dev, dtype=torch.bfloat16)
    torch.cuda.reset_peak_memory_stats()
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True); torch.cuda.synchronize()
    fin = bool(torch.isfinite(o).all().item()); peak = int(torch.cuda.max_memory_allocated())
    o2 = F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True); torch.cuda.synchronize()
    res["6_long_sequence_attention"] = {"status": "PASS" if fin and torch.isfinite(o2).all().item() else "FAIL", "seq_len": L, "heads_q": 32, "heads_kv": 8, "head_dim": 128,
                                        "dtype": "bfloat16", "causal_finite": fin, "noncausal_finite": bool(torch.isfinite(o2).all().item()), "peak_alloc_gib": round(peak / 2**30, 3)}
    del q, k, v, o, o2; torch.cuda.empty_cache()
    # 7 consecutive inference stability (decoder-like stack of 12 blocks with MoE, 30 sequential passes)
    import torch.nn as nn
    class Blk(nn.Module):
        def __init__(s):
            super().__init__(); s.n1 = nn.LayerNorm(H, dtype=torch.bfloat16, device=dev); s.q = nn.Linear(H, H, bias=False, dtype=torch.bfloat16, device=dev)
            s.kv = nn.Linear(H, H, bias=False, dtype=torch.bfloat16, device=dev); s.o = nn.Linear(H, H, bias=False, dtype=torch.bfloat16, device=dev)
            s.gate = nn.Linear(H, E, bias=False, dtype=torch.bfloat16, device=dev); s.experts = experts; s.top_k, s.num_experts, s.norm_topk_prob = K, E, True
        def forward(s, x):
            h = s.n1(x); a = F.scaled_dot_product_attention(s.q(h).view(*h.shape[:-1], 4, 64).transpose(1, 2), s.kv(h).view(*h.shape[:-1], 4, 64).transpose(1, 2),
                                                             s.kv(h).view(*h.shape[:-1], 4, 64).transpose(1, 2), is_causal=True).transpose(1, 2).reshape(*h.shape)
            x = x + s.o(a); m = frozen.make_moe_forward(s, lambda idx, xx, s=s: s.experts[idx](xx))(s, x)[0]; return x + m
    blocks = nn.ModuleList([Blk() for _ in range(12)]).eval()
    x = torch.randn(1, 4096, H, device=dev, dtype=torch.bfloat16)
    torch.cuda.reset_peak_memory_stats(); free0, _ = torch.cuda.mem_get_info(); torch.cuda.synchronize()
    outs = []
    with torch.inference_mode():
        for it in range(30):
            y = x
            for b in blocks: y = b(y)
            outs.append(y.clone()); torch.cuda.synchronize()
    free1, _ = torch.cuda.mem_get_info()
    det = all(torch.equal(outs[0], o) for o in outs)
    res["7_consecutive_inference_stability"] = {"status": "PASS" if det and torch.isfinite(outs[-1]).all().item() and (free0 - free1) < 512 * 2**20 else "FAIL",
                                                "passes": 30, "blocks": 12, "seq_len": 4096, "outputs_bit_identical_across_passes": det,
                                                "final_output_finite": bool(torch.isfinite(outs[-1]).all().item()),
                                                "peak_alloc_gib": round(int(torch.cuda.max_memory_allocated()) / 2**30, 3),
                                                "free_before_gib": round(free0 / 2**30, 3), "free_after_gib": round(free1 / 2**30, 3), "memory_growth_gib": round((free0 - free1) / 2**30, 3)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows-json", default="")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
    env = wsl_env()
    import torch
    arch = torch.cuda.get_device_properties(0).gcnArchName
    tests = run_tests()
    all_pass = all(v["status"] == "PASS" for v in tests.values())
    arch_ok = arch.startswith("gfx1151") and os.environ.get("HSA_OVERRIDE_GFX_VERSION") in (None, "")
    pre = {"schema": "yue2-v16q-gpu-preflight/1", "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "device": env["gpu"], "executing_device_verified_radeon_8060s": "8060S" in env["gpu"]["name"] and arch_ok,
           "gcnArchName": arch, "hsa_override_gfx_version_set": os.environ.get("HSA_OVERRIDE_GFX_VERSION"),
           "tests": tests, "all_tests_pass": all_pass, "elapsed_seconds": round(time.time() - t0, 1),
           "torch_cuda_available_only_is_not_sufficient": "each test above executed real kernels on the device"}
    (out / "GPU_PREFLIGHT.json").write_text(json.dumps(pre, indent=1))
    env["windows"] = json.loads(Path(a.windows_json).read_text(encoding="utf-8-sig")) if a.windows_json and Path(a.windows_json).exists() else None
    env["preflight_summary"] = {k: v["status"] for k, v in tests.items()}
    (out / "ENVIRONMENT.json").write_text(json.dumps({"schema": "yue2-v16q-environment/1", "recorded_utc": pre["recorded_utc"], "wsl2": env,
                                                     "scope": "Q3O evaluation device (Radeon 8060S); not the YuE2 generation device"}, indent=1))
    req = []
    for d in sorted(im.distributions(), key=lambda d: d.metadata["Name"].lower()):
        req.append(f"{d.metadata['Name']}=={d.version}")
    (out / "requirements.lock").write_text("\n".join(req) + "\n")
    print(json.dumps({k: (v["status"] if isinstance(v, dict) and "status" in v else "ok") for k, v in tests.items()}), flush=True)
    print("EXEC_DEVICE", env["gpu"]["name"], arch, "| all_pass", all_pass, "| device_ok", pre["executing_device_verified_radeon_8060s"], flush=True)
    return 0 if (all_pass and pre["executing_device_verified_radeon_8060s"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
