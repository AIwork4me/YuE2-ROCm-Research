#!/usr/bin/env python3
"""Automated PASS/FAIL verification of the restored ROCm 10.1.0 runtime.

Checks exact torch/HIP/ROCm/gfx1100 identity, dynamic-library provenance,
GPU allocation and matmul, fresh HIP compilation, HIP graph capture/replay,
Triton compilation/execution, MIOpen convolution and native ATen Flash
Attention with non-null seqused_k (including no-leak masking correctness).
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, pathlib, re, subprocess, sys, time

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--allow-foreign-venv", action="store_true")
    args = ap.parse_args()
    checks = {}
    evidence = {}
    def check(name, fn):
        try:
            detail = fn()
            checks[name] = {"status": "PASS", "detail": detail}
            print(f"PASS {name}: {detail}", flush=True)
        except Exception as e:
            checks[name] = {"status": "FAIL", "error": f"{type(e).__name__}: {e}"}
            print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True)
    import torch
    root = os.environ.get("YUE2_ROCM101_ROOT") or os.path.join(os.path.expanduser("~"), "yue2-rocm101")
    root = str(pathlib.Path(root).resolve())
    # 1. identity
    def c_identity():
        import torchvision, torchaudio, triton, importlib.metadata as im
        assert torch.__version__ == "2.14.0+rocm10.1.0", torch.__version__
        assert torch.version.hip and torch.version.hip.startswith("7.16"), torch.version.hip
        assert torch.version.cuda is None, torch.version.cuda
        assert torchvision.__version__ == "0.29.0a0+rocm10.1.0", torchvision.__version__
        assert torchaudio.__version__ == "2.11.0.3+rocm10.1.0", torchaudio.__version__
        tv = im.version("triton")
        assert tv == "3.8.0+git669b31ac.rocm10.1.0", tv
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        p = torch.cuda.get_device_properties(0)
        import platform
        assert p.gcnArchName.startswith("gfx1100"), p.gcnArchName
        assert p.name == "AMD Radeon RX 7900 XTX", p.name
        assert "W7900" not in p.name, p.name
        assert int(p.total_memory) == 25728102400, p.total_memory
        assert os.path.exists("/dev/dxg") and not os.path.exists("/dev/kfd")
        assert "microsoft-standard-wsl2" in platform.release().lower()
        if not args.allow_foreign_venv:
            assert str(pathlib.Path(sys.executable)).startswith(root + "/"), sys.executable
            assert str(pathlib.Path(sys.prefix).resolve()).startswith(root + "/"), sys.prefix
            assert not any(x.startswith("/opt/venv") or x == "/usr/local/lib/python3.12/dist-packages"
                           for x in sys.path if x), sys.path
        return {"python": sys.version.split()[0], "executable": sys.executable,
                "torch": torch.__version__, "hip": torch.version.hip, "roc": "10.1.0",
                "torchvision": torchvision.__version__, "torchaudio": torchaudio.__version__,
                "triton": tv, "gpu": p.name, "gcnArchName": p.gcnArchName,
                "memory_bytes": p.total_memory, "wsl_kernel": platform.release(),
                "dev_dxg": True, "dev_kfd": False}
    check("identity_and_gfx1100", c_identity)
    # 2. dynamic library provenance
    def c_libs():
        maps = open("/proc/self/maps").read().splitlines()
        libs = sorted({ln.split()[-1] for ln in maps if ".so" in ln and ln.split()[-1].startswith("/")})
        old = [x for x in libs if x.startswith("/opt/rocm") or x.startswith("/opt/venv")]
        assert not old, f"ROCm 7.2.4/old env libs loaded: {old[:10]}"
        keys = ("libamdhip64", "libhsa-runtime64", "librocblas", "libhipblaslt", "libMIOpen",
                "libtorch_hip", "libaotriton")
        found = {}
        for k in keys:
            m = [x for x in libs if os.path.basename(x).startswith(k)]
            assert m, f"missing runtime lib {k}"
            assert all(x.startswith(root + "/") for x in m), f"{k} outside isolated env: {m}"
            found[k] = sorted(set(m))
        return {"unique_loaded_so": len(libs), "old_env_libs": old, "key_libs": found,
                "new_env_lib_count": len([x for x in libs if x.startswith(root + "/")])}
    check("dynamic_library_provenance", c_libs)
    # 3. alloc + matmul
    def c_matmul():
        torch.manual_seed(0)
        res = {}
        for name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16), ("fp16", torch.float16)):
            a = torch.randn(1024, 1024, device="cuda", dtype=dt)
            b = torch.randn(1024, 1024, device="cuda", dtype=dt)
            c = a @ b
            torch.cuda.synchronize()
            assert torch.isfinite(c).all()
            ref = (a[:64, :].float().cpu() @ b[:, :64].float().cpu())
            err = (c[:64, :64].float().cpu() - ref).abs().max().item()
            tol = 0.5 if dt != torch.float32 else 0.05
            assert err < tol, (name, err)
            res[name] = {"max_abs_err_64": round(err, 6)}
        return res
    check("gpu_allocation_and_matmul", c_matmul)
    # 4. fresh HIP extension compile
    def c_hip_compile():
        from torch.utils import cpp_extension
        ext_dir = pathlib.Path(os.environ.get("TORCH_EXTENSIONS_DIR", root + "/torch_extensions"))
        ext_dir.mkdir(parents=True, exist_ok=True)
        name = "yue2_verify_hip_add_v1_" + hashlib.sha256(root.encode()).hexdigest()[:8]
        src = r"""
#include <torch/extension.h>
#include <hip/hip_runtime.h>
__global__ void yue2_add_kernel(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i] * 2.0f;
}
torch::Tensor hip_add(torch::Tensor a, torch::Tensor b) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda());
  auto c = torch::empty_like(a);
  int n = a.numel();
  hipLaunchKernelGGL(yue2_add_kernel, dim3((n + 255) / 256), dim3(256), 0, 0,
                     a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), n);
  auto err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess, hipGetErrorString(err));
  return c;
}
"""
        bdir = ext_dir / name
        bdir.mkdir(parents=True, exist_ok=True)
        mod = cpp_extension.load_inline(name=name, cpp_sources="torch::Tensor hip_add(torch::Tensor a, torch::Tensor b);\n", cuda_sources=src,
                                        functions=["hip_add"], extra_cuda_cflags=["--offload-arch=gfx1100"],
                                        build_directory=str(bdir), verbose=False, with_pytorch_error_handling=False)
        a = torch.arange(1024, device="cuda", dtype=torch.float32)
        b = torch.ones_like(a)
        out = mod.hip_add(a, b)
        torch.cuda.synchronize()
        assert torch.allclose(out, a + 2.0), (out[:4], a[:4])
        so = list((ext_dir / name).glob("*.so"))
        assert so, "compiled extension .so missing"
        so_path = str(so[0])
        assert root in so_path
        maps = open("/proc/self/maps").read().splitlines()
        loaded_old = [ln.split()[-1] for ln in maps if ("/opt/rocm" in ln or "/opt/venv" in ln)]
        assert not loaded_old, loaded_old[:5]
        assert any(so_path in ln for ln in maps), "extension not mapped in process"
        # Standalone ldd needs the wheel-local SDK dirs (runtime preloads them);
        # audit that with the isolated dirs no host/old userspace is selected.
        sp = pathlib.Path(root) / "venv/lib/python3.12/site-packages"
        new_libs = ":".join(str(p) for p in [sp / "_rocm_sdk_core/lib", sp / "_rocm_sdk_libraries/lib", sp / "torch/lib"])
        env_ldd = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
        env_ldd["LD_LIBRARY_PATH"] = new_libs
        ldd = subprocess.run(["ldd", so_path], env=env_ldd, capture_output=True, text=True, timeout=30)
        bad = [ln for ln in ldd.stdout.splitlines() if "/opt/rocm" in ln or "/opt/venv" in ln]
        assert not bad, bad[:5]
        return {"extension": so_path, "rocm_home": str(cpp_extension.ROCM_HOME),
                "hip_compiler": str(pathlib.Path(cpp_extension.ROCM_HOME) / "bin/hipcc"),
                "ldd_old_env_hits": bad, "process_maps_old_env_hits": loaded_old,
                "extension_symbol": "hip_add"}
    check("fresh_hip_compilation", c_hip_compile)
    # 5. HIP graph capture + replay
    def c_graph():
        x = torch.randn(4096, device="cuda", dtype=torch.float32)
        y = torch.empty_like(x)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y.copy_(x * 3.0 + 1.0)
        torch.cuda.synchronize()
        x.copy_(torch.arange(4096, device="cuda", dtype=torch.float32))
        g.replay(); torch.cuda.synchronize()
        assert torch.allclose(y, x * 3.0 + 1.0), "graph replay 1 mismatch"
        x2 = torch.full_like(x, -2.0)
        x.copy_(x2)
        g.replay(); torch.cuda.synchronize()
        assert torch.allclose(y, x2 * 3.0 + 1.0), "graph replay 2 mismatch"
        # capture a small matmul as well
        a = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
        out = torch.empty(256, 256, device="cuda", dtype=torch.bfloat16)
        mg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(mg):
            out.copy_(a @ b)
        a.normal_(); b.normal_()
        mg.replay(); torch.cuda.synchronize()
        assert torch.allclose(out.float(), (a @ b).float(), atol=0.5, rtol=2e-2)
        return {"replays": 3, "capture_ok": True, "replay_values_changed": True,
                "replay_counter": 3}
    check("hip_graph_capture_replay", c_graph)
    # 6. Triton compile/exec
    def c_triton():
        import triton, triton.language as tl
        @triton.jit
        def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            x = tl.load(x_ptr + offs, mask=mask)
            y = tl.load(y_ptr + offs, mask=mask)
            tl.store(out_ptr + offs, x + y * 2.0, mask=mask)
        n = 4096
        x = torch.arange(n, device="cuda", dtype=torch.float32)
        y = torch.ones(n, device="cuda", dtype=torch.float32) * 3.0
        out = torch.empty_like(x)
        add_kernel[(triton.cdiv(n, 256),)](x, y, out, n, BLOCK=256, num_warps=4)
        torch.cuda.synchronize()
        assert torch.allclose(out, x + 6.0), (out[:4],)
        cache_dir = os.environ.get("TRITON_CACHE_DIR", "")
        compiled = []
        if cache_dir and os.path.isdir(cache_dir):
            compiled = [str(p) for p in pathlib.Path(cache_dir).rglob("*.cubin")][:5] + \
                       [str(p) for p in pathlib.Path(cache_dir).rglob("*.hsaco")][:5]
        return {"n": n, "verified": True, "compile_cache_dir": cache_dir, "compiled_artifacts_sample": compiled[:5]}
    check("triton_compile_execute", c_triton)
    # 7. MIOpen convolution
    def c_miopen():
        torch.manual_seed(1)
        x = torch.randn(2, 8, 64, 64, device="cuda", dtype=torch.float32)
        w = torch.randn(16, 8, 3, 3, device="cuda", dtype=torch.float32)
        b = torch.randn(16, device="cuda", dtype=torch.float32)
        y = torch.nn.functional.conv2d(x, w, b, padding=1)
        torch.cuda.synchronize()
        ref = torch.nn.functional.conv2d(x.cpu(), w.cpu(), b.cpu(), padding=1)
        err = (y.cpu() - ref).abs().max().item()
        assert torch.isfinite(y).all() and err < 2e-4, err
        xh = x.half(); wh = w.half(); bh = b.half()
        yh = torch.nn.functional.conv2d(xh, wh, bh, padding=1)
        torch.cuda.synchronize()
        assert torch.isfinite(yh).all()
        return {"fp32_max_abs_err": round(err, 8), "fp16_finite": True,
                "backend": "MIOpen via ATen conv2d"}
    check("miopen_convolution", c_miopen)
    # 8. native ATen Flash Attention with non-null seqused_k
    def c_flash():
        torch.manual_seed(7)
        B, cap, HQ, HKV, HD = 2, 32, 8, 2, 64
        q = torch.randn(B, 1, HQ, HD, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(B, cap, HKV, HD, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(B, cap, HKV, HD, device="cuda", dtype=torch.bfloat16)
        used = torch.tensor([5, 11], device="cuda", dtype=torch.int32)
        cu_q = torch.arange(B + 1, device="cuda", dtype=torch.int32)
        cu_k = cu_q * cap
        schema = str(torch.ops.aten._flash_attention_forward.default._schema)
        assert "seqused_k" in schema
        def run(kk, vv):
            return torch.ops.aten._flash_attention_forward(
                q[:, 0], kk.view(-1, HKV, HD), vv.view(-1, HKV, HD), cu_q, cu_k,
                1, cap, 0.0, False, False, seqused_k=used)[0]
        out = run(k, v)
        torch.cuda.synchronize()
        # reference per-row exact attention over used prefix
        refs = []
        for bi, u in enumerate([5, 11]):
            qb = q[bi, 0].float()  # [HQ, HD]
            kb = k[bi, :u].float().repeat_interleave(HQ // HKV, dim=1)  # [u, HQ, HD]
            vb = v[bi, :u].float().repeat_interleave(HQ // HKV, dim=1)
            logits = torch.einsum("hd,uhd->hu", qb, kb) / math.sqrt(HD)
            p = torch.softmax(logits, dim=-1)
            refs.append(torch.einsum("hu,uhd->hd", p, vb))
        ref = torch.stack(refs).reshape(B, HQ, HD)
        max_diff = (out.float() - ref).abs().max().item()
        mean_diff = (out.float() - ref).abs().mean().item()
        assert max_diff < 0.05, max_diff
        # tail poisoning: unused slots must not influence the result
        k2 = k.clone(); v2 = v.clone()
        for bi, u in enumerate([5, 11]):
            k2[bi, u:] = 100.0; v2[bi, u:] = -1000.0
        out2 = run(k2, v2)
        torch.cuda.synchronize()
        leak_diff = (out2.float() - out.float()).abs().max().item()
        assert leak_diff < 1e-3, leak_diff
        return {"schema_has_seqused_k": True, "seqused_k_non_null": True,
                "max_abs_diff_vs_reference": round(max_diff, 6),
                "mean_abs_diff_vs_reference": round(mean_diff, 6),
                "tail_poison_leak_max_diff": leak_diff,
                "attention_backend": "native ATen _flash_attention_forward (AOTriton)"}
    check("native_flash_attention_seqused_k", c_flash)
    passed = all(v["status"] == "PASS" for v in checks.values())
    out = {"schema": "yue2-rocm101-runtime-verification-v14-wsl2/1",
           "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "result": "PASS" if passed else "FAIL",
           "environment_root": root,
           "checks": checks}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"result": out["result"], "checks": {k: v["status"] for k, v in checks.items()}}, indent=2))
    return 0 if passed else 1

if __name__ == "__main__":
    raise SystemExit(main())
