#!/usr/bin/env python3
"""RC7.4-PERF.2/CAUSE.2 — HIP __shfl_xor overload-hazard regression test.

Root cause (RCA-HIP-SHFL, discovered 2026-12-05 during the GEMV rows=1
independent re-verification): on this toolchain (ROCm 7.2.4 userspace,
hipcc AMD clang 22.0.0), the CUDA-style 4-argument shuffle form

    __shfl_xor(0xffffffff, v, o)

does NOT bind to a mask-first shuffle overload. It resolves to an overload
that treats 0xffffffff as the VALUE (and v as the lane mask after an int
conversion), so the call returns the mask converted to float (2^32) instead
of shuffling — silently wrong numerics with no launch error. The 2-argument
HIP form

    __shfl_xor(v, o)

shuffles correctly.

This hazard is exactly the class of silent numerical corruption the
CAUSE.2 numerical-qualification toolkit exists to catch: the GEMV
re-verification gate initially refused to PASS (err >> 1 bf16 ULP) and the
printf-guided minimal reproducer isolated the shuffle within minutes.

Test modes (physical GPU required; skipped otherwise):
  1. butterfly reduction with the 2-arg form sums 32 x 1.0f -> 32.0
  2. the 4-arg mask-first form is detected and REFUSED (fail-loud): the test
     kernel is compiled with the 4-arg form and must NOT be used for
     reductions; we assert its observed value is wrong OR (on a fixed
     toolchain where it shuffles correctly) record the fix and pass.

CPU-only environments (CI): the compilers-only static check runs — the
generated kernel source is scanned so that any kernel using the mask-first
4-arg __shfl_xor/__shfl_down form inside this repo's scripts fails review.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]

RESULTS = []


def record(name, status, detail=""):
    """status: PASS | FAIL | SKIP. A physical GPU skip is never a PASS."""
    if isinstance(status, bool):
        status = "PASS" if status else "FAIL"
    RESULTS.append({"case": name, "status": status,
                    "ok": status == "PASS",
                    "detail": str(detail)[:200]})
    print(f"{status:4} {name}" + (" :: " + str(detail)[:160] if detail else ""),
          flush=True)


def static_kernel_scan():
    """Fail-loud static control: no committed kernel source may use the
    mask-first 4-arg shuffle form for reductions."""
    bad = []
    for pattern in ("scripts/**/*.cu", "scripts/**/*.hip", "patches/**/*.patch"):
        for path in HERE.glob(pattern):
            src = path.read_text(errors="replace")
            for lineno, line in enumerate(src.splitlines(), 1):
                if line.lstrip().startswith(("+", "-")) is False and path.suffix != ".patch":
                    pass
                if re.search(r"__shfl_(xor|down|up)\s*\(\s*0x[0-9a-fA-F]+\s*,", line):
                    if path.suffix == ".patch" and not line.startswith("+"):
                        continue
                    bad.append(f"{path.relative_to(HERE)}:{lineno}")
    record("static_no_maskfirst_shuffle_in_repo_kernels",
           "FAIL" if bad else "PASS",
           f"offenders={bad}" if bad else
           "no mask-first 4-arg shuffle call in committed kernels or patch additions")
    return not bad


def physical_gpu_test():
    try:
        import torch
    except ImportError:
        record("physical_gpu", "SKIP", "torch unavailable; physical PASS not claimed")
        return "SKIP"
    if not torch.cuda.is_available():
        record("physical_gpu", "SKIP",
               "no ROCm device; physical PASS not claimed (static control only)")
        return "SKIP"
    try:
        from torch.utils.cpp_extension import load
    except Exception as exc:
        record("physical_gpu", "FAIL", f"cpp_extension unavailable: {exc}")
        return "FAIL"

    src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>

__global__ void shfl_probe(float* out, int mode) {
  const int lane = threadIdx.x & 31;
  float v = 1.0f;
  if (mode == 0) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o);        // HIP 2-arg (correct form)
  } else {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(0xffffffff, v, o);  // CUDA-style mask-first (hazard)
  }
  if (lane == 0) out[mode] = v;
}

void run(at::Tensor out, long mode) {
  hipLaunchKernelGGL((shfl_probe), dim3(1), dim3(32), 0,
                     c10::cuda::getCurrentCUDAStream().stream(),
                     out.data_ptr<float>(), (int)mode);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &run); }
"""
    build = Path(os.environ.get("SHFL_TEST_BUILD", "/tmp/opencode/shfl_probe"))
    build.mkdir(parents=True, exist_ok=True)
    (build / "shfl_probe.cu").write_text(src)
    try:
        mod = load(name="yue2_shfl_probe_test", sources=[str(build / "shfl_probe.cu")],
                   extra_cflags=["-O2"],
                   extra_cuda_cflags=["-O3", "-D__HIP_PLATFORM_AMD__=1"],
                   verbose=False)
    except Exception as exc:
        record("physical_gpu", "FAIL", f"kernel build failed: {exc}")
        return "FAIL"
    out = torch.zeros(2, dtype=torch.float32, device="cuda:0")
    mod.run(out, 0); torch.cuda.synchronize()
    two_arg_ok = abs(out[0].item() - 32.0) < 1e-3
    record("butterfly_2arg_sums_32", "PASS" if two_arg_ok else "FAIL",
           f"got {out[0].item()} (expect 32.0)")
    mod.run(out, 1); torch.cuda.synchronize()
    four_arg_val = out[1].item()
    four_arg_broken = abs(four_arg_val - 32.0) >= 1e-3
    record("maskfirst_4arg_detected_and_refused",
           "PASS" if four_arg_broken else "FAIL",
           f"mask-first form observed value {four_arg_val:.4f}; "
           + ("HAZARD PRESENT (misbinding: returns mask-as-float) — must not be used"
              if four_arg_broken else
              "toolchain shuffles correctly now — update RCA note"))
    return "PASS" if (two_arg_ok and four_arg_broken) else "FAIL"


def main():
    static_status = static_kernel_scan()
    gpu_status = physical_gpu_test()
    statuses = [r["status"] for r in RESULTS]
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "SKIP" in statuses:
        overall = "PASS_STATIC_ONLY__PHYSICAL_GPU_SKIPPED"
    else:
        overall = "PASS"
    print(f"OVERALL {overall}", flush=True)
    return 0 if overall != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
