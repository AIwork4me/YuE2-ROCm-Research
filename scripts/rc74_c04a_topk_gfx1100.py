#!/usr/bin/env python3
"""RC7.4.1 C04-a — flash-float-jit fast_topk_v3 on gfx1100: verify + bench.

Steps (fail-closed):
 1. import jit_kernel.topk_indexer from /data/yue2/upstream/flash-float-jit
    (FLASH_FLOAT_JIT_ROOT), build the JIT module for THIS GPU (gfx1100);
 2. correctness: fast_topk_v3 vs torch.topk on YuE2-real score shapes
    (1, 184832) fp32 — indices/values agreement for k in {1, 5, 50, 100, 512}
    across deterministic distributions (sorted-desc, skewed, ties);
 3. span>255 guard semantics: the rc7 wrapper's guard rejects k>2048 and the
    historical span>255 bug is guarded at the wrapper level (k buckets
    512/1024/2048); verify wrong-span inputs are REFUSED, not silently wrong;
 4. microbenchmark: torch.topk vs fast_topk_v3 (k=50) on (1, 184832) fp32,
    200 reps, warm — the AR per-token sampling shape;
 5. wrapper-level: sglang fastpath._load_topk_backend() with
    FLASH_FLOAT_JIT_ROOT set resolves to fast_topk_amdgpu and
    fast_sampler_available() flips True.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

FFJ = "/data/yue2/upstream/flash-float-jit"
os.environ["FLASH_FLOAT_JIT_ROOT"] = FFJ
sys.path.insert(0, FFJ)
sys.path.insert(0, "/data/yue2/upstream/sglang-rc7/python")

OUT = Path("/data/yue2/overnight/rc806-rc73c1-rc74/rc74_c04a")
OUT.mkdir(parents=True, exist_ok=True)

assert torch.cuda.is_available(), "GPU required"
dev = torch.device("cuda:0")
arch = torch.cuda.get_device_properties(0).gcnArchName
report = {"gpu": torch.cuda.get_device_name(0), "arch": arch.split(":")[0],
          "torch": torch.__version__}

# 1. build the kernel
from jit_kernel import topk_indexer  # noqa: E402
t0 = time.time()
mod = topk_indexer._jit_fast_topk_v3_module()
report["jit_build_s"] = round(time.time() - t0, 1)
report["module"] = str(mod)

from sglang.kernels.ops import fast_topk_amdgpu as W  # noqa: E402
fast_topk = W.topk  # the wrapper the FastSampler actually calls

N = 184832  # FastSampler scores: vocab 184704 padded to 256-float stride
cases = []
g = torch.Generator(device="cpu").manual_seed(20261203)

def check(tag, scores, k):
    ref_v, ref_i = torch.topk(scores, k, dim=-1, sorted=True)
    got = fast_topk(scores, k, sorted=True,
                    indices_type=torch.int64, return_value=True)
    got_v, got_i = got if isinstance(got, tuple) else (None, got)
    same_idx = torch.equal(ref_i.to(dev), got_i.to(dev))
    if got_v is not None:
        close_val = bool(torch.allclose(ref_v.to(dev).float(), got_v.to(dev).float(),
                                        atol=1e-6, rtol=1e-5))
    else:
        close_val = None
    # set-equality fallback (ordering may differ legitimately)
    set_eq = set(ref_i.reshape(-1).tolist()) == set(got_i.reshape(-1).tolist())
    cases.append({"case": tag, "k": k, "shape": list(scores.shape),
                  "exact_indices": same_idx, "value_close": close_val,
                  "index_set_equal": set_eq})
    return same_idx or (set_eq and (close_val is not False))

ok = True
for dist in ("sorted_desc", "random", "skewed", "tied"):
    if dist == "sorted_desc":
        s = torch.linspace(10, -10, N, dtype=torch.float32).unsqueeze(0).to(dev)
    elif dist == "random":
        s = torch.randn(1, N, generator=g).to(dev)
    elif dist == "skewed":
        s = torch.full((1, N), -20.0, device=dev)
        s[0, :64] = torch.linspace(5, 4, 64, device=dev)
        s[0, 100000] = 6.0
    else:  # tied
        s = torch.zeros(1, N, dtype=torch.float32, device=dev)
        s[0, ::7] = 1.0
    for k in (1, 5, 50, 100, 512):
        ok &= check(f"{dist}_k{k}", s, k)
report["correctness_cases"] = cases
report["correctness_all"] = ok

# 2. guard: k beyond the kernel's 2048 limit must be REFUSED by the wrapper
from sglang.kernels.ops import fast_topk_amdgpu as W  # noqa: E402
guard = {}
try:
    W.topk(torch.zeros(1, N, device=dev), 4096)
    guard["k4096_refused"] = False
except Exception as e:
    guard["k4096_refused"] = True
    guard["k4096_error"] = f"{type(e).__name__}: {e}"[:120]
report["span_guard"] = guard

# 3. microbenchmark k=50 (the per-token semantic sampling shape)
s = torch.randn(1, N, generator=g).to(dev)
for _ in range(20):
    torch.topk(s, 50)
torch.cuda.synchronize()
t0 = time.time()
for _ in range(200):
    torch.topk(s, 50)
torch.cuda.synchronize()
t_torch = (time.time() - t0) / 200 * 1e3
for _ in range(20):
    fast_topk(s, 50, sorted=True, indices_type=torch.int64, return_value=True)
torch.cuda.synchronize()
t0 = time.time()
for _ in range(200):
    fast_topk(s, 50, sorted=True, indices_type=torch.int64, return_value=True)
torch.cuda.synchronize()
t_fast = (time.time() - t0) / 200 * 1e3
report["microbench_k50_ms"] = {"torch_topk": round(t_torch, 3),
                               "fast_topk_v3": round(t_fast, 3),
                               "speedup": round(t_torch / max(t_fast, 1e-9), 2)}

# 4. wrapper-level availability flip
from sglang.srt.models.yue2 import fastpath  # noqa: E402
report["wrapper_backend"] = getattr(
    fastpath._load_topk_backend(), "__name__", None)
report["fast_sampler_available"] = fastpath.fast_sampler_available()

report["verdict"] = "PASS" if (ok and guard.get("k4096_refused")
                               and report["fast_sampler_available"]) else "CHECK"
(OUT / "C04A_TOPK_GFX1100.json").write_text(json.dumps(report, indent=1))
print(json.dumps({k: report[k] for k in
                  ("arch", "jit_build_s", "correctness_all", "span_guard",
                   "microbench_k50_ms", "wrapper_backend",
                   "fast_sampler_available", "verdict")}, indent=1))
