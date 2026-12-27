#!/usr/bin/env python3
"""gfx1151 platform baseline — reproducible measurement of what is and is not numerically correct on this
Radeon 8060S / WSL2 / ROCm 10.1 / torch 2.14.0+rocm10.1.0 stack, against CPU references.

No cast fix, no SDMA override. Every item is repeated --reps times and counted. `--barrier` adds
`torch.cuda.synchronize()` after every host->device copy (and before every device->host read), which tests
whether the failures are a copy/kernel ordering problem. Run on a FRESH VM (`wsl --shutdown` first) and
again after heavy load to see the state dependence. Writes PLATFORM_BASELINE[_barrier].json."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--barrier", action="store_true", help="sync after every H2D and before every D2H")
    ap.add_argument("--barrier-mode", choices=["both", "after_h2d", "before_d2h"], default="both")
    a = ap.parse_args()
    sync_after = a.barrier and a.barrier_mode in ("both", "after_h2d")
    sync_before = a.barrier and a.barrier_mode in ("both", "before_d2h")

    def H(x):
        y = x.cuda()
        if sync_after:
            torch.cuda.synchronize()
        return y

    def D(y):
        if sync_before:
            torch.cuda.synchronize()
        return y.cpu()

    R = {"schema": "yue2-v16q-platform-baseline/1", "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "torch": torch.__version__, "hip": torch.version.hip, "gpu": torch.cuda.get_device_name(0),
         "arch": torch.cuda.get_device_properties(0).gcnArchName, "barrier": a.barrier, "barrier_mode": a.barrier_mode if a.barrier else "none", "reps": a.reps}
    fails: dict[str, int] = {}

    def fail(name, ok):
        fails[name] = fails.get(name, 0) + (0 if ok else 1)

    x8 = torch.randn(8, 1, 128, 100).to(torch.bfloat16)
    w = (torch.randn(480, 1, 3, 3) * 0.05).to(torch.bfloat16)
    b = (torch.randn(480) * 0.1).to(torch.bfloat16)
    ref_conv = F.conv2d(x8.float(), w.float(), b.float(), stride=2, padding=1)
    for rep in range(a.reps):
        # dtype conversions
        t = torch.tensor([12148], dtype=torch.int64)
        fail("cast_int64_to_f32", H(t).float().item() == 12148.0)
        fail("cast_ceil_div_long", torch.ceil(H(t) / 100).long().item() == 122)
        fail("cast_f32_to_int64", H(torch.tensor([122.0, 121.0, 7.9, 0.5])).long().tolist() == [122, 121, 7, 0])
        fail("cast_int32_to_int64", H(torch.tensor([122, 121, 7], dtype=torch.int32)).long().tolist() == [122, 121, 7])
        fail("cast_bf16_to_f32", H(torch.tensor([1.5, 2.5], dtype=torch.bfloat16)).float().tolist() == [1.5, 2.5])
        fail("cast_f32_to_bf16", H(torch.tensor([1.5, 2.5])).to(torch.bfloat16).float().tolist() == [1.5, 2.5])
        # reductions / argmax / scatter
        for n in (64, 448, 2078, 12148, 151936):
            fail(f"sum_{n}_f32", H(torch.ones(n)).sum().item() == n)
        fail("sum_151936_int64", H(torch.ones(151936, dtype=torch.int64)).sum().item() == 151936)
        lg = torch.randn(1, 151936)
        fail("argmax_151936", H(lg).argmax().item() == lg.argmax().item())
        idx = torch.arange(8) % 8
        src = torch.randn(8, 2048).to(torch.bfloat16)
        ref = torch.zeros(8, 2048, dtype=torch.bfloat16).index_add_(0, idx, src)
        fail("index_add_8x2048", torch.equal(torch.zeros(8, 2048, dtype=torch.bfloat16).cuda().index_add_(0, idx.cuda(), src.cuda()).cpu(), ref))
        m = torch.randn(4096, 2048)
        fail("mean_2048_f32", torch.allclose(H(m).mean(-1).cpu(), m.mean(-1), atol=1e-4))
        fail("var_2048_f32", torch.allclose(H(m).var(-1, unbiased=False).cpu(), m.var(-1, unbiased=False), atol=1e-4))
        x = torch.randn(2078, 128)
        fail("sort_stable_2078x128", torch.equal(torch.sort(H(x), dim=-1, descending=True, stable=True).indices.cpu(), torch.sort(x, dim=-1, descending=True, stable=True).indices))
        fail("softmax_2078x128", torch.allclose(F.softmax(H(x), -1).cpu(), F.softmax(x, -1), atol=1e-5))
        # GEMMs (hipBLAS) at the model's sizes
        Wt = torch.randn(5120, 2048).to(torch.bfloat16)
        xx = torch.randn(2078, 2048).to(torch.bfloat16)
        refg = xx.float() @ Wt.float().T
        fail("gemm_bf16_2078x2048x5120", float(((H(xx) @ H(Wt).T).float().cpu() - refg).norm() / refg.norm()) < 2e-2)
        lm = torch.randn(151936, 2048).to(torch.bfloat16)
        q = torch.randn(1, 2048).to(torch.bfloat16)
        refl = q.float() @ lm.float().T
        fail("gemm_bf16_lmhead_1x2048x151936", float(((H(q) @ H(lm).T).float().cpu() - refl).norm() / refl.norm()) < 2e-2)
        # convolutions: MIOpen bf16 vs aten native bf16
        torch.backends.cudnn.enabled = True
        fail("conv_bf16_miopen", float((D(F.conv2d(H(x8), H(w), H(b), stride=2, padding=1)).float() - ref_conv).norm() / ref_conv.norm()) <= 0.01)
        torch.backends.cudnn.enabled = False
        fail("conv_bf16_aten_native", float((D(F.conv2d(H(x8), H(w), H(b), stride=2, padding=1)).float() - ref_conv).norm() / ref_conv.norm()) <= 0.01)
        # sub-4-byte unaligned slice writes (GPU-born data only)
        out = torch.zeros((64, 13), dtype=torch.bfloat16, device="cuda")
        s1 = torch.ones(13, dtype=torch.bfloat16, device="cuda")
        for i in range(64):
            out[i, :13] = s1
        fail("slice_write_bf16_odd_width", torch.equal(D(out), torch.ones(64, 13, dtype=torch.bfloat16)))
        pm = torch.nn.utils.rnn.pad_sequence([torch.ones(n, dtype=torch.bool, device="cuda") for n in [13] * 121 + [6]], batch_first=True)
        fail("pad_sequence_bool_122x13", int(D(pm).sum()) == 1579)
        # streamed-expert pattern: pinned host buffer -> GPU staging buffer, then a GEMM
        p = torch.randn(768, 2048).to(torch.bfloat16).pin_memory()
        refg2 = p.float() @ p.float().T
        st = torch.empty(768, 2048, dtype=torch.bfloat16, device="cuda")
        st.copy_(p, non_blocking=False)
        if sync_after:
            torch.cuda.synchronize()
        g2 = st.float() @ st.float().T
        fail("pinned_copy_then_gemm", float((D(g2) - refg2).norm() / refg2.norm()) > 1e-4)
    R["fails_over_reps"] = {k: f"{v}/{a.reps}" for k, v in sorted(fails.items())}
    R["reliable"] = sorted(k for k, v in fails.items() if v == 0)
    R["unreliable"] = sorted(k for k, v in fails.items() if v > 0)
    torch.backends.cudnn.enabled = True
    R["miopen_bf16_conv_rel_l2"] = [round(float((D(F.conv2d(H(x8), H(w), H(b), stride=2, padding=1)).float() - ref_conv).norm() / ref_conv.norm()), 5) for _ in range(3)]
    torch.backends.cudnn.enabled = False
    R["aten_bf16_conv_rel_l2"] = [round(float((D(F.conv2d(H(x8), H(w), H(b), stride=2, padding=1)).float() - ref_conv).norm() / ref_conv.norm()), 5) for _ in range(3)]
    Path(a.out).write_bytes(json.dumps(R, indent=1).encode("utf-8"))
    print(json.dumps(R["fails_over_reps"], indent=1)); print("RELIABLE", R["reliable"]); print("UNRELIABLE", R["unreliable"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
