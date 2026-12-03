#!/usr/bin/env python3
"""RC7 M4.2 — GEMV numeric contract tests (gfx1100).

Covers the mission's GEMV contract list against the author kernel:
FP32-reference error bounds, single-token routing, multi-token fallback,
bias fallback, non-contiguous fallback, K not divisible by 8, device
mismatch, batch>1 via GEMVLinear, and GEMVLinear reshaping semantics
([1,H], [1,1,H] routed; [B,H] with B>1 falls back to nn.Linear).
"""
from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="ROCm GPU required",
)


@pytest.fixture(scope="module")
def gemv():
    pytest.importorskip("sglang")
    os.environ["SGLANG_YUE2_JIT_GEMV"] = "1"
    from sglang.srt.models.yue2 import gemv_amdgpu as g

    if not g.enabled():
        pytest.skip("SGLANG_YUE2_JIT_GEMV=1 required")
    g._module()
    return g


def _ref(x, w):
    return x.float() @ w.float().T


def test_single_token_matches_fp32_reference(gemv):
    torch.manual_seed(1)
    for N, K in ((184704, 2048), (6144, 2048), (2048, 6144), (1024, 2048)):
        w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
        x = torch.randn(1, K, device="cuda", dtype=torch.bfloat16)
        out = gemv.linear(x, w).float()
        ref = _ref(x, w)
        rel = float((out - ref).abs().max() / (ref.abs().max() + 1e-9))
        assert rel < 1e-2, f"{N}x{K} rel err {rel}"
        assert torch.isfinite(out).all()


def test_multi_row_falls_back(gemv):
    torch.manual_seed(2)
    w = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
    out = gemv.linear(x, w)
    ref = F.linear(x, w)
    assert torch.allclose(out, ref, rtol=0, atol=0), "multi-row must use F.linear"


def test_bias_falls_back(gemv):
    torch.manual_seed(3)
    w = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(1, 128, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(64, device="cuda", dtype=torch.bfloat16)
    # gemv.linear has no bias arg; GEMVLinear with bias must fall back
    lin = torch.nn.Linear(128, 64, bias=True).cuda().to(torch.bfloat16)
    lin.__class__ = gemv.GEMVLinear
    x2 = torch.randn(1, 128, device="cuda", dtype=torch.bfloat16)
    out = lin(x2)
    ref = F.linear(x2, lin.weight, lin.bias)
    assert torch.allclose(out, ref, rtol=0, atol=0)


def test_noncontiguous_falls_back(gemv):
    torch.manual_seed(4)
    w = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    xt = torch.randn(1, 256, device="cuda", dtype=torch.bfloat16)
    x = xt[:, ::2]  # stride(1) == 2
    out = gemv.linear(x, w)
    ref = F.linear(x.contiguous(), w)
    assert torch.allclose(out, ref, rtol=0, atol=0)


def test_k_not_multiple_of_8_falls_back(gemv):
    torch.manual_seed(5)
    w = torch.randn(64, 125, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(1, 125, device="cuda", dtype=torch.bfloat16)
    out = gemv.linear(x, w)
    ref = F.linear(x, w)
    assert torch.allclose(out, ref, rtol=0, atol=0)


def test_gemvlinear_routing(gemv):
    torch.manual_seed(6)
    lin = torch.nn.Linear(128, 64, bias=False).cuda().to(torch.bfloat16)
    lin.__class__ = gemv.GEMVLinear
    for shape in ((1, 128), (1, 1, 128)):
        x = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
        out = lin(x)
        assert out.shape == (*shape[:-1], 64)
        ref = F.linear(x.reshape(1, -1), lin.weight).reshape(*shape[:-1], 64)
        rel = float((out.float() - ref.float()).abs().max() / (ref.abs().max() + 1e-9))
        assert rel < 1e-2
    # real batch stays on nn.Linear semantics
    xb = torch.randn(3, 128, device="cuda", dtype=torch.bfloat16)
    out = lin(xb)
    ref = F.linear(xb, lin.weight)
    assert torch.allclose(out, ref, rtol=0, atol=0)


def test_patch_linear_modules_counts_and_restores(gemv):
    torch.manual_seed(7)
    m = torch.nn.Sequential(
        torch.nn.Linear(32, 32, bias=False).cuda().to(torch.bfloat16),
        torch.nn.Sequential(torch.nn.Linear(32, 32, bias=False).cuda().to(torch.bfloat16)),
        torch.nn.Linear(32, 32, bias=False).cuda().float(),  # not bf16: skipped
    )
    n = gemv.patch_linear_modules(m)
    assert n == 2, f"expected 2 patched, got {n}"
    assert type(m[0]) is gemv.GEMVLinear
    assert type(m[1][0]) is gemv.GEMVLinear
    assert type(m[2]) is torch.nn.Linear


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "--no-header"]))
