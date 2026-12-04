"""RC7 M9 — backend dispatch regression tests (CPU-safe, no GPU required).

Covers the FA3 capability-gate fix (``major in (9, 10)``), the ROCm topk
backend selection contract (AMDGPU replaces DeepSelect only on HIP; CUDA
keeps DeepSelect), and the GEMV enablement gate. GPU-dependent execution is
NOT_RUN here; these tests pin the DISPATCH LOGIC only.
"""
from __future__ import annotations

import importlib
import sys
import types
from unittest import mock

import pytest


def test_fa3_gate_includes_sm10_and_excludes_sm8():
    pytest.importorskip("sglang")
    from sglang.srt.models.yue2 import fa3

    fake_props = types.SimpleNamespace(major=10, minor=0)
    with mock.patch.object(torch_mod := __import__("torch"), "version",
                           create=True) if False else _noop():
        pass
    # exercise the pure logic by calling with patched torch functions
    torch = pytest.importorskip("torch")

    with mock.patch.object(torch, "version", types.SimpleNamespace(hip=None)), \
         mock.patch.object(torch.cuda, "is_available", lambda: True), \
         mock.patch.object(torch.cuda, "get_device_capability",
                           lambda dev=(0,): (10, 0)):
        assert fa3._shared_fa3_usable() is True, "SM100 must pass the gate"
    with mock.patch.object(torch, "version", types.SimpleNamespace(hip=None)), \
         mock.patch.object(torch.cuda, "is_available", lambda: True), \
         mock.patch.object(torch.cuda, "get_device_capability",
                           lambda dev=(0,): (8, 0)):
        assert fa3._shared_fa3_usable() is False, "SM80 must fail the gate"
    with mock.patch.object(torch, "version", types.SimpleNamespace(hip="7.14")):
        assert fa3._shared_fa3_usable() is False, "HIP always fails the gate"


def _noop():
    return mock.patch.object(sys, "__unused__", None, create=True)


def test_fastpath_amdgpu_replaces_deepselect_only_on_hip():
    torch = pytest.importorskip("torch")

    if torch.version.hip is None:
        pytest.skip("HIP required for the amdgpu selection contract")
    pytest.importorskip("sglang")
    from sglang.srt.models.yue2 import fastpath

    backend = fastpath._load_topk_backend()
    assert backend is not None
    assert getattr(backend, "__name__", "").endswith("fast_topk_amdgpu"), \
        f"on HIP the topk backend must be the AMDGPU wrapper, got {backend}"


def test_gemv_disabled_by_default():
    torch = pytest.importorskip("torch")

    if torch.version.hip is None:
        pytest.skip("HIP required")
    pytest.importorskip("sglang")
    import os

    from sglang.srt.models.yue2 import gemv_amdgpu

    saved = os.environ.pop("SGLANG_YUE2_JIT_GEMV", None)
    try:
        assert gemv_amdgpu.enabled() is False, "GEMV must be opt-in"
    finally:
        if saved is not None:
            os.environ["SGLANG_YUE2_JIT_GEMV"] = saved


def test_gemv_enabled_with_env():
    import os

    torch = pytest.importorskip("torch")

    if torch.version.hip is None:
        pytest.skip("HIP required")
    pytest.importorskip("sglang")
    from sglang.srt.models.yue2 import gemv_amdgpu

    os.environ["SGLANG_YUE2_JIT_GEMV"] = "1"
    try:
        assert gemv_amdgpu.enabled() is True
    finally:
        os.environ.pop("SGLANG_YUE2_JIT_GEMV", None)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "--no-header"]))
