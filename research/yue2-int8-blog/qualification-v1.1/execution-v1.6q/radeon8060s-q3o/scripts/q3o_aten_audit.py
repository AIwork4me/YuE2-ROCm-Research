#!/usr/bin/env python3
"""gfx1151 aten op reliability audit: run every reduction-like op that appears in the Q3O judge path (and
the generic reduction family) on realistic shapes x dtypes x repeats, on GPU, and compare with CPU.

Native platform only (no cast fix installed) so the raw defect set is measured. Writes
ATEN_OP_AUDIT.json: per op -> {fail_rate, bad_shapes, sample}. Exit 0 always (it is an audit)."""
from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SHAPES = [(64,), (448,), (2078,), (12148,), (151936,), (1, 151936), (2078, 128), (128, 2078, 1), (32, 2078, 128), (4096, 2048), (8,)]
REPS = 4


def mk(shape, dt, kind="ones"):
    n = int(np.prod(shape))
    if kind == "ones":
        return torch.ones(n, dtype=dt).reshape(shape)
    g = torch.Generator().manual_seed(1234 + n)
    if dt.is_floating_point:
        return torch.randn(n, generator=g).to(dt).reshape(shape)
    return torch.randint(0, 1000, (n,), generator=g).to(dt).reshape(shape)


def close(a, b, dt):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if dt in (torch.bool,) or not dt.is_floating_point:
        return torch.equal(a, b)
    tol = 1e-2 if dt == torch.bfloat16 else 1e-4
    return bool(((a.float() - b.float()).abs() <= tol * (b.float().abs() + 1e-6)).all())


OPS = {
    "sum_all": lambda x: x.sum(),
    "sum_last": lambda x: x.sum(-1),
    "mean_last": lambda x: x.mean(-1) if x.is_floating_point() else x.float().mean(-1).long(),
    "var_last": lambda x: x.var(-1, unbiased=False) if x.is_floating_point() else None,
    "norm": lambda x: x.norm() if x.is_floating_point() else None,
    "argmax": lambda x: x.argmax(),
    "argmax_last": lambda x: x.argmax(-1),
    "max": lambda x: x.max(),
    "max_last": lambda x: x.max(-1).values if x.is_floating_point() else x.max(-1).values,
    "cumsum": lambda x: x.cumsum(-1),
    "sort_desc_stable_last": lambda x: torch.sort(x, dim=-1, descending=True, stable=True).indices if x.dim() >= 2 else None,
    "topk8_last": lambda x: torch.topk(x, 8, dim=-1).indices if (x.dim() >= 2 and x.shape[-1] >= 8) else None,
    "any": lambda x: (x > 0).any(),
    "all": lambda x: (x > 0).all(),
    "count_nonzero": lambda x: torch.count_nonzero(x),
    "nonzero_len": lambda x: torch.tensor([(x > 500).nonzero().shape[0]]) if not x.is_floating_point() else torch.tensor([(x > 0.5).nonzero().shape[0]]),
    "softmax_last": lambda x: F.softmax(x.float(), -1) if x.is_floating_point() and x.dim() >= 2 else None,
    "logsumexp_last": lambda x: torch.logsumexp(x.float(), -1) if x.is_floating_point() and x.dim() >= 2 else None,
    "matmul_ones_sum": lambda x: (x.float() @ torch.ones(x.shape[-1], dtype=torch.float32)) if x.is_floating_point() and x.dim() >= 1 else None,
    "index_add": lambda x: torch.zeros(8, x.shape[-1] if x.dim() > 1 else 1, dtype=x.dtype).index_add_(0, torch.arange(8) % 8, x.reshape(-1, x.shape[-1] if x.dim() > 1 else 1)[:8]) if x.numel() >= 8 else None,
    "masked_scatter_sum": lambda x: (torch.zeros_like(x).masked_scatter_(torch.ones_like(x, dtype=torch.bool), x)) if x.is_floating_point() else None,
}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    dev = "cuda"
    report = collections.defaultdict(lambda: {"runs": 0, "fails": 0, "bad": [], "sample": None})
    t0 = time.time()
    for dt in (torch.float32, torch.bfloat16, torch.int64):
        for shape in SHAPES:
            x = mk(shape, dt)
            for name, fn in OPS.items():
                try:
                    ref = fn(x)
                except Exception:
                    ref = None
                if ref is None or (isinstance(ref, torch.Tensor) and ref.numel() == 0):
                    continue
                for rep in range(REPS):
                    try:
                        g = fn(x.to(dev))
                        g = g.cpu() if isinstance(g, torch.Tensor) else g
                        ok = close(g, ref, dt) if isinstance(g, torch.Tensor) else (g == ref)
                        if not dt.is_floating_point and isinstance(ref, torch.Tensor) and ref.is_floating_point():
                            ok = close(g.float(), ref, torch.float32)
                    except Exception as exc:  # noqa: BLE001
                        ok = False; g = f"{type(exc).__name__}: {exc}"[:80]
                    r = report[name]; r["runs"] += 1
                    if not ok:
                        r["fails"] += 1
                        key = f"{str(dt).replace('torch.','')}:{shape}"
                        if key not in r["bad"]:
                            r["bad"].append(key)
                        if r["sample"] is None:
                            def _s(v):
                                v = v.tolist() if isinstance(v, torch.Tensor) else v
                                return v[:6] if isinstance(v, list) else v
                            r["sample"] = {"shape": shape, "dtype": str(dt), "gpu": _s(g), "cpu": _s(ref)}
    out = {"schema": "yue2-v16q-aten-op-audit/1", "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "platform": {"torch": torch.__version__, "hip": torch.version.hip, "gpu": torch.cuda.get_device_name(0), "arch": torch.cuda.get_device_properties(0).gcnArchName},
           "cast_fix_installed": False, "reps": REPS, "shapes": [list(s) for s in SHAPES], "wall_seconds": round(time.time() - t0, 1),
           "ops": {k: {**v, "fail_rate": round(v["fails"] / v["runs"], 3)} for k, v in sorted(report.items(), key=lambda kv: -kv[1]["fails"] / kv[1]["runs"])},
           "reliable": sorted(k for k, v in report.items() if v["fails"] == 0), "unreliable": sorted(k for k, v in report.items() if v["fails"] > 0)}
    Path(a.out).write_bytes(json.dumps(out, indent=1, default=str).encode("utf-8"))
    print(f"wall {out['wall_seconds']}s")
    for k, v in out["ops"].items():
        print(f"  {k:22} fail {v['fails']:3}/{v['runs']:3} ({v['fail_rate']:.0%})  bad={v['bad'][:4]}")
    print("RELIABLE:", out["reliable"]); print("UNRELIABLE:", out["unreliable"])


if __name__ == "__main__":
    main()
