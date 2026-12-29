#!/usr/bin/env python3
"""Windows-native GPU memory budget probe (mission §7): how much GPU memory can be committed on the 8060S under
WDDM, where is the cliff, and does numerical correctness (platform canary) survive under that pressure?

Allocates bf16 blocks in --step-gib steps up to --max-gib, touching each block (fill) so the pages are committed,
and at every level records: torch allocated/reserved, HIP mem_get_info, WDDM Dedicated / Shared / Total Committed
(PDH), process private bytes, system available memory, a bf16 GEMM timing, a 1-GiB device copy bandwidth, and the
platform canary result. Stops at the first allocation failure, canary failure, or GEMM slowdown > --slowdown-x,
frees everything and re-checks the canary. Writes Q3O_WINDOWS_MEMORY_BUDGET.json + CSV.
Run under the Windows memory watchdog. Never run with PYTORCH_NO_CUDA_MEMORY_CACHING=1 (system hang, 2026-12-27)."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--step-gib", type=float, default=2.0)
    ap.add_argument("--max-gib", type=float, default=68.0)
    ap.add_argument("--slowdown-x", type=float, default=5.0)
    ap.add_argument("--check-every", type=int, default=1, help="canary/GEMM every N steps")
    a = ap.parse_args()
    import torch
    import q3o_win_worker as W
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    journal = W._Journal(out / "budget_probe_journal.jsonl")
    timeline = W.WinMemoryTimeline(out / "Q3O_MEMORY_TIMELINE_budget_probe.csv", interval_s=1.0).start()
    pdh = timeline.pdh
    torch.backends.cudnn.enabled = False
    W.WinJudgeCore._force_sdpa_math()
    rows = []
    base = None
    blocks = []
    stop_reason = None

    def measure(level_gib):
        nonlocal base
        rec = {"level_gib": round(level_gib, 2), "utc": W.utcnow()}
        free, total = torch.cuda.mem_get_info()
        rec.update(torch_allocated_gib=round(torch.cuda.memory_allocated() / 2**30, 2), torch_reserved_gib=round(torch.cuda.memory_reserved() / 2**30, 2),
                   hip_free_gib=round(free / 2**30, 2), hip_total_gib=round(total / 2**30, 2))
        if pdh:
            g = pdh.sample()
            rec.update(wddm_dedicated_gib=round(g.get("gpu_dedicated_bytes", 0) / 2**30, 2), wddm_shared_gib=round(g.get("gpu_shared_bytes", 0) / 2**30, 2),
                       wddm_total_committed_gib=round(g.get("gpu_total_committed_bytes", 0) / 2**30, 2))
        rec.update(W.host_mem())
        # bf16 GEMM 4096^3 (137 GFLOP) and a 1-GiB device copy, each 3x, best-of
        A = torch.randn(4096, 4096, device="cuda").to(torch.bfloat16); B = torch.randn(4096, 4096, device="cuda").to(torch.bfloat16)
        torch.cuda.synchronize(); ts = []
        for _ in range(3):
            t0 = time.perf_counter(); C = A @ B; torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
        rec["gemm_4096_ms"] = round(min(ts) * 1000, 2); rec["gemm_tflops"] = round(2 * 4096**3 / min(ts) / 1e12, 1)
        ref = (A[:64].float() @ B[:, :64].float()); got = (A[:64] @ B[:, :64]).float()
        rec["gemm_rel_l2_vs_cpu"] = float((got.cpu() - ref.cpu()).norm() / ref.cpu().norm())
        del A, B, C, ref, got
        x = torch.empty(1 << 29, dtype=torch.bfloat16, device="cuda"); y = torch.empty(1 << 29, dtype=torch.bfloat16, device="cuda")
        torch.cuda.synchronize(); ts = []
        for _ in range(3):
            t0 = time.perf_counter(); y.copy_(x); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
        rec["copy_1gib_ms"] = round(min(ts) * 1000, 2); rec["copy_bandwidth_gbps"] = round(2 / min(ts), 1)
        del x, y
        can = W.platform_canary()
        rec.update(canary_ok=can["all_ok"], canary_failed=can["failed"], canary_checks=can["checks"])
        if base is None:
            base = rec
        rec["gemm_slowdown_x"] = round(rec["gemm_4096_ms"] / max(base["gemm_4096_ms"], 1e-6), 2)
        return rec

    try:
        rec = measure(0.0); rec["note"] = "baseline (empty allocator)"; rows.append(rec); journal({"event": "level", **rec})
        step = int(a.step_gib * 2**30)
        level = 0.0; i = 0
        while level < a.max_gib - 1e-9:
            try:
                blk = torch.empty(step // 2, dtype=torch.bfloat16, device="cuda")
                blk.fill_(float(i + 1))
                torch.cuda.synchronize()
            except Exception as exc:  # noqa: BLE001
                stop_reason = f"allocation failure at {level:.1f}+{a.step_gib} GiB: {type(exc).__name__}: {str(exc)[:160]}"
                journal({"event": "alloc_fail", "level_gib": level, "error": stop_reason}); break
            blocks.append(blk); level += a.step_gib; i += 1
            if i % a.check_every == 0:
                rec = measure(level); rows.append(rec); journal({"event": "level", **rec})
                print(json.dumps({k: rec.get(k) for k in ("level_gib", "wddm_total_committed_gib", "wddm_shared_gib", "hip_free_gib", "sys_available_gib", "gemm_tflops", "copy_bandwidth_gbps", "canary_ok", "gemm_slowdown_x")}), flush=True)
                if not rec["canary_ok"]:
                    stop_reason = f"canary failed at {level:.1f} GiB: {rec['canary_failed']}"; break
                if rec["gemm_slowdown_x"] > a.slowdown_x:
                    stop_reason = f"GEMM slowdown x{rec['gemm_slowdown_x']} at {level:.1f} GiB"; break
        peak_committed = max((r.get("wddm_total_committed_gib", 0) for r in rows), default=0)
        peak_level = max(r["level_gib"] for r in rows)
    finally:
        del blocks
        torch.cuda.empty_cache(); torch.cuda.synchronize(); import gc; gc.collect()
        after = measure(0.0); after["note"] = "after freeing everything"
        rows.append(after)
        tl_peak = timeline.stop()
    doc = {"schema": "yue2-r3-windows-memory-budget/1", "recorded_utc": W.utcnow(), "fingerprint": W.runtime_fingerprint_win(),
           "step_gib": a.step_gib, "max_gib": a.max_gib, "stop_reason": stop_reason or "reached max_gib",
           "highest_level_reached_gib": peak_level, "peak_wddm_total_committed_gib": peak_committed,
           "canary_ok_at_all_levels": all(r["canary_ok"] for r in rows), "canary_ok_after_free": after["canary_ok"],
           "timeline_peak": tl_peak, "levels": rows,
           "note": "torch reports the HIP-visible pool; the WDDM Total Committed counter is the authoritative budget. A full thinker needs ~58 GiB resident; "
                   "hybrid_disk placements 30/18, 33/15, 36/12 need ~39-45 GiB of GPU memory plus activations."}
    (out / "Q3O_WINDOWS_MEMORY_BUDGET.json").write_text(json.dumps(doc, indent=1, default=str), encoding="utf-8")
    with open(out / "Q3O_WINDOWS_MEMORY_BUDGET.csv", "w", newline="", encoding="utf-8") as f:
        keys = sorted({k for r in rows for k in r if isinstance(r[k], (int, float, str, bool))})
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print(json.dumps({k: doc[k] for k in ("stop_reason", "highest_level_reached_gib", "peak_wddm_total_committed_gib", "canary_ok_at_all_levels", "canary_ok_after_free")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
