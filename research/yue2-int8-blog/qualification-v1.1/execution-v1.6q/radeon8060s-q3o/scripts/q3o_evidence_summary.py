#!/usr/bin/env python3
"""Build Q3O_MEMORY_BEFORE_AFTER.csv and Q3O_PLACEMENT_FINAL.json from the evidence under analysis/audio_tower/
(receipts written by the engine/probe/watchdog) plus the Windows-side GPU counters sampled during the runs
(analysis/audio_tower/platform/windows_gpu_memory_counters.csv). Pure file reading; no GPU."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AT = ROOT / "analysis" / "audio_tower"


def j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main() -> int:
    unfixed = j(AT / "unfixed_stall" / "WATCHDOG_TRIP.json")
    unfixed_sum = j(AT / "unfixed_stall" / "EXTERNAL_MEMORY_SUMMARY.json")
    fixed = j(AT / "fixed" / "AUDIO_TOWER_PROBE_RESULT.json")
    runs = {
        "hybrid_pinned_reserve4.5_36-12": AT / "full_model" / "run1_hybrid_pinned_reserve4.5_36-12_slow_decode_killed",
        "hybrid_pinned_reserve8_33-15": AT / "full_model" / "run2_hybrid_pinned_reserve8_33-15_stall_tok520",
        "hybrid_disk_reserve8_33-15": AT / "full_model" / "run4_hybrid_disk_reserve8_lost_copy_completion",
    }
    budget = {k: j(v / "Q3O_MEMORY_BUDGET.json") for k, v in runs.items()}
    tl = {}
    for k, v in runs.items():
        rows = [r for r in csv.DictReader(open(v / "Q3O_MEMORY_TIMELINE.csv", encoding="utf-8")) if r.get("gpu_allocated_bytes", "").lstrip("-").isdigit()]
        assert rows, f"no numeric timeline rows in {v}"
        tl[k] = {"gpu_alloc_max_gib": max(int(r["gpu_allocated_bytes"]) for r in rows) / 2**30,
                 "gpu_reserved_max_gib": max(int(r["gpu_reserved_bytes"]) for r in rows) / 2**30,
                 "vm_rss_max_gib": max(int(r["VmRSS_kB"]) for r in rows) / 2**20,
                 "vm_swap_max_gib": max(int(r["VmSwap_kB"]) for r in rows) / 2**20,
                 "wsl_mem_available_min_mib": min(int(r["wsl_MemAvailable_kB"]) for r in rows) / 1024,
                 "gpu_used_max_gib_hip": (max(int(r["gpu_used_bytes"]) for r in rows) / 2**30) if any(int(r["gpu_used_bytes"]) > 0 for r in rows) else None}

    def row(stage, scenario, gpu_alloc, gpu_committed, rss, rss_peak, swap, avail_min, outcome, source):
        return {"stage": stage, "scenario": scenario, "gpu_torch_allocated_gib": gpu_alloc, "gpu_committed_windows_gib": gpu_committed,
                "worker_rss_gib": rss, "worker_rss_peak_gib": rss_peak, "worker_swap_gib": swap, "wsl_mem_available_min_mib": avail_min,
                "outcome": outcome, "source": source}

    before_after = [
        row("before", "full 30B model, no platform fix (first generate)", "44.81 (flat during the stall)", "n/a", 32.01, 59.44, 15.26, 57,
            "RC=137 (WSL guest OOM-kill); reproduced 3x; stalled >5 min inside Qwen3OmniMoeAudioEncoder",
            "CHECKPOINT_2026-12-27 (09:40Z) F6; analysis/diag/, analysis/calibration_attempts/"),
        row("isolated_tower_unfixed", "1.21 GiB audio tower ONLY, no platform fix, B_p020_c1", round(fixed["load_receipt"]["total_gib"], 2), "n/a", 2.3,
            round(unfixed_sum["peak"]["RssAnon_kB"], 2), round(unfixed_sum["peak"]["VmSwap_kB"], 3), round(unfixed_sum["min_wsl_MemAvailable_mib"], 1),
            f"watchdog SIGTERM after {unfixed_sum['wall_seconds']} s ({unfixed['reason']}); same signature as the whole-model stall",
            "analysis/audio_tower/unfixed_stall/"),
        row("isolated_tower_fixed", "1.21 GiB audio tower ONLY, q3o_gfx1151_castfix + MIOpen conv off, B_p020_c1 x3", fixed["peak_alloc_gib"], "n/a", 2.87, 2.87, 0.0, 56 * 1024,
            "status OK; embedding [1579, 2048]; GPU bf16 vs CPU bf16 rel_l2 1.69e-2; 1.90 s / 1.23 s / 1.22 s",
            "analysis/audio_tower/fixed/AUDIO_TOWER_PROBE_RESULT.json, EXTERNAL_MEMORY_TIMELINE.csv"),
        row("full_model_hybrid_pinned_reserve4.5", "hybrid(pinned) 36 resident / 12 streamed", round(tl["hybrid_pinned_reserve4.5_36-12"]["gpu_alloc_max_gib"], 2), "n/a",
            round(tl["hybrid_pinned_reserve4.5_36-12"]["vm_rss_max_gib"], 2), round(tl["hybrid_pinned_reserve4.5_36-12"]["vm_rss_max_gib"], 2), round(tl["hybrid_pinned_reserve4.5_36-12"]["vm_swap_max_gib"], 2),
            round(tl["hybrid_pinned_reserve4.5_36-12"]["wsl_mem_available_min_mib"], 0), "decode ran >3 min without completing; killed (run1)", "analysis/audio_tower/full_model/run1_*/Q3O_MEMORY_TIMELINE.csv"),
        row("full_model_hybrid_pinned_reserve8", "hybrid(pinned) 33 resident / 15 streamed", round(tl["hybrid_pinned_reserve8_33-15"]["gpu_alloc_max_gib"], 2), 74.74,
            round(tl["hybrid_pinned_reserve8_33-15"]["vm_rss_max_gib"], 2), round(tl["hybrid_pinned_reserve8_33-15"]["vm_rss_max_gib"], 2), round(tl["hybrid_pinned_reserve8_33-15"]["vm_swap_max_gib"], 2),
            round(tl["hybrid_pinned_reserve8_33-15"]["wsl_mem_available_min_mib"], 0), "520 tokens generated (~0.5 s/token) then stalled: GPU compute idle 0.4 %, ROCr busy-waiting in a synchronous copy (run2)",
            "analysis/audio_tower/full_model/run2_*/, platform/windows_gpu_memory_counters.csv, full_model/pyspy/pyspy_run2_stall_copy_.txt"),
        row("full_model_hybrid_disk_reserve8", "hybrid_disk (mmap) 33 resident / 15 streamed, no pinned copy", round(tl["hybrid_disk_reserve8_33-15"]["gpu_alloc_max_gib"], 2), 44.52,
            round(tl["hybrid_disk_reserve8_33-15"]["vm_rss_max_gib"], 2), round(tl["hybrid_disk_reserve8_33-15"]["vm_rss_max_gib"], 2), round(tl["hybrid_disk_reserve8_33-15"]["vm_swap_max_gib"], 2),
            round(tl["hybrid_disk_reserve8_33-15"]["wsl_mem_available_min_mib"], 0), "stalled in the first forward before any token: GPU compute idle, main thread in get_placeholder_mask .to() (run4)", "analysis/audio_tower/full_model/run4_*/"),
    ]
    with open(ROOT / "Q3O_MEMORY_BEFORE_AFTER.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(before_after[0].keys())); w.writeheader(); w.writerows(before_after)

    def plan(k):
        b = budget[k]["receipt"]
        u = b.get("unified_pool_receipt") or {}
        return {"placement": budget[k]["mode"], "resident_layers": budget[k]["resident_layers"], "streamed_layers": len(budget[k]["streamed_layers"]),
                "reserve_gib": b.get("reserve_gib", round(b.get("reserve_bytes", 0) / 2**30, 2)),
                "thinker_weight_gib": round((u.get("thinker_weight_bytes") or 0) / 2**30, 3),
                "gpu_torch_allocated_max_gib": round(tl[k]["gpu_alloc_max_gib"], 2), "worker_rss_max_gib": round(tl[k]["vm_rss_max_gib"], 2)}

    final = {
        "schema": "yue2-v16q-q3o-placement-final/1",
        "recorded_utc": "2026-12-27T13:00:00Z",
        "device": "AMD Radeon 8060S (gfx1151) APU, WSL2, 123.65 GB shared memory",
        "budget_facts": {"hip_reports_total_gib": 102.9, "measured_usable_pool_gib": 50.0, "committed_cliff_gib": 56.0,
                         "pinned_host_buffers_count_against_gpu_budget": True,
                         "windows_gpu_total_committed_gib": {"hybrid_pinned_reserve8": 74.74, "hybrid_disk_reserve8": 44.52},
                         "windows_gpu_shared_usage_gib": {"hybrid_pinned_reserve8": 70.81, "hybrid_disk_reserve8": 40.66}},
        "reserve_to_layers_unit_tested": {"4.5": "36 resident / 12 streamed", "8.0": "33 / 15", "12.0": "30 / 18"},
        "measured_plans": {k: plan(k) for k in runs},
        "viable_on_this_device": "hybrid_disk only (pinned-hybrid commits ~75 GiB, past the cliff)",
        "numerically_verified_end_to_end": False,
        "blocker": "platform correctness (GFX1151_PLATFORM_VERDICT.md): the 30B judge does not compute reliably on this WSL2 torch build, so no placement has produced a valid score",
        "sources": ["analysis/audio_tower/full_model/run*/Q3O_MEMORY_BUDGET.json", "analysis/audio_tower/full_model/run*/Q3O_MEMORY_TIMELINE.csv",
                    "analysis/audio_tower/platform/windows_gpu_memory_counters.csv", "tests/test_q3o_planner_v16q.py"],
    }
    (ROOT / "Q3O_PLACEMENT_FINAL.json").write_bytes(json.dumps(final, indent=1).encode("utf-8"))
    print(json.dumps({"before_after_rows": len(before_after), "placement_plans": list(final["measured_plans"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
