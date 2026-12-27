#!/usr/bin/env python3
"""Summarise Windows WDDM GPU adapter memory counters sampled during the F03 runs."""
from __future__ import annotations
import argparse, json
from datetime import datetime, timezone
from pathlib import Path


def parse_ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e-dir", type=Path, required=True)
    a = ap.parse_args()
    A = a.e_dir / "analysis" / "f03"
    out = {"schema": "yue2-v15-vae-wddm-summary/1", "source":
           "Windows Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory, 1 Hz, gpu_mem_sampler.ps1",
           "runs": {}}
    for v in ("V0", "V1"):
        for s in (1, 2):
            rd = A / "runs" / v / f"start{s}"
            p = rd / "wddm_sampler.jsonl"
            if not p.is_file():
                out["runs"][f"{v}_start{s}"] = {"missing": str(p)}
                continue
            samples = []
            for line in p.read_text(errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    samples.append(json.loads(line))
                except Exception:
                    continue
            # AMD adapter = the one with the largest dedicated usage across the file
            best = {}
            for smp in samples:
                for ad in smp.get("adapters") or []:
                    nm = ad.get("name")
                    if nm not in best or ad.get("dedicated", 0) > best[nm].get("dedicated", 0):
                        best[nm] = ad
            amd = max(best, key=lambda k: best[k].get("dedicated", 0)) if best else None
            ded = [int(x["dedicated"]) for smp in samples for x in (smp.get("adapters") or []) if x.get("name") == amd]
            shm = [int(x["shared"]) for smp in samples for x in (smp.get("adapters") or []) if x.get("name") == amd]
            com = [int(x["committed"]) for smp in samples for x in (smp.get("adapters") or []) if x.get("name") == amd]
            rec = {"samples": len(samples), "amd_adapter": amd,
                   "dedicated_max_bytes": max(ded) if ded else None,
                   "shared_max_bytes": max(shm) if shm else None,
                   "committed_max_bytes": max(com) if com else None,
                   "dedicated_min_bytes": min(ded) if ded else None,
                   "shared_min_bytes": min(shm) if shm else None,
                   "dedicated_max_gib": round(max(ded) / 2**30, 3) if ded else None,
                   "shared_max_gib": round(max(shm) / 2**30, 3) if shm else None,
                   "committed_max_gib": round(max(com) / 2**30, 3) if com else None}
            for fn, key in (("run_start_utc.txt", "run_start_utc"), ("run_end_utc.txt", "run_end_utc")):
                if (rd / fn).is_file():
                    rec[key] = (rd / fn).read_text().strip()
            out["runs"][f"{v}_start{s}"] = rec
            print(v, s, rec["samples"], rec.get("dedicated_max_gib"), rec.get("shared_max_gib"))
    allr = [r for r in out["runs"].values() if r.get("samples")]
    out["combined"] = {
        "dedicated_max_gib": max(r["dedicated_max_gib"] for r in allr) if allr else None,
        "shared_max_gib": max(r["shared_max_gib"] for r in allr) if allr else None,
        "committed_max_gib": max(r["committed_max_gib"] for r in allr) if allr else None,
    }
    (A / "wddm_summary.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()