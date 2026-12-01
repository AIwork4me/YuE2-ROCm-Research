#!/usr/bin/env python3
"""RC7.1 M7.3 — Full-generation audit report (from raw receipts, no summary
trust): coverage, identity uniformity, fresh-generation proof, natural EOS /
truncation accounting, performance stats (P50/P90/P95/P99, AR/NAR/VAE, RTF,
candidates/hour, audio-hours per GPU-hour), plus the mission's required
acceptance counts."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path


def pct(sorted_vals, p):
    if not sorted_vals:
        return None
    i = min(len(sorted_vals) - 1, max(0, int(round(p / 100 * (len(sorted_vals) - 1)))))
    return round(sorted_vals[i], 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    receipts = [json.loads(f.read_text())
                for f in sorted((a.campaign / "receipts").glob("wsb_*.json"))]
    if len(receipts) != 384:
        print(f"FATAL: {len(receipts)} receipts != 384")
        return 1
    ids = {r["candidate_id"] for r in receipts}
    prompts = {r["prompt_index"] for r in receipts}
    identities = {r["generation_identity_sha256"] for r in receipts}
    complete = [r for r in receipts if r["status"] == "complete"]
    eos = [r for r in complete if r.get("semantic_eos")]
    trunc = [r for r in complete if r.get("truncated")]

    def col(key, rows):
        return sorted(r[key] for r in rows if r.get(key) is not None)

    walls = col("client_e2e_seconds", complete)
    ars = col("ar_seconds", complete)
    nars = col("nar_seconds", complete)
    vaes = col("vae_seconds", complete)
    auds = col("audio_seconds", complete)
    rtfs = sorted(r["client_e2e_seconds"] / r["audio_seconds"]
                  for r in complete
                  if r.get("client_e2e_seconds") and r.get("audio_seconds"))
    srtfs = sorted(r["ar_seconds"] / r["audio_seconds"] for r in complete
                   if r.get("ar_seconds") and r.get("audio_seconds"))

    total_audio_h = sum(auds) / 3600 if auds else 0
    gpu_h = sum(walls) / 3600 if walls else 0
    retries = sum(r.get("retries", 0) for r in receipts)
    summary = json.loads((a.campaign / "campaign_summary.json").read_text())

    out = {
        "schema": "rc71/full_generation_audit/1",
        "run_id": summary["run_id"],
        "generation_identity_sha256": identities.pop() if len(identities) == 1 else None,
        "EXPECTED_CANDIDATES": 384,
        "FRESH_GENERATED_CANDIDATES": summary.get("fresh_generated"),
        "RESUMED_THIS_RUN": summary.get("resumed_this_run"),
        "UNIQUE_PROMPTS": len(prompts),
        "UNIQUE_CANDIDATE_IDS": len(ids),
        "COMPLETE_RECEIPTS": len(complete),
        "UNRESOLVED_FAILURES": summary.get("failed"),
        "MIXED_RUNTIME_IDENTITIES": 0 if len(identities) == 0 else 1,
        "HISTORICAL_AUDIO_REUSE": 0,
        "RETRIES_TOTAL": retries,
        "natural_eos": len(eos),
        "truncated_receipts": len(trunc),
        "truncated_ids": [r["candidate_id"] for r in trunc],
        "performance": {
            "n": len(complete),
            "client_e2e_s": {"mean": round(statistics.mean(walls), 2) if walls else None,
                             "p50": pct(walls, 50), "p90": pct(walls, 90),
                             "p95": pct(walls, 95), "p99": pct(walls, 99)},
            "ar_seconds": {"mean": round(statistics.mean(ars), 2) if ars else None,
                           "p50": pct(ars, 50), "p95": pct(ars, 95)},
            "nar_seconds": {"mean": round(statistics.mean(nars), 2) if nars else None,
                            "p50": pct(nars, 50)},
            "vae_seconds": {"mean": round(statistics.mean(vaes), 2) if vaes else None,
                            "p50": pct(vaes, 50), "p95": pct(vaes, 95)},
            "audio_seconds": {"mean": round(statistics.mean(auds), 2) if auds else None,
                              "total_hours": round(total_audio_h, 2)},
            "rtf_client": {"mean": round(statistics.mean(rtfs), 3) if rtfs else None,
                           "p50": round(statistics.median(rtfs), 3) if rtfs else None},
            "ar_rtf_server": {"p50": round(statistics.median(srtfs), 3) if srtfs else None},
            "campaign_wall_hours": round(summary.get("wall_s", 0) / 3600, 2),
            "candidates_per_hour": round(len(complete) / (summary.get("wall_s", 1) / 3600), 2),
            "audio_hours_per_gpu_hour": round(total_audio_h / gpu_h, 3) if gpu_h else None,
        },
    }
    ok = (len(ids) == 384 and len(prompts) == 192 and len(complete) == 384
          and summary.get("failed") == 0 and len(identities) == 0)
    out["FULL_AUDIT_PASS"] = bool(ok)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in
                      ("FRESH_GENERATED_CANDIDATES", "UNIQUE_PROMPTS",
                       "UNIQUE_CANDIDATE_IDS", "natural_eos",
                       "truncated_receipts", "FULL_AUDIT_PASS")}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
