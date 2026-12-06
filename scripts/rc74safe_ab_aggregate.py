#!/usr/bin/env python3
"""RC7.4-PERF.3-SAFE — aggregate natural A/B receipts, verify sample
preservation, and emit sanitized public evidence (hashes/counts only).

Reads raw receipts from the ephemeral experiment tree (never committed) and
writes:
  reports/rc74-safe/SAMPLE_PRESERVATION_MATRIX.csv
  reports/rc74-safe/B3_B4_SAFE_MATCHED_BENCHMARK.json
  reports/rc74-safe/FULL_E2E_TIMING_LEDGER.jsonl
  reports/rc74-safe/NATURAL_RECEIPTS_SANITIZED.json
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/rc74-safe"
ARMS = ("S0", "S1", "S2", "S3")


def load_receipts(raw_root: Path) -> dict[tuple[str, str], dict]:
    data = {}
    for path in raw_root.glob("*/receipt.json"):
        receipt = json.loads(path.read_text())
        data[(receipt["arm"], receipt["request_id"])] = receipt
    return data


def sanitize(receipt: dict) -> dict:
    tokens = receipt["tokens"]
    return {
        "arm": receipt["arm"],
        "arm_config": receipt["arm_config"],
        "request_id": receipt["request_id"],
        "request": receipt["request"],
        "device": receipt["device"],
        "gcn_arch": receipt["gcn_arch"],
        "torch": receipt["torch"],
        "hip": receipt["hip"],
        "model_sha256": receipt["model_sha256"],
        "vae_sha256": receipt["vae_sha256"],
        "hparams": receipt["hparams"],
        "tokens": {
            "prefix_len": tokens["prefix_len"],
            "abc_count": tokens["abc_count"],
            "semantic_count": tokens["semantic_count"],
            "abc_sha256": tokens["abc_sha256"],
            "semantic_sha256": tokens["semantic_sha256"],
            "abc_eos": tokens["abc_eos"],
            "semantic_eos": tokens["semantic_eos"],
            "abc_truncated": tokens["abc_truncated"],
            "semantic_truncated": tokens["semantic_truncated"],
        },
        "timing": receipt["timing"],
        "audio": receipt["audio"],
        "dispatch": receipt["dispatch"],
        "raw_token_ids": "withheld from public git (authorized storage only)",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/data/yue2/experiments/out/natural")
    args = ap.parse_args()
    receipts = load_receipts(Path(args.raw))
    if not receipts:
        raise SystemExit("no receipts found")
    OUT.mkdir(parents=True, exist_ok=True)

    requests = sorted({rid for (_, rid) in receipts})
    rows = []
    bench = {}
    ledger = []
    for rid in requests:
        base = receipts.get(("S0", rid))
        if base is None:
            continue
        per_req = {}
        for arm in ARMS:
            rec = receipts.get((arm, rid))
            if rec is None:
                continue
            t, a, tok = rec["timing"], rec["audio"], rec["tokens"]
            entry = {
                "arm": arm,
                "ar_s": t["ar_s"], "nar_s": t["nar_s"], "vae_s": t["vae_s"],
                "total_s": t["total_generation_s"],
                "ar_ms_per_token": t["ar_ms_per_token"],
                "semantic_ms_per_token": t["semantic_ms_per_token"],
                "abc_ms_per_token": t["abc_ms_per_token"],
                "ar_nar_rtf": t["ar_nar_rtf"], "full_e2e_rtf": t["full_e2e_rtf"],
                "audio_s": a["duration_s"],
                "abc_count": tok["abc_count"], "semantic_count": tok["semantic_count"],
                "abc_sha256": tok["abc_sha256"], "semantic_sha256": tok["semantic_sha256"],
                "abc_eos": tok["abc_eos"], "semantic_eos": tok["semantic_eos"],
                "wav_sha256": a["wav_sha256"], "pcm16_sha256": a["pcm16_sha256"],
                "peak": a["peak"], "rms": a["rms"],
                "dispatch": rec["dispatch"],
            }
            per_req[arm] = entry
            ledger.append({"request_id": rid, **entry})
            if arm == "S0":
                continue
            same_tokens = (tok["abc_sha256"] == base["tokens"]["abc_sha256"]
                           and tok["semantic_sha256"] == base["tokens"]["semantic_sha256"])
            same_pcm = a["pcm16_sha256"] == base["audio"]["pcm16_sha256"]
            same_wav = a["wav_sha256"] == base["audio"]["wav_sha256"]
            rows.append({
                "request_id": rid, "arm": arm,
                "abc_tokens_identical": same_tokens and tok["abc_count"] == base["tokens"]["abc_count"],
                "semantic_tokens_identical": tok["semantic_sha256"] == base["tokens"]["semantic_sha256"]
                and tok["semantic_count"] == base["tokens"]["semantic_count"],
                "pcm16_identical": same_pcm,
                "wav_identical": same_wav,
                "audio_duration_delta_s": round(a["duration_s"] - base["audio"]["duration_s"], 3),
                "ar_speedup_vs_S0": round(base["timing"]["ar_s"] / t["ar_s"], 4),
                "rtf_reduction_vs_S0": round(1 - t["full_e2e_rtf"] / base["timing"]["full_e2e_rtf"], 4),
                "rows1_dispatch": rec["dispatch"]["gemv"]["rows1"],
                "rows4_dispatch": rec["dispatch"]["gemv"]["rows4"],
                "fused_dispatch": rec["dispatch"]["fused_projections"]["gemv"],
            })
        bench[rid] = per_req

    if rows:
        with open(OUT / "SAMPLE_PRESERVATION_MATRIX.csv", "w", newline="") as fh:
            import csv
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    def agg(arm: str) -> dict:
        items = [r for (a, _), r in receipts.items() if a == arm]
        if not items:
            return {"requests": 0}
        ar = sum(r["timing"]["ar_s"] for r in items)
        nar = sum(r["timing"]["nar_s"] for r in items)
        vae = sum(r["timing"]["vae_s"] for r in items)
        total = sum(r["timing"]["total_generation_s"] for r in items)
        audio = sum(r["audio"]["duration_s"] for r in items)
        tokens = sum(r["tokens"]["abc_count"] + r["tokens"]["semantic_count"] for r in items)
        totals = sorted(r["timing"]["total_generation_s"] for r in items)
        return {
            "requests": len(items),
            "ar_tokens": tokens,
            "ar_s": round(ar, 3), "nar_s": round(nar, 3), "vae_s": round(vae, 3),
            "total_s": round(total, 3), "audio_s": round(audio, 3),
            "aggregate_ar_ms_per_token": round(ar / tokens * 1000, 4),
            "aggregate_ar_nar_rtf": round((ar + nar) / audio, 6),
            "aggregate_full_e2e_rtf": round(total / audio, 6),
            "mean_total_s": round(statistics.mean(totals), 3),
            "p50_total_s": round(statistics.median(totals), 3),
            "p95_total_s": round(sorted(totals)[min(len(totals) - 1,
                                                    max(0, int(-(-len(totals) * 95 // 100)) - 1))], 3),
            "all_natural_dual_eos": all(r["tokens"]["abc_eos"] and r["tokens"]["semantic_eos"] for r in items),
            "failed_or_truncated": sum(1 for r in items
                                       if not (r["tokens"]["abc_eos"] and r["tokens"]["semantic_eos"])),
            "max_audio_peak": max((r["audio"].get("peak", 0) for r in items), default=0),
        }

    aggregate = {arm: agg(arm) for arm in ARMS}
    s0, s3 = aggregate.get("S0", {}), aggregate.get("S3", {})
    speed = {}
    if s0.get("requests") and s3.get("requests"):
        speed = {
            "aggregate_ar_speedup": round(s0["aggregate_ar_ms_per_token"]
                                          / s3["aggregate_ar_ms_per_token"], 4),
            "aggregate_ar_nar_rtf_improvement": round(
                1 - s3["aggregate_ar_nar_rtf"] / s0["aggregate_ar_nar_rtf"], 4),
            "aggregate_full_e2e_rtf_improvement": round(
                1 - s3["aggregate_full_e2e_rtf"] / s0["aggregate_full_e2e_rtf"], 4),
        }
    all_preserved = bool(rows) and all(
        r["abc_tokens_identical"] and r["semantic_tokens_identical"] and r["pcm16_identical"]
        for r in rows)
    payload = {
        "schema": "rc74safe-matched-benchmark/1",
        "raw_receipts": "ephemeral /data (not committed); sanitized copies committed",
        "requests": requests,
        "arms": aggregate,
        "S3_vs_S0": speed,
        "sample_preservation": {
            "exact_sample_preserving_requests": all_preserved,
            "pairs": len(rows),
            "all_tokens_pcm_identical": all_preserved,
        },
        "timing_semantics": {
            "ar_s": "AR pipeline (ABC + semantic) measured inside the process",
            "nar_s": "full-context NAR ODE(32)",
            "vae_s": "tiled VAE decode to CPU",
            "total_generation_s": "AR+NAR+VAE inside the generation process; excludes model load",
            "full_e2e_rtf": "total_generation_s / audio duration; NOT network/client E2E",
            "client_e2e": "NOT_RUN in this direct-pipeline harness",
        },
    }
    (OUT / "B3_B4_SAFE_MATCHED_BENCHMARK.json").write_text(json.dumps(payload, indent=1) + "\n")
    with open(OUT / "FULL_E2E_TIMING_LEDGER.jsonl", "w") as fh:
        for row in ledger:
            fh.write(json.dumps(row) + "\n")
    sanitized = [sanitize(receipts[k]) for k in sorted(receipts)]
    (OUT / "NATURAL_RECEIPTS_SANITIZED.json").write_text(
        json.dumps(sanitized, indent=1) + "\n")
    print(json.dumps({"sample_preservation": payload["sample_preservation"],
                      "aggregate": {k: v.get("requests") for k, v in aggregate.items()},
                      "speed": speed}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
