#!/usr/bin/env python3
"""RC807-R.2 ER-01 — recompute the PR #42 matched-A/B scoreboard and record
the corrected statistical semantics.

Corrects four published claims:
  1. 20.836 -> 16.315 ms/token is the token-weighted AGGREGATE AR time
     (ABC + semantic, whole AR), not semantic decode alone. The semantic-only
     figure is recomputed separately.
  2. AR+NAR RTF is not "Server E2E": it excludes VAE, serialization and
     transport. It is an AR+NAR compute proxy.
  3. The 36 request-rows of MATCHED_AB_SCOREBOARD are distinct from the
     22/22 SONG-audit arm-requests; they must never share a denominator.
  4. B4-Graph vs D2-pure ran different natural trajectories and different
     audio durations; the ratio is not a strictly matched-workload result.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "reports/rc74p2/MATCHED_AB_SCOREBOARD.json"
OUT = ROOT / "reports/rc807-r2"


def arm_stats(entry):
    rows = entry["per_request"]
    tokens = sum(r["abc_tokens"] + r["semantic_tokens"] for r in rows)
    sem_tokens = sum(r["semantic_tokens"] for r in rows)
    ar = sum(r["ar_total_seconds"] for r in rows)
    sem_only = sum(r["semantic_seconds_only"] for r in rows)
    abc = sum(r["abc_seconds"] for r in rows)
    nar = sum(r["nar_seconds"] for r in rows)
    audio = sum(r["audio_seconds"] for r in rows)
    return {
        "requests": len(rows),
        "ar_tokens": tokens,
        "semantic_tokens": sem_tokens,
        "abc_seconds": round(abc, 4),
        "semantic_only_seconds": round(sem_only, 4),
        "ar_total_seconds": round(ar, 4),
        "nar_seconds": round(nar, 4),
        "audio_seconds": round(audio, 4),
        "aggregate_ar_ms_per_token": round(ar / tokens * 1000.0, 4),
        "semantic_only_ms_per_token": round(sem_only / sem_tokens * 1000.0, 4),
        "abc_ms_per_token": round(abc / max(1, tokens - sem_tokens) * 1000.0, 4),
        "ar_plus_nar_rtf": round((ar + nar) / audio, 6),
        "ar_nar_realtime_speed": round(audio / (ar + nar), 6),
        "mean_of_per_request_semantic_ms": round(
            sum(r["semantic_ms_per_token"] for r in rows) / len(rows), 4
        ),
        "dual_eos": all(r["abc_eos"] and r["semantic_eos"] for r in rows),
        "ode32": all(r["ode_steps"] == 32 for r in rows),
        "truncated": sum(1 for r in rows if r["truncated"]),
        "audio_sha256": {r["id"]: r["audio_sha256"] for r in rows},
        "audio_seconds_by_request": {r["id"]: r["audio_seconds"] for r in rows},
        "ar_ms_by_request": {r["id"]: round(r["ar_ms_per_token"], 4) for r in rows},
    }


def main() -> int:
    board = json.loads(SRC.read_text())
    stats = {arm: arm_stats(entry) for arm, entry in board["scoreboard"].items()}
    hashes = {arm: s["audio_sha256"] for arm, s in stats.items()}

    equivalence = []
    arms = list(stats)
    for i, left in enumerate(arms):
        for right in arms[i + 1:]:
            common = sorted(set(hashes[left]) & set(hashes[right]))
            if not common:
                continue
            identical = [rid for rid in common if hashes[left][rid] == hashes[right][rid]]
            equivalence.append(
                {
                    "pair": f"{left}_vs_{right}",
                    "common_requests": len(common),
                    "identical": len(identical),
                    "different": len(common) - len(identical),
                    "identical_ids": identical,
                }
            )

    b3 = stats["smoke_b3"]
    b4 = stats["ab_d2_r1"]
    b3p = stats["ab_b3_r1"]
    d2p = stats["ab_d2p_r1"]
    corrected = {
        "aggregate_ar_ms_per_token": {
            "b3": b3["aggregate_ar_ms_per_token"],
            "b4": b4["aggregate_ar_ms_per_token"],
            "speedup": round(
                b3["aggregate_ar_ms_per_token"] / b4["aggregate_ar_ms_per_token"], 4
            ),
        },
        "semantic_only_ms_per_token": {
            "b3": b3["semantic_only_ms_per_token"],
            "b4": b4["semantic_only_ms_per_token"],
            "speedup": round(
                b3["semantic_only_ms_per_token"] / b4["semantic_only_ms_per_token"], 4
            ),
        },
        "rows1_only_vs_b3": {
            "b3": b3["aggregate_ar_ms_per_token"],
            "b3_rows1": b3p["aggregate_ar_ms_per_token"],
            "speedup": round(
                b3["aggregate_ar_ms_per_token"] / b3p["aggregate_ar_ms_per_token"], 4
            ),
            "audio_identical_requests": next(
                e["identical"] for e in equivalence
                if e["pair"] == "smoke_b3_vs_ab_b3_r1"
            ),
        },
        "fusion_only_vs_rows1": {
            "b3_rows1": b3p["aggregate_ar_ms_per_token"],
            "d2p": d2p["aggregate_ar_ms_per_token"],
            "speedup": round(
                b3p["aggregate_ar_ms_per_token"] / d2p["aggregate_ar_ms_per_token"], 4
            ),
        },
        "ar_plus_nar_rtf": {
            "b3": b3["ar_plus_nar_rtf"],
            "b4": b4["ar_plus_nar_rtf"],
            "improvement_fraction": round(
                1.0 - b4["ar_plus_nar_rtf"] / b3["ar_plus_nar_rtf"], 4
            ),
            "scope": "AR+NAR compute proxy; NOT Server E2E (VAE/serialize/transport excluded)",
        },
        "b4_vs_d2p_unmatched": {
            "b4_audio_seconds": b4["audio_seconds"],
            "b4_requests": b4["requests"],
            "d2p_audio_seconds": d2p["audio_seconds"],
            "d2p_requests": d2p["requests"],
            "warning": "different natural trajectories and audio duration; not a matched-workload pair",
        },
    }

    denominators = {
        "matched_ab_rows": sum(s["requests"] for s in stats.values()),
        "matched_ab_breakdown": {arm: s["requests"] for arm, s in stats.items()},
        "song_audit_arm_requests": 22,
        "note": "36 MATCHED_AB request-rows != 22 SONG-audit arm-requests; do not mix",
    }

    payload = {
        "schema": "rc807r2-pr42-errata/1",
        "source_receipt": str(SRC.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(),
        "arms": stats,
        "audio_equivalence": equivalence,
        "corrected_claims": corrected,
        "denominators": denominators,
        "uncorrected_claims": [
            "20.836->16.315 ms/token labelled 'Semantic Decode' (actual: aggregate AR)",
            "AR+NAR RTF labelled 'Server E2E' (actual: compute proxy)",
            "22/22 used as if it were the MATCHED_AB denominator (actual: SONG audit subset)",
            "B4-Graph vs D2-pure compared as matched workload (actual: different trajectories/durations)",
        ],
        "limitations": [
            "sealed surviving receipt; raw per-request directories lost with /data",
            "single-session, two-repeat-per-config; no multi-session variance",
            "no hardware counters; bandwidth figures are logical",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "PR42_PERFORMANCE_ERRATA.json").write_text(json.dumps(payload, indent=1) + "\n")

    md = ["# PR42 Performance Errata (RC807-R.2 ER-01)", ""]
    md.append("Source: `reports/rc74p2/MATCHED_AB_SCOREBOARD.json` "
              f"(sha256 `{payload['source_sha256'][:16]}…`)")
    md.append("")
    md.append("| Arm | Req | AR tokens | Aggregate AR ms/tok | Semantic-only ms/tok | AR+NAR RTF | Audio s |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for arm, s in stats.items():
        md.append(
            f"| {arm} | {s['requests']} | {s['ar_tokens']} | "
            f"{s['aggregate_ar_ms_per_token']} | {s['semantic_only_ms_per_token']} | "
            f"{s['ar_plus_nar_rtf']} | {s['audio_seconds']} |"
        )
    md += [
        "",
        "## Corrections",
        "",
        f"- 20.836 -> 16.315 ms/token is **aggregate AR** "
        f"({corrected['aggregate_ar_ms_per_token']['speedup']}x), not semantic decode. "
        f"Semantic-only is {b3['semantic_only_ms_per_token']} -> "
        f"{b4['semantic_only_ms_per_token']} "
        f"({corrected['semantic_only_ms_per_token']['speedup']}x).",
        "- AR+NAR RTF is a compute proxy; it **excludes VAE, serialization, transfer** and is "
        "not Server E2E.",
        f"- The MATCHED_AB table has {denominators['matched_ab_rows']} request-rows; "
        "22/22 belongs to the separate SONG audit and must not be used as this denominator.",
        "- B4-Graph vs D2-pure ran different natural trajectories/audio durations; the ratio is "
        "not strictly matched-workload.",
        "",
        "## Audio equivalence (SHA256 of audio files as receipted)",
        "",
        "| Pair | Common | Identical | Different |",
        "|---|---:|---:|---:|",
    ]
    for e in equivalence:
        md.append(
            f"| {e['pair']} | {e['common_requests']} | {e['identical']} | {e['different']} |"
        )
    (OUT / "PR42_PERFORMANCE_ERRATA.md").write_text("\n".join(md) + "\n")
    print(json.dumps({"denominators": denominators["matched_ab_rows"],
                      "arms": {k: v["requests"] for k, v in stats.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
