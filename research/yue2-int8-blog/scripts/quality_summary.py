#!/usr/bin/env python3
"""Combine formal performance, objective audio diagnostics, and ASR metrics."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def stats(values):
    v = [float(x) for x in values if x is not None and isinstance(x, (int, float)) and math.isfinite(float(x))]
    if not v:
        return {"n": 0}
    a = np.asarray(v)
    return {"n": len(a), "mean": round(float(a.mean()), 6), "median": round(float(np.median(a)), 6),
            "stdev": round(float(a.std(ddof=1)), 6) if len(a) > 1 else 0.0,
            "min": round(float(a.min()), 6), "max": round(float(a.max()), 6)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--formal-jsonl", required=True)
    ap.add_argument("--audio-jsonl", required=True)
    ap.add_argument("--asr-jsonl", default="")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args()
    formal = {r["formal_request_id"]: r for r in load_jsonl(Path(args.formal_jsonl))}
    audio = {r["formal_request_id"]: r for r in load_jsonl(Path(args.audio_jsonl))}
    asr = {r["formal_request_id"]: r for r in load_jsonl(Path(args.asr_jsonl))} if args.asr_jsonl and Path(args.asr_jsonl).exists() else {}
    rows = []
    audio_keys = ["rms", "peak", "rms_db", "crest_db", "clip_fraction", "silence_fraction",
                  "stereo_correlation", "spectral_centroid_hz", "spectral_bandwidth_hz",
                  "spectral_rolloff85_hz", "spectral_flatness", "zero_crossing_rate",
                  "onset_density_per_s", "chroma_entropy", "dynamic_range_db",
                  "low_energy_ratio", "mid_energy_ratio", "high_energy_ratio"]
    for rid in sorted(formal):
        f = formal[rid]
        a = audio.get(rid, {})
        r = asr.get(rid, {})
        row = {k: f.get(k) for k in (
            "formal_index", "formal_request_id", "variant", "spec_id", "group", "language",
            "ode_steps", "semantic_max_tokens", "semantic_output_tokens", "semantic_truncated",
            "early_eos", "audio_duration_s", "server_inference_s", "ar_total_seconds",
            "nar_seconds", "vae_seconds", "rtf_server", "torch_peak_memory_mb",
            "peak_vram_sysfs_bytes")}
        for k in audio_keys:
            row[k] = a.get(k)
        row.update({
            "asr_model": r.get("asr_model"),
            "asr_error_rate": r.get("error_rate"),
            "lyric_coverage": r.get("coverage"),
            "token_recall": r.get("token_recall"),
            "token_precision": r.get("token_precision"),
            "asr_units": r.get("asr_units"),
            "ref_units": r.get("ref_units"),
            "private_transcript_sha256": r.get("private_transcript_sha256"),
        })
        rows.append(row)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fields = list(rows[0].keys())
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader(); w.writerows(rows)
    summary = {"schema": 1, "n_requests": len(rows), "variants": {}, "groups": {},
               "paired": {}, "audit_flags": {}}
    for variant in ("bf16", "int8"):
        vr = [r for r in rows if r["variant"] == variant]
        summary["variants"][variant] = {
            "n": len(vr),
            "objective": {k: stats([r.get(k) for r in vr]) for k in audio_keys},
            "asr": {k: stats([r.get(k) for r in vr])
                    for k in ("asr_error_rate", "lyric_coverage", "token_recall", "token_precision")},
            "early_eos": sum(1 for r in vr if r.get("early_eos")),
        }
    for g in sorted({r["group"] for r in rows}):
        summary["groups"][g] = {}
        for variant in ("bf16", "int8"):
            vr = [r for r in rows if r["group"] == g and r["variant"] == variant]
            summary["groups"][g][variant] = {
                "n": len(vr),
                "objective": {k: stats([r.get(k) for r in vr]) for k in audio_keys},
                "asr": {k: stats([r.get(k) for r in vr])
                        for k in ("asr_error_rate", "lyric_coverage", "token_recall", "token_precision")},
                "early_eos": sum(1 for r in vr if r.get("early_eos")),
            }
    # flags
    flags = defaultdict(list)
    for r in rows:
        if r.get("clip_fraction") is not None and r["clip_fraction"] > 0.001:
            flags["clip_fraction_gt_0.1pct"].append(r["formal_request_id"])
        if r.get("silence_fraction") is not None and r["silence_fraction"] > 0.5:
            flags["silence_fraction_gt_50pct"].append(r["formal_request_id"])
        if r.get("early_eos"):
            flags["early_eos"].append(r["formal_request_id"])
        if r.get("asr_error_rate") is not None and r["asr_error_rate"] > 0.8:
            flags["asr_error_rate_gt_0.8"].append(r["formal_request_id"])
    summary["audit_flags"] = {k: {"count": len(v), "request_ids": v} for k, v in flags.items()}
    # paired BF16 vs INT8 deltas for objective/ASR metrics
    by_spec = defaultdict(dict)
    for r in rows:
        by_spec[r["spec_id"]][r["variant"]] = r
    paired_metrics = ["rms", "peak", "clip_fraction", "silence_fraction",
                      "spectral_centroid_hz", "spectral_flatness", "onset_density_per_s",
                      "chroma_entropy", "dynamic_range_db", "asr_error_rate",
                      "lyric_coverage", "token_recall", "token_precision"]
    summary["paired"] = {"n_pairs": 0, "metrics": {}}
    for m in paired_metrics:
        deltas = []
        ratios = []
        for sid, pair in sorted(by_spec.items()):
            if "bf16" not in pair or "int8" not in pair:
                continue
            b, i = pair["bf16"].get(m), pair["int8"].get(m)
            if b is None or i is None:
                continue
            deltas.append(float(i) - float(b))
            if abs(float(b)) > 1e-12:
                ratios.append(float(i) / float(b))
        summary["paired"]["metrics"][m] = {
            "delta_int8_minus_bf16": stats(deltas),
            "ratio_int8_over_bf16": stats(ratios),
        }
    summary["paired"]["n_pairs"] = sum(1 for pair in by_spec.values() if "bf16" in pair and "int8" in pair)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(rows)} quality rows and {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
