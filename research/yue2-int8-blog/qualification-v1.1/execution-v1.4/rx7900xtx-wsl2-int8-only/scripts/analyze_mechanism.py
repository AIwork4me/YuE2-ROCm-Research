#!/usr/bin/env python3
"""Analyze 93-slot A/R/B mechanism runs into public performance tables."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

Q = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path):
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def safe_rt(rt):
    if not isinstance(rt, dict):
        return {}
    d = rt.get("quant_dispatch") or {}
    return {
        "int8_enabled": rt.get("int8_enabled"),
        "quant_dispatch": {k: d.get(k) for k in
                           ("mode", "fused", "requested", "symbol",
                            "extension_name", "extension_version")} if d else None,
        "patched_modules": (rt.get("patch_info") or {}).get("patched_modules"),
        "extension_symbols": rt.get("extension_symbols"),
    }


def row_from_run(r: dict) -> dict:
    resp = r.get("response") or {}
    timing = r.get("yue2_timing") or {}
    stage = r.get("yue2_stage_seconds") or {}
    spec = r.get("spec") or {}
    audio = r.get("audio") or {}
    abc = timing.get("abc") or {}
    sem = timing.get("semantic") or {}
    client = float(r.get("client_wall_s") or 0)
    server = float(r.get("server_inference_s") or resp.get("inference_time_s") or 0)
    audio_s = float(stage.get("yue2_audio_seconds") or audio.get("duration_s") or 0)
    return {
        "schema": "yue2-qual-mechanism-public-run/1",
        "arm": r.get("arm"), "spec_id": r.get("spec_id"), "group": r.get("group"),
        "language": spec.get("language"), "seed": spec.get("seed"),
        "ode_steps": spec.get("ode_steps"), "abc_max_tokens": spec.get("abc_max_tokens"),
        "semantic_max_tokens": spec.get("semantic_max_tokens"),
        "vae_core_frames": spec.get("vae_core_frames"),
        "vae_halo_frames": spec.get("vae_halo_frames"),
        "attempts_used": r.get("attempts_used", 1),
        "started_utc": r.get("started_utc"), "finished_utc": r.get("finished_utc"),
        "client_wall_s": client, "server_inference_s": server,
        "client_minus_server_s": round(client - server, 6),
        "ar_total_seconds": timing.get("total_seconds"),
        "abc_seconds": abc.get("seconds"), "semantic_seconds": sem.get("seconds"),
        "transition_seconds": sem.get("transition_seconds"),
        "abc_output_tokens": abc.get("output_tokens"),
        "abc_content_tokens": abc.get("content_tokens"),
        "abc_truncated": abc.get("truncated"),
        "abc_tokens_per_second": (abc.get("output_tokens") / abc["seconds"]
                                  if abc.get("seconds") else None),
        "semantic_output_tokens": sem.get("output_tokens"),
        "semantic_content_tokens": sem.get("content_tokens"),
        "semantic_truncated": sem.get("truncated"),
        "semantic_tokens_per_second": (sem.get("output_tokens") / sem["seconds"]
                                       if sem.get("seconds") else None),
        "ar_ms_per_token": (1000.0 * timing.get("total_seconds") /
                            ((abc.get("output_tokens") or 0) + (sem.get("output_tokens") or 0))
                            if timing.get("total_seconds") and
                            ((abc.get("output_tokens") or 0) + (sem.get("output_tokens") or 0)) else None),
        "nar_seconds": stage.get("yue2_nar_seconds"),
        "nar_fast": resp.get("yue2_nar_fast"),
        "vae_seconds": stage.get("yue2_vae_seconds") or r.get("vae_seconds"),
        "vae_decode_seconds": (r.get("vae_decode_seconds")
                               or stage.get("yue2_vae_decode_seconds")
                               or resp.get("yue2_vae_decode_seconds")),
        "vae_write_seconds": (r.get("vae_write_seconds")
                              or stage.get("yue2_vae_write_seconds")
                              or resp.get("yue2_vae_write_seconds")),
        "audio_seconds": audio_s,
        "rtf_server": (server / audio_s) if audio_s else None,
        "rtf_client": (client / audio_s) if audio_s else None,
        "peak_memory_mb": r.get("peak_memory_mb") or resp.get("peak_memory_mb"),
        "peak_vram_bytes": None,  # pre-fix sampler selected wrong DRM card; use peak_memory_mb (torch) instead
        "audio_sha256": audio.get("sha256"),
        "audio_peak": audio.get("peak"), "audio_rms": audio.get("rms"),
        "audio_clip_fraction": audio.get("clip_fraction"),
        "audio_silence_fraction": audio.get("silence_fraction"),
        "identity_digest": r.get("identity_digest"),
        "runtime_identity": safe_rt(r.get("runtime_identity")),
    }


def med(vals):
    vals = [float(v) for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def mean(vals):
    vals = [float(v) for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def dist(vals):
    vals = sorted(float(v) for v in vals if v is not None)
    if not vals:
        return None
    n = len(vals)
    import numpy as np
    return {
        "n": n, "mean": sum(vals) / n, "median": statistics.median(vals),
        "stdev": statistics.stdev(vals) if n > 1 else 0.0,
        "min": vals[0], "max": vals[-1],
        "p90": float(np.percentile(vals, 90)), "p95": float(np.percentile(vals, 95)),
        "iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, default=Q / "evidence" / "performance")
    args = ap.parse_args()
    runs = load_jsonl(args.state_root / "ledger" / "runs.jsonl")
    attempts = load_jsonl(args.state_root / "ledger" / "attempts.jsonl")
    warmups = load_jsonl(args.state_root / "ledger" / "warmups.jsonl")
    rows = [row_from_run(r) for r in runs if r.get("status") == "success"]
    args.out_root.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: (r["spec_id"] or "", r["arm"] or ""))
    with (args.out_root / "mechanism_runs.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    metrics = ["server_inference_s", "client_wall_s", "ar_total_seconds", "abc_seconds",
               "semantic_seconds", "transition_seconds", "nar_seconds", "vae_seconds",
               "vae_decode_seconds", "vae_write_seconds", "ar_ms_per_token",
               "semantic_tokens_per_second", "audio_seconds", "rtf_server", "rtf_client",
               "peak_memory_mb", "peak_vram_bytes"]
    groups = {}
    for group in sorted({r["group"] for r in rows}):
        groups[group] = {}
        for arm in ("A", "R", "B"):
            subset = [r for r in rows if r["group"] == group and r["arm"] == arm]
            if not subset:
                continue
            groups[group][arm] = {
                "n": len(subset),
                "metrics": {m: dist([r[m] for r in subset]) for m in metrics},
                "rtf_gt1_count": sum(1 for r in subset if r["rtf_server"] and r["rtf_server"] > 1),
                "stop_counts": {
                    "abc_eos": sum(1 for r in subset if not r["abc_truncated"]),
                    "abc_cap": sum(1 for r in subset if r["abc_truncated"]),
                    "semantic_eos": sum(1 for r in subset if not r["semantic_truncated"]),
                    "semantic_cap": sum(1 for r in subset if r["semantic_truncated"]),
                },
                "audio_seconds_sum": sum(r["audio_seconds"] or 0 for r in subset),
                "server_seconds_sum": sum(r["server_inference_s"] or 0 for r in subset),
                "client_wall_seconds_sum": sum(r["client_wall_s"] or 0 for r in subset),
                "attempts_used": dist([r.get("attempts_used") for r in subset]),
                "retry_count": sum(max(0, int(r.get("attempts_used") or 1) - 1) for r in subset),
            }
            groups[group][arm]["rtf_sum"] = (
                groups[group][arm]["server_seconds_sum"] / groups[group][arm]["audio_seconds_sum"]
                if groups[group][arm]["audio_seconds_sum"] else None)
            groups[group][arm]["client_rtf_sum"] = (
                groups[group][arm]["client_wall_seconds_sum"] / groups[group][arm]["audio_seconds_sum"]
                if groups[group][arm]["audio_seconds_sum"] else None)
        if all(a in groups[group] for a in ("A", "R", "B")):
            comb = {}
            for a, b in (("A", "R"), ("R", "B"), ("A", "B")):
                base = groups[group][a]["metrics"]["server_inference_s"]["median"]
                cand = groups[group][b]["metrics"]["server_inference_s"]["median"]
                ratio = base / cand if base and cand else None
                # per-spec paired ratio
                by_spec = {}
                for r in rows:
                    if r["group"] == group and r["arm"] in (a, b):
                        by_spec.setdefault(r["spec_id"], {})[r["arm"]] = r
                def _ratio(v):
                    x = v[a].get("server_inference_s"); y = v[b].get("server_inference_s")
                    return (x / y) if x and y else None
                paired = [_ratio(v) for v in by_spec.values()
                          if a in v and b in v and _ratio(v) is not None]
                # equal-audio-duration subset: exact same measured audio length
                eq_exact = [_ratio(v) for v in by_spec.values()
                            if a in v and b in v and _ratio(v) is not None
                            and abs(v[a].get("audio_seconds", 0) - v[b].get("audio_seconds", 0)) < 1e-6]
                eq_1pct = [_ratio(v) for v in by_spec.values()
                           if a in v and b in v and _ratio(v) is not None
                           and v[a].get("audio_seconds") and v[b].get("audio_seconds")
                           and abs(v[a]["audio_seconds"] - v[b]["audio_seconds"]) /
                               max(v[a]["audio_seconds"], v[b]["audio_seconds"]) <= 0.01]
                comb[f"{a}_over_{b}"] = {
                    "median_ratio": ratio,
                    "time_reduction_pct": 100 * (1 - 1 / ratio) if ratio else None,
                    "paired_ratio_median": med(paired),
                    "mean_of_arm_means_ratio": (
                        groups[group][a]["metrics"]["server_inference_s"]["mean"] /
                        groups[group][b]["metrics"]["server_inference_s"]["mean"]
                        if groups[group][b]["metrics"]["server_inference_s"]["mean"] else None),
                    "n_pairs": len(paired),
                    "equal_audio_exact_pairs": len(eq_exact),
                    "equal_audio_exact_ratio_median": med(eq_exact),
                    "equal_audio_within_1pct_pairs": len(eq_1pct),
                    "equal_audio_within_1pct_ratio_median": med(eq_1pct),
                }
            groups[group]["comparisons"] = comb
    # overall paired comparisons across all completed specs
    by_spec = {}
    for r in rows:
        by_spec.setdefault(r["spec_id"], {})[r["arm"]] = r
    overall_pairs = {}
    for a, b in (("A", "R"), ("R", "B"), ("A", "B")):
        for metric in ("server_inference_s", "client_wall_s", "ar_total_seconds",
                       "nar_seconds", "vae_decode_seconds"):
            ratios = [v[a][metric] / v[b][metric] for v in by_spec.values()
                      if a in v and b in v and v[a][metric] and v[b][metric]]
            if ratios:
                overall_pairs.setdefault(f"{a}_over_{b}", {})[metric] = {
                    "n": len(ratios), "paired_ratio_median": med(ratios),
                    "ratio_of_group_medians": (
                        med([v[a][metric] for v in by_spec.values() if a in v]) /
                        med([v[b][metric] for v in by_spec.values() if b in v])
                        if med([v[b][metric] for v in by_spec.values() if b in v]) else None),
                }
    # stop distribution across all rows
    stop_all = {}
    for arm in ("A", "R", "B"):
        sub = [r for r in rows if r["arm"] == arm]
        stop_all[arm] = {
            "n": len(sub),
            "abc_eos": sum(1 for r in sub if not r["abc_truncated"]),
            "abc_cap": sum(1 for r in sub if r["abc_truncated"]),
            "semantic_eos": sum(1 for r in sub if not r["semantic_truncated"]),
            "semantic_cap": sum(1 for r in sub if r["semantic_truncated"]),
            "rtf_gt1": sum(1 for r in sub if r["rtf_server"] and r["rtf_server"] > 1),
            "rtf_denominator": len([r for r in sub if r["rtf_server"] is not None]),
        }
    summary = {
        "schema": "yue2-qual-mechanism-summary/1",
        "planned_formal_slots": 93,
        "completed_formal_slots": len(rows),
        "failed_slots": len([r for r in runs if r.get("status") == "failed"]),
        "attempt_records": len(attempts),
        "warmup_records": len(warmups),
        "arms_completed": {a: sum(1 for r in rows if r["arm"] == a) for a in ("A", "R", "B")},
        "groups": groups,
        "overall_paired": overall_pairs,
        "stop_distribution": stop_all,
        "repeat_variation_note": "main/aux repetitions share one seed/prompt and are run-to-run repeats, not independent lyrics",
    }
    (args.out_root / "mechanism_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    # paired csv one row per spec
    metrics_csv = ["server_inference_s", "client_wall_s", "ar_total_seconds",
                   "nar_seconds", "vae_decode_seconds", "ar_ms_per_token", "rtf_server"]
    with (args.out_root / "mechanism_pairs.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["spec_id", "group", "language", "seed"] +
                   [f"{arm}_{m}" for arm in ("A", "R", "B") for m in metrics_csv] +
                   ["ratio_A_over_R", "ratio_R_over_B", "ratio_A_over_B"])
        for sid in sorted(by_spec):
            arms = by_spec[sid]
            first = next(iter(arms.values()))
            row = [sid, first["group"], first["language"], first["seed"]]
            for arm in ("A", "R", "B"):
                for m in metrics_csv:
                    row.append((arms.get(arm) or {}).get(m))
            def ratio(a, b):
                x = (arms.get(a) or {}).get("server_inference_s")
                y = (arms.get(b) or {}).get("server_inference_s")
                return x / y if x and y else None
            row += [ratio("A", "R"), ratio("R", "B"), ratio("A", "B")]
            w.writerow(row)
    print(json.dumps({"rows": len(rows), "groups": list(groups),
                      "summary": str(args.out_root / "mechanism_summary.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
