#!/usr/bin/env python3
"""Recompute public numeric evidence and paired statistics from raw formal logs.

Inputs are the server-side raw JSONL records on persistent NFS; the output is a
small, safe numeric projection (no prompt text or transcript) that can be
committed and independently re-analysed on CPU.
"""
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
    if not path.exists():
        return rows
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except Exception as exc:
            raise ValueError(f"{path}:{i}: {exc}") from exc
    return rows


def safe_float(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def project_record(rec: dict, protocol: dict) -> dict:
    spec = rec.get("spec", {})
    resp = rec.get("response") or {}
    audio = rec.get("audio") or {}
    timing = resp.get("yue2_timing") or {}
    abc = timing.get("abc") or {}
    sem = timing.get("semantic") or {}
    stage = resp.get("yue2_stage_seconds") or {}
    prompt_meta = protocol["prompt_files"].get(spec.get("prompt_id"), {})
    sem_tokens = sem.get("output_tokens")
    sem_truncated = bool(sem.get("truncated"))
    sem_max = spec.get("semantic_max_tokens")
    early_eos = (not sem_truncated) and (sem_tokens is not None) and (sem_max is not None) and (int(sem_tokens) < int(sem_max))
    server_s = safe_float(resp.get("inference_time_s")) or 0.0
    client_s = safe_float(rec.get("client_wall_s")) or 0.0
    duration_s = safe_float(audio.get("duration_s")) or 0.0
    ar_total = safe_float(timing.get("total_seconds"))
    sem_s = safe_float(sem.get("seconds"))
    nar_s = safe_float(stage.get("yue2_nar_seconds"))
    vae_s = safe_float(stage.get("yue2_vae_seconds"))
    row = {
        "formal_index": int(spec.get("formal_index", rec.get("formal_index", 0))),
        "formal_request_id": rec.get("request_id"),
        "variant": rec.get("variant"),
        "spec_id": spec.get("spec_id"),
        "group": spec.get("group"),
        "language": spec.get("language"),
        "seed": spec.get("seed"),
        "ode_steps": spec.get("ode_steps"),
        "semantic_max_tokens": sem_max,
        "abc_max_tokens": spec.get("abc_max_tokens"),
        "vae_core_frames": spec.get("vae_core_frames"),
        "vae_halo_frames": spec.get("vae_halo_frames"),
        "cot": spec.get("cot"),
        "prompt_id": spec.get("prompt_id"),
        "prompt_sha256": prompt_meta.get("sha256"),
        "status": rec.get("status"),
        "attempts_used": int(rec.get("attempts_used", 1)),
        "started_utc": rec.get("started_utc"),
        "client_wall_s": round(client_s, 6),
        "server_inference_s": round(server_s, 6),
        "abc_seconds": round(safe_float(abc.get("seconds")) or 0.0, 6),
        "semantic_seconds": round(sem_s or 0.0, 6),
        "ar_total_seconds": round(ar_total or 0.0, 6),
        "nar_seconds": round(nar_s or 0.0, 6),
        "vae_seconds": round(vae_s or 0.0, 6),
        "audio_stage_seconds": round(safe_float(stage.get("yue2_audio_seconds")) or 0.0, 6),
        "audio_duration_s": round(duration_s, 6),
        "audio_sample_rate": audio.get("sample_rate"),
        "audio_channels": audio.get("channels"),
        "audio_bytes": audio.get("bytes"),
        "audio_sha256": audio.get("sha256"),
        "audio_rms": audio.get("rms"),
        "audio_peak": audio.get("peak"),
        "clip_fraction": audio.get("clip_fraction"),
        "silence_fraction": audio.get("silence_fraction"),
        "abc_output_tokens": abc.get("output_tokens"),
        "abc_truncated": bool(abc.get("truncated")),
        "semantic_output_tokens": sem_tokens,
        "semantic_content_tokens": sem.get("content_tokens"),
        "semantic_truncated": sem_truncated,
        "early_eos": bool(early_eos),
        "nar_fast": resp.get("yue2_nar_fast"),
        "execution": sem.get("execution"),
        "attention": sem.get("attention"),
        "sampler": sem.get("sampler"),
        "torch_peak_memory_mb": safe_float(resp.get("peak_memory_mb")),
        "peak_vram_sysfs_bytes": int(rec.get("peak_vram_sysfs_bytes") or 0),
        "rtf_server": round(server_s / duration_s, 6) if duration_s > 0 else None,
        "rtf_client": round(client_s / duration_s, 6) if duration_s > 0 else None,
        "semantic_ms_per_token": round((sem_s or 0.0) * 1000.0 / float(sem_tokens), 6) if sem_tokens else None,
        "ar_ms_per_token": round((ar_total or 0.0) * 1000.0 / float(sem_tokens), 6) if sem_tokens else None,
        "client_minus_server_s": round(client_s - server_s, 6),
    }
    return row


def describe(values: list[float]) -> dict:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return {"n": 0}
    a = np.asarray(vals, dtype=float)
    return {
        "n": int(len(a)),
        "mean": round(float(a.mean()), 6),
        "median": round(float(np.median(a)), 6),
        "stdev": round(float(a.std(ddof=1)), 6) if len(a) > 1 else 0.0,
        "min": round(float(a.min()), 6),
        "max": round(float(a.max()), 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for variant in ("bf16", "int8"):
        for rec in load_jsonl(raw_dir / f"formal_records_{variant}.jsonl"):
            if rec.get("status") != "success" or not rec.get("formal_record"):
                continue
            all_rows.append(project_record(rec, protocol))
    all_rows.sort(key=lambda r: (r["formal_index"], r["variant"]))
    with (out_dir / "formal_requests_public.jsonl").open("w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    # CSV
    if all_rows:
        fields = list(all_rows[0].keys())
        with (out_dir / "formal_requests_public.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(all_rows)

    by_variant = defaultdict(list)
    for row in all_rows:
        by_variant[row["variant"]].append(row)

    metrics = {
        "client_wall_s": "client_wall_s",
        "server_inference_s": "server_inference_s",
        "abc_seconds": "abc_seconds",
        "semantic_seconds": "semantic_seconds",
        "ar_total_seconds": "ar_total_seconds",
        "nar_seconds": "nar_seconds",
        "vae_seconds": "vae_seconds",
        "audio_duration_s": "audio_duration_s",
        "semantic_output_tokens": "semantic_output_tokens",
        "rtf_server": "rtf_server",
        "rtf_client": "rtf_client",
        "semantic_ms_per_token": "semantic_ms_per_token",
        "ar_ms_per_token": "ar_ms_per_token",
        "torch_peak_memory_mb": "torch_peak_memory_mb",
        "peak_vram_sysfs_gib": "peak_vram_sysfs_gib",
    }

    def val(row, key):
        if key == "peak_vram_sysfs_gib":
            return row["peak_vram_sysfs_bytes"] / (1024 ** 3)
        return row.get(key)

    summary = {"schema": 1, "protocol_id": protocol["protocol_id"],
               "formal_success_count": len(all_rows),
               "variants": {}, "groups": {}, "paired": {}, "full_40s": {}, "eos": {}}
    for variant, rows in by_variant.items():
        summary["variants"][variant] = {
            "n": len(rows),
            "metrics": {name: describe([val(r, key) for r in rows])
                        for name, key in metrics.items()},
            "early_eos_count": sum(1 for r in rows if r["early_eos"]),
            "early_eos_rate": round(sum(1 for r in rows if r["early_eos"]) / max(len(rows), 1), 4),
            "semantic_truncated_count": sum(1 for r in rows if r["semantic_truncated"]),
        }

    groups = sorted({r["group"] for r in all_rows})
    for g in groups:
        summary["groups"][g] = {}
        for variant in ("bf16", "int8"):
            rows = [r for r in by_variant.get(variant, []) if r["group"] == g]
            summary["groups"][g][variant] = {
                "n": len(rows),
                "metrics": {name: describe([val(r, key) for r in rows])
                            for name, key in metrics.items()},
                "early_eos_count": sum(1 for r in rows if r["early_eos"]),
            }

    # paired by spec_id (same prompt/seed/params)
    pairs = defaultdict(dict)
    for row in all_rows:
        pairs[row["spec_id"]][row["variant"]] = row
    paired_rows = []
    pair_metrics = ["server_inference_s", "client_wall_s", "abc_seconds", "semantic_seconds",
                    "ar_total_seconds", "nar_seconds", "vae_seconds", "audio_duration_s",
                    "semantic_output_tokens", "rtf_server", "rtf_client",
                    "semantic_ms_per_token", "ar_ms_per_token", "torch_peak_memory_mb"]
    for spec_id, pair in sorted(pairs.items()):
        if "bf16" not in pair or "int8" not in pair:
            continue
        b, i = pair["bf16"], pair["int8"]
        out = {"spec_id": spec_id, "group": b["group"], "language": b["language"],
               "ode_steps": b["ode_steps"], "semantic_max_tokens": b["semantic_max_tokens"]}
        for m in pair_metrics:
            bv, iv = b.get(m), i.get(m)
            out[f"bf16_{m}"] = bv
            out[f"int8_{m}"] = iv
            if bv is not None and iv not in (None, 0):
                out[f"ratio_bf16_over_int8_{m}"] = round(float(bv) / float(iv), 6)
                out[f"speedup_int8_{m}"] = round(float(bv) / float(iv), 6)
            if bv is not None and iv is not None:
                out[f"delta_int8_minus_bf16_{m}"] = round(float(iv) - float(bv), 6)
        paired_rows.append(out)
    if paired_rows:
        with (out_dir / "pairwise_comparison.csv").open("w", encoding="utf-8", newline="") as f:
            fields = []
            for row in paired_rows:
                for k in row:
                    if k not in fields:
                        fields.append(k)
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(paired_rows)
        summary["paired"] = {
            "n_pairs": len(paired_rows),
            "metrics": {},
        }
        for m in pair_metrics:
            ratios = [r.get(f"ratio_bf16_over_int8_{m}") for r in paired_rows]
            deltas = [r.get(f"delta_int8_minus_bf16_{m}") for r in paired_rows]
            summary["paired"]["metrics"][m] = {
                "ratio_bf16_over_int8": describe([x for x in ratios if x is not None]),
                "delta_int8_minus_bf16": describe([x for x in deltas if x is not None]),
            }
    # full 40.96s nominal subset (entire semantic budget reached)
    full_rows = [r for r in all_rows if r["semantic_output_tokens"] == 1024
                 and abs(r["audio_duration_s"] - 40.958667) < 0.05]
    summary["full_40s"]["n"] = len(full_rows)
    summary["full_40s"]["variants"] = {}
    for variant in ("bf16", "int8"):
        rows = [r for r in full_rows if r["variant"] == variant]
        summary["full_40s"]["variants"][variant] = {
            "n": len(rows),
            "metrics": {name: describe([val(r, key) for r in rows])
                        for name, key in metrics.items()},
        }
    # 40.96 s full-budget rows by group and paired ratios
    summary["full_40s"]["groups"] = {}
    for g in groups:
        summary["full_40s"]["groups"][g] = {}
        for variant in ("bf16", "int8"):
            rows = [r for r in full_rows if r["variant"] == variant and r["group"] == g]
            summary["full_40s"]["groups"][g][variant] = {
                "n": len(rows),
                "metrics": {name: describe([val(r, key) for r in rows])
                            for name, key in metrics.items()},
            }
    # combined short ODE2/ODE32 full-40.96s stats
    summary["full_40s"]["short_ode2"] = {}
    summary["full_40s"]["short_ode32"] = {}
    for ode_key, groups_sel in (("short_ode2", {"short_ode2_en", "short_ode2_zh"}),
                                ("short_ode32", {"short_ode32_en", "short_ode32_zh"})):
        for variant in ("bf16", "int8"):
            rows = [r for r in full_rows if r["variant"] == variant and r["group"] in groups_sel]
            summary["full_40s"][ode_key][variant] = {
                "n": len(rows),
                "metrics": {name: describe([val(r, key) for r in rows])
                            for name, key in metrics.items()},
            }
        ratio = {}
        for name in metrics:
            b = summary["full_40s"][ode_key].get("bf16", {}).get("metrics", {}).get(name, {}).get("mean")
            i = summary["full_40s"][ode_key].get("int8", {}).get("metrics", {}).get(name, {}).get("mean")
            if b is not None and i not in (None, 0):
                ratio[name] = round(float(b) / float(i), 6)
        summary["full_40s"][ode_key]["ratio_bf16_mean_over_int8_mean"] = ratio
    # paired ratios restricted to full 40.96 s pairs (both variants reach 1024 tokens)
    full_by_spec = defaultdict(dict)
    for r in full_rows:
        full_by_spec[r["spec_id"]][r["variant"]] = r
    full_pairs = []
    for sid, pair in sorted(full_by_spec.items()):
        if "bf16" in pair and "int8" in pair:
            out = {"spec_id": sid, "group": pair["bf16"]["group"]}
            for m in pair_metrics:
                bv, iv = pair["bf16"].get(m), pair["int8"].get(m)
                if bv is not None and iv not in (None, 0):
                    out[f"ratio_bf16_over_int8_{m}"] = round(float(bv) / float(iv), 6)
                if bv is not None and iv is not None:
                    out[f"delta_int8_minus_bf16_{m}"] = round(float(iv) - float(bv), 6)
            full_pairs.append(out)
    summary["full_40s"]["paired"] = {
        "n_pairs": len(full_pairs),
        "metrics": {
            m: {"ratio_bf16_over_int8": describe([p.get(f"ratio_bf16_over_int8_{m}") for p in full_pairs]),
                "delta_int8_minus_bf16": describe([p.get(f"delta_int8_minus_bf16_{m}") for p in full_pairs])}
            for m in pair_metrics
        },
    }
    summary["eos"] = {
        "total_success": len(all_rows),
        "early_eos_total": sum(1 for r in all_rows if r["early_eos"]),
        "by_variant": {v: {"n": len(rows), "early_eos": sum(1 for r in rows if r["early_eos"])}
                       for v, rows in by_variant.items()},
        "by_group": {g: {v: {"n": sum(1 for r in by_variant.get(v, []) if r["group"] == g),
                             "early_eos": sum(1 for r in by_variant.get(v, []) if r["group"] == g and r["early_eos"])}
                          for v in ("bf16", "int8")} for g in groups},
    }
    (out_dir / "performance_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(all_rows)} public formal rows, {len(paired_rows)} paired rows to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
