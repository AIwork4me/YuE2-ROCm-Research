#!/usr/bin/env python3
"""Summarize raw ablation records and VAE MIOpen runs into public JSON."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def metrics_from_record(rec: dict) -> dict:
    resp = rec.get("response") or {}
    t = resp.get("yue2_timing") or {}
    stage = resp.get("yue2_stage_seconds") or {}
    sem = t.get("semantic") or {}
    return {
        "server_inference_s": float(resp.get("inference_time_s") or 0.0),
        "client_wall_s": float(rec.get("client_wall_s") or 0.0),
        "abc_seconds": float((t.get("abc") or {}).get("seconds") or 0.0),
        "semantic_seconds": float(sem.get("seconds") or 0.0),
        "ar_total_seconds": float(t.get("total_seconds") or 0.0),
        "nar_seconds": float(stage.get("yue2_nar_seconds") or 0.0),
        "vae_seconds": float(stage.get("yue2_vae_seconds") or 0.0),
        "audio_duration_s": float((rec.get("audio") or {}).get("duration_s") or 0.0),
        "semantic_output_tokens": int(sem.get("output_tokens") or 0),
        "rtf_server": float(resp.get("inference_time_s") or 0.0) / max(float((rec.get("audio") or {}).get("duration_s") or 1e-9), 1e-9),
        "torch_peak_memory_mb": float(resp.get("peak_memory_mb") or 0.0),
        "peak_vram_sysfs_bytes": int(rec.get("peak_vram_sysfs_bytes") or 0),
    }


def describe(vals):
    v = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
    if not v:
        return {"n": 0}
    a = np.asarray(v)
    return {"n": len(a), "mean": round(float(a.mean()), 6), "median": round(float(np.median(a)), 6),
            "stdev": round(float(a.std(ddof=1)), 6) if len(a) > 1 else 0.0,
            "min": round(float(a.min()), 6), "max": round(float(a.max()), 6)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    raw = Path(args.raw_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    recs = load_jsonl(raw / "ablation_records.jsonl")
    by_label = defaultdict(list)
    for r in recs:
        if r.get("status") != "success":
            continue
        m = metrics_from_record(r)
        m.update({"request_id": r["request_id"], "variant": r.get("variant"), "label": r.get("label"),
                  "repeat": r.get("repeat"), "params": r.get("params"), "env_note": r.get("env_note")})
        by_label[r["label"]].append(m)
    labels = sorted(by_label)
    all_summary = {"schema": 1, "labels": {}}
    for label in labels:
        rows = by_label[label]
        keys = ["server_inference_s", "client_wall_s", "abc_seconds", "semantic_seconds",
                "ar_total_seconds", "nar_seconds", "vae_seconds", "audio_duration_s",
                "semantic_output_tokens", "rtf_server", "torch_peak_memory_mb"]
        all_summary["labels"][label] = {
            "n": len(rows),
            "metrics": {k: describe([r[k] for r in rows]) for k in keys},
            "runs": rows,
        }
    # paired comparisons by explicit label pairs
    pairs = [("int8_ref_ode2", "int8_fused_ode2", "int8_quant_kernel"),
             ("bf16_nojit_ode2", "bf16_jit_ode2", "bf16_jit_gemv")]
    all_summary["comparisons"] = {}
    for a, b, name in pairs:
        if a in all_summary["labels"] and b in all_summary["labels"]:
            comp = {}
            for k in ("server_inference_s", "client_wall_s", "ar_total_seconds",
                      "semantic_seconds", "nar_seconds", "vae_seconds", "rtf_server"):
                ma = all_summary["labels"][a]["metrics"][k]["mean"]
                mb = all_summary["labels"][b]["metrics"][k]["mean"]
                comp[f"{k}_mean_{a}"] = ma
                comp[f"{k}_mean_{b}"] = mb
                comp[f"{k}_ratio_{a}_over_{b}"] = round(ma / mb, 6) if mb else None
            all_summary["comparisons"][name] = comp
    (out / "ablation_summary.json").write_text(json.dumps(all_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    # separate concise ablation JSONs for citation
    for name, (a, b) in {"int8_quant_ablation": ("int8_ref_ode2", "int8_fused_ode2"),
                          "bf16_jit_gemv_ablation": ("bf16_nojit_ode2", "bf16_jit_ode2")}.items():
        if a in all_summary["labels"] and b in all_summary["labels"]:
            (out / f"{name}.json").write_text(json.dumps({
                "schema": 1,
                "label_a": a, "label_b": b,
                "comparison": all_summary["comparisons"].get(
                    "int8_quant_kernel" if "int8" in name else "bf16_jit_gemv", {}),
                "labels": {a: all_summary["labels"][a]["metrics"],
                           b: all_summary["labels"][b]["metrics"]},
                "runs": {a: all_summary["labels"][a]["runs"],
                         b: all_summary["labels"][b]["runs"]},
            }, indent=2, ensure_ascii=False), encoding="utf-8")
    # VAE MIOpen runs
    vae_dir = raw / "vae_ablation"
    runs = []
    if vae_dir.exists():
        for p in sorted(vae_dir.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            label = p.stem
            runs.append({
                "label": label,
                "frames": d["frames"],
                "cudnn_benchmark": d["cudnn_benchmark"],
                "miopen_find_mode": d["miopen_find_mode"],
                "first_call_seconds": d["first_call_seconds"],
                "steady_seconds": d["steady_seconds"],
                "audio_seconds": d["audio_seconds"],
                "output_sha256": d["output_sha256"],
                "output_rms": d["output_rms"],
            })
    if runs:
        by_label = {r["label"]: {k: v for k, v in r.items() if k != "label"} for r in runs}
        (out / "vae_miopen_summary.json").write_text(json.dumps({
            "schema": 1,
            "runs": runs,
            "by_label": by_label,
            "parity_note": "RMS is identical across configs; output hashes can differ due to convolution algorithm/rounding differences; compare saved waveform if bit-exactness is required."
        }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote ablations: labels={labels}, vae_runs={len(runs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
