#!/usr/bin/env python3
"""Compute absolute B-only generation and scoring efficiency evidence.

Generation timing is nested: client_wall_s is the outer wall; ABC, semantic,
NAR, VAE decode/write and HTTP/process overhead are not double-counted.
Scoring time is reported separately from local evaluator receipts/logs.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import os
Q = Path(__file__).resolve().parents[1]
D_DEFAULT = Q / os.environ.get("YUE2_CAMPAIGN_REL", "execution-v1.2/int8-only")


def read_jsonl(path: Path):
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def pctl(vals, q):
    if not vals:
        return None
    xs = sorted(float(v) for v in vals)
    if len(xs) == 1:
        return xs[0]
    # linear interpolation percentile (type 7)
    pos = (len(xs) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=D_DEFAULT)
    ap.add_argument("--state-root", type=Path, default=None)
    args = ap.parse_args()
    root = args.root.resolve()
    rows = read_jsonl(root / "generation_runs_B.jsonl")
    local_ids = set()
    if args.state_root:
        croot = Path(args.state_root) / "wsb" / "candidates" / "B"
        if croot.is_dir():
            for d in croot.iterdir():
                if d.is_dir() and not d.name.endswith(".partial") and (d / "result.json").is_file():
                    local_ids.add(d.name)
    # Use local valid records for measured timing when state supplied; otherwise
    # all public B records with timing.
    measured = [r for r in rows if (not local_ids or r.get("slot_id") in local_ids)]
    recs = []
    for r in measured:
        t = r.get("yue2_timing") or {}
        st = r.get("yue2_stage_seconds") or {}
        wall = r.get("client_wall_s")
        frames = (r.get("audio") or {}).get("frames")
        if not isinstance(wall, (int, float)) or not wall or not frames:
            continue
        audio_s = frames / 48000.0
        rec = {
            "slot_id": r.get("slot_id"),
            "client_wall_s": float(wall),
            "server_inference_s": r.get("server_inference_s"),
            "audio_seconds": audio_s,
            "rtf": float(wall) / audio_s,
            "realtime_multiplier": audio_s / float(wall),
            "abc_s": (t.get("abc") or {}).get("seconds"),
            "semantic_s": (t.get("semantic") or {}).get("seconds"),
            "transition_s": (t.get("semantic") or {}).get("transition_seconds"),
            "nar_s": st.get("yue2_nar_seconds"),
            "vae_decode_s": st.get("yue2_vae_decode_seconds", r.get("vae_decode_seconds")),
            "vae_write_s": st.get("yue2_vae_write_seconds", r.get("vae_write_seconds")),
            "peak_vram_bytes": r.get("peak_vram_bytes"),
            "attention": ((t.get("abc") or {}).get("attention")),
            "sampler": ((t.get("abc") or {}).get("sampler")),
            "execution_label": ((t.get("abc") or {}).get("execution")),
            "abc_output_tokens": ((t.get("abc") or {}).get("output_tokens")),
            "semantic_output_tokens": ((t.get("semantic") or {}).get("output_tokens")),
            "abc_tps": ((t.get("abc") or {}).get("output_tps")),
            "semantic_tps": ((t.get("semantic") or {}).get("output_tps")),
        }
        recs.append(rec)
    walls = [r["client_wall_s"] for r in recs]
    audio = [r["audio_seconds"] for r in recs]
    rtfs = [r["rtf"] for r in recs]
    vram = [r["peak_vram_bytes"] for r in recs if isinstance(r.get("peak_vram_bytes"), (int, float))]
    gen_summary = {
        "n": len(recs),
        "n_local_expected": len(local_ids) if local_ids else None,
        "sum_client_wall_s": sum(walls),
        "sum_audio_seconds": sum(audio),
        "overall_RTF_sum_wall_over_sum_audio": (sum(walls) / sum(audio)) if audio else None,
        "overall_realtime_multiplier": (sum(audio) / sum(walls)) if walls else None,
        "p50_client_wall_s": pctl(walls, 0.50),
        "p95_client_wall_s": pctl(walls, 0.95),
        "p50_RTF": pctl(rtfs, 0.50),
        "p95_RTF": pctl(rtfs, 0.95),
        "p50_audio_seconds": pctl(audio, 0.50),
        "p95_audio_seconds": pctl(audio, 0.95),
        "candidates_per_hour_generation_wall": (3600.0 * len(recs) / sum(walls)) if walls else None,
        "peak_vram_bytes_max": max(vram) if vram else None,
        "peak_vram_bytes_median": statistics.median(vram) if vram else None,
        "stage_means_s": {
            k: (sum(float(r[k]) for r in recs if isinstance(r.get(k), (int, float))) /
                max(1, sum(1 for r in recs if isinstance(r.get(k), (int, float)))))
            for k in ("abc_s", "semantic_s", "transition_s", "nar_s", "vae_decode_s", "vae_write_s")
        },
        "nesting_note": "ABC+semantic+NAR+VAE are inside client_wall_s; never sum stages with wall. "
                        "transition_seconds is included in semantic/prefill timing where applicable; "
                        "use client wall and audio for overall RTF.",
        "records": recs,
    }
    # Scoring timings from local evaluator receipts (if present).
    scoring = {}
    if args.state_root:
        sroot = Path(args.state_root) / "wsb" / "scores" / "B"
        if sroot.is_dir():
            by_metric = {}
            for m in ("per", "songbench", "mulan", "allmusiccaps", "q3o"):
                vals = []
                batches = set()
                for p in (sroot / "receipts").glob(f"*/{m}.json"):
                    try:
                        d = json.loads(p.read_text()).get("result") or {}
                        if m == "per" and isinstance(d.get("batch_seconds"), (int, float)):
                            batches.add(round(float(d["batch_seconds"]), 6))
                        elif isinstance(d.get("seconds"), (int, float)):
                            vals.append(float(d["seconds"]))
                        elif isinstance(d.get("batch_seconds"), (int, float)):
                            vals.append(float(d["batch_seconds"]))
                    except Exception:
                        pass
                qroot = sroot / "q3o_runs" / "B" if m == "q3o" else None
                if qroot and qroot.is_dir():
                    for p in (qroot / "receipts").glob("*/q3o.json"):
                        try:
                            d = json.loads(p.read_text()).get("result") or {}
                            if isinstance(d.get("seconds"), (int, float)):
                                vals.append(float(d["seconds"]))
                        except Exception:
                            pass
                if batches:
                    by_metric[m] = {"n_receipts_with_time": len(list((sroot / "receipts").glob(f"*/{m}.json"))),
                                    "batch_seconds_observed": sorted(batches),
                                    "sum_batch_s": sum(batches),
                                    "mean_per_candidate_s": sum(batches) / max(1, len(list((sroot / "receipts").glob(f"*/{m}.json"))))}
                else:
                    by_metric[m] = {"n_receipts_with_time": len(vals),
                                    "sum_s": sum(vals),
                                    "mean_s": (sum(vals) / len(vals) if vals else None)}
            scoring = {"by_metric": by_metric,
                       "note": "Provider seconds from local frozen-evaluator receipts; "
                               "PER batch_seconds counts one candidate batch, so means are "
                               "reported as observed, not multiplied into a promise."}
    out = {"schema": "yue2-qual-b-only-efficiency/1",
           "scope": "arm B only; local valid timing records when state supplied",
           "generation": gen_summary, "scoring_local_receipts": scoring,
           "non_claims": ["No A/B or historical speedup ratio is computed.",
                          "Fallback attention/sampler/NAR configuration is disclosed; "
                          "these absolute numbers are not a kernel-speedup attribution."]}
    (root / "EFFICIENCY_B.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    g = gen_summary
    md = ["# B-only Efficiency (measured generation records)", "",
          f"- n = {g['n']} (local expected {g['n_local_expected']})",
          f"- Sum client wall = {g['sum_client_wall_s']:.3f} s; sum audio = {g['sum_audio_seconds']:.3f} s",
          f"- Overall RTF = {g['overall_RTF_sum_wall_over_sum_audio']}; realtime multiplier = {g['overall_realtime_multiplier']}",
          f"- Client wall P50/P95 = {g['p50_client_wall_s']} / {g['p95_client_wall_s']} s",
          f"- Per-song RTF P50/P95 = {g['p50_RTF']} / {g['p95_RTF']}",
          f"- Peak VRAM max/median = {g['peak_vram_bytes_max']} / {g['peak_vram_bytes_median']} bytes",
          f"- Generation wall throughput = {g['candidates_per_hour_generation_wall']} candidates/hour",
          f"- Mean stages (all inside outer wall): `{json.dumps(g['stage_means_s'], sort_keys=True)}`",
          "", "Scoring timing is separate in `EFFICIENCY_B.json`; no overlap is summed into generation.",
          "No A/B speedup or historical-speedup extrapolation is claimed.", ""]
    (root / "EFFICIENCY_B.md").write_text("\n".join(md))
    print(json.dumps({"n": g["n"], "RTF": g["overall_RTF_sum_wall_over_sum_audio"],
                      "p50": g["p50_RTF"], "p95": g["p95_RTF"],
                      "scoring": scoring}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
