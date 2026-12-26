#!/usr/bin/env python3
"""Compute generation/quality statistics from public Q tables."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

Q = Path(__file__).resolve().parents[1]


def read_jsonl(p: Path):
    if not p.is_file():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def read_csv(p: Path):
    if not p.is_file():
        return []
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def _finite(v):
    if v is None or v in ("", "None"):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def dist(vals):
    vals = sorted(x for x in (_finite(v) for v in vals) if x is not None)
    if not vals:
        return None
    import numpy as np
    return {"n": len(vals), "mean": sum(vals) / len(vals),
            "median": statistics.median(vals),
            "stdev": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "min": vals[0], "max": vals[-1],
            "p90": float(np.percentile(vals, 90)),
            "p95": float(np.percentile(vals, 95)),
            "iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Q)
    ap.add_argument("--out", type=Path, default=Q / "analysis" / "quality_summary.json")
    args = ap.parse_args()
    root = args.root
    gen = read_jsonl(root / "evidence/generation/runs.jsonl")
    failures = read_jsonl(root / "evidence/scoring/failures.jsonl")
    attempts = []
    # attempts are not public unless projected; count ledger via failures only
    asr = read_jsonl(root / "evidence/scoring/asr_repeats.jsonl")
    cand = read_csv(root / "evidence/scoring/candidate_scores.csv")
    mres = read_jsonl(root / "evidence/scoring/metric_results.jsonl")
    sel = {a: read_csv(root / "evidence/scoring" / f"selected_192_{a}.csv") for a in ("A", "B")}
    targets = {int(r["prompt_index"]): r["lang"]
               for r in json.loads((root / "protocol" / "targets_languages.json").read_text())}
    out = {"schema": "yue2-qual-quality-summary/1",
           "generation": {"planned": 768, "completed": len(gen),
                          "arm_A": sum(1 for r in gen if r["arm"] == "A"),
                          "arm_B": sum(1 for r in gen if r["arm"] == "B"),
                          "failures": len(failures),
                          "by_arm": {}, "by_arm_language": {},
                          "paired": {}},
           "scoring": {"asr_repeats": len(asr),
                       "candidate_rows": len(cand),
                       "metric_results": len(mres),
                       "selected_rows": {a: len(sel[a]) for a in ("A", "B")},
                       "standard": {}, "extended": {}},
           "anomalies": {}}
    for arm in ("A", "B"):
        rows = [r for r in gen if r["arm"] == arm]
        if not rows:
            continue
        def stopcount(phase, kind):
            return sum(1 for r in rows
                       if ((r.get("stop") or {}).get(phase) or {}).get("stop_reason") == kind)
        out["generation"]["by_arm"][arm] = {
            "n": len(rows),
            "audio_seconds": dist([(r.get("audio") or {}).get("frames", 0) / 48000.0 for r in rows]),
            "client_wall_s": dist([r.get("client_wall_s") for r in rows]),
            "server_inference_s": dist([r.get("server_inference_s") for r in rows]),
            "rtf_server": dist([(r["server_inference_s"] /
                                 ((r.get("audio") or {}).get("frames", 0) / 48000.0))
                                for r in rows if (r.get("audio") or {}).get("frames")]),
            "peak_vram_bytes": dist([r.get("peak_vram_bytes") for r in rows]),
            "peak_clamped": dist([(r.get("audio") or {}).get("peak_clamped") for r in rows]),
            "rms_clamped": dist([(r.get("audio") or {}).get("rms_clamped") for r in rows]),
            "silence_fraction": dist([(r.get("audio") or {}).get("silence_fraction_clamped") for r in rows]),
            "clip_fraction": dist([(r.get("audio") or {}).get("clip_fraction_clamped") for r in rows]),
            "attempts_used": dist([r.get("attempts_used") for r in rows]),
            "stop": {
                "abc_eos": stopcount("abc", "eos"), "abc_cap": stopcount("abc", "cap"),
                "semantic_eos": stopcount("semantic", "eos"),
                "semantic_cap": stopcount("semantic", "cap"),
                "early_eos_samples": sum(
                    1 for r in rows
                    if ((r.get("stop") or {}).get("semantic") or {}).get("stop_reason") == "eos"
                    and ((r.get("stop") or {}).get("semantic") or {}).get("content_tokens", 99999) < 9000),
                "short_under_10s": sum(1 for r in rows
                                       if (r.get("audio") or {}).get("frames", 96000) < 480000),
            },
            "retry_rows": sum(1 for r in rows if (r.get("attempts_used") or 1) > 1),
        }
        for lang in ("zh", "en"):
            sub = [r for r in rows if targets.get(int(r["prompt_index"])) == lang]
            if sub:
                out["generation"]["by_arm_language"][f"{arm}/{lang}"] = {
                    "n": len(sub),
                    "audio_seconds_mean": sum((r.get("audio") or {}).get("frames", 0) / 48000.0 for r in sub) / len(sub),
                    "rtf_server_mean": sum(r["server_inference_s"] /
                                           max((r.get("audio") or {}).get("frames", 1) / 48000.0, 1e-9)
                                           for r in sub) / len(sub),
                    "truncated_semantic": sum(1 for r in sub
                                              if ((r.get("stop") or {}).get("semantic") or {}).get("truncated")),
                    "abc_eos": sum(1 for r in sub
                                   if ((r.get("stop") or {}).get("abc") or {}).get("eos")),
                    "semantic_eos": sum(1 for r in sub
                                        if ((r.get("stop") or {}).get("semantic") or {}).get("eos")),
                }
        # paired comparisons over completed (prompt,candidate) with both arms
        by_pair = {}
        for r in rows:
            by_pair[(int(r["prompt_index"]), int(r["candidate_index"]))] = r
        for arm2 in ("A", "B"):
            other = [r for r in gen if r["arm"] == arm2]
            for r in other:
                by_pair.setdefault((int(r["prompt_index"]), int(r["candidate_index"])), {})
        paired = []
        for (i, j), r in by_pair.items():
            if not isinstance(r, dict):
                continue
            pass
    # paired A/B
    pairmap = {}
    for r in gen:
        key = (int(r["prompt_index"]), int(r["candidate_index"]))
        pairmap.setdefault(key, {})[r["arm"]] = r
    pairs = {k: v for k, v in pairmap.items() if set(v) == {"A", "B"}}
    if pairs:
        out["generation"]["paired"] = {
            "n_pairs": len(pairs),
            "time_ratio_A_over_B": dist([
                v["A"]["server_inference_s"] / v["B"]["server_inference_s"] for v in pairs.values()]),
            "audio_seconds_diff_B_minus_A": dist([
                ((v["B"].get("audio") or {}).get("frames", 0) - (v["A"].get("audio") or {}).get("frames", 0)) / 48000.0
                for v in pairs.values()]),
            "same_audio_bytes_pairs": sum(
                1 for v in pairs.values()
                if v["A"].get("flac_pcm24_sha256") == v["B"].get("flac_pcm24_sha256")),
            "same_stop_profile_pairs": sum(
                1 for v in pairs.values()
                if v["A"].get("stop") == v["B"].get("stop")),
            "peak_vram_ratio_A_over_B": dist([
                v["A"].get("peak_vram_bytes", 0) / max(v["B"].get("peak_vram_bytes", 1), 1)
                for v in pairs.values()]),
        }
    # scoring summaries
    for arm in ("A", "B"):
        sel_rows = sel[arm]
        if not sel_rows:
            continue
        by_lang = {}
        for lang in ("zh", "en"):
            rows = [r for r in sel_rows if targets.get(int(r["prompt_index"])) == lang]
            if rows:
                # use candidate table for edits/ref
                edits = ref = 0
                for r in rows:
                    c = next((x for x in cand if x["arm"] == arm
                              and int(x["prompt_index"]) == int(r["prompt_index"])
                              and int(x["candidate_index"]) == int(r["candidate_index"])), None)
                    if c and c["asr_edits"] not in ("", "None"):
                        edits += int(c["asr_edits"]); ref += int(c["asr_ref_phonemes"])
                by_lang[lang] = {
                    "n": len(rows),
                    "per_micro_pct": 100.0 * edits / ref if ref else None,
                    "edits": edits, "reference_phonemes": ref,
                    "songbench": dist([r["songbench"] for r in rows]),
                    "mulan": dist([r["mulan"] for r in rows]),
                    "allmusiccaps": dist([r["allmusiccaps"] for r in rows]),
                    "q3o": dist([r["q3o"] for r in rows]),
                }
        out["scoring"]["standard"][arm] = {"n_selected": len(sel_rows), "by_language": by_lang}
    # extended per language from metric results
    for lang in ("zh", "en"):
        for arm in ("A", "B"):
            for metric in ("PER", "SongBench", "MuQ-MuLan", "AllMusicCaps", "Q3O"):
                rows = [r for r in mres if r["arm"] == arm and r["metric"] == metric
                        and r.get("value") not in (None, "")
                        and targets.get(int(r["prompt_index"])) == lang]
                if not rows:
                    continue
                if metric == "PER":
                    ed = sum(int(r["numerator"]) for r in rows if r.get("numerator") is not None)
                    ref = sum(int(r["denominator"]) for r in rows if r.get("denominator"))
                    val = 100.0 * ed / ref if ref else None
                    out["scoring"]["extended"][f"{arm}/{lang}/{metric}"] = {
                        "n": len(rows), "value_pct": val, "edits": ed, "reference_phonemes": ref}
                else:
                    out["scoring"]["extended"][f"{arm}/{lang}/{metric}"] = {
                        "n": len(rows), "value": dist([r["value"] for r in rows])}
    # anomaly sample ids (public IDs only)
    out["anomalies"] = {
        "semantic_cap_ids": [f"{r['arm']}:{r['slot_id']}" for r in gen
                             if ((r.get("stop") or {}).get("semantic") or {}).get("truncated")],
        "short_under_10s_ids": [f"{r['arm']}:{r['slot_id']}" for r in gen
                                if (r.get("audio") or {}).get("frames", 96000) < 480000],
        "high_per_candidates": [
            {"arm": r["arm"], "slot_id": r["slot_id"],
             "per": float(r["per"])}
            for r in cand if r.get("per") not in ("", "None") and float(r["per"]) >= 0.5][:100],
        "silent_or_clipped": [f"{r['arm']}:{r['slot_id']}" for r in gen
                              if (r.get("audio") or {}).get("silence_fraction_clamped", 0) > 0.5
                              or (r.get("audio") or {}).get("clip_fraction_clamped", 0) > 0.01],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"out": str(args.out), "generation_n": len(gen),
                      "asr_n": len(asr), "selected": out["scoring"]["selected_rows"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
