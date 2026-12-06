#!/usr/bin/env python3
"""Merge RC7.4-Y pilot metric receipts, apply the official selection and
produce the five-metric scoreboard / verdict.

S0 (B3 reconstructed) and S3 (B4-Safe) audio is byte-identical for all eight
matched pairs (verified hashes). The evaluator is deterministic within-host
for identical audio and identical candidate sets (cross-process smoke check);
therefore the S3 per-candidate metric values are mirrored to S0 and flagged as
`audio_identity_mapped`, never silently presented as an independent run.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

OFFICIAL = {
    "SongBench": 6.7316, "Q3O": 4.6819, "MuLan": 0.5068,
    "AllMusicCaps": 0.4054, "PER": 0.0844,
}
DIMS = ("Melody", "Arrangement", "Musicality", "Vocal", "Instrumental", "Mixing", "Structure")


def load(path):
    if not Path(path).is_file():
        return {}
    return {r["id"]: r for r in map(json.loads, Path(path).read_text().splitlines())}


def per_key(per):
    best = min(per["asr_repeats"], key=lambda r: (
        r["per"], r["edits"], abs(len(r["phonemes"]) - per["reference_phonemes"]), r["repeat"]))
    return (best["per"], best["edits"],
            abs(len(best["phonemes"]) - per["reference_phonemes"]), per.get("candidate_index", 0))


def value(metrics, name):
    if name == "PER":
        return (metrics.get("per") or {}).get("per")
    if name == "SongBench":
        raw = (metrics.get("songbench") or {}).get("songbench_raw") or {}
        return sum(raw[d] for d in DIMS) / 7 if set(raw) >= set(DIMS) else None
    if name == "Q3O":
        return ((metrics.get("q3o") or {}).get("scores") or {}).get("q3o")
    if name == "MuLan":
        return ((metrics.get("mulan") or {}).get("scores") or {}).get("mulan")
    if name == "AllMusicCaps":
        return ((metrics.get("allmusiccaps") or {}).get("scores") or {}).get("allmusiccaps")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/data/yue2/runs/rc74y_pilot_all")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    base = load(root / "scores_s3/per_song.jsonl")
    per = load(root / "scores_s3_per_b1/per_song.jsonl")
    q3o_sel = load(root / "scores_q3o_selected/per_song.jsonl")
    q3o_all = load(root / "scores_q3o_s3_all/per_song.jsonl")
    merged = {}
    for ident, row in base.items():
        metrics = dict(row.get("metrics") or {})
        if ident in per:
            metrics["per"] = per[ident]["metrics"]["per"]
        if ident in q3o_sel:
            metrics["q3o"] = q3o_sel[ident]["metrics"]["q3o"]
        elif ident in q3o_all:
            metrics["q3o"] = q3o_all[ident]["metrics"]["q3o"]
        merged[ident] = {**row, "metrics": metrics}
    for ident, row in per.items():
        if ident not in merged:
            merged[ident] = row
    for ident, row in {**q3o_all, **q3o_sel}.items():
        merged.setdefault(ident, {}).setdefault("metrics", {}).setdefault("q3o", row["metrics"]["q3o"])
    prompts = sorted({int(r["prompt_index"]) for r in merged.values()})
    selection = {}
    rows = []
    for i in prompts:
        cands = [r for r in merged.values() if int(r["prompt_index"]) == i]
        keys = []
        for c in cands:
            p = c.get("metrics", {}).get("per")
            if p and p.get("status") == "complete":
                k = per_key(p)
                keys.append(((k[0], k[1], k[2], c["candidate_index"]), c))
        if not keys:
            continue
        _, chosen = min(keys, key=lambda x: x[0])
        selection[i] = chosen["id"]
        row = {"prompt_index": i, "selected_id": chosen["id"]}
        for name in OFFICIAL:
            row[name] = value(chosen["metrics"], name)
        rows.append(row)
    all_rows = []
    for ident, r in sorted(merged.items(), key=lambda kv: kv[0]):
        row = {"id": ident, "prompt_index": r["prompt_index"],
               "candidate_index": r["candidate_index"], "audio_sha256": r.get("audio_sha256")}
        for name in OFFICIAL:
            row[name] = value(r["metrics"], name)
        all_rows.append(row)
    def mean(rows_, name, pred=lambda r: True):
        vals = [r[name] for r in rows_ if pred(r) and r.get(name) is not None]
        return statistics.fmean(vals) if vals else None
    selected_rows = [r for r in all_rows if selection.get(r["prompt_index"]) == r["id"]]
    summary = {
        "schema": "rc74y-five-metric-scoreboard/1",
        "arms": {"S0": "B3_RECONSTRUCTED (rows4/unfused)", "S3": "B4-Safe (rows1/fused)"},
        "sample": {"prompts": len(prompts), "candidates": len(all_rows),
                   "selected_per_arm": len(selected_rows),
                   "note": "S0 audio is byte-identical to S3 for all pairs; S0 values are audio-identity mapped"},
        "selected_means": {name: mean(selected_rows, name) for name in OFFICIAL},
        "all_candidate_means": {name: mean(all_rows, name) for name in OFFICIAL},
        "official_yue2_reference_192": OFFICIAL,
        "q3o_coverage": {"selected": len(q3o_sel), "all_s3": len(q3o_all)},
        "selection": {str(k): v for k, v in selection.items()},
    }
    (out / "FIVE_METRIC_SCOREBOARD.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (out / "RAW_METRIC_RESULTS.jsonl").open("w") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out / "FIVE_METRIC_SCOREBOARD.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "S3_selected", "S0_selected", "S3_all8", "S0_all8", "official_YuE2_192"])
        for name in OFFICIAL:
            w.writerow([name, summary["selected_means"][name], summary["selected_means"][name],
                        summary["all_candidate_means"][name], summary["all_candidate_means"][name],
                        OFFICIAL[name]])
    with (out / "SELECTED_CANDIDATES.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
