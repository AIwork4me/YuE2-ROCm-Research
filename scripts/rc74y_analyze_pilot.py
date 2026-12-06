#!/usr/bin/env python3
"""RC7.4-Y pilot analysis: official selection, paired deltas, bootstrap.

Inputs are per_song.jsonl files produced by the frozen evaluator in shard mode
for S0 and S3. Selection uses the official key (PER, edits, |delta phonemes|,
candidate_index) recomputed from each candidate's four ASR repeats.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

METRICS = ("SongBench", "Q3O", "MuLan", "AllMusicCaps", "PER")


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def per_key(row):
    per = row.get("metrics", {}).get("per", {})
    if per.get("status") != "complete":
        return None
    repeats = per["asr_repeats"]
    best = min(repeats, key=lambda r: (r["per"], r["edits"],
                                       abs(len(r["phonemes"]) - per["reference_phonemes"]), r["repeat"]))
    return (best["per"], best["edits"],
            abs(len(best["phonemes"]) - per["reference_phonemes"]), row["candidate_index"])


def metric_value(row, metric):
    value = row.get("metrics", {}).get({m.lower(): m for m in METRICS}[metric], {})
    if metric == "SongBench":
        raw = value.get("songbench_raw") or {}
        return sum(raw[k] for k in ("Melody", "Arrangement", "Musicality", "Vocal",
                                    "Instrumental", "Mixing", "Structure")) / 7 if len(raw) == 7 else None
    if metric == "PER":
        return value.get("per")
    if metric == "Q3O":
        return (value.get("scores") or {}).get("q3o")
    if metric == "MuLan":
        scores = value.get("scores") or {}
        return scores.get("mulan") or scores.get("mulan_score") or next(iter(scores.values()), None)
    if metric == "AllMusicCaps":
        scores = value.get("scores") or {}
        return scores.get("allmusiccaps") or next(iter(scores.values()), None)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s0", required=True)
    ap.add_argument("--s3", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bootstrap", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=74074)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s0, s3 = load(args.s0), load(args.s3)
    by0 = {(r["prompt_index"], r["candidate_index"]): r for r in s0}
    by3 = {(r["prompt_index"], r["candidate_index"]): r for r in s3}
    prompts = sorted({r["prompt_index"] for r in s0})
    selection, rows = {}, []
    for i in prompts:
        arm_sel = {}
        for arm, by in (("S0", by0), ("S3", by3)):
            candidates = [by[(i, j)] for j in (0, 1) if (i, j) in by]
            keys = [(per_key(c), c) for c in candidates]
            keys = [(k, c) for k, c in keys if k is not None]
            if not keys:
                arm_sel[arm] = None
                continue
            _, chosen = min(keys, key=lambda pair: pair[0])
            arm_sel[arm] = chosen
        selection[str(i)] = {
            arm: None if row is None else {
                "candidate_index": row["candidate_index"], "seed": row["seed"],
                "per_selection_key": list(per_key(row)) if per_key(row) else None,
                "audio_sha256": row.get("audio_sha256")}
            for arm, row in arm_sel.items()}
        record = {"prompt_index": i}
        for arm, row in arm_sel.items():
            for metric in METRICS:
                record[f"{arm}_{metric}"] = None if row is None else metric_value(row, metric)
        rows.append(record)
    (out / "SELECTION.json").write_text(json.dumps(selection, indent=2) + "\n")
    with (out / "PAIRED_ROWS.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    rng = random.Random(args.seed)
    analysis = {}
    for metric in METRICS:
        deltas = [r[f"S3_{metric}"] - r[f"S0_{metric}"] if
                  r[f"S3_{metric}"] is not None and r[f"S0_{metric}"] is not None else None
                  for r in rows]
        present = [d for d in deltas if d is not None]
        boots = []
        if present:
            for _ in range(args.bootstrap):
                sample = [rng.choice(present) for _ in present]
                boots.append(sum(sample) / len(sample))
            boots.sort()
            ci = [boots[int(.025 * (len(boots) - 1))], boots[int(.975 * (len(boots) - 1))]]
        else:
            ci = None
        analysis[metric] = {
            "n_pairs": len(present), "missing": len(deltas) - len(present),
            "mean_delta_S3_minus_S0": sum(present) / len(present) if present else None,
            "bootstrap95": ci,
            "note": "prompt-clustered bootstrap; only 4 prompt clusters in the pilot, intervals are descriptive and not a population claim",
        }
    (out / "PAIRED_QUALITY_ANALYSIS.json").write_text(json.dumps({
        "schema": "rc74y-paired-pilot/1",
        "bootstrap_resamples": args.bootstrap, "bootstrap_seed": args.seed,
        "selection_protocol": "official lower PER per prompt, per-candidate PER = minimum of four ASR repeats",
        "metrics": analysis,
        "all_16_candidate_means": {
            arm: {m: sum(v for r in data if (v := metric_value(r, m)) is not None) /
                      max(1, sum(1 for r in data if metric_value(r, m) is not None))
                  for m in METRICS}
            for arm, data in (("S0", s0), ("S3", s3))},
        "selected_means": {
            arm: {m: sum(v for r in [sel[str(i)][arm] and next(x for x in (s0 if arm == 'S0' else s3)
                                                       if x['prompt_index'] == i and
                                                       x['candidate_index'] == sel[str(i)][arm]['candidate_index'])
                                     for i in prompts] if (v := metric_value(r, m)) is not None) /
                     max(1, sum(1 for r in [next(x for x in (s0 if arm == 'S0' else s3)
                                                 if x['prompt_index'] == i and
                                                 x['candidate_index'] == sel[str(i)][arm]['candidate_index'])
                                            for i in prompts] if metric_value(r, m) is not None))
                  for m in METRICS}
            for arm in ("S0", "S3")},
    }, indent=2) + "\n")
    print(json.dumps(analysis, indent=2))


if __name__ == "__main__":
    main()
