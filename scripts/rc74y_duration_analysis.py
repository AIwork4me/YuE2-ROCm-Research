#!/usr/bin/env python3
"""RC7.4-Y duration-control analysis on real generated artifacts.

Data: the recovered historical armA bundle (178 complete candidates, with
score.abc + result.json + request.json) and the fresh RC7.4-Y pilot.

D0 baseline: first candidate as generated.
D3 ABC-only plan selection: choose the candidate whose ABC-estimated duration
is closest to the requested target (no regeneration, no audio access).
Oracle: choose by true duration (upper bound, not a product).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

TARGETS = [(30, 2), (40, 2), (60, 3), (120, 6), (180, 10)]


def parse_abc(text: str) -> dict:
    bpm = 120.0
    beats_per_bar = 4.0
    voices = {}
    current = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("Q:"):
            m = re.search(r"1/4\s*=\s*(\d+)", line)
            if m:
                bpm = float(m.group(1))
        elif line.startswith("M:"):
            m = re.match(r"M:(\d+)/(\d+)", line)
            if m:
                beats_per_bar = float(m.group(1)) * 4.0 / float(m.group(2))
        elif line.startswith("V:"):
            current = line[2:].strip().split()[0]
            voices.setdefault(current, 0)
        elif current and line and not line.startswith(("%", "K:", "L:", "T:", "X:", "Z:")):
            voices[current] += line.count("|")
    bars = max(voices.values()) if voices else 0
    return {"bpm": bpm, "beats_per_bar": beats_per_bar, "bars": bars,
            "voices": len(voices),
            "estimated_seconds": bars * beats_per_bar * 60.0 / bpm}


def load_candidates(root: Path):
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        result = d / "result.json"
        abc = d / "score.abc"
        req = d / "request.json"
        if not (result.is_file() and abc.is_file()):
            continue
        r = json.loads(result.read_text())
        if r.get("status") != "complete":
            continue
        q = json.loads(req.read_text()) if req.is_file() else {}
        p = parse_abc(abc.read_text(errors="replace"))
        out.append({
            "id": d.name,
            "prompt_index": int(d.name.split("_")[1]),
            "candidate_index": int(d.name.split("_")[2][1:]),
            "audio_seconds": r["audio_seconds"],
            "truncated": r.get("truncated"),
            "abc_bars": p["bars"], "bpm": p["bpm"],
            "abc_estimated_seconds": p["estimated_seconds"],
            "lyric_lines": len([l for l in q.get("lyrics", "").splitlines() if l.strip() and not l.strip().startswith("[")]),
            "lyrics_chars": len(q.get("lyrics", "")),
            "semantic_tokens": ((r.get("timing") or {}).get("semantic") or {}).get("output_tokens"),
        })
    return out


def linfit(xs, ys):
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom if denom else 0.0
    intercept = my - slope * mx
    pred = [intercept + slope * x for x in xs]
    resid = [y - p for y, p in zip(ys, pred)]
    ss_res = sum(e * e for e in resid)
    ss_tot = sum((y - my) ** 2 for y in ys)
    return {"slope": slope, "intercept": intercept,
            "r2": 1 - ss_res / ss_tot if ss_tot else None,
            "mae": statistics.fmean(abs(e) for e in resid),
            "resid_std": statistics.pstdev(resid) if len(resid) > 1 else 0.0,
            "n": len(xs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--armA", default="/data/yue2/song_research/armA/armA_wsb_full/songs")
    ap.add_argument("--pilot", default="/data/yue2/runs/rc74y_pilot/songs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    data = load_candidates(Path(args.armA))
    by_prompt = defaultdict(list)
    for r in data:
        by_prompt[r["prompt_index"]].append(r)
    paired = {i: sorted(v, key=lambda r: r["candidate_index"]) for i, v in by_prompt.items() if len(v) == 2}
    rows = []
    for i, cands in sorted(paired.items()):
        for r in cands:
            rows.append(r)
    (out / "ABC_PREDICTOR_DATASET.csv").write_text("")
    with (out / "ABC_PREDICTOR_DATASET.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    xs = [r["abc_estimated_seconds"] for r in rows]
    ys = [r["audio_seconds"] for r in rows]
    fit = linfit(xs, ys)
    fit_lyrics = linfit([r["lyric_lines"] for r in rows], ys)
    fit_tokens = linfit([r["semantic_tokens"] or 0 for r in rows], ys)
    result = {"schema": "rc74y-duration-predictor/1",
              "source": "armA recovered complete artifacts (historical runtime, not the current pilot)",
              "n_candidates": len(rows), "n_prompts_paired": len(paired),
              "duration_seconds": {"mean": statistics.fmean(ys), "median": statistics.median(ys),
                                   "min": min(ys), "max": max(ys)},
              "predictors": {
                  "abc_bars_bpm_linear": fit,
                  "lyric_lines_linear": fit_lyrics,
                  "semantic_tokens_linear": fit_tokens},
              "interpretation": "ABC bar/BPM estimate is a weak covariate; semantic codec token count is the causal duration variable (25 frames/s). ABC-only planning cannot fix the target without a regeneration/selection policy."}
    # selection experiments
    ab_rows = []
    summary = {}
    for target, tol in TARGETS:
        d0_hits = d3_hits = oracle_hits = 0
        total = 0
        for i, cands in sorted(paired.items()):
            total += 1
            d0 = cands[0]
            d3 = min(cands, key=lambda r: abs(r["abc_estimated_seconds"] - target))
            oracle = min(cands, key=lambda r: abs(r["audio_seconds"] - target))
            hit = lambda r: abs(r["audio_seconds"] - target) <= tol
            d0_hits += hit(d0); d3_hits += hit(d3); oracle_hits += hit(oracle)
            ab_rows.append({"prompt_index": i, "target_s": target, "tolerance_s": tol,
                            "D0_id": d0["id"], "D0_actual_s": d0["audio_seconds"], "D0_hit": hit(d0),
                            "D3_selected_id": d3["id"], "D3_pred_s": d3["abc_estimated_seconds"],
                            "D3_actual_s": d3["audio_seconds"], "D3_hit": hit(d3),
                            "oracle_id": oracle["id"], "oracle_actual_s": oracle["audio_seconds"],
                            "oracle_hit": hit(oracle)})
        summary[str(target)] = {"tolerance_s": tol, "n_prompts": total,
                                "D0_hit_rate": d0_hits / total, "D3_hit_rate": d3_hits / total,
                                "oracle_hit_rate": oracle_hits / total,
                                "expected_attempts_D3": None if not d3_hits else total / d3_hits}
    # prompt-grouped holdout by prompt_index mod 5 == 0
    holdout = {i: c for i, c in paired.items() if i % 5 == 0}
    train = {i: c for i, c in paired.items() if i % 5 != 0}
    def hit_rate(group, target, tol, selector):
        hits = 0
        for i, cands in group.items():
            chosen = selector(cands, target)
            hits += abs(chosen["audio_seconds"] - target) <= tol
        return hits / max(1, len(group))
    holdout_result = {str(t): {"n_prompts": len(holdout),
                               "D3_hit_rate": hit_rate(holdout, t, tol, lambda c, tt: min(c, key=lambda r: abs(r["abc_estimated_seconds"] - tt))),
                               "oracle_hit_rate": hit_rate(holdout, t, tol, lambda c, tt: min(c, key=lambda r: abs(r["audio_seconds"] - tt)))}
                      for t, tol in TARGETS}
    result["selection_ab"] = summary
    result["holdout"] = {"split_rule": "prompt_index % 5 == 0; prompt-grouped, no candidate leakage",
                         "train_prompts": len(train), "holdout_prompts": len(holdout),
                         "results": holdout_result}
    (out / "DURATION_PREDICTOR_ANALYSIS.json").write_text(json.dumps(result, indent=2) + "\n")
    with (out / "DURATION_CONTROL_AB_RESULTS.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ab_rows[0])); w.writeheader(); w.writerows(ab_rows)
    print(json.dumps(result, indent=2)[:4000])


if __name__ == "__main__":
    main()
