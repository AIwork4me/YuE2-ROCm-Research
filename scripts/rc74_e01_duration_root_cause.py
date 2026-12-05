#!/usr/bin/env python3
"""RC7.4.3 E01 — duration root-cause analysis on the frozen RC7.1 384-candidate
corpus (CPU-only; no new generation).

Data: /data/yue2/rc71/runs/rc7_1_wsb_full_20261201T023021Z/songs — the official
192x2 B3 campaign. For every candidate:
  * parse score.abc  -> BPM (Q:), time signature (M:), bar count, header
  * request.json     -> lyrics line count, style, seed
  * result.json      -> audio_seconds, truncated, EOS reasons, timing
  * semantic.npy     -> token count
  * plan.json        -> abc planning tokens

Analyses:
  1. duration prediction baseline: audio_seconds vs bars*beats*60/BPM
     (the mechanical ABC->audio law) — how much variance does it explain?
  2. correlation table: audio vs {bpm, bars, beats, lyrics_lines, semantic
     tokens, abc tokens} — pearson + spearman
  3. hit-rate at the five product tolerance bands (30/40/60/120/180 s)
     with the official natural-EOS candidates only
  4. distribution of planned duration (bars*beats*60/bpm) vs target 40s:
     what would need to change (bars? bpm?) to hit 40±2 s
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

SONGS = Path("/data/yue2/rc71/runs/rc7_1_wsb_full_20261201T023021Z/songs")
OUT = Path("/data/yue2/overnight/rc806-rc73c1-rc74/rc74_e01")
OUT.mkdir(parents=True, exist_ok=True)

HEADER_RE = re.compile(r"^[A-Za-z]:")


def parse_abc(text: str):
    bpm, ts_num, ts_den, bars = None, None, None, 0
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        if HEADER_RE.match(s) and not s.startswith("|"):
            if s.startswith("Q:"):
                m = re.search(r"(\d+)\s*/\s*(\d+)\s*=\s*(\d+)", s)
                if m:
                    ts_num, ts_den, bpm = int(m.group(1)), int(m.group(2)), int(m.group(3))
                else:
                    m2 = re.search(r"=\s*(\d+)", s)
                    if m2:
                        bpm = int(m2.group(1))
            elif s.startswith("M:"):
                m = re.match(r"M:\s*(\d+)/(\d+)", s)
                if m:
                    ts_num, ts_den = int(m.group(1)), int(m.group(2))
            continue
        # tune body line: count bar endings
        body = s
        body = body.replace("||", "|").replace("[|", "|").replace("|]", "|").replace("|:", "|")
        bars += body.count("|")
    beats = (ts_num or 4) / ((ts_den or 4) / 4)
    return {"bpm": bpm, "ts_num": ts_num, "ts_den": ts_den, "bars": bars,
            "beats_per_bar": beats}


def main() -> int:
    rows = []
    for cand in sorted(SONGS.iterdir()):
        if not cand.is_dir():
            continue
        try:
            rj = json.loads((cand / "result.json").read_text())
            rq = json.loads((cand / "request.json").read_text())
            plan = json.loads((cand / "plan.json").read_text())
            abc_text = (cand / "score.abc").read_text()
            sem_n = int(np.load(cand / "semantic.npy").shape[0])
        except Exception as e:
            rows.append({"id": cand.name, "error": f"{type(e).__name__}: {e}"})
            continue
        abc = parse_abc(abc_text)
        bpm = abc["bpm"] or 120
        bars = abc["bars"]
        beats = abc["beats_per_bar"]
        planned_seconds = bars * beats * 60.0 / bpm
        t = rj.get("timing", {})
        sem_t = t.get("semantic", {})
        abc_t = t.get("abc", {})
        rows.append({
            "id": cand.name,
            "audio_seconds": rj.get("audio_seconds"),
            "truncated": rj.get("truncated"),
            "semantic_eos": sem_t.get("eos"),
            "semantic_termination": sem_t.get("termination_reason"),
            "semantic_tokens": sem_n,
            "abc_eos": abc_t.get("eos"),
            "abc_termination": abc_t.get("termination_reason"),
            "abc_tokens": len(plan.get("abc_ids", []) or []),
            "bpm": bpm, "bars": bars, "ts": f"{abc['ts_num']}/{abc['ts_den']}",
            "beats_per_bar": beats,
            "planned_seconds": round(planned_seconds, 2),
            "lyrics_lines": len(rq.get("lyrics", "").splitlines()),
            "style": rq.get("style"),
            "seed": rq.get("seed"),
        })

    ok = [r for r in rows if r.get("audio_seconds") is not None]
    print(f"[e01] candidates: {len(rows)} parsed, {len(ok)} with audio")

    def arr(key):
        return np.array([r[key] for r in ok], dtype=float)

    audio = arr("audio_seconds")
    planned = arr("planned_seconds")
    stats = {}
    for key in ("planned_seconds", "bpm", "bars", "lyrics_lines",
                "semantic_tokens", "abc_tokens"):
        x = arr(key)
        pearson = float(np.corrcoef(audio, x)[0, 1])
        try:
            from scipy.stats import spearmanr
            spearman = float(spearmanr(audio, x).statistic)
        except Exception:
            spearman = None
        stats[key] = {"pearson_r": round(pearson, 4),
                      "spearman_rho": round(spearman, 4) if spearman is not None else None}
        print(f"  corr(audio, {key:17s}) pearson={pearson:+.4f}")

    # mechanical law quality: planned vs actual
    resid = audio - planned
    law = {
        "mean_abs_error_s": round(float(np.abs(resid).mean()), 2),
        "median_abs_error_s": round(float(np.median(np.abs(resid))), 2),
        "p95_abs_error_s": round(float(np.percentile(np.abs(resid), 95)), 2),
        "bias_s": round(float(resid.mean()), 2),
        "n": len(ok),
    }
    print(f"[e01] ABC mechanical law (bars*beats*60/bpm) vs actual audio: "
          f"MAE={law['mean_abs_error_s']}s bias={law['bias_s']}s")

    # hit rates at product tolerances
    hits = {}
    for target, tol in ((30, 3), (40, 2), (60, 5), (120, 10), (180, 10)):
        natural = [r for r in ok if not r.get("truncated")]
        n_in = sum(1 for r in natural
                   if abs(r["audio_seconds"] - target) <= tol)
        hits[f"{target}s"] = {
            "tolerance_s": tol, "hits": n_in, "n_natural": len(natural),
            "hit_rate": round(n_in / max(len(natural), 1), 4),
            "mean_duration": round(float(np.mean(
                [r["audio_seconds"] for r in natural])), 1) if natural else None,
        }
        print(f"  target {target:>3}s ±{tol}s: {n_in}/{len(natural)} natural "
              f"= {hits[f'{target}s']['hit_rate']:.1%}")

    # what a duration controller must control: distribution of planned seconds
    quants = {q: round(float(np.percentile(planned, q)), 1)
              for q in (5, 25, 50, 75, 95)}
    bpm_q = {q: round(float(np.percentile(arr('bpm'), q)), 0)
             for q in (5, 50, 95)}
    bars_q = {q: round(float(np.percentile(arr('bars'), q)), 0)
              for q in (5, 50, 95)}
    print(f"[e01] planned_seconds quantiles: {quants}")
    print(f"[e01] bpm quantiles: {bpm_q}  bars quantiles: {bars_q}")

    # truncated vs natural split
    n_trunc = sum(1 for r in ok if r.get("truncated"))
    print(f"[e01] truncated candidates: {n_trunc}/{len(ok)}")

    out = {
        "schema": "rc74_e01_duration_root_cause/1",
        "n_candidates": len(rows), "n_with_audio": len(ok),
        "n_truncated": n_trunc,
        "correlations_audio_vs": stats,
        "abc_mechanical_law": law,
        "hit_rates_natural_only": hits,
        "planned_seconds_quantiles": quants,
        "bpm_quantiles": bpm_q, "bars_quantiles": bars_q,
        "rows": rows,
    }
    (OUT / "E01_DURATION_ROOT_CAUSE.json").write_text(json.dumps(out, indent=1))
    (OUT / "E01_per_candidate.csv").write_text(
        "id,audio_seconds,truncated,semantic_eos,bpm,bars,planned_seconds,"
        "lyrics_lines,semantic_tokens,abc_tokens\n" +
        "\n".join(",".join(map(str, [r.get("id"), r.get("audio_seconds"),
                                     r.get("truncated"), r.get("semantic_eos"),
                                     r.get("bpm"), r.get("bars"),
                                     r.get("planned_seconds"),
                                     r.get("lyrics_lines"),
                                     r.get("semantic_tokens"),
                                     r.get("abc_tokens")])) for r in rows))
    print(f"[e01] wrote {OUT / 'E01_DURATION_ROOT_CAUSE.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
