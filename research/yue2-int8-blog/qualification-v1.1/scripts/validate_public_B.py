#!/usr/bin/env python3
"""B-only public validator for execution-v1.2/int8-only.

PARTIAL validates every present B row and reports exact gaps without requiring
A or paired intersections.  FINAL requires exactly 384 unique formal B
generations, 1,536 ASR repeats, 1,920 candidate metric values, 192 selected
prompts and 960 selected metric values.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import os
Q = Path(__file__).resolve().parents[1]
DEFAULT_D = Q / os.environ.get("YUE2_CAMPAIGN_REL", "execution-v1.2/int8-only")
FORBIDDEN_TEXT_KEYS = {"lyrics", "reference_lyrics", "transcript", "asr_text", "text",
                       "phonemes", "raw_text", "raw_chunks", "generation_prompt", "lyrics_raw"}


def read_jsonl(p: Path):
    if not p.is_file():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def read_csv(p: Path):
    if not p.is_file():
        return []
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def forbidden(obj, loc=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.casefold() in FORBIDDEN_TEXT_KEYS and not isinstance(v, (int, float, bool)):
                yield f"{loc}.{k}" if loc else k
            yield from forbidden(v, f"{loc}.{k}" if loc else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from forbidden(v, f"{loc}[{i}]")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_D)
    ap.add_argument("--mode", choices=["PARTIAL", "FINAL"], default="PARTIAL")
    args = ap.parse_args()
    root = args.root.resolve()
    errors = []
    # 1. Recompute from public B files only.
    rc = __import__("subprocess").run(
        [sys.executable, str(Q / "analysis" / "recompute_public_B.py"),
         "--root", str(root), "--mode", args.mode], capture_output=True, text=True)
    try:
        rec = json.loads(rc.stdout)
    except Exception:
        rec = {"passed": False, "errors": ["recompute_public_B.py did not emit JSON: " +
                                          (rc.stderr or rc.stdout)[-800:]], "counts": {}}
    if rc.returncode != 0 or not rec.get("passed"):
        errors.extend(rec.get("errors") or ["recompute_public_B failed"])
    counts = rec.get("counts", {})
    # 2. No A/R rows or forbidden text in any B public projection.
    for fname in ("generation_runs_B.jsonl", "asr_repeats_B.jsonl", "metric_results_B.jsonl"):
        for i, row in enumerate(read_jsonl(root / fname), 1):
            if row.get("arm") != "B":
                errors.append(f"{fname}:{i}: non-B arm {row.get('arm')!r}")
            for k in forbidden(row):
                errors.append(f"{fname}:{i}: forbidden text key {k}")
    for fname in ("candidate_scores_B.csv", "selected_192_B.csv", "SCOREBOARD.csv"):
        rows = read_csv(root / fname)
        for i, row in enumerate(rows, 1):
            if row.get("arm") not in ("B", None, ""):
                errors.append(f"{fname}:{i}: non-B arm {row.get('arm')!r}")
    # 3. Required B-only deliverables.
    for req in ("SCOPE.md", "LIVE_PROGRESS.md", "STATUS.json", "SCOREBOARD.md",
                "candidate_scores_B.csv", "selected_192_B.csv", "BLOG_CLAIMS.md",
                "ACCELERATION_AUDIT.md", "EVIDENCE_INDEX.md"):
        if not (root / req).is_file():
            # During partial execution, generated views exist; narrative docs may
            # be pending until finalization and are reported as non-fatal in PARTIAL.
            if args.mode == "FINAL":
                errors.append(f"missing required final file {req}")
            else:
                errors.append(f"pending deliverable {req}")
    # 4. Frozen denominators and selection equality.
    plan = read_csv(root / "protocol" / "wsb_slots_B_384.csv")
    plan_slots = {r["slot_id"] for r in plan if r.get("arm") == "B"}
    gen_slots = {r.get("slot_id") for r in read_jsonl(root / "generation_runs_B.jsonl")
                 if r.get("arm") == "B"}
    sel_rows = read_csv(root / "selected_192_B.csv")
    sel_prompts = [int(r["prompt_index"]) for r in sel_rows]
    if len(sel_prompts) != len(set(sel_prompts)):
        errors.append("duplicate selected prompt in selected_192_B.csv")
    if args.mode == "FINAL":
        if gen_slots != plan_slots:
            errors.append(f"FINAL generation slot set differs from exact B roster: "
                          f"missing={len(plan_slots - gen_slots)} extra={len(gen_slots - plan_slots)}")
        if len(sel_rows) != 192 or set(sel_prompts) != set(range(192)):
            errors.append(f"FINAL selected prompts not exactly 0..191: n={len(sel_rows)}")
        for mkey, want in (("generation_B", 384), ("asr_repeats_B", 1536),
                           ("metric_results_valid_B", 1920), ("selected_B", 192),
                           ("selected_metric_values_B", 960), ("new_A_jobs", 0)):
            if counts.get(mkey) != want:
                errors.append(f"FINAL {mkey}={counts.get(mkey)} != {want}")
        for m in ("PER", "SongBench", "MuQ-MuLan", "AllMusicCaps", "Q3O"):
            if counts.get("metric_" + m) != 384:
                errors.append(f"FINAL metric {m}={counts.get('metric_'+m)} != 384")
            if counts.get("selected_" + m) != 192:
                errors.append(f"FINAL selected {m}={counts.get('selected_'+m)} != 192")
        if (root / "STATUS.json").is_file():
            st = json.loads((root / "STATUS.json").read_text())
            if st.get("coverage", {}).get("new_A_jobs") != 0:
                errors.append("FINAL STATUS new_A_jobs != 0")
            for g in ("GEN_FULL", "ASR_FULL", "EXTENDED_EVAL", "STANDARD_EVAL"):
                if st.get("gates", {}).get(g) != "PASS":
                    errors.append(f"FINAL gate {g} not PASS: {st.get('gates', {}).get(g)}")
    out = {"schema": "yue2-qual-b-only-validator/1", "mode": args.mode,
           "passed": not errors, "counts": counts, "errors": errors[:200],
           "error_count": len(errors)}
    print(json.dumps(out, indent=2, ensure_ascii=False, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
