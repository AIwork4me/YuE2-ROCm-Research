#!/usr/bin/env python3
"""Recompute SCOREBOARD from public Q tables (never zero-fill missing scores)."""
from __future__ import annotations

import argparse
import csv
import json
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Q)
    args = ap.parse_args()
    root = args.root
    gen = read_jsonl(root / "evidence/generation/runs.jsonl")
    asr = read_jsonl(root / "evidence/scoring/asr_repeats.jsonl")
    mres = read_jsonl(root / "evidence/scoring/metric_results.jsonl")
    cand = read_csv(root / "evidence/scoring/candidate_scores.csv")
    sel = {a: read_csv(root / "evidence/scoring" / f"selected_192_{a}.csv") for a in ("A", "B")}
    status = json.loads((root / "STATUS.json").read_text())
    rows_out = []
    md = ["# Scoreboard (provisional until all formal slots close)",
          "",
          f"Updated: `{status.get('updated_utc')}`. Missing values are `PENDING`, never zero.",
          f"Generation: A {sum(1 for r in gen if r['arm']=='A')}/384, "
          f"B {sum(1 for r in gen if r['arm']=='B')}/384, total {len(gen)}/768; "
          f"ASR repeats {len(asr)}/3072; metric results {len(mres)}/3840.",
          "",
          "## Standard selected-192 per arm (provisional coverage shown)",
          "",
          "| Arm | Selected complete | PER micro | SongBench | MuQ-MuLan | AllMusicCaps | Q3O |",
          "|---|---:|---|---|---|---|---|"]
    arm_vals = {}
    for arm in ("A", "B"):
        srows = sel[arm]
        # selected rows include only complete PER candidate pairs
        n = len(srows)
        per_e = sum(int(r["asr_edits"]) for r in srows
                    if r.get("per") not in ("", "None") and r.get("asr_edits") not in ("", "None"))
        # selected CSV does not carry edits/ref; use asr repeats+candidate table
        cand_by = {(r["arm"], int(r["prompt_index"]), int(r["candidate_index"])): r for r in cand}
        edits = ref = 0
        refc = 0
        per_means = []
        means = {m: [] for m in ("SongBench", "MuQ-MuLan", "AllMusicCaps", "Q3O")}
        colmap = {"SongBench": "songbench", "MuQ-MuLan": "mulan",
                  "AllMusicCaps": "allmusiccaps", "Q3O": "q3o"}
        for r in srows:
            i = int(r["prompt_index"]); j = int(r["candidate_index"])
            c = cand_by.get((arm, i, j))
            if c and c.get("per") not in ("", "None"):
                edits += int(c["asr_edits"]); ref += int(c["asr_ref_phonemes"]); refc += 1
            for m, key in colmap.items():
                v = r.get(key)
                if v not in ("", "None", None):
                    means[m].append(float(v))
        per_val = (100.0 * edits / ref) if ref else None
        row = {"arm": arm, "selected_n": n, "per_micro_pct": per_val,
               "per_edits": edits, "per_ref_phonemes": ref,
               "per_complete": refc}
        for m in means:
            row[m] = (sum(means[m]) / len(means[m])) if means[m] else None
            row[m + "_n"] = len(means[m])
        arm_vals[arm] = row
        fmt = lambda v: "PENDING" if v is None else (f"{v:.6f}" if abs(v) < 100 else f"{v:.2f}")
        per_s = "PENDING" if per_val is None else f"{per_val:.4f}% (n={refc})"
        md.append(f"| {arm} | {n}/192 | {per_s} | "
                  f"{fmt(row['SongBench'])} (n={row['SongBench_n']}) | "
                  f"{fmt(row['MuQ-MuLan'])} (n={row['MuQ-MuLan_n']}) | "
                  f"{fmt(row['AllMusicCaps'])} (n={row['AllMusicCaps_n']}) | "
                  f"{fmt(row['Q3O'])} (n={row['Q3O_n']}) |")
    md += ["", "## Extended all-candidate results (never substitutes standard scores)", "",
           "| Arm | Metric | n / planned | Mean/aggregate |", "|---|---|---:|---|"]
    for arm in ("A", "B"):
        for m in ("PER", "SongBench", "MuQ-MuLan", "AllMusicCaps", "Q3O"):
            vals = [r for r in mres if r["arm"] == arm and r["metric"] == m and r.get("value") not in (None, "")]
            planned = 384 if arm in ("A", "B") else 0
            if m == "PER":
                ed = sum(int(r["numerator"]) for r in vals if r.get("numerator") is not None)
                ref = sum(int(r["denominator"]) for r in vals if r.get("denominator"))
                desc = f"{100*ed/ref:.4f}% micro" if ref else "PENDING"
            else:
                desc = (sum(float(r["value"]) for r in vals) / len(vals)) if vals else "PENDING"
            md.append(f"| {arm} | {m} | {len(vals)}/{planned} | "
                      f"{desc if isinstance(desc,str) else f'{desc:.6f}'} |")
    md += ["", "## Coverage / upload", "",
           f"- Generation shards published: {status['generation'].get('shards_completed')}/12; "
           f"pairs complete: {status['generation'].get('wsb_pairs_completed')}/384.",
           f"- Last verified remote SHA: `{status['remote'].get('last_verified_remote_sha')}`; "
           f"previous upload: `{status['remote'].get('last_uploaded_previous_commit')}`.",
           f"- Failures recorded: {status['generation'].get('wsb_failed_slots', 0)}; "
           "full details in `evidence/scoring/failures.jsonl` and generation ledger.",
           "- Recompute entry: `analysis/recompute_from_public.py --mode PARTIAL|FINAL`; "
           "paired bootstrap: `analysis/bootstrap_paired.py`."]
    (root / "SCOREBOARD.md").write_text("\n".join(md) + "\n")
    cols = ["arm", "selected_n", "per_micro_pct", "per_edits", "per_ref_phonemes",
            "per_complete", "SongBench", "SongBench_n", "MuQ-MuLan", "MuQ-MuLan_n",
            "AllMusicCaps", "AllMusicCaps_n", "Q3O", "Q3O_n"]
    with (root / "SCOREBOARD.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for arm in ("A", "B"):
            w.writerow(arm_vals[arm])
    print(json.dumps(arm_vals, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
