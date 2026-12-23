#!/usr/bin/env python3
"""Recompute SCOREBOARD from public Q tables (never zero-fill missing scores)."""
from __future__ import annotations

import argparse
import csv
import json
import math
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


def val(x):
    return x not in (None, "", "None")


def finite(x):
    try:
        return x not in (None, "", "None") and math.isfinite(float(x))
    except Exception:
        return False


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
    boot_path = root / "analysis/bootstrap_results.json"
    boot = json.loads(boot_path.read_text()) if boot_path.is_file() else {}
    isa_path = root / "evidence/isa/verification.json"
    isa = json.loads(isa_path.read_text()) if isa_path.is_file() else {}
    perf_path = root / "evidence/performance/r2_performance_report.json"
    perf = json.loads(perf_path.read_text()) if perf_path.is_file() else {}
    valid_mres = [r for r in mres if r.get("value") is not None and r.get("status") == "complete"
                  and finite(r.get("value"))]
    # Top three core questions (kept first on every upload).
    md = ["# Scoreboard — YuE2 INT8 1.1-R2 (provisional until all formal slots close)", "",
          f"Updated: `{status.get('updated_utc')}`. Missing values are `PENDING`, never zero.", "",
          "## Three core questions (top-line status)", ""]
    isa_ok = bool(isa.get("static_isa", {}).get("dot4_verified"))
    wmma_cap = bool(isa.get("wmma_capability", {}).get("hardware_verified"))
    mm_used = isa.get("formal_main_path_wmma_used")
    if isa:
        md.append(f"1. **INT8 hardware instruction:** actual YuE2 INT8 GEMV dispatch is "
                  f"**{'DOT4' if isa_ok else 'UNVERIFIED / PENDING'}** "
                  f"(`v_dot4_i32_i8`, signed int8×int8→int32); formal main path uses WMMA: "
                  f"**{mm_used}**. Independent WMMA hardware test: "
                  f"**{'PASS' if wmma_cap else 'PENDING/FAIL'}**. "
                  f"[ISA evidence](evidence/isa/).")
    else:
        md.append("1. **INT8 hardware instruction:** static extraction present; real-dispatch "
                  "correlation and independent WMMA experiment PENDING. See `evidence/isa/`.")
    if perf:
        a_b = perf.get("end_to_end", {}).get("A_over_B")
        if a_b:
            md.append(f"2. **Actual INT8 gain (A/B primary):** see performance report: "
                      f"A/B={a_b}. Full WSB gain: "
                      f"**{perf.get('full_wsb_status', 'PENDING')}**; report "
                      f"[`evidence/performance/r2_performance_report.json`](evidence/performance/r2_performance_report.json).")
        else:
            md.append("2. **Actual INT8 gain:** performance report present; see link below.")
    else:
        mech = root / "evidence/performance/mechanism_summary.json"
        if mech.is_file():
            ms = json.loads(mech.read_text())
            g = ms.get("groups", {}).get("main_ode32_1024", {}).get("comparisons", {})
            ab = (g.get("A_over_B") or {}).get("median_ratio")
            rb = (g.get("R_over_B") or {}).get("median_ratio")
            md.append(f"2. **Actual INT8 gain:** provisional mechanism main ODE32 median "
                      f"A/B={ab:.4f}×, R/B={rb:.4f}×; single-kernel/WMMA and full WSB "
                      f"breakdown pending report.")
    md.append(f"3. **Music quality:** WSB scored candidate metrics {len(valid_mres)}/3840, "
              f"selected paired metric intersections "
              f"`{boot.get('paired_selected_intersections', 'PENDING')}`, joint non-inferiority "
              f"**{boot.get('all_five_joint_status', 'INCOMPLETE')}**. No lossless or full-coverage "
              f"claim is possible until complete.")
    md += ["", "## Standard selected-192 per arm (paired intersection, provisional)",
           "",
           "| Metric | A | B | B−A | 95% CI | n/192 | Direction | Reference limit | Non-inferiority |",
           "|---|---:|---:|---:|---|---:|---|---:|---|"]
    labels = {"per": "PER (micro %, pp)", "songbench": "SongBench (0–10)",
              "mulan": "MuQ-MuLan", "allmusiccaps": "AllMusicCaps", "q3o": "Q3O (0–5)"}
    units = {"per": "%", "songbench": "", "mulan": "", "allmusiccaps": "", "q3o": ""}
    for m in ("per", "songbench", "mulan", "allmusiccaps", "q3o"):
        block = (boot.get("metrics") or {}).get(m, {})
        a = (block.get("selected") or {}).get("A", {}).get("point")
        b = (block.get("selected") or {}).get("B", {}).get("point")
        d = block.get("delta_selected") or {}
        ni = (boot.get("noninferiority_reference") or {}).get(m, {})
        fmt = lambda v: "PENDING" if v is None else f"{v:.6f}"
        delta = d.get("point")
        ci = ("PENDING" if "ci95_low" not in d else
              f"[{d['ci95_low']:.6f}, {d['ci95_high']:.6f}]")
        n = block.get("paired_prompt_count", 0)
        passed = ni.get("passed")
        verdict = "INCOMPLETE" if passed is None else ("PASS" if passed else "FAIL")
        direction = "≤ +" if m == "per" else "≥ −"
        md.append(f"| {labels[m]} | {fmt(a)} | {fmt(b)} | {fmt(delta)} | {ci} | "
                  f"{n}/192 | {direction} | {ni.get('limit', 'PENDING')} | {verdict} |")
    md += ["", f"Joint five-metric non-inferiority (Bonferroni one-sided 99%): "
           f"**{boot.get('all_five_joint_status', 'INCOMPLETE')}** "
           f"(PASS={boot.get('all_five_joint_pass', False)}). "
           "Engineering reference limits are not official certification.", "",
           "## Extended all-candidate results (never substitutes standard scores)", "",
           "| Arm | Metric | Valid n / 384 | Mean/aggregate |", "|---|---|---:|---|"]
    for arm in ("A", "B"):
        for m in ("PER", "SongBench", "MuQ-MuLan", "AllMusicCaps", "Q3O"):
            vals = [r for r in valid_mres if r["arm"] == arm and r["metric"] == m]
            if m == "PER":
                ed = sum(int(r["numerator"]) for r in vals if r.get("numerator") is not None)
                ref = sum(int(r["denominator"]) for r in vals if r.get("denominator"))
                desc = f"{100*ed/ref:.4f}% micro" if ref else "PENDING"
            else:
                desc = f"{sum(float(r['value']) for r in vals)/len(vals):.6f}" if vals else "PENDING"
            md.append(f"| {arm} | {m} | {len(vals)}/384 | {desc} |")
    md += ["", "## Coverage / upload", "",
           f"- Generation: A {sum(1 for r in gen if r['arm']=='A')}/384, "
           f"B {sum(1 for r in gen if r['arm']=='B')}/384, total {len(gen)}/768; "
           f"ASR repeats {len(asr)}/3072; valid metric results {len(valid_mres)}/3840.",
           f"- Generation shards published: {status['generation'].get('shards_completed')}/12; "
           f"pairs complete: {status['generation'].get('wsb_pairs_completed')}/384.",
           f"- Last verified remote SHA: `{status['remote'].get('last_verified_remote_sha')}`; "
           f"previous upload: `{status['remote'].get('last_uploaded_previous_commit')}`.",
           f"- Failures recorded: {status['generation'].get('wsb_failed_slots', 0)}; "
           "full details in `evidence/scoring/failures.jsonl` and generation ledger.",
           "- Provisional selected per-arm rows: "
           "[`selected_192_A.csv`](evidence/scoring/selected_192_A.csv) · "
           "[`selected_192_B.csv`](evidence/scoring/selected_192_B.csv); "
           "all candidate metrics: [`candidate_scores.csv`](evidence/scoring/candidate_scores.csv) · "
           "[`metric_results.jsonl`](evidence/scoring/metric_results.jsonl).",
           "- Recompute entry: `analysis/recompute_from_public.py --mode PARTIAL|FINAL`; "
           "paired bootstrap: `analysis/bootstrap_paired.py`."]
    (root / "SCOREBOARD.md").write_text("\n".join(md) + "\n")
    cols = ["arm", "selected_n", "per_micro_pct", "per_edits", "per_ref_phonemes",
            "per_complete", "SongBench", "SongBench_n", "MuQ-MuLan", "MuQ-MuLan_n",
            "AllMusicCaps", "AllMusicCaps_n", "Q3O", "Q3O_n"]
    arm_vals = {}
    cand_by = {(r["arm"], int(r["prompt_index"]), int(r["candidate_index"])): r for r in cand}
    colmap = {"SongBench": "songbench", "MuQ-MuLan": "mulan",
              "AllMusicCaps": "allmusiccaps", "Q3O": "q3o"}
    for arm in ("A", "B"):
        srows = sel[arm]
        edits = ref = refc = 0
        means = {m: [] for m in colmap}
        for r in srows:
            i = int(r["prompt_index"]); j = int(r["candidate_index"])
            c = cand_by.get((arm, i, j))
            if c and val(c.get("per")):
                edits += int(c["asr_edits"]); ref += int(c["asr_ref_phonemes"]); refc += 1
            for m, key in colmap.items():
                if val(r.get(key)):
                    means[m].append(float(r[key]))
        row = {"arm": arm, "selected_n": len(srows),
               "per_micro_pct": (100.0 * edits / ref) if ref else None,
               "per_edits": edits, "per_ref_phonemes": ref, "per_complete": refc}
        for m in means:
            row[m] = (sum(means[m]) / len(means[m])) if means[m] else None
            row[m + "_n"] = len(means[m])
        arm_vals[arm] = row
    with (root / "SCOREBOARD.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for arm in ("A", "B"):
            w.writerow(arm_vals[arm])
    print(json.dumps(arm_vals, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
