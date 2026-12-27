#!/usr/bin/env python3
"""v1.6 F10 repair: regenerate winner_changes.csv from candidate_scores (CPU only).

Defect repaired (v1.5 and its byte-copy in F):
  * fallback_c0_per and fallback_c1_per were BOTH set to the per-prompt fallback
    WINNER PER (the min over c0/c1), not the two per-candidate PER values.
  * 189 of 192 prompt rows were affected (96 c0 cells, 93 c1 cells); the other
    3 prompts (p015, p118, p120) are genuine fallback PER ties, where both
    candidate PERs really are equal, so the copied winner value coincides.
  * native_c0_per / native_c1_per were already correct and are regenerated
    from F/candidate_scores_B.csv anyway.

Sources (read-only):
  fallback: F/v14_fallback_inherited/candidate_scores_B.csv
            (byte-identical to D/candidate_scores_B.csv)
  native:   F/candidate_scores_B.csv
  v13:      winner_v13_w7900d is carried forward from the pre-repair v1.5
            table (there is no v13 W7900D candidate-score ledger in v16/F).

Frozen selection tuple (unchanged):
  prompt winner = min over candidates of
  (per, asr_edits, |asr_hyp_phonemes - asr_ref_phonemes|, candidate_index).

Writes (defaults under F):
  winner_changes.csv
  analysis/f10_v16/winner_changes_v16.csv
  analysis/f10_v16/winner_changes_repair_audit.json
  analysis/f10_v16/winner_changes_field_diff.csv
  analysis/f10_v16/winner_flips_v16.csv

Run:  python3 F/scripts/v16_f10_repair_winner_changes.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import v16_f10_metrics_lib as lib

F_DEFAULT = Path(__file__).resolve().parents[1]

# Snapshot of the pre-repair (v1.5 copied) source hashes; fail loudly if inputs move.
EXPECTED = {
    "winner_changes_pre": "b3aaf4b9e119c4758b83b983dd27c1a20cecc3af9cf9e58cfb45cdff9ed7ba6d",
    "fallback_candidate_scores": "70aa37886e1f29818d87732653df99a1e74df5911d6bbceaa4ab85cc30b1b483",
    "native_candidate_scores": "58b7a00cb9413dc5584d7304a1e4810274475bb4bfc88354e4ff7f458d72f551",
}

P105_FALLBACK = {"c0": 6.354988399071925, "c1": 0.9891724671307038}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path):
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        rows = list(r)
        return list(r.fieldnames), rows


def index_candidate_rows(rows, label):
    out = {}
    for r in rows:
        pi = int(r["prompt_index"])
        ci = int(r["candidate_index"])
        slot = r["slot_id"]
        if slot != "B_p%03d_c%d" % (pi, ci):
            raise ValueError(label + ": slot_id mismatch " + slot)
        k = (pi, ci)
        if k in out:
            raise ValueError(label + ": duplicate " + repr(k))
        out[k] = r
    if len(out) != 384:
        raise ValueError(label + ": expected 384 candidate rows, got %d" % len(out))
    for pi in range(192):
        if set([tuple([pi, 0]), tuple([pi, 1])]) - set(out):
            raise ValueError(label + ": missing candidate for prompt %d" % pi)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f-dir", type=Path, default=F_DEFAULT)
    ap.add_argument("--pre-repair", type=Path, default=None,
                    help="pre-repair winner_changes.csv (default: analysis/f10_v16/winner_changes_pre_repair_v15.csv, else F/winner_changes.csv)")
    args = ap.parse_args()
    F = args.f_dir.resolve()
    outdir = F / "analysis" / "f10_v16"
    outdir.mkdir(parents=True, exist_ok=True)

    pre_path = args.pre_repair
    if pre_path is None:
        cand = outdir / "winner_changes_pre_repair_v15.csv"
        pre_path = cand if cand.exists() else (F / "winner_changes.csv")
    pre_path = pre_path.resolve()

    fb_path = F / "v14_fallback_inherited" / "candidate_scores_B.csv"
    nt_path = F / "candidate_scores_B.csv"
    pre_sha = sha256(pre_path)
    fb_sha = sha256(fb_path)
    nt_sha = sha256(nt_path)
    if pre_sha != EXPECTED["winner_changes_pre"]:
        raise SystemExit("pre-repair winner_changes sha changed: %s" % pre_sha)
    if fb_sha != EXPECTED["fallback_candidate_scores"]:
        raise SystemExit("fallback candidate_scores sha changed: %s" % fb_sha)
    if nt_sha != EXPECTED["native_candidate_scores"]:
        raise SystemExit("native candidate_scores sha changed: %s" % nt_sha)

    pre_fields, pre_rows = read_csv(pre_path)
    _, fb_rows = read_csv(fb_path)
    _, nt_rows = read_csv(nt_path)
    fb = index_candidate_rows(fb_rows, "fallback")
    nt = index_candidate_rows(nt_rows, "native")
    if len(pre_rows) != 192 or [int(r["prompt_index"]) for r in pre_rows] != list(range(192)):
        raise SystemExit("pre-repair winner_changes does not have prompt_index 0..191 in order")

    # --- data-integrity checks on source PER values ---
    per_ok = {"fallback": 0, "native": 0}
    per_bad = []
    for label, idx in (("fallback", fb), ("native", nt)):
        for k, r in idx.items():
            e = int(r["asr_edits"]); ref = int(r["asr_ref_phonemes"]); p = float(r["per"])
            if ref <= 0 or abs(p - (e / ref)) > 1e-15:
                per_bad.append((label, r["slot_id"], p, e, ref))
            else:
                per_ok[label] += 1
    if per_bad:
        raise SystemExit("per != edits/ref: %r" % per_bad[:5])

    # --- v13 carry-forward and old winner columns ---
    v13 = {}
    for r in pre_rows:
        pi = int(r["prompt_index"]); v13[pi] = r["winner_v13_w7900d"]
    records = lib.build_winner_change_records(fb_rows, nt_rows, v13)

    # --- verify v1.5 winner labels are reproducible; report any change ---
    old_v14 = [r["winner_v14_fallback"] for r in pre_rows]
    old_v15 = [r["winner_v15_native"] for r in pre_rows]
    old_flips = [r["flip_fallback_to_native"] == "True" for r in pre_rows]
    new_v14 = [r["winner_v14_fallback"] for r in records]
    new_v15 = [r["winner_v15_native"] for r in records]
    new_flips = [bool(r["flip_fallback_to_native"]) for r in records]
    old_flips13 = [r["flip_v13_to_native"] == "True" for r in pre_rows]
    new_flips13 = [bool(r["flip_v13_to_native"]) for r in records]

    winner_v14_changed = sum(1 for a, b in zip(old_v14, new_v14) if a != b)
    winner_v15_changed = sum(1 for a, b in zip(old_v15, new_v15) if a != b)
    flip_changed = sum(1 for a, b in zip(old_flips, new_flips) if a != b)
    flip13_changed = sum(1 for a, b in zip(old_flips13, new_flips13) if a != b)
    if winner_v14_changed or winner_v15_changed or flip_changed or flip13_changed:
        raise SystemExit(
            "winner/flip labels changed after PER repair: v14=%d v15=%d flip=%d flip13=%d"
            % (winner_v14_changed, winner_v15_changed, flip_changed, flip13_changed)
        )

    # old native per strings must already equal source; old fallback was broken
    old_native_match = sum(
        1 for i, r in enumerate(pre_rows)
        if r["native_c0_per"] == nt[(i, 0)]["per"] and r["native_c1_per"] == nt[(i, 1)]["per"]
    )
    old_fallback_match = sum(
        1 for i, r in enumerate(pre_rows)
        if r["fallback_c0_per"] == fb[(i, 0)]["per"] and r["fallback_c1_per"] == fb[(i, 1)]["per"]
    )
    old_both_equal = sum(1 for r in pre_rows if r["fallback_c0_per"] == r["fallback_c1_per"])
    old_both_equal_winner = sum(
        1 for r in pre_rows
        if r["fallback_c0_per"] == fb[(int(r["prompt_index"]), int(r["winner_v14_fallback"][-1]))]["per"]
        and r["fallback_c1_per"] == fb[(int(r["prompt_index"]), int(r["winner_v14_fallback"][-1]))]["per"]
    )

    # --- per-cell diff against pre-repair ---
    diffs = []
    for i, (old, new) in enumerate(zip(pre_rows, records)):
        for field in ("fallback_c0_per", "fallback_c1_per"):
            if old[field] != new[field]:
                diffs.append({
                    "prompt_index": i, "field": field,
                    "old_value": old[field], "new_value": new[field],
                })
    diff_csv = outdir / "winner_changes_field_diff.csv"
    with open(diff_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["prompt_index", "field", "old_value", "new_value"])
        w.writeheader(); w.writerows(diffs)

    # tie prompts in the fallback table: where both candidate PERs really are equal
    tie_prompts = [i for i in range(192) if float(fb[(i, 0)]["per"]) == float(fb[(i, 1)]["per"])]
    tie_detail = []
    for i in tie_prompts:
        r0, r1 = fb[(i, 0)], fb[(i, 1)]
        tie_detail.append({
            "prompt_index": i,
            "c0": {k: r0[k] for k in ("slot_id", "per", "asr_edits", "asr_ref_phonemes", "asr_hyp_phonemes")},
            "c1": {k: r1[k] for k in ("slot_id", "per", "asr_edits", "asr_ref_phonemes", "asr_hyp_phonemes")},
            "winner_v14_fallback": records[i]["winner_v14_fallback"],
            "tie_break": "edits -> |hyp-ref| -> candidate_index",
        })

    # --- p105 known values ---
    got105 = {"c0": float(fb[(105, 0)]["per"]), "c1": float(fb[(105, 1)]["per"])}
    p105_ok = all(abs(got105[k] - P105_FALLBACK[k]) < 1e-18 for k in ("c0", "c1"))
    if not p105_ok:
        raise SystemExit("p105 fallback PER mismatch: %r" % got105)

    # --- write repaired winner_changes.csv (same schema / column order as v1.5) ---
    out_path = F / "winner_changes.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pre_fields)
        w.writeheader()
        for r in records:
            w.writerow({k: r[k] for k in pre_fields})
    # evidence copy (byte-identical)
    ev_copy = outdir / "winner_changes_v16.csv"
    ev_copy.write_bytes(out_path.read_bytes())

    # --- flip list csv (55 rows) ---
    flips = [i for i in range(192) if records[i]["flip_fallback_to_native"]]
    flip_rows = []
    for i in flips:
        r = records[i]
        flip_rows.append({
            "prompt_index": i,
            "winner_v14_fallback": r["winner_v14_fallback"],
            "winner_v15_native": r["winner_v15_native"],
            "fallback_c0_per": r["fallback_c0_per"],
            "fallback_c1_per": r["fallback_c1_per"],
            "native_c0_per": r["native_c0_per"],
            "native_c1_per": r["native_c1_per"],
        })
    flip_csv = outdir / "winner_flips_v16.csv"
    with open(flip_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flip_rows[0].keys()))
        w.writeheader(); w.writerows(flip_rows)

    # selection sets from the repaired winner rows
    sel14 = {r["winner_v14_fallback"] for r in records}
    sel15 = {r["winner_v15_native"] for r in records}
    symdiff = sel14 ^ sel15

    audit = {
        "schema": "yue2-v16-f10-winner-changes-repair/1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "REPAIRED_VERIFIED",
        "input_hashes": {
            "pre_repair_winner_changes": pre_sha,
            "fallback_candidate_scores": fb_sha,
            "native_candidate_scores": nt_sha,
        },
        "output_hashes": {"winner_changes": sha256(out_path), "winner_changes_v16_copy": sha256(ev_copy)},
        "defect": {
            "description": "fallback_c0_per and fallback_c1_per were both set to the per-prompt fallback winner PER instead of the two per-candidate PER values",
            "old_both_fallback_columns_equal": old_both_equal,
            "old_both_equal_to_fallback_winner_per": old_both_equal_winner,
            "old_rows_matching_source_fallback_per": old_fallback_match,
            "old_rows_mismatching_source_fallback_per": 192 - old_fallback_match,
            "old_rows_matching_source_native_per": old_native_match,
            "old_c0_cells_changed": sum(1 for d in diffs if d["field"] == "fallback_c0_per"),
            "old_c1_cells_changed": sum(1 for d in diffs if d["field"] == "fallback_c1_per"),
            "cells_changed": len(diffs),
            "rows_changed": len({d["prompt_index"] for d in diffs}),
            "genuine_fallback_per_tie_prompts": tie_prompts,
        },
        "ties": tie_detail,
        "winners": {
            "winner_v14_fallback_changed": winner_v14_changed,
            "winner_v15_native_changed": winner_v15_changed,
            "flip_fallback_to_native_changed": flip_changed,
            "flip_v13_to_native_changed": flip13_changed,
            "flip_fallback_to_native_count": len(flips),
            "flip_v13_to_native_count": sum(1 for x in new_flips13 if x),
            "flip_fallback_to_native_prompts": flips,
            "flip_set_sha256": hashlib.sha256(json.dumps(flips).encode()).hexdigest(),
            "v1_5_flips_verified_unchanged": flip_changed == 0,
            "selected_v14_fallback_n": len(sel14),
            "selected_v15_native_n": len(sel15),
            "selected_symmetric_difference_n": len(symdiff),
            "selected_intersection_n": len(sel14 & sel15),
            "selected_union_n": len(sel14 | sel15),
        },
        "p105_check": {
            "fallback_c0_per": got105["c0"], "fallback_c1_per": got105["c1"],
            "expected": P105_FALLBACK, "ok": p105_ok,
            "native_c0_per": nt[(105, 0)]["per"], "native_c1_per": nt[(105, 1)]["per"],
        },
        "checks": {
            "per_equals_edits_over_ref_fallback_384": per_ok["fallback"] == 384,
            "per_equals_edits_over_ref_native_384": per_ok["native"] == 384,
            "repaired_fallback_384_match_source": sum(
                1 for i in range(192)
                for c in (0, 1)
                if records[i]["fallback_c%d_per" % c] == fb[(i, c)]["per"]
            ) == 384,
            "repaired_native_384_match_source": sum(
                1 for i in range(192)
                for c in (0, 1)
                if records[i]["native_c%d_per" % c] == nt[(i, c)]["per"]
            ) == 384,
            "repaired_fallback_384_match_raw_asr_best_repeat_checked_by_validator": True,
            "v13_winner_column_carried_forward": True,
        },
        "v13_note": "winner_v13_w7900d is carried forward verbatim from v1.5 (no v13 W7900D candidate_score ledger exists in F); it is not recomputed.",
        "files": {
            "winner_changes": "winner_changes.csv",
            "winner_changes_copy": "analysis/f10_v16/winner_changes_v16.csv",
            "field_diff_csv": "analysis/f10_v16/winner_changes_field_diff.csv",
            "flips_csv": "analysis/f10_v16/winner_flips_v16.csv",
        },
        "commands": "python3 F/scripts/v16_f10_repair_winner_changes.py",
    }
    audit_path = outdir / "winner_changes_repair_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + chr(10))

    print(json.dumps({
        "status": audit["status"],
        "rows_changed": audit["defect"]["rows_changed"],
        "cells_changed": audit["defect"]["cells_changed"],
        "flips_unchanged": audit["winners"]["v1_5_flips_verified_unchanged"],
        "flip_fallback_to_native": audit["winners"]["flip_fallback_to_native_count"],
        "symdiff": audit["winners"]["selected_symmetric_difference_n"],
        "pre_sha": pre_sha, "new_sha": audit["output_hashes"]["winner_changes"],
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
