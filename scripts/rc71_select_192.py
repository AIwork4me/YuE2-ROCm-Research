#!/usr/bin/env python3
"""RC7.1 M8.2 — Official best-of-2 selection from the fresh PER results.

Official ordering key (generation_protocol.json selection.YuE2.keys):
  1. minimum candidate PER
  2. minimum edits
  3. minimum absolute hypothesis/reference phoneme-count difference
  4. minimum candidate_index
Inputs: per_full/rows.jsonl (384 rows from the official scorer).
Output: rc7_1_selected_192_manifest.json binding run id, generation identity,
PER evaluator identity, per-candidate audio sha256, the selection rule, and
the sha256 of the complete 384-row PER receipts file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--expected", type=int, default=384)
    a = ap.parse_args()

    rows_path = a.out / "per_full" / "rows.jsonl"
    rows = [json.loads(l) for l in rows_path.read_text().splitlines() if l.strip()]
    if len(rows) != a.expected:
        print(f"FATAL: expected {a.expected} PER rows, found {len(rows)}")
        return 1

    run_cfg = json.loads((a.campaign / "run_config.json").read_text())
    inputs = [json.loads(l) for l in
              (a.out / "per_manifest.jsonl").read_text().splitlines()
              if l.strip()]
    by_id = {r["id"]: r for r in inputs}

    # group by prompt; each group must have exactly the 2 official candidates
    groups = {}
    for r in rows:
        groups.setdefault(r["prompt_index"], []).append(r)
    n_groups = a.expected // 2
    if len(groups) != n_groups:
        print(f"FATAL: expected {n_groups} prompt groups, found {len(groups)}")
        return 1

    selected = []
    for pi in sorted(groups):
        grp = sorted(groups[pi], key=lambda r: r["candidate_index"])
        if len(grp) != 2 or [g["candidate_index"] for g in grp] != [0, 1]:
            print(f"FATAL: group {pi} does not have candidates [0, 1]")
            return 1
        def key(r):
            rp = r.get("reference_phonemes") or r.get("reference_phoneme_count")
            hp = r.get("hypothesis_phonemes") or r.get("hypothesis_phoneme_count")
            diff = abs((hp or 0) - (rp or 0))
            return (r["per"], r["edits"], diff, r["candidate_index"])
        win = min(grp, key=key)
        cand = {
            "id": win["id"],
            "prompt_index": win["prompt_index"],
            "candidate_index": win["candidate_index"],
            "seed": win.get("seed") or by_id[win["id"]].get("seed"),
            "per": win["per"],
            "edits": win["edits"],
            "reference_phonemes": win.get("reference_phonemes"),
            "runner_up_id": [g["id"] for g in grp if g["id"] != win["id"]][0],
            "runner_up_per": [g["per"] for g in grp if g["id"] != win["id"]][0],
            "audio_sha256": by_id[win["id"]]["audio_sha256"],
            "source_audio_sha256": by_id[win["id"]].get("source_audio_sha256"),
        }
        selected.append(cand)

    manifest = {
        "schema": "rc71/selected_192_manifest/1",
        "run_id": run_cfg["run_id"],
        "generation_identity_sha256": run_cfg["generation_identity_sha256"],
        "per_receipts_sha256": hashlib.sha256(rows_path.read_bytes()).hexdigest(),
        "per_rows_path": str(rows_path),
        "selection_rule": ("official generation_protocol.json selection.YuE2: "
                           "min PER, min edits, min |hyp-ref phoneme diff|, "
                           "min candidate_index"),
        "candidates": selected,
        "count": len(selected),
    }
    if len(selected) != n_groups:
        print(f"FATAL: selected {len(selected)} != {n_groups}")
        return 1
    out = a.out / "rc7_1_selected_192_manifest.json"
    out.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    micro_num = sum(c["edits"] for c in selected)
    micro_den = sum(c["reference_phonemes"] for c in selected
                    if c["reference_phonemes"])
    print(json.dumps({"selected": len(selected), "out": str(out),
                      "selected_micro_per_preview":
                          round(micro_num / micro_den, 6) if micro_den else None},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
