#!/usr/bin/env python3
"""RC7.1 M8.1 — Build the official evaluation inputs from a fresh campaign.

Writes the official `evaluation_inputs.jsonl` (path format consumed by
wsb_eval.prepare_inputs):
  {"prompt_index": i, "candidate_index": j, "seed": <official seed>,
   "path": "songs/<id>"}
relative to the campaign run dir. Every candidate receipt must be
status=complete with a matching result identity (fail-closed: the official
prepare_inputs then re-verifies bundle, request/seed/protocol match and the
scoring-VAE binding, and encodes the official MP3).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True,
                    help="evaluation root (the manifest is ALSO written into "
                         "the campaign dir; --out receives a copy)")
    ap.add_argument("--expected", type=int, default=384,
                    help="384 = formal campaign; 40 = one M6 pilot arm")
    a = ap.parse_args()

    receipts = sorted((a.campaign / "receipts").glob("wsb_*.json"))
    if len(receipts) != a.expected:
        print(f"FATAL: expected {a.expected} receipts, found {len(receipts)}")
        return 1
    entries = []
    bad = []
    for rp in receipts:
        r = json.loads(rp.read_text())
        if r.get("status") != "complete":
            bad.append((r["candidate_id"], "receipt not complete"))
            continue
        cand = a.campaign / "songs" / r["candidate_id"]
        res = cand / "result.json"
        if not res.is_file():
            bad.append((r["candidate_id"], "result.json missing"))
            continue
        resj = json.loads(res.read_text())
        if resj.get("identity") != r.get("result_identity"):
            bad.append((r["candidate_id"], "result identity mismatch"))
            continue
        entries.append({
            "prompt_index": r["prompt_index"],
            "candidate_index": r["candidate_index"],
            "seed": r["seed"],
            "path": f"songs/{r['candidate_id']}",
        })
    if bad:
        print(f"FATAL: {len(bad)} incomplete candidates:")
        for cid, why in bad[:10]:
            print(" ", cid, why)
        return 1
    entries.sort(key=lambda e: (e["prompt_index"], e["candidate_index"]))
    text = "".join(json.dumps(e) + "\n" for e in entries)
    dst = a.campaign / "evaluation_inputs.jsonl"
    if dst.is_file():
        if dst.read_text() != text:
            print("FATAL: existing evaluation_inputs.jsonl differs (no rewrite)")
            return 3
    else:
        dst.write_text(text)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "evaluation_inputs.jsonl.path").write_text(text)
    print(json.dumps({"entries": len(entries), "manifest": str(dst)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
