#!/usr/bin/env python3
"""RC807-R duration accounting on normalized authorized attempt receipts.

The caller must bind normalized fields to original result/receipt artifacts.
The CLI verifies the referenced raw receipt bytes, but is not an attestation
of normalization or raw audio. Never turns missing rows/timing into success.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def require(ok, why):
    if not ok:
        raise ValueError(why)


def valid_number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def analyze(plan, attempts, *, attempt_stride=100):
    require(type(attempt_stride) is int and attempt_stride > 0, "attempt stride")
    slots = {s["slot"]: s for s in plan["slots"]}
    require(len(slots) == len(plan["slots"]) and bool(slots), "duplicate/empty registered slots")
    targets = {t["target"]: t for t in plan["targets"]}
    require(len(targets) == len(plan["targets"]), "duplicate targets")
    by_slot = {s: {} for s in slots}
    for row in attempts:
        slot = row["slot"]
        require(slot in slots and type(row["attempt"]) is int and row["attempt"] >= 0, "unknown attempt identity")
        attempt = row["attempt"]
        require(attempt not in by_slot[slot], "duplicate attempt identity")
        require(row["seed"] == slots[slot]["seed"] + attempt_stride * attempt, "attempt seed mismatch")
        require(row["status"] in {"complete","failed","cancelled","timeout","missing"}, "unknown status")
        require(all(type(row[k]) is bool for k in ("abc_eos","semantic_eos","truncated")), "invalid EOS flags")
        duration = row["duration_seconds"]
        require(duration is None or valid_number(duration), "invalid duration")
        require(row["status"] != "complete" or duration is not None, "complete row missing duration")
        for key in ("server_inference_seconds","client_e2e_seconds"):
            require(row[key] is None or valid_number(row[key]), "invalid timing")
        natural = row["status"] == "complete" and row["abc_eos"] and row["semantic_eos"] and not row["truncated"]
        hit = natural and abs(duration - slots[slot]["target"]) <= slots[slot]["tol"]
        by_slot[slot][attempt] = {**row, "natural": natural, "hit": hit}
    results = []
    for target, contract in sorted(targets.items()):
        group = [s for s in slots.values() if s["target"] == target]
        require(group and all(s["tol"] == contract["tol"] for s in group), "target roster mismatch")
        groups = [by_slot[s["slot"]] for s in group]
        rows = [r for g in groups for r in g.values()]
        gaps = sum(max(g)+1-len(g) for g in groups if g)
        missing = sum(not g for g in groups)
        stop_violations = sum(any(r["hit"] and idx < max(g) for idx,r in g.items()) for g in groups if g)
        cost = {}
        for key in ("server_inference_seconds", "client_e2e_seconds"):
            values = [r[key] for r in rows if r[key] is not None]
            cost[key] = {"observed_receipts": len(values), "partial_sum": sum(values),
                         "complete_sum": sum(values) if len(values) == len(rows) and not gaps and not missing else None}
        n = len(group)
        results.append({"target_seconds": target, "registered_slots": n,
                        "observed_slots": n-missing, "missing_slots": missing,
                        "missing_intermediate_attempts": gaps, "attempt_count": len(rows),
                        "first_attempt_hits": sum(g.get(0,{}).get("hit",False) for g in groups),
                        "any_attempt_hits": sum(any(r["hit"] for r in g.values()) for g in groups),
                        "first_attempt_hit_rate": sum(g.get(0,{}).get("hit",False) for g in groups)/n,
                        "any_attempt_hit_rate": sum(any(r["hit"] for r in g.values()) for g in groups)/n,
                        "natural_attempts": sum(r["natural"] for r in rows),
                        "registered_max_total_requests": contract["max_total_requests"],
                        "budget_exceeded": len(rows) > contract["max_total_requests"],
                        "stop_on_hit_violations": stop_violations, "cost": cost})
    require(sum(x["registered_slots"] for x in results) == len(slots), "unregistered target")
    return {"schema":"rc807r-duration-accounting/1",
            "scope":"normalized receipt accounting; absent attempts are not successful; no product qualification",
            "targets":results}


def main():
    p = argparse.ArgumentParser()
    for name in ("plan","attempts","out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--attempt-stride", type=int, default=100)
    args = p.parse_args()
    rows = []
    seen_hash = set()
    for line in args.attempts.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        receipt = Path(row["receipt_path"])
        digest = hashlib.sha256(receipt.read_bytes()).hexdigest()
        require(digest == row["receipt_sha256"] and digest not in seen_hash, "stale, mismatched or duplicated raw receipt")
        seen_hash.add(digest)
        rows.append(row)
    result = analyze(json.loads(args.plan.read_text()), rows, attempt_stride=args.attempt_stride)
    result["source_receipt_count"] = len(seen_hash)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
