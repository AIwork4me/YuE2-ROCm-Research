#!/usr/bin/env python3
"""Generate Q3O_COVERAGE_NEGATIVE_TESTS.json: the nine acceptance scenarios run through the single
validity predicate (q3o_receipt_validation.validate_receipts), recorded as structured evidence.

The first eight MUST be refused full acceptance (coverage_full = false); the ninth (384 genuinely valid)
must be accepted. Exit 1 if any expectation is violated."""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import test_q3o_receipt_validation as T  # noqa: E402
import q3o_receipt_validation as rv  # noqa: E402


def main() -> int:
    scenarios = []

    def run(name, expect_full, mutate):
        reg, recs = T._all_valid()
        mutate(reg, recs)
        cov = rv.validate_receipts(recs, reg, T.ENGINES)
        ok = cov["coverage_full"] is expect_full
        scenarios.append({"scenario": name, "expected_coverage_full": expect_full, "coverage_full": cov["coverage_full"],
                          "valid_complete": cov["valid_complete"], "missing": len(cov["missing"]), "invalid_receipts": len(cov["invalid"]),
                          "single_engine_fingerprint": cov["single_engine_fingerprint"], "engine_variants_seen": cov["engine_variants_seen"],
                          "first_invalid_reasons": next(iter(cov["invalid"].values()), [])[:3], "expectation_met": ok})
        return ok

    def all_na(reg, recs):
        for rec in recs.values():
            rec["result"]["status"] = "not_applicable"; rec["result"]["scores"]["q3o"] = None
            rec["result_sha256"] = rv.object_hash(rec["result"])
    run("384_not_applicable", False, all_na)
    run("383_valid_plus_1_missing", False, lambda reg, recs: recs.pop("wsb_191_r1_s831384"))
    def dup(reg, recs): recs["wsb_191_r1_s831384"] = copy.deepcopy(recs["wsb_000_r0_s831001"])
    run("383_valid_plus_1_duplicate", False, dup)
    def wrong_sha(reg, recs):
        rows, _, _ = T._registry(); bad = copy.deepcopy(rows[7]); bad["audio_sha256"] = "a" * 64; recs[rows[7]["id"]] = T._receipt(bad)
    run("383_valid_plus_1_wrong_sha", False, wrong_sha)
    def nan(reg, recs):
        rid = next(iter(recs)); recs[rid]["result"]["scores"]["q3o"] = float("nan"); recs[rid]["result_sha256"] = "unhashable"
    run("383_valid_plus_1_nan", False, nan)
    def trunc(reg, recs):
        rid = next(iter(recs)); recs[rid]["result"]["q3o"].update({"finish_reason": "length", "generated_tokens": 1024})
        recs[rid]["result_sha256"] = rv.object_hash(recs[rid]["result"])
    run("383_valid_plus_1_truncated", False, trunc)
    def illegal(reg, recs):
        rid = next(iter(recs)); recs[rid]["result"]["q3o"]["invalid_score_count"] = 1; recs[rid]["result_sha256"] = rv.object_hash(recs[rid]["result"])
    run("383_valid_plus_1_illegal_sub_item", False, illegal)
    def mixed(reg, recs):
        for i, rid in enumerate(sorted(recs)):
            if i % 2:
                recs[rid]["result"]["q3o"]["engine_variant"] = "ROCM_PORTED_Q3O_SDPA_OFFLOAD_V1+HYBRID_DISK"; recs[rid]["result_sha256"] = rv.object_hash(recs[rid]["result"])
    run("mixed_engine_fingerprints", False, mixed)
    run("384_genuinely_valid", True, lambda reg, recs: None)

    all_met = all(s["expectation_met"] for s in scenarios)
    rep = {"schema": "yue2-v16q-q3o-coverage-negative-tests/1", "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "predicate": "q3o_receipt_validation.validate_q3o_receipt / validate_receipts (the ONLY counter used by the supervisor, resume, progress and acceptance)",
           "rule": "not_applicable is never a valid score; coverage_full requires all 384 valid, every slot unique and preregistered, identity/SHA/model/engine bound, one engine variant",
           "scenarios": scenarios, "all_expectations_met": all_met,
           "first_eight_refused": all(not s["coverage_full"] for s in scenarios[:8]), "ninth_accepted": scenarios[8]["coverage_full"]}
    out = Path(__file__).resolve().parents[1] / "Q3O_COVERAGE_NEGATIVE_TESTS.json"
    out.write_bytes(json.dumps(rep, indent=1).encode("utf-8"))
    print(json.dumps({"all_expectations_met": all_met, "first_eight_refused": rep["first_eight_refused"], "ninth_accepted": rep["ninth_accepted"],
                      "per_scenario": {s["scenario"]: s["coverage_full"] for s in scenarios}}, indent=1))
    return 0 if all_met else 1


if __name__ == "__main__":
    raise SystemExit(main())
