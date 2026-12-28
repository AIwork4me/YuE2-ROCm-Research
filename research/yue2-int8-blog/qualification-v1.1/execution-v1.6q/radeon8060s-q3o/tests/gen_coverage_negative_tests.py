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

    def run(name, expect_full, mutate, lengths=False):
        rows, _, reg = T._registry(audio_lengths=lengths)
        recs = {r["id"]: T._receipt(r) for r in rows}
        mutate(reg, recs)
        cov = rv.validate_receipts(recs, reg, T.ENGINES)
        ok = cov["coverage_full"] is expect_full
        scenarios.append({"scenario": name, "expected_coverage_full": expect_full, "coverage_full": cov["coverage_full"],
                          "valid_complete": cov["valid_complete"], "missing": len(cov["missing"]), "invalid_receipts": len(cov["invalid"]),
                          "single_engine_fingerprint": cov["single_engine_fingerprint"], "single_runtime_fingerprint": cov["single_runtime_fingerprint"],
                          "engine_variants_seen": cov["engine_variants_seen"],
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
    # ---- R3 (mission R3 §8): five further negatives that MUST be refused ----
    def no_secs(reg, recs):
        rid = next(iter(recs)); recs[rid]["result"]["q3o"].pop("input_audio_seconds"); recs[rid]["result_sha256"] = rv.object_hash(recs[rid]["result"])
    run("r3_missing_input_audio_seconds", False, no_secs)
    def excerpt(reg, recs):
        rid = next(iter(recs)); q = recs[rid]["result"]["q3o"]
        q.update({"input_samples": 16000, "feature_frames": 100, "input_audio_seconds": 1.0, "pcm_sha256": ["d" * 64]})
        recs[rid]["result_sha256"] = rv.object_hash(recs[rid]["result"])
    run("r3_one_second_self_consistent_input", False, excerpt, lengths=True)
    def minus99(reg, recs):
        rid = next(iter(recs)); q = recs[rid]["result"]["q3o"]
        q["dimensions"]["vocal_timbre"]["score"] = -99; q["dimensions"]["vocal_timbre"]["score_for_overall"] = 4
        recs[rid]["result_sha256"] = rv.object_hash(recs[rid]["result"])
    run("r3_dimension_score_minus99", False, minus99)
    def empty_j(reg, recs):
        rid = next(iter(recs)); recs[rid]["result"]["q3o"]["raw_judgement"] = {}; recs[rid]["result_sha256"] = rv.object_hash(recs[rid]["result"])
    run("r3_empty_judgement", False, empty_j)
    def mixed_fp(reg, recs):
        for i, rid in enumerate(sorted(recs)):
            if i % 2:
                recs[rid]["result"]["q3o"]["runtime_fingerprint_sha256"] = "b" * 64; recs[rid]["result_sha256"] = rv.object_hash(recs[rid]["result"])
    run("r3_mixed_runtime_fingerprints", False, mixed_fp)
    run("384_genuinely_valid", True, lambda reg, recs: None)

    all_met = all(s["expectation_met"] for s in scenarios)
    rep = {"schema": "yue2-v16q-q3o-coverage-negative-tests/2", "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "predicate": "q3o_receipt_validation.validate_q3o_receipt / validate_receipts (the ONLY counter used by the supervisor, resume, progress and acceptance)",
           "rule": "not_applicable is never a valid score; coverage_full requires all 384 valid, every slot unique and preregistered, identity/SHA/model/engine bound, one engine variant, one runtime fingerprint, platform canary passed, legal dimensions with a reproducible total, input bound to the independently decoded full-song length",
           "scenarios": scenarios, "all_expectations_met": all_met,
           "first_eight_refused": all(not s["coverage_full"] for s in scenarios[:8]), "r3_five_refused": all(not s["coverage_full"] for s in scenarios[8:13]),
           "last_accepted": scenarios[13]["coverage_full"]}
    out = Path(__file__).resolve().parents[1] / "Q3O_COVERAGE_NEGATIVE_TESTS.json"
    out.write_bytes(json.dumps(rep, indent=1).encode("utf-8"))
    print(json.dumps({"all_expectations_met": all_met, "first_eight_refused": rep["first_eight_refused"], "r3_five_refused": rep["r3_five_refused"], "last_accepted": rep["last_accepted"],
                      "per_scenario": {s["scenario"]: s["coverage_full"] for s in scenarios}}, indent=1))
    return 0 if all_met else 1


if __name__ == "__main__":
    raise SystemExit(main())
