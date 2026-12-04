#!/usr/bin/env python3
"""Validate the clean RC807-R numeric projection; no GPU or raw text needed."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "reports/rc807-r"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return isinstance(a, (int, float)) and not isinstance(a, bool) and math.isfinite(a) and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def nonnegative_int(x):
    return type(x) is int and x >= 0


def sha(value, n):
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{n}}}", value) is not None


def check_source(s):
    require(set(s) == {"commit", "source_path", "git_blob_sha"}, "source schema")
    require(sha(s["commit"], 40) and sha(s["git_blob_sha"], 40), "source hashes")
    require(isinstance(s["source_path"], str) and s["source_path"].endswith((".json", ".jsonl", ".csv")), "source path")


PER_KEYS = {"reference_phoneme_count", "edits", "per", "selected_asr_repeat",
            "repeats", "first_pass_edits", "first_pass_per", "asr_truncated"}
CANDIDATE_KEYS = {"id", "prompt_index", "candidate_index", "audio_sha256", "scorer_identity_hash"}
REPEAT_KEYS = {"repeat", "edits", "per", "hypothesis_phoneme_count", "truncated"}


def check_per(row, candidate=False):
    require(set(row) == PER_KEYS | (CANDIDATE_KEYS if candidate else set()), "PER field allowlist")
    n = row["reference_phoneme_count"]
    require(nonnegative_int(n) and n > 0, "reference count")
    require(nonnegative_int(row["edits"]) and close(row["per"], row["edits"]/n), "PER ratio")
    require(nonnegative_int(row["first_pass_edits"]) and close(row["first_pass_per"], row["first_pass_edits"]/n), "first PER ratio")
    require(type(row["asr_truncated"]) is bool, "ASR truncation flag")
    repeats = row["repeats"]
    require(isinstance(repeats, list) and len(repeats) == 4, "four repeats")
    require(all(set(r) == REPEAT_KEYS for r in repeats), "repeat field allowlist")
    require(all(nonnegative_int(r["repeat"]) and nonnegative_int(r["edits"]) and nonnegative_int(r["hypothesis_phoneme_count"]) and type(r["truncated"]) is bool and close(r["per"], r["edits"]/n) for r in repeats), "repeat values")
    require(sorted(r["repeat"] for r in repeats) == [0,1,2,3], "repeat roster")
    by_id = {r["repeat"]: r for r in repeats}
    chosen = row["selected_asr_repeat"]
    require(nonnegative_int(chosen) and chosen in by_id and by_id[chosen]["edits"] == row["edits"], "selected repeat identity")
    require(by_id[0]["edits"] == row["first_pass_edits"], "first repeat identity")
    if candidate:
        require(nonnegative_int(row["prompt_index"]) and row["candidate_index"] in (0,1), "candidate identity")
        require(re.fullmatch(r"wsb_\d{3}_r[01]_s\d+", row["id"]) is not None, "candidate ID")
        require(sha(row["audio_sha256"], 64) and sha(row["scorer_identity_hash"], 64), "candidate hashes")
    return by_id[chosen]


def metric(rows):
    edits = sum(r["edits"] for r in rows)
    count = sum(r["reference_phoneme_count"] for r in rows)
    return {"n": len(rows), "edits": edits, "reference_phoneme_count": count,
            "micro_per": edits/count, "macro_per": sum(r["per"] for r in rows)/len(rows)}


def verify_pilot(p):
    for source in p["sources"]:
        check_source(source)
    rows = p["rows"]
    require(len(rows) == 8 and len({r["id"] for r in rows}) == 8, "pilot roster")
    repeat = {r["id"]: check_per(r, True) for r in rows}
    groups = {i: [r for r in rows if r["prompt_index"] == i] for i in range(4)}
    require(all(sorted(r["candidate_index"] for r in g) == [0,1] for g in groups.values()), "candidate groups")
    selected = [min(g, key=lambda r: (r["per"], r["edits"], abs(repeat[r["id"]]["hypothesis_phoneme_count"]-r["reference_phoneme_count"]), r["candidate_index"])) for g in groups.values()]
    require([r["id"] for r in selected] == p["selected_ids"], "official selection mismatch")
    for key, vals in (("unselected", rows), ("selected", selected)):
        expected = metric(vals)
        require(set(p[key]) == set(expected) and all(close(p[key][k], v) for k,v in expected.items()), "aggregate mismatch")
    return metric(selected)


def verify_cause(c):
    check_source(c["source"])
    require(all(sha(v,64) for v in c["audio_sha256"].values()), "audio hash")
    for batch in ("batch1", "batch2"):
        for arm in ("a0","b0"):
            check_per(c[batch][arm])
    check_per(c["historical_control"])
    require(all(close(c["batch1"][a]["per"], c["batch2"][a]["per"]) for a in ("a0","b0")), "batch PER")
    require(close(c["historical_control"]["per"], c["historical_control_expected_per"]), "historical control")
    require(c["g30"] == "PARTIAL_5_OF_6", "causal scope")


def verify_trace(t):
    require({a["arm"] for a in t["arms"]} == {"A0","B3"}, "trace arms")
    for a in t["arms"]:
        check_source(a["source"])
        expected = {"A0": (1499,4861), "B3": (1471,3843)}[a["arm"]]
        require((a["abc_tokens"], a["semantic_tokens"]) == expected and a["steps"] == sum(expected), "arm token identity")
        require(a["kernel_busy_union_seconds"] is None and a["physical_memory_bandwidth"] is None, "raw-trace inference unsupported")
        require(close(a["summed_kernel_time_over_window"], a["summed_kernel_seconds"]/a["window_seconds"]), "summed fraction")
        for k in a["kernels"]:
            require(close(k["per_token_us_corrected"], k["total_gpu_ms"]*1000/a["steps"]), "trace normalization")


def verify_song(s):
    for source in s["sources"]:
        check_source(source)
    require(len(s["slots"]) == 8 and len({v["slot"] for v in s["slots"]}) == 8, "registered slots")
    require(len(s["attempts"]) == 22 and len({(v["slot"],v["attempt"]) for v in s["attempts"]}) == 22, "attempt identities")
    for t in s["targets"]:
        rows = []
        for slot in s["slots"]:
            if slot["target_seconds"] != t["target_seconds"]:
                continue
            group = sorted((v for v in s["attempts"] if v["slot"] == slot["slot"]), key=lambda v:v["attempt"])
            require(group and [v["attempt"] for v in group] == list(range(len(group))), "missing attempt")
            require(all(v["target_seconds"] == slot["target_seconds"] and v["tolerance_seconds"] == slot["tolerance_seconds"] and v["seed"] == slot["seed"]+100*v["attempt"] and type(v["reported_hit"]) is bool and type(v["semantic_eos_reported"]) is bool for v in group), "attempt contract")
            require(group[-1]["reported_hit"] or not any(v["reported_hit"] for v in group), "stop-on-hit")
            rows.append(group)
        require(t["registered_slots"] == len(rows) and t["reported_first_hits"] == sum(g[0]["reported_hit"] for g in rows) and t["reported_any_hits"] == sum(any(v["reported_hit"] for v in g) for g in rows), "song hit accounting")
        count = sum(map(len, rows))
        require(t["attempt_count"] == count and close(t["mean_attempts"], count/len(rows)), "attempt accounting")
    require(sum(t["attempt_count"] for t in s["targets"]) == 22, "target coverage")
    require(s["available_timing_receipts"] == 8 and s["full_attempt_cost_status"] == "NOT_ESTIMABLE_MISSING_TIMINGS", "cost coverage")
    require(s["dual_eos_status"] == "NOT_REVERIFIED_RAW_RECEIPTS_REQUIRED", "EOS scope")


def verify(directory=DIRECTORY):
    def load(name):
        return json.loads((directory/name).read_text(encoding="utf-8"))
    selected = verify_pilot(load("G03_PER_NUMERIC.json"))
    five = load("LEVEL1_FIVE_METRIC.json")
    check_source(five["source"])
    require(five["selected_count"] == 4 and close(five["per_macro"], selected["macro_per"]) and close(five["per_micro"], selected["micro_per"]), "five-metric linkage")
    verify_cause(load("CAUSE_PER_NUMERIC.json"))
    verify_trace(load("TRACE_AGGREGATE_CORRECTION.json"))
    verify_song(load("SONG_ATTEMPT_RECONCILIATION.json"))
    return {"verdict": "PASS_NUMERIC_PROJECTION", "scope": "published CPU arithmetic only"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, default=DIRECTORY)
    print(json.dumps(verify(parser.parse_args().directory), indent=2))
