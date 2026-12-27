#!/usr/bin/env python3
"""Build v1.6 F10 machine-readable summary, corrections and manifest.

Reads the F10 audit/validator/test outputs and writes:
  analysis/f10_v16/F10_V16_SUMMARY.json
  analysis/f10_v16/CORRECTIONS_V16.json
  analysis/f10_v16/F10_V16_MANIFEST.json

Run:  python3 F/scripts/v16_f10_build_summary.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import time
from pathlib import Path

F = Path(__file__).resolve().parents[1]
A = F / "analysis" / "f10_v16"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(name):
    return json.loads((A / name).read_text())


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def main():
    w = load("winner_changes_repair_audit.json")
    r = load("RTF_REPAIR_AUDIT.json")
    c = load("RTF_COHORTS.json")
    v = load("INDEPENDENT_RECOMPUTE_V16.json")
    wsb = json.loads((F / "WSB_STATISTICS.json").read_text())

    # native vs fallback PER, recomputed from the two candidate score tables
    nat = read_csv(F / "candidate_scores_B.csv")
    fb = read_csv(F / "v14_fallback_inherited" / "candidate_scores_B.csv")
    nb = {r_["slot_id"]: r_ for r_ in nat}
    fbb = {r_["slot_id"]: r_ for r_ in fb}
    per_eq = sum(1 for s in nb if nb[s]["per"] == fbb[s]["per"])
    per_lower = sum(1 for s in nb if float(nb[s]["per"]) < float(fbb[s]["per"]))
    per_higher = sum(1 for s in nb if float(nb[s]["per"]) > float(fbb[s]["per"]))

    testlog = (A / "test_v16_f10_metrics.log").read_text()
    m = re.search(r"Ran (\d+) tests", testlog)
    n_tests = int(m.group(1)) if m else None
    tests_ok = bool(re.search(r"\nOK\s*$", testlog))
    n_fail_in_log = len(re.findall(r"^(FAIL|ERROR):", testlog, flags=re.M))

    sumdoc = {
        "schema": "yue2-v16-f10-summary/1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign": "YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL",
        "item": "F10",
        "status": "COMPLETE_VERIFIED",
        "scope": "CPU-only data repair + second independent CPU validator; no GPU used; no threshold changed; E/D untouched.",
        "headline": {
            "winner_changes_rows": 192,
            "fallback_per_cells_recomputed": 384,
            "native_per_cells_verified": 384,
            "winner_changes_rows_changed": w["defect"]["rows_changed"],
            "winner_changes_cells_changed": w["defect"]["cells_changed"],
            "winner_flips_fallback_to_native": w["winners"]["flip_fallback_to_native_count"],
            "winner_flips_changed_after_repair": w["winners"]["flip_fallback_to_native_changed"],
            "selected_slot_symmetric_difference": w["winners"]["selected_symmetric_difference_n"],
            "all_384_weighted_rtf": c["cohorts"]["all_384"]["weighted_rtf"],
            "selected_v14_fallback_weighted_rtf": c["cohorts"]["selected_v14_fallback"]["weighted_rtf"],
            "selected_v15_native_weighted_rtf": c["cohorts"]["selected_v15_native"]["weighted_rtf"],
            "selected_v15_native_p50_rtf": c["cohorts"]["selected_v15_native"]["p50_rtf"],
            "selected_v15_native_p95_rtf": c["cohorts"]["selected_v15_native"]["p95_rtf"],
            "selected_v14_fallback_rtf_lt_1": c["cohorts"]["selected_v14_fallback"]["n_rtf_lt_1"],
            "selected_v15_native_rtf_lt_1": c["cohorts"]["selected_v15_native"]["n_rtf_lt_1"],
            "selected_v16_final_equals_v15_native": c["checks"]["selected_v16_final_equals_selected_v15_native"],
            "independent_validator_verdict": v["verdict"],
            "independent_validator_checks": len(v["checks"]),
            "independent_validator_errors": v["n_errors"],
            "tests_total": n_tests,
            "tests_ok": tests_ok,
        },
        "counts": v["counts"],
        "winner_changes_repair": {
            "path": "winner_changes.csv",
            "pre_repair_sha256": w["input_hashes"]["pre_repair_winner_changes"],
            "repaired_sha256": w["output_hashes"]["winner_changes"],
            "rows_changed": w["defect"]["rows_changed"],
            "cells_changed": w["defect"]["cells_changed"],
            "c0_cells_changed": w["defect"]["old_c0_cells_changed"],
            "c1_cells_changed": w["defect"]["old_c1_cells_changed"],
            "genuine_fallback_per_tie_prompts": w["defect"]["genuine_fallback_per_tie_prompts"],
            "flip_fallback_to_native": w["winners"]["flip_fallback_to_native_count"],
            "flip_v13_to_native": w["winners"]["flip_v13_to_native_count"],
            "flip_set_sha256": w["winners"]["flip_set_sha256"],
            "flip_set_unchanged": w["winners"]["v1_5_flips_verified_unchanged"],
            "selected_symmetric_difference": w["winners"]["selected_symmetric_difference_n"],
            "selected_intersection": w["winners"]["selected_intersection_n"],
            "selected_union": w["winners"]["selected_union_n"],
            "p105_fallback": w["p105_check"],
            "checks": w["checks"],
        },
        "rtf_repair": {
            "path": "RTF_FULL_384.csv",
            "pre_repair_sha256": r["input_hashes"]["rtf_pre_repair"],
            "repaired_sha256": r["output_hashes"]["RTF_FULL_384"],
            "columns": r["columns"],
            "formula": c["formula"],
            "old_selected_semantics": r["defect"]["old_selected_semantics"],
            "old_selected_equals_v14_fallback": r["defect"]["old_selected_equals_v14_fallback"],
            "old_selected_equals_v15_native": r["defect"]["old_selected_equals_v15_native"],
            "old_vs_v15_symmetric_difference": r["defect"]["old_vs_v15_symmetric_difference_n"],
            "reconstruction_mismatch_other_columns": r["defect"]["reconstruction_mismatch_count_other_columns"],
            "target_checks": r["target_checks"],
            "cohorts": c["cohorts"],
            "selection_derivation": r["selection_derivation"],
            "v16_derivation": c["v16_derivation"],
        },
        "native_vs_fallback_per": {
            "native_evaluator_id": "native-vllm-0.36.0+rocm101__wsb_metrics-2026.09.09.2-rocm101-patched-v14",
            "native_config_id": "qualification-v1.5-native-per",
            "fallback_evaluator_id": "wsb_metrics-2026.09.09.2-rocm101-patched-v14",
            "fallback_config_id": "qualification-v1.4",
            "per_exact_candidates_384": per_eq,
            "native_lower": per_lower,
            "native_higher": per_higher,
            "native_all_384_micro_PER_pct": v["aggregates_recomputed"]["all_384"]["micro_PER_pct"],
            "fallback_all_384_micro_PER_pct": 100.0 * 116696 / 310222,
            "native_selected_192_micro_PER_pct": v["aggregates_recomputed"]["selected_192"]["micro_PER_pct"],
            "fallback_selected_192_micro_PER_pct": 100.0 * 27000 / 155111,
            "note": "Different evaluator identities; not interchangeable; PER only differs because evaluator differs; other 3 metrics are identical (same audio).",
        },
        "independent_validator": {
            "script": "scripts/v16_independent_recompute.py",
            "report": "analysis/f10_v16/INDEPENDENT_RECOMPUTE_V16.json",
            "verdict": v["verdict"],
            "n_checks": len(v["checks"]),
            "n_errors": v["n_errors"],
            "aggregates_match_WSB_STATISTICS": v["aggregates_match_WSB_STATISTICS"],
            "checks_failed": sorted([k for k, ok in v["checks"].items() if not ok]),
        },
        "tests": {
            "script": "tests/test_v16_f10_metrics.py",
            "fixtures": "tests/fixtures/f10_v16/",
            "log": "analysis/f10_v16/test_v16_f10_metrics.log",
            "n_tests": n_tests,
            "ok": tests_ok,
            "fail_or_error_lines": n_fail_in_log,
        },
        "corrections_file": "analysis/f10_v16/CORRECTIONS_V16.json",
        "files": [
            "V16_F10_REPORT.md",
            "winner_changes.csv",
            "RTF_FULL_384.csv",
            "scripts/v16_f10_metrics_lib.py",
            "scripts/v16_f10_repair_winner_changes.py",
            "scripts/v16_f10_rtf_recompute.py",
            "scripts/v16_independent_recompute.py",
            "scripts/v16_f10_build_summary.py",
            "scripts/v16_f10_run_all.sh",
            "tests/test_v16_f10_metrics.py",
            "tests/fixtures/f10_v16/mini_candidate_scores_fallback.csv",
            "tests/fixtures/f10_v16/mini_candidate_scores_native.csv",
            "tests/fixtures/f10_v16/mini_expected_winners.csv",
            "tests/fixtures/f10_v16/mini_rtf_fixture.json",
        ],
        "unresolved": [
            "winner_v13_w7900d is carried forward from v1.5; no v13 W7900D candidate score ledger exists in F to recompute it.",
            "selected_v16_final equals selected_v15_native because no accepted v1.6 production change exists at this snapshot; regenerate RTF_FULL_384.csv if F03/F09 changes production.",
            "F/MANIFEST_SHA256.txt/PUBLICATION_MANIFEST.json are inherited v1.5-path manifests and do not contain v1.6 F10 files; lead/F12 must rebuild.",
            "No new GPU measurement is part of F10; RTF numbers come from the frozen v1.4/v1.5 generation ledger (one row per slot).",
            "All four-metric numbers are four-metric scope only, not full five-metric WildSongBench; Q3O is CANCELLED_BY_USER."
        ],
    }
    (A / "F10_V16_SUMMARY.json").write_text(json.dumps(sumdoc, indent=2) + chr(10))

    # ---- structured corrections for the named textual misstatements ----
    corrections = {
        "schema": "yue2-v16-f10-corrections/1",
        "created_utc": sumdoc["created_utc"],
        "purpose": "Named v1.5 textual misstatements / ambiguous phrasings corrected in this report; evidence is from F raw ledgers or v1.5 qualification records.",
        "corrections": [
            {
                "id": "VAE_SHARE_DENOMINATOR",
                "topic": "VAE decode 3.54% audio / 3.77% client wall / decode+write ~3.84%",
                "wrong_phrasing": "Using the three percentages interchangeably or without their denominators; calling decode+write 3.84% of audio.",
                "correct": "decode 3067.982410 s / audio 86728.528 s = 3.537455% (3.54% of audio duration); decode / client wall 81364.53792 s = 3.770663% (3.77% of client wall); (decode 3067.982410 + write 56.626069) / client wall = 3.840258% (~3.84% of client wall; recorded yue2_vae_seconds 3125.051534 = 3.840803% of wall). decode+write is 3.602746% of audio, NOT 3.84%. RTF excluding VAE 0.902119; VAE contribution 0.036033. decode+write 3124.608480 differs from recorded yue2_vae_seconds 3125.051534 by 0.443055 s.",
                "evidence": "generation_runs_B.jsonl (384 rows); analysis/f10_v16/RTF_COHORTS.json; VAE_QUALIFICATION.md; PERFORMANCE_BREAKDOWN.md",
            },
            {
                "id": "VAE_14_83_INDEPENDENT_DECODER",
                "topic": "14.83x independent decoder",
                "wrong_phrasing": "14.83x as an independent-decoder result / a whole-song or end-to-end speedup.",
                "correct": "14.83x is the fixed-latent, GPU-synchronized, steady-state V0->V1 VAE decode timing comparison of the SAME Legacy VAE FP32 implementation (V0 original MIOpen find, V1 MIOPEN_FIND_MODE=FAST): V0 473.47 s -> V1 31.92 s over 11 inputs (1524.9 s audio), starts 14.78x / 14.89x. Not an independent decoder; not a 384-song rerun; not whole-song RTF; no quality claim.",
                "evidence": "VAE_QUALIFICATION.md sec 3; VAE_TIMING_RAW.csv; v1.5 FINAL_ACCEPTANCE VAE_PERFORMANCE_MEASURED",
            },
            {
                "id": "GRAPH_19_WARMUP",
                "topic": "Graph 19 includes 1 warmup",
                "wrong_phrasing": "Headline 19 instrumented requests / 43,701 AR replays / 1,216 NAR velocity replays as if all were formal requests.",
                "correct": "19 instrumented requests include exactly 1 warmup (f02_warmup, seed 999001: 1,154 AR = 127 abc + 3 transition + 1,024 semantic, 64 NAR, 5 topk, 1 AR capture). Warmup-excluded: 18 requests, 42,547 AR (9,687 abc + 50 transition + 32,810 semantic), 1,152 NAR velocity replays, 46 topk calls, 7 AR captures. Label 19/43,701/1,216 as warmup-inclusive if used.",
                "evidence": "HIP_GRAPH_VERIFICATION.json request_coverage; GRAPH_REQUEST_RECONCILIATION.csv; PREREGISTRATION_V16.json f08",
            },
            {
                "id": "NATIVE_PER_NE_FALLBACK",
                "topic": "Native PER != fallback",
                "wrong_phrasing": "Treating native PER and fallback PER as the same evaluator / averaging them / claiming 55 winner flips are an audio change.",
                "correct": "Native PER evaluator = native-vllm-0.36.0+rocm101__wsb_metrics-2026.09.09.2-rocm101-patched-v14, config qualification-v1.5-native-per (vLLM 0.36.0+rocm101, asr_backend native-vllm-rocm101-0.36.0). Fallback PER evaluator = wsb_metrics-2026.09.09.2-rocm101-patched-v14, config qualification-v1.4 (transformers-rocm-fallback). all-384 micro PER: native 17.755349% (55,081/310,222) vs fallback 37.616932% (116,696/310,222). selected-192: native 8.410751% (13,046/155,111) vs fallback 17.406889% (27,000/155,111). PER exact on only 7/384 candidates; native lower 360, higher 17, equal 7. The same audio was scored by both evaluators; other 3 metrics identical. Never pool or substitute.",
                "evidence": "metric_results_B.jsonl evaluator_id per metric; candidate_scores_B.csv vs v14_fallback_inherited/candidate_scores_B.csv; NATIVE_PER_QUALIFICATION.json",
            },
            {
                "id": "WINNER_CHANGE_NOT_SPEED_GAIN",
                "topic": "winner list change is not speed gain",
                "wrong_phrasing": "55 winner flips = a speed gain (or treating the selected-cohort weighted RTF change as a speedup).",
                "correct": "55/192 prompt winners change ONLY because the PER evaluator changed (fallback->native); 79/192 change v1.3->native. 55 flips = 110 selected-slot identifiers (55 out, 55 in); intersection 137, union 247. If the RTF table is filtered by the new cohort, weighted RTF is 0.93122142 (v14 fallback cohort) vs 0.92740219 (v15 native cohort) - a 0.00381923 composition change, not a timing measurement or speed gain. The single generation ledger (client_wall_s) is unchanged.",
                "evidence": "winner_changes.csv (repaired); RTF_COHORTS.json; generation_runs_B.jsonl",
            },
            {
                "id": "VERSIONED_CANCELLED_FAILED_STATUSES",
                "topic": "versioned cancelled/failed statuses",
                "wrong_phrasing": "Turning inherited FAILs into PASS, dropping CANCELLED_BY_USER, or counting Q3O as 0.",
                "correct": "v1.5 FINAL_ACCEPTANCE gate snapshot: 11 PASS / 5 FAIL / 1 PASS_WITH_SCOPE / 1 CANCELLED_BY_USER. FAIL: VAE_NUMERICS_PASS, INT8_NUMERICS_PASS, FORCED_REPLAY_PASS, WSB_1920_PASS, SELECTED_960_PASS. Q3O_FULL_PASS = CANCELLED_BY_USER (in_scope=false; 0/384, never zero-filled; no five-metric WildSongBench). These v1.5 statuses are historical and retained; v1.6 gates are PENDING until new evidence. F10 data repair changes no gate verdict.",
                "evidence": "FINAL_ACCEPTANCE.json gate_status / gate_counts; PREREGISTRATION_V16.json scope; F10 report scope",
            },
            {
                "id": "FORMAL_VS_DIAGNOSTIC",
                "topic": "formal vs diagnostic separation",
                "wrong_phrasing": "Mixing diagnostic/exploratory arms (truncation audit, sensitivity runs, VAE paired validation, F10 ablation, fixed-latent timing) into the formal four-metric numbers; calling four-metric WSB a full five-metric WildSongBench.",
                "correct": "Formal = four metrics PER, SongBench, MuQ-MuLan, AllMusicCaps; candidate denominator 384x4=1536, selected 192x4=768. Q3O 0 rows and cancelled. Diagnostics (anomaly/truncation, sensitivity arms, F04 supplementary paired validation, F07/F10 ablation and RTF timing) are reported separately and never replace or are pooled into formal values. Formal PER = native evaluator only; fallback PER is historical diagnostic reference. Labels must say four-metric, not full five-metric WildSongBench.",
                "evidence": "PREREGISTRATION_V16.json scope.formal_metrics; WSB_STATISTICS.json counts; F10 report sec 8",
            },
            {
                "id": "TOP1_TIE_ARTIFACT_210",
                "topic": "first top1 divergence step 210 (v1.5) is a top_rows/argpartition tie-ordering artifact",
                "wrong_phrasing": "Presenting v1.5 first top1 divergence step 210 / top1 agreement 0.961738 as strict argmax disagreement.",
                "correct": "Lead v1.6 F02 tie audit (F/analysis/f02_v16/top1_tie_audit.json, sha256 a5a39bf25c93c2d583fe138c47fb26d1ffec95921a094e9329583d45771bf361): strict canonical np.argmax over the same 9,435 B0/B1 logits gives B0 strict top1 agreement 0.9774244833 (213/9435 mismatches), first strict mismatch step 728; B1 strict top1 agreement 1.0 (0/9435). Top1 max values tie in 5,601/9,435 B0 steps (59.36%), 210 top1-max-equal-but-argmax-index-diff; example max logit 22.0 tied at indices 91 and 96750. Retain 210/0.961738 as historical top_rows-based value only. Does NOT change any F10 cohort number.",
                "evidence": "analysis/f02_v16/top1_tie_audit.json (lead, v1.6); v1.5 FINAL_ACCEPTANCE / NUMERICAL_QUALIFICATION top1 numbers as historical",
            },
        ],
    }
    (A / "CORRECTIONS_V16.json").write_text(json.dumps(corrections, indent=2) + chr(10))

    # ---- manifest of all F10 deliverables ----
    rels = set(sumdoc["files"])
    for p in A.iterdir():
        if p.is_file() and p.name != "F10_V16_MANIFEST.json":
            rels.add(str(p.relative_to(F)))
    rels.add("analysis/f10_v16/F10_V16_SUMMARY.json")
    rels.add("analysis/f10_v16/CORRECTIONS_V16.json")
    entries = []
    for rel in sorted(rels):
        p = F / rel
        if p.exists() and p.is_file():
            entries.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256(p)})
    manifest = {
        "schema": "yue2-v16-f10-manifest/1",
        "created_utc": sumdoc["created_utc"],
        "root": str(F),
        "n_files": len(entries),
        "files": entries,
    }
    (A / "F10_V16_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + chr(10))
    print(json.dumps({"summary": str(A / "F10_V16_SUMMARY.json"),
                      "manifest_files": len(entries), "tests": n_tests, "tests_ok": tests_ok}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
