#!/usr/bin/env python3
"""CPU regression tests for the unified Q3O receipt validity (q3o_receipt_validation.py).

Builds a synthetic 384-slot registry (same schema as the frozen evaluator's manifest/protocol) and
synthetic-but-structurally-real receipts, then runs the negative acceptance cases required by the mission:
384 not_applicable; 383+missing; 383+duplicate; 383+wrong SHA; 383+NaN; 383+truncated; 383+illegal sub-item;
mixed engine fingerprints; and 384 genuinely valid. The first eight MUST be refused full acceptance."""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import q3o_receipt_validation as rv  # noqa: E402

PROTOCOL = {"config": {"seed": 1234, "q3o": {"model": "q3o", "max_tokens": 1024, "temperature": 0.0}},
            "asset_hashes": {"models/q3o/model.safetensors": "de1b1b9f" * 4}, "code_files": {"wsb_eval.py": "efb89042" * 4}}
ENGINES = {"ROCM_PORTED_Q3O_SDPA_OFFLOAD_V1+HYBRID", "ROCM_PORTED_Q3O_SDPA_OFFLOAD_V1+HYBRID_DISK", "ROCM_PORTED_Q3O_SDPA_RESIDENT_V1"}


def _rows(n=384):
    rows = []
    for i in range(n):
        p, c = divmod(i, 2)
        rows.append({"id": f"wsb_{p:03d}_r{c}_s{831001 + i}", "prompt_index": p, "candidate_index": c, "seed": 831001 + i,
                     "sample_id": f"clip-{p}", "clip_id": f"clip-{p}", "lang": "zh" if p % 2 else "en", "cot": "full", "control_lang": "",
                     "target": {"control_prompt": f"[Verse]\nprompt {p} line", "tags_full": "tag", "genre_raw": "", "title": "", "source": "frozen WSB targets"},
                     "status": "pending", "generation_identity": "g" * 64, "result_sha256": "r" * 64,
                     "generation_condition": {"backend": "torch-eager"}, "audio_path": f"/state/scores/B/audio/wsb_{p:03d}_r{c}_s{831001 + i}/audio.mp3",
                     "audio_sha256": f"{i:064x}"})
    return rows


def _registry():
    rows = _rows()
    flac = {r["id"]: f"{int(r['audio_sha256'], 16) + 10**9:064x}" for r in rows}
    return rows, flac, rv.build_registry(rows, flac, PROTOCOL)


def _receipt(row, **over):
    q3o = {"overall_0_5": 4.0, "overall_0_1": 0.8, "weight_sum": 10.0, "invalid_score_count": 0, "judgement": {"Melody": {"score": 4}},
           "engine_variant": "ROCM_PORTED_Q3O_SDPA_OFFLOAD_V1+HYBRID", "model_identity": rv.MODEL_IDENTITY,
           "engine_metrics": {"prompt_tokens": 2078, "generated_tokens": 156, "input_samples": 1943664, "feature_frames": 12148, "input_audio_seconds": 121.479,
                              "finish_reason": "stop", "truncated": False, "full_audio_no_truncation": True, "seconds": 25.4, "vram_peak_alloc_gib": 43.6},
           "input_samples": 1943664, "feature_frames": 12148, "input_audio_seconds": 121.479, "generated_tokens": 156, "finish_reason": "stop",
           "truncated": False, "full_audio_no_truncation": True, "vram_peak_alloc_gib": 43.6, "prompt_tokens": 2078, "seconds": 25.4}
    q3o.update(over.pop("q3o", {}))
    result = {"status": "complete", "scores": {"q3o": 4.0}, "q3o": q3o, "seconds": 25.5, "raw_decode": [], "weight_judgement": {"judgement": {}}}
    result.update(over.pop("result", {}))
    rec = {"identity": rv.expected_identity(row, PROTOCOL), "result": result}
    try:
        rec["result_sha256"] = rv.object_hash(result)
    except ValueError:
        rec["result_sha256"] = "unhashable"
    rec.update(over)
    return rec


def _all_valid():
    rows, flac, reg = _registry()
    return reg, {r["id"]: _receipt(r) for r in rows}


def _validate(receipts, reg, engines=ENGINES):
    return rv.validate_receipts(receipts, reg, engines)


# --------------------------------------------------------------------------- positives
def test_384_genuinely_valid_accepts_full():
    reg, recs = _all_valid()
    cov = _validate(recs, reg)
    assert cov["coverage_full"] is True and cov["valid_complete"] == 384 and not cov["missing"] and not cov["invalid"]
    assert cov["single_engine_fingerprint"] is True and cov["not_applicable_counted"] is False


def test_project_row_has_flac_and_mp3_sha():
    reg, recs = _all_valid()
    slot = reg["B_p000_c0"]
    row = rv.project_row(recs[slot["id"]], slot, {"evaluator_id": "x", "evaluation_device": "y"})
    assert row["flac_sha256"] == slot["flac_sha256"] and row["audio_sha256_mp3"] == slot["mp3_sha256"]
    assert row["slot_id"] == "B_p000_c0" and row["score"] == 4.0


# --------------------------------------------------------------------------- negatives (must refuse full acceptance)
def test_384_not_applicable_is_refused():
    reg, recs = _all_valid()
    for rid, rec in recs.items():
        rec["result"]["status"] = "not_applicable"
        rec["result"]["scores"]["q3o"] = None
        rec["result_sha256"] = rv.object_hash(rec["result"])
    cov = _validate(recs, reg)
    assert cov["coverage_full"] is False and cov["valid_complete"] == 0
    assert all("status_not_complete:not_applicable" in " ".join(v) for v in cov["invalid"].values())


def test_383_valid_plus_1_missing():
    reg, recs = _all_valid()
    recs.pop("wsb_191_r1_s831384")
    cov = _validate(recs, reg)
    assert cov["coverage_full"] is False and cov["valid_complete"] == 383 and cov["missing"] == ["B_p191_c1"]


def test_383_valid_plus_1_duplicate():
    rows, flac, _ = _registry()
    # registry-level: two ids claiming one slot is refused at build time
    dup_row = copy.deepcopy(rows[0]); dup_row["id"] = "wsb_000_r0_COPY"; dup_row["audio_sha256"] = "f" * 64
    rows.append(dup_row); flac[dup_row["id"]] = "e" * 64
    with pytest.raises(ValueError, match="duplicate slot"):
        rv.build_registry(rows, flac, PROTOCOL)
    # receipt-level: slot B's directory holds a COPY of slot A's receipt (same identity as A) -> B is not
    # bound to B's row -> refused; the run has 383 valid scores and one missing slot
    reg, recs = _all_valid()
    a, b = "wsb_000_r0_s831001", "wsb_191_r1_s831384"
    recs[b] = copy.deepcopy(recs[a])
    cov = _validate(recs, reg)
    assert cov["coverage_full"] is False and cov["valid_complete"] == 383
    assert cov["missing"] == ["B_p191_c1"] and any("identity_mismatch" in r for r in cov["invalid"][b])
    # and a directory named outside the preregistered 384 is never counted
    reg, recs = _all_valid()
    recs["wsb_000_r0_COPY"] = copy.deepcopy(recs["wsb_000_r0_s831001"])
    cov = _validate(recs, reg)
    assert cov["invalid"]["wsb_000_r0_COPY"] == ["id_not_in_preregistered_384"] and cov["valid_complete"] == 384


def test_383_valid_plus_1_wrong_sha():
    rows, flac, reg = _registry()
    recs = {r["id"]: _receipt(r) for r in rows}
    # receipt was produced for DIFFERENT audio bytes (MP3 sha differs from the manifest row)
    tampered = copy.deepcopy(rows[7]); tampered["audio_sha256"] = "a" * 64
    recs[rows[7]["id"]] = _receipt(tampered)
    cov = _validate(recs, reg)
    assert cov["coverage_full"] is False and cov["valid_complete"] == 383
    assert any("identity_mismatch" in r for r in cov["invalid"][rows[7]["id"]])


def test_383_valid_plus_1_nan():
    reg, recs = _all_valid()
    bad = next(iter(recs))
    recs[bad]["result"]["scores"]["q3o"] = float("nan")
    recs[bad]["result_sha256"] = "unhashable"
    cov = _validate(recs, reg)
    assert cov["coverage_full"] is False and cov["valid_complete"] == 383
    assert any("score_not_finite" in r for r in cov["invalid"][bad])


def test_383_valid_plus_1_truncated_output():
    reg, recs = _all_valid()
    bad = next(iter(recs))
    recs[bad]["result"]["q3o"].update({"finish_reason": "length", "generated_tokens": 1024})
    recs[bad]["result_sha256"] = rv.object_hash(recs[bad]["result"])
    cov = _validate(recs, reg)
    assert cov["coverage_full"] is False and cov["valid_complete"] == 383
    assert any("finish_reason:length" in r for r in cov["invalid"][bad])


def test_383_valid_plus_1_input_truncated():
    reg, recs = _all_valid()
    bad = next(iter(recs))
    recs[bad]["result"]["q3o"].update({"truncated": True, "full_audio_no_truncation": False, "feature_frames": 3000})
    recs[bad]["result_sha256"] = rv.object_hash(recs[bad]["result"])
    cov = _validate(recs, reg)
    assert cov["coverage_full"] is False
    assert any("truncated:True" in r for r in cov["invalid"][bad]) and any("feature_frames_inconsistent" in r for r in cov["invalid"][bad])


def test_383_valid_plus_1_illegal_sub_item():
    reg, recs = _all_valid()
    bad = next(iter(recs))
    recs[bad]["result"]["q3o"]["invalid_score_count"] = 1
    recs[bad]["result_sha256"] = rv.object_hash(recs[bad]["result"])
    cov = _validate(recs, reg)
    assert cov["coverage_full"] is False and cov["valid_complete"] == 383
    assert any("invalid_score_count:1" in r for r in cov["invalid"][bad])


def test_mixed_engine_fingerprints_refused():
    reg, recs = _all_valid()
    ids = sorted(recs)
    for i, rid in enumerate(ids):
        if i % 2:
            recs[rid]["result"]["q3o"]["engine_variant"] = "ROCM_PORTED_Q3O_SDPA_OFFLOAD_V1+HYBRID_DISK"
            recs[rid]["result_sha256"] = rv.object_hash(recs[rid]["result"])
    cov = _validate(recs, reg)
    assert cov["coverage_full"] is False and cov["single_engine_fingerprint"] is False
    assert len(cov["engine_variants_seen"]) == 2


def test_disallowed_engine_variant_refused():
    reg, recs = _all_valid()
    bad = next(iter(recs))
    recs[bad]["result"]["q3o"]["engine_variant"] = "SOME_OTHER_ENGINE"
    recs[bad]["result_sha256"] = rv.object_hash(recs[bad]["result"])
    cov = _validate(recs, reg)
    assert cov["coverage_full"] is False
    assert any("engine_variant_not_allowed" in r for r in cov["invalid"][bad])


def test_result_tampering_breaks_sha():
    reg, recs = _all_valid()
    bad = next(iter(recs))
    recs[bad]["result"]["scores"]["q3o"] = 5.0  # edited after the fact, result_sha256 not updated
    cov = _validate(recs, reg)
    assert cov["coverage_full"] is False
    assert "result_sha256_mismatch" in cov["invalid"][bad]


def test_score_range_and_model_identity():
    reg, recs = _all_valid()
    bad = next(iter(recs))
    recs[bad]["result"]["scores"]["q3o"] = 5.5
    recs[bad]["result"]["q3o"]["model_identity"] = "Qwen/Other@0000"
    recs[bad]["result_sha256"] = rv.object_hash(recs[bad]["result"])
    cov = _validate(recs, reg)
    r = " ".join(cov["invalid"][bad])
    assert "score_out_of_range:5.5" in r and "model_identity_mismatch" in r


def test_registry_flac_disagreement_fails_closed():
    rows, flac, _ = _registry()
    with pytest.raises(ValueError, match="FLAC sha256 disagreement"):
        rv.build_registry(rows, flac, PROTOCOL, flac_by_slot={"B_p000_c0": "0" * 64})


def test_registry_missing_flac_fails_closed():
    rows, flac, _ = _registry()
    flac.pop(rows[5]["id"])
    with pytest.raises(ValueError, match="missing/invalid FLAC"):
        rv.build_registry(rows, flac, PROTOCOL)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
