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
ENGINES = {"ROCM_PORTED_Q3O_SDPA_OFFLOAD_V1+HYBRID", "ROCM_PORTED_Q3O_SDPA_OFFLOAD_V1+HYBRID_DISK", "ROCM_PORTED_Q3O_SDPA_RESIDENT_V1",
           "ROCM_PORTED_Q3O_SDPA_WIN_R3+HYBRID_DISK", "ROCM_PORTED_Q3O_SDPA_WIN_R3+RESIDENT"}
FP = "a" * 64  # runtime fingerprint sha256 of the (single) inference worker
FULL_SAMPLES = 1943664  # frozen decoder: B_p020_c1 MP3 -> 1 943 664 samples (121.479 s)
FULL_PCM = "3c08b62cd7fd40b264e7d32e6395c546e52b202d8e1545f0066236806fa0cf4b"
WEIGHTS = {"vocal_timbre": 2, "vocal_gender": 2, "genre": 2, "mood": 2, "inst": 1, "tempo": 1, "key": 0}


def _dimensions(score=4, weights=None):
    weights = weights or WEIGHTS
    return {d: {"score": score if weights[d] else None, "score_for_overall": score if weights[d] else 0, "invalid_score": False,
                "weight": weights[d], "reason": "r", "weight_reason": "w"} for d in rv.DIMENSIONS}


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


def _registry(audio_lengths=False):
    rows = _rows()
    flac = {r["id"]: f"{int(r['audio_sha256'], 16) + 10**9:064x}" for r in rows}
    al = None
    if audio_lengths:
        al = {rv.slot_id_of(r["prompt_index"], r["candidate_index"]): {"samples": FULL_SAMPLES, "pcm_sha256": FULL_PCM, "mp3_sha256": r["audio_sha256"], "seconds": FULL_SAMPLES / 16000} for r in rows}
    return rows, flac, rv.build_registry(rows, flac, PROTOCOL, audio_lengths=al)


def _receipt(row, **over):
    dims = _dimensions()
    raw = {d: {"score": 4, "reason": "r"} for d in rv.DIMENSIONS if WEIGHTS[d]}
    q3o = {"overall_0_5": 4.0, "overall_0_1": 0.8, "weight_sum": 10.0, "invalid_score_count": 0, "judgement": {"vocal_timbre": {"score": 4}},
           "dimensions": dims, "raw_judgement": raw, "raw_weight_judgement": {d: {"weight": WEIGHTS[d]} for d in rv.DIMENSIONS},
           "engine_variant": "ROCM_PORTED_Q3O_SDPA_WIN_R3+HYBRID_DISK", "model_identity": rv.MODEL_IDENTITY,
           "platform_canary_all_ok": True, "platform_canary": {"pre": {"all_ok": True}, "post": {"all_ok": True}, "all_ok": True},
           "runtime_fingerprint_sha256": FP, "pcm_sha256": [FULL_PCM], "prompt_sha256": "b" * 64, "input_token_ids_sha256": "c" * 64,
           "engine_metrics": {"prompt_tokens": 2078, "generated_tokens": 156, "input_samples": FULL_SAMPLES, "feature_frames": 12148, "input_audio_seconds": 121.479,
                              "finish_reason": "stop", "truncated": False, "full_audio_no_truncation": True, "seconds": 25.4, "vram_peak_alloc_gib": 43.6},
           "input_samples": FULL_SAMPLES, "feature_frames": 12148, "input_audio_seconds": 121.479, "generated_tokens": 156, "finish_reason": "stop",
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


# --------------------------------------------------------------------------- R3 §8 negatives (mission R3: all five MUST be refused)
def _rehash(rec):
    try:
        rec["result_sha256"] = rv.object_hash(rec["result"])
    except ValueError:
        rec["result_sha256"] = "unhashable"


def test_r3_missing_input_audio_seconds_is_refused():
    reg, recs = _all_valid()
    bad = next(iter(recs))
    recs[bad]["result"]["q3o"].pop("input_audio_seconds"); _rehash(recs[bad])
    cov = _validate(recs, reg)
    assert cov["coverage_full"] is False and cov["valid_complete"] == 383
    assert any("input_audio_seconds_missing" in r for r in cov["invalid"][bad])


def test_r3_one_second_self_consistent_input_is_refused():
    rows, flac, reg = _registry(audio_lengths=True)
    recs = {r["id"]: _receipt(r) for r in rows}
    bad = rows[9]["id"]
    # every field is internally consistent for a 1-second excerpt; only the independent full-song length exposes it
    recs[bad]["result"]["q3o"].update({"input_samples": 16000, "feature_frames": 100, "input_audio_seconds": 1.0, "pcm_sha256": ["d" * 64]})
    recs[bad]["result"]["q3o"]["engine_metrics"].update({"input_samples": 16000, "feature_frames": 100, "input_audio_seconds": 1.0})
    _rehash(recs[bad])
    cov = _validate(recs, reg)
    assert cov["coverage_full"] is False and cov["valid_complete"] == 383
    r = " ".join(cov["invalid"][bad])
    assert "input_samples_not_full_song:16000" in r and "pcm_sha256_mismatch" in r
    # without the excerpt trick the same registry accepts 384
    recs[bad] = _receipt(rows[9])
    assert _validate(recs, reg)["coverage_full"] is True


def test_r3_illegal_dimension_score_minus99_is_refused():
    reg, recs = _all_valid()
    bad = next(iter(recs))
    q = recs[bad]["result"]["q3o"]
    q["dimensions"]["vocal_timbre"]["score"] = -99; q["dimensions"]["vocal_timbre"]["score_for_overall"] = -99
    q["raw_judgement"]["vocal_timbre"]["score"] = -99
    recs[bad]["result"]["scores"]["q3o"] = -99.0
    _rehash(recs[bad])
    cov = _validate(recs, reg)
    r = " ".join(cov["invalid"][bad])
    assert cov["coverage_full"] is False and "dimension_score_illegal:vocal_timbre:-99" in r and "score_out_of_range" in r
    # the same -99 hidden behind a plausible total is still refused
    reg, recs = _all_valid()
    q = recs[bad]["result"]["q3o"]; q["dimensions"]["vocal_timbre"]["score"] = -99; q["dimensions"]["vocal_timbre"]["score_for_overall"] = 4
    q["raw_judgement"]["vocal_timbre"]["score"] = -99; _rehash(recs[bad])
    cov = _validate(recs, reg)
    assert "dimension_score_illegal:vocal_timbre:-99" in " ".join(cov["invalid"][bad])


def test_r3_empty_judgement_is_refused():
    reg, recs = _all_valid()
    bad = next(iter(recs))
    recs[bad]["result"]["q3o"]["raw_judgement"] = {}
    _rehash(recs[bad])
    cov = _validate(recs, reg)
    assert cov["coverage_full"] is False and any("judgement_empty_or_missing" in r for r in cov["invalid"][bad])
    # and a judgement whose scores disagree with the recorded dimensions / total
    reg, recs = _all_valid()
    q = recs[bad]["result"]["q3o"]; q["raw_judgement"]["vocal_timbre"]["score"] = 1; _rehash(recs[bad])
    cov = _validate(recs, reg)
    assert any("dimension_score_differs_from_raw_judgement" in r for r in cov["invalid"][bad])
    reg, recs = _all_valid()
    recs[bad]["result"]["q3o"]["dimensions"]["genre"]["score"] = 5; recs[bad]["result"]["q3o"]["dimensions"]["genre"]["score_for_overall"] = 5; _rehash(recs[bad])
    cov = _validate(recs, reg)
    assert any("overall_not_reproducible_from_judgement" in r for r in cov["invalid"][bad])


def test_r3_mixed_runtime_fingerprints_refuse_the_whole_set():
    reg, recs = _all_valid()
    ids = sorted(recs)
    for i, rid in enumerate(ids):
        if i % 2:
            recs[rid]["result"]["q3o"]["runtime_fingerprint_sha256"] = "b" * 64; _rehash(recs[rid])
    cov = _validate(recs, reg)
    assert cov["coverage_full"] is False and cov["runtime_fingerprint_mixed"] is True and cov["valid_complete"] == 0
    assert all("runtime_fingerprint_mixed" in " ".join(v) for v in cov["invalid"].values())
    assert cov["runtime_fingerprints_seen"] == ["a" * 64, "b" * 64]
    # a missing fingerprint is refused per receipt
    reg, recs = _all_valid()
    recs[ids[3]]["result"]["q3o"].pop("runtime_fingerprint_sha256"); _rehash(recs[ids[3]])
    cov = _validate(recs, reg)
    assert cov["valid_complete"] == 383 and any("runtime_fingerprint_sha256_missing" in r for r in cov["invalid"][ids[3]])


def test_r3_failed_platform_canary_is_refused():
    reg, recs = _all_valid()
    bad = next(iter(recs))
    recs[bad]["result"]["q3o"]["platform_canary_all_ok"] = False
    recs[bad]["result"]["q3o"]["platform_canary"]["post"]["all_ok"] = False
    _rehash(recs[bad])
    cov = _validate(recs, reg)
    assert cov["valid_complete"] == 383 and any("platform_canary_all_ok:False" in r for r in cov["invalid"][bad])


def test_r3_registry_requires_audio_lengths_for_every_slot():
    rows, flac, _ = _registry()
    al = {rv.slot_id_of(r["prompt_index"], r["candidate_index"]): {"samples": FULL_SAMPLES} for r in rows[:-1]}
    with pytest.raises(ValueError, match="independent audio length"):
        rv.build_registry(rows, flac, PROTOCOL, audio_lengths=al)


def test_r3_mirex_float_key_score_is_legal_but_tampering_is_not():
    """The paper scorer's traditional-key MIREX override stores float(mirex) * 5 in the key dimension (observed in
    the formal run: prompt 043, key 0.0 with mirex 0.000). That is the frozen protocol and must be accepted."""
    reg, recs = _all_valid()
    bad = next(iter(recs))
    q = recs[bad]["result"]["q3o"]
    q["dimensions"]["key"] = {"score": 2.5, "score_for_overall": 2.5, "invalid_score": False, "weight": 2, "mirex_0_1": 0.5, "score_source": "traditional_mirex"}
    q["dimensions"]["inst"] = {"score": 4, "score_for_overall": 4, "invalid_score": False, "weight": 1}
    q["weight_sum"] = 12.0
    recs[bad]["result"]["scores"]["q3o"] = q["overall_0_5"] = (4 * 10 + 2.5 * 2) / 12.0
    q["raw_judgement"]["inst"]["score"] = 4
    _rehash(recs[bad])
    cov = _validate(recs, reg)
    assert cov["valid_complete"] == 384 and not any("dimension_score_illegal" in r for r in cov["invalid"].get(bad, []))
    # key 0.0 with mirex 0.000 (the observed case)
    q["dimensions"]["key"].update({"score": 0.0, "score_for_overall": 0.0, "mirex_0_1": 0.0})
    recs[bad]["result"]["scores"]["q3o"] = q["overall_0_5"] = (4 * 10 + 0.0) / 12.0
    _rehash(recs[bad])
    cov = _validate(recs, reg)
    assert cov["valid_complete"] == 384
    # the key score must agree with the recorded MIREX value
    q["dimensions"]["key"].update({"score": 5.0, "score_for_overall": 5.0, "mirex_0_1": 0.0})
    recs[bad]["result"]["scores"]["q3o"] = q["overall_0_5"] = (4 * 10 + 5.0 * 2) / 12.0
    _rehash(recs[bad])
    cov = _validate(recs, reg)
    assert cov["valid_complete"] == 383 and any("dimension_score_illegal:key:5.0" in r for r in cov["invalid"][bad])
    # out of range / negative key scores and float non-key scores are still refused
    for dim, val in (("key", 5.5), ("key", -99.0), ("inst", 4.0)):
        reg, recs = _all_valid()
        q = recs[bad]["result"]["q3o"]
        q["dimensions"][dim]["score"] = val; q["dimensions"][dim]["score_for_overall"] = val; _rehash(recs[bad])
        cov = _validate(recs, reg)
        assert any(f"dimension_score_illegal:{dim}:{val}" in r for r in cov["invalid"][bad]), (dim, val)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
