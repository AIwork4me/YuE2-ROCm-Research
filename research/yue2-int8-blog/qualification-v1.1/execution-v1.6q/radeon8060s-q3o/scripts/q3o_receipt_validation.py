#!/usr/bin/env python3
"""Unified Q3O receipt validity — THE single predicate behind every count, resume, progress and final acceptance.

A per-song receipt is `<scores>/receipts/<id>/q3o.json` = {identity, result_sha256, result} written by the
frozen evaluator (`mot_infer.extended_eval.save_result`). `identity` is the frozen
`extended_eval.identity(row, 'q3o', config, asset_hashes, code_files)` hash, which binds the receipt to the
exact manifest row (prompt_index, candidate_index, seed, MP3 sha256, target bytes), the evaluator code
files and the asset hashes (model revision). The FLAC sha256 is bound per song by the frozen evaluator's
own `encoding.json` (`source_flac_sha256` next to the MP3) and cross-checked against
`evaluation_inputs_B.jsonl` (`audio_flac_sha256`) when the registry is built.

validate_q3o_receipt() accepts a receipt as a VALID FORMAL SCORE only when ALL hold:
  * its id is a preregistered slot and the slot is unique (collection level)
  * identity == expected identity of that slot   (prompt_index/candidate_index/seed/MP3 sha/target/code/assets)
  * result_sha256 == object_hash(result)          (receipt integrity)
  * status == "complete"                          (not_applicable / failed are NEVER valid)
  * model_identity and engine_variant match the run's fingerprints (one engine variant across the run)
  * score is a finite number in [0, 5]; invalid_score_count == 0
  * finish_reason == "stop"; 0 < generated_tokens < max_tokens (no output truncation)
  * truncated is False and full_audio_no_truncation is True (no input truncation)
  * full-audio evidence is self-consistent: input_samples > 0, feature_frames == ceil(input_samples / hop),
    input_audio_seconds is present and == input_samples / sampling_rate, prompt_tokens > 0
R3 (mission R3 §8) additions — all required, none relaxes a rule above:
  * full audio is bound to the INDEPENDENTLY DECODED length of that slot's MP3 (registry `expected_samples`,
    built with the frozen decoder) and to the decoded PCM sha256 when the registry carries it; a self-consistent
    receipt for a short excerpt is therefore refused
  * the seven dimensions are present with legal values (the six judged dimensions: None or an integer in [0, 5],
    equal to the frozen normalisation of the raw judgement; `key`: the paper scorer's traditional-key MIREX override
    writes float(mirex) * 5, so any finite number in [0, 5] that agrees with the recorded mirex_0_1); the total is
    RECOMPUTED from the per-dimension scores/weights (frozen weighted mean) and must equal scores.q3o; the
    judgement must be non-empty
  * the Windows worker's platform canary passed before and after the generation (platform_canary_all_ok)
  * the runtime fingerprint of the inference worker is recorded (64-hex sha256); a collection that mixes
    fingerprints is rejected in full (validate_receipts)
Pure Python; unit-tested in tests/test_q3o_receipt_validation.py."""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

MODEL_IDENTITY = "Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822fb6be9555850f06dfe95f2d7e695"
HOP_LENGTH = 160
SAMPLING_RATE = 16000
MAX_TOKENS = 1024
EXPECTED_SLOTS = 384
DIMENSIONS = ("vocal_timbre", "vocal_gender", "genre", "mood", "inst", "tempo", "key")  # frozen eval_control.open_format_judge.DIMENSIONS
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_EXCLUDED_ROW_KEYS = {"audio_path", "status", "error", "metrics"}


def object_hash(value: Any) -> str:
    """Verbatim of the frozen mot_infer.eval_assets.object_hash (NaN/inf rejected)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def slot_id_of(prompt_index: int, candidate_index: int) -> str:
    return f"B_p{int(prompt_index):03d}_c{int(candidate_index)}"


def expected_identity(row: dict, protocol: dict) -> str:
    """Frozen extended_eval.identity(row, 'q3o', protocol.config, protocol.asset_hashes, protocol.code_files)."""
    content = {k: v for k, v in row.items() if k not in _EXCLUDED_ROW_KEYS and not k.startswith("_")}
    return object_hash({"row": content, "metric": "q3o", "protocol": protocol["config"], "weights": protocol["asset_hashes"], "runtime": protocol["code_files"]})


def build_registry(manifest_rows: list[dict], flac_by_id: dict[str, str], protocol: dict, flac_by_slot: dict[str, str] | None = None,
                   audio_lengths: dict[str, dict] | None = None) -> dict[str, dict]:
    """slot_id -> slot spec for the preregistered 384 slots. Fail-closed on any inconsistency.
    `audio_lengths` (R3): {slot_id: {"samples": int, "pcm_sha256": str, "seconds": float}} from an independent
    decode of the slot's MP3 with the frozen decoder; when given, every slot must have an entry."""
    reg: dict[str, dict] = {}
    for r in manifest_rows:
        slot = slot_id_of(r["prompt_index"], r["candidate_index"])
        if slot in reg:
            raise ValueError(f"duplicate slot in manifest: {slot}")
        flac = flac_by_id.get(r["id"])
        if not flac or len(flac) != 64:
            raise ValueError(f"missing/invalid FLAC sha256 for {r['id']} (encoding.json / evaluation_inputs)")
        if flac_by_slot is not None and slot in flac_by_slot and flac_by_slot[slot] != flac:
            raise ValueError(f"FLAC sha256 disagreement for {slot}: encoding.json {flac} vs evaluation_inputs {flac_by_slot[slot]}")
        spec = {"slot_id": slot, "id": r["id"], "prompt_index": int(r["prompt_index"]), "candidate_index": int(r["candidate_index"]),
                "seed": int(r["seed"]), "lang": r.get("lang"), "mp3_sha256": r["audio_sha256"], "flac_sha256": flac,
                "expected_identity": expected_identity(r, protocol)}
        if audio_lengths is not None:
            al = audio_lengths.get(slot)
            if not al or not isinstance(al.get("samples"), int) or al["samples"] <= 0 or al.get("mp3_sha256", r["audio_sha256"]) != r["audio_sha256"]:
                raise ValueError(f"missing/inconsistent independent audio length for {slot}")
            spec.update(expected_samples=int(al["samples"]), expected_pcm_sha256=al.get("pcm_sha256"))
        reg[slot] = spec
    pairs = {(s["prompt_index"], s["candidate_index"]) for s in reg.values()}
    if len(pairs) != len(reg):
        raise ValueError("manifest has duplicate (prompt_index, candidate_index)")
    return reg


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _legal_score(x) -> bool:
    """Frozen eval_control._score_or_none output: an integer 0..5 (or None)."""
    return x is None or (_is_int(x) and 0 <= x <= 5)


def _frozen_score_or_none(value: Any):
    """Verbatim of the frozen eval_control._score_or_none (any finite number -> clamped rounded int)."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return max(0, min(5, int(round(number))))


def _legal_key_score(block: dict):
    """The paper scorer's traditional-key MIREX override (merge_open_eval_shards._apply_traditional_key_scores)
    replaces the key score with float(key_mirex) * 5.0 -> any finite number in [0, 5]; without a numeric MIREX the
    frozen int/None applies. The score must also agree with the recorded mirex_0_1."""
    score = block.get("score")
    mirex = block.get("mirex_0_1")
    if score is None:
        return True
    if not _is_num(score) or not (0 <= score <= 5):
        return False
    if _is_num(mirex) and abs(float(score) - float(mirex) * 5.0) > 1e-9:
        return False
    return True


def dimension_checks(q: dict) -> tuple[list[str], float | None]:
    """R3 §8: legal per-dimension values, non-empty judgement, total recomputed from the dimensions."""
    reasons: list[str] = []
    dims = q.get("dimensions")
    raw = q.get("raw_judgement")
    if not isinstance(raw, dict) or not raw:
        reasons.append("judgement_empty_or_missing")
    if not isinstance(dims, dict) or set(dims) != set(DIMENSIONS):
        reasons.append(f"dimensions_missing_or_wrong_set:{sorted(dims) if isinstance(dims, dict) else type(dims).__name__}")
        return reasons, None
    weighted = 0.0; weight_sum = 0.0
    for name in DIMENSIONS:
        d = dims[name] if isinstance(dims[name], dict) else {}
        score, w = d.get("score"), d.get("weight")
        legal = _legal_key_score(d) if name == "key" else _legal_score(score)
        if not legal:
            reasons.append(f"dimension_score_illegal:{name}:{score!r}")
        if not _is_int(w) or not 0 <= w <= 5:
            reasons.append(f"dimension_weight_illegal:{name}:{w!r}")
        if _is_num(d.get("score_for_overall")) and score is not None and float(d["score_for_overall"]) != float(score):
            reasons.append(f"score_for_overall_disagrees:{name}")
        sfo = float(d["score_for_overall"]) if (_is_num(d.get("score_for_overall")) and d["score_for_overall"] >= 0) else 0.0
        if score is None and _is_int(w) and w > 0:
            reasons.append(f"active_dimension_without_score:{name}")
        weighted += sfo * (w if _is_int(w) and w > 0 else 0.0); weight_sum += w if _is_int(w) and w > 0 else 0.0
        if name != "key" and isinstance(raw, dict) and name in raw:
            raw_score = raw[name].get("score") if isinstance(raw[name], dict) else None
            if _frozen_score_or_none(raw_score) != score:
                reasons.append(f"dimension_score_differs_from_raw_judgement:{name}:{raw_score!r}!={score!r}")
    overall = (weighted / weight_sum) if weight_sum else None
    return reasons, overall


def validate_q3o_receipt(rec: Any, slot: dict, allowed_engine_variants: set[str] | None) -> tuple[bool, list[str]]:
    """Single validity predicate. Returns (ok, reasons). Never raises on malformed input."""
    reasons: list[str] = []
    if not isinstance(rec, dict):
        return False, ["receipt_not_a_dict"]
    result = rec.get("result")
    if not isinstance(result, dict):
        return False, ["result_missing"]
    if rec.get("identity") != slot["expected_identity"]:
        reasons.append("identity_mismatch:receipt not bound to this slot's prompt_index/candidate_index/seed/MP3 sha/target/code/assets")
    try:
        if rec.get("result_sha256") != object_hash(result):
            reasons.append("result_sha256_mismatch")
    except (TypeError, ValueError):
        reasons.append("result_not_hashable(NaN/inf or non-JSON)")
    if result.get("status") != "complete":
        reasons.append(f"status_not_complete:{result.get('status')}")
    q = result.get("q3o") if isinstance(result.get("q3o"), dict) else {}
    if q.get("model_identity") != MODEL_IDENTITY:
        reasons.append(f"model_identity_mismatch:{q.get('model_identity')}")
    ev = q.get("engine_variant")
    if allowed_engine_variants is not None and ev not in allowed_engine_variants:
        reasons.append(f"engine_variant_not_allowed:{ev}")
    s = (result.get("scores") or {}).get("q3o") if isinstance(result.get("scores"), dict) else None
    if not _is_num(s):
        reasons.append(f"score_not_finite_number:{s!r}")
    elif not (0 <= s <= 5):
        reasons.append(f"score_out_of_range:{s}")
    if q.get("invalid_score_count") != 0:
        reasons.append(f"invalid_score_count:{q.get('invalid_score_count')}")
    if q.get("finish_reason") != "stop":
        reasons.append(f"finish_reason:{q.get('finish_reason')}")
    gt = q.get("generated_tokens")
    if not _is_int(gt) or gt <= 0:
        reasons.append(f"generated_tokens:{gt}")
    elif gt >= MAX_TOKENS:
        reasons.append(f"output_truncated:{gt}>=max_tokens")
    if q.get("truncated") is not False:
        reasons.append(f"truncated:{q.get('truncated')}")
    if q.get("full_audio_no_truncation") is not True:
        reasons.append(f"full_audio_no_truncation:{q.get('full_audio_no_truncation')}")
    ns, ff, secs, pt = q.get("input_samples"), q.get("feature_frames"), q.get("input_audio_seconds"), q.get("prompt_tokens")
    if not _is_int(ns) or ns <= 0:
        reasons.append(f"input_samples:{ns}")
    if not _is_int(ff) or ff <= 0:
        reasons.append(f"feature_frames:{ff}")
    # frozen engine pads the audio to a hop multiple (pad_to_hop_length) before the Whisper feature
    # extractor, so feature_frames == ceil(input_samples / hop): 1943664 -> 12148
    if _is_int(ns) and _is_int(ff) and ns > 0 and ff != (ns + HOP_LENGTH - 1) // HOP_LENGTH:
        reasons.append(f"feature_frames_inconsistent:{ff}!=ceil({ns}/{HOP_LENGTH})")
    # R3 §8 (1): input_audio_seconds must be present and consistent
    if not _is_num(secs):
        reasons.append(f"input_audio_seconds_missing_or_not_finite:{secs!r}")
    elif _is_int(ns) and ns > 0 and abs(float(secs) - ns / SAMPLING_RATE) > 0.01:
        reasons.append(f"audio_seconds_inconsistent:{secs}")
    if not _is_int(pt) or pt <= 0:
        reasons.append(f"prompt_tokens:{pt}")
    # R3 §8 (2): the input must be the INDEPENDENTLY DECODED full song, not a self-consistent excerpt
    if slot.get("expected_samples") is not None:
        if not (_is_int(ns) and ns == slot["expected_samples"]):
            reasons.append(f"input_samples_not_full_song:{ns}!={slot['expected_samples']}")
        pcm = q.get("pcm_sha256")
        if slot.get("expected_pcm_sha256") and pcm != [slot["expected_pcm_sha256"]]:
            reasons.append(f"pcm_sha256_mismatch:{pcm if isinstance(pcm, list) else type(pcm).__name__}")
    # R3 §8 (3)(4): legal dimensions, non-empty judgement, total recomputed from the judgement
    dim_reasons, overall = dimension_checks(q)
    reasons.extend(dim_reasons)
    if overall is not None and _is_num(s) and abs(overall - float(s)) > 1e-12:
        reasons.append(f"overall_not_reproducible_from_judgement:{overall!r}!={s!r}")
    if isinstance(q.get("overall_0_5"), (int, float)) and _is_num(s) and abs(float(q["overall_0_5"]) - float(s)) > 1e-12:
        reasons.append("overall_0_5_disagrees_with_score")
    if isinstance(q.get("weight_sum"), (int, float)) and overall is not None and abs(float(q["weight_sum"]) - sum(q["dimensions"][d]["weight"] for d in DIMENSIONS if _is_int(q["dimensions"][d].get("weight")))) > 1e-9:
        reasons.append("weight_sum_disagrees_with_dimensions")
    # R3 §8 (5) + platform binding: canary passed, runtime fingerprint recorded
    if q.get("platform_canary_all_ok") is not True:
        reasons.append(f"platform_canary_all_ok:{q.get('platform_canary_all_ok')!r}")
    fp = q.get("runtime_fingerprint_sha256")
    if not isinstance(fp, str) or not _HEX64.match(fp):
        reasons.append(f"runtime_fingerprint_sha256_missing_or_invalid:{fp!r}")
    return (not reasons), reasons


def project_row(rec: dict, slot: dict, identity: dict | None = None) -> dict:
    """Project a VALID receipt into the Q3O_RESULTS_B.jsonl schema (yue2-qual-metric-result/1 like)."""
    result = rec["result"]; q = result.get("q3o") or {}; em = q.get("engine_metrics") or {}
    dims = q.get("dimensions") or {}
    return {"slot_id": slot["slot_id"], "prompt_index": slot["prompt_index"], "candidate_index": slot["candidate_index"], "seed": slot["seed"],
            "language": slot["lang"], "id": slot["id"], "flac_sha256": slot["flac_sha256"], "audio_sha256_mp3": slot["mp3_sha256"],
            "status": result.get("status"), "score": result["scores"]["q3o"],
            "sub_scores": {k: q.get(k) for k in ("overall_0_5", "overall_0_1", "weight_sum", "invalid_score_count")},
            "dimensions": {d: {"score": (dims.get(d) or {}).get("score"), "weight": (dims.get(d) or {}).get("weight")} for d in DIMENSIONS},
            "prompt_tokens": q.get("prompt_tokens"), "generated_tokens": q.get("generated_tokens"),
            "generated_token_ids_sha256": (hashlib.sha256(json.dumps(q.get("generated_token_ids")).encode()).hexdigest() if isinstance(q.get("generated_token_ids"), list) else None),
            "input_samples": q.get("input_samples"), "feature_frames": q.get("feature_frames"), "audio_seconds": q.get("input_audio_seconds"),
            "pcm_sha256": (q.get("pcm_sha256") or [None])[0] if isinstance(q.get("pcm_sha256"), list) else None, "prompt_sha256": q.get("prompt_sha256"),
            "input_token_ids_sha256": q.get("input_token_ids_sha256"),
            "finish_reason": q.get("finish_reason"), "invalid_score_count": q.get("invalid_score_count"), "inference_seconds": q.get("seconds"),
            "memory_peak_bytes": q.get("vram_peak_alloc_bytes"), "memory_peak_gib": q.get("vram_peak_alloc_gib"),
            "truncated": q.get("truncated"), "full_audio_no_truncation": q.get("full_audio_no_truncation"), "platform_canary_all_ok": q.get("platform_canary_all_ok"),
            "model_revision": MODEL_IDENTITY.split("@")[1], "model_identity": q.get("model_identity"), "evaluator_id": (identity or {}).get("evaluator_id"),
            "engine_variant": q.get("engine_variant"), "runtime_fingerprint_sha256": q.get("runtime_fingerprint_sha256"), "evaluation_device": (identity or {}).get("evaluation_device"),
            "receipt_identity": rec.get("identity"), "receipt_result_sha256": rec.get("result_sha256")}


def validate_receipts(receipts: dict[str, Any], registry: dict[str, dict], allowed_engine_variants: set[str] | None, expected: int = EXPECTED_SLOTS) -> dict[str, Any]:
    """Collection-level validation: preregistered slots, slot uniqueness, per-receipt predicate, single engine
    fingerprint AND single runtime fingerprint (a mixed result set is rejected in full).

    receipts: {receipt_dir_name: receipt_json_or_sentinel}. Returns valid rows, invalid reasons, coverage."""
    by_id = {s["id"]: s for s in registry.values()}
    valid: dict[str, dict] = {}
    invalid: dict[str, list[str]] = {}
    claimed: dict[str, str] = {}
    variants: set[str] = set()
    fps: set[str] = set()
    for rid, rec in receipts.items():
        slot = by_id.get(rid)
        if slot is None:
            invalid[rid] = ["id_not_in_preregistered_384"]; continue
        ok, reasons = validate_q3o_receipt(rec, slot, allowed_engine_variants)
        if not ok:
            invalid[rid] = reasons; continue
        if slot["slot_id"] in claimed:
            invalid[rid] = [f"duplicate_slot:{slot['slot_id']} already claimed by {claimed[slot['slot_id']]}"]
            invalid.setdefault(claimed[slot["slot_id"]], []).append(f"duplicate_slot:{slot['slot_id']}")
            valid.pop(slot["slot_id"], None); continue
        claimed[slot["slot_id"]] = rid
        valid[slot["slot_id"]] = {"receipt": rec, "slot": slot}
        variants.add((rec["result"].get("q3o") or {}).get("engine_variant"))
        fps.add((rec["result"].get("q3o") or {}).get("runtime_fingerprint_sha256"))
    # R3 §8 (5): different runtime fingerprints inside one formal result set -> the whole set is refused
    runtime_mixed = len(fps) > 1
    if runtime_mixed:
        for sid, v in list(valid.items()):
            invalid[v["slot"]["id"]] = [f"runtime_fingerprint_mixed:{sorted(x for x in fps if x)}"]
        valid = {}
    missing = sorted(set(registry) - set(valid))
    coverage_full = (len(valid) == expected) and not missing and len(variants) == 1 and not runtime_mixed
    return {"schema": "yue2-v16q-q3o-coverage/2", "expected": expected, "valid_complete": len(valid), "valid_slots": sorted(valid),
            "invalid": invalid, "missing": missing, "engine_variants_seen": sorted(v for v in variants if v),
            "runtime_fingerprints_seen": sorted(f for f in fps if f), "single_engine_fingerprint": len(variants) == 1,
            "single_runtime_fingerprint": len(fps) == 1, "runtime_fingerprint_mixed": runtime_mixed, "coverage_full": bool(coverage_full),
            "zero_filled": False, "historical_scores_used": False, "not_applicable_counted": False,
            "_rows": valid}  # internal: {slot_id: {"receipt":..., "slot":...}} for projection only
