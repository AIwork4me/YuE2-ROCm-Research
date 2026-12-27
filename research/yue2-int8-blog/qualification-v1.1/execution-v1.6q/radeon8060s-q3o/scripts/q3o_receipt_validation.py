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
    input_audio_seconds == input_samples / sampling_rate, prompt_tokens > 0
Pure Python; unit-tested in tests/test_q3o_receipt_validation.py."""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

MODEL_IDENTITY = "Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822fb6be9555850f06dfe95f2d7e695"
HOP_LENGTH = 160
SAMPLING_RATE = 16000
MAX_TOKENS = 1024
EXPECTED_SLOTS = 384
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


def build_registry(manifest_rows: list[dict], flac_by_id: dict[str, str], protocol: dict, flac_by_slot: dict[str, str] | None = None) -> dict[str, dict]:
    """slot_id -> slot spec for the preregistered 384 slots. Fail-closed on any inconsistency."""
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
        reg[slot] = {"slot_id": slot, "id": r["id"], "prompt_index": int(r["prompt_index"]), "candidate_index": int(r["candidate_index"]),
                     "seed": int(r["seed"]), "lang": r.get("lang"), "mp3_sha256": r["audio_sha256"], "flac_sha256": flac,
                     "expected_identity": expected_identity(r, protocol)}
    pairs = {(s["prompt_index"], s["candidate_index"]) for s in reg.values()}
    if len(pairs) != len(reg):
        raise ValueError("manifest has duplicate (prompt_index, candidate_index)")
    return reg


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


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
    if not isinstance(gt, int) or isinstance(gt, bool) or gt <= 0:
        reasons.append(f"generated_tokens:{gt}")
    elif gt >= MAX_TOKENS:
        reasons.append(f"output_truncated:{gt}>=max_tokens")
    if q.get("truncated") is not False:
        reasons.append(f"truncated:{q.get('truncated')}")
    if q.get("full_audio_no_truncation") is not True:
        reasons.append(f"full_audio_no_truncation:{q.get('full_audio_no_truncation')}")
    ns, ff, secs, pt = q.get("input_samples"), q.get("feature_frames"), q.get("input_audio_seconds"), q.get("prompt_tokens")
    if not isinstance(ns, int) or isinstance(ns, bool) or ns <= 0:
        reasons.append(f"input_samples:{ns}")
    if not isinstance(ff, int) or isinstance(ff, bool) or ff <= 0:
        reasons.append(f"feature_frames:{ff}")
    # frozen engine pads the audio to a hop multiple (pad_to_hop_length) before the Whisper feature
    # extractor, so feature_frames == ceil(input_samples / hop): 1943664 -> 12148, 2714859 -> 16968
    if isinstance(ns, int) and isinstance(ff, int) and ns > 0 and ff != (ns + HOP_LENGTH - 1) // HOP_LENGTH:
        reasons.append(f"feature_frames_inconsistent:{ff}!=ceil({ns}/{HOP_LENGTH})")
    if _is_num(secs) and isinstance(ns, int) and ns > 0 and abs(float(secs) - ns / SAMPLING_RATE) > 0.01:
        reasons.append(f"audio_seconds_inconsistent:{secs}")
    if not isinstance(pt, int) or isinstance(pt, bool) or pt <= 0:
        reasons.append(f"prompt_tokens:{pt}")
    # sub-score sanity: the seven dims the paper scorer aggregates must be the only illegal-value-free set
    isc = q.get("invalid_score_count")
    if isinstance(q.get("overall_0_5"), (int, float)) and _is_num(s) and abs(float(q["overall_0_5"]) - float(s)) > 1e-12:
        reasons.append("overall_0_5_disagrees_with_score")
    if isc != 0 and "invalid_score_count" not in " ".join(reasons):
        reasons.append(f"invalid_score_count:{isc}")
    return (not reasons), reasons


def project_row(rec: dict, slot: dict, identity: dict | None = None) -> dict:
    """Project a VALID receipt into the Q3O_RESULTS_B.jsonl schema (yue2-qual-metric-result/1 like)."""
    result = rec["result"]; q = result.get("q3o") or {}; em = q.get("engine_metrics") or {}
    return {"slot_id": slot["slot_id"], "prompt_index": slot["prompt_index"], "candidate_index": slot["candidate_index"], "seed": slot["seed"],
            "language": slot["lang"], "id": slot["id"], "flac_sha256": slot["flac_sha256"], "audio_sha256_mp3": slot["mp3_sha256"],
            "status": result.get("status"), "score": result["scores"]["q3o"],
            "sub_scores": {k: q.get(k) for k in ("overall_0_5", "overall_0_1", "weight_sum", "invalid_score_count")},
            "judgement": q.get("judgement"), "prompt_tokens": q.get("prompt_tokens"), "generated_tokens": q.get("generated_tokens"),
            "input_samples": q.get("input_samples"), "feature_frames": q.get("feature_frames"), "audio_seconds": q.get("input_audio_seconds"),
            "finish_reason": q.get("finish_reason"), "invalid_score_count": q.get("invalid_score_count"), "inference_seconds": q.get("seconds"),
            "memory_peak_bytes": q.get("vram_peak_alloc_bytes"), "memory_peak_gib": q.get("vram_peak_alloc_gib"),
            "truncated": q.get("truncated"), "full_audio_no_truncation": q.get("full_audio_no_truncation"),
            "model_revision": MODEL_IDENTITY.split("@")[1], "model_identity": q.get("model_identity"), "evaluator_id": (identity or {}).get("evaluator_id"),
            "engine_variant": q.get("engine_variant"), "evaluation_device": (identity or {}).get("evaluation_device"),
            "receipt_identity": rec.get("identity"), "receipt_result_sha256": rec.get("result_sha256")}


def validate_receipts(receipts: dict[str, Any], registry: dict[str, dict], allowed_engine_variants: set[str] | None, expected: int = EXPECTED_SLOTS) -> dict[str, Any]:
    """Collection-level validation: preregistered slots, slot uniqueness, per-receipt predicate, single engine fingerprint.

    receipts: {receipt_dir_name: receipt_json_or_sentinel}. Returns valid rows, invalid reasons, coverage."""
    by_id = {s["id"]: s for s in registry.values()}
    valid: dict[str, dict] = {}
    invalid: dict[str, list[str]] = {}
    claimed: dict[str, str] = {}
    variants: set[str] = set()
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
    missing = sorted(set(registry) - set(valid))
    coverage_full = (len(valid) == expected) and not missing and len(variants) == 1
    return {"schema": "yue2-v16q-q3o-coverage/1", "expected": expected, "valid_complete": len(valid), "valid_slots": sorted(valid),
            "invalid": invalid, "missing": missing, "engine_variants_seen": sorted(v for v in variants if v),
            "single_engine_fingerprint": len(variants) == 1, "coverage_full": bool(coverage_full),
            "zero_filled": False, "historical_scores_used": False, "not_applicable_counted": False,
            "_rows": valid}  # internal: {slot_id: {"receipt":..., "slot":...}} for projection only
