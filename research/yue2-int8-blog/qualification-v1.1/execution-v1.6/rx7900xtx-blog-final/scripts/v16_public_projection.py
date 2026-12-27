"""Public CPU-only projection for YuE2 score and measurement records.

Apply to export copies only. Never use a projected request to regenerate audio.
Version-specific metadata names distinguish protocol descriptions from content.
"""
import hashlib
import json

PRIVATE = frozenset("""
    lyrics reference_lyrics reference_tokens control_prompt style_target tags_full
    genre_raw audio_path raw_chunks phonemes text transcript asr_text generation_prompt
    prompt_text text_raw raw_text raw_lyrics asr_transcript reference_text transcription
    raw_transcript style llm_token_ids token_ids fallback_raw0 fallback_text fallback_texts
    first_text text_head loop_block_tokens loop_block_text abc_ids tokens_fed
""".split())
# Preserve identifiers, counts and timing for the best-of-four and winner checks.
ASR_COLUMNS = """
    slot_id prompt_index candidate_index seed repeat_index asr_backend audio_sha256
    prepared_mp3_sha256 runtime_fingerprint edits reference_phonemes hyp_phonemes
    per empty truncated finish_reason generated_tokens valid_tokens status
""".split()


def digest(value):
    """Digest of a UTF-8 string or compact, sorted JSON for non-string data."""
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def project(value, filename, path=()):
    if isinstance(value, list):
        return [project(x, filename, path) for x in value]
    if not isinstance(value, dict):
        return value
    if "repeat_index" in value and "llm_token_ids" in value and "edits" in value:
        return {**{k: value[k] for k in ASR_COLUMNS}, "private_record_sha256": digest(value)}
    out = {}
    for key, v in value.items():
        field = key.casefold()
        renamed = key
        if field == "text" and path == ("decision_rules", "pcm24_rule"):
            renamed = "eligibility_rule"
        elif field == "title" and filename.startswith(("PREREGISTRATION", "FIGURES_MANIFEST")):
            renamed = "heading"
        elif field == "target" and filename == "NATIVE_PER_QUALIFICATION.json":
            renamed = "intended_platform"
        elif field == "target" and filename == "F06_PREREG_COST_ERRATUM.json":
            renamed = "corrected_field"
        elif field == "target" and isinstance(v, str) and v.startswith("gfx"):
            pass
        elif field == "phonemes" and type(v) in (int, float):
            pass
        elif field in PRIVATE or field in ("target", "title") or (field == "prefix" and isinstance(v, list)):
            renamed = field + "_private_sha256"
            v = digest(v)
        if renamed in out:
            raise ValueError(f"{filename}: projected key collision at {renamed}")
        out[renamed] = project(v, filename, path + (key,))
    if "result_sha256" in out and "result" in out and out["result"] != value["result"]:
        if digest(value["result"]) != value["result_sha256"]:
            raise ValueError(f"{filename}: bad input receipt")
        out["source_result_sha256"] = out["result_sha256"]
        out["result_sha256"] = digest(out["result"])
    return out


def project_replay(r, b):
    """Retain top-1 agreement statistics without shipping token streams."""
    left, right = r.pop("top1_sequence"), b.pop("top1_sequence")
    if len(left) != len(right) or len(left) != r["top1_len"] or len(right) != b["top1_len"]:
        raise ValueError("unpaired trajectory")
    different = [i for i, (x, y) in enumerate(zip(left, right)) if x != y]
    r["paired_mismatch_positions"] = b["paired_mismatch_positions"] = different
