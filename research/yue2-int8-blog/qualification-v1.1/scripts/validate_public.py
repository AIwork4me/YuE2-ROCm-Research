#!/usr/bin/env python3
"""Public Q evidence validator supporting PARTIAL and FINAL modes.

PARTIAL validates all present rows and reports exact gaps without pretending
completeness. FINAL enforces the full denominators: 93 mechanism slots, 768
WSB candidates, 3,072 ASR repeats, 2x192 selection, and 3,840 metric results
(1,920 selected). Semantic checks catch the pre-registered fault classes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

Q = Path(__file__).resolve().parents[1]
METRICS = ("PER", "SongBench", "MuQ-MuLan", "AllMusicCaps", "Q3O")
FORBIDDEN_TEXT_KEYS = {"lyrics", "reference_lyrics", "transcript", "asr_text",
                       "text", "phonemes", "raw_text", "raw_chunks",
                       "generation_prompt", "lyrics_raw"}


def read_jsonl(path: Path):
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def read_csv(path: Path):
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def forbidden_keys(obj, loc=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            nk = k.casefold()
            if nk in FORBIDDEN_TEXT_KEYS and not isinstance(v, (int, float)):
                yield f"{loc}.{k}" if loc else k
            yield from forbidden_keys(v, f"{loc}.{k}" if loc else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from forbidden_keys(v, f"{loc}[{i}]")


def validate(root: Path, mode: str) -> dict:
    errors = []
    counts = {}
    # plan roster
    plan_rows = read_csv(root / "protocol" / "wsb_slots.csv")
    plan = {}
    for r in plan_rows:
        try:
            key = (r["arm"], int(r["prompt_index"]), int(r["candidate_index"]))
            plan[key] = r
        except Exception:
            errors.append("invalid plan row")
    if len(plan) != 768:
        msg = f"plan rows {len(plan)} != 768"
        (errors.append if mode == "FINAL" else lambda x: None)(msg)
        counts["plan_missing"] = 768 - len(plan)

    # mechanism
    mech = read_jsonl(root / "evidence/performance/mechanism_runs.jsonl")
    seen = set()
    for r in mech:
        key = (r.get("arm"), r.get("spec_id"))
        if key in seen:
            errors.append(f"duplicate mechanism {key}")
        seen.add(key)
        if r.get("arm") not in ("A", "R", "B"):
            errors.append(f"bad mechanism arm {r.get('arm')}")
        if not isinstance(r.get("server_inference_s"), (int, float)) or not (r["server_inference_s"] > 0):
            errors.append(f"bad mechanism timing {key}")
        rt = r.get("runtime_identity") or {}
        if r.get("arm") == "A" and rt.get("int8_enabled"):
            errors.append(f"mechanism arm A variant mismatch {key}")
        if r.get("arm") in ("R", "B"):
            d = rt.get("quant_dispatch") or {}
            if not rt.get("int8_enabled") or rt.get("patched_modules") != 165:
                errors.append(f"mechanism int8 identity mismatch {key}")
            if r.get("arm") == "R" and d.get("fused") is not False:
                errors.append(f"mechanism R dispatch mismatch {key}")
            if r.get("arm") == "B" and d.get("fused") is not True:
                errors.append(f"mechanism B dispatch mismatch {key}")
    counts["mechanism"] = len(mech)
    if mode == "FINAL" and len(mech) != 93:
        errors.append(f"mechanism rows {len(mech)} != 93")

    # WSB generation rows
    gen = read_jsonl(root / "evidence/generation/runs.jsonl")
    gen_by_slot = {}
    for r in gen:
        key = (r.get("arm"), r.get("slot_id"))
        if key in gen_by_slot:
            errors.append(f"duplicate generation slot {key}")
        gen_by_slot[key] = r
        for fk in forbidden_keys(r):
            errors.append(f"forbidden text field generation {r.get('slot_id')}:{fk}")
        pkey = (r.get("arm"), int(r.get("prompt_index", -1)), int(r.get("candidate_index", -1)))
        p = plan.get(pkey)
        if not p or p["slot_id"] != r.get("slot_id") or int(p["seed"]) != int(r.get("seed", -1)):
            errors.append(f"generation roster/seed mismatch {key}")
        if r.get("status") != "success":
            errors.append(f"non-success generation row {key}")
        aud = r.get("audio") or {}
        if aud.get("source_wav_subtype") != "FLOAT" or aud.get("pcm24_subtype") != "PCM_24":
            errors.append(f"PCM16 masquerading or bad subtype {key}")
        if aud.get("flac_sha256") != r.get("flac_pcm24_sha256"):
            errors.append(f"flac hash mismatch {key}")
        if aud.get("pcm24_int32_samples_sha256") != r.get("pcm24_samples_sha256"):
            errors.append(f"pcm24 sample hash mismatch {key}")
        stop = r.get("stop") or {}
        for phase in ("abc", "semantic"):
            st = stop.get(phase) or {}
            if st.get("truncated") and st.get("stop_reason") != "cap":
                errors.append(f"EOS/cap marker mismatch {key}:{phase}")
            if not st.get("truncated") and st.get("stop_reason") == "cap":
                errors.append(f"EOS marker tampered {key}:{phase}")
        rt = r.get("runtime_identity") or {}
        if r.get("arm") == "A":
            if rt.get("int8_enabled"):
                errors.append(f"WSB arm A variant mismatch {key}")
        else:
            d = rt.get("quant_dispatch") or {}
            if not rt.get("int8_enabled") or d.get("fused") is not True or rt.get("patched_modules") != 165:
                errors.append(f"WSB arm B variant mismatch {key}")
    counts["wsb_generation"] = len(gen_by_slot)
    if mode == "FINAL" and len(gen_by_slot) != 768:
        errors.append(f"WSB generation rows {len(gen_by_slot)} != 768")

    # ASR repeats
    asr = read_jsonl(root / "evidence/scoring/asr_repeats.jsonl")
    asr_by_cand = {}
    asr_seen = set()
    for r in asr:
        for fk in forbidden_keys(r):
            errors.append(f"forbidden text field ASR:{fk}")
        key = (r.get("arm"), int(r.get("prompt_index", -1)),
               int(r.get("candidate_index", -1)), int(r.get("repeat_index", -1)))
        if key in asr_seen:
            errors.append(f"duplicate ASR repeat {key}")
        asr_seen.add(key)
        asr_by_cand.setdefault(key[:3], []).append(r)
        ref = r.get("reference_phonemes")
        edits = r.get("edits")
        per = r.get("per")
        if not isinstance(ref, int) or ref <= 0 or not isinstance(edits, int):
            errors.append(f"bad PER denominator {key}")
        elif per is None or abs(float(per) - edits / ref) > 1e-9:
            errors.append(f"wrong PER denominator/arithmetic {key}")
        if r.get("arm") not in ("A", "B"):
            errors.append(f"bad ASR arm {key}")
    for ckey, rows in asr_by_cand.items():
        reps = sorted(r.get("repeat_index") for r in rows)
        if reps != [0, 1, 2, 3]:
            errors.append(f"ASR repeats incomplete/duplicate {ckey}: {reps}")
    counts["asr_repeats"] = len(asr)
    counts["asr_candidates_with_4_repeats"] = sum(1 for rows in asr_by_cand.values()
                                                   if sorted(r["repeat_index"] for r in rows) == [0, 1, 2, 3])
    if mode == "FINAL" and len(asr) != 3072:
        errors.append(f"ASR repeats {len(asr)} != 3072")

    # candidate scores
    cand_rows = read_csv(root / "evidence/scoring/candidate_scores.csv")
    cand = {}
    for r in cand_rows:
        try:
            key = (r["arm"], int(r["prompt_index"]), int(r["candidate_index"]))
        except Exception:
            errors.append("bad candidate row key")
            continue
        if key in cand:
            errors.append(f"duplicate candidate score {key}")
        cand[key] = r
        if key not in plan:
            errors.append(f"candidate not in plan {key}")
        reps = asr_by_cand.get(key, [])
        if len(reps) == 4 and r.get("per") not in ("", "None"):
            best = min(reps, key=lambda x: (float(x["per"]), int(x["edits"]),
                                            abs(int(x["hyp_phonemes"]) - int(x["reference_phonemes"])),
                                            int(x["repeat_index"])))
            if abs(float(r["per"]) - float(best["per"])) > 1e-12 or int(r["asr_edits"]) != int(best["edits"]):
                errors.append(f"candidate PER not independent best repeat {key}")
    counts["candidate_scores"] = len(cand)
    if mode == "FINAL" and len(cand) != 768:
        errors.append(f"candidate scores {len(cand)} != 768")

    # metric results
    mres = read_jsonl(root / "evidence/scoring/metric_results.jsonl")
    mseen = {}
    for r in mres:
        for fk in forbidden_keys(r):
            errors.append(f"forbidden text field metric:{fk}")
        key = (r.get("arm"), int(r.get("prompt_index", -1)),
               int(r.get("candidate_index", -1)), r.get("metric"))
        if key in mseen:
            errors.append(f"duplicate metric result {key}")
        mseen[key] = r
        if r.get("metric") not in METRICS:
            errors.append(f"unknown metric {r.get('metric')}")
        if r.get("metric") == "Q3O" and r.get("value") is not None:
            # reject silent 30-second audio truncation if duration metadata is present
            aud_s = (r.get("sub_scores") or {}).get("audio_seconds")
            if aud_s is not None and float(aud_s) <= 30.0:
                errors.append(f"Q3O truncated to <=30s {key}")
    counts["metric_results"] = len(mres)
    counts["metric_results_valid_values"] = sum(1 for r in mres if r.get("value") is not None and r.get("status") == "complete")
    if mode == "FINAL" and len(mres) != 3840:
        errors.append(f"metric results {len(mres)} != 3840")
    for m in METRICS:
        had = sum(1 for k in mseen if k[3] == m)
        counts[f"metric_{m}"] = had

    # selection consistency
    for arm in ("A", "B"):
        sel = read_csv(root / "evidence/scoring" / f"selected_192_{arm}.csv")
        sel_seen = set()
        for r in sel:
            try:
                i = int(r["prompt_index"]); j = int(r["candidate_index"])
            except Exception:
                errors.append(f"bad selected row {arm}")
                continue
            if i in sel_seen:
                errors.append(f"duplicate selected prompt {arm}:{i}")
            sel_seen.add(i)
            opts = [cand.get((arm, i, c)) for c in (0, 1)]
            if any(x is None or x.get("per") in ("", "None") for x in opts):
                continue
            def sk(x):
                return (float(x["per"]), int(x["asr_edits"]),
                        abs(int(x["asr_hyp_phonemes"]) - int(x["asr_ref_phonemes"])),
                        int(x["candidate_index"]))
            win = min(opts, key=sk)
            if int(win["candidate_index"]) != j:
                errors.append(f"selection differs from frozen best-of-2 {arm}:{i}")
        counts[f"selected_{arm}"] = len(sel)
        if mode == "FINAL" and len(sel) != 192:
            errors.append(f"selected {arm} {len(sel)} != 192")

    # cross-arm copy detection (two arms must not be wholesale copies)
    by_audio = {a: set() for a in ("A", "B")}
    for (arm, i, j), r in cand.items():
        if r.get("audio_sha256"):
            by_audio.setdefault(arm, set()).add(r["audio_sha256"])
    if by_audio.get("A") and by_audio["A"] == by_audio.get("B"):
        errors.append("cross-arm audio copy detected (identical complete audio hash sets)")
    counts["cross_arm_shared_audio_hashes"] = len(by_audio.get("A", set()) & by_audio.get("B", set()))

    # kernel trace evidence (optional until produced)
    kern_files = list((root / "evidence/kernel").glob("*summary.json"))
    if kern_files:
        arms_k = {}
        for p in kern_files:
            d = json.loads(p.read_text())
            arm = d.get("arm")
            rec = d.get("reconciliation") or {}
            if not isinstance(rec.get("raw_trace_events"), int) or rec["raw_trace_events"] <= 0:
                errors.append(f"empty trace {p.name}")
            if rec.get("gpu_events_filtered", 0) <= 0:
                errors.append(f"no GPU events in trace {p.name}")
            if rec.get("exported_gpu_event_rows") != rec.get("gpu_events_filtered"):
                errors.append(f"truncated timeline/export mismatch {p.name}")
            counts_k = d.get("decode_counts") or {}
            arm = d.get("arm")
            arms_k[arm] = counts_k
            if arm == "A" and (counts_k.get("int8_gemv_launches_total") or 0) != 0:
                errors.append("A trace has INT8 GEMV")
            if arm == "R":
                if (counts_k.get("int8_gemv_launches_total") or 0) <= 0:
                    errors.append("R trace missing INT8 GEMV")
                if (counts_k.get("fused_quant_launches_total") or 0) != 0:
                    errors.append("R trace has fused quant")
            if arm == "B":
                if (counts_k.get("int8_gemv_launches_total") or 0) <= 0:
                    errors.append("B trace missing INT8 GEMV")
                if (counts_k.get("fused_quant_launches_total") or 0) <= 0:
                    errors.append("B trace missing fused quant")
        counts["kernel_trace_arms"] = len(arms_k)
        if mode == "FINAL" and arms_k.keys() != {"A", "R", "B"}:
            errors.append(f"kernel trace arms {sorted(arms_k)} != A,R,B")
    elif mode == "FINAL":
        errors.append("missing kernel trace summary")

    # commit link verification (if claims file present)
    claims = root / "blog" / "CLAIMS.csv"
    if claims.is_file():
        for c in read_csv(claims):
            url = c.get("github_url", "")
            if url and ("blob/main" in url or "blob/master" in url):
                errors.append(f"non-fixed commit link in claim {c.get('claim_id')}")
            sha = c.get("source_commit", "")
            if sha and len(sha) != 40:
                errors.append(f"short/invalid commit link in claim {c.get('claim_id')}")

    # FINAL denominators summary
    if mode == "FINAL":
        for field, want in (("mechanism", 93), ("wsb_generation", 768),
                            ("asr_repeats", 3072), ("candidate_scores", 768),
                            ("metric_results", 3840), ("selected_A", 192),
                            ("selected_B", 192)):
            if counts.get(field) != want:
                errors.append(f"FINAL denominator {field}: {counts.get(field)} != {want}")
    return {"mode": mode, "passed": not errors, "counts": counts,
            "errors": errors[:200], "error_count": len(errors)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Q)
    ap.add_argument("--mode", choices=["PARTIAL", "FINAL"], default="PARTIAL")
    args = ap.parse_args()
    res = validate(args.root, args.mode)
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
