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
METRIC_UNITS = {"PER": "fraction", "SongBench": "0-10", "MuQ-MuLan": "cosine",
                "AllMusicCaps": "cosine", "Q3O": "0-5"}
METRIC_RANGES = {"PER": (0.0, None), "SongBench": (0.0, 10.0),
                 "MuQ-MuLan": (-1.000001, 1.000001),
                 "AllMusicCaps": (-1.000001, 1.000001), "Q3O": (0.0, 5.0)}


def finite_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def sha_ok(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def parse_finite(v):
    if v in ("", "None", None) or isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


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
        elif not finite_num(per) or abs(float(per) - edits / ref) > 1e-9:
            errors.append(f"wrong PER denominator/arithmetic {key}")
        if r.get("status") != "complete":
            errors.append(f"ASR repeat not complete {key}: {r.get('status')}")
        if not sha_ok(r.get("audio_sha256")) or not sha_ok(r.get("prepared_mp3_sha256")):
            errors.append(f"ASR audio hashes missing/invalid {key}")
        if r.get("truncated") and r.get("eos"):
            errors.append(f"ASR truncated/EOS contradiction {key}")
        if r.get("arm") not in ("A", "B"):
            errors.append(f"bad ASR arm {key}")
        p = plan.get((r.get("arm"), int(r.get("prompt_index", -1)),
                      int(r.get("candidate_index", -1))))
        if not p or p["slot_id"] != r.get("slot_id") or int(p["seed"]) != int(r.get("seed", -1)):
            errors.append(f"ASR roster/seed mismatch {key}")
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
            continue
        p = plan[key]
        if r.get("slot_id") != p["slot_id"] or int(r.get("seed", -1)) != int(p["seed"]):
            errors.append(f"candidate roster/seed mismatch {key}")
        if not sha_ok(r.get("audio_sha256")):
            errors.append(f"candidate audio hash invalid {key}")
        reps = asr_by_cand.get(key, [])
        for rep in reps:
            if rep.get("audio_sha256") != r.get("audio_sha256"):
                errors.append(f"candidate/ASR audio hash mismatch {key}")
            if rep.get("slot_id") != p["slot_id"] or int(rep.get("seed", -1)) != int(p["seed"]):
                errors.append(f"candidate/ASR identity mismatch {key}")
        if len(reps) == 4 and r.get("per") not in ("", "None"):
            if parse_finite(r.get("per")) is None:
                errors.append(f"candidate PER non-finite {key}")
            else:
                best = min(reps, key=lambda x: (float(x["per"]), int(x["edits"]),
                                                abs(int(x["hyp_phonemes"]) - int(x["reference_phonemes"])),
                                                int(x["repeat_index"])))
                if abs(float(r["per"]) - float(best["per"])) > 1e-12 or int(r["asr_edits"]) != int(best["edits"]):
                    errors.append(f"candidate PER not independent best repeat {key}")
        for col in ("songbench", "mulan", "allmusiccaps", "q3o"):
            v = r.get(col)
            if v not in ("", "None", None) and parse_finite(v) is None:
                errors.append(f"candidate {col} non-finite {key}")
        present_vals = [r.get(c) not in ("", "None", None)
                        for c in ("per", "songbench", "mulan", "allmusiccaps", "q3o")]
        if r.get("status") == "complete" and not all(present_vals):
            errors.append(f"candidate marked complete with missing metrics {key}")
        if all(present_vals) and r.get("status") != "complete":
            errors.append(f"candidate has all metrics but status not complete {key}")
    counts["candidate_scores"] = len(cand)
    if mode == "FINAL" and len(cand) != 768:
        errors.append(f"candidate scores {len(cand)} != 768")

    # metric results
    mres = read_jsonl(root / "evidence/scoring/metric_results.jsonl")
    mseen = {}
    valid_metric_keys = set()
    for r in mres:
        for fk in forbidden_keys(r):
            errors.append(f"forbidden text field metric:{fk}")
        key = (r.get("arm"), int(r.get("prompt_index", -1)),
               int(r.get("candidate_index", -1)), r.get("metric"))
        if key in mseen:
            errors.append(f"duplicate metric result {key}")
        mseen[key] = r
        metric = r.get("metric")
        if metric not in METRICS:
            errors.append(f"unknown metric {metric}")
            continue
        ckey = key[:3]
        p = plan.get(ckey)
        c = cand.get(ckey)
        if not p:
            errors.append(f"metric result not in plan {key}")
        if c is None:
            errors.append(f"metric result missing candidate row {key}")
        elif p is None:
            errors.append(f"metric result lacks plan row {key}")
        else:
            if r.get("slot_id") != p["slot_id"] or int(r.get("seed", -1)) != int(p["seed"]):
                errors.append(f"metric roster/seed mismatch {key}")
            if r.get("audio_sha256") != c.get("audio_sha256") or not sha_ok(r.get("audio_sha256")):
                errors.append(f"metric audio hash binding mismatch {key}")
        if r.get("unit") != METRIC_UNITS[metric]:
            errors.append(f"metric unit mismatch {key}: {r.get('unit')!r} != {METRIC_UNITS[metric]!r}")
        status = r.get("status")
        val = r.get("value")
        if val is None:
            if status == "complete":
                errors.append(f"metric complete with empty value {key}")
        else:
            if status != "complete":
                errors.append(f"metric has value but status not complete {key}: {status}")
            if not finite_num(val):
                errors.append(f"metric non-finite value {key}")
            else:
                lo, hi = METRIC_RANGES[metric]
                if float(val) < lo or (hi is not None and float(val) > hi):
                    errors.append(f"metric value out of range/unit mismatch {key}: {val}")
                if status == "complete":
                    valid_metric_keys.add(key)
        if metric == "PER" and val is not None:
            num, den = r.get("numerator"), r.get("denominator")
            if not isinstance(num, int) or not isinstance(den, int) or den <= 0 \
                    or abs(float(val) - num / den) > 1e-12:
                errors.append(f"metric PER numerator/denominator mismatch {key}")
        if metric == "Q3O" and val is not None:
            # reject silent 30-second audio truncation and full-audio mismatch
            aud_s = (r.get("sub_scores") or {}).get("audio_seconds")
            if aud_s is not None:
                if not finite_num(aud_s) or float(aud_s) <= 30.0:
                    errors.append(f"Q3O truncated to <=30s {key}")
                else:
                    gen = gen_by_slot.get((key[0], p["slot_id"])) if p else None
                    frames = ((gen or {}).get("audio") or {}).get("frames")
                    if isinstance(frames, int) and frames > 30 * 48000:
                        expected_s = frames / 48000.0
                        if float(aud_s) < expected_s - 1.0:
                            errors.append(f"Q3O audio shorter than generated full duration {key}: "
                                          f"{aud_s} < {expected_s}")
    # candidate table metric values must be the exact values from metric_results
    col_for = {"PER": "per", "SongBench": "songbench", "MuQ-MuLan": "mulan",
               "AllMusicCaps": "allmusiccaps", "Q3O": "q3o"}
    for (arm, i, j), c in cand.items():
        for metric, col in col_for.items():
            mr = mseen.get((arm, i, j, metric))
            cv = parse_finite(c.get(col))
            mv = parse_finite(mr.get("value")) if mr else None
            if cv is not None and mv is None:
                errors.append(f"candidate metric missing from metric_results {arm}:{i}:{j}:{metric}")
            elif cv is not None and abs(cv - mv) > 1e-9:
                errors.append(f"candidate/metric result value mismatch {arm}:{i}:{j}:{metric}")
            elif mr and mr.get("status") == "complete" and cv is None:
                errors.append(f"metric complete but candidate value empty {arm}:{i}:{j}:{metric}")
    counts["metric_results"] = len(mres)
    counts["metric_results_valid_values"] = len(valid_metric_keys)
    if mode == "FINAL" and len(mres) != 3840:
        errors.append(f"metric results {len(mres)} != 3840")
    for m in METRICS:
        had = sum(1 for k in valid_metric_keys if k[3] == m)
        counts[f"metric_{m}"] = had
        counts[f"metric_{m}_rows"] = sum(1 for k in mseen if k[3] == m)
        if mode == "FINAL" and had != 768:
            errors.append(f"FINAL metric {m} valid values {had} != 768")
    if mode == "FINAL" and len(valid_metric_keys) != 3840:
        errors.append(f"FINAL valid metric values {len(valid_metric_keys)} != 3840")

    # selection consistency and complete per-metric selected intersections
    selected_valid_prompts = {a: {m: set() for m in METRICS} for a in ("A", "B")}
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
                continue
            sel_seen.add(i)
            opts = [cand.get((arm, i, c)) for c in (0, 1)]
            if any(x is None or x.get("per") in ("", "None") for x in opts):
                errors.append(f"selected row lacks complete PER candidate pair {arm}:{i}")
                continue
            def sk(x):
                return (float(x["per"]), int(x["asr_edits"]),
                        abs(int(x["asr_hyp_phonemes"]) - int(x["asr_ref_phonemes"])),
                        int(x["candidate_index"]))
            win = min(opts, key=sk)
            if int(win["candidate_index"]) != j:
                errors.append(f"selection differs from frozen best-of-2 {arm}:{i}")
            if win.get("selected") not in ("True", True, "true"):
                errors.append(f"selected winner not flagged in candidate table {arm}:{i}")
            for metric, col in col_for.items():
                sv = parse_finite(r.get(col))
                cv = parse_finite(win.get(col))
                mr = mseen.get((arm, i, j, metric))
                mv = parse_finite(mr.get("value")) if mr else None
                if sv is not None:
                    if cv is None or abs(sv - cv) > 1e-9:
                        errors.append(f"selected value differs from candidate {arm}:{i}:{metric}")
                    if mv is None or abs(sv - mv) > 1e-9:
                        errors.append(f"selected value differs from metric result {arm}:{i}:{metric}")
                    if mr and mr.get("status") == "complete":
                        selected_valid_prompts[arm][metric].add(i)
                    else:
                        errors.append(f"selected value has non-complete metric {arm}:{i}:{metric}")
                elif mr and mr.get("status") == "complete":
                    errors.append(f"selected row empty despite complete metric {arm}:{i}:{metric}")
        counts[f"selected_{arm}"] = len(sel)
        if mode == "FINAL" and len(sel) != 192:
            errors.append(f"selected {arm} {len(sel)} != 192")
        for metric in METRICS:
            nvp = len(selected_valid_prompts[arm][metric])
            counts[f"selected_{arm}_{metric}_valid"] = nvp
            if mode == "FINAL" and nvp != 192:
                errors.append(f"FINAL selected {arm} {metric} complete values {nvp} != 192")
    for metric in METRICS:
        pa = selected_valid_prompts["A"][metric]
        pb = selected_valid_prompts["B"][metric]
        inter = pa & pb
        counts[f"paired_selected_{metric}"] = len(inter)
        if mode == "FINAL" and len(inter) != 192:
            errors.append(f"FINAL paired selected {metric} intersection {len(inter)} != 192")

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
