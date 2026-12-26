#!/usr/bin/env python3
"""Independent B-only recomputation from public execution-v1.2/int8-only files.

Public-only: reads the projected 384-row B roster, B generation rows, B ASR
repeats, B candidate scores, B selected rows and B metric results.  Never
requires A/R data and never fills missing values with zero.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import os
Q = Path(__file__).resolve().parents[1]
DEFAULT_D = Q / os.environ.get("YUE2_CAMPAIGN_REL", "execution-v1.2/int8-only")
METRICS = ("PER", "SongBench", "MuQ-MuLan", "AllMusicCaps", "Q3O")
COLS = {"PER": "per", "SongBench": "songbench", "MuQ-MuLan": "mulan",
        "AllMusicCaps": "allmusiccaps", "Q3O": "q3o"}
UNITS = {"PER": "fraction", "SongBench": "0-10", "MuQ-MuLan": "cosine",
         "AllMusicCaps": "cosine", "Q3O": "0-5"}


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_json(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def read_jsonl(p: Path):
    if not p.is_file():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def read_csv(p: Path):
    if not p.is_file():
        return []
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def num(v):
    if v in (None, "", "None", "PENDING"):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_D)
    ap.add_argument("--mode", choices=["PARTIAL", "FINAL"], default="PARTIAL")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    root = args.root.resolve()
    errors: list[str] = []

    # 1. B roster projection and frozen source binding.
    roster = read_csv(root / "protocol" / "wsb_slots_B_384.csv")
    proj = read_json(root / "protocol" / "roster_projection.json", {}) or {}
    if len(roster) != 384:
        errors.append(f"B roster rows {len(roster)} != 384")
    plan = {}
    for k, r in enumerate(roster):
        if r.get("arm") != "B":
            errors.append(f"non-B roster row at {k}: {r.get('arm')}")
            continue
        i, j = int(r["prompt_index"]), int(r["candidate_index"])
        sid = f"B_p{i:03d}_c{j}"
        if r.get("slot_id") != sid or int(r["seed"]) != (831001, 831019)[j] + i:
            errors.append(f"B roster slot/seed mismatch {sid}")
        plan[(i, j)] = r
    if len(plan) != 384:
        errors.append(f"B roster unique keys {len(plan)} != 384")
    if proj.get("source_rows") != 768 or proj.get("projection_rows") != 384:
        errors.append("B roster projection counts invalid")
    if proj.get("source_sha256") != "83c9fc709e5b4b45e7db51b0427efb94f9f0b15374b1e0ec18ce8fa8220d7c37":
        errors.append("frozen 768-row source sha mismatch")
    if sha_file(root / "protocol" / "wsb_slots_B_384.csv") != proj.get("projection_sha256"):
        errors.append("B roster projection sha mismatch")

    # 2. B-only generation rows.
    gen_rows = read_jsonl(root / "generation_runs_B.jsonl")
    gen = {}
    for r in gen_rows:
        if r.get("arm") != "B" or not str(r.get("slot_id", "")).startswith("B_"):
            errors.append(f"non-B generation row: {r.get('arm')}:{r.get('slot_id')}")
            continue
        sid = r["slot_id"]
        if sid in gen:
            errors.append(f"duplicate B generation {sid}")
        i, j = int(r.get("prompt_index", -1)), int(r.get("candidate_index", -1))
        p = plan.get((i, j))
        if not p or p["slot_id"] != sid or int(r.get("seed", -1)) != int(p["seed"]):
            errors.append(f"B generation roster/seed mismatch {sid}")
        if r.get("status") != "success":
            errors.append(f"B generation non-success {sid}")
        aud = r.get("audio") or {}
        if aud.get("source_wav_subtype") != "FLOAT" or aud.get("pcm24_subtype") != "PCM_24":
            errors.append(f"B generation bad WAV/FLAC subtype {sid}")
        if aud.get("flac_sha256") != r.get("flac_pcm24_sha256") or not aud.get("flac_sha256"):
            errors.append(f"B generation FLAC hash mismatch {sid}")
        if aud.get("pcm24_int32_samples_sha256") != r.get("pcm24_samples_sha256"):
            errors.append(f"B generation PCM24 sample hash mismatch {sid}")
        rt = r.get("runtime_identity") or {}
        qd = rt.get("quant_dispatch") or {}
        npatched = (rt.get("patch_info") or {}).get("patched_modules", rt.get("patched_modules"))
        if not (rt.get("int8_enabled") is True and qd.get("fused") is True and npatched == 165):
            errors.append(f"B generation runtime identity invalid {sid}")
        if r.get("campaign_id") != "MISSION YuE2 INT8 1.3 ROCm 10.1.0 Restored Production Candidate" \
                and (root / "ENVIRONMENT_MANIFEST.json").is_file():
            # v1.3 campaign binding (v1.2 historical rows are not used in v1.3 root)
            errors.append(f"B generation campaign_id mismatch {sid}")
        if (root / "RUNTIME_FINGERPRINT.json").is_file():
            import json as _j
            _rf = _j.loads((root / "RUNTIME_FINGERPRINT.json").read_text())
            _want = _rf.get("fingerprint_sha256")
            if _want and r.get("runtime_fingerprint") and r.get("runtime_fingerprint") != _want:
                errors.append(f"B generation runtime_fingerprint mismatch {sid}")
        gen[sid] = r
    gen_keys = {(int(r["prompt_index"]), int(r["candidate_index"])) for r in gen.values()}

    # 3. ASR repeats and best-repeat derivation.
    asr = read_jsonl(root / "asr_repeats_B.jsonl")
    reps_by = {}
    backend_counts = {}
    for r in asr:
        if r.get("arm") != "B" or not str(r.get("slot_id", "")).startswith("B_"):
            errors.append(f"non-B ASR repeat {r.get('arm')}:{r.get('slot_id')}")
            continue
        key = (int(r["prompt_index"]), int(r["candidate_index"]))
        reps_by.setdefault(key, []).append(r)
        b = r.get("asr_backend") or r.get("backend")
        if not b:
            errors.append(f"ASR repeat missing backend binding {key}:r{r.get('repeat_index')}")
            b = "MISSING"
        backend_counts[b] = backend_counts.get(b, 0) + 1
        p = plan.get(key)
        if not p or p["slot_id"] != r.get("slot_id") or int(r.get("seed", -1)) != int(p["seed"]):
            errors.append(f"ASR roster/seed mismatch {key}")
        ref, ed = r.get("reference_phonemes"), r.get("edits")
        if not isinstance(ref, int) or ref <= 0 or not isinstance(ed, int):
            errors.append(f"ASR denominator invalid {key}:r{r.get('repeat_index')}")
        elif num(r.get("per")) is None or abs(float(r["per"]) - ed / ref) > 1e-9:
            errors.append(f"ASR PER arithmetic mismatch {key}:r{r.get('repeat_index')}")
        if r.get("status") != "complete" or not r.get("audio_sha256"):
            errors.append(f"ASR incomplete/hash missing {key}:r{r.get('repeat_index')}")
    best_by_key = {}
    for key, rows in reps_by.items():
        if sorted(int(x.get("repeat_index", -1)) for x in rows) != [0, 1, 2, 3]:
            errors.append(f"ASR repeats not exactly 0..3 for {key}")
            continue
        if len({x.get("prepared_mp3_sha256") for x in rows}) > 1:
            errors.append(f"ASR repeats use different prepared audio for {key}")
        best = min(rows, key=lambda x: (float(x["per"]), int(x["edits"]),
                                        abs(int(x["hyp_phonemes"]) - int(x["reference_phonemes"])),
                                        int(x["repeat_index"])))
        best_by_key[key] = best

    if len(backend_counts) > 1 or "MISSING" in backend_counts:
        errors.append(f"cross-backend/missing ASR backend in primary B table: {sorted(backend_counts)}")
    # 4. Candidate table (384 projected rows with PENDING for absent data).
    cand_rows = read_csv(root / "candidate_scores_B.csv")
    if len(cand_rows) != 384:
        errors.append(f"candidate_scores_B rows {len(cand_rows)} != 384")
    cand = {}
    valid_cand_keys = set()
    for r in cand_rows:
        if r.get("arm") != "B":
            errors.append(f"non-B candidate row {r.get('arm')}:{r.get('slot_id')}")
            continue
        key = (int(r["prompt_index"]), int(r["candidate_index"]))
        if key in cand:
            errors.append(f"duplicate candidate row {key}")
        cand[key] = r
        p = plan.get(key)
        if not p or p["slot_id"] != r.get("slot_id") or int(r.get("seed", -1)) != int(p["seed"]):
            errors.append(f"candidate roster/seed mismatch {key}")
        if r.get("slot_id") not in gen:
            # PENDING generation (or scoring-before-generation) row: no numeric values allowed
            if any(num(r.get(col)) is not None for col in COLS.values()):
                errors.append(f"candidate without generation has scores {key}")
            continue
        if r.get("status") in ("PENDING_GENERATION", "PENDING_SCORING") or not r.get("audio_sha256"):
            continue
        valid_cand_keys.add(key)
        if r.get("audio_sha256") != (gen[r["slot_id"]].get("audio") or {}).get("flac_sha256"):
            errors.append(f"candidate audio hash differs from generation {key}")
        best = best_by_key.get(key)
        if best is not None:
            if num(r.get("per")) is None or abs(num(r["per"]) - float(best["per"])) > 1e-12:
                errors.append(f"candidate PER differs from derived best repeat {key}")
            if str(r.get("asr_edits")) != str(best["edits"]):
                errors.append(f"candidate edits differ from derived best repeat {key}")
            if r.get("audio_sha256") != best.get("audio_sha256"):
                errors.append(f"candidate/ASR audio hash mismatch {key}")
        present = [num(r.get(COLS[m])) is not None for m in METRICS]
        if all(present) != (r.get("status") == "complete"):
            errors.append(f"candidate status/complete mismatch {key}")


    # 5. Metric results and identity binding.
    mres = read_jsonl(root / "metric_results_B.jsonl")
    mby = {}
    valid_m = set()
    per_backends = set()
    for r in mres:
        if r.get("arm") != "B" or not str(r.get("slot_id", "")).startswith("B_"):
            errors.append(f"non-B metric result {r.get('arm')}:{r.get('slot_id')}")
            continue
        key = (int(r["prompt_index"]), int(r["candidate_index"]), r.get("metric"))
        if key in mby:
            errors.append(f"duplicate metric result {key}")
        mby[key] = r
        m = r.get("metric")
        if m not in METRICS:
            errors.append(f"unknown metric {m}")
            continue
        if r.get("unit") != UNITS[m]:
            errors.append(f"metric unit mismatch {key}")
        p = plan.get(key[:2])
        if not p or r.get("slot_id") != p["slot_id"] or int(r.get("seed", -1)) != int(p["seed"]):
            errors.append(f"metric roster/seed mismatch {key}")
        c = cand.get(key[:2])
        if not c or r.get("audio_sha256") != c.get("audio_sha256") or not r.get("audio_sha256"):
            errors.append(f"metric audio binding mismatch {key}")
        v = num(r.get("value"))
        if v is not None:
            if r.get("status") != "complete":
                errors.append(f"metric has value but not complete {key}")
            else:
                valid_m.add(key)
            lo, hi = {"PER": (0.0, None), "SongBench": (0.0, 10.0), "MuQ-MuLan": (-1.000001, 1.000001),
                      "AllMusicCaps": (-1.000001, 1.000001), "Q3O": (0.0, 5.0)}[m]
            if v < lo or (hi is not None and v > hi):
                errors.append(f"metric out of range {key}: {v}")
            if m == "PER":
                if not isinstance(r.get("numerator"), int) or not isinstance(r.get("denominator"), int) \
                        or r["denominator"] <= 0 or abs(v - r["numerator"] / r["denominator"]) > 1e-12:
                    errors.append(f"PER numerator/denominator mismatch {key}")
                pb = r.get("asr_backend")
                if not pb or pb != (best_by_key.get(key[:2]) or {}).get("asr_backend"):
                    errors.append(f"PER metric ASR backend binding mismatch {key}: {pb}")
                else:
                    per_backends.add(pb)
            if m == "Q3O":
                aud = (r.get("sub_scores") or {}).get("audio_seconds")
                if not isinstance(aud, (int, float)) or aud <= 30.0:
                    errors.append(f"Q3O truncated/invalid audio duration {key}: {aud}")
        elif r.get("status") == "complete":
            errors.append(f"metric complete with empty value {key}")
    if per_backends and (len(per_backends) > 1 or (backend_counts and per_backends != set(backend_counts))):
        errors.append(f"PER metric backends disagree with ASR repeat backends: {sorted(per_backends)} vs {sorted(backend_counts)}")
    # candidate table exact agreement with metric results
    for key, c in cand.items():
        for m, col in COLS.items():
            cv, mv = num(c.get(col)), num(mby.get((*key, m), {}).get("value"))
            if cv is not None and (mv is None or abs(cv - mv) > 1e-9):
                errors.append(f"candidate/metric mismatch {key}:{m}")
            if mv is not None and (cv is None or abs(cv - mv) > 1e-9):
                errors.append(f"metric/candidate mismatch {key}:{m}")
            if (cv is not None) != ((*key, m) in valid_m):
                errors.append(f"metric validity mismatch {key}:{m}")

    # 6. Independent B-only best-of-2 selection and aggregates.
    selection = {}
    by_prompt = {}
    for (i, j), r in cand.items():
        by_prompt.setdefault(i, {})[j] = r
    for i, opts in by_prompt.items():
        if set(opts) != {0, 1}:
            continue
        if any(num(opts[j].get("per")) is None for j in (0, 1)):
            continue
        if any(opts[j].get("audio_sha256") in ("", None) for j in (0, 1)):
            continue
        win = min((opts[0], opts[1]), key=lambda x: (
            num(x["per"]), int(x["asr_edits"]),
            abs(int(x["asr_hyp_phonemes"]) - int(x["asr_ref_phonemes"])),
            int(x["candidate_index"])))
        selection[i] = int(win["candidate_index"])
    committed = read_csv(root / "selected_192_B.csv")
    com_map = {}
    for r in committed:
        i = int(r["prompt_index"])
        if i in com_map:
            errors.append(f"duplicate selected prompt {i}")
        com_map[i] = int(r["candidate_index"])
        if int(r["candidate_index"]) != selection.get(i):
            errors.append(f"selected winner differs from recomputation prompt {i}")
        c = cand.get((i, int(r["candidate_index"])))
        if not c:
            errors.append(f"selected row has no candidate {i}")
            continue
        for m, col in COLS.items():
            sv, cv = num(r.get(col)), num(c.get(col))
            if (sv is None) != (cv is None) or (sv is not None and abs(sv - cv) > 1e-9):
                errors.append(f"selected/candidate mismatch {i}:{m}")
        if r.get("audio_sha256") != c.get("audio_sha256"):
            errors.append(f"selected audio mismatch {i}")
    if set(com_map) != set(selection):
        errors.append(f"selected prompt set mismatch: committed={len(com_map)} derived={len(selection)}")

    # aggregates by slice/language (missing PENDING excluded, never zero-filled)
    tpath = root / "protocol" / "targets_languages.json"
    if not tpath.is_file():
        tpath = Q / "protocol/targets_languages.json"
    targets = {int(x["prompt_index"]): x["lang"] for x in (read_json(tpath, []) or [])}
    def summarize(keys, selected=False):
        rows = [cand[k] for k in keys if k in cand]
        sel = selection
        if selected:
            rows = [cand[(i, sel[i])] for i in keys if i in sel and (i, sel[i]) in cand]
        n = len(rows)
        out = {"n": n}
        for m in METRICS:
            col = COLS[m]
            if m == "PER":
                good = [r for r in rows if num(r.get("per")) is not None]
                ed = sum(int(r["asr_edits"]) for r in good)
                den = sum(int(r["asr_ref_phonemes"]) for r in good)
                out["PER_micro_pct"] = 100.0 * ed / den if den else None
                out["PER_n"] = len(good); out["PER_edits"] = ed; out["PER_ref_phonemes"] = den
            else:
                vals = [num(r.get(col)) for r in rows if num(r.get(col)) is not None]
                out[m + "_mean"] = sum(vals) / len(vals) if vals else None
                out[m + "_n"] = len(vals)
        return out
    all_keys = sorted(k for k, r in cand.items()
                      if any(num(r.get(col)) is not None for col in COLS.values()))
    zh_keys = [k for k in all_keys if targets.get(k[0]) == "zh"]
    en_keys = [k for k in all_keys if targets.get(k[0]) == "en"]
    zh_prompts = {i for i, lang in targets.items() if lang == "zh"}
    en_prompts = {i for i, lang in targets.items() if lang == "en"}
    aggregates = {
        "all_384_scored": summarize(all_keys),
        "selected_192": summarize(sorted(selection), selected=True),
        "zh_candidates": summarize(zh_keys),
        "en_candidates": summarize(en_keys),
        "zh_selected": summarize(sorted(zh_prompts), selected=True),
        "en_selected": summarize(sorted(en_prompts), selected=True),
    }
    selected_values = sum(1 for r in committed for m in METRICS if num(r.get(COLS[m])) is not None)
    counts = {
        "roster_B": len(plan),
        "generation_B": len(gen),
        "generation_missing_B": len(set(plan) - gen_keys),
        "asr_repeats_B": len(asr),
        "asr_candidates_4_repeats_B": len(best_by_key),
        "candidate_rows_scored_B": len(valid_cand_keys),
        "metric_results_B": len(mres),
        "metric_results_valid_B": len(valid_m),
        "selected_B": len(selection),
        "selected_rows_committed_B": len(committed),
        "selected_metric_values_B": selected_values,
        "new_A_jobs": 0,
        "asr_backends": backend_counts,
    }
    for m in METRICS:
        counts["metric_" + m] = sum(1 for k in valid_m if k[2] == m)
        counts["selected_" + m] = sum(1 for r in committed if r.get(COLS[m]) not in ("", "PENDING", None))
        counts["selected_five_complete"] = sum(1 for r in committed if all(num(r.get(COLS[m])) is not None for m in METRICS))
    if args.mode == "FINAL":
        wants = {"roster_B": 384, "generation_B": 384, "generation_missing_B": 0,
                 "asr_repeats_B": 1536, "asr_candidates_4_repeats_B": 384,
                 "candidate_rows_scored_B": 384, "metric_results_B": 1920,
                 "metric_results_valid_B": 1920, "selected_B": 192,
                 "selected_rows_committed_B": 192, "selected_metric_values_B": 960}
        for k, want in wants.items():
            if counts.get(k) != want:
                errors.append(f"FINAL coverage {k}={counts.get(k)} != {want}")
        for m in METRICS:
            if counts["metric_" + m] != 384:
                errors.append(f"FINAL metric {m} valid {counts['metric_'+m]} != 384")
            if counts["selected_" + m] != 192:
                errors.append(f"FINAL selected {m} valid {counts['selected_'+m]} != 192")
    out = {"schema": "yue2-qual-b-only-independent-recompute/1", "mode": args.mode,
           "passed": not errors, "counts": counts, "aggregates": aggregates,
           "errors": errors[:200], "error_count": len(errors)}
    dest = args.out or (root / "analysis" / "recomputed_public_B.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
