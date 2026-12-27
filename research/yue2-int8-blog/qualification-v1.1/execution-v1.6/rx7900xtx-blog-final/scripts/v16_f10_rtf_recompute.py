#!/usr/bin/env python3
"""v1.6 F10 RTF repair/recompute: RTF_FULL_384.csv + cohort stats from raw.

The v1.5 (and F-copied) RTF_FULL_384.csv had ONE ambiguous boolean column
"selected" that was actually the v14-fallback selection (sha of the file
88fe4ac4...). The v15-native selection differs on 55 prompts / 110 slot ids.
This script regenerates the per-row RTF table from raw generation_runs_B.jsonl
and writes explicit cohort flags:

  selected_v14_fallback  : winner of v14 fallback PER (D candidate_scores)
  selected_v15_native    : winner of v15 native PER   (F candidate_scores)
  selected_v16_final     : winner derived from the current v16 candidate scores
                           under the frozen selection tuple; no accepted v1.6
                           production change exists in F at this snapshot, and
                           the derivation reproduces the v15 native selection
                           exactly (n=192).  NOT hardcoded: it is recomputed from
                           F/candidate_scores_B.csv by the same tuple rule.

RTF contract (v1.5 formula, unchanged):
  audio_seconds = audio.frames / 48000
  rtf           = client_wall_s / audio_seconds
  weighted_rtf  = sum(client_wall_s) / sum(audio_seconds)
  P50 / P95     = linear-interpolated percentile on sorted rtf values (numpy linear)

Writes (defaults under F):
  RTF_FULL_384.csv
  analysis/f10_v16/RTF_COHORTS.json
  analysis/f10_v16/RTF_COHORTS.csv
  analysis/f10_v16/RTF_REPAIR_AUDIT.json

Run:  python3 F/scripts/v16_f10_rtf_recompute.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import v16_f10_metrics_lib as lib

F_DEFAULT = Path(__file__).resolve().parents[1]

EXPECTED = {
    "generation_runs": "5d2bfb541f635661349d55c2c0f8bf75c791dc76f9508957b17271c6f2d624c9",
    "candidate_scores_native": "58b7a00cb9413dc5584d7304a1e4810274475bb4bfc88354e4ff7f458d72f551",
    "candidate_scores_fallback": "70aa37886e1f29818d87732653df99a1e74df5911d6bbceaa4ab85cc30b1b483",
    "selected_192_native": "4a45a0293db63285538235efcc3a5fa473b37507197a3b3fd70ff8cb58235cde",
    "rtf_pre_repair": "88fe4ac4a57c265cabd5a24050e323a4c57f6926bcf04cbc3f407b0724c9521f",
}

TARGETS = {
    "all_384.weighted_rtf": 0.93815195,
    "selected_v14_fallback.weighted_rtf": 0.93122142,
    "selected_v14_fallback.n_rtf_lt_1": 160,
    "selected_v15_native.weighted_rtf": 0.92740219,
    "selected_v15_native.p50_rtf": 0.90475641,
    "selected_v15_native.p95_rtf": 1.06144674,
    "selected_v15_native.n_rtf_lt_1": 164,
}

COHORT_FLAGS = ["selected_v14_fallback", "selected_v15_native", "selected_v16_final"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def slot_set(rows):
    return {r["slot_id"] for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f-dir", type=Path, default=F_DEFAULT)
    ap.add_argument("--languages", type=Path, default=None)
    args = ap.parse_args()
    F = args.f_dir.resolve()
    outdir = F / "analysis" / "f10_v16"
    outdir.mkdir(parents=True, exist_ok=True)

    gen_path = F / "generation_runs_B.jsonl"
    cs_native_path = F / "candidate_scores_B.csv"
    cs_fallback_path = F / "v14_fallback_inherited" / "candidate_scores_B.csv"
    sel_native_path = F / "selected_192_B.csv"
    sel_fallback_path = F / "v14_fallback_inherited" / "selected_192_B.csv"
    pre_rtf_path = outdir / "RTF_FULL_384_pre_repair_v15.csv"
    if not pre_rtf_path.exists():
        pre_rtf_path = F / "RTF_FULL_384.csv"

    # --- input hashes / identity ---
    hs = {
        "generation_runs": sha256(gen_path),
        "candidate_scores_native": sha256(cs_native_path),
        "candidate_scores_fallback": sha256(cs_fallback_path),
        "selected_192_native": sha256(sel_native_path),
        "selected_192_fallback": sha256(sel_fallback_path),
        "rtf_pre_repair": sha256(pre_rtf_path),
    }
    for k in ("generation_runs", "candidate_scores_native", "candidate_scores_fallback", "selected_192_native", "rtf_pre_repair"):
        if hs[k] != EXPECTED[k]:
            raise SystemExit("input sha changed for %s: %s" % (k, hs[k]))

    # --- language map (v1.4 protocol file, read-only; F has no protocol copy) ---
    if args.languages is not None:
        lang_path = args.languages.resolve()
    else:
        lang_path = F.parents[1] / "execution-v1.4" / "rx7900xtx-wsl2-int8-only" / "protocol" / "targets_languages.json"
    if not lang_path.exists():
        raise SystemExit("targets_languages.json not found: %s" % lang_path)
    lang_rows = json.loads(lang_path.read_text())
    langs = {int(x["prompt_index"]): x["lang"] for x in lang_rows}
    if len(langs) != 192 or set(langs.values()) != {"zh", "en"}:
        raise SystemExit("unexpected language map")

    # --- raw generation ledger and per-row RTF ---
    gen = [json.loads(l) for l in open(gen_path) if l.strip()]
    if len(gen) != 384 or len({r["slot_id"] for r in gen}) != 384:
        raise SystemExit("generation_runs_B.jsonl is not 384 unique slots")
    by_slot = {r["slot_id"]: r for r in gen}
    for r in gen:
        if int(r["audio"]["sample_rate"]) != 48000:
            raise SystemExit("non-48000 sample rate: " + r["slot_id"])
        if r["status"] != "success":
            raise SystemExit("non-success generation row: " + r["slot_id"])
        if r["slot_id"] != "B_p%03d_c%d" % (int(r["prompt_index"]), int(r["candidate_index"])):
            raise SystemExit("slot_id mismatch: " + r["slot_id"])

    # --- derive all three selection cohorts from source candidate_scores by rule ---
    nat_cs = read_csv(cs_native_path)
    fb_cs = read_csv(cs_fallback_path)
    w14 = lib.compute_prompt_winners(fb_cs)
    w15 = lib.compute_prompt_winners(nat_cs)
    w16 = lib.compute_prompt_winners(nat_cs)  # same current v16 candidate scores; derived, not hardcoded

    sel14 = {w14[i]["slot_id"] for i in range(192)}
    sel15 = {w15[i]["slot_id"] for i in range(192)}
    sel16 = {w16[i]["slot_id"] for i in range(192)}
    sel14_file = slot_set(read_csv(sel_fallback_path))
    sel15_file = slot_set(read_csv(sel_native_path))
    if sel14 != sel14_file:
        raise SystemExit("derived v14 selection != v14_fallback_inherited/selected_192_B.csv")
    if sel15 != sel15_file:
        raise SystemExit("derived v15 selection != selected_192_B.csv")
    if sel16 != sel15:
        raise SystemExit("derived v16 selection != v15 selection (production assumption changed?)")

    flags = {
        "selected_v14_fallback": sel14,
        "selected_v15_native": sel15,
        "selected_v16_final": sel16,
    }

    # --- rebuild per-row RTF records from raw (same rounding as v1.5 table) ---
    out_rows = []
    for r in gen:
        slot = r["slot_id"]
        pi = int(r["prompt_index"]); ci = int(r["candidate_index"])
        frames = int(r["audio"]["frames"])
        sec = frames / 48000.0
        cw = float(r["client_wall_s"])
        rtf = cw / sec
        yt = r.get("yue2_timing", {})
        st = r.get("yue2_stage_seconds", {})
        rec = {
            "slot_id": slot,
            "prompt_index": pi,
            "candidate_index": ci,
            "language": langs[pi],
            "selected_v14_fallback": slot in sel14,
            "selected_v15_native": slot in sel15,
            "selected_v16_final": slot in sel16,
            "audio_seconds": round(sec, 6),
            "client_wall_s": round(cw, 6),
            "rtf": round(rtf, 8),
            "server_inference_s": round(float(r.get("server_inference_s") or 0.0), 3),
            "abc_seconds": round(float(yt.get("abc", {}).get("seconds", 0.0) or 0.0), 3),
            "semantic_seconds": round(float(yt.get("semantic", {}).get("seconds", 0.0) or 0.0), 3),
            "nar_seconds": round(float(st.get("yue2_nar_seconds", 0.0) or 0.0), 3),
            "vae_decode_seconds": round(float(st.get("yue2_vae_decode_seconds", 0.0) or 0.0), 3),
            "vae_write_seconds": round(float(st.get("yue2_vae_write_seconds", 0.0) or 0.0), 3),
            "peak_memory_mb": r.get("peak_memory_mb"),
            "attempts_used": r.get("attempts_used"),
            "stop_abc": r.get("stop", {}).get("abc", {}).get("stop_reason"),
            "stop_semantic": r.get("stop", {}).get("semantic", {}).get("stop_reason"),
        }
        out_rows.append(rec)
    # Keep generation-ledger order, exactly as the pre-repair v1.5 RTF table did.

    fields = list(out_rows[0].keys())
    out_path = F / "RTF_FULL_384.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(out_rows)

    # --- audit old file: reconstruction must match old except cohort columns ---
    old = read_csv(pre_rtf_path)
    old_by = {r["slot_id"]: r for r in old}
    if set(old_by) != set(by_slot):
        raise SystemExit("pre-repair RTF slots != raw generation slots")
    old_other_cols = [k for k in old[0].keys() if k != "selected"]
    mismatches = []
    for rec in out_rows:
        o = old_by[rec["slot_id"]]
        for k in old_other_cols:
            if o.get(k) != str(rec[k]) and o.get(k) != ("" if rec[k] is None else str(rec[k])):
                mismatches.append((rec["slot_id"], k, o.get(k), rec.get(k)))
    if mismatches:
        raise SystemExit("RTF reconstruction mismatch vs pre-repair: %r" % mismatches[:5])
    old_sel = {r["slot_id"] for r in old if r.get("selected") == "True"}
    old_sel_is = ("v14_fallback" if old_sel == sel14 else ("v15_native" if old_sel == sel15 else "unknown"))
    if old_sel_is != "v14_fallback":
        raise SystemExit("unexpected old selected column semantics: " + old_sel_is)
    old_symdiff_v15 = len(old_sel ^ sel15)

    # --- cohort statistics from raw unrounded values ---
    def rows_for(slots):
        rs = [by_slot[s] for s in slots]
        return rs

    def stats(slots):
        rs = rows_for(slots)
        audio = [r["audio"]["frames"] / 48000.0 for r in rs]
        wall = [float(r["client_wall_s"]) for r in rs]
        rt = [w / a for w, a in zip(wall, audio)]
        s = lib.cohort_stats(rt, wall, audio)
        s["sum_server_inference_s"] = sum(float(r.get("server_inference_s") or 0.0) for r in rs)
        return s

    all_slots = sorted(by_slot)
    cohorts = {
        "all_384": stats(all_slots),
        "selected_v14_fallback": stats(sel14),
        "selected_v15_native": stats(sel15),
        "selected_v16_final": stats(sel16),
    }

    # --- exact target checks (from PREREGISTRATION_V16 f10.reference_targets_v15) ---
    checks = {
        "all_384.weighted_rtf": round(cohorts["all_384"]["weighted_rtf"], 8) == TARGETS["all_384.weighted_rtf"],
        "selected_v14_fallback.weighted_rtf": round(cohorts["selected_v14_fallback"]["weighted_rtf"], 8) == TARGETS["selected_v14_fallback.weighted_rtf"],
        "selected_v14_fallback.n_rtf_lt_1": cohorts["selected_v14_fallback"]["n_rtf_lt_1"] == TARGETS["selected_v14_fallback.n_rtf_lt_1"],
        "selected_v15_native.weighted_rtf": round(cohorts["selected_v15_native"]["weighted_rtf"], 8) == TARGETS["selected_v15_native.weighted_rtf"],
        "selected_v15_native.p50_rtf": round(cohorts["selected_v15_native"]["p50_rtf"], 8) == TARGETS["selected_v15_native.p50_rtf"],
        "selected_v15_native.p95_rtf": round(cohorts["selected_v15_native"]["p95_rtf"], 8) == TARGETS["selected_v15_native.p95_rtf"],
        "selected_v15_native.n_rtf_lt_1": cohorts["selected_v15_native"]["n_rtf_lt_1"] == TARGETS["selected_v15_native.n_rtf_lt_1"],
        "selected_v16_final_equals_selected_v15_native": sel16 == sel15,
    }
    if not all(checks.values()):
        raise SystemExit("target check failed: %r" % [k for k, v in checks.items() if not v])

    # --- by-language extra context (all 384, descriptive) ---
    by_lang = {}
    for lg in ("en", "zh"):
        s = {x for x in all_slots if langs[int(by_slot[x]["prompt_index"])] == lg}
        by_lang[lg] = stats(s)

    cohorts_doc = {
        "schema": "yue2-v16-f10-rtf-cohorts/1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "formula": {
            "audio_seconds": "audio.frames / 48000 (sample_rate verified 48000 for all 384 rows)",
            "rtf": "client_wall_s / audio_seconds",
            "weighted_rtf": "sum(client_wall_s) / sum(audio_seconds)",
            "mean_rtf": "arithmetic mean of the 384 per-row rtf values",
            "p50_p95": "linear-interpolated percentile on sorted per-row rtf (numpy default linear / type 7): k=(n-1)*p/100",
            "n_rtf_lt_1": "count of per-row rtf < 1 (raw, unrounded)",
            "note": "offline generation; client_wall_s includes request round trip; not streaming/full-duplex",
        },
        "cohort_definitions": {
            "all_384": "all 384 decoded candidate audio files (192 prompts x c0,c1)",
            "selected_v14_fallback": "v14 fallback PER winner per prompt (D candidate_scores_B.csv), n=192",
            "selected_v15_native": "v15 native PER winner per prompt (F candidate_scores_B.csv), n=192",
            "selected_v16_final": "v16 candidate_scores selection by frozen tuple; equals v15 native at this snapshot (no accepted v1.6 production change), n=192",
        },
        "cohorts": cohorts,
        "by_language_all_384": by_lang,
        "selection_sets": {
            "selected_v14_fallback_n": len(sel14),
            "selected_v15_native_n": len(sel15),
            "selected_v16_final_n": len(sel16),
            "v14_vs_v15_symmetric_difference_n": len(sel14 ^ sel15),
            "v14_vs_v15_intersection_n": len(sel14 & sel15),
            "v14_vs_v15_union_n": len(sel14 | sel15),
        },
        "checks": checks,
        "targets": TARGETS,
        "inputs": hs,
        "languages_source": str(lang_path),
        "languages_source_sha256": sha256(lang_path),
        "v16_derivation": "compute_prompt_winners(F/candidate_scores_B.csv) with frozen tuple (per, asr_edits, |hyp-ref|, candidate_index); equals selected_192_B.csv exactly. Regenerate if a v1.6 production change lands.",
        "v16_selection_equals_v15": sel16 == sel15,
    }
    (outdir / "RTF_COHORTS.json").write_text(json.dumps(cohorts_doc, indent=2) + chr(10))

    # flat cohort CSV
    cc = outdir / "RTF_COHORTS.csv"
    cfields = ["cohort", "n", "weighted_rtf", "mean_rtf", "p50_rtf", "p95_rtf", "min_rtf", "max_rtf",
               "n_rtf_lt_1", "sum_client_wall_s", "sum_audio_seconds", "sum_server_inference_s"]
    with open(cc, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cfields); w.writeheader()
        for name in ("all_384", "selected_v14_fallback", "selected_v15_native", "selected_v16_final"):
            row = {"cohort": name}; row.update({k: cohorts[name].get(k) for k in cfields[1:]})
            w.writerow(row)

    audit = {
        "schema": "yue2-v16-f10-rtf-repair/1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "REPAIRED_VERIFIED",
        "input_hashes": hs,
        "output_hashes": {"RTF_FULL_384": sha256(out_path), "RTF_COHORTS": sha256(outdir / "RTF_COHORTS.json"),
                          "RTF_COHORTS_csv": sha256(cc)},
        "defect": {
            "description": "v1.5 RTF_FULL_384.csv had a single ambiguous boolean column 'selected' that was the v14-fallback selection (not the v15-native selection). It is replaced by three explicit cohort flags.",
            "old_selected_semantics": old_sel_is,
            "old_selected_true_n": len(old_sel),
            "old_selected_equals_v14_fallback": old_sel == sel14,
            "old_selected_equals_v15_native": old_sel == sel15,
            "old_vs_v15_symmetric_difference_n": old_symdiff_v15,
            "reconstruction_mismatch_count_other_columns": len(mismatches),
        },
        "columns": fields,
        "rtf_formula": cohorts_doc["formula"],
        "target_checks": checks,
        "cohorts": cohorts,
        "selection_derivation": {
            "v14_fallback": "argmin over v14 fallback candidate tuples (F/v14_fallback_inherited/candidate_scores_B.csv)",
            "v15_native": "argmin over v15 native candidate tuples (F/candidate_scores_B.csv) == selected_192_B.csv",
            "v16_final": "argmin over current F/candidate_scores_B.csv == v15 native (derive, not hardcode)",
            "symmetric_difference_v14_v15": len(sel14 ^ sel15),
            "intersection_v14_v15": len(sel14 & sel15),
            "union_v14_v15": len(sel14 | sel15),
        },
    }
    (outdir / "RTF_REPAIR_AUDIT.json").write_text(json.dumps(audit, indent=2) + chr(10))

    print(json.dumps({
        "status": audit["status"],
        "all_384": {k: cohorts["all_384"][k] for k in ("n", "weighted_rtf", "p50_rtf", "p95_rtf", "n_rtf_lt_1")},
        "selected_v14_fallback": {k: cohorts["selected_v14_fallback"][k] for k in ("n", "weighted_rtf", "p50_rtf", "p95_rtf", "n_rtf_lt_1")},
        "selected_v15_native": {k: cohorts["selected_v15_native"][k] for k in ("n", "weighted_rtf", "p50_rtf", "p95_rtf", "n_rtf_lt_1")},
        "selected_v16_final_equals_v15": sel16 == sel15,
        "old_selected_was": old_sel_is,
        "new_sha": audit["output_hashes"]["RTF_FULL_384"],
        "checks": checks,
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
