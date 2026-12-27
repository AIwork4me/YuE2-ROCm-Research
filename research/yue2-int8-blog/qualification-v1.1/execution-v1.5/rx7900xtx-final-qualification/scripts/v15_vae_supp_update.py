#!/usr/bin/env python3
"""F03 supplementary fixed-evaluator (frozen PER) validation summary + VAE_NUMERICS update.

Reads analysis/f03/supp_per/supp_per_v0.json (frozen PERScorer on V0-decoded audio),
compares with the v1.4 formal PER (V1 audio == formal audio bit-identical), computes
per-slot deltas, truncation status and prompt-level winner-flip analysis, then adds a
`supplementary_fixed_evaluator_validation` block to VAE_NUMERICS.json (numeric verdict
untouched) and writes analysis/f03/supp_per/supp_per_summary.json.
"""
from __future__ import annotations
import csv, json, time
from collections import defaultdict
from pathlib import Path


def main():
    E = Path("/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification")
    D = Path("/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only")
    s = json.loads((E / "analysis" / "f03" / "supp_per" / "supp_per_v0.json").read_text())
    man = [json.loads(l) for l in (E / "analysis" / "f03" / "latents_manifest.jsonl").read_text().splitlines() if l.strip()]
    real = [m for m in man if m["kind"] == "real"]
    by_latent = {r["slot"]: r for r in s["results"]}
    rows = list(csv.DictReader(open(D / "candidate_scores_B.csv")))
    cs = {r["slot_id"]: r for r in rows}
    tr = {}
    for l in open(D / "evidence" / "scoring" / "asr_repeats.jsonl"):
        d = json.loads(l)
        tr.setdefault(d.get("slot_id"), []).append(bool(d.get("truncated")) or d.get("finish_reason") == "length")
    per_slot = []
    for m in real:
        slot = m["source_slot"]; r = by_latent[m["id"]]; q = cs[slot]
        v1 = float(q["per"]); v0 = float(r["per"])
        per_slot.append({
            "latent_id": m["id"], "slot_id": slot, "prompt_index": m["prompt_index"],
            "candidate_index": m["candidate_index"], "language": m["language"],
            "frames": m["frames"], "audio_seconds": round(m["frames"] * 0.04, 3),
            "v1_formal_per": v1, "v0_per": v0, "delta_pp": round((v0 - v1) * 100, 4),
            "v1_formal_edits": int(q["asr_edits"]), "v0_edits": int(r["edits"]),
            "reference_phonemes": int(r["reference_phonemes"]),
            "v1_formal_truncated_repeats": sum(tr.get(slot, [False] * 4)),
            "v0_truncated_repeats": int(r.get("truncated_repeats") or 0),
            "v1_formal_selected": q["selected"] == "True",
            "v0_first_pass_per": r.get("first_pass_per"),
            "v0_selected_asr_repeat": r.get("selected_asr_repeat"),
            "per_equal": abs(v0 - v1) < 1e-12,
        })
    pairs = defaultdict(dict)
    for m in real:
        pairs[m["prompt_index"]][m["candidate_index"]] = m
    flips = []
    for pi, d in sorted(pairs.items()):
        f0 = float(cs[f"B_p{pi:03d}_c0"]["per"]); f1 = float(cs[f"B_p{pi:03d}_c1"]["per"])
        wf = 0 if f0 < f1 else 1
        per0, per1 = f0, f1
        for ci, m in d.items():
            v0 = float(by_latent[m["id"]]["per"])
            if ci == 0: per0 = v0
            else: per1 = v0
        wv = 0 if per0 < per1 else 1
        flips.append({"prompt_index": pi, "formal_per": [f0, f1], "v0_substituted_per": [per0, per1],
                      "formal_winner": wf, "v0_substituted_winner": wv, "flip": bool(wf != wv),
                      "both_candidates_v0_scored": len(d) == 2,
                      "formal_truncated_any": any(tr.get(f"B_p{pi:03d}_c{k}", [False])[0] for k in (0, 1)),
                      "formal_to": f"c{wf}->c{wv}"})
    n_eq = sum(1 for x in per_slot if x["per_equal"])
    small = [x for x in per_slot if not x["per_equal"] and abs(x["delta_pp"]) < 50]
    big = [x for x in per_slot if abs(x["delta_pp"]) >= 50]
    flips_only = [x for x in flips if x["flip"]]
    p115 = next(x for x in flips if x["prompt_index"] == 115)
    summary = {
        "schema": "yue2-v15-vae-supp-per-summary/1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "EXECUTED",
        "rule": "vae_tolerance.json pcm24_rule: bit-identical preferred; non-bit-identical PCM24 accepted only if all numeric thresholds hold and a fixed-evaluator paired validation shows no additional anomaly or winner flip beyond V0 repeat noise",
        "evaluator": "frozen WSB PER evaluator: mot_infer.eval_worker.PERScorer (wsb_eval_rocm, metrics venv), config asr_repeats=4, max_new_tokens=4096, temperature=0.0, WSB_ROCM_TORCH_OVERRIDE=1, WSB_ROCM_ASR_BATCH=1",
        "v0_audio_input": "V0 start1 FLAC -> frozen wsb_eval ffmpeg (libmp3lame, -b:a 192k) -> PERScorer (same audio preparation path as wsb_eval.py)",
        "v1_baseline": "v1.4 formal candidate PER for the same slot (V1 audio FLAC/PCM24/float32 hashes == formal audio, so this is the V1-audio score)",
        "load_seconds": s.get("load_seconds"), "score_seconds": s.get("score_seconds"),
        "n_slots_scored": len(per_slot),
        "per_slot": per_slot,
        "winner_flip": {"prompts_checked": len(flips), "flip_count": len(flips_only), "flips": flips,
                        "fully_paired_prompt_115": p115,
                        "note": "V0-substituted winner = replace the V0-scored candidate PER by its V0 PER, other candidate keeps its v1.4 formal PER. Prompt 115 is the only prompt where both candidates were V0-scored (true paired comparison); for the other six, the non-scored candidate keeps its v1.4 formal PER."},
        "anomaly": {"new_asr_truncation_under_v0": sum(1 for x in per_slot if x["v0_truncated_repeats"] > 0),
                    "v1_formal_truncated_slots": [x["slot_id"] for x in per_slot if x["v1_formal_truncated_repeats"] > 0],
                    "per_exact_equal": n_eq, "per_small_shift_lt_50pp": len(small), "per_large_shift_ge_50pp": len(big),
                    "v0_selected_asr_repeat_all_zero": all(x["v0_selected_asr_repeat"] == 0 for x in per_slot),
                    "v0_first_pass_equals_best": all(abs((x["v0_first_pass_per"] or 0) - x["v0_per"]) < 1e-12 for x in per_slot)},
        "conclusion": ("Supplementary fixed-evaluator paired validation executed. 3/8 slots PER exactly equal; "
                       "4/8 shift <=1.95 pp; 1/8 (B_p105_c0) shifts 6.355 -> 0.198 because the v1.4 formal value "
                       "was a 4/4 ASR-truncation outlier (disclosed in v1.4 BLOG_CLAIMS C27). No new ASR truncation "
                       "under V0 (0/8). Winner flip: prompt 115 (fully paired) no flip; 6/7 prompts no flip; "
                       "prompt 105 flips c1->c0 (formal winner c1 depended on the truncated B_p105_c0 PER 6.355). "
                       "The no-winner-flip clause is NOT cleanly satisfied; F03 remains numeric PASS with a "
                       "disclosed supplementary caveat (p105 truncation-driven flip), not a clean bit-identical pass."),
    }
    out = E / "analysis" / "f03" / "supp_per" / "supp_per_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    # update VAE_NUMERICS.json WITHOUT changing numeric_verdict / numeric check results
    npath = E / "VAE_NUMERICS.json"
    N = json.loads(npath.read_text())
    assert N["numeric_verdict"] == "PASS"
    N["supplementary_fixed_evaluator_validation"] = summary
    N["supplementary_status"] = "EXECUTED_MIXED_P105_TRUNCATION_FLIP"
    N["verdict"] = "NUMERIC_PASS_PCM24_NOT_BIT_IDENTICAL_SUPPLEMENT_EXECUTED_MIXED"
    npath.write_text(json.dumps(N, indent=2) + "\n")
    print(json.dumps({"status": summary["status"], "n_eq": n_eq, "small": len(small), "big": len(big),
                      "flips": [x["prompt_index"] for x in flips_only],
                      "new_trunc": summary["anomaly"]["new_asr_truncation_under_v0"]}, indent=1))


if __name__ == "__main__":
    main()