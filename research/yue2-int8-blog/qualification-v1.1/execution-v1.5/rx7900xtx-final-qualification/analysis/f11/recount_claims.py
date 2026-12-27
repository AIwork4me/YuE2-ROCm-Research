#!/usr/bin/env python3
"""F11 audit recount: generation EOS/caps, peak memory, ASR truncation/empty, winner flips.
Reads only E ledgers; prints JSON. Used to back BLOG_CLAIMS V15-GEN-02/07, WSB-01/09, WSB-08."""
import csv, json, statistics
from pathlib import Path

E = Path(__file__).resolve().parents[2]

def main():
    gen = [json.loads(l) for l in open(E/"generation_runs_B.jsonl") if l.strip()]
    asr = [json.loads(l) for l in open(E/"asr_repeats_B.jsonl") if l.strip()]
    sel = list(csv.DictReader(open(E/"selected_192_B.csv")))
    sel_ids = {r["slot_id"] for r in sel}
    peaks = sorted(r["peak_memory_mb"] for r in gen)
    abc_cap = [r["slot_id"] for r in gen if r["stop"]["abc"]["truncated"]]
    sem_cap = [r["slot_id"] for r in gen if r["stop"]["semantic"]["truncated"]]
    all_cap = sorted(set(abc_cap) | set(sem_cap))
    tr = [r for r in asr if r["truncated"]]
    em = [r for r in asr if r["empty"]]
    trslots = sorted({r["slot_id"] for r in tr}); emslots = sorted({r["slot_id"] for r in em})
    wc = list(csv.DictReader(open(E/"winner_changes.csv")))
    wc_fb = list(csv.DictReader(open(E/"v14_fallback_inherited"/"winner_changes.csv")))
    if wc and "flip_fallback_to_native" in wc[0]:
        wc_summary = {"schema":"native","total":len(wc),
            "flip_fallback_to_native":sum(1 for r in wc if r["flip_fallback_to_native"].strip()=="True"),
            "flip_v13_to_native":sum(1 for r in wc if r["flip_v13_to_native"].strip()=="True")}
    else:
        wc_summary = {"schema":"fallback_old","total":len(wc)}
    both_fb = [r for r in wc_fb if r["both_candidates_audio_identical"] == "True"]
    out = {
      "generation": {"rows": len(gen), "unique_slots": len({r["slot_id"] for r in gen}),
        "status_counts": {s: sum(1 for r in gen if r["status"] == s) for s in sorted({r["status"] for r in gen})},
        "attempts_used": {str(a): sum(1 for r in gen if r["attempts_used"] == a) for a in sorted({r["attempts_used"] for r in gen})},
        "abc_eos": sum(1 for r in gen if r["stop"]["abc"]["eos"]), "abc_cap": len(abc_cap),
        "semantic_eos": sum(1 for r in gen if r["stop"]["semantic"]["eos"]), "semantic_cap": len(sem_cap),
        "any_cap": len(all_cap), "any_cap_slots": all_cap,
        "both_cap": sorted(set(abc_cap) & set(sem_cap)),
        "selected_any_cap": sorted(set(all_cap) & sel_ids),
        "peak_memory_mb": {"min": peaks[0], "median": statistics.median(peaks), "p95_nearest_rank": peaks[min(len(peaks)-1, int(__import__("math").ceil(0.95*len(peaks)))-1)], "max": peaks[-1],
                           "gt_24576": sum(1 for x in peaks if x > 24576), "gt_25000": sum(1 for x in peaks if x > 25000)}},
      "asr": {"rows": len(asr), "backends": sorted({r["asr_backend"] for r in asr}),
        "finish_reason": {s: sum(1 for r in asr if r["finish_reason"] == s) for s in sorted({r["finish_reason"] for r in asr})},
        "truncated_repeats": len(tr), "truncated_slots": len(trslots), "truncated_slots_list": trslots,
        "empty_repeats": len(em), "empty_slots": len(emslots), "empty_slots_list": emslots,
        "selected_all4_truncated": sorted(set(trslots) & sel_ids)},
      "winner_changes": wc_summary,
      "winner_changes_fallback_old": {"total": len(wc_fb), "both_audio_identical": len(both_fb),
        "same_audio_flips": [{"prompt_index": r["prompt_index"], "flip_to": r["flip_to"]} for r in both_fb]}}
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()