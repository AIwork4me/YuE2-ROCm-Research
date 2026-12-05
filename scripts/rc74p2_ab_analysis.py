#!/usr/bin/env python3
"""RC7.4-PERF.2 PERF2-07 — matched A/B analysis from server receipts.

Computes the performance scoreboard (per-request E2E, AR-stage totals,
per-token decode cost, aggregate RTF, audio identity) from the A/B receipt
trees, with the timing-semantics correction: the looped path's
semantic.seconds OVERLAPS the ABC phase (measured from AR start), while the
step-graph path measures phases separately — so all arms are compared on
AR-TOTAL and per-token bases, never on raw semantic.seconds.
"""
from __future__ import annotations

import hashlib
import json
import sys
import wave
from pathlib import Path

BASE = Path("/data/yue2/overnight/rc74-perf2-cause2-rc807r1/perf")
OUT = BASE / "MATCHED_AB_SCOREBOARD.json"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def wav_dur(p):
    with wave.open(str(p)) as w:
        return w.getnframes() / w.getframerate()


def collect(arm_dir):
    reps = []
    for rep_dir in sorted(arm_dir.glob("rep*")):
        rows = []
        for req_dir in sorted(rep_dir.glob("req*")):
            plan_p = req_dir / "candidate_0" / "plan.json"
            wav = req_dir / "song.wav"
            if not plan_p.exists():
                continue
            plan = json.loads(plan_p.read_text())
            t = plan["timing"]
            abc = t["abc"]; sem = t["semantic"]; nar = t.get("nar", {})
            ar_total = (t.get("total_seconds") if t.get("total_seconds")
                        else abc["seconds"] + sem["seconds"])
            # semantic-only = semantic.seconds minus its overlap with abc in
            # the looped path (prefill+abc+transition are inside it)
            semantic_only = sem["seconds"] - abc["seconds"] - sem.get("prefill_seconds", 0) \
                if sem.get("sampler") in ("reference", "legacy_off") else sem["seconds"]
            tokens = abc["output_tokens"] + sem["output_tokens"]
            dur = wav_dur(wav)
            rows.append({
                "id": json.loads((req_dir / "request.json").read_text()).get("id"),
                "sampler": sem.get("sampler"),
                "abc_seconds": abc["seconds"],
                "semantic_seconds_only": semantic_only,
                "ar_total_seconds": ar_total,
                "nar_seconds": nar.get("seconds"),
                "ode_steps": nar.get("ode_steps_executed"),
                "abc_tokens": abc["output_tokens"],
                "semantic_tokens": sem["output_tokens"],
                "ar_ms_per_token": ar_total * 1000 / tokens,
                "semantic_ms_per_token": semantic_only * 1000 / max(sem["output_tokens"], 1),
                "abc_eos": abc.get("eos"), "semantic_eos": sem.get("eos"),
                "truncated": sem.get("truncated") or abc.get("truncated"),
                "audio_seconds": round(dur, 2),
                "audio_sha256": sha(wav),
            })
        if rows:
            reps.append(rows)
    return reps


def summarize(name, reps):
    flat = [r for rep in reps for r in rep]
    if not flat:
        return None
    ar = sum(r["ar_total_seconds"] for r in flat)
    nar = sum(r["nar_seconds"] or 0 for r in flat)
    audio = sum(r["audio_seconds"] for r in flat)
    tokens = sum(r["abc_tokens"] + r["semantic_tokens"] for r in flat)
    return {
        "arm": name, "requests": len(flat),
        "ar_total_s": round(ar, 2), "nar_total_s": round(nar, 2),
        "audio_total_s": round(audio, 2),
        "ar_nar_rtf": round((ar + nar) / audio, 4),
        "ar_ms_per_token_mean": round(ar * 1000 / tokens, 3),
        "per_request": flat,
        "all_dual_eos": all(r["abc_eos"] and r["semantic_eos"] and not r["truncated"]
                            for r in flat),
        "ode32_all": all(r["ode_steps"] == 32 for r in flat),
    }


def main():
    arms = {}
    for name in ("ab_b3_r1", "ab_d2_r1", "ab_b4_r1", "ab_d2p_r1"):
        d = BASE / name
        if d.exists():
            arms[name] = collect(d)
    scoreboard = {k: summarize(k, v) for k, v in arms.items()}
    scoreboard = {k: v for k, v in scoreboard.items() if v}

    # cross-arm equivalence: identical request+seed => identical audio hash
    eq = []
    arm_names = list(scoreboard)
    if len(arm_names) >= 2:
        base_arm = arm_names[0]
        for other in arm_names[1:]:
            for r in scoreboard[base_arm]["per_request"]:
                m = [x for x in scoreboard[other]["per_request"]
                     if x["id"] == r["id"]]
                if m:
                    same = m[0]["audio_sha256"] == r["audio_sha256"]
                    eq.append({"pair": f"{base_arm}_vs_{other}", "id": r["id"],
                               "audio_identical": same})
    payload = {
        "schema": "rc74p2-matched-ab/1",
        "timing_semantics_note": "looped-path semantic.seconds includes "
                                 "abc+prefill (measured from AR start); "
                                 "step-graph path phases are disjoint; all "
                                 "comparisons use AR totals and per-token",
        "scoreboard": scoreboard,
        "audio_equivalence": eq,
    }
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    for k, v in scoreboard.items():
        print(f"{k}: AR {v['ar_total_s']}s NAR {v['nar_total_s']}s "
              f"audio {v['audio_total_s']}s RTF {v['ar_nar_rtf']} "
              f"AR ms/tok {v['ar_ms_per_token_mean']} eos={v['all_dual_eos']} "
              f"ode32={v['ode32_all']}")
    print("equivalence:", eq[:8])


if __name__ == "__main__":
    sys.exit(main())
