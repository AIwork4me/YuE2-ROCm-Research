#!/usr/bin/env python3
"""Shared pure functions for v1.6 F10 metric/RTF repairs and their tests.

Frozen selection rule (inherited unchanged from v1.5; PREREGISTRATION_V16.json):
  * candidate PER  = asr_edits / asr_ref_phonemes from the best of its 4 ASR repeats
    (best = min over (PER, edits, |hyp_phonemes-reference_phonemes|, repeat_index));
  * prompt winner = min over the two candidates of
    (PER, asr_edits, |asr_hyp_phonemes-asr_ref_phonemes|, candidate_index).
  candidate_index is the final tie-break, so a complete tuple tie selects c0.
  PER ties are broken first by edits, then by |hyp-reference|, then by candidate_index.

RTF contract (v1.5 formula, unchanged):
  audio_seconds = audio.frames / 48000
  rtf           = client_wall_s / audio_seconds
  weighted_rtf  = sum(client_wall_s) / sum(audio_seconds)
  P50/P95       = linear-interpolated percentile (numpy 'linear'/type-7 on sorted values)
"""
from __future__ import annotations

import math


def selection_key(per, edits, hyp_phonemes, ref_phonemes, candidate_index):
    """Return the frozen comparable selection tuple."""
    return (
        float(per),
        int(edits),
        abs(int(hyp_phonemes) - int(ref_phonemes)),
        int(candidate_index),
    )


def candidate_selection_key(row):
    return selection_key(
        row["per"],
        row["asr_edits"],
        row["asr_hyp_phonemes"],
        row["asr_ref_phonemes"],
        row["candidate_index"],
    )


def repeat_selection_key(row):
    """Best-repeat tuple for an ASR repeat record (repeat_index is the last key)."""
    return selection_key(
        row["per"],
        row["edits"],
        row["hyp_phonemes"],
        row["reference_phonemes"],
        row["repeat_index"],
    )


def pick_winner(c0_key, c1_key):
    """Return 'c0' or 'c1' for two comparable selection tuples."""
    if c0_key < c1_key:
        return "c0"
    if c1_key < c0_key:
        return "c1"
    # Distinct candidates always differ in candidate_index, so this is only a
    # defensive fallback for malformed input: prefer the lower index.
    return "c0" if c0_key[3] <= c1_key[3] else "c1"


def candidate_rows_by_prompt(rows):
    """Map prompt_index(int) -> {0: row, 1: row}; fail loudly on malformed pairing."""
    out = {}
    for r in rows:
        pi = int(r["prompt_index"])
        ci = int(r["candidate_index"])
        slot = r.get("slot_id", "")
        if slot and slot != "B_p%03d_c%d" % (pi, ci):
            raise ValueError("slot_id mismatch: %r for prompt %d candidate %d" % (slot, pi, ci))
        out.setdefault(pi, {})[ci] = r
    for pi, cc in out.items():
        if set(cc) != {0, 1}:
            raise ValueError("prompt %d does not have exactly c0 and c1" % pi)
    return out


def compute_prompt_winners(candidate_rows):
    """Return {prompt_index: {'winner': 'c0'|'c1', 'slot_id': str, 'key': tuple}}."""
    by = candidate_rows_by_prompt(candidate_rows)
    out = {}
    for pi, cc in sorted(by.items()):
        c0 = candidate_selection_key(cc[0])
        c1 = candidate_selection_key(cc[1])
        w = pick_winner(c0, c1)
        row = cc[0] if w == "c0" else cc[1]
        out[pi] = {"winner": w, "slot_id": row["slot_id"], "key": c0 if w == "c0" else c1}
    return out


def build_winner_change_records(fallback_rows, native_rows, v13_winner_by_prompt):
    """Build repaired winner_changes records from per-candidate source rows.

    Per-candidate PER strings are taken verbatim from the source candidate_scores
    tables (no float re-formatting); winners/flips are recomputed by tuple rule.
    """
    fb = candidate_rows_by_prompt(fallback_rows)
    nt = candidate_rows_by_prompt(native_rows)
    if set(fb) != set(nt):
        raise ValueError("fallback/native prompt sets differ")
    wf = compute_prompt_winners(fallback_rows)
    wn = compute_prompt_winners(native_rows)
    out = []
    for pi in sorted(fb):
        f0, f1 = fb[pi][0], fb[pi][1]
        n0, n1 = nt[pi][0], nt[pi][1]
        w14 = wf[pi]["winner"]
        w15 = wn[pi]["winner"]
        w13 = v13_winner_by_prompt[pi]
        out.append(
            {
                "prompt_index": str(pi),
                "winner_v13_w7900d": w13,
                "winner_v14_fallback": wf[pi]["slot_id"],
                "winner_v15_native": wn[pi]["slot_id"],
                "flip_fallback_to_native": w14 != w15,
                "flip_v13_to_native": w13 != wn[pi]["slot_id"],
                "native_c0_per": n0["per"],
                "native_c1_per": n1["per"],
                "fallback_c0_per": f0["per"],
                "fallback_c1_per": f1["per"],
            }
        )
    return out


def rtf_for(audio_frames, client_wall_s, sample_rate=48000.0):
    """RTF = client_wall_s / (audio.frames / sample_rate)."""
    return float(client_wall_s) / (float(audio_frames) / float(sample_rate))


def percentile_linear(values, p):
    """Linear-interpolated percentile (numpy default 'linear' / type 7)."""
    v = sorted(float(x) for x in values)
    n = len(v)
    if n == 0:
        raise ValueError("percentile of empty sequence")
    if n == 1:
        return v[0]
    k = (n - 1) * (float(p) / 100.0)
    lo = int(math.floor(k))
    hi = min(lo + 1, n - 1)
    frac = k - lo
    return v[lo] * (1.0 - frac) + v[hi] * frac


def cohort_stats(rtf_values, client_wall_s, audio_seconds):
    """Descriptive RTF cohort stats. Inputs are lists of floats (same length)."""
    rt = [float(x) for x in rtf_values]
    w = [float(x) for x in client_wall_s]
    a = [float(x) for x in audio_seconds]
    if not (len(rt) == len(w) == len(a)) or not rt:
        raise ValueError("cohort vectors must be non-empty and equal length")
    sw, sa = sum(w), sum(a)
    return {
        "n": len(rt),
        "weighted_rtf": sw / sa,
        "mean_rtf": sum(rt) / len(rt),
        "p50_rtf": percentile_linear(rt, 50),
        "p95_rtf": percentile_linear(rt, 95),
        "min_rtf": min(rt),
        "max_rtf": max(rt),
        "n_rtf_lt_1": sum(1 for x in rt if x < 1.0),
        "sum_client_wall_s": sw,
        "sum_audio_seconds": sa,
    }
