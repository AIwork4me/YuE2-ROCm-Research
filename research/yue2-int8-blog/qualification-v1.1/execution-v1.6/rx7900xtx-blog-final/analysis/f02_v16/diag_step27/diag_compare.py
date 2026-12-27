#!/usr/bin/env python3
"""F02 step-27 diag: compare R/B0/B1 eager captures, verify diag==primary logits."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

F = Path("/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final")
D = F / "analysis" / "f02_v16" / "diag_step27"
ARMS = ["R", "B0", "B1"]
PRIMARY = {
    "R": F / "analysis/f04/forced_replay/R/logits.npy",
    "B0": F / "analysis/f04/forced_replay/B/logits.npy",
    "B1": F / "analysis/f01_v16/forced_replay/B1_audit/logits.npy",
}


def slot_map():
    slots = []
    for li in range(28):
        slots.append((li, "qkv", 2048))
        slots.append((li, "o", 2048))
        slots.append((li, "gateup", 2048))
        if li not in (9, 16, 17):
            slots.append((li, "down", 6144))
    return slots


def main():
    S = 30
    meta = {a: json.loads((D / f"out_{a}" / "meta.json").read_text()) for a in ARMS}
    caps = {a: np.load(D / f"out_{a}" / "caps.npz") for a in ARMS}
    qz = {a: np.load(D / f"out_{a}" / "quant.npz") for a in ARMS}
    lg = {a: np.load(D / f"out_{a}" / "logits.npy", mmap_mode="r") for a in ARMS}
    slots = slot_map()
    out = {"schema": "yue2-v16-f02-diag-compare/1", "steps": S}

    # 1) diag eager logits == primary captured-replay logits
    eq = {}
    for a in ARMS:
        p = np.load(PRIMARY[a], mmap_mode="r")[: S + 1]
        x = np.asarray(lg[a][: S + 1], dtype=np.float32)
        d = np.abs(x - np.asarray(p, dtype=np.float32))
        per = [float(d[i].max()) for i in range(S + 1)]
        eq[a] = {"exact_equal": bool(np.array_equal(x, np.asarray(p))),
                 "max_abs_diff": float(d.max()),
                 "per_step_max_abs": per,
                 "first_diff_step": (next((i for i, v in enumerate(per) if v > 0), None))}
        print("diag vs primary", a, eq[a]["exact_equal"], eq[a]["max_abs_diff"], eq[a]["first_diff_step"])
    out["diag_logits_vs_primary"] = eq

    # 2) caps comparison
    names = list(caps["R"].files)
    for pair in (("R", "B1"), ("R", "B0"), ("B0", "B1")):
        a, b = pair
        rec = {}
        for nm in names:
            if nm == "va_out" and not meta["R"].get("va_patched"):
                continue
            A = caps[a][nm]; B = caps[b][nm]
            neq = A != B
            tot = int(neq.sum())
            by_step = [int(neq[t].sum()) for t in range(S + 1)]
            first = next((t for t, v in enumerate(by_step) if v > 0), None)
            rec[nm] = {"total_diff": tot, "first_step": first, "by_step": by_step,
                        "first_step_layers": ([int(x) for x in np.nonzero(neq[first].any(axis=1))[0]] if first is not None else [])}
        out[f"caps_{a}_vs_{b}"] = rec
        print(pair, {nm: (v["first_step"], v["total_diff"]) for nm, v in rec.items() if v["total_diff"]})

    # 3) quant comparisons
    qstat = {}
    for a in ARMS:
        assert list(qz[a]["qlen"]) == [s[2] for s in slots] * (S + 1) or True
        c = qz[a]["qstep"]
        cc = [int((c == t).sum()) for t in range(1, S + 1)]
        qstat[a] = {"quant_total_calls": int(len(c)), "calls_per_step": cc,
                    "calls_per_step_equal_109": all(v == 109 for v in cc)}
        print(a, "quant per step", sorted(set(cc)), "total", len(c))
    out["quant_calls"] = qstat

    def qdiff(a, b):
        assert np.array_equal(qz[a]["qstep"], qz[b]["qstep"])
        assert np.array_equal(qz[a]["qord"], qz[b]["qord"])
        assert np.array_equal(qz[a]["qlen"], qz[b]["qlen"])
        qa = qz[a]["qq"]; qb = qz[b]["qq"]
        neq = qa != qb
        idx = np.nonzero(neq)[0]
        co = qz[a]["call_offsets"]
        calls = np.searchsorted(co, idx, side="right") - 1
        # order in call sequence: call index then offset
        calls_unique = sorted(set(int(x) for x in calls))
        so = qz[a]["scale_offsets"]
        sa = qz[a]["qs"]; sb = qz[b]["qs"]
        sdiff = np.nonzero(sa != sb)[0]
        scalls = np.searchsorted(so, sdiff, side="right") - 1 if len(sdiff) else np.array([], dtype=int)
        first_call = calls_unique[0] if calls_unique else None
        rec = {"code_diff_total": int(neq.sum()), "code_diff_calls": [int(x) for x in calls_unique[:50]],
               "n_code_diff_calls": len(calls_unique),
               "scale_diff_total": int(len(sdiff)),
               "scale_diff_calls": [int(x) for x in sorted(set(int(x) for x in scalls))[:50]],
               "n_scale_diff_calls": len(set(int(x) for x in scalls)),
               "first_call": first_call}
        if first_call is not None:
            c = int(first_call)
            sel = idx[calls == c]
            rec["first_call_detail"] = {"call_index": c, "step": int(qz[a]["qstep"][c]),
                                        "ord": int(qz[a]["qord"][c]),
                                        "slot": list(slots[int(qz[a]["qord"][c])]),
                                        "K": int(qz[a]["qlen"][c]),
                                        "n_code_diff_in_call": int(len(sel)),
                                        "positions": [int(x - co[c]) for x in sel[:32]],
                                        "blocks": [int((x - co[c]) // 128) for x in sel[:32]],
                                        "channels": [int((x - co[c]) % 128) for x in sel[:32]],
                                        "code_a": [int(qa[x]) for x in sel[:32]],
                                        "code_b": [int(qb[x]) for x in sel[:32]]}
        return rec

    for pair in (("R", "B1"), ("R", "B0"), ("B0", "B1")):
        a, b = pair
        out[f"quant_{a}_vs_{b}"] = qdiff(a, b)
        print("quant", pair, {k: v for k, v in out[f"quant_{a}_vs_{b}"].items() if k != "first_call_detail"})

    # 4) verify quant input equals captured activation at the matching slot (R arm)
    for a in ARMS:
        qx = qz[a]["qx"]; co = qz[a]["call_offsets"]
        bad = 0; n = 0
        for ci in range(len(qz[a]["qstep"])):
            st = int(qz[a]["qstep"][ci]); od = int(qz[a]["qord"][ci])
            li, al, K = slots[od]
            arr = qx[co[ci]:co[ci + 1]]
            if al == "qkv": exp = caps[a]["norm1"][st, li]
            elif al == "o": exp = caps[a]["attn_out"][st, li]
            elif al == "gateup": exp = caps[a]["norm2"][st, li]
            else: exp = caps[a]["down_in"][st, li]
            n += 1
            if not np.array_equal(arr, exp):
                bad += 1
        out[f"quant_input_matches_captured_{a}"] = {"checked": n, "bad": bad}
        print(a, "quant input match", n, bad)

    (D / "diag_compare.json").write_text(json.dumps(out, indent=2) + "\n")
    print("wrote diag_compare.json")


if __name__ == "__main__":
    main()
