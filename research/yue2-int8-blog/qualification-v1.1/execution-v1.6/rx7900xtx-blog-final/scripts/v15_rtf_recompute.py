#!/usr/bin/env python3
"""v1.5 RTF recompute from raw generation_runs_B.jsonl (no reference numbers copied)."""
import argparse, csv, json, statistics, time
from pathlib import Path

def pct(xs, p):
    xs = sorted(xs); n = len(xs)
    if n == 0: return None
    k = (n - 1) * p / 100.0
    lo = int(k); hi = min(lo + 1, n - 1); f = k - lo
    return xs[lo] * (1 - f) + xs[hi] * f

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-stats", required=True)
    a = ap.parse_args()
    D = Path(a.d_dir); out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(D / "generation_runs_B.jsonl") if l.strip()]
    langs = {int(x["prompt_index"]): x["lang"] for x in json.loads((D / "protocol/targets_languages.json").read_text())}
    sel = set()
    with open(D / "selected_192_B.csv") as f:
        for r in csv.DictReader(f): sel.add(r["slot_id"])

    out_rows = []; rtfs = []; wall = 0.0; audio = 0.0
    stages = {k: 0.0 for k in ["yue2_nar_seconds", "yue2_vae_decode_seconds", "yue2_vae_write_seconds", "yue2_vae_seconds"]}
    abc = 0.0; sem = 0.0; pref = 0.0
    for r in rows:
        sec = r["audio"]["frames"] / 48000.0
        cw = float(r["client_wall_s"])
        rtf = cw / sec
        rtfs.append(rtf); wall += cw; audio += sec
        st = r.get("yue2_stage_seconds", {})
        for k in stages: stages[k] += float(st.get(k, 0.0) or 0.0)
        yt = r.get("yue2_timing", {})
        abc += float(yt.get("abc", {}).get("seconds", 0.0) or 0.0)
        sem += float(yt.get("semantic", {}).get("seconds", 0.0) or 0.0)
        out_rows.append({
            "slot_id": r["slot_id"], "prompt_index": r["prompt_index"], "candidate_index": r["candidate_index"],
            "language": langs.get(int(r["prompt_index"]), ""), "selected": r["slot_id"] in sel,
            "audio_seconds": round(sec, 6), "client_wall_s": round(cw, 6), "rtf": round(rtf, 8),
            "server_inference_s": round(float(r.get("server_inference_s", 0.0) or 0.0), 3),
            "abc_seconds": round(float(yt.get("abc", {}).get("seconds", 0.0) or 0.0), 3),
            "semantic_seconds": round(float(yt.get("semantic", {}).get("seconds", 0.0) or 0.0), 3),
            "nar_seconds": round(float(st.get("yue2_nar_seconds", 0.0) or 0.0), 3),
            "vae_decode_seconds": round(float(st.get("yue2_vae_decode_seconds", 0.0) or 0.0), 3),
            "vae_write_seconds": round(float(st.get("yue2_vae_write_seconds", 0.0) or 0.0), 3),
            "peak_memory_mb": r.get("peak_memory_mb"),
            "attempts_used": r.get("attempts_used"),
            "stop_abc": r.get("stop", {}).get("abc", {}).get("stop_reason"),
            "stop_semantic": r.get("stop", {}).get("semantic", {}).get("stop_reason"),
        })
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys())); w.writeheader(); w.writerows(out_rows)

    def sub(rs):
        rr = [x["rtf"] for x in rs]
        return {"n": len(rs),
                "weighted_rtf": sum(x["client_wall_s"] for x in rs) / sum(x["audio_seconds"] for x in rs),
                "mean_rtf": statistics.fmean(rr), "p50_rtf": pct(rr, 50), "p95_rtf": pct(rr, 95),
                "min_rtf": min(rr), "max_rtf": max(rr),
                "n_rtf_lt_1": sum(1 for x in rr if x < 1),
                "sum_client_wall_s": sum(x["client_wall_s"] for x in rs),
                "sum_audio_seconds": sum(x["audio_seconds"] for x in rs)}
    stats = {"schema": "yue2-v15-rtf-recompute/1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "n": len(rows), "weighted_rtf": wall / audio, "mean_rtf": statistics.fmean(rtfs),
             "p50_rtf": pct(rtfs, 50), "p95_rtf": pct(rtfs, 95), "min_rtf": min(rtfs), "max_rtf": max(rtfs),
             "n_rtf_lt_1": sum(1 for x in rtfs if x < 1), "sum_client_wall_s": wall, "sum_audio_seconds": audio,
             "stage_sums_s": {"abc": abc, "semantic": sem, **stages, "server_inference_s": sum(float(r.get("server_inference_s", 0) or 0) for r in rows)},
             "by_language": {lg: sub([x for x in out_rows if x["language"] == lg]) for lg in sorted({x["language"] for x in out_rows})},
             "selected_192": sub([x for x in out_rows if x["selected"]]),
             "all_384": sub(out_rows),
             "selected_192_rtf_lt_1": sum(1 for x in out_rows if x["selected"] and x["rtf"] < 1),
             "note": "offline generation; client_wall_s includes request round trip; not streaming/full-duplex"}
    Path(a.out_stats).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_stats).write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({k: stats[k] for k in ["weighted_rtf","mean_rtf","p50_rtf","p95_rtf","min_rtf","max_rtf","n_rtf_lt_1","sum_client_wall_s","sum_audio_seconds"]}, indent=1))

if __name__ == "__main__":
    main()
