#!/usr/bin/env python3
"""F07 v1.6 fixed-trajectory replay analysis -> V16_F07_REPLAY.json + CSV.

Reads state-v16/f07/replay/<arm>/<trajectory>/{timed,instrumented}.json.
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

F = Path(__file__).resolve().parents[1]
A = F / "analysis/f07_v16"
STATE = Path("/home/rocm/yue2-int8-blog-1.4/state-v16/f07")
REPLAY = A / "replay" if (A / "replay").is_dir() else STATE / "replay"
ARMS = ["R_legacy", "B"]
RESAMPLES = 20000
SEED = 160726


def now_utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha_file(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


def load_json(p):
    return json.loads(Path(p).read_text()) if Path(p).is_file() else None


def boot_ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def main():
    trajs = json.loads((A / "trajectories.json").read_text())
    tids = [t["trajectory_id"] for t in trajs]

    timed = {}
    instr = {}
    for tid in tids:
        for arm in ARMS:
            p = REPLAY / arm / tid / "timed.json"
            if p.is_file():
                timed[(tid, arm)] = load_json(p)
            q = REPLAY / arm / tid / "instrumented.json"
            if q.is_file():
                instr[(tid, arm)] = load_json(q)

    ver = {"n_trajectories": 0, "all_sequence_sha_equal": False, "all_prefix_sha_equal": False,
           "all_step_counts_equal": False, "per_trajectory": {}}
    per = []
    for t in trajs:
        tid = t["trajectory_id"]
        R = timed.get((tid, "R_legacy")); B = timed.get((tid, "B"))
        if not R or not B:
            ver["per_trajectory"][tid] = {"complete": False}
            continue
        ver["n_trajectories"] += 1
        se = (R["sequence_sha256"] == B["sequence_sha256"] == t["sequence_sha256"])
        pe = (R["prefix_sha256"] == B["prefix_sha256"])
        sc = (R["decode_steps"] == B["decode_steps"] == t["steps"] - 1)
        # top1 agreement (diagnostic)
        tr = R.get("top1_sequence") or []; tb = B.get("top1_sequence") or []
        if tr and tb:
            if len(tr) != len(tb):
                raise ValueError(f"{tid}: mismatched top-1 lengths")
            n = len(tr)
            diff = [i for i in range(n) if tr[i] != tb[i]]
        else:
            n = R["top1_len"]
            diff = R["paired_mismatch_positions"]
            if (n != B["top1_len"] or n != t["steps"] or diff != B["paired_mismatch_positions"]
                    or diff != sorted(set(diff)) or any(not 0 <= i < n for i in diff)):
                raise ValueError(f"{tid}: invalid public comparison")
        match = n - len(diff)
        first_div = diff[0] if diff else None
        ver["per_trajectory"][tid] = {"complete": True, "sequence_sha_equal": bool(se),
                                       "prefix_sha_equal": bool(pe), "step_counts_equal": bool(sc),
                                       "sequence_sha256": R["sequence_sha256"],
                                       "prefix_sha256": R["prefix_sha256"],
                                       "prefix_tokens": R["prefix_tokens"],
                                       "sequence_tokens": R["sequence_tokens"],
                                       "decode_steps": R["decode_steps"],
                                       "top1_agreement": (match / n if n else None),
                                       "top1_match": match, "top1_n": n,
                                       "first_top1_divergence": first_div}
        TR = np.asarray(R["step_times_s"], dtype=float)[R["warmup_steps_excluded"]:]
        TB = np.asarray(B["step_times_s"], dtype=float)[B["warmup_steps_excluded"]:]
        rr = float(TR.sum() / TB.sum())
        mr = float(np.median(TR / TB))
        per.append({
            "trajectory_id": tid, "prompt_index": t["prompt_index"], "language": t["language"],
            "dur_class": t["dur_class"],
            "sequence_tokens": R["sequence_tokens"], "decode_steps": R["decode_steps"],
            "n_timed_steps": int(len(TR)),
            "R_p50_ms": round(float(np.percentile(TR, 50)) * 1000, 4),
            "R_p95_ms": round(float(np.percentile(TR, 95)) * 1000, 4),
            "B_p50_ms": round(float(np.percentile(TB, 50)) * 1000, 4),
            "B_p95_ms": round(float(np.percentile(TB, 95)) * 1000, 4),
            "R_total_s": round(float(TR.sum()), 4), "B_total_s": round(float(TB.sum()), 4),
            "ratio_of_sums_R_over_B": round(rr, 6),
            "median_paired_step_ratio": round(mr, 6),
            "saved_s": round(float(TR.sum() - TB.sum()), 3),
            "R_full_sum_s": R["full_step_sum_s"], "B_full_sum_s": B["full_step_sum_s"],
            "R_prefill_s": R["prefill_seconds"], "B_prefill_s": B["prefill_seconds"],
        })

    ver["all_sequence_sha_equal"] = bool(per) and all(
        ver["per_trajectory"][x["trajectory_id"]].get("sequence_sha_equal") for x in per)
    ver["all_prefix_sha_equal"] = bool(per) and all(
        ver["per_trajectory"][x["trajectory_id"]].get("prefix_sha_equal") for x in per)
    ver["all_step_counts_equal"] = bool(per) and all(
        ver["per_trajectory"][x["trajectory_id"]].get("step_counts_equal") for x in per)

    # pooled timed
    TRall = []; TBall = []; per_sumR = []; per_sumB = []
    for x in per:
        t = next(t for t in trajs if t["trajectory_id"] == x["trajectory_id"])
        R = timed[(x["trajectory_id"], "R_legacy")]; B = timed[(x["trajectory_id"], "B")]
        TR = np.asarray(R["step_times_s"], dtype=float)[R["warmup_steps_excluded"]:]
        TB = np.asarray(B["step_times_s"], dtype=float)[B["warmup_steps_excluded"]:]
        TRall.append(TR); TBall.append(TB); per_sumR.append(TR.sum()); per_sumB.append(TB.sum())
    pooled = {"n_trajectories": len(per), "n_timed_steps_total": int(sum(len(a) for a in TRall))}
    if TRall:
        ra = np.concatenate(TRall); ba = np.concatenate(TBall)
        pooled.update({
            "sum_step_time_R_s": round(float(ra.sum()), 4),
            "sum_step_time_B_s": round(float(ba.sum()), 4),
            "ratio_of_sums_R_over_B": round(float(ra.sum() / ba.sum()), 6),
            "time_reduction": round(float(1 - ba.sum() / ra.sum()), 6),
            "saved_s": round(float(ra.sum() - ba.sum()), 3),
            "paired_median_step_ratio": round(float(np.median(ra / ba)), 6),
            "R_p50_ms": round(float(np.percentile(ra, 50)) * 1000, 4),
            "R_p95_ms": round(float(np.percentile(ra, 95)) * 1000, 4),
            "B_p50_ms": round(float(np.percentile(ba, 50)) * 1000, 4),
            "B_p95_ms": round(float(np.percentile(ba, 95)) * 1000, 4),
            "R_mean_ms": round(float(ra.mean()) * 1000, 4),
            "B_mean_ms": round(float(ba.mean()) * 1000, 4),
            "mean_ratio_of_trajectory_ratios": round(float(np.mean([x["ratio_of_sums_R_over_B"] for x in per])), 6),
            "median_ratio_of_trajectory_ratios": round(float(np.median([x["ratio_of_sums_R_over_B"] for x in per])), 6),
        })
        # trajectory-level bootstrap sensitivity (descriptive)
        sr = np.array(per_sumR); sb = np.array(per_sumB)
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, len(sr), size=(RESAMPLES, len(sr)))
        ratio = sr[idx].sum(axis=1) / sb[idx].sum(axis=1)
        pooled["trajectory_cluster_bootstrap_sensitivity"] = {
            "resamples": RESAMPLES, "seed": SEED,
            "ci95_ratio_of_sums": boot_ci(ratio),
            "frac_boot_ratio_le_1": float((ratio <= 1).mean()),
            "note": "descriptive/sensitivity; the prereg primary CI is for the fixed-budget/natural pair tables, not the replay",
        }

    # instrumented summary
    ins = {"per_trajectory": [], "pooled": {}}
    allq = {"R_legacy": [], "B": []}; allg = {"R_legacy": [], "B": []}
    qstep = {"R_legacy": [], "B": []}; gstep = {"R_legacy": [], "B": []}
    qcount = {"R_legacy": [], "B": []}; gcount = {"R_legacy": [], "B": []}
    for t in trajs:
        tid = t["trajectory_id"]
        if (tid, "R_legacy") not in instr or (tid, "B") not in instr:
            continue
        row = {"trajectory_id": tid}
        for arm in ARMS:
            d = instr[(tid, arm)]
            row[arm] = {k: d.get(k) for k in (
                "window_start_step", "window_steps", "quant_call_count_per_step_mean",
                "gemv_call_count_per_step_mean", "quant_call_ms_mean", "quant_call_ms_median",
                "quant_call_ms_p95", "gemv_call_ms_mean", "gemv_call_ms_median", "gemv_call_ms_p95",
                "quant_step_ms_mean", "quant_step_ms_median", "gemv_step_ms_mean", "gemv_step_ms_median")}
            allq[arm].extend(d.get("quant_call_ms") or [])
            allg[arm].extend(d.get("gemv_call_ms") or [])
            qstep[arm].extend(d.get("quant_step_sums_ms") or [])
            gstep[arm].extend(d.get("gemv_step_sums_ms") or [])
            qcount[arm].extend(d.get("quant_step_counts") or [])
            gcount[arm].extend(d.get("gemv_step_counts") or [])
        ins["per_trajectory"].append(row)
    for arm in ARMS:
        if not qstep[arm]:
            continue
        ins["pooled"][arm] = {
            "n_steps": len(qstep[arm]),
            "quant_step_ms_mean": round(float(np.mean(qstep[arm])), 4),
            "quant_step_ms_median": round(float(np.median(qstep[arm])), 4),
            "gemv_step_ms_mean": round(float(np.mean(gstep[arm])), 4),
            "gemv_step_ms_median": round(float(np.median(gstep[arm])), 4),
            "quant_call_ms_mean": round(float(np.mean(allq[arm])), 5),
            "quant_call_ms_median": round(float(np.median(allq[arm])), 5),
            "quant_call_ms_p95": round(float(np.percentile(allq[arm], 95)), 5),
            "gemv_call_ms_mean": round(float(np.mean(allg[arm])), 5),
            "gemv_call_ms_median": round(float(np.median(allg[arm])), 5),
            "gemv_call_ms_p95": round(float(np.percentile(allg[arm], 95)), 5),
            "quant_calls_per_step_mean": round(float(np.mean(qcount[arm])), 2),
            "gemv_calls_per_step_mean": round(float(np.mean(gcount[arm])), 2),
            "n_quant_calls": len(allq[arm]), "n_gemv_calls": len(allg[arm]),
        }
    if "R_legacy" in ins["pooled"] and "B" in ins["pooled"]:
        a = ins["pooled"]["R_legacy"]; b = ins["pooled"]["B"]
        ins["ratio_R_over_B"] = {
            "quantization_latency_step_ratio": round(a["quant_step_ms_mean"] / b["quant_step_ms_mean"], 6),
            "int8_gemv_latency_step_ratio": round(a["gemv_step_ms_mean"] / b["gemv_step_ms_mean"], 6),
            "quant_call_latency_ratio": round(a["quant_call_ms_mean"] / b["quant_call_ms_mean"], 6),
            "gemv_call_latency_ratio": round(a["gemv_call_ms_mean"] / b["gemv_call_ms_mean"], 6),
        }
    # residual descriptive using timed median (per arm pooled median) minus instrumented means
    if "R_legacy" in ins["pooled"] and "B" in ins["pooled"] and per:
        ins["residual_other_ar_ms"] = {
            arm: round(pooled[f"{'R' if arm == 'R_legacy' else 'B'}_p50_ms"] -
                       ins["pooled"][arm]["quant_step_ms_mean"] - ins["pooled"][arm]["gemv_step_ms_mean"], 4)
            for arm in ARMS}
        ins["residual_note"] = "timed P50 ms minus instrumented-pass quant+gemv step means; approximate descriptive residual (different passes)"

    out = {
        "schema": "yue2-v16-f07-replay-analysis/1",
        "created_utc": now_utc(),
        "preregistration": "analysis/f07_v16/PREREGISTRATION_V16_F07.json",
        "preregistration_sha256": sha_file(A / "PREREGISTRATION_V16_F07.json"),
        "design": {"warmup_steps_excluded": 16, "instrumented_window": "steps [16,48)",
                   "trajectory_ids": tids},
        "verification": ver,
        "timed": {"per_trajectory": per, "pooled": pooled},
        "instrumented": ins,
    }
    import sys
    if sys.argv[1:] == ["--check"]:
        recorded = json.loads((A / "V16_F07_REPLAY.json").read_text())
        recorded.pop("created_utc", None)
        out.pop("created_utc", None)
        if recorded != out:
            raise ValueError("F07 fixed replay does not match the published summary")
        print("Fixed replay verified")
        return 0
    (A / "V16_F07_REPLAY.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    if per:
        cols = list(per[0].keys())
        with (A / "V16_F07_REPLAY.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(per)
    print("wrote", A / "V16_F07_REPLAY.json")
    print(json.dumps({"n_trajs": ver["n_trajectories"],
                      "seq_equal": all(v.get("sequence_sha_equal") for v in ver["per_trajectory"].values()),
                      "prefix_equal": all(v.get("prefix_sha_equal") for v in ver["per_trajectory"].values()),
                      "steps_equal": all(v.get("step_counts_equal") for v in ver["per_trajectory"].values()),
                      "pooled_ratio": pooled.get("ratio_of_sums_R_over_B"),
                      "R_p50": pooled.get("R_p50_ms"), "B_p50": pooled.get("B_p50_ms"),
                      "R_p95": pooled.get("R_p95_ms"), "B_p95": pooled.get("B_p95_ms"),
                      "ins_ratio": ins.get("ratio_R_over_B")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
