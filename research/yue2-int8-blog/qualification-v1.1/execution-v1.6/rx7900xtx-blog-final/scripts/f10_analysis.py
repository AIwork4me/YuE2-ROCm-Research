#!/usr/bin/env python3
"""F10 R/B ablation analysis: deliverables PERFORMANCE_RAW.jsonl, PERFORMANCE_PAIRS.csv,
PERFORMANCE_CI.json (+ analysis/f10/analysis_summary.json), from the durable ledger.

Definitions are frozen in analysis/f10/ABLATION_PREREGISTRATION.json.
No GPU work here.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parents[1]
Q = E.parents[1]
STATE = Path("/home/rocm/yue2-int8-blog-1.4/state-v15/perf")
LEDGER = STATE / "ledger"
F10 = E / "analysis/f10"
MEM_SAMPLER = STATE / "windows_gpu_mem.jsonl"
FORCED = E / "analysis/f04/forced_replay"

RESAMPLES = 20000
SEED = 74074
GROUP_ORDER = ["1024", "2048", "natural"]
GROUP_LABEL = {"1024": "fixed_1024", "2048": "fixed_2048", "natural": "natural"}
PRIMARY_ARMS = ("R_legacy", "B")


def now_utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jload(path, default=None):
    if not Path(path).is_file():
        return default
    return json.loads(Path(path).read_text())


def parse_ts(s):
    if s is None:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def read_jsonl(path):
    p = Path(path)
    if not p.is_file():
        return []
    out = []
    for line in p.read_text().splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def load_mem_samples():
    """Return list of (epoch, dedicated, shared, committed, adapter_name) for the main GPU adapter."""
    if not MEM_SAMPLER.is_file():
        return []
    raw = []
    for line in MEM_SAMPLER.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        ts = parse_ts(rec.get("ts"))
        if ts is None:
            continue
        raw.append((ts, rec.get("adapters") or []))
    if not raw:
        return []
    # main GPU adapter = adapter with the largest dedicated usage seen over the whole sampler log
    names = {}
    for _, ads in raw:
        for a in ads:
            nm = a.get("name")
            names[nm] = max(names.get(nm, 0), int(a.get("dedicated") or 0))
    if not names:
        return []
    main = max(names, key=lambda k: names[k])
    out = []
    for ts, ads in raw:
        for a in ads:
            if a.get("name") == main:
                out.append((ts, int(a.get("dedicated") or 0), int(a.get("shared") or 0),
                            int(a.get("committed") or 0), main))
                break
    return out


def attach_memory(rows, mem):
    if not mem:
        for r in rows:
            r["windows_gpu_dedicated_peak_bytes"] = None
            r["windows_gpu_shared_peak_bytes"] = None
            r["windows_gpu_committed_peak_bytes"] = None
            r["windows_gpu_adapter_name"] = None
            r["windows_gpu_samples"] = 0
        return
    ts_arr = np.array([m[0] for m in mem])
    ded = np.array([m[1] for m in mem], dtype=np.int64)
    sh = np.array([m[2] for m in mem], dtype=np.int64)
    com = np.array([m[3] for m in mem], dtype=np.int64)
    for r in rows:
        a = parse_ts(r.get("started_utc")); b = parse_ts(r.get("finished_utc"))
        if a is None or b is None:
            continue
        m = (ts_arr >= a - 0.25) & (ts_arr <= b + 0.25)
        n = int(m.sum())
        r["windows_gpu_samples"] = n
        if n:
            r["windows_gpu_dedicated_peak_bytes"] = int(ded[m].max())
            r["windows_gpu_shared_peak_bytes"] = int(sh[m].max())
            r["windows_gpu_committed_peak_bytes"] = int(com[m].max())
            r["windows_gpu_adapter_name"] = mem[0][4]
        else:
            r["windows_gpu_dedicated_peak_bytes"] = None
            r["windows_gpu_shared_peak_bytes"] = None
            r["windows_gpu_committed_peak_bytes"] = None
            r["windows_gpu_adapter_name"] = mem[0][4]


def tokens_equal(path_a, path_b):
    try:
        a = np.load(path_a).reshape(-1)
        b = np.load(path_b).reshape(-1)
        if a.shape != b.shape:
            return False, False
        return bool(np.array_equal(a, b)), bool(np.array_equal(a, b))
    except Exception:
        return None, None


def boot_ci(arr, lo=2.5, hi=97.5):
    return [float(np.percentile(arr, lo)), float(np.percentile(arr, hi))]


def main():
    plan = jload(F10 / "slot_plan.json")
    pairs_meta = {p["pair_id"]: p for p in plan["pairs"]}
    runs = read_jsonl(LEDGER / "runs.jsonl")
    sessions = read_jsonl(LEDGER / "sessions.jsonl")
    warmups = read_jsonl(LEDGER / "warmups.jsonl")
    attempts = read_jsonl(LEDGER / "attempts.jsonl")
    invocations = read_jsonl(LEDGER / "driver_invocations.jsonl")
    identities = read_jsonl(LEDGER / "identities.jsonl")

    # latest valid success per (pair_id, arm)
    ok = {}
    for r in runs:
        if r.get("status") == "success" and not r.get("excluded"):
            ok[(r["pair_id"], r["arm"])] = r

    # ---------- primary rows ----------
    raw_rows = [r for r in ok.values() if r["arm"] in PRIMARY_ARMS]
    raw_rows.sort(key=lambda r: (GROUP_ORDER.index(r["group"]), r["pair_id"], r["arm"]))
    mem = load_mem_samples()
    attach_memory(raw_rows, mem)

    ident_by_tag = {i.get("session_tag"): i for i in identities if i.get("validation") == "PASS"}

    def attach_identity(rows):
        for r in rows:
            idrec = ident_by_tag.get(r.get("session_tag"))
            if not idrec:
                continue
            idv = idrec.get("identity") or {}
            wr = ((idv.get("worker_runtime") or {}).get("runtime") or {})
            r["identity"] = {
                "identity_digest": r.get("identity_digest"),
                "identity_stable_digest": r.get("identity_stable_digest"),
                "device": idv.get("device"), "torch": idv.get("torch"),
                "torch_hip": idv.get("torch_hip"), "python": idv.get("python"),
                "server_pid": r.get("server_pid"),
                "server_started_utc": idv.get("server_started_utc"),
                "quant_dispatch": r.get("quant_dispatch"),
                "patched_modules": (wr.get("patch_info") or {}).get("patched_modules"),
                "extension_name": wr.get("extension_name"),
                "extension_file": wr.get("extension_file"),
                "extension_version": (r.get("quant_dispatch") or {}).get("extension_version"),
                "quant_env": {k: (idv.get("execution_environment") or {}).get(k) for k in
                              ("SGLANG_YUE2_INT8", "SGLANG_YUE2_INT8_FUSED_QUANT", "SGLANG_YUE2_INT8_QUANT_REF")},
                "identity_ledger": "state-v15/perf/ledger/identities.jsonl",
            }

    attach_identity(raw_rows)

    # add runtime_identity_digest + recheck dispatch
    for r in raw_rows:
        rid = r.get("runtime_identity")
        r["runtime_identity_digest"] = hashlib.sha256(
            json.dumps(rid, sort_keys=True, separators=(",", ":")).encode()).hexdigest() if rid else None
        qd = r.get("quant_dispatch") or {}
        r["quant_dispatch_proof_ok"] = bool(
            (r["arm"] == "B" and qd.get("mode") == "fused" and qd.get("fused") is True
             and qd.get("symbol") == "quantize_act_h128")
            or (r["arm"] == "R_legacy" and qd.get("mode") == "reference" and qd.get("fused") is False
                and qd.get("quant_ref") == "legacy"))

    # ---------- pair table ----------
    pair_rows = []
    for pid in [p["pair_id"] for p in plan["pairs"]]:
        pm = pairs_meta[pid]
        R = ok.get((pid, "R_legacy")); B = ok.get((pid, "B"))
        if not R or not B:
            pair_rows.append({"pair_id": pid, "group": pm["group"], "status": "incomplete"})
            continue
        abc_eq = sem_eq = None
        try:
            a_r = np.load(R["abc_tokens_path"]).reshape(-1)
            a_b = np.load(B["abc_tokens_path"]).reshape(-1)
            s_r = np.load(R["semantic_tokens_path"]).reshape(-1)
            s_b = np.load(B["semantic_tokens_path"]).reshape(-1)
            abc_eq = bool(a_r.shape == a_b.shape and np.array_equal(a_r, a_b))
            sem_eq = bool(s_r.shape == s_b.shape and np.array_equal(s_r, s_b))
        except Exception:
            pass
        T_R = R["client_wall_s"]; T_B = B["client_wall_s"]
        s_R = R["server_inference_s"]; s_B = B["server_inference_s"]
        tm_r = R.get("yue2_timing") or {}; tm_b = B.get("yue2_timing") or {}
        st_r = R.get("yue2_stage_seconds") or {}; st_b = B.get("yue2_stage_seconds") or {}
        def gv(d, *ks):
            for k in ks:
                if isinstance(d, dict) and k in d and d[k] is not None:
                    return d[k]
            return None
        ar_r = (tm_r.get("abc", {}).get("seconds") or 0) + (tm_r.get("semantic", {}).get("seconds") or 0)
        ar_b = (tm_b.get("abc", {}).get("seconds") or 0) + (tm_b.get("semantic", {}).get("seconds") or 0)
        ntok_r = int(R.get("abc_tokens", 0)) + int(R.get("semantic_tokens", 0))
        ntok_b = int(B.get("abc_tokens", 0)) + int(B.get("semantic_tokens", 0))
        row = {
            "pair_id": pid, "group": pm["group"], "budget": pm["semantic_max_tokens"],
            "prompt_index": pm["prompt_index"], "language": pm["language"],
            "prompt_key": pm["prompt_key"], "seed": pm["seed"], "spec_id": pm["spec_id"],
            "order": pm["order"],
            "T_R_s": round(T_R, 6), "T_B_s": round(T_B, 6),
            "ratio_R_over_B": round(T_R / T_B, 6), "speedup_R_over_B": round(T_R / T_B, 6),
            "saved_s": round(T_R - T_B, 6),
            "T_R_server_inference_s": round(s_R, 6), "T_B_server_inference_s": round(s_B, 6),
            "R_abc_tokens": R.get("abc_tokens"), "B_abc_tokens": B.get("abc_tokens"),
            "R_semantic_tokens": R.get("semantic_tokens"), "B_semantic_tokens": B.get("semantic_tokens"),
            "R_total_tokens": ntok_r, "B_total_tokens": ntok_b,
            "abc_tokens_equal": abc_eq, "semantic_tokens_equal": sem_eq,
            "tokens_equal": (bool(abc_eq and sem_eq) if (abc_eq is not None and sem_eq is not None) else None),
            "R_audio_s": R.get("audio_seconds"), "B_audio_s": B.get("audio_seconds"),
            "R_rtf": R.get("rtf"), "B_rtf": B.get("rtf"),
            "R_abc_s": gv(tm_r.get("abc", {}), "seconds"), "B_abc_s": gv(tm_b.get("abc", {}), "seconds"),
            "R_semantic_s": gv(tm_r.get("semantic", {}), "seconds"), "B_semantic_s": gv(tm_b.get("semantic", {}), "seconds"),
            "R_ar_s": round(ar_r, 6), "B_ar_s": round(ar_b, 6),
            "R_nar_s": gv(st_r, "yue2_nar_seconds"), "B_nar_s": gv(st_b, "yue2_nar_seconds"),
            "R_vae_decode_s": gv(st_r, "yue2_vae_decode_seconds"), "B_vae_decode_s": gv(st_b, "yue2_vae_decode_seconds"),
            "R_vae_s": gv(st_r, "yue2_vae_seconds"), "B_vae_s": gv(st_b, "yue2_vae_seconds"),
            "R_peak_memory_mb": R.get("peak_memory_mb"), "B_peak_memory_mb": B.get("peak_memory_mb"),
            "R_windows_dedicated_peak_bytes": R.get("windows_gpu_dedicated_peak_bytes"),
            "B_windows_dedicated_peak_bytes": B.get("windows_gpu_dedicated_peak_bytes"),
            "R_windows_shared_peak_bytes": R.get("windows_gpu_shared_peak_bytes"),
            "B_windows_shared_peak_bytes": B.get("windows_gpu_shared_peak_bytes"),
            "R_quant_dispatch_mode": (R.get("quant_dispatch") or {}).get("mode"),
            "B_quant_dispatch_mode": (B.get("quant_dispatch") or {}).get("mode"),
            "R_quant_ref": (R.get("quant_dispatch") or {}).get("quant_ref"),
            "R_quant_dispatch_proof_ok": R.get("quant_dispatch_proof_ok"),
            "B_quant_dispatch_proof_ok": B.get("quant_dispatch_proof_ok"),
            "R_execution_order": R.get("execution_order"), "B_execution_order": B.get("execution_order"),
            "R_session_index": R.get("session_index"), "B_session_index": B.get("session_index"),
            "status": "complete",
        }
        pair_rows.append(row)

    complete = [r for r in pair_rows if r.get("status") == "complete"]

    # ---------- CSV ----------
    csv_path = E / "PERFORMANCE_PAIRS.csv"
    cols = ["pair_id", "group", "budget", "prompt_index", "language", "prompt_key", "seed", "spec_id",
            "order", "T_R_s", "T_B_s", "ratio_R_over_B", "speedup_R_over_B", "saved_s",
            "T_R_server_inference_s", "T_B_server_inference_s",
            "R_abc_tokens", "B_abc_tokens", "R_semantic_tokens", "B_semantic_tokens",
            "R_total_tokens", "B_total_tokens", "abc_tokens_equal", "semantic_tokens_equal", "tokens_equal",
            "R_audio_s", "B_audio_s", "R_rtf", "B_rtf",
            "R_abc_s", "B_abc_s", "R_semantic_s", "B_semantic_s", "R_ar_s", "B_ar_s",
            "R_nar_s", "B_nar_s", "R_vae_decode_s", "B_vae_decode_s", "R_vae_s", "B_vae_s",
            "R_peak_memory_mb", "B_peak_memory_mb",
            "R_windows_dedicated_peak_bytes", "B_windows_dedicated_peak_bytes",
            "R_windows_shared_peak_bytes", "B_windows_shared_peak_bytes",
            "R_quant_dispatch_mode", "B_quant_dispatch_mode", "R_quant_ref",
            "R_quant_dispatch_proof_ok", "B_quant_dispatch_proof_ok",
            "R_execution_order", "B_execution_order", "R_session_index", "B_session_index", "status"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in pair_rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in cols})
    print("wrote", csv_path, "complete pairs", len(complete))

    # ---------- raw jsonl (all success rows: primary + secondary if present) ----------
    all_rows = list(ok.values())
    attach_memory(all_rows, mem)
    for r in all_rows:
        rid = r.get("runtime_identity")
        r["runtime_identity_digest"] = hashlib.sha256(
            json.dumps(rid, sort_keys=True, separators=(",", ":")).encode()).hexdigest() if rid else None
        r["deliverable_schema"] = "yue2-v15-f10-perf-raw-export/1"
    attach_identity(all_rows)
    all_rows.sort(key=lambda r: (GROUP_ORDER.index(r["group"]), r["pair_id"],
                                 ["R_legacy", "B", "R_exact"].index(r["arm"]) if r["arm"] in ("R_legacy", "B", "R_exact") else 9))
    raw_path = E / "PERFORMANCE_RAW.jsonl"
    with raw_path.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    print("wrote", raw_path, "rows", len(all_rows))

    # ---------- bootstrap stats ----------
    B = RESAMPLES
    ss = np.random.SeedSequence(SEED)
    group_children = ss.spawn(len(GROUP_ORDER) + 1)

    groups = {}
    idx_store = {}
    for gi, g in enumerate(GROUP_ORDER):
        gr = [r for r in complete if r["group"] == g]
        n = len(gr)
        if n == 0:
            groups[g] = {"n_pairs": 0, "status": "no_data"}
            continue
        TR = np.array([r["T_R_s"] for r in gr], dtype=float)
        TB = np.array([r["T_B_s"] for r in gr], dtype=float)
        idx = np.random.default_rng(group_children[gi]).integers(0, n, size=(B, n))
        idx_store[g] = (gr, TR, TB, idx)
        rs = TR[idx].sum(axis=1); bs = TB[idx].sum(axis=1)
        ratio = rs / bs
        tred = 1.0 - bs / rs
        saved = rs - bs
        pmed = np.median(TR[idx] / TB[idx], axis=1)
        dsaved = np.median(TR[idx] - TB[idx], axis=1)
        groups[g] = {
            "group": GROUP_LABEL[g], "n_pairs": n,
            "sum_T_R_s": round(float(TR.sum()), 6), "sum_T_B_s": round(float(TB.sum()), 6),
            "speedup_ratio_of_sums": round(float(TR.sum() / TB.sum()), 6),
            "time_reduction": round(float(1.0 - TB.sum() / TR.sum()), 6),
            "saved_seconds": round(float(TR.sum() - TB.sum()), 3),
            "paired_median_ratio": round(float(np.median(TR / TB)), 6),
            "paired_median_saved_s": round(float(np.median(TR - TB)), 3),
            "paired_min_ratio": round(float((TR / TB).min()), 6),
            "paired_max_ratio": round(float((TR / TB).max()), 6),
            "ci95": {
                "ratio_of_sums": boot_ci(ratio),
                "time_reduction": boot_ci(tred),
                "saved_seconds": boot_ci(saved),
                "paired_median_ratio": boot_ci(pmed),
                "paired_median_saved_s": boot_ci(dsaved),
            },
            "bootstrap_sd_ratio_of_sums": float(ratio.std(ddof=1)),
            "frac_boot_ratio_le_1": float((ratio <= 1.0).mean()),
            "n_pairs_ratio_gt_1": int((TR / TB > 1).sum()),
        }

    # overall stratified from the same group resamples
    if all(g in idx_store for g in GROUP_ORDER) and len(idx_store) == len(GROUP_ORDER):
        rs_all = None; bs_all = None; pmed_samples = []
        TR_all = []; TB_all = []
        for g in GROUP_ORDER:
            gr, TR, TB, idx = idx_store[g]
            rs_g = TR[idx].sum(axis=1); bs_g = TB[idx].sum(axis=1)
            rs_all = rs_g if rs_all is None else rs_all + rs_g
            bs_all = bs_g if bs_all is None else bs_all + bs_g
            pmed_samples.append(TR[idx] / TB[idx])
            TR_all.append(TR); TB_all.append(TB)
        TRc = np.concatenate(TR_all); TBc = np.concatenate(TB_all)
        ratio = rs_all / bs_all
        tred = 1.0 - bs_all / rs_all
        saved = rs_all - bs_all
        cat = np.concatenate(pmed_samples, axis=1)
        pmed = np.median(cat, axis=1)
        # pooled-unstratified sensitivity with its own child stream
        idxp = np.random.default_rng(group_children[len(GROUP_ORDER)]).integers(0, len(TRc), size=(B, len(TRc)))
        rsp = TRc[idxp].sum(axis=1); bsp = TBc[idxp].sum(axis=1)
        ratiop = rsp / bsp
        overall = {
            "group": "overall_stratified", "n_pairs": int(len(TRc)),
            "sum_T_R_s": round(float(TRc.sum()), 6), "sum_T_B_s": round(float(TBc.sum()), 6),
            "speedup_ratio_of_sums": round(float(TRc.sum() / TBc.sum()), 6),
            "time_reduction": round(float(1.0 - TBc.sum() / TRc.sum()), 6),
            "saved_seconds": round(float(TRc.sum() - TBc.sum()), 3),
            "paired_median_ratio": round(float(np.median(TRc / TBc)), 6),
            "paired_median_saved_s": round(float(np.median(TRc - TBc)), 3),
            "ci95": {
                "ratio_of_sums": boot_ci(ratio),
                "time_reduction": boot_ci(tred),
                "saved_seconds": boot_ci(saved),
                "paired_median_ratio": boot_ci(pmed),
            },
            "bootstrap_sd_ratio_of_sums": float(ratio.std(ddof=1)),
            "frac_boot_ratio_le_1": float((ratio <= 1.0).mean()),
            "n_pairs_ratio_gt_1": int((TRc / TBc > 1).sum()),
            "pooled_unstratified_sensitivity": {
                "speedup_ratio_of_sums": round(float(TRc.sum() / TBc.sum()), 6),
                "ci95_ratio_of_sums": boot_ci(ratiop),
                "frac_boot_ratio_le_1": float((ratiop <= 1.0).mean()),
            },
        }
        groups["overall"] = overall
    else:
        groups["overall"] = {"status": "incomplete_groups", "n_pairs": len(complete)}

    # ---------- endpoint ratio-of-sums table (per group + overall) ----------
    endpoint_defs = {
        "client_wall_s": lambda r, arm: r["T_%s_s" % "R" if arm == "R" else "B"] if False else None,
    }
    ep_map = {
        "client_wall_s": ("T_R_s", "T_B_s"),
        "server_inference_s": ("T_R_server_inference_s", "T_B_server_inference_s"),
        "abc_seconds": ("R_abc_s", "B_abc_s"),
        "semantic_seconds": ("R_semantic_s", "B_semantic_s"),
        "ar_seconds": ("R_ar_s", "B_ar_s"),
        "nar_seconds": ("R_nar_s", "B_nar_s"),
        "vae_decode_seconds": ("R_vae_decode_s", "B_vae_decode_s"),
        "vae_seconds": ("R_vae_s", "B_vae_s"),
        "audio_seconds": ("R_audio_s", "B_audio_s"),
    }
    by_endpoint = {}
    for ep, (kr, kb) in ep_map.items():
        by_endpoint[ep] = {}
        for g in GROUP_ORDER + ["overall"]:
            if g == "overall":
                gr = complete
            else:
                gr = [r for r in complete if r["group"] == g]
            vals_r = [r.get(kr) for r in gr if r.get(kr) is not None]
            vals_b = [r.get(kb) for r in gr if r.get(kb) is not None]
            if len(vals_r) == 0 or len(vals_b) == 0:
                continue
            sr = float(np.sum(vals_r)); sb = float(np.sum(vals_b))
            d = {"sum_R": round(sr, 4), "sum_B": round(sb, 4),
                 "ratio_R_over_B": round(sr / sb, 6) if sb else None,
                 "time_reduction": round(1.0 - sb / sr, 6) if sr else None,
                 "saved": round(sr - sb, 4)}
            by_endpoint[ep][("overall" if g == "overall" else GROUP_LABEL[g])] = d

    # ---------- equality / divergence summary ----------
    eq = {}
    for g in GROUP_ORDER:
        gr = [r for r in complete if r["group"] == g]
        eq[g] = {
            "n_pairs": len(gr),
            "tokens_equal_pairs": sum(1 for r in gr if r.get("tokens_equal") is True),
            "abc_tokens_equal_pairs": sum(1 for r in gr if r.get("abc_tokens_equal") is True),
            "semantic_tokens_equal_pairs": sum(1 for r in gr if r.get("semantic_tokens_equal") is True),
            "pairs_tokens_differ": [r["pair_id"] for r in gr if r.get("tokens_equal") is False],
            "R_total_tokens_sum": int(sum(r["R_total_tokens"] for r in gr)),
            "B_total_tokens_sum": int(sum(r["B_total_tokens"] for r in gr)),
            "mean_R_audio_s": round(float(np.mean([r["R_audio_s"] for r in gr])), 4) if gr else None,
            "mean_B_audio_s": round(float(np.mean([r["B_audio_s"] for r in gr])), 4) if gr else None,
            "audio_sha_equal_pairs": None,
        }

    # ---------- dispatch proof ----------
    proof = {"n_rows": len(raw_rows), "all_rows_dispatch_proof_ok": bool(raw_rows) and all(r.get("quant_dispatch_proof_ok") for r in raw_rows)}
    from collections import Counter
    ctr = Counter()
    for r in raw_rows:
        qd = r.get("quant_dispatch") or {}
        key = "%s|mode=%s|fused=%s|quant_ref=%s|symbol=%s|requested=%s|extver=%s" % (
            r["arm"], qd.get("mode"), qd.get("fused"), qd.get("quant_ref"),
            qd.get("symbol"), qd.get("requested"), qd.get("extension_version"))
        ctr[key] += 1
    proof["dispatch_variants"] = dict(ctr)
    for arm in PRIMARY_ARMS:
        gr = [r for r in raw_rows if r["arm"] == arm]
        proof[arm] = {
            "n": len(gr),
            "modes": sorted(set(str((r.get("quant_dispatch") or {}).get("mode")) for r in gr)),
            "quant_refs": sorted(set(str((r.get("quant_dispatch") or {}).get("quant_ref")) for r in gr)),
            "symbols": sorted(set(str((r.get("quant_dispatch") or {}).get("symbol")) for r in gr)),
            "unique_runtime_identity_digest": len(set(r.get("runtime_identity_digest") for r in gr)),
        }

    # ---------- session / wall accounting ----------
    sess_ok = [s for s in sessions if s.get("status") == "completed"]
    wall = {
        "n_sessions_completed": len(sess_ok),
        "sum_session_wall_s": round(sum(float(s.get("wall_s") or 0) for s in sess_ok), 2),
        "sum_warmup_wall_s": round(sum(float(w.get("client_wall_s") or 0) for w in warmups if w.get("status") == "success"), 2),
        "n_warmups": len(warmups),
        "sum_success_client_wall_s": round(sum(r["client_wall_s"] for r in raw_rows), 2),
        "n_attempts": len(attempts),
        "n_failed_attempts": sum(1 for a in attempts if a.get("status") != "success"),
        "driver_invocations": [{k: v for k, v in i.items() if k in ("invocation_id", "started_utc", "ended_utc", "groups", "sessions_executed", "n_valid_members", "max_new_sessions")}
                               for i in invocations if i.get("event") == "end"],
    }

    # ---------- forced replay (if numerics F04 outputs exist) ----------
    fr = None
    fr_summary = FORCED / "summary.json"
    if fr_summary.is_file():
        sm = jload(fr_summary)
        fr = {"summary_path": str(fr_summary), "summary": sm}
        wb = jload(FORCED / "B/worker_result.json")
        wr = jload(FORCED / "R/worker_result.json")
        if wb and wr:
            fr["B"] = {k: wb.get(k) for k in ("arm", "load_seconds", "prefill_seconds", "sequence_tokens",
                                               "abc_tokens", "semantic_tokens", "step_time_median_s",
                                               "step_time_mean_s", "greedy_sequence_sha256", "sequence_sha256")}
            fr["R"] = {k: wr.get(k) for k in ("arm", "load_seconds", "prefill_seconds", "sequence_tokens",
                                               "abc_tokens", "semantic_tokens", "step_time_median_s",
                                               "step_time_mean_s", "greedy_sequence_sha256", "sequence_sha256")}
            fr["step_time_ratio_R_over_B"] = (wr["step_time_median_s"] / wb["step_time_median_s"]
                                              if wr.get("step_time_median_s") and wb.get("step_time_median_s") else None)
        c = jload(FORCED / "compare_R_B.json")
        if c:
            fr["compare_R_B"] = c

    # ---------- forced replay from numerics F04 outputs (B, R exact, R_old) ----------
    if fr is None and (FORCED / 'compare_Rold_B.json').is_file():
        fr_paths = {a: FORCED / a / 'worker_result.json' for a in ('B', 'R', 'R_old')}
        if all(p.is_file() for p in fr_paths.values()):
            arms_meta = {}
            for a, p in fr_paths.items():
                w = jload(p)
                arms_meta[a] = {k: w.get(k) for k in ('arm', 'load_seconds', 'prefill_seconds', 'sequence_tokens',
                                                        'abc_tokens', 'semantic_tokens', 'step_time_median_s',
                                                        'step_time_mean_s', 'greedy_sequence_sha256', 'sequence_sha256')}
            comp = {}
            for tag, fname in (('R_legacy_vs_B', 'compare_Rold_B.json'), ('R_exact_vs_B', 'compare_R_B.json'),
                               ('R_legacy_vs_R_exact', 'compare_Rold_R.json')):
                c = jload(FORCED / fname)
                if c:
                    comp[tag] = c
            keys = ('steps', 'top1_match_rate', 'relative_l2_max', 'relative_l2_median', 'max_abs_diff',
                    'first_top1_divergence', 'greedy_sequence_equal', 'ref_step_time_median_s',
                    'cand_step_time_median_s', 'step_time_ratio_ref_over_cand')
            fr = {
                'source_dir': str(FORCED),
                'trajectory_dir': 'state-v14/wsb/candidates/B/B_p187_c0',
                'trajectory_slot': 'B_p187_c0',
                'steps': arms_meta['B'].get('sequence_tokens'),
                'abc_tokens': arms_meta['B'].get('abc_tokens'),
                'semantic_tokens': arms_meta['B'].get('semantic_tokens'),
                'arms': arms_meta,
                'primary_R_legacy_vs_B': {k: comp.get('R_legacy_vs_B', {}).get(k) for k in keys} if 'R_legacy_vs_B' in comp else None,
                'secondary_R_exact_vs_B': {k: comp.get('R_exact_vs_B', {}).get(k) for k in keys} if 'R_exact_vs_B' in comp else None,
                'R_legacy_vs_R_exact': {k: comp.get('R_legacy_vs_R_exact', {}).get(k) for k in keys} if 'R_legacy_vs_R_exact' in comp else None,
                'phase_timing': {tag: (comp[tag].get('phases') or {}) for tag in comp},
                'note': 'Forced replay is supplementary mechanism evidence (same token sequence for both arms); not part of primary paired CI. R_exact = corrected exact Python reference; R_legacy = pre-F04 legacy reference (primary F10 R definition).',
            }

    # ---------- write PERFORMANCE_CI.json ----------
    ci_doc = {
        "schema": "yue2-v15-f10-performance-ci/1",
        "created_utc": now_utc(),
        "preregistration": "analysis/f10/ABLATION_PREREGISTRATION.json",
        "preregistration_sha256": sha256_file(F10 / "ABLATION_PREREGISTRATION.json"),
        "definitions": {
            "speedup": "sum(T_R)/sum(T_B) using client_wall_s",
            "time_reduction": "1 - sum(T_B)/sum(T_R)",
            "saved_seconds": "sum(T_R) - sum(T_B)",
            "paired_median": "median over pairs of T_R,i / T_B,i",
            "T_R_s": "client_wall_s of the R_legacy member (HTTP round trip, perf_counter)",
            "T_B_s": "client_wall_s of the B member",
            "group_labels": GROUP_LABEL,
        },
        "bootstrap": {
            "resamples": RESAMPLES, "seed": SEED,
            "rng": "numpy.random.SeedSequence(74074).spawn(4): children 0..2 per-group integer index draws, child 3 pooled sensitivity",
            "unit": "pair, resampled with replacement within group",
            "overall": "stratified by group using the same per-group resamples; overall paired median from concatenated resampled pair ratios",
            "ci": "two-sided 95% percentile interval [2.5, 97.5]",
            "pooled_unstratified": "sensitivity only",
        },
        "groups": groups,
        "by_endpoint_ratio_of_sums": by_endpoint,
        "token_equality": eq,
        "dispatch_proof": proof,
        "wall_accounting": wall,
        "forced_replay": fr,
        "n_primary_rows": len(raw_rows),
        "n_complete_primary_pairs": len(complete),
    }
    ci_path = E / "PERFORMANCE_CI.json"
    ci_path.write_text(json.dumps(ci_doc, indent=1, ensure_ascii=False) + "\n")
    print("wrote", ci_path)
    for g in GROUP_ORDER + ["overall"]:
        d = groups.get(g, {})
        if d.get("speedup_ratio_of_sums") is not None:
            print(g, "n=%d ratio=%.4f CI=%s red=%.4f saved=%.1f med=%.4f" % (
                d["n_pairs"], d["speedup_ratio_of_sums"], d["ci95"]["ratio_of_sums"],
                d["time_reduction"], d["saved_seconds"], d["paired_median_ratio"]))
    print("dispatch proof ok:", proof["all_rows_dispatch_proof_ok"])
    print("wall:", wall["sum_success_client_wall_s"], "sessions wall", wall["sum_session_wall_s"],
          "warmups", wall["sum_warmup_wall_s"])


if __name__ == "__main__":
    main()
