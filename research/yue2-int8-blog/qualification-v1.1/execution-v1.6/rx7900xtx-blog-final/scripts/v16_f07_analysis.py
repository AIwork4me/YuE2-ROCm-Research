#!/usr/bin/env python3
"""F07 v1.6 R/B ablation analysis: V16_F07_PAIRS.csv, V16_F07_RAW.jsonl, V16_F07_CI.json.

Definitions are frozen in analysis/f07_v16/PREREGISTRATION_V16_F07.json.
No GPU work here. Deterministic bootstrap.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

F = Path(__file__).resolve().parents[1]
STATE = Path("/home/rocm/yue2-int8-blog-1.4/state-v16/f07")
LEDGER = STATE / "ledger"
A = F / "analysis/f07_v16"
MEM_SAMPLERS = [A / "windows_gpu_mem.jsonl", A / "windows_gpu_mem_f07.jsonl"]

RESAMPLES = 20000
SEED = 160726
GROUP_ORDER = ["fixed_1024", "fixed_2048", "fixed_4096", "natural"]
GROUP_LABEL = {"fixed_1024": "fixed_1024", "fixed_2048": "fixed_2048",
               "fixed_4096": "fixed_4096", "natural": "natural"}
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
    raw = []
    for mp in MEM_SAMPLERS:
        if not Path(mp).is_file():
            continue
        for line in Path(mp).read_text().splitlines():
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


def boot_ci(arr, lo=2.5, hi=97.5):
    return [float(np.percentile(arr, lo)), float(np.percentile(arr, hi))]


def summarize_ratio(TR, TB):
    return {
        "sum_T_R_s": round(float(TR.sum()), 6),
        "sum_T_B_s": round(float(TB.sum()), 6),
        "speedup_ratio_of_sums": round(float(TR.sum() / TB.sum()), 6),
        "time_reduction": round(float(1.0 - TB.sum() / TR.sum()), 6),
        "saved_seconds": round(float(TR.sum() - TB.sum()), 3),
        "paired_median_ratio": round(float(np.median(TR / TB)), 6),
        "paired_median_saved_s": round(float(np.median(TR - TB)), 3),
        "paired_min_ratio": round(float((TR / TB).min()), 6),
        "paired_max_ratio": round(float((TR / TB).max()), 6),
        "n_pairs_ratio_gt_1": int((TR / TB > 1).sum()),
    }


def summarize_boot(sample):
    """sample: dict of 1-D arrays."""
    return {
        "ci95_ratio_of_sums": boot_ci(sample["ratio"]),
        "ci95_time_reduction": boot_ci(sample["tred"]),
        "ci95_saved_seconds": boot_ci(sample["saved"]),
        "ci95_paired_median_ratio": boot_ci(sample["pmed"]),
        "ci95_paired_median_saved_s": boot_ci(sample["dsaved"]),
        "frac_boot_ratio_le_1": float((sample["ratio"] <= 1.0).mean()),
        "boot_sd_ratio_of_sums": float(sample["ratio"].std(ddof=1)),
    }


def cluster_draws(TR, TB, clusters, rng, B):
    """Prompt-cluster bootstrap: resample clusters with replacement, carry all their pairs.

    Cluster sizes may differ (fixed_4096: some prompts contribute 1 pair, some 2), so a
    replicate has a variable number of pairs; medians are computed per replicate from the
    drawn clusters' pair values.
    """
    uniq = sorted(set(clusters), key=lambda x: int(x))
    idxs = [np.where(np.asarray(clusters) == c)[0] for c in uniq]
    k = len(uniq)
    draws = rng.integers(0, k, size=(B, k))
    cTR = np.array([TR[idx].sum() for idx in idxs])
    cTB = np.array([TB[idx].sum() for idx in idxs])
    rs = cTR[draws].sum(axis=1); bs = cTB[draws].sum(axis=1)
    ratios = TR / TB; ds = TR - TB
    pmed = np.empty(B); dmed = np.empty(B)
    for i in range(B):
        idx = np.concatenate([idxs[c] for c in draws[i]])
        pmed[i] = np.median(ratios[idx]); dmed[i] = np.median(ds[idx])
    return {"rs": rs, "bs": bs, "ratio": rs / bs, "tred": 1.0 - bs / rs,
            "saved": rs - bs, "pmed": pmed, "dsaved": dmed,
            "draws": draws, "idxs": idxs}


def pair_draws(TR, TB, rng, B):
    n = len(TR)
    draws = rng.integers(0, n, size=(B, n))
    rs = TR[draws].sum(axis=1); bs = TB[draws].sum(axis=1)
    ratios = TR / TB; ds = TR - TB
    return {"rs": rs, "bs": bs, "ratio": rs / bs, "tred": 1.0 - bs / rs,
            "saved": rs - bs, "pmed": np.median(ratios[draws], axis=1),
            "dsaved": np.median(ds[draws], axis=1), "pair_draw": draws}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="By default, check the exported F07 data without modifying it")
    parser.add_argument("--export-private", action="store_true", help="rebuild exports from the original local ledger on a private copy")
    public = not parser.parse_args().export_private
    plan = jload(A / "slot_plan.json")
    pairs_meta = {p["pair_id"]: p for p in plan["pairs"]}
    runs = read_jsonl(A / "V16_F07_RAW.jsonl" if public else LEDGER / "runs.jsonl")
    if len(runs) < 152:
        raise ValueError("Missing or incomplete campaign. No outputs have been written.")
    sessions = [] if public else read_jsonl(LEDGER / "sessions.jsonl")
    warmups = [] if public else read_jsonl(LEDGER / "warmups.jsonl")
    attempts = [] if public else read_jsonl(LEDGER / "attempts.jsonl")
    invocations = [] if public else read_jsonl(LEDGER / "driver_invocations.jsonl")
    identities = [] if public else read_jsonl(LEDGER / "identities.jsonl")

    ok = {}
    for r in runs:
        if r.get("status") == "success" and not r.get("excluded"):
            ok[(r["pair_id"], r["arm"])] = r
    raw_rows = [r for r in ok.values() if r["arm"] in PRIMARY_ARMS]
    raw_rows.sort(key=lambda r: (GROUP_ORDER.index(r["group"]), r["pair_id"], r["arm"]))
    mem = load_mem_samples()
    if len(raw_rows) != 152 or (public and len(runs) != 152):
        raise ValueError("Missing or duplicate primary slots")
    if not public:
        attach_memory(raw_rows, mem)

    ident_by_tag = {i.get("session_tag"): i for i in identities if i.get("validation") == "PASS"}

    for r in raw_rows:
        rid = r.get("runtime_identity")
        r["runtime_identity_digest"] = hashlib.sha256(
            json.dumps(rid, sort_keys=True, separators=(",", ":")).encode()).hexdigest() if rid else None
        qd = r.get("quant_dispatch") or {}
        r["quant_dispatch_proof_ok"] = bool(
            (r["arm"] == "B" and qd.get("mode") == "fused" and qd.get("fused") is True
             and qd.get("symbol") == "quantize_act_h128")
            or (r["arm"] == "R_legacy" and qd.get("mode") == "reference" and qd.get("fused") is False
                and qd.get("quant_ref") == "legacy" and qd.get("symbol") is None))
        idrec = ident_by_tag.get(r.get("session_tag"))
        if idrec:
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
            }

    # ---------- pair table ----------
    pair_rows = []
    for pm in plan["pairs"]:
        pid = pm["pair_id"]
        R = ok.get((pid, "R_legacy")); B = ok.get((pid, "B"))
        if not R or not B:
            pair_rows.append({"pair_id": pid, "group": pm["group"], "status": "incomplete"})
            continue
        abc_eq = sem_eq = None
        if public:
            def token_equal(field):
                if not all(len(arm.get(field, "")) == 64 for arm in (R, B)):
                    raise ValueError("Missing token digest")
                return R[field] == B[field]
            abc_eq = token_equal("abc_tokens_sha256")
            sem_eq = token_equal("semantic_tokens_sha256")
        else:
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
            "seed": pm["seed"], "seed_role": pm["seed_role"],
            "block": pm["block"], "block_pos": pm["block_pos"], "order": pm["order"],
            "T_R_s": round(T_R, 6), "T_B_s": round(T_B, 6),
            "ratio_R_over_B": round(T_R / T_B, 6), "speedup_R_over_B": round(T_R / T_B, 6),
            "saved_s": round(T_R - T_B, 6),
            "T_R_server_inference_s": round(s_R, 6), "T_B_server_inference_s": round(s_B, 6),
            "R_abc_tokens": R.get("abc_tokens"), "B_abc_tokens": B.get("abc_tokens"),
            "R_semantic_tokens": R.get("semantic_tokens"), "B_semantic_tokens": B.get("semantic_tokens"),
            "R_total_tokens": ntok_r, "B_total_tokens": ntok_b,
            "abc_tokens_equal": abc_eq, "semantic_tokens_equal": sem_eq,
            "tokens_equal": (bool(abc_eq and sem_eq) if (abc_eq is not None and sem_eq is not None) else None),
            "equal_token_counts": bool(ntok_r == ntok_b and R.get("abc_tokens") == B.get("abc_tokens")),
            "R_audio_s": R.get("audio_seconds"), "B_audio_s": B.get("audio_seconds"),
            "R_rtf": R.get("rtf"), "B_rtf": B.get("rtf"),
            "R_abc_s": gv(tm_r.get("abc", {}), "seconds"), "B_abc_s": gv(tm_b.get("abc", {}), "seconds"),
            "R_semantic_s": gv(tm_r.get("semantic", {}), "seconds"), "B_semantic_s": gv(tm_b.get("semantic", {}), "seconds"),
            "R_transition_s": gv(tm_r.get("semantic", {}), "transition_seconds"),
            "B_transition_s": gv(tm_b.get("semantic", {}), "transition_seconds"),
            "R_ar_s": round(ar_r, 6), "B_ar_s": round(ar_b, 6),
            "R_nar_s": gv(st_r, "yue2_nar_seconds"), "B_nar_s": gv(st_b, "yue2_nar_seconds"),
            "R_vae_decode_s": gv(st_r, "yue2_vae_decode_seconds"), "B_vae_decode_s": gv(st_b, "yue2_vae_decode_seconds"),
            "R_vae_write_s": gv(st_r, "yue2_vae_write_seconds"), "B_vae_write_s": gv(st_b, "yue2_vae_write_seconds"),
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
            "R_ar_cache_hit_inferred": R.get("ar_cache_hit_inferred"),
            "B_ar_cache_hit_inferred": B.get("ar_cache_hit_inferred"),
            "R_ar_capacity": ((R.get("cache_state") or {}).get("ar_session_acquired") or {}).get("capacity"),
            "B_ar_capacity": ((B.get("cache_state") or {}).get("ar_session_acquired") or {}).get("capacity"),
            "R_session_index": R.get("session_index"), "B_session_index": B.get("session_index"),
            "status": "complete",
        }
        pair_rows.append(row)

    complete = [r for r in pair_rows if r.get("status") == "complete"]

    # ---------- CSV ----------
    cols = list(pair_rows[0].keys()) if pair_rows else []
    csv_path = A / "V16_F07_PAIRS.csv"
    if public:
        with csv_path.open(newline="", encoding="utf-8") as handle:
            recorded = list(csv.DictReader(handle))
        derived = [{c: ("" if r.get(c) is None else str(r[c])) for c in cols} for r in pair_rows]
        if len(complete) != 76 or derived != recorded:
            differing = sorted({c for x, y in zip(derived, recorded) for c in cols if x[c] != y.get(c)})
            raise ValueError(f"F07 pair count or columns differ: {differing}")
    else:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in pair_rows:
                w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in cols})
        print("wrote", csv_path, "complete pairs", len(complete), "of", len(pair_rows))

        # ---------- raw jsonl ----------
        all_rows = list(ok.values())
        attach_memory(all_rows, mem)
        for r in all_rows:
            rid = r.get("runtime_identity")
            r["runtime_identity_digest"] = hashlib.sha256(
                json.dumps(rid, sort_keys=True, separators=(",", ":")).encode()).hexdigest() if rid else None
            r["deliverable_schema"] = "yue2-v16-f07-perf-raw-export/1"
        all_rows.sort(key=lambda r: (GROUP_ORDER.index(r["group"]), r["pair_id"],
                                     ["R_legacy", "B"].index(r["arm"]) if r["arm"] in ("R_legacy", "B") else 9))
        raw_path = A / "V16_F07_RAW.jsonl"
        with raw_path.open("w", encoding="utf-8") as f:
            for r in all_rows:
                f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        print("wrote", raw_path, "rows", len(all_rows))

    # ---------- bootstrap streams ----------
    B = RESAMPLES
    ss = np.random.SeedSequence(SEED)
    children = ss.spawn(4 * len(GROUP_ORDER) + 2)

    groups = {}
    prompt_boot = {}
    pair_boot = {}
    idx_by_group = {}
    for gi, g in enumerate(GROUP_ORDER):
        gr = [r for r in complete if r["group"] == g]
        n = len(gr)
        if n == 0:
            groups[g] = {"n_pairs": 0, "status": "no_data"}
            continue
        TR = np.array([r["T_R_s"] for r in gr], dtype=float)
        TB = np.array([r["T_B_s"] for r in gr], dtype=float)
        clusters = [r["prompt_index"] for r in gr]
        rng_pc = np.random.default_rng(children[4 * gi])
        rng_pair = np.random.default_rng(children[4 * gi + 1])
        pc = cluster_draws(TR, TB, clusters, rng_pc, B)
        pb = pair_draws(TR, TB, rng_pair, B)
        prompt_boot[g] = (pc, TR, TB, gr)
        pair_boot[g] = (pb, TR, TB, gr)
        idx_by_group[g] = (TR, TB)
        gs = {"group": g, "n_pairs": n,
              "n_prompts": len(set(clusters)),
              "n_blocks": len(set(r["block"] for r in gr)),
              "n_seeds": len(set(r["seed"] for r in gr)),
              "n_languages": len(set(r["language"] for r in gr)),
              "n_pairs_ratio_gt_1": int((TR / TB > 1).sum())}
        gs.update(summarize_ratio(TR, TB))
        gs["primary_prompt_clustered"] = summarize_boot(pc)
        gs["sensitivity_pair_bootstrap"] = summarize_boot(pb)
        groups[g] = gs

    # ---------- overall stratified ----------
    if all(g in prompt_boot for g in GROUP_ORDER):
        def combine_strat(store):
            rs = None; bs = None
            for g in GROUP_ORDER:
                b = store[g][0]
                rs = b["rs"] if rs is None else rs + b["rs"]
                bs = b["bs"] if bs is None else bs + b["bs"]
            ratio = rs / bs; tred = 1 - bs / rs; saved = rs - bs
            pmed = np.empty(B); dsaved = np.empty(B)
            for i in range(B):
                cr = []; cd = []
                for g in GROUP_ORDER:
                    b = store[g][0]; TRg, TBg = store[g][1], store[g][2]
                    if "pair_draw" in b:
                        idx = b["pair_draw"][i]
                    else:
                        idx = np.concatenate([b["idxs"][c] for c in b["draws"][i]])
                    cr.append((TRg / TBg)[idx]); cd.append((TRg - TBg)[idx])
                pmed[i] = np.median(np.concatenate(cr))
                dsaved[i] = np.median(np.concatenate(cd))
            return {"ratio": ratio, "tred": tred, "saved": saved, "pmed": pmed, "dsaved": dsaved}
        TRc = np.concatenate([idx_by_group[g][0] for g in GROUP_ORDER])
        TBc = np.concatenate([idx_by_group[g][1] for g in GROUP_ORDER])
        pc_all = combine_strat(prompt_boot)
        pb_all = combine_strat(pair_boot)
        ov = {"group": "overall_stratified", "n_pairs": int(len(TRc)),
              "n_prompts": int(sum(groups[g]["n_prompts"] for g in GROUP_ORDER))}
        ov.update(summarize_ratio(TRc, TBc))
        ov["primary_prompt_clustered"] = summarize_boot(pc_all)
        ov["sensitivity_pair_bootstrap"] = summarize_boot(pb_all)
        groups["overall"] = ov
    else:
        groups["overall"] = {"status": "incomplete_groups", "n_pairs": len(complete)}

    # ---------- endpoint ratio-of-sums ----------
    ep_map = {
        "client_wall_s": ("T_R_s", "T_B_s"),
        "server_inference_s": ("T_R_server_inference_s", "T_B_server_inference_s"),
        "abc_seconds": ("R_abc_s", "B_abc_s"),
        "semantic_seconds": ("R_semantic_s", "B_semantic_s"),
        "transition_seconds": ("R_transition_s", "B_transition_s"),
        "ar_seconds": ("R_ar_s", "B_ar_s"),
        "nar_seconds": ("R_nar_s", "B_nar_s"),
        "vae_decode_seconds": ("R_vae_decode_s", "B_vae_decode_s"),
        "vae_write_seconds": ("R_vae_write_s", "B_vae_write_s"),
        "vae_seconds": ("R_vae_s", "B_vae_s"),
        "audio_seconds": ("R_audio_s", "B_audio_s"),
    }
    by_endpoint = {}
    for ep, (kr, kb) in ep_map.items():
        by_endpoint[ep] = {}
        for g in GROUP_ORDER + ["overall"]:
            gr = complete if g == "overall" else [r for r in complete if r["group"] == g]
            vals_r = [r.get(kr) for r in gr if r.get(kr) is not None]
            vals_b = [r.get(kb) for r in gr if r.get(kb) is not None]
            if len(vals_r) == 0 or len(vals_b) == 0 or len(vals_r) != len(vals_b):
                continue
            sr = float(np.sum(vals_r)); sb = float(np.sum(vals_b))
            by_endpoint[ep][g] = {"sum_R": round(sr, 4), "sum_B": round(sb, 4),
                                  "ratio_R_over_B": round(sr / sb, 6) if sb else None,
                                  "time_reduction": round(1.0 - sb / sr, 6) if sr else None,
                                  "saved": round(sr - sb, 4)}

    # ---------- token equality / length ----------
    eq = {}
    for g in GROUP_ORDER:
        gr = [r for r in complete if r["group"] == g]
        eq[g] = {
            "n_pairs": len(gr),
            "tokens_equal_pairs": sum(1 for r in gr if r.get("tokens_equal") is True),
            "abc_tokens_equal_pairs": sum(1 for r in gr if r.get("abc_tokens_equal") is True),
            "semantic_tokens_equal_pairs": sum(1 for r in gr if r.get("semantic_tokens_equal") is True),
            "equal_token_counts_pairs": sum(1 for r in gr if r.get("equal_token_counts") is True),
            "pairs_tokens_differ": [r["pair_id"] for r in gr if r.get("tokens_equal") is False],
            "R_total_tokens_sum": int(sum(r["R_total_tokens"] for r in gr)),
            "B_total_tokens_sum": int(sum(r["B_total_tokens"] for r in gr)),
            "mean_R_tokens": round(float(np.mean([r["R_total_tokens"] for r in gr])), 2) if gr else None,
            "mean_B_tokens": round(float(np.mean([r["B_total_tokens"] for r in gr])), 2) if gr else None,
            "mean_R_audio_s": round(float(np.mean([r["R_audio_s"] for r in gr])), 4) if gr else None,
            "mean_B_audio_s": round(float(np.mean([r["B_audio_s"] for r in gr])), 4) if gr else None,
            "mean_token_diff_B_minus_R": round(float(np.mean([r["B_total_tokens"] - r["R_total_tokens"] for r in gr])), 2) if gr else None,
            "mean_audio_diff_B_minus_R_s": round(float(np.mean([r["B_audio_s"] - r["R_audio_s"] for r in gr])), 4) if gr else None,
            "mean_token_pct_diff": round(float(np.mean([(r["B_total_tokens"] - r["R_total_tokens"]) / r["R_total_tokens"] * 100 for r in gr])), 3) if gr else None,
            "mean_audio_pct_diff": round(float(np.mean([(r["B_audio_s"] - r["R_audio_s"]) / r["R_audio_s"] * 100 for r in gr])), 3) if gr else None,
        }
        eq[g]["mean_R_rtf"] = round(float(np.mean([r["R_rtf"] for r in gr])), 6) if gr else None
        eq[g]["mean_B_rtf"] = round(float(np.mean([r["B_rtf"] for r in gr])), 6) if gr else None
        eq[g]["median_R_rtf"] = round(float(np.median([r["R_rtf"] for r in gr])), 6) if gr else None
        eq[g]["median_B_rtf"] = round(float(np.median([r["B_rtf"] for r in gr])), 6) if gr else None

    # equal-token-count subset (descriptive), equal-sequence subset
    eq_tok = [r for r in complete if r.get("equal_token_counts")]
    eq_seq = [r for r in complete if r.get("tokens_equal") is True]

    def subset_summary(rows):
        if not rows:
            return {"n_pairs": 0}
        TR = np.array([r["T_R_s"] for r in rows]); TB = np.array([r["T_B_s"] for r in rows])
        d = {"n_pairs": len(rows), "pair_ids": [r["pair_id"] for r in rows]}
        d.update(summarize_ratio(TR, TB))
        return d
    equal_tokens_subset = subset_summary(eq_tok)
    equal_sequence_subset = subset_summary(eq_seq)

    # ---------- dispatch proof ----------
    proof = {"n_rows": len(raw_rows),
             "all_rows_dispatch_proof_ok": bool(raw_rows) and all(r.get("quant_dispatch_proof_ok") for r in raw_rows)}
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
        proof[arm] = {"n": len(gr),
                      "modes": sorted(set(str((r.get("quant_dispatch") or {}).get("mode")) for r in gr)),
                      "quant_refs": sorted(set(str((r.get("quant_dispatch") or {}).get("quant_ref")) for r in gr)),
                      "symbols": sorted(set(str((r.get("quant_dispatch") or {}).get("symbol")) for r in gr)),
                      "unique_runtime_identity_digest": len(set(r.get("runtime_identity_digest") for r in gr))}
    proof["n_response_dispatch_equal_worker"] = sum(
        1 for r in raw_rows if (r.get("quant_dispatch") or {}) and r.get("quant_dispatch"))
    proof["n_rows_with_proof_ok"] = sum(1 for r in raw_rows if r.get("quant_dispatch_proof_ok"))

    # ---------- cache state ----------
    cs = {"n_rows": len(raw_rows),
          "n_ar_cache_hit_inferred_true": sum(1 for r in raw_rows if r.get("ar_cache_hit_inferred") is True),
          "n_ar_cache_hit_inferred_false": sum(1 for r in raw_rows if r.get("ar_cache_hit_inferred") is False),
          "ar_capacity_distribution": dict(Counter(str(((r.get("cache_state") or {}).get("ar_session_acquired") or {}).get("capacity")) for r in raw_rows)),
          "step_paths": dict(Counter(str((r.get("cache_state") or {}).get("after_semantic_path")) for r in raw_rows)),
          "n_rows_nar_velocity_pool": sum(1 for r in raw_rows if (r.get("cache_state") or {}).get("nar_velocity_pool")),
          "n_rows_with_zero_mem_events": sum(1 for r in raw_rows if not (r.get("cache_state") or {}).get("n_mem_events"))}
    nv = [ (r.get("cache_state") or {}).get("nar_velocity_pool") or {} for r in raw_rows]
    cs["nar_velocity_pool_max_captures"] = max([int(x.get("captures") or 0) for x in nv]) if nv else None
    cs["nar_velocity_pool_max_evictions"] = max([int(x.get("evictions") or 0) for x in nv]) if nv else None
    cs["nar_velocity_pool_last"] = nv[-1] if nv else None
    sess_ok_all = [s for s in sessions if s.get("status") == "completed"]
    cs["n_sessions_completed"] = len(sess_ok_all)
    cs["n_sessions_with_cache_seq"] = sum(1 for s in sess_ok_all if s.get("cache_state_sequence"))
    cs["session_cache_sequences"] = [
        {"session_id": s.get("session_id"), "arm": s.get("arm"), "group": s.get("group"),
         "block": s.get("block"), "n_members": len(s.get("members_planned") or []),
         "warmup_capacity": ((s.get("warmup_cache_state") or {}).get("ar_session_acquired") or {}).get("capacity"),
         "sequence": [{"pair_id": x.get("pair_id"), "capacity": x.get("capacity"),
                       "hit_inferred": x.get("ar_cache_hit_inferred")}
                      for x in (s.get("cache_state_sequence") or [])]}
        for s in sess_ok_all]

    # ---------- wall accounting / failure ----------
    sess_ok = [s for s in sessions if s.get("status") == "completed"]
    sess_err = [s for s in sessions if s.get("status") == "error"]
    wall = {
        "n_sessions_completed": len(sess_ok),
        "n_session_errors": len(sess_err),
        "sum_session_wall_s": round(sum(float(s.get("wall_s") or 0) for s in sess_ok), 2),
        "sum_warmup_wall_s": round(sum(float(w.get("client_wall_s") or 0) for w in warmups if w.get("status") == "success"), 2),
        "n_warmups": len(warmups),
        "sum_success_client_wall_s": round(sum(r["client_wall_s"] for r in raw_rows), 2),
        "n_attempts": len(attempts),
        "n_failed_attempts": sum(1 for a in attempts if a.get("status") != "success"),
        "n_driver_invocations": sum(1 for i in invocations if i.get("event") != "end"),
        "driver_invocations": [{k: v for k, v in i.items() if k in (
            "invocation_id", "started_utc", "ended_utc", "chunks", "sessions_executed",
            "n_valid_members", "max_new_sessions")} for i in invocations if i.get("event") == "end"],
    }

    # ---------- memory ----------
    def stat(vals):
        vals = [float(v) for v in vals if v is not None]
        if not vals:
            return None
        return {"n": len(vals), "mean": round(float(np.mean(vals)), 2), "min": round(min(vals), 2),
                "median": round(float(np.median(vals)), 2), "max": round(max(vals), 2)}
    memsum = {}
    for g in GROUP_ORDER + ["overall"]:
        gr = raw_rows if g == "overall" else [r for r in raw_rows if r["group"] == g]
        d = {}
        for arm in PRIMARY_ARMS:
            ar = [r for r in gr if r["arm"] == arm]
            d[arm] = {
                "peak_memory_mb": stat([r.get("peak_memory_mb") for r in ar]),
                "windows_dedicated_peak_bytes": stat([r.get("windows_gpu_dedicated_peak_bytes") for r in ar]),
                "windows_shared_peak_bytes": stat([r.get("windows_gpu_shared_peak_bytes") for r in ar]),
                "windows_samples": stat([r.get("windows_gpu_samples") for r in ar]),
                "windows_covered_rows": sum(1 for r in ar if r.get("windows_gpu_samples")),
            }
        memsum[g] = d
    memsum["_notes"] = {"windows_gpu_dedicated_peak_bytes": "max of 1s WDDM dedicated usage inside request window; coarse",
                        "windows_gpu_shared_peak_bytes": "WDDM shared memory (system memory) - NOT dedicated VRAM",
                        "wsl_sysfs": "unavailable; null"}
    memsum["windows_adapter_name"] = mem[0][4] if mem else None
    memsum["windows_samples_total"] = len(mem)
    memsum["windows_sampler_coverage"] = {
        "rows_with_samples": sum(1 for r in raw_rows if (r.get("windows_gpu_samples") or 0) > 0),
        "rows_total": len(raw_rows)}

    ci_doc = {
        "schema": "yue2-v16-f07-performance-ci/1",
        "created_utc": now_utc(),
        "preregistration": "analysis/f07_v16/PREREGISTRATION_V16_F07.json",
        "preregistration_sha256": sha256_file(A / "PREREGISTRATION_V16_F07.json"),
        "slot_plan_sha256": sha256_file(A / "slot_plan.json"),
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
            "primary": "prompt-clustered: resample prompt clusters with replacement within group, carrying all their pairs; overall stratified by group",
            "sensitivity": "pair-level bootstrap within group; overall stratified; secondary only",
            "ci": "two-sided 95% percentile [2.5, 97.5]",
            "rng": "numpy.random.SeedSequence(160726).spawn(4*ngroups+2)",
        },
        "groups": groups,
        "by_endpoint_ratio_of_sums": by_endpoint,
        "token_equality": eq,
        "equal_token_count_subset": equal_tokens_subset,
        "equal_sequence_subset": equal_sequence_subset,
        "dispatch_proof": proof,
        "cache_state": cs,
        "wall_accounting": wall,
        "memory": memsum,
        "n_primary_rows": len(raw_rows),
        "n_complete_primary_pairs": len(complete),
    }
    ci_path = A / "V16_F07_CI.json"
    if public:
        # Private session timing, warmups and cache metadata cannot be reconstructed.
        recorded = jload(ci_path)
        keys = ("groups", "by_endpoint_ratio_of_sums", "token_equality", "equal_token_count_subset",
                "equal_sequence_subset", "dispatch_proof", "n_primary_rows", "n_complete_primary_pairs")
        if not proof["all_rows_dispatch_proof_ok"]:
            raise ValueError("F07 dispatch verification failed")
        def close(x, y):
            if isinstance(x, dict):
                return x.keys() == y.keys() and all(close(x[k], y[k]) for k in x)
            if isinstance(x, list):
                return len(x) == len(y) and all(close(a, b) for a, b in zip(x, y))
            if isinstance(x, float):
                return math.isclose(x, y, abs_tol=1e-10, rel_tol=1e-10)
            return x == y
        changed = [key for key in keys if not close(ci_doc[key], recorded[key])]
        if changed:
            raise ValueError(f"F07 CI mismatch in {changed}")
        print("Verified 152 dispatches, 76 pairs, primary and secondary bootstrap summaries")
        return
    ci_path.write_text(json.dumps(ci_doc, indent=1, ensure_ascii=False) + "\n")
    print("wrote", ci_path)
    for g in GROUP_ORDER + ["overall"]:
        d = groups.get(g, {})
        if d.get("speedup_ratio_of_sums") is not None:
            print(g, "n=%d ratio=%.4f pcCI=%s pairCI=%s red=%.4f saved=%.1f med=%.4f" % (
                d["n_pairs"], d["speedup_ratio_of_sums"],
                d["primary_prompt_clustered"]["ci95_ratio_of_sums"],
                d["sensitivity_pair_bootstrap"]["ci95_ratio_of_sums"],
                d["time_reduction"], d["saved_seconds"], d["paired_median_ratio"]))
    print("dispatch proof ok:", proof["all_rows_dispatch_proof_ok"], "n=", proof["n_rows"])
    print("wall:", wall["sum_success_client_wall_s"], "sessions wall", wall["sum_session_wall_s"])


if __name__ == "__main__":
    main()
