#!/usr/bin/env python3
"""Generate the independent B-only (execution-v1.2/int8-only) public views.

Only arm=B rows from the frozen 768-row roster enter this campaign.  A/R
historical rows remain untouched in Q and are never counted here.  Missing
values are rendered as PENDING, never zero.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
import time
from pathlib import Path

Q = Path(__file__).resolve().parents[1]
D_REL = os.environ.get("YUE2_CAMPAIGN_REL", "execution-v1.2/int8-only")
DEFAULT_D = Q / D_REL
IS_V12 = D_REL == "execution-v1.2/int8-only"
def campaign_id() -> str:
    return os.environ.get("YUE2_CAMPAIGN_ID", "MISSION YuE2 INT8 1.3 ROCm 10.1.0 Restored Production Candidate")
METRICS = ("PER", "SongBench", "MuQ-MuLan", "AllMusicCaps", "Q3O")
COLS = {"PER": "per", "SongBench": "songbench", "MuQ-MuLan": "mulan",
        "AllMusicCaps": "allmusiccaps", "Q3O": "q3o"}


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def read_jsonl(path: Path):
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def read_csv(path: Path):
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    tmp.replace(path)


def atomic_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    import io
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in fields})
    atomic_text(path, buf.getvalue())


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def num(v):
    if v in (None, "", "None", "PENDING"):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def fmt(v, digits=6):
    x = num(v)
    return "PENDING" if x is None else f"{x:.{digits}f}"


def pct(v, digits=6):
    x = num(v)
    return "PENDING" if x is None else f"{100.0 * x:.{digits}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Q)
    ap.add_argument("--out", type=Path, default=DEFAULT_D)
    ap.add_argument("--state-root", type=Path, default=None)
    args = ap.parse_args()
    q, d = args.root.resolve(), args.out.resolve()
    d.mkdir(parents=True, exist_ok=True)
    plan_all = read_csv(q / "protocol" / "wsb_slots.csv")
    plan_b = [r for r in plan_all if r.get("arm") == "B"]
    if len(plan_all) != 768 or len(plan_b) != 384:
        raise SystemExit(f"invalid roster: {len(plan_all)} total, {len(plan_b)} B")
    if [r["slot_id"] for r in plan_b] != [f"B_p{int(r['prompt_index']):03d}_c{int(r['candidate_index'])}" for r in plan_b]:
        raise SystemExit("B slot id format mismatch")
    for r in plan_b:
        i, j = int(r["prompt_index"]), int(r["candidate_index"])
        if int(r["seed"]) != (831001, 831019)[j] + i:
            raise SystemExit(f"seed mismatch {r['slot_id']}")
    # Frozen roster projection in original relative order.
    b_roster = d / "protocol" / "wsb_slots_B_384.csv"
    if not b_roster.is_file():
        atomic_csv(b_roster, plan_b, list(plan_all[0].keys()))
    roster_sha = sha_file(q / "protocol" / "wsb_slots.csv")
    b_roster_sha = sha_file(b_roster)
    atomic_text(d / "protocol" / "roster_projection.json", json.dumps({
        "schema": "yue2-qual-b-only-roster-projection/1",
        "source": "protocol/wsb_slots.csv",
        "source_rows": len(plan_all),
        "source_sha256": roster_sha,
        "projection": "projection/wsb_slots_B_384.csv",
        "projection_rows": len(plan_b),
        "projection_sha256": b_roster_sha,
        "selection": "arm == 'B' only, original relative order preserved",
        "arms_projected": ["B"],
    }, indent=2, sort_keys=True) + "\n")

    # Public generation projection (B only). v1.2 uses shared Q evidence;
    # v1.3 uses its own campaign evidence directory (state ledger fallback
    # before the first publication shard is materialized).
    gen_path = (q / "evidence" / "generation" / "runs.jsonl") if IS_V12 else (d / "evidence" / "generation" / "runs.jsonl")
    gen_all = read_jsonl(gen_path)
    if not gen_all and not IS_V12 and args.state_root:
        gen_all = read_jsonl(Path(args.state_root) / "wsb" / "ledger" / "completed.jsonl")
    gen_b_raw = [r for r in gen_all if r.get("arm") == "B"]
    gen_by_slot = {}
    for r in gen_b_raw:
        gen_by_slot[r.get("slot_id")] = r
    gen_b = [dict(gen_by_slot[r["slot_id"]]) for r in plan_b if r["slot_id"] in gen_by_slot]
    # Attach the stable formal B configuration fingerprint.  For local
    # candidates compute it from the immutable candidate config+weights; for
    # historical public-only rows retain the published fingerprint when present.
    def _ident(v):
        return hashlib.sha256(json.dumps(v, ensure_ascii=False, sort_keys=True,
                                         separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    fp_values = set()
    for rec in gen_b:
        sid = rec["slot_id"]
        cand_dir = (Path(args.state_root) / "wsb" / "candidates" / "B" / sid) if args.state_root else None
        fp = None
        if cand_dir and (cand_dir / "config.json").is_file() and (cand_dir / "result.json").is_file():
            cfg = read_json(cand_dir / "config.json", {}) or {}
            res = read_json(cand_dir / "result.json", {}) or {}
            cclean = {k: v for k, v in cfg.items()
                      if k not in {"server_identity_digest", "execution_environment"}}
            fp = _ident({"config": cclean, "weights": res.get("weights")})
        fp = fp or rec.get("canonical_config_fingerprint")
        if fp:
            rec["formal_config_fingerprint"] = fp
            if sid.startswith("B_p") and cand_dir is not None and cand_dir.is_dir():
                fp_values.add(fp)
    gen_by_slot = {r["slot_id"]: r for r in gen_b}
    atomic_text(d / "generation_runs_B.jsonl",
                "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in gen_b))
    atomic_text(d / "formal_config_fingerprints_B.json", json.dumps({
        "schema": "yue2-qual-b-only-config-fingerprints/1",
        "distinct_local_fingerprints": sorted(fp_values),
        "all_local_equal": len(fp_values) <= 1,
        "note": "stable fingerprint excludes server_identity_digest and execution_environment; PID/time never enter",
    }, indent=2, sort_keys=True) + "\n")
    # Local state counts (B only), if state root supplied.
    local_valid = []
    local_pending = []
    if args.state_root:
        croot = Path(args.state_root) / "wsb" / "candidates" / "B"
        for r in plan_b:
            cdir = croot / r["slot_id"]
            ok = (cdir / "result.json").is_file() and (cdir / "public_record.json").is_file()
            # a dir is valid only after audio metadata decode check
            if ok:
                rr = read_json(cdir / "result.json", {}) or {}
                aud = rr.get("audio") or {}
                ok = bool(aud.get("flac_sha256") and aud.get("frames", 0) > 0)
            (local_valid if ok else local_pending).append(r["slot_id"])

    # Public B scoring tables (campaign-local collector projection filtered to arm B).
    scoring_dir = (q / "evidence" / "scoring") if IS_V12 else (d / "evidence" / "scoring")
    mres_all = read_jsonl(scoring_dir / "metric_results.jsonl")
    mres = [r for r in mres_all if r.get("arm") == "B"]
    asr_all = read_jsonl(scoring_dir / "asr_repeats.jsonl")
    asr = [r for r in asr_all if r.get("arm") == "B"]
    cand_all = read_csv(scoring_dir / "candidate_scores.csv")
    cand_raw = [r for r in cand_all if r.get("arm") == "B"]
    cand_by_slot = {r.get("slot_id"): r for r in cand_raw}
    # Also accept local candidate score rows from a fresh local collector if Q
    # evidence is mid-update: state-independent public Q is canonical, so only
    # fall back to rows keyed by B slots.
    mres_projected = []
    for r in mres:
        rr = dict(r)
        if rr.get("metric") == "PER":
            rr.setdefault("asr_backend", rr.get("backend") or "transformers-rocm-fallback")
        mres_projected.append(rr)
    mres = mres_projected
    atomic_text(d / "metric_results_B.jsonl",
                "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in mres))
    asr_projected = []
    for r in asr:
        rr = dict(r)
        rr.setdefault("asr_backend", rr.get("backend") or "transformers-rocm-fallback")
        asr_projected.append(rr)
    atomic_text(d / "asr_repeats_B.jsonl",
                "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in asr_projected))
    atomic_csv(d / "candidate_scores_B_raw.csv", sorted(cand_raw, key=lambda x: int(x.get("prompt_index", 0))),
               list(cand_raw[0].keys()) if cand_raw else
               ["arm", "prompt_index", "candidate_index", "seed", "slot_id", "audio_sha256"])

    # Complete candidate table over all 384 expected B slots (PENDING where absent).
    candidate_fields = ["arm", "prompt_index", "candidate_index", "seed", "slot_id",
                        "audio_sha256", "audio_seconds", "asr_best_repeat", "asr_edits",
                        "asr_ref_phonemes", "asr_hyp_phonemes", "per", "songbench",
                        "mulan", "allmusiccaps", "q3o", "selected", "selection_id",
                        "evaluator_id", "config_id", "status", "missing_reason", "language",
                        "campaign_id", "runtime_fingerprint"]
    targets = {int(x["prompt_index"]): x["lang"] for x in read_json(q / "protocol" / "targets_languages.json", [])}
    candidate_rows = []
    valid_metric_keys = set()
    for r in mres:
        if r.get("status") == "complete" and num(r.get("value")) is not None:
            valid_metric_keys.add((int(r.get("prompt_index", -1)), int(r.get("candidate_index", -1)), r.get("metric")))
    for p in plan_b:
        sid = p["slot_id"]
        i, j = int(p["prompt_index"]), int(p["candidate_index"])
        src = cand_by_slot.get(sid)
        row = {k: "" for k in candidate_fields}
        row.update({"arm": "B", "prompt_index": i, "candidate_index": j,
                    "seed": int(p["seed"]), "slot_id": sid, "language": targets.get(i, ""),
                    "campaign_id": campaign_id(),
                    "runtime_fingerprint": (gen_by_slot.get(sid) or {}).get("runtime_fingerprint", "")})
        if src is None:
            row.update({"per": "PENDING", "songbench": "PENDING", "mulan": "PENDING",
                        "allmusiccaps": "PENDING", "q3o": "PENDING",
                        "status": "PENDING_SCORING" if sid in gen_by_slot else "PENDING_GENERATION",
                        "missing_reason": "scoring_missing" if sid in gen_by_slot else "generation_missing"})
        else:
            for k in ("audio_sha256", "audio_seconds", "asr_best_repeat", "asr_edits",
                      "asr_ref_phonemes", "asr_hyp_phonemes", "selection_id", "evaluator_id",
                      "config_id", "status", "missing_reason"):
                row[k] = src.get(k, "")
            row["selected"] = "False"
            for m, col in COLS.items():
                raw = src.get(col)
                row[col] = (str(raw) if raw not in (None, "", "None") and (i, j, m) in valid_metric_keys
                            else "PENDING")
        candidate_rows.append(row)
    # Independent B-only best-of-2 selection from candidate numeric rows.
    by_prompt = {}
    for r in candidate_rows:
        by_prompt.setdefault(int(r["prompt_index"]), {})[int(r["candidate_index"])] = r
    selected_rows = []
    for i in sorted(by_prompt):
        opts = by_prompt[i]
        if set(opts) != {0, 1}:
            continue
        def key(c):
            return (num(c["per"]), int(c["asr_edits"]), abs(int(c["asr_hyp_phonemes"]) - int(c["asr_ref_phonemes"])), int(c["candidate_index"]))
        if any(num(opts[j]["per"]) is None for j in (0, 1)):
            continue
        if any(opts[j].get("audio_sha256") in ("", None) for j in (0, 1)):
            continue
        win = min((opts[0], opts[1]), key=key)
        # ensure stored fields agree with PER numerator/denominator
        row = {k: win.get(k) for k in ("arm", "prompt_index", "candidate_index", "seed", "slot_id",
                                       "audio_sha256", "per", "songbench", "mulan", "allmusiccaps",
                                       "q3o", "evaluator_id", "config_id", "language",
                                       "campaign_id", "runtime_fingerprint")}
        row["winner_candidate_index"] = row["candidate_index"]
        row["selected_metric_values_present"] = sum(1 for m in METRICS if num(row[COLS[m]]) is not None)
        selected_rows.append(row)
    sel_fields = ["arm", "prompt_index", "candidate_index", "winner_candidate_index", "seed",
                  "slot_id", "audio_sha256", "language", "per", "songbench", "mulan",
                  "allmusiccaps", "q3o", "selected_metric_values_present", "evaluator_id", "config_id",
                  "campaign_id", "runtime_fingerprint"]
    atomic_csv(d / "candidate_scores_B.csv", candidate_rows, candidate_fields)
    atomic_csv(d / "selected_192_B.csv", selected_rows, sel_fields)

    # Coverage counts.
    metric_counts = {m: sum(1 for k in valid_metric_keys if k[2] == m) for m in METRICS}
    selected_metric_counts = {m: sum(1 for r in selected_rows if num(r[COLS[m]]) is not None) for m in METRICS}
    selected_complete_five = sum(1 for r in selected_rows if all(num(r[COLS[m]]) is not None for m in METRICS))
    local_set = set(local_valid)
    metric_jobs_pending = 0
    if args.state_root:
        local_keys = set()
        for sid in local_set:
            m = re.match(r"B_p(\d+)_c(\d+)$", sid)
            if m:
                local_keys.add((int(m.group(1)), int(m.group(2))))
        metric_jobs_pending = sum(1 for i, j in local_keys for m in METRICS
                                  if (i, j, m) not in valid_metric_keys)
    # ASR backend split.
    asr_backends = {}
    for r in asr_projected:
        b = r["asr_backend"]
        asr_backends[b] = asr_backends.get(b, 0) + 1
    # Numerics/acceleration/remote gates are data-driven, never assumed.
    cur_num = d / "evidence" / "current" / "activation_numerics_current.json"
    cur_rep = d / "evidence" / "current" / "forced_replay_R_B_current_meta.json"
    if IS_V12:
        num_path = cur_num if cur_num.is_file() else q / "evidence" / "performance" / "activation_numerics.json"
        replay_path = cur_rep if cur_rep.is_file() else q / "evidence" / "performance" / "forced_replay_R_B.json"
    else:
        num_path = cur_num if cur_num.is_file() else d / "evidence" / "performance" / "activation_numerics.json"
        replay_path = cur_rep if cur_rep.is_file() else d / "evidence" / "performance" / "forced_replay_R_B.json"
    num_ok = False
    num_note = "PENDING"
    if num_path.is_file():
        a = read_json(num_path, {}) or {}
        tc = a.get("tolerance_check") or {}
        num_ok = bool(tc.get("dequant_rel_l2_ok") and tc.get("gemv_exact_ok"))
        num_note = ("dequant_rel_l2_max=" + str((a.get("real_activation_summary") or {}).get("dequant_relative_l2_max"))
                    + "; tolerance_check=" + json.dumps(tc, sort_keys=True))
    replay_ok = None
    if replay_path.is_file():
        rr = read_json(replay_path, {}) or {}
        t1 = rr.get("top1_match_rate")
        if t1 is None:
            t1 = (rr.get("current_container") or {}).get("top1_match_rate")
        rl2 = rr.get("relative_l2_max")
        replay_ok = isinstance(t1, (int, float)) and t1 >= 0.99 and isinstance(rl2, (int, float)) and rl2 <= 0.01
        num_note += f"; forced_replay_R_B_top1={t1}; relative_l2_max={rl2}; target top1>=0.99,l2<=0.01"
        if cur_rep.is_file() and rr.get("historical_full_1154_step"):
            hist = rr["historical_full_1154_step"]
            if not hist.get("thresholds_pass", False):
                replay_ok = False
                num_note += f"; historical_full_1154={hist}"
    remote_b = read_json(d / "REMOTE_VERIFICATION_B.json", {}) or {}
    remote_ok = bool(remote_b.get("passed") and remote_b.get("expected_B_slots") == 384
                     and remote_b.get("formal_valid_B_slots") == 384)
    accel_manifest = read_json(d / "runtime_manifest.json", {}) or {}
    accel_ok = bool(accel_manifest.get("blog_b_identity_frozen")
                    and accel_manifest.get("current_container_evidence"))
    native_ok = "native_vllm" in asr_backends or "vllm-rocm-0.19.1" in asr_backends
    gen_public_n = len(gen_b)
    gen_local_n = len(local_valid) if args.state_root else None
    gen_full = gen_public_n == 384 and (gen_local_n == 384 if gen_local_n is not None else True)
    asr_full = len(asr) == 1536
    ext_full = all(metric_counts[m] == 384 for m in METRICS) and sum(metric_counts.values()) == 1920
    std_full = (len(selected_rows) == 192 and selected_complete_five == 192
                and sum(selected_metric_counts.values()) == 960)
    gates = {
        "GEN_FULL": "PASS" if gen_full else ("PARTIAL" if gen_public_n else "BLOCKED"),
        "ASR_FULL": "PASS" if asr_full else ("PARTIAL" if asr else "BLOCKED"),
        "EXTENDED_EVAL": "PASS" if ext_full else ("PARTIAL" if sum(metric_counts.values()) else "BLOCKED"),
        "STANDARD_EVAL": "PASS" if std_full else ("PARTIAL" if selected_rows else "BLOCKED"),
        "NUMERICS": "PASS" if (num_ok and replay_ok) else "FAIL",
        "ACCELERATION_AUDIT": "PASS" if accel_ok else "PENDING",
        "NATIVE_PER": "PASS" if native_ok else "FAIL",
        "REMOTE_VERIFIED": "PASS" if remote_ok else "PENDING",
        "BLOG_READY": "BLOCKED",
    }
    gates["BLOG_READY"] = "PASS" if all(gates[k] == "PASS" for k in
                                       ("GEN_FULL", "ASR_FULL", "EXTENDED_EVAL", "STANDARD_EVAL",
                                        "NUMERICS", "ACCELERATION_AUDIT", "NATIVE_PER", "REMOTE_VERIFIED")) else "BLOCKED"
    # Language and per-metric aggregates.
    def agg(rows, key_col="slot_id"):
        all_n = len(rows)
        rows = [r for r in rows if any(num(r.get(col)) is not None for col in COLS.values())]
        out = {"n": len(rows), "n_expected": all_n}
        cmap = {r["slot_id"]: r for r in candidate_rows}
        for m in METRICS:
            if m == "PER":
                vals = [r for r in rows if num(r["per"]) is not None]
                if "asr_edits" in (rows[0] if rows else {}):
                    vals2 = [r for r in vals if num(r.get("asr_edits")) is not None
                             and num(r.get("asr_ref_phonemes")) is not None]
                else:
                    # selected rows don't carry numerator columns; use candidate rows
                    vals2 = [cmap[r["slot_id"]] for r in vals if r["slot_id"] in cmap
                             and num(cmap[r["slot_id"]].get("asr_edits")) is not None]
                ed = sum(int(r["asr_edits"]) for r in vals2)
                den = sum(int(r["asr_ref_phonemes"]) for r in vals2)
                out["PER_micro_pct"] = round(100.0 * ed / den, 6) if den else None
                out["PER_n"] = len(vals); out["PER_edits"] = ed; out["PER_ref_phonemes"] = den
            else:
                vals = [num(r[COLS[m]]) for r in rows if num(r[COLS[m]]) is not None]
                out[f"{m}_mean"] = sum(vals) / len(vals) if vals else None
                out[f"{m}_n"] = len(vals)
        return out
    summary = {
        "schema": "yue2-qual-b-only-summary/1",
        "updated_utc": utcnow(),
        "campaign": D_REL, "campaign_id": campaign_id(),
        "arms": ["B"],
        "roster": {"source_rows": 768, "B_rows": 384, "source_sha256": roster_sha,
                   "B_projection_sha256": b_roster_sha,
                   "prompt_language_counts": {"zh": sum(1 for v in targets.values() if v == "zh"),
                                              "en": sum(1 for v in targets.values() if v == "en")}},
        "generation": {"public_unique_B": gen_public_n,
                       "local_valid_B": gen_local_n if gen_local_n is not None else "UNKNOWN_FROM_PUBLIC_ONLY",
                       "planned_B": 384, "new_A_jobs": 0},
        "asr": {"repeats_total": len(asr), "planned": 1536, "backends": asr_backends,
                "native_vllm_qualified": native_ok,
                "primary_table_backend": "transformers-rocm-fallback" if not native_ok else "native_vllm_rocm_0.19.1"},
        "metrics": {"candidate_counts": metric_counts, "candidate_total": sum(metric_counts.values()),
                    "planned_candidate_total": 1920, "selected_counts": selected_metric_counts,
                    "selected_total": sum(selected_metric_counts.values()), "planned_selected_total": 960,
                    "selected_rows": len(selected_rows), "selected_complete_five": selected_complete_five},
        "pending_metric_jobs_local": metric_jobs_pending,
        "aggregates": {
            "all_384": agg(candidate_rows),
            "selected_192": agg(selected_rows),
            "lang_zh_candidates": agg([r for r in candidate_rows if r["language"] == "zh"]),
            "lang_en_candidates": agg([r for r in candidate_rows if r["language"] == "en"]),
            "lang_zh_selected": agg([r for r in selected_rows if r["language"] == "zh"]),
            "lang_en_selected": agg([r for r in selected_rows if r["language"] == "en"]),
        },
        "gates": gates,
        "numerics_note": num_note,
        "latest_verified_commit": remote_b.get("data_commit"),
        "latest_verified_receipt_sha256": remote_b.get("receipt_sha256"),
        "blockers": [],
    }
    # blockers (never write completed claims from partial coverage)
    if not gen_full:
        bl = [f"B generation {gen_public_n}/384 public, local {gen_local_n if gen_local_n is not None else 'n/a'}; "
              "remaining slots PENDING."]
    else:
        bl = []
    if not asr_full:
        bl.append(f"B ASR repeats {len(asr)}/1536 ({asr_backends}); native vLLM qualified={native_ok}.")
    if not native_ok:
        bl.append("Native ROCm vLLM PER not qualified; primary ASR table is explicitly labeled transformers-rocm-fallback and is never claimed as native vLLM.")
    if not ext_full:
        bl.append(f"B candidate metric values {sum(metric_counts.values())}/1920: " +
                  ", ".join(f"{m}={metric_counts[m]}/384" for m in METRICS))
    if not std_full:
        bl.append(f"B selected rows {len(selected_rows)}/192, five-metric complete {selected_complete_five}/192, "
                  f"selected values {sum(selected_metric_counts.values())}/960.")
    if not num_ok or replay_ok is False:
        bl.append("Numerical lossless thresholds not met; do not claim lossless INT8/fused quant. " + num_note)
    if not accel_ok:
        bl.append("ACCELERATION_AUDIT/runtime_manifest current-container evidence incomplete.")
    if not remote_ok:
        bl.append("B-only public readback verification receipt pending.")
    summary["blockers"] = bl
    atomic_text(d / "SUMMARY_B.json", json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    # STATUS.json for D
    status = {
        "schema": "yue2-qual-b-only-status/1", "updated_utc": utcnow(),
        "campaign": D_REL, "campaign_id": campaign_id(), "arms": ["B"],
        "coverage": {
            "generation_public_unique_B": gen_public_n, "generation_local_valid_B": gen_local_n,
            "generation_planned_B": 384, "new_A_jobs": 0,
            "asr_repeats_B": len(asr), "asr_planned": 1536, "asr_by_backend": asr_backends,
            "candidate_metric_values_B": sum(metric_counts.values()), "candidate_metric_values_planned": 1920,
            "selected_B_rows": len(selected_rows), "selected_planned": 192,
            "selected_metric_values_B": sum(selected_metric_counts.values()), "selected_metric_values_planned": 960,
            "selected_complete_five_B": selected_complete_five,
            "metric_counts": metric_counts, "selected_metric_counts": selected_metric_counts,
        },
        "gates": gates,
        "native_per_qualified": native_ok,
        "numeric_lossless_thresholds_met": bool(num_ok and replay_ok),
        "acceleration_audit_complete": accel_ok,
        "blog_claims_approved": False,
        "latest_verified_commit": remote_b.get("data_commit"),
        "latest_verified_receipt_sha256": remote_b.get("receipt_sha256"),
        "blockers": bl,
    }
    atomic_text(d / "STATUS.json", json.dumps(status, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    # SCOREBOARD.md/csv
    a = summary["aggregates"]
    def rowtxt(name, x, selected=False):
        return (f"| {name} | {x['n']} | {fmt(x.get('PER_micro_pct'), 6)} | "
                f"{fmt(x.get('SongBench_mean'), 6)} | {fmt(x.get('MuQ-MuLan_mean'), 6)} | "
                f"{fmt(x.get('AllMusicCaps_mean'), 6)} | {fmt(x.get('Q3O_mean'), 6)} |")
    md = [
        f"# YuE2 INT8 B-only Scoreboard ({D_REL})", "",
        f"Updated: `{status['updated_utc']}`. **Only arm B**; A/R are historical and excluded. "
        "Missing values are `PENDING`, never zero.", "",
        "## Gates", "",
        "| Gate | Status |", "|---|---|",
    ] + [f"| {k} | {v} |" for k, v in gates.items()] + [
        "", "## Coverage (formal B denominators)", "",
        f"- Generation: public unique B {gen_public_n}/384; local valid B "
        f"{gen_local_n if gen_local_n is not None else 'PUBLIC-ONLY'}/384; new A jobs 0.",
        f"- ASR repeats: {len(asr)}/1536; backends `{asr_backends}`; native vLLM qualified: **{native_ok}**.",
        f"- Candidate metric values: {sum(metric_counts.values())}/1920 — " +
        ", ".join(f"{m} {metric_counts[m]}/384" for m in METRICS) + ".",
        f"- Selected: {len(selected_rows)}/192 rows; five-metric complete {selected_complete_five}/192; "
        f"selected values {sum(selected_metric_counts.values())}/960.", "",
        "## Scores (B only, provisional until denominators close)", "",
        "| Slice | n | PER micro % ↓ | SongBench ↑ | MuQ-MuLan ↑ | AllMusicCaps ↑ | Q3O ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|",
        rowtxt("Selected 192 (complete rows only)", a["selected_192"]),
        rowtxt("All 384 candidates", a["all_384"]),
        rowtxt("Chinese prompts (candidates)", a["lang_zh_candidates"]),
        rowtxt("English prompts (candidates)", a["lang_en_candidates"]),
        rowtxt("Chinese prompts (selected)", a["lang_zh_selected"]),
        rowtxt("English prompts (selected)", a["lang_en_selected"]),
        "", "## Per-metric coverage", "",
        "| Metric | Candidates n/384 | Selected n/192 |", "|---|---:|---:|",
    ] + [f"| {m} | {metric_counts[m]}/384 | {selected_metric_counts[m]}/192 |" for m in METRICS] + [
        "", "## Blockers / explicit claims status", "",
    ] + ([f"- {x}" for x in bl] if bl else ["- No coverage blockers."]) + [
        "- Claims: see `BLOG_CLAIMS.md`; numerical losslessness is **not** claimed unless thresholds pass.",
        "- Recompute from public files only: `python3 analysis/recompute_public_B.py --root <D> --mode PARTIAL|FINAL`.",
        "- Acceptance: `python3 scripts/validate_public_B.py --root <D> --mode PARTIAL|FINAL`.", "",
    ]
    atomic_text(d / "SCOREBOARD.md", "\n".join(md))
    sfields = ["slice", "n", "per_micro_pct", "per_edits", "per_ref_phonemes", "PER_n",
               "SongBench_mean", "SongBench_n", "MuQ-MuLan_mean", "MuQ-MuLan_n",
               "AllMusicCaps_mean", "AllMusicCaps_n", "Q3O_mean", "Q3O_n"]
    srows = []
    for name, x in [("selected_192", a["selected_192"]), ("all_384", a["all_384"]),
                    ("zh_candidates", a["lang_zh_candidates"]), ("en_candidates", a["lang_en_candidates"]),
                    ("zh_selected", a["lang_zh_selected"]), ("en_selected", a["lang_en_selected"])]:
        rr = {"slice": name}
        for k in sfields[1:]:
            v = x.get(k)
            rr[k] = "PENDING" if v is None else v
        srows.append(rr)
    atomic_csv(d / "SCOREBOARD.csv", srows, sfields)
    # LIVE_PROGRESS.md for D (reads supervisor runtime if present)
    rt = {}
    if args.state_root:
        rt = read_json(Path(args.state_root) / "runtime" / "supervisor_state.json", {}) or {}
    lp = [
        f"# YuE2 INT8 1.3 — LIVE PROGRESS (B-only, {D_REL})", "",
        f"- Updated UTC: `{status['updated_utc']}`",
        f"- Supervisor: pid={rt.get('pid')} phase=`{rt.get('phase')}` status=`{rt.get('status')}` heartbeat=`{rt.get('heartbeat_utc')}`",
        f"- Task: {rt.get('current_task', 'see supervisor / RECOVERY_LOG')}",
        f"- Arm: **B only** (A/R jobs: 0)",
        f"- Generation B: local valid {gen_local_n if gen_local_n is not None else 'n/a'}/384; public unique {gen_public_n}/384",
        f"- ASR B: {len(asr)}/1536 (backends {asr_backends}; native_vllm={native_ok})",
        f"- Candidate metric values B: {sum(metric_counts.values())}/1920 ("
        + ", ".join(f"{m} {metric_counts[m]}/384" for m in METRICS) + ")",
        f"- Five-metric complete B candidates: {summary['metrics']['selected_complete_five'] if False else ''}"
        f"local pending metric jobs={metric_jobs_pending}",
        f"- Selected B: {len(selected_rows)}/192; five-metric complete {selected_complete_five}/192; "
        f"selected values {sum(selected_metric_counts.values())}/960",
        f"- Gates: `{json.dumps(gates, sort_keys=True)}`",
        f"- Latest verified data commit: `{status['latest_verified_commit']}`",
        "", "## Blockers", "",
    ] + ([f"- {x}" for x in bl] if bl else ["- None for coverage."]) + [""]
    atomic_text(d / "LIVE_PROGRESS.md", "\n".join(lp))
    print(json.dumps({"out": str(d), "generation_public_B": gen_public_n,
                      "generation_local_B": gen_local_n, "asr_B": len(asr),
                      "candidate_metric_values_B": sum(metric_counts.values()),
                      "selected_B": len(selected_rows), "gates": gates,
                      "pending_metric_jobs_local": metric_jobs_pending}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
