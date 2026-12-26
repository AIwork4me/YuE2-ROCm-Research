#!/usr/bin/env python3
"""Project frozen evaluator outputs into public Q scoring tables.

Sanitizes PER receipts (no transcript/phoneme text), computes deterministic
per-arm best-of-2 selection and writes candidate-level + selected tables.
Partial coverage stays provisional; missing values are empty, never zero.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

Q = Path(__file__).resolve().parents[1]


def campaign_id_default() -> str:
    return os.environ.get("YUE2_CAMPAIGN_ID", "MISSION YuE2 INT8 1.3 ROCm 10.1.0 Restored Production Candidate")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def obj_id(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def load_jsonl(path: Path):
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


SHA_RE = __import__("re").compile(r"^[0-9a-f]{64}$")


def require_sha(value, label: str) -> str:
    if not isinstance(value, str) or not SHA_RE.fullmatch(value):
        raise SystemExit(f"{label}: invalid sha256 {value!r}")
    return value


def finite_number(value, label: str):
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise SystemExit(f"{label}: non-numeric value {value!r}")
    if not math.isfinite(v):
        raise SystemExit(f"{label}: non-finite value {value!r}")
    return v


def write_text_atomic(path: Path, text: str) -> None:
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    with tmp.open("rb") as fh:
        os.fsync(fh.fileno())
    tmp.replace(path)


def sanitize_per(value: dict, base: dict, arm: str, out_repeats: list) -> dict:
    repeats = value.get("asr_repeats", [])
    clean_repeats = []
    ref = value.get("reference_phonemes")
    for r in repeats:
        raw_chunks = r.get("raw_chunks") or []
        truncated = bool(r.get("truncated")) or any(c.get("finish_reason") == "length" for c in raw_chunks)
        generated_tokens = sum(int(c.get("generated_tokens", 0)) for c in raw_chunks)
        finish_reasons = sorted({str(c.get("finish_reason")) for c in raw_chunks})
        valid_tokens = sum(int(c.get("generated_tokens", 0)) for c in raw_chunks
                           if c.get("finish_reason") != "length")
        hyp = len(r.get("phonemes") or [])
        rec = {
            "schema": "yue2-qual-asr-repeat/1",
            "arm": arm, "prompt_index": base["prompt_index"],
            "candidate_index": base["candidate_index"], "seed": base["seed"],
            "slot_id": base["slot_id"], "audio_sha256": base["audio_flac_sha256"],
            "prepared_mp3_sha256": base["prepared_mp3_sha256"],
            "evaluator_id": base["evaluator_id"],
            "evaluator_identity": base["evaluator_id"],
            "campaign_id": base.get("campaign_id", campaign_id_default()),
            "runtime_fingerprint": base.get("runtime_fingerprint"),
            "asr_backend": base.get("asr_backend") or os.environ.get("YUE2_ASR_BACKEND", "transformers-rocm-fallback"),
            "repeat_index": int(r.get("repeat", 0)),
            "status": "complete" if value.get("status") == "complete" else value.get("status"),
            "finish_reason": "+".join(finish_reasons) if finish_reasons else None,
            "eos": (not truncated) and all(x != "length" for x in finish_reasons),
            "truncated": truncated,
            "generated_tokens": generated_tokens,
            "valid_tokens": valid_tokens,
            "chunks": len(raw_chunks),
            "edits": int(r.get("edits", 0)),
            "reference_phonemes": int(ref) if ref is not None else None,
            "hyp_phonemes": hyp,
            "per": float(r.get("per")) if r.get("per") is not None else None,
            "empty": hyp == 0,
            "language": r.get("language"),
            "error_class": None,
        }
        out_repeats.append(rec)
        clean_repeats.append({
            "repeat_index": rec["repeat_index"], "edits": rec["edits"],
            "per": rec["per"], "hyp_phonemes": hyp, "eos": rec["eos"],
            "truncated": truncated, "generated_tokens": generated_tokens,
        })
    best = None
    if value.get("status") == "complete" and clean_repeats and ref:
        best = min(clean_repeats, key=lambda x: (x["per"], x["edits"],
                                                 abs(x["hyp_phonemes"] - int(ref)), x["repeat_index"]))
    return {
        "status": value.get("status", "missing"),
        "per": value.get("per"), "edits": value.get("edits"),
        "reference_phonemes": ref,
        "best_repeat": best["repeat_index"] if best else None,
        "best_edits": best["edits"] if best else None,
        "best_hyp_phonemes": best["hyp_phonemes"] if best else None,
        "first_pass_per": value.get("first_pass_per"),
        "first_pass_edits": value.get("first_pass_edits"),
        "selected_asr_truncated": value.get("selected_asr_truncated"),
        "truncated": value.get("truncated"),
        "asr_all_terminated": value.get("asr_all_terminated"),
        "repeats": clean_repeats,
        "n_repeats": len(clean_repeats),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-root", type=Path, required=True)
    ap.add_argument("--scores-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, default=Q / "evidence" / "scoring")
    ap.add_argument("--evaluator-id", default="wsb_metrics-2026.09.09.2-rocm-patched")
    ap.add_argument("--config-id", default="qualification-v1.1")
    ap.add_argument("--run-failures", type=Path, default=None)
    ap.add_argument("--merge-existing", action="store_true",
                    help="retain existing public rows for candidates not present in the local state (historical reuse)")
    args = ap.parse_args()
    out = args.out_root
    out.mkdir(parents=True, exist_ok=True)
    # frozen plan is the sole authority for slot_id zero-padding and seed binding.
    plan_rows = list(csv.DictReader((Q / "protocol" / "wsb_slots.csv").open()))
    plan = {}
    for p in plan_rows:
        key = (p["arm"], int(p["prompt_index"]), int(p["candidate_index"]))
        if key in plan:
            raise SystemExit(f"duplicate plan key {key}")
        plan[key] = p
    if len(plan) != 768:
        raise SystemExit(f"plan roster invalid: {len(plan)}")
    # load generation candidate metadata from public records + local results
    gen_records = load_jsonl(args.state_root / "ledger" / "completed.jsonl")
    gen_by_slot = {}
    for r in gen_records:
        if r.get("arm") not in ("A", "B"):
            raise SystemExit(f"invalid generation arm {r.get('arm')!r}")
        key = f"{r['arm']}:{r['slot_id']}"
        if key in gen_by_slot:
            raise SystemExit(f"duplicate generation record {key}")
        gen_by_slot[key] = r
    rows_by_arm = {}
    asr_repeats = []
    metric_results = []
    candidate_rows = {}
    failures = []
    for arm in ("A", "B"):
        score_dir = args.scores_root / arm
        per_song = score_dir / "per_song.jsonl"
        rows = load_jsonl(per_song)
        rows_by_arm[arm] = rows
        # optional pre-processing manifest binds the prepared evaluator audio hash
        manifest_by_id = {}
        manifest_path = score_dir / "audio_manifest.jsonl"
        for m in load_jsonl(manifest_path):
            mid = (int(m.get("prompt_index", -1)), int(m.get("candidate_index", -1)))
            if mid in manifest_by_id:
                raise SystemExit(f"duplicate audio manifest row {arm}:{mid}")
            manifest_by_id[mid] = m
        seen_rows = set()
        for row in rows:
            i = int(row["prompt_index"]); j = int(row["candidate_index"])
            seed = int(row["seed"])
            rkey = (arm, i, j)
            if rkey in seen_rows:
                raise SystemExit(f"duplicate scoring row {rkey}")
            seen_rows.add(rkey)
            p = plan.get(rkey)
            if p is None:
                raise SystemExit(f"unknown plan row {rkey}")
            slot_id = p["slot_id"]
            if slot_id != f"{arm}_p{i:03d}_c{j}":
                raise SystemExit(f"plan slot_id format mismatch {slot_id!r} for {rkey}")
            if seed != int(p["seed"]):
                raise SystemExit(f"seed mismatch {rkey}: got {seed}, plan {p['seed']}")
            gen = gen_by_slot.get(f"{arm}:{slot_id}", {})
            if not gen:
                raise SystemExit(f"missing generation record for {arm} prompt={i:03d} candidate={j}")
            if int(gen.get("seed", -1)) != seed or int(gen.get("prompt_index", -1)) != i \
                    or int(gen.get("candidate_index", -1)) != j:
                raise SystemExit(f"generation identity mismatch {rkey}")
            flac_sha = require_sha(gen.get("flac_pcm24_sha256"), f"generation flac {rkey}")
            if (gen.get("audio") or {}).get("flac_sha256") != flac_sha:
                raise SystemExit(f"generation FLAC hash cross-check mismatch {rkey}")
            prepared_sha = require_sha(row.get("audio_sha256"), f"prepared audio {rkey}")
            if manifest_by_id:
                m = manifest_by_id.get((i, j))
                if m is None:
                    raise SystemExit(f"missing audio manifest binding {rkey}")
                if int(m.get("seed", -1)) != seed:
                    raise SystemExit(f"audio manifest seed mismatch {rkey}")
                if m.get("audio_sha256") != prepared_sha:
                    raise SystemExit(f"prepared audio hash mismatch {rkey}")
            base = {
                "arm": arm, "prompt_index": i, "candidate_index": j, "seed": seed,
                "slot_id": slot_id,
                "audio_flac_sha256": flac_sha,
                "prepared_mp3_sha256": prepared_sha,
                "evaluator_id": args.evaluator_id,
                "evaluator_identity": args.evaluator_id,
                "campaign_id": gen.get("campaign_id") or campaign_id_default(),
                "runtime_fingerprint": gen.get("runtime_fingerprint"),
                "asr_backend": os.environ.get("YUE2_ASR_BACKEND", "transformers-rocm-fallback"),
            }
            metrics = row.get("metrics", {})
            metric_vals = {}
            per_clean = None
            if "per" in metrics:
                per_clean = sanitize_per(metrics["per"], base, arm, asr_repeats)
                per_clean["per"] = finite_number(per_clean["per"], f"PER {rkey}")
                if per_clean["status"] != "complete" or per_clean["per"] is None:
                    failures.append({"arm": arm, "prompt_index": i, "candidate_index": j,
                                     "slot_id": slot_id, "metric": "PER",
                                     "status": per_clean["status"], "reason": "per_incomplete"})
                metric_vals["PER"] = per_clean["per"] if per_clean["status"] == "complete" else None
                metric_results.append({
                    "schema": "yue2-qual-metric-result/1", "arm": arm,
                    "prompt_index": i, "candidate_index": j, "slot_id": slot_id,
                    "seed": seed, "audio_sha256": base["audio_flac_sha256"],
                    "prepared_mp3_sha256": base["prepared_mp3_sha256"],
                    "metric": "PER", "value": metric_vals["PER"],
                    "value_percent": (100.0 * per_clean["per"]) if metric_vals["PER"] is not None else None,
                    "asr_backend": base["asr_backend"],
                    "unit": "fraction", "numerator": per_clean["edits"],
                    "denominator": per_clean["reference_phonemes"],
                    "sub_scores": {"best_repeat": per_clean["best_repeat"],
                                   "first_pass_per": per_clean["first_pass_per"],
                                   "repeats": per_clean["repeats"]},
                    "status": per_clean["status"], "evaluator_id": args.evaluator_id,
                    "config_id": args.config_id,
                    "content_identity": obj_id({"audio": base["audio_flac_sha256"],
                                                "metric": "PER", "cfg": args.config_id}),
                })
            sb_val = None
            if "songbench" in metrics:
                v = metrics["songbench"]
                sub = v.get("songbench_raw") or {}
                if sub and "Global Avg" not in sub:
                    sub = dict(sub)
                    sub["Global Avg"] = sum(x for x in v.get("songbench_raw", {}).values()
                                            if isinstance(x, (int, float))) / 7 if v.get("songbench_raw") else None
                sb_val = (v.get("scores") or {}).get("Global Avg")
                if sb_val is None and sub:
                    vals = [sub.get(k) for k in ("Melody", "Arrangement", "Musicality",
                                                 "Vocal", "Instrumental", "Mixing", "Structure")]
                    sb_val = sum(vals) / 7 if all(isinstance(x, (int, float)) for x in vals) else None
                sb_val = finite_number(sb_val, f"SongBench {rkey}")
                if v.get("status") != "complete" or sb_val is None:
                    failures.append({"arm": arm, "prompt_index": i, "candidate_index": j,
                                     "slot_id": slot_id, "metric": "SongBench",
                                     "status": v.get("status"), "reason": "songbench_incomplete"})
                metric_vals["SongBench"] = sb_val if v.get("status") == "complete" else None
                metric_results.append({
                    "schema": "yue2-qual-metric-result/1", "arm": arm,
                    "prompt_index": i, "candidate_index": j, "slot_id": slot_id,
                    "seed": seed, "audio_sha256": base["audio_flac_sha256"],
                    "metric": "SongBench", "value": metric_vals["SongBench"], "unit": "0-10",
                    "numerator": None, "denominator": None,
                    "sub_scores": sub, "status": v.get("status"),
                    "evaluator_id": args.evaluator_id, "config_id": args.config_id,
                    "content_identity": obj_id({"audio": base["audio_flac_sha256"],
                                                "metric": "SongBench", "cfg": args.config_id}),
                })
            ml_val = None
            if "mulan" in metrics:
                v = metrics["mulan"]
                ml_val = finite_number((v.get("scores") or {}).get("mulan"), f"MuQ-MuLan {rkey}")
                if v.get("status") != "complete" or ml_val is None:
                    failures.append({"arm": arm, "prompt_index": i, "candidate_index": j,
                                     "slot_id": slot_id, "metric": "MuQ-MuLan",
                                     "status": v.get("status"), "reason": "mulan_incomplete"})
                metric_vals["MuQ-MuLan"] = ml_val if v.get("status") == "complete" else None
                metric_results.append({
                    "schema": "yue2-qual-metric-result/1", "arm": arm,
                    "prompt_index": i, "candidate_index": j, "slot_id": slot_id,
                    "seed": seed, "audio_sha256": base["audio_flac_sha256"],
                    "metric": "MuQ-MuLan", "value": metric_vals["MuQ-MuLan"], "unit": "cosine",
                    "numerator": None, "denominator": None,
                    "sub_scores": v.get("scores") or {}, "status": v.get("status"),
                    "evaluator_id": args.evaluator_id, "config_id": args.config_id,
                    "content_identity": obj_id({"audio": base["audio_flac_sha256"],
                                                "metric": "MuQ-MuLan", "cfg": args.config_id}),
                })
            amc_val = None
            if "allmusiccaps" in metrics:
                v = metrics["allmusiccaps"]
                amc_val = finite_number((v.get("scores") or {}).get("allmusiccaps"), f"AllMusicCaps {rkey}")
                if v.get("status") != "complete" or amc_val is None:
                    failures.append({"arm": arm, "prompt_index": i, "candidate_index": j,
                                     "slot_id": slot_id, "metric": "AllMusicCaps",
                                     "status": v.get("status"), "reason": "allmusiccaps_incomplete"})
                metric_vals["AllMusicCaps"] = amc_val if v.get("status") == "complete" else None
                metric_results.append({
                    "schema": "yue2-qual-metric-result/1", "arm": arm,
                    "prompt_index": i, "candidate_index": j, "slot_id": slot_id,
                    "seed": seed, "audio_sha256": base["audio_flac_sha256"],
                    "metric": "AllMusicCaps", "value": metric_vals["AllMusicCaps"], "unit": "cosine",
                    "numerator": None, "denominator": None,
                    "sub_scores": v.get("scores") or {}, "status": v.get("status"),
                    "evaluator_id": args.evaluator_id, "config_id": args.config_id,
                    "content_identity": obj_id({"audio": base["audio_flac_sha256"],
                                                "metric": "AllMusicCaps", "cfg": args.config_id}),
                })
            q3o_val = None
            if "q3o" in metrics:
                v = metrics["q3o"]
                q3o_val = finite_number((v.get("scores") or {}).get("q3o"), f"Q3O {rkey}")
                if q3o_val is not None and not (0.0 <= q3o_val <= 5.0):
                    raise SystemExit(f"Q3O {rkey}: value {q3o_val} outside frozen 0-5 scale")
                if v.get("status") != "complete" or q3o_val is None:
                    failures.append({"arm": arm, "prompt_index": i, "candidate_index": j,
                                     "slot_id": slot_id, "metric": "Q3O",
                                     "status": v.get("status"), "reason": "q3o_incomplete"})
                metric_vals["Q3O"] = q3o_val if v.get("status") == "complete" else None
                qpayload = (v.get("q3o") or {})
                sub = {k: x for k, x in qpayload.items()
                       if isinstance(x, (int, float, bool, type(None)))}
                em = qpayload.get("engine_metrics") or {}
                for k in ("input_samples", "sampling_rate", "input_audio_seconds",
                          "feature_frames", "audio_frames", "prompt_tokens",
                          "generated_tokens", "vram_peak_alloc_gib", "seconds", "tok_per_s"):
                    if k in em and em[k] is not None:
                        sub[k] = em[k]
                sub["valid_feature_frames"] = em.get("feature_frames", em.get("audio_frames", sub.get("feature_frames")))
                sub["truncated"] = bool(em.get("truncated", False))
                sub["finish_reason"] = em.get("finish_reason")
                sub["model_identity"] = qpayload.get("model_identity") or "Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822fb6be9555850f06dfe95f2d7e695"
                sub["engine_variant"] = qpayload.get("engine_variant")
                # Include full prepared audio duration from generation for
                # Q3O no-truncation validation (never derive from 30s clip).
                frames = (gen.get("audio") or {}).get("frames")
                if isinstance(frames, int) and frames > 0:
                    sub["audio_seconds"] = frames / 48000.0
                metric_results.append({
                    "schema": "yue2-qual-metric-result/1", "arm": arm,
                    "prompt_index": i, "candidate_index": j, "slot_id": slot_id,
                    "seed": seed, "audio_sha256": base["audio_flac_sha256"],
                    "metric": "Q3O", "value": metric_vals["Q3O"], "unit": "0-5",
                    "numerator": None, "denominator": None,
                    "sub_scores": sub, "status": v.get("status"),
                    "evaluator_id": args.evaluator_id, "config_id": args.config_id,
                    "content_identity": obj_id({"audio": base["audio_flac_sha256"],
                                                "metric": "Q3O", "cfg": args.config_id}),
                })
            for _mr in metric_results:
                if (_mr.get("arm") == arm and _mr.get("prompt_index") == i and
                        _mr.get("candidate_index") == j):
                    _mr["campaign_id"] = base["campaign_id"]
                    _mr["runtime_fingerprint"] = base["runtime_fingerprint"]
                    _mr["evaluator_identity"] = args.evaluator_id
                    _mr["content_identity"] = obj_id({"audio": base["audio_flac_sha256"],
                                                      "metric": _mr["metric"], "cfg": args.config_id,
                                                      "campaign_id": base["campaign_id"],
                                                      "runtime_fingerprint": base["runtime_fingerprint"],
                                                      "evaluator_identity": args.evaluator_id})
            candidate_rows[(arm, i, j)] = {
                "arm": arm, "prompt_index": i, "candidate_index": j, "seed": seed,
                "slot_id": slot_id, "audio_sha256": base["audio_flac_sha256"],
                "campaign_id": base["campaign_id"],
                "runtime_fingerprint": base["runtime_fingerprint"],
                "evaluator_identity": args.evaluator_id,
                "audio_seconds": gen.get("audio", {}).get("frames", 0) / 48000.0 if gen else None,
                "asr_best_repeat": per_clean["best_repeat"] if per_clean else None,
                "asr_edits": per_clean["best_edits"] if per_clean else None,
                "asr_ref_phonemes": per_clean["reference_phonemes"] if per_clean else None,
                "asr_hyp_phonemes": per_clean["best_hyp_phonemes"] if per_clean else None,
                "per": metric_vals.get("PER"),
                "songbench": metric_vals.get("SongBench"),
                "mulan": metric_vals.get("MuQ-MuLan"),
                "allmusiccaps": metric_vals.get("AllMusicCaps"),
                "q3o": metric_vals.get("Q3O"),
                "selected": False, "selection_id": None,
                "evaluator_id": args.evaluator_id, "config_id": args.config_id,
                "status": "complete" if all(metric_vals.get(m) is not None and
                                            any(x.get("metric") == m and x.get("status") == "complete"
                                                for x in metric_results
                                                if x["arm"] == arm and x["prompt_index"] == i
                                                and x["candidate_index"] == j)
                                            for m in ("PER", "SongBench", "MuQ-MuLan",
                                                      "AllMusicCaps", "Q3O")) else "partial",
                "missing_reason": None,
            }
            missing = [m for m in ("PER", "SongBench", "MuQ-MuLan", "AllMusicCaps", "Q3O")
                       if metric_vals.get(m) is None]
            if missing:
                candidate_rows[(arm, i, j)]["missing_reason"] = "missing_metrics:" + ",".join(missing)
                for m in missing:
                    failures.append({"arm": arm, "prompt_index": i, "candidate_index": j,
                                     "slot_id": slot_id, "metric": m,
                                     "status": "pending", "reason": "metric_absent"})
    # selection per arm
    selected_rows = {a: [] for a in ("A", "B")}
    for arm in ("A", "B"):
        by_prompt = {}
        for (a, i, j), r in candidate_rows.items():
            if a == arm:
                by_prompt.setdefault(i, {})[j] = r
        for i in sorted(by_prompt):
            cands = by_prompt[i]
            if set(cands) != {0, 1}:
                continue
            c0, c1 = cands[0], cands[1]
            if c0["per"] is None or c1["per"] is None:
                continue
            key = lambda c: (c["per"], c["asr_edits"],
                             abs(c["asr_hyp_phonemes"] - c["asr_ref_phonemes"]),
                             c["candidate_index"])
            win = min((c0, c1), key=key)
            cands[win["candidate_index"]]["selected"] = True
            # selection id over the chosen list later; provisional marker per arm
            selected_rows[arm].append({
                "arm": arm, "prompt_index": i,
                "candidate_index": win["candidate_index"],
                "seed": win["seed"], "slot_id": win["slot_id"],
                "audio_sha256": win["audio_sha256"],
                "per_tuple_c0": json.dumps([c0["per"], c0["asr_edits"],
                                            abs(c0["asr_hyp_phonemes"] - c0["asr_ref_phonemes"]), 0]),
                "per_tuple_c1": json.dumps([c1["per"], c1["asr_edits"],
                                            abs(c1["asr_hyp_phonemes"] - c1["asr_ref_phonemes"]), 1]),
                "winner_candidate_index": win["candidate_index"],
                "selection_tuple": json.dumps(list(key(win))),
                "selection_id": None,
                "per": win["per"], "songbench": win["songbench"],
                "mulan": win["mulan"], "allmusiccaps": win["allmusiccaps"],
                "q3o": win["q3o"], "evaluator_id": args.evaluator_id,
                "config_id": args.config_id,
                "campaign_id": win.get("campaign_id"),
                "runtime_fingerprint": win.get("runtime_fingerprint"),
                "evaluator_identity": args.evaluator_id,
            })
        sel_id = obj_id(sorted([{k: r[k] for k in ("prompt_index", "candidate_index",
                                                    "seed", "audio_sha256", "campaign_id",
                                                    "runtime_fingerprint")}
                                for r in selected_rows[arm]], key=lambda x: x["prompt_index"]))
        for r in selected_rows[arm]:
            r["selection_id"] = sel_id
            candidate_rows[(arm, r["prompt_index"], r["candidate_index"])]["selection_id"] = sel_id
    # merge orchestration-level failures, then deduplicate deterministically
    if args.run_failures and args.run_failures.is_file():
        failures.extend(load_jsonl(args.run_failures))
    if args.merge_existing and (out / "candidate_scores.csv").is_file():
        # Preserve immutable historical public scoring rows for candidates not
        # present in this host's state; locally scored candidates supersede
        # old rows for the same (arm, prompt, candidate) key.
        local_keys = set(candidate_rows.keys())
        local_prompts = {a: {k[1] for k in local_keys if k[0] == a} for a in ("A", "B")}
        old_cand = list(csv.DictReader((out / "candidate_scores.csv").open(newline="")))
        for r in old_cand:
            try:
                key = (r["arm"], int(r["prompt_index"]), int(r["candidate_index"]))
            except Exception:
                continue
            if key in candidate_rows:
                continue
            rr = dict(r)
            rr["prompt_index"] = key[1]; rr["candidate_index"] = key[2]
            for f in ("seed", "asr_best_repeat", "asr_edits", "asr_ref_phonemes", "asr_hyp_phonemes"):
                if rr.get(f) not in (None, ""):
                    try: rr[f] = int(float(rr[f]))
                    except Exception: pass
            for f in ("audio_seconds", "per", "songbench", "mulan", "allmusiccaps", "q3o"):
                if rr.get(f) in (None, ""):
                    rr[f] = None
                else:
                    try: rr[f] = float(rr[f])
                    except Exception: pass
            rr["selected"] = str(rr.get("selected", "")).strip().lower() == "true"
            if rr.get("selection_id") in ("", "None"):
                rr["selection_id"] = None
            candidate_rows[key] = rr
        old_sel = {}
        for arm in ("A", "B"):
            p = out / f"selected_192_{arm}.csv"
            rows = []
            if p.is_file():
                for r in csv.DictReader(p.open(newline="")):
                    try:
                        pi = int(r["prompt_index"])
                    except Exception:
                        continue
                    if pi in local_prompts[arm]:
                        continue
                    rr = dict(r); rr["prompt_index"] = pi
                    try: rr["candidate_index"] = int(rr["candidate_index"])
                    except Exception: pass
                    for f in ("seed",):
                        try: rr[f] = int(float(rr[f]))
                        except Exception: pass
                    for f in ("per", "songbench", "mulan", "allmusiccaps", "q3o"):
                        if rr.get(f) not in (None, ""):
                            try: rr[f] = float(rr[f])
                            except Exception: pass
                    rows.append(rr)
            old_sel[arm] = rows
        for arm in ("A", "B"):
            merged_sel = sorted(old_sel[arm] + selected_rows[arm], key=lambda x: int(x["prompt_index"]))
            selected_rows[arm] = merged_sel
            sel_id = obj_id(sorted([{k: r.get(k) for k in ("prompt_index", "candidate_index",
                                                           "seed", "audio_sha256", "campaign_id",
                                                           "runtime_fingerprint")}
                                    for r in merged_sel], key=lambda x: int(x["prompt_index"])))
            sel_map = {(arm, int(r["prompt_index"]), int(r["candidate_index"])): r for r in merged_sel}
            for key, crow in candidate_rows.items():
                if key[0] != arm:
                    continue
                sr = sel_map.get(key)
                crow["selected"] = sr is not None
                crow["selection_id"] = sel_id if sr is not None else None
                if sr is not None:
                    sr["selection_id"] = sel_id
        # ASR repeats: local rows supersede old rows for local candidates.
        old_asr = load_jsonl(out / "asr_repeats.jsonl")
        kept_asr = []
        for r in old_asr:
            try: k = (r["arm"], int(r["prompt_index"]), int(r["candidate_index"]))
            except Exception: continue
            if k not in local_keys:
                kept_asr.append(r)
        a_by = {}
        for r in kept_asr + asr_repeats:
            a_by[(r["arm"], int(r["prompt_index"]), int(r["candidate_index"]), int(r.get("repeat_index", r.get("repeat", -1))))] = r
        asr_repeats = list(a_by.values())
        # Metric results: local rows supersede all old rows for local candidates.
        old_mres = load_jsonl(out / "metric_results.jsonl")
        kept_mres = []
        for r in old_mres:
            try: k = (r["arm"], int(r["prompt_index"]), int(r["candidate_index"]))
            except Exception: continue
            if k not in local_keys:
                kept_mres.append(r)
        m_by = {}
        for r in kept_mres + metric_results:
            m_by[(r["arm"], int(r["prompt_index"]), int(r["candidate_index"]), r["metric"])] = r
        metric_results = list(m_by.values())
        # Failures: drop stale old rows for local candidates.
        old_fail = load_jsonl(out / "failures.jsonl")
        kept_fail = []
        for r in old_fail:
            try: k = (r.get("arm"), int(r.get("prompt_index", -1)), int(r.get("candidate_index", -1)))
            except Exception: k = (None, -1, -1)
            if k not in local_keys:
                kept_fail.append(r)
        failures = kept_fail + failures
    dedup = {}
    for item in failures:
        k = json.dumps(item, sort_keys=True, ensure_ascii=False)
        dedup[k] = item
    failures = sorted(dedup.values(), key=lambda x: (
        str(x.get("arm", "")), int(x.get("prompt_index", -1)),
        int(x.get("candidate_index", -1)), str(x.get("metric", "")),
        str(x.get("reason", "")), str(x.get("detail", ""))))
    # write tables atomically; never replace valid tables with an empty projection
    if not candidate_rows and (out / "candidate_scores.csv").is_file() \
            and (out / "candidate_scores.csv").stat().st_size > 0:
        raise SystemExit("refusing to overwrite existing scoring tables with empty projection")
    cols = ["arm", "prompt_index", "candidate_index", "seed", "slot_id", "audio_sha256",
            "audio_seconds", "asr_best_repeat", "asr_edits", "asr_ref_phonemes",
            "asr_hyp_phonemes", "per", "songbench", "mulan", "allmusiccaps", "q3o",
            "selected", "selection_id", "evaluator_id", "config_id", "status", "missing_reason",
            "campaign_id", "runtime_fingerprint", "evaluator_identity"]
    import io
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for r in sorted(candidate_rows.values(), key=lambda x: (x["arm"], x["prompt_index"], x["candidate_index"])):
        w.writerow(r)
    write_text_atomic(out / "candidate_scores.csv", buf.getvalue())
    write_text_atomic(out / "asr_repeats.jsonl", "".join(
        json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
        for r in sorted(asr_repeats, key=lambda x: (x["arm"], x["prompt_index"], x["candidate_index"], x["repeat_index"]))))
    write_text_atomic(out / "metric_results.jsonl", "".join(
        json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
        for r in sorted(metric_results, key=lambda x: (x["arm"], x["prompt_index"], x["candidate_index"], x["metric"]))))
    write_text_atomic(out / "failures.jsonl", "".join(
        json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in failures))
    sel_cols = ["arm", "prompt_index", "candidate_index", "seed", "slot_id", "audio_sha256",
                "per_tuple_c0", "per_tuple_c1", "winner_candidate_index", "selection_tuple",
                "selection_id", "per", "songbench", "mulan", "allmusiccaps", "q3o",
                "evaluator_id", "config_id", "campaign_id", "runtime_fingerprint",
                "evaluator_identity"]
    for arm in ("A", "B"):
        buf = io.StringIO(newline="")
        w = csv.DictWriter(buf, fieldnames=sel_cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in sorted(selected_rows[arm], key=lambda x: x["prompt_index"]):
            w.writerow(r)
        write_text_atomic(out / f"selected_192_{arm}.csv", buf.getvalue())
    # coverage
    complete_idx = {(r["arm"], int(r["prompt_index"]), int(r["candidate_index"])) for r in candidate_rows.values()}
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["arm", "metric", "planned", "completed", "selected_planned",
                "selected_completed", "missing", "missing_reason", "status"])
    for arm in ("A", "B"):
        planned = sum(1 for p in plan_rows if p["arm"] == arm)
        for m in ("PER", "SongBench", "MuQ-MuLan", "AllMusicCaps", "Q3O"):
            md = sum(1 for r in metric_results if r["arm"] == arm and r["metric"] == m
                     and r["value"] is not None and r.get("status") == "complete")
            ms = sum(1 for r in selected_rows[arm]
                     if r[{"PER": "per", "SongBench": "songbench", "MuQ-MuLan": "mulan",
                           "AllMusicCaps": "allmusiccaps", "Q3O": "q3o"}[m]] is not None)
            w.writerow([arm, m, planned, md, 192, ms, planned - md, "pending_generation_or_scoring",
                        "COMPLETE" if md == planned and ms == 192 else "PARTIAL"])
    write_text_atomic(out / "coverage.csv", buf.getvalue())
    # summary json for bootstrap/analysis
    summary = {"schema": "yue2-qual-scores-summary/1", "evaluator_id": args.evaluator_id,
               "candidates": len(candidate_rows), "asr_repeats": len(asr_repeats),
               "metric_results": len(metric_results), "failures": len(failures),
               "selected": {a: len(selected_rows[a]) for a in ("A", "B")}}
    write_text_atomic(out / "coverage_summary.json", json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
