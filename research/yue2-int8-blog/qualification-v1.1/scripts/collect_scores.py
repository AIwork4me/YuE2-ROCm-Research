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
from pathlib import Path

Q = Path(__file__).resolve().parents[1]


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
            "evaluator_id": base["evaluator_id"], "repeat_index": int(r.get("repeat", 0)),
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
    args = ap.parse_args()
    out = args.out_root
    out.mkdir(parents=True, exist_ok=True)
    # load generation candidate metadata from public records + local results
    gen_records = load_jsonl(args.state_root / "ledger" / "completed.jsonl")
    gen_by_slot = {}
    for r in gen_records:
        gen_by_slot[f"{r['arm']}:{r['slot_id']}"] = r
    rows_by_arm = {}
    asr_repeats = []
    metric_results = []
    candidate_rows = {}
    for arm in ("A", "B"):
        score_dir = args.scores_root / arm
        per_song = score_dir / "per_song.jsonl"
        rows = load_jsonl(per_song)
        rows_by_arm[arm] = rows
        for row in rows:
            i = int(row["prompt_index"]); j = int(row["candidate_index"])
            seed = int(row["seed"])
            slot_id = f"{arm}_p{i}_c{j}"
            gen = gen_by_slot.get(f"{arm}:{slot_id}", {})
            if not gen:
                raise SystemExit(f"missing generation record for {arm} prompt={i} candidate={j}")
            base = {
                "arm": arm, "prompt_index": i, "candidate_index": j, "seed": seed,
                "slot_id": slot_id,
                "audio_flac_sha256": gen.get("flac_pcm24_sha256"),
                "prepared_mp3_sha256": row.get("audio_sha256"),
                "evaluator_id": args.evaluator_id,
            }
            metrics = row.get("metrics", {})
            per_clean = None
            if "per" in metrics:
                per_clean = sanitize_per(metrics["per"], base, arm, asr_repeats)
                metric_results.append({
                    "schema": "yue2-qual-metric-result/1", "arm": arm,
                    "prompt_index": i, "candidate_index": j, "slot_id": slot_id,
                    "seed": seed, "audio_sha256": base["audio_flac_sha256"],
                    "prepared_mp3_sha256": base["prepared_mp3_sha256"],
                    "metric": "PER", "value": per_clean["per"],
                    "value_percent": (100.0 * per_clean["per"]) if per_clean["per"] is not None else None,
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
                metric_results.append({
                    "schema": "yue2-qual-metric-result/1", "arm": arm,
                    "prompt_index": i, "candidate_index": j, "slot_id": slot_id,
                    "seed": seed, "audio_sha256": base["audio_flac_sha256"],
                    "metric": "SongBench", "value": sb_val, "unit": "0-10",
                    "numerator": None, "denominator": None,
                    "sub_scores": sub, "status": v.get("status"),
                    "evaluator_id": args.evaluator_id, "config_id": args.config_id,
                    "content_identity": obj_id({"audio": base["audio_flac_sha256"],
                                                "metric": "SongBench", "cfg": args.config_id}),
                })
            ml_val = None
            if "mulan" in metrics:
                v = metrics["mulan"]
                ml_val = (v.get("scores") or {}).get("mulan")
                metric_results.append({
                    "schema": "yue2-qual-metric-result/1", "arm": arm,
                    "prompt_index": i, "candidate_index": j, "slot_id": slot_id,
                    "seed": seed, "audio_sha256": base["audio_flac_sha256"],
                    "metric": "MuQ-MuLan", "value": ml_val, "unit": "cosine",
                    "numerator": None, "denominator": None,
                    "sub_scores": v.get("scores") or {}, "status": v.get("status"),
                    "evaluator_id": args.evaluator_id, "config_id": args.config_id,
                    "content_identity": obj_id({"audio": base["audio_flac_sha256"],
                                                "metric": "MuQ-MuLan", "cfg": args.config_id}),
                })
            amc_val = None
            if "allmusiccaps" in metrics:
                v = metrics["allmusiccaps"]
                amc_val = (v.get("scores") or {}).get("allmusiccaps")
                metric_results.append({
                    "schema": "yue2-qual-metric-result/1", "arm": arm,
                    "prompt_index": i, "candidate_index": j, "slot_id": slot_id,
                    "seed": seed, "audio_sha256": base["audio_flac_sha256"],
                    "metric": "AllMusicCaps", "value": amc_val, "unit": "cosine",
                    "numerator": None, "denominator": None,
                    "sub_scores": v.get("scores") or {}, "status": v.get("status"),
                    "evaluator_id": args.evaluator_id, "config_id": args.config_id,
                    "content_identity": obj_id({"audio": base["audio_flac_sha256"],
                                                "metric": "AllMusicCaps", "cfg": args.config_id}),
                })
            q3o_val = None
            if "q3o" in metrics:
                v = metrics["q3o"]
                q3o_val = (v.get("scores") or {}).get("q3o")
                sub = {k: x for k, x in (v.get("q3o") or {}).items()
                       if not isinstance(x, str) or len(x) < 200}
                metric_results.append({
                    "schema": "yue2-qual-metric-result/1", "arm": arm,
                    "prompt_index": i, "candidate_index": j, "slot_id": slot_id,
                    "seed": seed, "audio_sha256": base["audio_flac_sha256"],
                    "metric": "Q3O", "value": q3o_val, "unit": "0-1",
                    "numerator": None, "denominator": None,
                    "sub_scores": sub, "status": v.get("status"),
                    "evaluator_id": args.evaluator_id, "config_id": args.config_id,
                    "content_identity": obj_id({"audio": base["audio_flac_sha256"],
                                                "metric": "Q3O", "cfg": args.config_id}),
                })
            candidate_rows[(arm, i, j)] = {
                "arm": arm, "prompt_index": i, "candidate_index": j, "seed": seed,
                "slot_id": slot_id, "audio_sha256": base["audio_flac_sha256"],
                "audio_seconds": gen.get("audio", {}).get("frames", 0) / 48000.0 if gen else None,
                "asr_best_repeat": per_clean["best_repeat"] if per_clean else None,
                "asr_edits": per_clean["best_edits"] if per_clean else None,
                "asr_ref_phonemes": per_clean["reference_phonemes"] if per_clean else None,
                "asr_hyp_phonemes": per_clean["best_hyp_phonemes"] if per_clean else None,
                "per": per_clean["per"] if per_clean else None,
                "songbench": sb_val, "mulan": ml_val, "allmusiccaps": amc_val, "q3o": q3o_val,
                "selected": False, "selection_id": None,
                "evaluator_id": args.evaluator_id, "config_id": args.config_id,
                "status": "complete" if all(v is not None for v in
                                            [per_clean and per_clean["per"], sb_val, ml_val, amc_val]) else "partial",
                "missing_reason": None,
            }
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
            })
        sel_id = obj_id(sorted([{k: r[k] for k in ("prompt_index", "candidate_index",
                                                    "seed", "audio_sha256")}
                                for r in selected_rows[arm]], key=lambda x: x["prompt_index"]))
        for r in selected_rows[arm]:
            r["selection_id"] = sel_id
            candidate_rows[(arm, r["prompt_index"], r["candidate_index"])]["selection_id"] = sel_id
    # write tables
    cols = ["arm", "prompt_index", "candidate_index", "seed", "slot_id", "audio_sha256",
            "audio_seconds", "asr_best_repeat", "asr_edits", "asr_ref_phonemes",
            "asr_hyp_phonemes", "per", "songbench", "mulan", "allmusiccaps", "q3o",
            "selected", "selection_id", "evaluator_id", "config_id", "status", "missing_reason"]
    with (out / "candidate_scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(candidate_rows.values(), key=lambda x: (x["arm"], x["prompt_index"], x["candidate_index"])):
            w.writerow(r)
    with (out / "asr_repeats.jsonl").open("w") as f:
        for r in sorted(asr_repeats, key=lambda x: (x["arm"], x["prompt_index"], x["candidate_index"], x["repeat_index"])):
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    with (out / "metric_results.jsonl").open("w") as f:
        for r in sorted(metric_results, key=lambda x: (x["arm"], x["prompt_index"], x["candidate_index"], x["metric"])):
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    sel_cols = ["arm", "prompt_index", "candidate_index", "seed", "slot_id", "audio_sha256",
                "per_tuple_c0", "per_tuple_c1", "winner_candidate_index", "selection_tuple",
                "selection_id", "per", "songbench", "mulan", "allmusiccaps", "q3o",
                "evaluator_id", "config_id"]
    for arm in ("A", "B"):
        with (out / f"selected_192_{arm}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sel_cols, extrasaction="ignore")
            w.writeheader()
            for r in sorted(selected_rows[arm], key=lambda x: x["prompt_index"]):
                w.writerow(r)
    # coverage
    plan = list(csv.DictReader((Q / "protocol" / "wsb_slots.csv").open()))
    complete_idx = {(r["arm"], int(r["prompt_index"]), int(r["candidate_index"])) for r in candidate_rows.values()}
    with (out / "coverage.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["arm", "metric", "planned", "completed", "selected_planned",
                    "selected_completed", "missing", "missing_reason", "status"])
        for arm in ("A", "B"):
            planned = sum(1 for p in plan if p["arm"] == arm)
            done = sum(1 for (a, i, j) in complete_idx if a == arm)
            sel_done = len(selected_rows[arm])
            for m in ("PER", "SongBench", "MuQ-MuLan", "AllMusicCaps", "Q3O"):
                md = sum(1 for r in metric_results if r["arm"] == arm and r["metric"] == m and r["value"] is not None)
                ms = sum(1 for r in selected_rows[arm] if r[{"PER": "per", "SongBench": "songbench",
                                                             "MuQ-MuLan": "mulan", "AllMusicCaps": "allmusiccaps",
                                                             "Q3O": "q3o"}[m]] is not None)
                w.writerow([arm, m, planned, md, 192, ms, planned - md, "pending_generation_or_scoring",
                            "COMPLETE" if md == planned and ms == 192 else "PARTIAL"])
    # summary json for bootstrap/analysis
    summary = {"schema": "yue2-qual-scores-summary/1", "evaluator_id": args.evaluator_id,
               "candidates": len(candidate_rows), "asr_repeats": len(asr_repeats),
               "metric_results": len(metric_results),
               "selected": {a: len(selected_rows[a]) for a in ("A", "B")}}
    (out / "coverage_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
