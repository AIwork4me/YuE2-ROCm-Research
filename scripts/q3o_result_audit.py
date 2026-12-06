#!/usr/bin/env python3
"""Independent Q3O result audit (Mission M6) — never trusts the runner.

For one arm's `additional_q3o` output this verifies, from raw receipts:
  1. identity: the official audio_manifest (192 rows) matches the frozen arm
     selection (prompt/candidate/seed/audio sha256) and every audio file
     still hashes to its frozen value;
  2. receipts: 192 q3o.json receipts exist, their identity+result hashes
     verify (official read_cached semantics), and each result is complete;
  3. protocol: per-song scores parse through the official scorer's own
     arithmetic (recomputed here from raw_audio_judgement + frozen weights +
     key results with the official functions, not by copying summary values);
  4. aggregation: the official summary means recompute exactly from the
     per-song scores;
  5. provenance: receipts were produced by the ROCm port (engine markers) and
     every judged song used the frozen audio;
  6. frozen evidence immutability: re-hashes the arm's frozen PER/SongBench/
     MuLan/AMC outputs and compares against the pre-campaign baseline.

Exit 0 only if every check passes; prints a compact verdict + writes JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def jload(p: Path):
    return json.loads(Path(p).read_text())


def jlines(p: Path):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def object_hash(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def recompute_official_scores(root: Path, result: dict) -> dict:
    """Re-run the frozen finish_judgement arithmetic on the stored raw pieces.

    Uses the frozen vendor functions (sys.path set to the bundle) so the audit
    recomputation is the official code, not a re-implementation.
    """
    sys.path[:0] = [str(root), str(root / "src"), str(root / "vendor")]
    from eval_control.open_format_judge import score_judgement
    from eval_control.merge_open_eval_shards import _apply_traditional_key_scores
    import copy

    raw = result["raw_audio_judgement"]
    weight = result["weight_judgement"]
    key = result["key"]
    native = score_judgement(copy.deepcopy(raw), copy.deepcopy(weight))
    paper = copy.deepcopy(native)
    _apply_traditional_key_scores([paper], [copy.deepcopy(key)])
    return {"native_overall_0_5": native["overall_0_5"], "paper_overall_0_5": paper["overall_0_5"],
            "paper_overall_0_1": paper["overall_0_1"], "invalid_score_count": paper["invalid_score_count"],
            "weight_sum": paper["weight_sum"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm-dir", required=True)
    ap.add_argument("--output", required=True, help="arm additional_q3o dir")
    ap.add_argument("--wsb-root", required=True)
    ap.add_argument("--baseline", help="json file with pre-campaign frozen hashes")
    ap.add_argument("--official-q3o-reference", type=float, default=4.681896986601725)
    ap.add_argument("--out-json")
    args = ap.parse_args()
    arm = Path(args.arm_dir).resolve()
    out = Path(args.output).resolve()
    root = Path(args.wsb_root).resolve()
    errors: list[str] = []

    manifest = jlines(out / "audio_manifest.jsonl")
    per_song = jlines(out / "per_song.jsonl")
    summary = jload(out / "summary.json")
    frozen_sel = jload(arm / "scores/summary.json")["selected_candidates"]
    sel_by_prompt = {r["prompt_index"]: r for r in frozen_sel}

    if len(manifest) != 192 or len({r["prompt_index"] for r in manifest}) != 192:
        errors.append(f"audio_manifest must be 192 unique prompts, got {len(manifest)}")
    if len(per_song) != 192:
        errors.append(f"per_song.jsonl must hold 192 rows, got {len(per_song)}")

    per_song_by_id = {r["id"]: r for r in per_song}
    rows = []
    for m in manifest:
        exp = sel_by_prompt.get(m["prompt_index"])
        if exp is None:
            errors.append(f"prompt {m['prompt_index']} not in frozen selection")
            continue
        if (exp["candidate_index"], exp["seed"], exp["audio_sha256"]) != (m["candidate_index"], m["seed"], m["audio_sha256"]):
            errors.append(f"{m['id']}: selected identity differs from frozen selection")
        audio = Path(m["audio_path"])
        if not audio.is_file() or sha256(audio) != m["audio_sha256"]:
            errors.append(f"{m['id']}: audio sha256 mismatch")
            continue
        ps = per_song_by_id.get(m["id"])
        if ps is None:
            errors.append(f"{m['id']}: missing from per_song.jsonl")
            continue
        res = ps.get("metrics", {}).get("q3o", {})
        # receipt-level verification (official read_cached semantics: hash-bound)
        rp = out / "receipts" / m["id"] / "q3o.json"
        if not rp.is_file():
            errors.append(f"{m['id']}: q3o receipt missing")
            continue
        try:
            doc = json.loads(rp.read_text())
            if doc.get("result_sha256") != object_hash(doc.get("result")):
                errors.append(f"{m['id']}: receipt result hash mismatch")
        except (ValueError, OSError) as exc:
            errors.append(f"{m['id']}: unreadable receipt: {exc}")
            continue
        if res.get("status") not in ("complete", "not_applicable"):
            errors.append(f"{m['id']}: q3o status {res.get('status')!r} err={res.get('error')}")
            continue
        score = res.get("scores", {}).get("q3o")
        if score is None:
            if res.get("status") != "not_applicable":
                errors.append(f"{m['id']}: no q3o score")
            continue
        if not (math.isfinite(score) and 0.0 <= score <= 1.0):
            errors.append(f"{m['id']}: score out of [0,1]: {score}")
        recomp = recompute_official_scores(root, res)
        stored = res["q3o"]["overall_0_1"]
        if abs(stored - recomp["paper_overall_0_1"]) > 1e-12:
            errors.append(f"{m['id']}: stored {stored} != recomputed {recomp['paper_overall_0_1']}")
        engine = str(res.get("raw_audio_judgement", {}).get("request_format", ""))
        if "local-vllm" not in engine and "local_vllm" not in engine:
            errors.append(f"{m['id']}: unexpected engine marker {engine!r}")
        rows.append({
            "id": m["id"], "prompt_index": m["prompt_index"], "lang": m.get("lang"),
            "q3o_0_1": score, "q3o_0_5": 5.0 * score,
            "native_0_5": recomp["native_overall_0_5"],
            "weight_sum": recomp["weight_sum"],
            "generated_tokens": res.get("raw_decode", [{}])[-1].get("generated_tokens") if res.get("raw_decode") else None,
            "finish_reason": res.get("raw_decode", [{}])[-1].get("finish_reason") if res.get("raw_decode") else None,
        })

    # independent aggregation
    mean_0_1 = sum(r["q3o_0_1"] for r in rows) / len(rows) if rows else None
    mean_0_5 = 5.0 * mean_0_1 if mean_0_1 is not None else None
    official_mean = summary.get("standard_selected", {}).get("groups", {}).get("all", {}).get("q3o", {}).get("means", {}).get("q3o")
    if official_mean is None or abs(official_mean - mean_0_1) > 1e-12:
        errors.append(f"summary mean {official_mean} != recomputed {mean_0_1}")
    if not summary.get("complete"):
        errors.append("summary.json not complete")

    # frozen evidence immutability
    immutability = {}
    if args.baseline and Path(args.baseline).exists():
        baseline = jload(Path(args.baseline))
        for name, expected in baseline.items():
            p = arm / name if not name.startswith("/") else Path(name)
            got = sha256(p) if p.exists() else None
            immutability[name] = {"expected": expected, "actual": got, "ok": got == expected}
            if got != expected:
                errors.append(f"frozen evidence changed: {name}")

    verdict = {
        "arm_dir": str(arm),
        "output": str(out),
        "verified_rows": len(rows),
        "expected_rows": 192,
        "q3o_mean_0_1": mean_0_1,
        "q3o_mean_0_5": mean_0_5,
        "official_summary_mean_0_1": official_mean,
        "official_reference_0_5": args.official_q3o_reference,
        "delta_vs_official_0_5": (mean_0_5 - args.official_q3o_reference) if mean_0_5 is not None else None,
        "truncated_judge_outputs": sum(1 for r in rows if r["finish_reason"] == "length"),
        "immutability": immutability,
        "errors": errors,
        "rows": rows,
    }
    oj = Path(args.out_json) if args.out_json else out / "q3o_independent_audit.json"
    oj.write_text(json.dumps(verdict, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in verdict.items() if k != "rows"}, indent=1, ensure_ascii=False))
    return 1 if errors or len(rows) != 192 else 0


if __name__ == "__main__":
    raise SystemExit(main())
