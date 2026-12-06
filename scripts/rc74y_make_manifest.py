#!/usr/bin/env python3
"""Aggregate the fresh matched pilot receipts into one evidence manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s3", default="/data/yue2/runs/rc74y_pilot")
    ap.add_argument("--s0", default="/data/yue2/runs/rc74y_pilot_S0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    rows = []
    for arm, root in (("S3", Path(args.s3)), ("S0", Path(args.s0))):
        for rec in load(root / "generation_manifest.jsonl"):
            if rec.get("status") != "complete":
                continue
            cand = root / "songs" / rec["id"]
            result = json.loads((cand / "result.json").read_text())
            rows.append({
                "schema": "rc74y-generation-manifest/1",
                "arm": arm, "id": rec["id"],
                "prompt_index": rec["prompt_index"], "candidate_index": rec["candidate_index"],
                "seed": rec["seed"],
                "runtime": "SGLang YuE2 " + json.loads((root / "run_config.json").read_text())["runtime_commit"],
                "arm_profile": json.loads((root / "run_config.json").read_text())["profile"],
                "model_sha256": "1d55c42c1a9875c34f5d736e15078449992b044e807ce2a138e6cf289a1e59e9",
                "vae_sha256": "b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044",
                "dataset_revision": "e361b85a8d7365d3079fa9647641a87ce3c8c5b5",
                "audio_seconds": result["audio_seconds"],
                "audio_flac_sha256": sha(cand / "audio.flac"),
                "identity": result["identity"],
                "natural_abc_eos": rec.get("natural_abc_eos"),
                "natural_semantic_eos": rec.get("natural_semantic_eos"),
                "abc_tokens": rec.get("abc_tokens"),
                "semantic_tokens": rec.get("semantic_tokens"),
                "truncated": result.get("truncated"),
                "client_e2e_s": rec.get("client_e2e_s"),
                "peak_vram_mb": rec.get("peak_vram_mb"),
                "plan_timing": rec.get("plan_timing"),
                "result_sha256": sha(cand / "result.json"),
                "request_id": rec.get("server_response", {}).get("id"),
            })
    rows.sort(key=lambda r: (r["prompt_index"], r["candidate_index"], r["arm"]))
    (out / "GENERATION_MANIFEST.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    by = {}
    for r in rows:
        by.setdefault((r["prompt_index"], r["candidate_index"]), {})[r["arm"]] = r
    pairs = [v for v in by.values() if set(v) == {"S0", "S3"}]
    preservation = [{"prompt_index": v["S0"]["prompt_index"],
                     "candidate_index": v["S0"]["candidate_index"],
                     "s0_flac": v["S0"]["audio_flac_sha256"],
                     "s3_flac": v["S3"]["audio_flac_sha256"],
                     "identical": v["S0"]["audio_flac_sha256"] == v["S3"]["audio_flac_sha256"]}
                    for v in pairs]
    summary = {
        "schema": "rc74y-generation-summary/1",
        "candidates": len(rows),
        "by_arm": {arm: sum(1 for r in rows if r["arm"] == arm) for arm in ("S0", "S3")},
        "natural_dual_eos": sum(1 for r in rows if r["natural_abc_eos"] and r["natural_semantic_eos"]),
        "truncated": sum(1 for r in rows if r["truncated"]),
        "matched_pairs": len(pairs),
        "sample_preservation_identical": sum(1 for p in preservation if p["identical"]),
        "sample_preservation": preservation,
        "aggregate_client_seconds": {
            arm: sum(r["client_e2e_s"] for r in rows if r["arm"] == arm and r["client_e2e_s"])
            for arm in ("S0", "S3")},
        "aggregate_audio_seconds": {
            arm: sum(r["audio_seconds"] for r in rows if r["arm"] == arm)
            for arm in ("S0", "S3")},
    }
    for arm in ("S0", "S3"):
        pairs_arm = [r for r in rows if r["arm"] == arm and r["client_e2e_s"]]
        summary.setdefault("rtf", {})[arm] = (
            sum(r["client_e2e_s"] for r in pairs_arm) /
            sum(r["audio_seconds"] for r in pairs_arm)) if pairs_arm else None
    (out / "GENERATION_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("sample_preservation",)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
