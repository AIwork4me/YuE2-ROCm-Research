#!/usr/bin/env python3
"""Publish incremental numeric shards to the research repository and read back.

Only sanitized numeric/hash records leave the local volume. Large audio,
lyrics and raw transcripts never enter Git.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

Q = Path(__file__).resolve().parents[1]

def push_with_retry(repo: Path, branch: str, attempts: int = 8):
    """Push through the configured remote; retry transient proxy/TLS errors."""
    last = None
    for i in range(attempts):
        r = subprocess.run(["git", "push", "origin", f"HEAD:{branch}"],
                           cwd=repo, capture_output=True, text=True,
                           timeout=90)
        if r.returncode == 0:
            return True, ""
        last = (r.stdout or "") + (r.stderr or "")
        time.sleep(4 + 2 * i)
    return False, last or "push failed"

REPO = Q.parents[2]


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_identity(rt: dict) -> dict:
    if not isinstance(rt, dict):
        return {}
    return {
        "int8_enabled": rt.get("int8_enabled"),
        "quant_dispatch": rt.get("quant_dispatch") and {
            k: rt["quant_dispatch"].get(k) for k in
            ("mode", "fused", "requested", "symbol", "extension_name", "extension_version")
        },
        "patched_modules": (rt.get("patch_info") or {}).get("patched_modules"),
        "keep": (rt.get("patch_info") or {}).get("keep_bf16_manifest"),
        "extension_symbols": rt.get("extension_symbols"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--title", default="research(int8-blog): publish qualification-v1.1 numeric shard")
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args()
    ledger = Path(os.environ.get("YUE2_QUAL_LEDGER", "qualification-state/wsb/ledger"))
    shards_dir = Q / "evidence" / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    index_path = shards_dir / "shard_index.json"
    index = json.loads(index_path.read_text()) if index_path.is_file() else {
        "schema": "yue2-qual-shard-index/1", "shards": [], "published_slot_ids": []}
    published = set(index.get("published_slot_ids", []))
    completed_path = ledger / "completed.jsonl"
    records = []
    if completed_path.is_file():
        records = [json.loads(x) for x in completed_path.read_text().splitlines() if x.strip()]
    new = []
    seen = set()
    for r in records:
        sid = f"{r['arm']}:{r['slot_id']}"
        if sid in published or sid in seen:
            continue
        seen.add(sid)
        r = dict(r)
        r["runtime_identity"] = safe_identity(r.get("runtime_identity") or {})
        new.append(r)
    if not new and not args.force:
        print("NO_NEW_RECORDS")
        return 0
    batch = new[:16] if len(new) >= 16 or not args.force else new
    seq = len(index["shards"]) + 1
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    fname = f"wsb_generation_{seq:03d}_{stamp}.jsonl"
    fpath = shards_dir / fname
    data = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in batch)
    tmp = fpath.with_suffix(fpath.suffix + ".tmp")
    tmp.write_text(data, encoding="utf-8")
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    tmp.replace(fpath)
    fsha = sha256_file(fpath)
    index["shards"].append({
        "shard": fname, "bytes": fpath.stat().st_size, "sha256": fsha,
        "rows": len(batch), "created_utc": utcnow(),
        "slot_ids": [f"{r['arm']}:{r['slot_id']}" for r in batch],
        "arm_counts": {a: sum(1 for r in batch if r["arm"] == a) for a in ("A", "B")},
    })
    index["published_slot_ids"] = sorted(published | {f"{r['arm']}:{r['slot_id']}" for r in batch})
    tmp_index = index_path.with_suffix(".json.tmp")
    tmp_index.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    with tmp_index.open("rb") as _f:
        os.fsync(_f.fileno())
    tmp_index.replace(index_path)
    # deterministically rebuild complete generation views from immutable shards
    all_rows = []
    for sh in index["shards"]:
        p = shards_dir / sh["shard"]
        if sha256_file(p) != sh["sha256"]:
            raise SystemExit(f"shard hash mismatch {p}")
        all_rows.extend(json.loads(x) for x in p.read_text().splitlines() if x.strip())
    gen_dir = Q / "evidence" / "generation"
    gen_dir.mkdir(parents=True, exist_ok=True)
    runs_tmp = gen_dir / "runs.jsonl.tmp"
    with runs_tmp.open("w") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush(); os.fsync(f.fileno())
    runs_tmp.replace(gen_dir / "runs.jsonl")
    slots_tmp = gen_dir / "slots.csv.tmp"
    with slots_tmp.open("w", newline="") as f:
        cols = ["arm", "slot_id", "block", "slot_ordinal", "prompt_index",
                "candidate_index", "seed", "pair_id", "status", "attempts_used",
                "client_wall_s", "server_inference_s", "peak_vram_bytes",
                "flac_pcm24_sha256", "config_hash", "identity_digest"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(all_rows, key=lambda x: (x["arm"], x["slot_ordinal"])):
            w.writerow(r)
        f.flush(); os.fsync(f.fileno())
    slots_tmp.replace(gen_dir / "slots.csv")
    # status update
    status_path = Q / "STATUS.json"
    status = json.loads(status_path.read_text())
    status["updated_utc"] = utcnow()
    gen = status["generation"]
    gen["wsb_completed_slots"] = len(all_rows)
    gen["wsb_arm_A_completed"] = sum(1 for r in all_rows if r["arm"] == "A")
    gen["wsb_arm_B_completed"] = sum(1 for r in all_rows if r["arm"] == "B")
    pairs = set()
    for r in all_rows:
        pairs.add((r["prompt_index"], r["candidate_index"]))
    # pair complete only when both arms present
    by_pair = {}
    for r in all_rows:
        by_pair.setdefault((r["prompt_index"], r["candidate_index"]), set()).add(r["arm"])
    gen["wsb_pairs_completed"] = sum(1 for v in by_pair.values() if v == {"A", "B"})
    gen["shards_completed"] = len(index["shards"])
    status["remote"]["last_uploaded_previous_commit"] = status["remote"].get("last_verified_remote_sha")
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    prev_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    subprocess.run(["git", "add", str(Q.relative_to(REPO))], cwd=REPO, check=True)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=REPO).returncode != 0:
        subprocess.run(["git", "commit", "-q", "-m",
                        f"{args.title}: {len(batch)} slots, {len(all_rows)}/768 total"],
                       cwd=REPO, check=True)
    new_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    if not args.no_push:
        ok_push, err = push_with_retry(REPO, "validation/yue2-int8-blog-w7900")
        if not ok_push:
            print("PUSH_FAILED", err[-1000:])
            return 2
        # Remote readback using raw media type (no base64 content limit).
        sys.path.insert(0, str(Q / "scripts"))
        from remote_readback import readback_path
        remote_bytes = readback_path(f"evidence/shards/{fname}", new_sha)
        remote_sha = hashlib.sha256(remote_bytes).hexdigest()
        ok = remote_sha == fsha and len(remote_bytes.splitlines()) == len(batch)
        receipt = {
            "verified_utc": utcnow(), "commit": new_sha, "previous_commit": prev_sha,
            "shard": fname, "sha256": fsha, "remote_sha256": remote_sha,
            "rows": len(batch), "remote_readback_ok": ok,
        }
        ledger.mkdir(parents=True, exist_ok=True)
        with (ledger / "readback_receipts.jsonl").open("a") as f:
            f.write(json.dumps(receipt, sort_keys=True) + "\n")
        status["remote"]["last_verified_remote_sha"] = new_sha if ok else None
        status["remote"]["last_uploaded_previous_commit"] = prev_sha
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        print(json.dumps(receipt))
        if not ok:
            return 3
    else:
        print(json.dumps({"commit": new_sha, "shard": fname, "rows": len(batch),
                          "total": len(all_rows), "pushed": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
