#!/usr/bin/env python3
"""Publish incremental numeric shards to the research repository and read back.

Only sanitized numeric/hash records leave the local volume. Large audio,
lyrics and raw transcripts never enter Git.

Backlog draining contract (R3 / execution-v1.2): every unpublished local
record is written to immutable shards of at most 16 rows in a single run.
Re-publishing a slot with changed content is allowed; immutable old shards
remain in history while the canonical deterministic view keeps the newest
record for each unique slot key. Already-published identical records are
skipped.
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
REPO = Q.parents[2]
D_REL = os.environ.get("YUE2_CAMPAIGN_REL", "execution-v1.2/int8-only")
IS_V12 = D_REL == "execution-v1.2/int8-only"


def push_with_retry(repo: Path, branch: str, attempts: int = 8):
    """Push through the configured remote; retry transient proxy/TLS errors."""
    last = None
    for i in range(attempts):
        r = subprocess.run(["git", "push", "origin", f"HEAD:{branch}"],
                           cwd=repo, capture_output=True, text=True,
                           timeout=120)
        if r.returncode == 0:
            return True, ""
        last = (r.stdout or "") + (r.stderr or "")
        time.sleep(4 + 2 * i)
    return False, last or "push failed"


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record_hash(r: dict) -> str:
    return hashlib.sha256(json.dumps(r, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def slot_key(r: dict) -> str:
    return f"{r['arm']}:{r['slot_id']}"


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


def load_shard_rows(shards_dir: Path, index: dict) -> list[dict]:
    rows = []
    for sh in index.get("shards", []):
        p = shards_dir / sh["shard"]
        if not p.is_file():
            raise SystemExit(f"missing shard referenced by index: {p}")
        if sha256_file(p) != sh["sha256"]:
            raise SystemExit(f"shard hash mismatch {p}")
        rows.extend(json.loads(x) for x in p.read_text().splitlines() if x.strip())
    return rows


def canonical_rows(rows: list[dict]) -> list[dict]:
    """Deduplicate by unique slot key keeping the newest (last) record."""
    latest: dict[str, dict] = {}
    for r in rows:
        latest[slot_key(r)] = r
    return list(latest.values())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--title", default="research(int8-blog): publish qualification-v1.1 numeric shard")
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args()
    ledger = Path(os.environ.get("YUE2_QUAL_LEDGER", "qualification-state/wsb/ledger"))
    shards_dir = (Q / "evidence" / "shards") if IS_V12 else (Q / D_REL / "evidence" / "shards")
    shards_dir.mkdir(parents=True, exist_ok=True)
    index_path = shards_dir / "shard_index.json"
    index = json.loads(index_path.read_text()) if index_path.is_file() else {
        "schema": "yue2-qual-shard-index/1", "shards": [], "published_slot_ids": []}
    # Migrate to per-record hashes so backlogs and superseding records are
    # tracked exactly instead of only by slot-id membership.
    existing_rows = load_shard_rows(shards_dir, index)
    record_hashes: dict[str, str] = {}
    for r in existing_rows:
        record_hashes[slot_key(r)] = record_hash(r)
    index["published_record_hashes"] = record_hashes
    index["published_slot_ids"] = sorted(record_hashes)
    completed_path = ledger / "completed.jsonl"
    records = []
    if completed_path.is_file():
        records = [json.loads(x) for x in completed_path.read_text().splitlines() if x.strip()]
    latest_local: dict[str, tuple[dict, str]] = {}
    for r in records:
        r = dict(r)
        r["runtime_identity"] = safe_identity(r.get("runtime_identity") or {})
        h = record_hash(r)
        latest_local[slot_key(r)] = (r, h)
    new = [(r, h) for sid, (r, h) in latest_local.items()
           if record_hashes.get(sid) != h]
    if not new:
        print("NO_NEW_RECORDS")
        return 0
    created_shards = []
    for offset in range(0, len(new), 16):
        batch_pairs = new[offset:offset + 16]
        batch = [r for r, _ in batch_pairs]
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
        batch_sids = [slot_key(r) for r in batch]
        index["shards"].append({
            "shard": fname, "bytes": fpath.stat().st_size, "sha256": fsha,
            "rows": len(batch), "created_utc": utcnow(),
            "slot_ids": batch_sids,
            "arm_counts": {a: sum(1 for r in batch if r["arm"] == a) for a in ("A", "B")},
        })
        for r, h in batch_pairs:
            record_hashes[slot_key(r)] = h
        index["published_slot_ids"] = sorted(record_hashes)
        created_shards.append({"shard": fname, "sha256": fsha, "rows": len(batch)})
    index["published_record_hashes"] = record_hashes
    tmp_index = index_path.with_suffix(".json.tmp")
    tmp_index.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    with tmp_index.open("rb") as _f:
        os.fsync(_f.fileno())
    tmp_index.replace(index_path)
    # Deterministically rebuild the canonical complete view from immutable
    # shards; newest record per unique slot key wins.
    all_rows = canonical_rows(load_shard_rows(shards_dir, index))
    gen_dir = (Q / "evidence" / "generation") if IS_V12 else (Q / D_REL / "evidence" / "generation")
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
    # status update (v1.2 shared Q status only; v1.3 status is owned by b_only_report)
    status_path = Q / "STATUS.json"
    prev_sha = None
    if IS_V12:
        status = json.loads(status_path.read_text())
        status["updated_utc"] = utcnow()
        gen = status["generation"]
        gen["wsb_completed_slots"] = len(all_rows)
        gen["wsb_arm_A_completed"] = sum(1 for r in all_rows if r["arm"] == "A")
        gen["wsb_arm_B_completed"] = sum(1 for r in all_rows if r["arm"] == "B")
        by_pair: dict[tuple, set] = {}
        for r in all_rows:
            by_pair.setdefault((r["prompt_index"], r["candidate_index"]), set()).add(r["arm"])
        gen["wsb_pairs_completed"] = sum(1 for v in by_pair.values() if v == {"A", "B"})
        gen["shards_completed"] = len(index["shards"])
        status["remote"]["last_uploaded_previous_commit"] = status["remote"].get("last_verified_remote_sha")
        status_path.write_text(json.dumps(status, indent=2) + "\n")
    if args.no_push:
        print(json.dumps({"shards_created": created_shards,
                          "rows_published": len(new), "total_unique": len(all_rows),
                          "pushed": False, "campaign": D_REL}))
        return 0
    sys.path.insert(0, str(Q / "scripts"))
    import github_api_sync as ghs
    from remote_readback import readback_repo_path
    msg = (f"{args.title}: {len(new)} slots, {len(all_rows)}/768 total" if IS_V12 else
           f"{args.title}: {len(new)} B slots, {len(all_rows)}/384 B total")
    res = ghs.push(REPO, "validation/yue2-int8-blog-w7900", msg)
    new_sha = res["commit"]
    ok_all = True
    for sh in created_shards:
        rel = f"{Q.relative_to(REPO)}/{(Q / 'evidence' / 'shards' if IS_V12 else Q / D_REL / 'evidence' / 'shards').relative_to(Q)}/{sh['shard']}"
        rel = str(Path(rel))
        remote_bytes = readback_repo_path(rel, new_sha)
        remote_sha = hashlib.sha256(remote_bytes).hexdigest()
        ok = remote_sha == sh["sha256"] and len(remote_bytes.splitlines()) == sh["rows"]
        receipt = {
            "verified_utc": utcnow(), "commit": new_sha, "previous_commit": res.get("parent"),
            "shard": sh["shard"], "sha256": sh["sha256"], "remote_sha256": remote_sha,
            "rows": sh["rows"], "remote_readback_ok": ok, "campaign": D_REL,
        }
        ledger.mkdir(parents=True, exist_ok=True)
        with (ledger / "readback_receipts.jsonl").open("a") as f:
            f.write(json.dumps(receipt, sort_keys=True) + "\n")
        if not ok:
            ok_all = False
        print(json.dumps(receipt))
    if IS_V12 and ok_all:
        status["remote"]["last_verified_remote_sha"] = new_sha
        status["remote"]["last_uploaded_previous_commit"] = res.get("parent")
        status_path.write_text(json.dumps(status, indent=2) + "\n")
    return 0 if ok_all else 3


if __name__ == "__main__":
    raise SystemExit(main())
