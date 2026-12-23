#!/usr/bin/env python3
"""Build a SHA-256 archive manifest for restricted raw artifacts.

Public output contains only anonymous volume/archive aliases, sizes, hashes
and verification/reason metadata. Mount lines, private DNS/IP/PVC/hostnames,
credentials and machine-local absolute paths are never read or published.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_public_manifest(files: list[dict], archive_id: str, generated_utc: str,
                          manifest_sha: str, restricted: list[dict],
                          traces: list[dict], volume_alias: str = "volume_archive") -> dict:
    return {
        "schema": 1,
        "archive_id": archive_id,
        "generated_utc": generated_utc,
        "volume_alias": volume_alias,
        "archive_root_alias": f"{volume_alias}:{archive_id}",
        "total_files_hashed": len(files),
        "total_bytes": sum(item["bytes"] for item in files),
        "manifest_path_on_volume": "NFS_RAW_ARCHIVE_MANIFEST.json",
        "manifest_sha256": manifest_sha,
        "restricted_asr_transcripts": restricted,
        "raw_profiler_traces": traces,
        "note": "Full per-file SHA-256 manifest lives on the persistent archive volume; "
                "this public index records anonymous archive identity, sizes and hashes.",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--persistent-root", required=True, help="private root (never published)")
    ap.add_argument("--out-public", required=True)
    ap.add_argument("--archive-id", default="yue2-int8-blog-w7900-20261223")
    ap.add_argument("--volume-alias", default="volume_archive")
    args = ap.parse_args()
    root = Path(args.persistent_root)
    manifest_path = root / "NFS_RAW_ARCHIVE_MANIFEST.json"
    files = []
    total_bytes = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.resolve() == manifest_path.resolve():
            continue
        if p.name == "NFS_RAW_ARCHIVE_MANIFEST.json":
            continue
        rel = str(p.relative_to(root))
        b = p.stat().st_size
        total_bytes += b
        files.append({"path": rel, "bytes": b, "sha256": sha256_file(p)})
    generated_utc = datetime.now(timezone.utc).isoformat()
    # Keep the local private manifest alias-based as well (no absolute paths).
    private_manifest = {
        "schema": 1,
        "generated_utc": generated_utc,
        "archive_id": args.archive_id,
        "volume_alias": args.volume_alias,
        "archive_root_alias": f"{args.volume_alias}:{args.archive_id}",
        "files": files,
        "total_files": len(files),
        "total_bytes": total_bytes,
    }
    manifest_path.write_text(
        json.dumps(private_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest_sha = sha256_file(manifest_path)
    restricted = []
    asr_dir = root / "restricted" / "asr"
    if asr_dir.exists():
        for p in sorted(asr_dir.glob("*.txt")):
            restricted.append({
                "archive_id": f"restricted-asr-{p.stem}",
                "archive_relative_path": str(p.relative_to(root)),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "reason": "raw ASR transcript of generated audio; kept off public Git; "
                          "only numeric metrics/hash published",
            })
    traces = []
    trace_dir = root / "raw" / "traces"
    if trace_dir.exists():
        for p in sorted(trace_dir.glob("*")):
            if p.is_file():
                traces.append({
                    "archive_relative_path": str(p.relative_to(root)),
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                    "reason": "raw profiler trace archived; public numeric summary/timeline committed",
                })
    public = build_public_manifest(files, args.archive_id, generated_utc,
                                   manifest_sha, restricted, traces, args.volume_alias)
    out = Path(args.out_public)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(public, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"archived {len(files)} files, {total_bytes} bytes; manifest_sha={manifest_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
