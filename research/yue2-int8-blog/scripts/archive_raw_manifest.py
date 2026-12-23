#!/usr/bin/env python3
"""Build a SHA-256 archive manifest for persistent-NFS raw/restricted artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--persistent-root", required=True)
    ap.add_argument("--out-public", required=True)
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
    manifest = {
        "schema": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "archive_id": "nfs-yue2-int8-blog-w7900-20261223",
        "persistent_root": str(root),
        "files": files,
        "total_files": len(files),
        "total_bytes": total_bytes,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest_sha = sha256_file(manifest_path)
    mount = ""
    try:
        mount = subprocess.check_output(["mount"], text=True)
    except Exception:
        pass
    nfs_lines = [line for line in mount.splitlines() if "nfs" in line.lower() and "/workspace" in line]
    restricted = []
    asr_dir = root / "restricted" / "asr"
    if asr_dir.exists():
        for p in sorted(asr_dir.glob("*.txt")):
            restricted.append({
                "archive_id": f"nfs-asr-{p.stem}",
                "persistent_path": str(p.relative_to(root)),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "reason": "raw ASR transcript of generated audio; kept off public Git; only numeric metrics/hash published",
            })
    traces = []
    trace_dir = root / "raw" / "traces"
    if trace_dir.exists():
        for p in sorted(trace_dir.glob("*")):
            if p.is_file():
                traces.append({
                    "file": str(p.relative_to(root)),
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                    "reason": "raw torch.profiler chrome trace archived on NFS; public summary/timeline committed",
                })
    public = {
        "schema": 1,
        "archive_id": manifest["archive_id"],
        "generated_utc": manifest["generated_utc"],
        "persistent_root": str(root),
        "nfs_mount": nfs_lines[0] if nfs_lines else "",
        "total_files_hashed": len(files),
        "total_bytes": total_bytes,
        "manifest_path_on_nfs": "NFS_RAW_ARCHIVE_MANIFEST.json",
        "manifest_sha256": manifest_sha,
        "restricted_asr_transcripts": restricted,
        "raw_profiler_traces": traces,
        "note": "Full per-file SHA-256 manifest lives on persistent NFS; this public index records archive identity, sizes and hashes for restricted/raw objects.",
    }
    out = Path(args.out_public)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(public, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"archived {len(files)} files, {total_bytes} bytes; manifest_sha={manifest_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
