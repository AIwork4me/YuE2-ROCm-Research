#!/usr/bin/env python3
"""Generate non-circular PUBLIC_FILES_SHA256.json and DELIVERY_SHA256.json.

For a package root:
  PUBLIC  = all regular files under root except q/excluded dirs and both manifests
  DELIVERY= PUBLIC entries + PUBLIC_FILES_SHA256.json entry (never itself)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--exclude-prefix", action="append", default=[])
    args = ap.parse_args()
    root = args.root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pub_path = out_dir / "PUBLIC_FILES_SHA256.json"
    deliv_path = out_dir / "DELIVERY_SHA256.json"
    entries = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        rel = str(p.relative_to(root))
        if rel in {"evidence/manifests/PUBLIC_FILES_SHA256.json",
                   "evidence/manifests/DELIVERY_SHA256.json"}:
            continue
        if any(rel.startswith(pref) for pref in args.exclude_prefix):
            continue
        if p.resolve() in {pub_path, deliv_path}:
            continue
        entries[rel] = {"bytes": p.stat().st_size, "sha256": sha(p)}
    public = {"schema": 1, "file_count": len(entries), "files": entries}
    pub_path.write_text(json.dumps(public, indent=2, sort_keys=True) + "\n")
    delivery_entries = dict(entries)
    delivery_entries[str(pub_path.relative_to(root))] = {
        "bytes": pub_path.stat().st_size, "sha256": sha(pub_path)}
    delivery = {"schema": 1, "file_count": len(delivery_entries), "files": delivery_entries}
    deliv_path.write_text(json.dumps(delivery, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"public": len(entries), "delivery": len(delivery_entries)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
