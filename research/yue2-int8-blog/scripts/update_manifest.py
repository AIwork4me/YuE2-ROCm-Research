#!/usr/bin/env python3
"""Write a SHA-256 manifest for all package files except the manifest itself."""
import argparse, hashlib, json
from pathlib import Path

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

ap = argparse.ArgumentParser()
ap.add_argument("--package", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--exclude", default="", help="comma-separated relative paths to exclude")
args = ap.parse_args()
pkg = Path(args.package).resolve()
out = Path(args.out).resolve()
excluded = {pkg / x.strip() for x in args.exclude.split(",") if x.strip()}
files = {}
for p in sorted(pkg.rglob("*")):
    if not p.is_file() or p.resolve() == out or p.resolve() in excluded or "__pycache__" in p.parts:
        continue
    rel = str(p.relative_to(pkg))
    files[rel] = {"bytes": p.stat().st_size, "sha256": sha(p)}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"schema": 1, "file_count": len(files), "files": files}, indent=2, sort_keys=True), encoding="utf-8")
print("wrote", out, len(files), "files")
