#!/usr/bin/env python3
"""Parallel range downloader for frozen evaluator assets with SHA verification."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluator-root", type=Path, required=True)
    ap.add_argument("--metrics", default="per,mulan,allmusiccaps,songbench")
    ap.add_argument("--base-url", default="https://hf-mirror.com")
    ap.add_argument("--parts", type=int, default=16)
    ap.add_argument("--max-chunk-seconds", type=int, default=90)
    args = ap.parse_args()
    root = args.evaluator_root
    sys.path.insert(0, str(root / "src"))
    from mot_infer.eval_assets import asset_rows, digest

    rows = [r for r in asset_rows(root, args.metrics.split(","))
            if "repo_id" in r and "filename" in r]
    for r in rows:
        path, size, sha = root / r["path"], r["bytes"], r["sha256"]
        if path.is_file() and path.stat().st_size == size and digest(path) == sha:
            print("skip", r["path"], flush=True); continue
        path.parent.mkdir(parents=True, exist_ok=True)
        url = (args.base_url.rstrip("/") + "/" + r["repo_id"] + "/resolve/" +
               r["revision"] + "/" + urllib.parse.quote(r["filename"]))
        if size < 16 * 1024 * 1024:
            tmp = path.with_name(path.name + ".dl")
            for _ in range(5):
                p = subprocess.run(["curl", "-fsSL", "--max-time", "600", "-o", str(tmp), url],
                                   capture_output=True)
                if p.returncode == 0 and tmp.stat().st_size == size and digest(tmp) == sha:
                    tmp.replace(path); break
            else:
                raise SystemExit(f"FAIL {r['path']}")
            print("downloaded", r["path"], size, flush=True); continue
        parts = args.parts if size >= 512 * 1024 * 1024 else max(4, args.parts // 2)
        chunk = (size + parts - 1) // parts
        def fetch(i: int) -> Path:
            s = i * chunk; e = min(size - 1, (i + 1) * chunk - 1)
            pf = path.with_name(path.name + f".part{i}")
            for _ in range(5):
                p = subprocess.run(["curl", "-fsSL", "--max-time", str(args.max_chunk_seconds),
                                    "--range", f"{s}-{e}", "-o", str(pf), url],
                                   capture_output=True)
                if p.returncode == 0 and pf.is_file() and pf.stat().st_size == e - s + 1:
                    return pf
                time.sleep(1)
            raise RuntimeError(f"part {i} failed for {r['path']}")
        with ThreadPoolExecutor(max_workers=parts) as ex:
            pfiles = list(ex.map(fetch, range(parts)))
        tmp = path.with_name(path.name + ".dl")
        with tmp.open("wb") as out:
            for pf in pfiles:
                out.write(pf.read_bytes()); pf.unlink()
        if tmp.stat().st_size != size or digest(tmp) != sha:
            raise SystemExit(f"HASH FAIL {r['path']}")
        tmp.replace(path)
        print("downloaded", r["path"], size, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
