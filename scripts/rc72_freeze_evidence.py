#!/usr/bin/env python3
"""RC7.2 M0.2 — Freeze the protected scientific evidence assets.

Computes a SHA256 manifest over every protected file (RC7.1 campaign audio,
official evaluator MP3s, receipts, transcripts, manifests, historical
artifacts). The manifest is the TRUSTED BASELINE for M8.5 re-verification:
0 modified / 0 missing protected files at release time.

Protected roots (read-only inputs — this script NEVER writes into them):
  /data/yue2/rc71/runs/<run_id>          RC7.1 full campaign (384 FLAC + receipts)
  /data/yue2/rc71/eval_full              official evaluator outputs (MP3/PER/4 metrics)
  /data/yue2/rc71/pilot, pilot_eval      RC7.1 A0/B3 pilot artifacts
  /data/yue2/rc71/e2e_40s, modeC         RC7.1 benchmark artifacts
  /data/yue2/rc71/fresh-ws, fresh_ws_generation  fresh-clone generation evidence
  /data/yue2/rc71 (top-level identity files)
  /data/yue2/rc7                         RC7 benchmark artifacts (reference)
  /workspace/armB_full_20261119T015756Z  RC5.1 historical 384 WAVs
  /workspace/armA_state_20261116T1145Z.tar.gz   RC5-era sealed campaign state

Output: reports/w7900_rc7_2/00_FROZEN_EVIDENCE_MANIFEST.json
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

PROTECTED_ROOTS = [
    "/data/yue2/rc71/runs/rc7_1_wsb_full_20261201T023021Z",
    "/data/yue2/rc71/eval_full",
    "/data/yue2/rc71/pilot",
    "/data/yue2/rc71/pilot_eval",
    "/data/yue2/rc71/e2e_40s",
    "/data/yue2/rc71/modeC",
    "/data/yue2/rc71/fresh-ws",
    "/data/yue2/rc71/fresh_ws_generation",
    "/data/yue2/rc71/generation_identity.json",
    "/data/yue2/rc71/generation_identity_A0.json",
    "/data/yue2/rc71/CAMPAIGN_RUN_ID.txt",
    "/data/yue2/rc7",
    "/workspace/armB_full_20261119T015756Z",
    "/workspace/armA_state_20261116T1145Z.tar.gz",
]

SKIP_DIRS = {"__pycache__", ".git", "venv", ".venv", "node_modules"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_files(root: Path):
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in sorted(filenames):
            yield Path(dirpath) / fn


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    out_path = repo / "reports" / "w7900_rc7_2" / "00_FROZEN_EVIDENCE_MANIFEST.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    manifest = {
        "schema": "rc72/frozen_evidence_manifest/1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": ("TRUSTED BASELINE for RC7.2 M8.5 integrity re-verification; "
                    "all roots are read-only inputs, mutations never touch them"),
        "roots": [],
    }
    n_files = 0
    n_bytes = 0
    t0 = time.time()
    for root_s in PROTECTED_ROOTS:
        root = Path(root_s)
        entry = {
            "root": root_s,
            "exists": root.exists(),
            "role": "",
            "files": 0,
            "bytes": 0,
            "file_manifest": {},
        }
        if not root.exists():
            manifest["roots"].append(entry)
            continue
        for f in iter_files(root):
            try:
                st = f.stat()
                digest = sha256_file(f)
            except OSError as exc:
                entry["file_manifest"][str(f)] = {"error": repr(exc)}
                continue
            rel = str(f.relative_to(root))
            entry["file_manifest"][rel] = {
                "sha256": digest, "size": st.st_size,
            }
            entry["files"] += 1
            entry["bytes"] += st.st_size
            n_files += 1
            n_bytes += st.st_size
        manifest["roots"].append(entry)
        print(f"[freeze] {root_s}: {entry['files']} files "
              f"{entry['bytes'] / 1e9:.2f} GB", flush=True)

    manifest["total_files"] = n_files
    manifest["total_bytes"] = n_bytes
    manifest["hash_time_s"] = round(time.time() - t0, 1)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    tmp.replace(out_path)
    print(json.dumps({"manifest": str(out_path), "files": n_files,
                      "bytes": n_bytes,
                      "seconds": round(time.time() - t0, 1)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
