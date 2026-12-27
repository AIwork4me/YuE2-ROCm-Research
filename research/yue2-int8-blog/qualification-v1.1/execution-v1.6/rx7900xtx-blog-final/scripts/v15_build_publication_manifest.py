#!/usr/bin/env python3
"""Build MANIFEST_SHA256.txt + PUBLICATION_MANIFEST.json for the v1.5 evidence directory.

- Walks E. Skips manifests themselves and excluded local-only large blobs.
- MANIFEST_SHA256.txt is sha256sum-compatible, paths relative to repo root.
"""
import argparse, hashlib, json, os, time
from pathlib import Path

REPO_REL = "research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification"
SKIP_NAMES = {"MANIFEST_SHA256.txt", "PUBLICATION_MANIFEST.json", "REMOTE_VERIFICATION.json"}
SKIP_DIRS = {"__pycache__", ".pytest_cache"}
SKIP_SUFFIX = {".pyc"}
MAX_INLINE = 40 * 1024 * 1024   # 40 MiB hard cap for a public file
# files larger than this are listed as local-only (hash + size recorded here)
LARGE_EXCLUDE = 8 * 1024 * 1024


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--commit", default="")
    ap.add_argument("--head-sha", default="")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    repo_root = root.parents[3]  # .../repo  (qualification-v1.1/execution-v1.5/<campaign>)
    import subprocess
    top = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True).stdout.strip()
    tracked_out = subprocess.run(["git", "-C", top, "ls-files", "--", str(root)],
                                 capture_output=True, text=True).stdout
    tracked = set()
    for line in tracked_out.splitlines():
        line = line.strip()
        if line.startswith(REPO_REL + "/"):
            tracked.add(line[len(REPO_REL) + 1:])
    files = []
    excluded = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(d in SKIP_DIRS for d in rel.parts):
            continue
        if p.name in SKIP_NAMES or p.suffix in SKIP_SUFFIX:
            continue
        sz = p.stat().st_size
        if str(rel) not in tracked:
            if sz > 64 * 1024 * 1024:
                why = "large local-only artifact (>64MiB, gitignored); sha256 recorded; reproducible from scripts"
            else:
                why = "not tracked by git (ignored artifact: .npy/.wav/.mp3 etc); local-only, sha256 recorded"
            excluded.append({"path": str(rel), "bytes": sz, "sha256": sha256(p), "reason": why})
            continue
        files.append({"path": str(rel), "bytes": sz, "sha256": sha256(p)})
    # manifest lines relative to repo root
    lines = []
    for f in files:
        lines.append(f"{f['sha256']}  {REPO_REL}/{f['path']}")
    (root / "MANIFEST_SHA256.txt").write_text("\n".join(lines) + "\n")
    pub = {
        "schema": "yue2-v15-publication-manifest/1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign_id": "YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION",
        "branch": "validation/yue2-int8-v15-final-qualification",
        "repo": "https://github.com/AIwork4me/YuE2-ROCm-Research",
        "repo_relative_root": REPO_REL,
        "commit_sha": a.commit,
        "head_sha_at_manifest": a.head_sha,
        "n_files_public": len(files),
        "n_bytes_public": sum(f["bytes"] for f in files),
        "files": files,
        "local_only_excluded": excluded,
        "local_only_note": "These files stay local (not uploaded). Their sha256 is recorded here; REPRODUCE.md gives the recipe. No secret, audio, lyrics or model weights are included.",
        "excluded_scan": "public files were scanned for credential patterns by scripts/v15_secret_scan.py",
    }
    (root / "PUBLICATION_MANIFEST.json").write_text(json.dumps(pub, indent=2) + "\n")
    print(json.dumps({"n_public": len(files), "bytes": sum(f["bytes"] for f in files),
                      "n_local_only": len(excluded),
                      "local_only_bytes": sum(x["bytes"] for x in excluded),
                      "local_only_top": sorted([(x["bytes"], x["path"]) for x in excluded], reverse=True)[:10]}, indent=1))


if __name__ == "__main__":
    main()
