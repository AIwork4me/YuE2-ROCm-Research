#!/usr/bin/env python3
"""Scan candidate public files for private infrastructure/credential leakage.

Checks file text, not only JSON keys. Reports only pattern class and location,
never the matched value. Usage:
  python3 scan_publish_safety.py [--root REPO] [--paths Q ...] [--git-staged]
"""
from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

PATTERNS = {
    "internal_dns": re.compile(r"(?:[a-z0-9-]+\.)+(?:svc\.cluster\.local|amd-oneclick-storage(?:\.[a-z0-9-]+)*)", re.I),
    "pvc_or_volume_id": re.compile(r"\bpvc-[0-9a-f]{8,}\b", re.I),
    "ipv4_private": re.compile(r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"),
    "nfs_mount_source": re.compile(r"[a-z0-9._-]+:/[^ \t\n]+ on /"),
    "token_or_key": re.compile(r"\b(?:gho_|ghp_|github_pat_|sk-[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16})\b"),
    "host_account_path": re.compile(r"(?<![\w.])(?:/workspace/|/root/|/data/|/tmp/opencode/)[^\s\"'`]*"),
    "host_hardware_id": re.compile(r"local_lock|clientaddr=|card[0-9]+/device"),
}
ALLOWLIST_MARKERS = ("your-", "<", "example:", "redacted", "alias", "placeholder")


def scan_text(path: Path, text: str) -> list[str]:
    issues = []
    for label, rx in PATTERNS.items():
        for m in rx.finditer(text):
            snippet = m.group(0)
            if any(x in snippet.lower() for x in ALLOWLIST_MARKERS):
                continue
            line = text.count("\n", 0, m.start()) + 1
            issues.append(f"{path}:{line}:{label}")
            break
    return issues


TOOL_FILES = {"scan_publish_safety.py", "redact_public_evidence.py"}


def scan_paths(root: Path, paths: list[str]) -> list[str]:
    issues = []
    for rel in paths:
        p = root / rel
        if p.name in TOOL_FILES:
            continue
        if not p.is_file() or p.suffix.lower() in {".png", ".jpg", ".mp3", ".flac", ".wav", ".pyc"}:
            continue
        if "__pycache__" in p.parts:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        issues.extend(scan_text(p, text))
    return issues


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    ap.add_argument("--paths", nargs="*", default=[])
    args = ap.parse_args()
    root = args.root.resolve()
    paths = args.paths
    if not paths:
        out = subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
        paths = [x for x in out.decode().split("\0") if x]
    issues = scan_paths(root, paths)
    for issue in issues[:200]:
        print(f"::error::{issue}")
    if issues:
        print(f"FAIL: {len(issues)} publish safety findings")
        return 1
    print(f"PASS: publish safety scan clean across {len(paths)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
