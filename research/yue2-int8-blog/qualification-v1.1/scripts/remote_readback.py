#!/usr/bin/env python3
"""Remote GitHub readback helpers (raw bytes, no base64 size assumption)."""
from __future__ import annotations

import base64
import hashlib
import json
import subprocess
from pathlib import Path

REPO_NAME = "AIwork4me/YuE2-ROCm-Research"
BRANCH = "validation/yue2-int8-blog-w7900"
Q_REL = "research/yue2-int8-blog/qualification-v1.1"


def gh_api_raw(path: str, ref: str) -> bytes:
    url = f"repos/{REPO_NAME}/contents/{path}?ref={ref}"
    p = subprocess.run(
        ["gh", "api", "-H", "Accept: application/vnd.github.raw", url],
        capture_output=True, timeout=90)
    if p.returncode == 0 and p.stdout:
        return p.stdout
    # Fallback: contents API JSON (large files may return empty content)
    p2 = subprocess.run(["gh", "api", url], capture_output=True, text=True, timeout=90)
    if p2.returncode != 0:
        raise RuntimeError(f"gh api readback failed {path}@{ref}: {p2.stderr[-500:]}")
    obj = json.loads(p2.stdout)
    if obj.get("content"):
        return base64.b64decode(obj["content"])
    if obj.get("download_url"):
        import urllib.request
        with urllib.request.urlopen(obj["download_url"], timeout=120) as r:
            return r.read()
    raise RuntimeError(f"gh api returned empty content for {path}@{ref}")


def remote_branch_sha(branch: str = BRANCH) -> str:
    p = subprocess.run(
        ["gh", "api", f"repos/{REPO_NAME}/git/ref/heads/{branch}"],
        capture_output=True, text=True, timeout=90)
    if p.returncode != 0:
        raise RuntimeError(f"gh ref lookup failed: {p.stderr[-500:]}")
    return json.loads(p.stdout)["object"]["sha"]


def readback_path(path: str, ref: str) -> bytes:
    return gh_api_raw(f"{Q_REL}/{path}", ref)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
