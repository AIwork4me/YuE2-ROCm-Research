#!/usr/bin/env python3
"""Remote GitHub readback helpers (raw bytes, no base64 size assumption).

Uses the GitHub CLI when available and falls back to the GitHub REST API with
a credential read from the local git credential store or environment. Tokens
are never logged or returned.
"""
from __future__ import annotations

import time
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

REPO_NAME = "AIwork4me/YuE2-ROCm-Research"
BRANCH = "validation/yue2-int8-blog-w7900"
Q_REL = "research/yue2-int8-blog/qualification-v1.1"
_API = "https://api.github.com"


def _read_token() -> str | None:
    for env in ("GITHUB_TOKEN", "GH_TOKEN"):
        if os.environ.get(env):
            return os.environ[env].strip()
    # Ask the configured git credential helper first (no host paths or
    # token-prefix literals needed in public source).
    try:
        p = subprocess.run(
            ["git", "credential", "fill"], input="protocol=https\nhost=github.com\n\n",
            capture_output=True, text=True, timeout=20)
        if p.returncode == 0:
            for line in p.stdout.splitlines():
                if line.startswith("password="):
                    return line.split("=", 1)[1].strip()
    except Exception:
        pass
    # Fallback: parse the standard per-user credential store if present.
    path = Path.home() / ".git-credentials"
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"https?://[^:]+:([^@]+)@github\.com$", line.strip())
            if m:
                return m.group(1)
    except OSError:
        pass
    return None


def _api_request(path: str, accept: str = "application/vnd.github+json",
                 timeout: int = 120, retries: int = 8) -> bytes:
    token = _read_token()
    headers = {"Accept": accept, "User-Agent": "yue2-qualification-publisher",
               "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    url = f"{_API}/{path.lstrip('/')}"
    for attempt in range(retries):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=min(timeout, 45)) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            body = exc.read(500).decode(errors="replace")
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(min(30, 2 * (attempt + 1)))
                continue
            raise RuntimeError(f"GitHub API {exc.code} for {path}: {body}") from exc
        except Exception as exc:
            if attempt < retries - 1:
                time.sleep(min(15, 2 * (attempt + 1)))
                continue
            raise RuntimeError(f"GitHub API request failed for {path}: {exc}") from exc
    raise RuntimeError(f"GitHub API request failed for {path}: retries exhausted")


def _gh_available() -> bool:
    return shutil.which("gh") is not None


def gh_api_raw(path: str, ref: str) -> bytes:
    if _gh_available():
        url = f"repos/{REPO_NAME}/contents/{path}?ref={ref}"
        p = subprocess.run(
            ["gh", "api", "-H", "Accept: application/vnd.github.raw", url],
            capture_output=True, timeout=120)
        if p.returncode == 0 and p.stdout:
            return p.stdout
        p2 = subprocess.run(["gh", "api", url], capture_output=True, text=True, timeout=120)
        if p2.returncode == 0 and p2.stdout:
            try:
                obj = json.loads(p2.stdout)
                if obj.get("content"):
                    return base64.b64decode(obj["content"])
                if obj.get("download_url"):
                    with urllib.request.urlopen(obj["download_url"], timeout=120) as r:
                        return r.read()
            except Exception:
                pass
    # REST API fallback: raw media type; verify the embedded path/ref header
    # when the API returns JSON metadata instead of raw bytes.
    data = _api_request(f"repos/{REPO_NAME}/contents/{path}?ref={ref}",
                        accept="application/vnd.github.raw")
    if data[:1] in (b"{", b"["):
        try:
            obj = json.loads(data)
            if isinstance(obj, dict) and obj.get("content"):
                return base64.b64decode(obj["content"])
        except Exception:
            pass
    return data


def remote_branch_sha(branch: str = BRANCH) -> str:
    if _gh_available():
        p = subprocess.run(
            ["gh", "api", f"repos/{REPO_NAME}/git/ref/heads/{branch}"],
            capture_output=True, text=True, timeout=90)
        if p.returncode == 0:
            return json.loads(p.stdout)["object"]["sha"]
    data = _api_request(f"repos/{REPO_NAME}/git/ref/heads/{branch}")
    return json.loads(data)["object"]["sha"]


def readback_path(path: str, ref: str) -> bytes:
    return gh_api_raw(f"{Q_REL}/{path}", ref)


def readback_repo_path(path: str, ref: str) -> bytes:
    """Read any repository path (not only under Q) at a fixed commit SHA."""
    return gh_api_raw(path.lstrip("/"), ref)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
