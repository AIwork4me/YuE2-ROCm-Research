#!/usr/bin/env python3
"""GitHub branch tree sync over REST Data API (no token embedded, no git push needed).

Used when the egress proxy blocks/flakes git-over-HTTPS. Reads credentials from
GITHUB_TOKEN/GH_TOKEN or the local git credential helper via remote_readback.
Only adds/updates files under the repository working tree; never rewrites or
force-pushes remote history.
"""
from __future__ import annotations
import base64, fnmatch, hashlib, json, os, pathlib, re, sys, time, urllib.error, urllib.request
Q = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = Q.parents[2]
sys.path.insert(0, str(Q / "scripts"))
import remote_readback as rr

REPO = "AIwork4me/YuE2-ROCm-Research"
API = "https://api.github.com"

def _token():
    t = rr._read_token()
    if not t:
        raise RuntimeError("no GitHub token available for API sync")
    return t

def api(path, method="GET", body=None, raw=False, retries=6):
    url = path if path.startswith("http") else API + path
    data_out = None if body is None else json.dumps(body).encode()
    headers = {"Authorization": "Bearer " + _token(),
               "Accept": "application/vnd.github.raw" if raw else "application/vnd.github+json",
               "User-Agent": "yue2-qualification-api-sync"}
    if data_out is not None:
        headers["Content-Type"] = "application/json"
    last = ""
    for a in range(retries):
        code, data, err = rr._curl_request(url, method, data_out, headers, 120)
        if 200 <= code < 300:
            return data if raw else (json.loads(data) if data.strip() else {})
        last = f"HTTP {code} {err} {data[:400]!r}"
        if code in (0, 429, 500, 502, 503, 504) and a < retries - 1:
            time.sleep(min(30, 2 * (a + 1)))
            continue
        raise RuntimeError(f"{method} {path}: {last}")
    raise RuntimeError(f"{method} {path}: {last}")


def blob_sha(data: bytes) -> str:
    h = hashlib.sha1(); h.update(b"blob %d\0" % len(data)); h.update(data); return h.hexdigest()

def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def tree_of(branch=None, commit=None):
    if commit is None:
        commit = rr.remote_branch_sha(branch or rr.BRANCH)
    c = api(f"/repos/{REPO}/git/commits/{commit}")
    t = api(f"/repos/{REPO}/git/trees/{c['tree']['sha']}?recursive=1")
    if t.get("truncated"): raise RuntimeError("GitHub tree response truncated")
    return commit, c["tree"]["sha"], {e["path"]: e for e in t["tree"] if e["type"] == "blob"}

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules"}
MAX_BYTES = 100 * 1024 * 1024
SECRET_PATTERNS = [
    re.compile(rb"gh[pousr]_[A-Za-z0-9]{36,}"),
    re.compile(rb"github_pat_[A-Za-z0-9_]{22,}"),
    re.compile(rb"AKIA[0-9A-Z]{16}"),
    re.compile(rb"-----BEGIN (RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----"),
    re.compile(rb"xox[baprs]-[A-Za-z0-9-]{10,}"),
    re.compile(rb"hf_[A-Za-z0-9]{34,}"),
    re.compile(rb"https://[^:/\s]+:[^@\s]+@github\.com"),
]

def _ignore_patterns(root):
    p = root / ".gitignore"
    return [x.strip() for x in p.read_text(errors="replace").splitlines()
            if x.strip() and not x.strip().startswith("#")] if p.is_file() else []

def _ignored(rel, pats):
    parts = rel.split("/"); base = parts[-1]
    for pat in pats:
        if pat.startswith("!"): continue
        p = pat
        if p.endswith("/"):
            d = p[:-1]
            if d in parts[:-1] or fnmatch.fnmatch(rel, d + "/*") or fnmatch.fnmatch(rel, d): return True
        elif "/" in p:
            if fnmatch.fnmatch(rel, p): return True
        elif fnmatch.fnmatch(base, p) or any(fnmatch.fnmatch(x, p) for x in parts[:-1]): return True
    return False

def scan(root, remote):
    pats = _ignore_patterns(root)
    out = {}
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in SKIP_DIRS]
        for f in fns:
            if f.endswith((".tmp", ".pyc")) or f.startswith(".~"):
                continue
            p = pathlib.Path(dp) / f; rel = str(p.relative_to(root))
            if rel in ("API_GIT_STATE.json", ".git-credentials"): continue
            if rel not in remote and _ignored(rel, pats): continue
            try:
                if p.is_symlink():
                    data = os.readlink(p).encode(); mode = "120000"
                else:
                    stt = p.stat()
                    if stt.st_size > MAX_BYTES:
                        raise RuntimeError(f"file >100MB: {rel}")
                    data = p.read_bytes(); mode = "100755" if (stt.st_mode & 0o111) else "100644"
            except FileNotFoundError:
                # transient atomic-write temp/rename race from live state updates
                continue
            out[rel] = {"path": p, "data": data, "mode": mode, "blob": blob_sha(data),
                        "sha256": sha256(data), "bytes": len(data)}
    return out

def diff(root=REPO_ROOT, branch=None, commit=None):
    head, base_tree, remote = tree_of(branch=branch, commit=commit)
    local = scan(pathlib.Path(root), remote)
    changes = [rel for rel, e in sorted(local.items())
               if rel not in remote or remote[rel].get("sha") != e["blob"] or remote[rel].get("mode") != e["mode"]]
    missing = sorted(rel for rel in remote if rel not in local)
    return head, base_tree, remote, local, changes, missing

def push(root=REPO_ROOT, branch=None, message="research(int8-blog): publish qualification-v1.1 update", dry_run=False):
    branch = branch or rr.BRANCH
    for attempt in range(2):
        head, base_tree, remote, local, changes, missing = diff(root, branch)
        if not changes:
            return {"ok": True, "no_changes": True, "commit": head, "parent": head,
                    "files": [], "changed": 0}
        hits = []
        for rel in changes:
            for pat in SECRET_PATTERNS:
                m = pat.search(local[rel]["data"])
                if m: hits.append(f"{rel}: {m.group()[:12]}...")
        if hits:
            raise RuntimeError("secret scan failed: " + "; ".join(hits[:5]))
        if dry_run:
            return {"ok": True, "dry_run": True, "parent": head, "changed": len(changes), "files": changes}
        entries = []
        for rel in changes:
            e = local[rel]
            body = {"content": base64.b64encode(e["data"]).decode(), "encoding": "base64"}
            sha = api(f"/repos/{REPO}/git/blobs", method="POST", body=body)["sha"]
            entries.append({"path": rel, "mode": e["mode"], "type": "blob", "sha": sha})
        new_tree = base_tree
        for i in range(0, len(entries), 500):
            new_tree = api(f"/repos/{REPO}/git/trees", method="POST",
                           body={"base_tree": new_tree, "tree": entries[i:i+500]})["sha"]
        try:
            commit = api(f"/repos/{REPO}/git/commits", method="POST",
                         body={"message": message, "tree": new_tree, "parents": [head]})
        except RuntimeError as e:
            if "Tree SHA does not exist" in str(e) and attempt == 0:
                # Transient GitHub git-data consistency error: rebuild tree/commit.
                continue
            raise
        try:
            api(f"/repos/{REPO}/git/refs/heads/{branch.replace('/', '%2F')}", method="PATCH",
                body={"sha": commit["sha"], "force": False})
        except RuntimeError as e:
            if ("422" in str(e) or "not a fast forward" in str(e).lower()) and attempt == 0:
                continue
            raise
        return {"ok": True, "commit": commit["sha"], "parent": head,
                "changed": len(changes), "files": [{"path": rel, "sha256": local[rel]["sha256"], "bytes": local[rel]["bytes"]} for rel in changes],
                "uploaded_map": {rel: local[rel] for rel in changes}}
    raise RuntimeError("push failed after conflict retry")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["status", "push"])
    ap.add_argument("--root", default=str(REPO_ROOT))
    ap.add_argument("--branch", default=rr.BRANCH)
    ap.add_argument("--message", default="research(int8-blog): publish qualification-v1.1 update")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.cmd == "status":
        head, base_tree, remote, local, changes, missing = diff(a.root, a.branch)
        print(json.dumps({"remote_head": head, "remote_files": len(remote), "local_files": len(local),
                          "changed_or_new": len(changes), "changed_sample": changes[:80],
                          "remote_missing_locally": len(missing)}, indent=2))
    else:
        r = push(a.root, a.branch, a.message, a.dry_run)
        print(json.dumps({k: v for k, v in r.items() if k != "uploaded_map"}, indent=2))
