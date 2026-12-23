#!/usr/bin/env python3
"""Commit/push new scoring evidence and verify remote readback by hash."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

Q = Path(__file__).resolve().parents[1]

def push_with_retry(repo: Path, branch: str, attempts: int = 8):
    """Push through the configured remote; retry transient proxy/TLS errors."""
    last = None
    for i in range(attempts):
        r = subprocess.run(["git", "push", "origin", f"HEAD:{branch}"],
                           cwd=repo, capture_output=True, text=True,
                           timeout=90)
        if r.returncode == 0:
            return True, ""
        last = (r.stdout or "") + (r.stderr or "")
        time.sleep(4 + 2 * i)
    return False, last or "push failed"

REPO = Q.parents[2]


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--message", default="research(int8-blog): publish scoring/evidence update")
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args()
    subprocess.run([sys.executable, str(Q / "scripts" / "update_scoreboard.py")], check=True)
    subprocess.run(["git", "add", str(Q.relative_to(REPO))], cwd=REPO, check=True)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=REPO).returncode == 0:
        print("NO_CHANGES")
        return 0
    prev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    subprocess.run(["git", "commit", "-q", "-m", args.message], cwd=REPO, check=True)
    new_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    if args.no_push:
        print(json.dumps({"commit": new_sha, "pushed": False}))
        return 0
    ok_push, err = push_with_retry(REPO, "validation/yue2-int8-blog-w7900")
    if not ok_push:
        print("PUSH_FAILED", err[-1000:])
        return 2
    checks = ["evidence/scoring/candidate_scores.csv",
              "evidence/scoring/asr_repeats.jsonl",
              "evidence/scoring/metric_results.jsonl",
              "evidence/scoring/selected_192_A.csv",
              "evidence/scoring/selected_192_B.csv",
              "SCOREBOARD.md", "STATUS.json"]
    receipts = []
    for rel in checks:
        p = Q / rel
        out = subprocess.check_output(
            ["gh", "api", f"repos/AIwork4me/YuE2-ROCm-Research/contents/"
                          f"research/yue2-int8-blog/qualification-v1.1/{rel}?ref={new_sha}"])
        d = json.loads(out)
        remote = base64.b64decode(d["content"])
        local = p.read_bytes()
        receipts.append({"path": rel, "sha256": hashlib.sha256(local).hexdigest(),
                         "remote_sha256": hashlib.sha256(remote).hexdigest(),
                         "match": local == remote})
    ok = all(x["match"] for x in receipts)
    status_path = Q / "STATUS.json"
    status = json.loads(status_path.read_text())
    status["remote"]["last_verified_remote_sha"] = new_sha if ok else None
    status["remote"]["last_uploaded_previous_commit"] = prev
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps({"commit": new_sha, "readback_ok": ok, "checks": receipts}, indent=1))
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
