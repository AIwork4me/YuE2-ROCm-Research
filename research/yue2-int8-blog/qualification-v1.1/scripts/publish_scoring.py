#!/usr/bin/env python3
"""Commit/push new scoring evidence and verify remote readback by hash."""
from __future__ import annotations

import os
import argparse
import base64
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

Q = Path(__file__).resolve().parents[1]
D_REL = os.environ.get("YUE2_CAMPAIGN_REL", "execution-v1.2/int8-only")
IS_V12 = D_REL == "execution-v1.2/int8-only"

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
    import os
    import github_api_sync as ghs
    from remote_readback import readback_path, readback_repo_path, remote_branch_sha
    ap = argparse.ArgumentParser()
    ap.add_argument("--message", default="research(int8-blog): publish scoring/evidence update")
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args()
    if args.no_push:
        print(json.dumps({"commit": False, "pushed": False, "no_op": True, "campaign": D_REL}))
        return 0
    if IS_V12:
        subprocess.run([sys.executable, str(Q / "scripts" / "update_scoreboard.py")], check=True)
    res = ghs.push(REPO, "validation/yue2-int8-blog-w7900", args.message)
    new_sha = res["commit"]
    if not ghs_push_ok(res, new_sha):
        return 2
    # Verify key committed public files at the fixed commit SHA.
    if IS_V12:
        checks = ["evidence/scoring/candidate_scores.csv",
                  "evidence/scoring/asr_repeats.jsonl",
                  "evidence/scoring/metric_results.jsonl",
                  "evidence/scoring/selected_192_A.csv",
                  "evidence/scoring/selected_192_B.csv",
                  "SCOREBOARD.md", "STATUS.json"]
    else:
        checks = [f"{D_REL}/STATUS.json", f"{D_REL}/SCOREBOARD.md",
                  f"{D_REL}/candidate_scores_B.csv", f"{D_REL}/selected_192_B.csv",
                  f"{D_REL}/asr_repeats_B.jsonl", f"{D_REL}/metric_results_B.jsonl",
                  f"{D_REL}/generation_runs_B.jsonl"]
    receipts = []
    for rel in checks:
        p = Q / rel
        if not p.is_file(): continue
        remote = readback_repo_path(str(p.relative_to(REPO)), new_sha)
        local = p.read_bytes()
        receipts.append({"path": rel, "sha256": hashlib.sha256(local).hexdigest(),
                         "remote_sha256": hashlib.sha256(remote).hexdigest(),
                         "bytes": len(local), "match": local == remote})
    ok = all(x["match"] for x in receipts)
    if IS_V12:
        status_path = Q / "STATUS.json"
        status = json.loads(status_path.read_text())
        status["remote"]["last_verified_remote_sha"] = new_sha if ok else None
        status["remote"]["last_uploaded_previous_commit"] = res.get("parent")
        status_path.write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps({"commit": new_sha, "readback_ok": ok, "checks": receipts}, indent=1))
    return 0 if ok else 3


def ghs_push_ok(res, new_sha):
    return bool(res.get("ok") and new_sha)


if __name__ == "__main__":
    raise SystemExit(main())
