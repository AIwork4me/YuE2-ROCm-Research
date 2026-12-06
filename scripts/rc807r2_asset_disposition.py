#!/usr/bin/env python3
"""RC807-R.2 ER-03 — PR-specific asset disposition with content evidence.

Replaces the RC807-R.1 generator, whose defects were:
  * whole historical tree counted as "new成果" (no PR-specific diff)
  * any same-path/different-blob marked MERGED_EQUIVALENT (no evidence)
  * every untracked report marked SANITIZED_TRANSFER (no target artifact)
  * hard-coded READY = {30, 31, 36}

This generator starts from the true PR diff (merge-base..branch tip), and only
assigns a transfer disposition when a concrete target artifact or citation is
present on main.  Everything else is explicitly PENDING_*.

Disposition vocabulary
  EXACT_TRANSFER            same path and same blob present on main
  CONTENT_ON_MAIN           same blob present on main under another path
  SUPERSEDED_WITH_EVIDENCE  blob cited by a verified receipt already on main
  EXCLUDED_RESTRICTED       rights-restricted payload; stays local
  PENDING_TRANSFER          no target artifact exists yet
  PENDING_SEMANTIC_REVIEW   same path on main with a different blob, no proof
  NOT_APPLICABLE            caches / build artifacts
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN = "origin/main"
PRS = {
    30: "mission/rc806-integrated-physical-admission",
    31: "mission/rc73-c1-physical-scientific-closure",
    32: "mission/rc74-w7900-performance-causal-research",
    33: "mission/rc74-eval-recovery",
    34: "mission/rc74-perf-kernel-breakthrough",
    35: "mission/rc74-cause-numerical-closure",
    36: "mission/rc74-song-duration-planning",
    37: "campaign/rc74-x-summary",
}

RESTRICTED_SUBSTR = (
    "lyrics", "asr", "transcript", "phoneme", "manifest_snapshot", "per_song",
)
RESTRICTED_SUFFIX = (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".npy", ".npz")
CACHE_SUFFIX = (".pyc", ".pyo")
EVIDENCE_ROOTS = ("evidence/", "reports/", "overnight/", "logs/")


def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
    ).stdout


def ls_tree(rev: str) -> dict[str, str]:
    out = {}
    for line in git("ls-tree", "-r", rev).splitlines():
        meta, path = line.split("\t", 1)
        out[path] = meta.split()[2]
    return out


def cited_blobs() -> dict[str, str]:
    """blob -> main receipt path, only when the receipt is actually on main."""
    citations: dict[str, str] = {}
    receipts = git("ls-tree", "-r", "--name-only", MAIN, "reports/").splitlines()
    for path in receipts:
        if not path.endswith((".json", ".jsonl", ".csv", ".md")):
            continue
        try:
            body = git("show", f"{MAIN}:{path}")
        except subprocess.CalledProcessError:
            continue
        for token in ("git_blob_sha", "source_blob", "blob_sha", "source_blob_sha"):
            needle = f'"{token}"'
            idx = 0
            while True:
                idx = body.find(needle, idx)
                if idx < 0:
                    break
                tail = body[idx + len(needle):]
                quote = tail.find('"')
                if quote < 0:
                    break
                end = tail.find('"', quote + 1)
                sha = tail[quote + 1:end]
                if len(sha) == 40:
                    citations.setdefault(sha, path)
                idx += len(needle)
    return citations


def is_restricted(path: str) -> bool:
    low = path.lower()
    return any(s in low for s in RESTRICTED_SUBSTR) or low.endswith(RESTRICTED_SUFFIX)


def changed_paths(branch: str) -> tuple[str, dict[str, str]]:
    base = git("merge-base", MAIN, f"origin/{branch}").strip()
    raw = git("diff", "--name-status", f"{base}..origin/{branch}")
    changes = {}
    for line in raw.splitlines():
        parts = line.split("\t")
        status = parts[0][0]
        path = parts[-1]
        changes[path] = status
    return base, changes


def main() -> int:
    main_blobs = ls_tree(MAIN)
    cited = cited_blobs()
    blob_to_main_path: dict[str, str] = {}
    for path, blob in main_blobs.items():
        blob_to_main_path.setdefault(blob, path)

    rows = []
    for pr, branch in PRS.items():
        base, changes = changed_paths(branch)
        branch_blobs = ls_tree(f"origin/{branch}")
        for path, status in sorted(changes.items()):
            blob = branch_blobs.get(path, "")
            target = main_blobs.get(path, "")
            evidence = ""
            if status == "D":
                disposition = "PENDING_TRANSFER"
                evidence = "deletion has no target artifact on main"
            elif is_restricted(path):
                disposition = "EXCLUDED_RESTRICTED"
                evidence = "restricted payload; never merged; local authorized storage only"
            elif path.endswith(CACHE_SUFFIX) or "__pycache__" in path:
                disposition = "NOT_APPLICABLE"
                evidence = "generated cache"
            elif target and target == blob:
                disposition = "EXACT_TRANSFER"
                evidence = f"main blob identical ({blob[:12]})"
            elif blob and blob in blob_to_main_path:
                disposition = "CONTENT_ON_MAIN"
                evidence = f"identical blob on main at {blob_to_main_path[blob]}"
            elif blob and blob in cited:
                disposition = "SUPERSEDED_WITH_EVIDENCE"
                evidence = f"source blob cited by {cited[blob]} on main"
            elif target and target != blob:
                disposition = "PENDING_SEMANTIC_REVIEW"
                evidence = f"main has different blob {target[:12]}; no equivalence proof"
            else:
                disposition = "PENDING_TRANSFER"
                evidence = "no target artifact on main"
            rows.append(
                {
                    "pr": pr,
                    "branch": branch,
                    "merge_base": base,
                    "status": status,
                    "path": path,
                    "source_blob": blob,
                    "target_blob": target,
                    "disposition": disposition,
                    "evidence": evidence,
                }
            )

    out_dir = REPO / "reports/rc807-r2"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "FULL_ASSET_DISPOSITION_MATRIX.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, dict[str, int]] = {}
    for row in rows:
        summary.setdefault(str(row["pr"]), {})
        summary[str(row["pr"])][row["disposition"]] = (
            summary[str(row["pr"])].get(row["disposition"], 0) + 1
        )
    payload = {
        "schema": "rc807r2-asset-disposition/1",
        "method": "per-PR merge-base..branch diff; content-addressed evidence; no hard-coded readiness",
        "main": git("rev-parse", MAIN).strip(),
        "prs": {str(pr): branch for pr, branch in PRS.items()},
        "rows": len(rows),
        "per_pr": summary,
    }
    (out_dir / "ASSET_DISPOSITION_SUMMARY.json").write_text(
        json.dumps(payload, indent=1, sort_keys=True) + "\n"
    )
    print(f"rows={len(rows)}")
    for pr in PRS:
        print(f"PR #{pr}: {summary.get(str(pr), {})}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
