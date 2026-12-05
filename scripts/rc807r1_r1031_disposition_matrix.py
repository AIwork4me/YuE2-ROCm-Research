#!/usr/bin/env python3
"""RC807-R.1 R1-03.1 — full asset disposition matrix for PRs #30–#37.

Per-file classification of every asset on the historical research branches
against the clean main baseline (97f8bbe). Disposition vocabulary:
  EXACT_TRANSFER            blob already identical on main at the same path
  MERGED_EQUIVALENT         same path on main with a different (successor) blob
  SANITIZED_TRANSFER        clean-integration candidate (scripts/tests/docs);
                            requires path/identity review before transfer
  SUPERSEDED_WITH_EVIDENCE  numeric summaries already projected onto main
                            (reports/rc807-r/* receipts cite the source blobs)
  EXCLUDED_RESTRICTED       evidence payloads with rights risk (lyrics, ASR
                            transcripts, audio, phonemes) — stay in authorized
                            local storage, never merged
  NOT_APPLICABLE            generated caches/build artifacts
"""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

REPO = Path("/workspace/YuE2-SGLang-ROCm")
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

RESTRICTED_PAT = ("lyrics", "asr", "transcript", "phoneme", ".wav", ".flac",
                  ".mp3", "manifest_snapshot", "per_song", "progress")
NUMERIC_SUPERSEDED = ("reports/rc807-r/",)


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args],
                          capture_output=True, text=True, check=True).stdout


def main():
    main_blobs = {}
    for line in git("ls-tree", "-r", MAIN).splitlines():
        meta, path = line.split("\t", 1)
        main_blobs[path] = meta.split()[2]

    # main receipts cite these source blobs as already projected
    cited = set()
    for key in ("TRACE_AGGREGATE_CORRECTION.json", "SONG_ATTEMPT_RECONCILIATION.json",
                "RC806_HISTORICAL_ADMISSION_NUMERIC.json",
                "RC73C1_SCIENCE_NUMERIC.json", "LEVEL1_FIVE_METRIC.json",
                "CAUSE_PER_NUMERIC.json", "G03_PER_NUMERIC.json"):
        try:
            import json
            data = json.loads(git("show", f"{MAIN}:reports/rc807-r/{key}"))
            def walk(node):
                if isinstance(node, dict):
                    for k, v in node.items():
                        if k in ("git_blob_sha", "source_blob") and isinstance(v, str):
                            cited.add(v)
                        walk(v)
                elif isinstance(node, list):
                    for v in node:
                        walk(v)
            walk(data)
        except Exception:
            pass

    rows = []
    for pr, branch in PRS.items():
        listing = {}
        for line in git("ls-tree", "-r", f"origin/{branch}").splitlines():
            meta, path = line.split("\t", 1)
            listing[path] = meta.split()[2]
        for path, blob in listing.items():
            low = path.lower()
            if any(p in low for p in RESTRICTED_PAT) and path.startswith("evidence/"):
                action = "EXCLUDED_RESTRICTED"
            elif blob in cited:
                action = "SUPERSEDED_WITH_EVIDENCE"
            elif path in main_blobs and main_blobs[path] == blob:
                action = "EXACT_TRANSFER"
            elif path in main_blobs:
                action = "MERGED_EQUIVALENT"
            elif path.startswith(("evidence/", "reports/", "overnight/")):
                action = "SUPERSEDED_WITH_EVIDENCE" if blob in cited else "SANITIZED_TRANSFER"
            elif path.startswith(("scripts/", "tests/", "docs/", "supervisor/", "configs/")):
                action = "SANITIZED_TRANSFER"
            elif "__pycache__" in path or path.endswith((".pyc", ".log")):
                action = "NOT_APPLICABLE"
            else:
                action = "SANITIZED_TRANSFER"
            rows.append({
                "pr": pr, "branch": branch, "path": path, "blob": blob,
                "on_main": path in main_blobs,
                "main_blob": main_blobs.get(path, ""),
                "disposition": action,
                "test_coverage": "",
                "remaining_blocker": "",
            })

    out = REPO / "reports/rc807-r1/FULL_ASSET_DISPOSITION_MATRIX.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {}
    for r in rows:
        key = (r["pr"], r["disposition"])
        summary[key] = summary.get(key, 0) + 1
    print(f"total rows: {len(rows)}")
    for pr in PRS:
        counts = {d: n for (p, d), n in summary.items() if p == pr}
        print(f"PR #{pr}: {counts}")
    # write machine summary
    import json as _json
    per_pr = {str(pr): {} for pr in PRS}
    for (pr, d), n in summary.items():
        per_pr[str(pr)][d] = n
    (REPO / "reports/rc807-r1/ASSET_DISPOSITION_SUMMARY.json").write_text(
        _json.dumps(per_pr, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    sys.exit(main())
