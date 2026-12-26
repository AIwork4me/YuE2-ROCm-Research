#!/usr/bin/env python3
"""Secret / sensitive-content scan over the v1.5 public evidence before publishing."""
import argparse, json, re, sys
from pathlib import Path

PATTERNS = {
    "github_token": r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}",
    "hf_token": r"hf_[A-Za-z0-9]{20,}",
    "aws_key": r"AKIA[0-9A-Z]{16}",
    "private_key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "openai_key": r"sk-[A-Za-z0-9]{20,}",
    "password_assign": r"(?i)(password|passwd|secret)\s*[:=]\s*['\"][^'\"]{8,}['\"]",
}
ALLOW_HINTS = ["EXAMPLE", "example", "redacted", "REDACTED", "dummy", "placeholder"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    hits = []
    scanned = 0
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if p.name in ("MANIFEST_SHA256.txt", "PUBLICATION_MANIFEST.json", "REMOTE_VERIFICATION.json", "v15_secret_scan.py", "v15_secret_scan_report.json"):
            continue
        if "__pycache__" in p.parts or p.suffix in (".pyc", ".npy", ".npz", ".flac", ".wav", ".mp3"):
            continue
        if p.stat().st_size > 20 * 1024 * 1024:
            continue
        try:
            text = p.read_text(errors="ignore")
        except Exception:
            continue
        scanned += 1
        for name, pat in PATTERNS.items():
            for m in re.finditer(pat, text):
                frag = text[max(0, m.start() - 40): m.end() + 40].replace("\n", " ")[:200]
                hits.append({"file": str(p.relative_to(root)), "type": name, "fragment": frag})
    rep = {"schema": "yue2-v15-secret-scan/1", "scanned_text_files": scanned,
           "n_hits": len(hits), "hits": hits[:50],
           "verdict": "PASS" if not hits else "REVIEW"}
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({"scanned": scanned, "n_hits": len(hits), "verdict": rep["verdict"]}))
    return 0 if not hits else 3


if __name__ == "__main__":
    sys.exit(main())
