#!/usr/bin/env python3
"""F12 remote (clean-clone) verification of the published v1.5 evidence.

Usage: python3 v15_remote_verify.py --clone /tmp/v15_remote_clone --sha <commit> --out /path/REMOTE_VERIFICATION.json
Reads only the freshly cloned tree; never the working tree.
"""
import argparse, csv, hashlib, json, re, subprocess, sys, time
from pathlib import Path

REPO_REL = "research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification"
MANIFEST_SKIP = {"MANIFEST_SHA256.txt", "PUBLICATION_MANIFEST.json", "REMOTE_VERIFICATION.json"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clone", required=True)
    ap.add_argument("--sha", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    clone = Path(a.clone).resolve()
    E = clone / REPO_REL
    out = {"schema": "yue2-v15-remote-verification/1",
           "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "clone": str(clone), "expected_sha": a.sha, "repo": "https://github.com/AIwork4me/YuE2-ROCm-Research"}
    errors = []

    def run(cmd):
        p = subprocess.run(cmd, cwd=clone, capture_output=True, text=True)
        return p.returncode, p.stdout.strip(), p.stderr.strip()

    rc, head, _ = run(["git", "rev-parse", "HEAD"])
    out["clone_head"] = head
    out["head_matches_sha"] = (head == a.sha)
    if head != a.sha: errors.append(f"clone head {head} != expected {a.sha}")
    rc, log1, _ = run(["git", "log", "-1", "--format=%H %s"])
    out["commit_subject"] = log1

    # 1) manifest verification
    mpath = E / "MANIFEST_SHA256.txt"
    entries = []
    for line in mpath.read_text().splitlines():
        if not line.strip(): continue
        want, rel = line.split("  ", 1)
        entries.append((want, rel))
    bad_path = []; missing = []; mismatch = []
    for want, rel in entries:
        if rel.startswith("/") or ".." in Path(rel).parts or not rel.startswith(REPO_REL + "/"):
            bad_path.append(rel); continue
        p = clone / rel
        if not p.is_file(): missing.append(rel); continue
        got = sha(p)
        if got != want: mismatch.append({"path": rel, "want": want, "got": got})
    out["manifest"] = {"entries": len(entries), "bad_path": bad_path[:20], "missing": missing[:20],
                        "mismatch": mismatch[:20], "n_missing": len(missing), "n_mismatch": len(mismatch),
                        "n_bad_path": len(bad_path)}
    if bad_path or missing or mismatch: errors.append("manifest verification failed")

    # path-level checks
    depth_ok = all(len(Path(rel).parts) == len(Path(REPO_REL).parts) + len(Path(rel).relative_to(REPO_REL).parts) for _, rel in entries)
    out["path_depth_ok"] = depth_ok

    # 2) files present in clone E but not in manifest (optional files)
    manifest_set = {str(Path(rel).relative_to(REPO_REL)) for _, rel in entries}
    actual = set()
    for p in E.rglob("*"):
        if p.is_file() and p.name not in MANIFEST_SKIP and "__pycache__" not in p.parts and p.suffix != ".pyc":
            actual.add(str(p.relative_to(E)))
    out["extra_files_not_in_manifest"] = sorted(actual - manifest_set)[:50]
    out["n_extra"] = len(actual - manifest_set)
    out["manifest_missing_from_clone_files"] = sorted(manifest_set - actual)[:20]

    # 3) independent CPU recompute from cloned raw ledgers
    out_dir = Path("/tmp/v15_remote_recompute")
    out_dir.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, str(E / "scripts" / "v15_independent_recompute.py"),
                        "--root", str(E), "--outdir", str(out_dir),
                        "--languages", str(E.parent.parent / "execution-v1.4" / "rx7900xtx-wsl2-int8-only" / "protocol" / "targets_languages.json"),
                        "--slots", str(E.parent.parent / "execution-v1.4" / "rx7900xtx-wsl2-int8-only" / "protocol" / "wsb_slots_B_384.csv"),
                        "--allow-partial"], capture_output=True, text=True)
    out["recompute_rc"] = r.returncode
    out["recompute_stderr_tail"] = r.stderr[-500:]
    rec = json.loads((out_dir / "INDEPENDENT_RECOMPUTE.json").read_text())
    pub = json.loads((E / "INDEPENDENT_RECOMPUTE.json").read_text())
    same = (rec.get("aggregates") == pub.get("aggregates") and rec.get("counts") == pub.get("counts"))
    out["recompute"] = {"verdict": rec.get("verdict"), "n_errors": rec.get("n_errors"),
                         "counts": rec.get("counts"), "aggregates_equal_published": same,
                         "errors_sample": rec.get("errors", [])[:10]}
    if rec.get("n_errors") != 0 or not same: errors.append("independent recompute mismatch")

    # 4) denominators / identity
    cnt = rec.get("counts", {})
    checks = {
        "candidates_384": cnt.get("candidate_rows") == 384,
        "asr_repeats_1536": cnt.get("asr_repeats") == 1536,
        "metric_rows_1536": cnt.get("metric_rows") == 1536,
        "selected_192": cnt.get("selected_rows") == 192,
        "q3o_rows_0_honest": cnt.get("q3o_rows", 0) == 0,
    }
    out["denominator_checks"] = checks
    if not all(checks.values()): errors.append("denominator check failed")

    # 5) markdown relative link check
    broken = []; n_links = 0
    for md in E.rglob("*.md"):
        text = md.read_text(errors="ignore")
        for m in re.finditer(r"\[[^\]]*\]\(([^)#\s]+)(?:#[^)]*)?\)", text):
            t = m.group(1).strip("<>")
            if t.startswith(("http:", "https:", "mailto:", "data:")): continue
            n_links += 1
            tgt = (md.parent / t).resolve()
            # allow references to E root-relative paths as relative to E
            alt = (E / t).resolve()
            if not tgt.exists() and not alt.exists():
                broken.append({"md": str(md.relative_to(E)), "target": t})
    out["doc_links"] = {"n_relative_links": n_links, "n_broken": len(broken), "broken_sample": broken[:30]}

    # 6) gate consistency
    try:
        fa = json.loads((E / "FINAL_ACCEPTANCE.json").read_text())
        gates = fa.get("gate_status") or {k: (v.get("status") if isinstance(v, dict) else v) for k, v in fa.get("gates", {}).items()}
        out["gates"] = gates
        from collections import Counter
        out["gate_counts"] = dict(Counter(str(v) for v in gates.values()))
    except Exception as e:
        out["gate_read_error"] = str(e)
        errors.append("FINAL_ACCEPTANCE unreadable")

    out["errors"] = errors
    out["verdict"] = "PASS" if not errors else "FAIL"
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"verdict": out["verdict"], "head_matches_sha": out["head_matches_sha"],
                      "manifest": out["manifest"], "recompute": out["recompute"].get("verdict"),
                      "n_errors": len(errors), "n_extra": out["n_extra"],
                      "doc_links": out["doc_links"], "gates": out.get("gates")}, indent=1)[:3000])
    return 0 if not errors else 2


if __name__ == "__main__":
    sys.exit(main())
