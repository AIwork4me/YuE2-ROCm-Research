#!/usr/bin/env python3
"""Strict B-only remote verification from GitHub bytes at a fixed commit SHA.

1. Fetch the pushed branch and extract a clean checkout of the exact commit
   into a fresh temporary directory.
2. For every B-only public file, read the remote bytes through the GitHub API
   at that fixed SHA and compare SHA-256 with the committed blob.
3. Run the clean checkout's independent B-only validator/recompute in FINAL
   mode (only public files, no A/R data, no local state).
4. Verify exact 384-slot equality, one common formal config fingerprint, audio
   hash chains and ASR repeat/backend bindings by re-reading the clean files.
5. Write a sanitized receipt with data commit SHA and self SHA-256.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

Q = Path(__file__).resolve().parents[1]
REPO = Q.parents[2]
D_REL = "execution-v1.2/int8-only"
BRANCH = "validation/yue2-int8-blog-w7900"
sys.path.insert(0, str(Q / "scripts"))
from remote_readback import readback_repo_path, remote_branch_sha  # noqa: E402


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def git(repo: Path, *args: str, binary: bool = False):
    p = subprocess.run(["git", *args], cwd=repo, capture_output=True,
                       text=not binary, timeout=180)
    if p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {(p.stderr if isinstance(p.stderr, str) else p.stderr.decode(errors='replace'))[-1000:]}")
    return p.stdout


def jsonl(p: Path):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def csvrows(p: Path):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=REPO)
    ap.add_argument("--commit", default=None,
                    help="expected data commit SHA; must equal current remote branch head")
    ap.add_argument("--branch", default=BRANCH)
    ap.add_argument("--out", type=Path, default=Q / "execution-v1.2" / "int8-only" / "REMOTE_VERIFICATION_B.json")
    ap.add_argument("--keep-clean", action="store_true")
    args = ap.parse_args()
    repo = args.repo.resolve()
    git(repo, "fetch", "-q", "origin", args.branch)
    remote_sha = remote_branch_sha(args.branch)
    if args.commit and args.commit != remote_sha:
        raise SystemExit(f"requested commit {args.commit} != remote branch head {remote_sha}")
    commit = remote_sha
    # commit objects must exist locally after fetch
    try:
        git(repo, "cat-file", "-e", f"{commit}^{{commit}}")
    except Exception:
        raise SystemExit(f"commit {commit} not found locally after fetch")
    q_rel = str(Q.resolve().relative_to(repo.resolve()))
    d_rel = f"{q_rel}/{D_REL}"
    clean_parent = Path(tempfile.mkdtemp(prefix=f"yue2_b_verify_{commit[:12]}_", dir="/tmp/opencode"))
    clean = clean_parent / "checkout"
    clean.mkdir()
    archive = clean_parent / "commit.tar"
    with archive.open("wb") as f:
        f.write(git(repo, "archive", "--format=tar", commit, binary=True))
    subprocess.run(["tar", "-xf", str(archive), "-C", str(clean)], check=True)
    archive.unlink()
    clean_d = clean / d_rel
    if not clean_d.is_dir():
        raise SystemExit(f"B-only directory missing in commit: {D_REL}")
    files = git(repo, "ls-tree", "-r", "--name-only", commit, "--", d_rel).splitlines()
    file_receipts = []
    all_match = True
    for path in sorted(files):
        if not path.startswith(d_rel + "/"):
            continue
        rel = path[len(d_rel) + 1:]
        local_bytes = git(repo, "show", f"{commit}:{path}", binary=True)
        committed = clean / path
        committed_bytes = committed.read_bytes()
        remote_bytes = readback_repo_path(path, commit)
        lsha, csha, rsha = sha(local_bytes), sha(committed_bytes), sha(remote_bytes)
        ok = (lsha == csha == rsha)
        all_match = all_match and ok
        file_receipts.append({"path": rel, "sha256": lsha, "remote_sha256": rsha,
                              "bytes": len(remote_bytes), "match": ok})
    # Clean-checkout public-only validation/recompute.
    vp = subprocess.run(
        [sys.executable, str(Q / "scripts" / "validate_public_B.py"),
         "--root", str(clean_d), "--mode", "FINAL"],
        cwd=clean, capture_output=True, text=True, timeout=600)
    try:
        validation = json.loads(vp.stdout)
    except Exception:
        validation = {"passed": False, "errors": ["validator did not emit JSON: " + (vp.stderr or vp.stdout)[-1000:]]}
    rp = subprocess.run(
        [sys.executable, str(Q / "analysis" / "recompute_public_B.py"),
         "--root", str(clean_d), "--mode", "FINAL"],
        cwd=clean, capture_output=True, text=True, timeout=600)
    try:
        recompute = json.loads(rp.stdout)
    except Exception:
        recompute = {"passed": False, "errors": ["recompute did not emit JSON: " + (rp.stderr or rp.stdout)[-1000:]]}
    # Independent exact-set and binding checks on clean bytes.
    errs = []
    plan = csvrows(clean_d / "protocol" / "wsb_slots_B_384.csv")
    expected = {f"B_p{int(r['prompt_index']):03d}_c{int(r['candidate_index'])}": r for r in plan}
    gen_rows = jsonl(clean_d / "generation_runs_B.jsonl")
    gen = {r["slot_id"]: r for r in gen_rows}
    if set(gen) != set(expected) or len(gen_rows) != 384:
        errs.append(f"generation slot set != exact 384 roster: gen={len(gen)} rows={len(gen_rows)}")
    fps = {r.get("formal_config_fingerprint") for r in gen_rows}
    if len(fps) != 1 or None in fps:
        errs.append(f"formal config fingerprint not unique/non-null: {sorted(map(str, fps))[:4]}")
    cand_rows = csvrows(clean_d / "candidate_scores_B.csv")
    cand = {r["slot_id"]: r for r in cand_rows}
    asr_rows = jsonl(clean_d / "asr_repeats_B.jsonl")
    mres = jsonl(clean_d / "metric_results_B.jsonl")
    if len(cand) != 384 or any(r.get("status") != "complete" for r in cand_rows):
        errs.append("candidate table not 384 complete")
    for sid, r in expected.items():
        g = gen.get(sid)
        c = cand.get(sid)
        if not g or not c:
            errs.append(f"missing gen/candidate {sid}")
            continue
        if int(g.get("seed", -1)) != int(r["seed"]) or int(c.get("seed", -1)) != int(r["seed"]):
            errs.append(f"seed binding mismatch {sid}")
        flac = ((g.get("audio") or {}).get("flac_sha256"))
        if not flac or c.get("audio_sha256") != flac:
            errs.append(f"audio hash binding mismatch {sid}")
    asr_by = {}
    backends = set()
    for r in asr_rows:
        key = (int(r["prompt_index"]), int(r["candidate_index"]))
        asr_by.setdefault(key, []).append(r)
        backends.add(r.get("asr_backend"))
        c = cand.get(r["slot_id"])
        if not c or r.get("audio_sha256") != c.get("audio_sha256"):
            errs.append(f"ASR audio binding mismatch {r.get('slot_id')}")
        if int(r.get("repeat_index", -1)) not in (0, 1, 2, 3):
            errs.append(f"ASR repeat index invalid {r.get('slot_id')}:{r.get('repeat_index')}")
        if c and c.get("slot_id") and r.get("slot_id") != c.get("slot_id"):
            errs.append(f"ASR slot mismatch {r.get('slot_id')}")
    for i in range(192):
        for j in (0, 1):
            rows = asr_by.get((i, j), [])
            if sorted(int(x.get("repeat_index", -1)) for x in rows) != [0, 1, 2, 3]:
                errs.append(f"ASR repeats incomplete for p{i:03d}_c{j}")
    if len(backends) != 1 or None in backends:
        errs.append(f"cross-backend or missing ASR backend in primary table: {sorted(map(str, backends))}")
    for r in mres:
        sid = r.get("slot_id")
        c = cand.get(sid)
        if not c or r.get("audio_sha256") != c.get("audio_sha256"):
            errs.append(f"metric audio binding mismatch {sid}:{r.get('metric')}")
        if r.get("metric") == "PER" and r.get("asr_backend") not in backends:
            errs.append(f"PER metric ASR backend mismatch {sid}")
        if r.get("asr_backend") and len(backends) == 1 and r.get("asr_backend") not in backends:
            errs.append(f"metric ASR backend mismatch {sid}")
    sel = csvrows(clean_d / "selected_192_B.csv")
    if len(sel) != 192 or {int(r["prompt_index"]) for r in sel} != set(range(192)):
        errs.append(f"selected rows not exactly 192 prompts: {len(sel)}")
    exact_ok = not errs
    passed = bool(all_match and validation.get("passed") and recompute.get("passed") and exact_ok)
    core = {
        "schema": "yue2-qual-b-only-remote-verification/1",
        "verified_utc": utcnow(),
        "remote_branch": args.branch,
        "data_commit": commit,
        "remote_ref_sha": remote_sha,
        "all_files_match": all_match,
        "files_checked": len(file_receipts),
        "file_sha256": file_receipts,
        "clean_checkout": "fresh temporary directory from exact commit; no local audio/state/A-R data",
        "expected_B_slots": 384,
        "formal_valid_B_slots": len(gen),
        "candidate_slots_complete": len(cand),
        "asr_repeats": len(asr_rows),
        "metric_results": len(mres),
        "selected_B": len(sel),
        "asr_backends": sorted(x for x in backends if x is not None),
        "unique_formal_config_fingerprints": sorted(x for x in fps if x),
        "exact_binding_errors": errs[:100],
        "validation_passed": bool(validation.get("passed")),
        "validation_counts": validation.get("counts", {}),
        "recompute_passed": bool(recompute.get("passed")),
        "recompute_counts": recompute.get("counts", {}),
        "recompute_aggregates": recompute.get("aggregates", {}),
        "passed": passed,
    }
    core["receipt_sha256"] = sha(json.dumps(core, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(core, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(args.out)
    if not args.keep_clean:
        shutil.rmtree(clean_parent, ignore_errors=True)
    print(json.dumps({"passed": passed, "data_commit": commit,
                      "receipt_sha256": core["receipt_sha256"],
                      "files_checked": len(file_receipts),
                      "errors": ([] if passed else (errs + validation.get("errors", []) +
                                                    recompute.get("errors", []))[:40])},
                     indent=2, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
