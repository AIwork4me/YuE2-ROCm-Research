#!/usr/bin/env python3
"""Strict B-only remote verification from GitHub bytes at a fixed commit SHA.

Materializes a clean checkout of the campaign subtree through the GitHub REST
Data API (no local state, no audio, no A/R data), compares every remote byte
with the committed tree blob, runs the independent B-only validator and
recompute on the clean checkout, and writes a sanitized receipt.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, shutil, subprocess, sys, tempfile, time
from pathlib import Path
Q = Path(__file__).resolve().parents[1]
REPO = Q.parents[2]
D_REL = __import__("os").environ.get("YUE2_CAMPAIGN_REL", "execution-v1.2/int8-only")
BRANCH = "validation/yue2-int8-blog-w7900"
sys.path.insert(0, str(Q / "scripts"))
import github_api_sync as ghs
from remote_readback import readback_repo_path, remote_branch_sha

def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

def jsonl(p: Path):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]

def csvrows(p: Path):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", default=None)
    ap.add_argument("--branch", default=BRANCH)
    ap.add_argument("--out", type=Path, default=None,
                    help="default: campaign REMOTE_VERIFICATION_B.json")
    ap.add_argument("--keep-clean", action="store_true")
    ap.add_argument("--mode", choices=["PARTIAL","FINAL"], default="FINAL")
    args = ap.parse_args()
    remote_sha = remote_branch_sha(args.branch)
    if args.commit and args.commit != remote_sha:
        raise SystemExit(f"requested commit {args.commit} != remote branch head {remote_sha}")
    commit = remote_sha
    q_rel = str(Q.resolve().relative_to(REPO.resolve()))
    d_rel = f"{q_rel}/{D_REL}"
    out = args.out or (Q / D_REL / "REMOTE_VERIFICATION_B.json")
    commit_sha, tree_sha, entries = ghs.tree_of(commit=commit)
    d_entries = {p: e for p, e in entries.items() if p.startswith(d_rel + "/")}
    if not d_entries:
        raise SystemExit(f"campaign subtree missing in commit: {d_rel}")
    clean_parent = Path(tempfile.mkdtemp(prefix=f"yue2_b_verify_{commit[:12]}_", dir="/tmp/opencode"))
    clean = clean_parent / "checkout"
    clean.mkdir(parents=True)
    file_receipts = []; all_match = True
    for path, e in sorted(d_entries.items()):
        rel = path[len(d_rel) + 1:]
        blob = ghs.api(f"/repos/{ghs.REPO}/git/blobs/{e['sha']}", raw=True)
        remote = readback_repo_path(path, commit)
        lsha, rsha = sha(blob), sha(remote)
        ok = (lsha == rsha)
        all_match = all_match and ok
        target = clean / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if e.get("mode") == "120000":
            os.symlink(blob.decode(), target)
        else:
            target.write_bytes(blob)
        file_receipts.append({"path": rel, "sha256": lsha, "remote_sha256": rsha,
                              "bytes": len(remote), "match": ok})
    clean_d = clean / d_rel
    vp = subprocess.run([sys.executable, str(Q / "scripts" / "validate_public_B.py"),
                         "--root", str(clean_d), "--mode", args.mode],
                        cwd=clean, capture_output=True, text=True, timeout=600)
    try: validation = json.loads(vp.stdout)
    except Exception: validation = {"passed": False, "errors": ["validator did not emit JSON: " + (vp.stderr or vp.stdout)[-1000:]]}
    rp = subprocess.run([sys.executable, str(Q / "analysis" / "recompute_public_B.py"),
                         "--root", str(clean_d), "--mode", args.mode],
                        cwd=clean, capture_output=True, text=True, timeout=600)
    try: recompute = json.loads(rp.stdout)
    except Exception: recompute = {"passed": False, "errors": ["recompute did not emit JSON: " + (rp.stderr or rp.stdout)[-1000:]]}
    errs = []
    plan = csvrows(clean_d / "protocol" / "wsb_slots_B_384.csv")
    expected = {f"B_p{int(r['prompt_index']):03d}_c{int(r['candidate_index'])}": r for r in plan}
    gen_rows = jsonl(clean_d / "generation_runs_B.jsonl")
    gen = {r["slot_id"]: r for r in gen_rows}
    if args.mode == "FINAL":
        if set(gen) != set(expected) or len(gen_rows) != 384:
            errs.append(f"generation slot set != exact 384 roster: gen={len(gen)} rows={len(gen_rows)}")
    else:
        if set(gen) - set(expected):
            errs.append("generation contains slots outside B roster")
        if any(r.get("arm") != "B" for r in gen_rows):
            errs.append("non-B generation row present")
    fps = {r.get("formal_config_fingerprint") for r in gen_rows}
    if len(fps) != 1 or None in fps:
        errs.append(f"formal config fingerprint not unique/non-null: {sorted(map(str, fps))[:4]}")
    rfps = {r.get("runtime_fingerprint") for r in gen_rows}
    if len(rfps) != 1 or None in rfps:
        errs.append(f"runtime_fingerprint not unique/non-null: {sorted(map(str, rfps))[:4]}")
    rf_path = clean_d / "RUNTIME_FINGERPRINT.json"
    if rf_path.is_file():
        rf = json.loads(rf_path.read_text())
        if rf.get("fingerprint_sha256") not in rfps:
            errs.append("published RUNTIME_FINGERPRINT.json does not match generation runtime_fingerprint")
    else:
        errs.append("RUNTIME_FINGERPRINT.json missing")
    cand_rows = csvrows(clean_d / "candidate_scores_B.csv")
    cand = {r["slot_id"]: r for r in cand_rows}
    asr_rows = jsonl(clean_d / "asr_repeats_B.jsonl")
    mres = jsonl(clean_d / "metric_results_B.jsonl")
    if args.mode == "FINAL":
        if len(cand) != 384 or any(r.get("status") not in ("complete",) for r in cand_rows):
            errs.append("candidate table not 384 complete")
    else:
        if len(cand) != 384:
            errs.append(f"candidate table rows {len(cand)} != 384")
    for sid, r in expected.items():
        g = gen.get(sid); c = cand.get(sid)
        if not g or not c:
            if args.mode == "FINAL":
                errs.append(f"missing gen/candidate {sid}")
            continue
        if int(g.get("seed", -1)) != int(r["seed"]) or int(c.get("seed", -1)) != int(r["seed"]):
            errs.append(f"seed binding mismatch {sid}")
        flac = ((g.get("audio") or {}).get("flac_sha256"))
        if not flac or c.get("audio_sha256") != flac:
            errs.append(f"audio hash binding mismatch {sid}")
    asr_by = {}; backends = set()
    for r in asr_rows:
        key = (int(r["prompt_index"]), int(r["candidate_index"]))
        asr_by.setdefault(key, []).append(r)
        backends.add(r.get("asr_backend"))
        c = cand.get(r["slot_id"])
        if not c or r.get("audio_sha256") != c.get("audio_sha256"):
            errs.append(f"ASR audio binding mismatch {r.get('slot_id')}")
        if int(r.get("repeat_index", -1)) not in (0, 1, 2, 3):
            errs.append(f"ASR repeat index invalid {r.get('slot_id')}:{r.get('repeat_index')}")
        if r.get("runtime_fingerprint") not in rfps:
            errs.append(f"ASR runtime_fingerprint mismatch {r.get('slot_id')}")
    if args.mode == "FINAL":
        for i in range(192):
            for j in (0, 1):
                rows = asr_by.get((i, j), [])
                if sorted(int(x.get("repeat_index", -1)) for x in rows) != [0, 1, 2, 3]:
                    errs.append(f"ASR repeats incomplete for p{i:03d}_c{j}")
    if args.mode == "FINAL" and (len(backends) != 1 or None in backends):
        errs.append(f"cross-backend or missing ASR backend in primary table: {sorted(map(str, backends))}")
    for r in mres:
        sid = r.get("slot_id"); c = cand.get(sid)
        if not c or r.get("audio_sha256") != c.get("audio_sha256"):
            errs.append(f"metric audio binding mismatch {sid}:{r.get('metric')}")
        if r.get("runtime_fingerprint") not in rfps:
            errs.append(f"metric runtime_fingerprint mismatch {sid}:{r.get('metric')}")
        if r.get("metric") == "PER" and r.get("asr_backend") not in backends:
            errs.append(f"PER metric ASR backend mismatch {sid}")
    sel = csvrows(clean_d / "selected_192_B.csv")
    if args.mode == "FINAL":
        if len(sel) != 192 or {int(r["prompt_index"]) for r in sel} != set(range(192)):
            errs.append(f"selected rows not exactly 192 prompts: {len(sel)}")
    exact_ok = not errs
    passed = bool(all_match and validation.get("passed") and recompute.get("passed") and exact_ok)
    core = {"schema": "yue2-qual-b-only-remote-verification/1",
            "verified_utc": utcnow(), "remote_branch": args.branch,
            "campaign": D_REL,
            "data_commit": commit, "remote_ref_sha": remote_sha,
            "tree_sha": tree_sha,
            "all_files_match": all_match, "files_checked": len(file_receipts),
            "file_sha256": file_receipts,
            "clean_checkout": "fresh temporary directory materialized via GitHub Data API at exact commit; no local audio/state/A-R data",
            "mode": args.mode, "expected_B_slots": 384, "formal_valid_B_slots": len(gen),
            "candidate_slots_complete": len(cand), "asr_repeats": len(asr_rows),
            "metric_results": len(mres), "selected_B": len(sel),
            "asr_backends": sorted(x for x in backends if x is not None),
            "unique_formal_config_fingerprints": sorted(x for x in fps if x),
            "unique_runtime_fingerprints": sorted(x for x in rfps if x),
            "exact_binding_errors": errs[:100],
            "validation_passed": bool(validation.get("passed")),
            "validation_counts": validation.get("counts", {}),
            "recompute_passed": bool(recompute.get("passed")),
            "recompute_counts": recompute.get("counts", {}),
            "recompute_aggregates": recompute.get("aggregates", {}),
            "passed": passed}
    core["receipt_sha256"] = sha(json.dumps(core, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode())
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(core, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(out)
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
    import os
    raise SystemExit(main())
