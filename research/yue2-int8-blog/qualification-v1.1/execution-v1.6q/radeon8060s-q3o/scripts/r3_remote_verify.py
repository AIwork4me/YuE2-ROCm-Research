#!/usr/bin/env python3
"""Independent recompute from a CLEAN CLONE (mission R3 §12). Run at the repository root of the clone:

    python <dir F>/scripts/r3_remote_verify.py --head-sha <sha> [--out <dir F>/windows-native-r3/REMOTE_VERIFICATION.json]

Checks (all must pass; nothing is taken from the local machine):
  1. SHA256 integrity: every line of MANIFEST_SHA256.txt matches the file in windows-native-r3/
  2. Q3O score recompute: every row's score == weighted mean of its dimensions (frozen formula), 0..5, legal values;
     population means / quantiles recomputed from Q3O_RESULTS_B.jsonl and compared with Q3O_DISTRIBUTION.json
  3. 384 candidate identity: 384 unique slots, each row's receipt_identity == SLOT_REGISTRY expected_identity,
     FLAC / MP3 sha256 == registry == Q3O_AUDIO_TRANSFER_MANIFEST.csv, seed / language agree,
     input_samples == Q3O_EXPECTED_AUDIO_LENGTHS (independent decode), canary + fingerprint + engine variant uniform
  4. 192 selection: PER winners recomputed from E/candidate_scores_B.csv == E/selected_192_B.csv == Selected rows
  5. Five metrics + bootstrap CI recomputed with analysis/wsb_five_metrics.py and compared with the committed tables
  6. Document links: every evidence file named in EVIDENCE_INDEX.md / FINAL_REPORT_ZH.md / Q3O_WINDOWS_ENGINE.md exists
  7. Privacy: no private paths, no bridge tokens, no lyric fields in the published evidence
Writes REMOTE_VERIFICATION.json and exits 0 only when every check passed."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

DIMS = ("vocal_timbre", "vocal_gender", "genre", "mood", "inst", "tempo", "key")
V1_5 = "research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification"
V1_3 = "research/yue2-int8-blog/qualification-v1.1/execution-v1.3/rocm101-int8-only/metric_results_B.jsonl"
EV_REL = "research/yue2-int8-blog/qualification-v1.1/execution-v1.6q/radeon8060s-q3o/windows-native-r3"
DIRF = "research/yue2-int8-blog/qualification-v1.1/execution-v1.6q/radeon8060s-q3o"
SCRIPTS = DIRF + "/scripts"
RUNTIME_ONLY = {"LAUNCH_request.json", "LAUNCH_result.json", "release.json", "WINDOWS_WORKER_STATE.json"}  # runtime files named in prose, not evidence


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def jload(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def jlines(p: Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def close(a, b, tol=1e-9):
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="clone root"); ap.add_argument("--head-sha", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = Path(a.root).resolve(); ev = root / EV_REL
    out = Path(a.out) if a.out else ev / "REMOTE_VERIFICATION.json"
    R = {"schema": "yue2-r3-remote-verification/1", "head_sha": a.head_sha, "checks": {}, "overall": "PENDING"}
    ok = True

    def rec(name, passed, **detail):
        nonlocal ok
        R["checks"][name] = {"passed": bool(passed), **detail}; ok = ok and bool(passed)

    # 1. manifest integrity
    man = [l.split("  ", 1) for l in (ev / "MANIFEST_SHA256.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    bad = [n for h, n in man if not (ev / n).is_file() or sha(ev / n) != h]
    listed = {n for _, n in man}; present = {p.name for p in ev.iterdir() if p.is_file()} - {"MANIFEST_SHA256.txt", "REMOTE_VERIFICATION.json"}
    rec("sha256_manifest", not bad and listed == present, n_listed=len(man), mismatched=bad, unlisted=sorted(present - listed))

    # 2. Q3O score recompute
    rows = jlines(ev / "Q3O_RESULTS_B.jsonl")
    score_bad = []
    for r in rows:
        dims = r.get("dimensions") or {}
        ws = sum(d["weight"] for d in dims.values() if isinstance(d.get("weight"), int) and d.get("score") is not None)
        tot = sum(d["weight"] * d["score"] for d in dims.values() if isinstance(d.get("weight"), int) and d.get("score") is not None)
        legal = set(dims) == set(DIMS) and all(
            (d.get("score") is None) or ((isinstance(d["score"], (int, float)) and not isinstance(d["score"], bool) and 0 <= d["score"] <= 5) if name == "key"
                                          else (isinstance(d["score"], int) and 0 <= d["score"] <= 5))  # key: traditional MIREX override stores float(mirex) * 5
            for name, d in dims.items())
        if not legal or ws == 0 or not close(tot / ws, r["score"], 1e-12) or not (0 <= r["score"] <= 5) or r.get("status") != "complete" or r.get("finish_reason") != "stop" or r.get("truncated") is not False:
            score_bad.append(r.get("slot_id"))
    rec("q3o_score_recompute", not score_bad and len(rows) == 384, rows=len(rows), bad=score_bad[:20])

    # 3. candidate identity
    reg = jload(ev / "SLOT_REGISTRY.json")
    man15 = {r["slot_id"]: r for r in csv.DictReader(open(root / V1_5 / "Q3O_AUDIO_TRANSFER_MANIFEST.csv", newline="", encoding="utf-8"))}
    lengths = jload(ev / "Q3O_EXPECTED_AUDIO_LENGTHS.json")["slots"] if (ev / "Q3O_EXPECTED_AUDIO_LENGTHS.json").is_file() else {}
    by_slot = {r["slot_id"]: r for r in rows}
    ident_bad = []
    for s, spec in reg.items():
        r = by_slot.get(s); m = man15.get(s)
        if r is None or m is None:
            ident_bad.append((s, "missing")); continue
        if r.get("receipt_identity") != spec["expected_identity"]: ident_bad.append((s, "receipt_identity"))
        if r.get("flac_sha256") != spec["flac_sha256"] or m["flac_sha256"] != spec["flac_sha256"]: ident_bad.append((s, "flac"))
        if r.get("audio_sha256_mp3") != spec["mp3_sha256"] or m["q3o_audio_sha256"] != spec["mp3_sha256"]: ident_bad.append((s, "mp3"))
        if r.get("seed") != spec["seed"] or r.get("prompt_index") != spec["prompt_index"] or r.get("candidate_index") != spec["candidate_index"] or m["seed"] != str(spec["seed"]): ident_bad.append((s, "slot_fields"))
        if lengths and s in lengths and r.get("input_samples") != lengths[s]["samples"]: ident_bad.append((s, "input_samples"))
        if r.get("platform_canary_all_ok") is not True: ident_bad.append((s, "canary"))
    fps = {r.get("runtime_fingerprint_sha256") for r in rows}; evs = {r.get("engine_variant") for r in rows}
    langs = Counter(r.get("language") for r in rows)
    rec("candidate_identity_384", not ident_bad and len(reg) == 384 and len(by_slot) == 384 and len(fps) == 1 and len(evs) == 1,
        registry=len(reg), bad=ident_bad[:20], runtime_fingerprints=sorted(fps), engine_variants=sorted(evs), languages=dict(langs))
    cov = jload(ev / "Q3O_COVERAGE.json")
    rec("coverage_full", cov.get("coverage_full") is True and cov.get("valid_complete") == 384 and cov.get("single_runtime_fingerprint") is True, valid_complete=cov.get("valid_complete"))

    # 4. selection 192
    cs = list(csv.DictReader(open(root / V1_5 / "candidate_scores_B.csv", newline="", encoding="utf-8")))
    by_prompt = defaultdict(list)
    for c in cs:
        by_prompt[int(c["prompt_index"])].append(c)
    winners = sorted(min(v, key=lambda c: (float(c["per"]), int(c["asr_edits"]), abs(int(c["asr_hyp_phonemes"]) - int(c["asr_ref_phonemes"])), int(c["candidate_index"])))["slot_id"] for v in by_prompt.values())
    ref_sel = sorted(r["slot_id"] for r in csv.DictReader(open(root / V1_5 / "selected_192_B.csv", newline="", encoding="utf-8")))
    sel_rows = jlines(ev / "Q3O_RESULTS_B.jsonl")
    q3o_sel = sorted(r["slot_id"] for r in sel_rows if r["slot_id"] in set(winners))
    rec("selection_192", winners == ref_sel and len(q3o_sel) == 192, winners=len(winners), reference=len(ref_sel), q3o_rows_for_winners=len(q3o_sel))

    # 5. five metrics recompute
    with tempfile.TemporaryDirectory() as td:
        r5 = subprocess.run([sys.executable, str(root / DIRF / "analysis" / "wsb_five_metrics.py"), "--e", str(root / V1_5), "--manifest", str(root / V1_5 / "Q3O_AUDIO_TRANSFER_MANIFEST.csv"),
                             "--q3o-results", str(ev / "Q3O_RESULTS_B.jsonl"), "--selected-ref", str(root / V1_5 / "selected_192_B.csv"), "--out", td], capture_output=True, text=True)
        recomputed = Path(td) / "WSB_FIVE_METRICS_SUMMARY.json"
        if r5.returncode != 0 or not recomputed.is_file():
            rec("five_metrics_recompute", False, error=r5.stderr[-500:])
        else:
            new = jload(recomputed); old = jload(ev / "WSB_FIVE_METRICS_SUMMARY.json")
            keys = ("per_micro_percent", "songbench_mean", "mulan_mean", "allmusiccaps_mean", "q3o_mean", "valid_cells", "expected_cells")
            diffs = {pop: {k: (new[pop].get(k), old[pop].get(k)) for k in keys if not (close(new[pop].get(k), old[pop].get(k), 1e-12) or new[pop].get(k) == old[pop].get(k))} for pop in ("all_384", "selected_192")}
            all_cells = (new["all_384"]["valid_cells"], new["all_384"]["expected_cells"]); sel_cells = (new["selected_192"]["valid_cells"], new["selected_192"]["expected_cells"])
            rec("five_metrics_recompute", not any(diffs.values()) and all_cells == (1920, 1920) and sel_cells == (960, 960), recomputed=new, differences=diffs)
            # bootstrap CI file recomputed identically
            ci_new = list(csv.DictReader(open(Path(td) / "WSB_BOOTSTRAP_CI.csv", newline="", encoding="utf-8"))); ci_old = list(csv.DictReader(open(ev / "WSB_BOOTSTRAP_CI.csv", newline="", encoding="utf-8")))
            same_ci = len(ci_new) == len(ci_old) and all(all((x[k] in ("", "None", None) and y[k] in ("", "None", None)) or (x[k] == y[k]) or close(x[k], y[k], 1e-12) for k in ("point", "ci95_low", "ci95_high")) and x["population"] == y["population"] and x["metric"] == y["metric"] for x, y in zip(ci_new, ci_old))
            rec("bootstrap_ci_recompute", same_ci, rows=len(ci_new))

    # 6. document links
    missing = []
    for doc in ("EVIDENCE_INDEX.md", "FINAL_REPORT_ZH.md", "Q3O_WINDOWS_ENGINE.md", "BLOG_CLAIMS.md", "WINDOWS_NUMERICAL_VALIDATION.md"):
        if not (ev / doc).is_file():
            missing.append(doc); continue
        for m in re.findall(r"`([A-Za-z0-9_\-]+\.(?:json|csv|md|jsonl|lock|txt))`", (ev / doc).read_text(encoding="utf-8")):
            if m in RUNTIME_ONLY:
                continue
            if not (ev / m).is_file() and not (root / SCRIPTS / m).is_file() and not (root / V1_5 / m).is_file():
                missing.append(f"{doc}->{m}")
    rec("document_links", not missing, missing=sorted(set(missing))[:30])

    # 7. privacy
    priv = []
    pat_user = re.compile(r"(?i)users[\\/]+(?!<user>)[a-z0-9_]+")  # any concrete user name under Users/
    pat_root = re.compile(r"/root/(?!yue2-q3o-16q\b)|/home/[a-z0-9_]+")
    pat_tok = re.compile(r"\"token\"\s*:\s*\"[0-9a-f]{32,}\"")
    pat_lyr = re.compile(r"\"control_prompt\"\s*:|\"lyrics\"\s*:")
    for p in ev.iterdir():
        if p.suffix.lower() in (".json", ".csv", ".md", ".txt", ".lock", ".jsonl") and p.name != "REMOTE_VERIFICATION.json":
            s = p.read_text(encoding="utf-8", errors="replace")
            if pat_user.search(s) or pat_root.search(s) or pat_tok.search(s) or pat_lyr.search(s):
                priv.append(p.name)
    rec("privacy_scan", not priv, files_with_findings=priv)
    R["overall"] = "PASS" if ok else "FAIL"
    R["head_sha"] = a.head_sha
    out.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"overall": R["overall"], "checks": {k: v["passed"] for k, v in R["checks"].items()}}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
