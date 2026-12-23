"""R2 regression tests: slot binding, fail-loud scoring, resume repair,
strict metric intersections and non-inferiority joint-PASS guard."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

Q = Path(__file__).resolve().parents[1]
P = Q / "protocol" / "wsb_slots.csv"


def load_script(name: str):
    path = Q / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def plan_rows():
    return list(csv.DictReader(P.open()))


def make_collect_fixture(root: Path, prompts=None, mutate=None):
    plan = plan_rows()
    if prompts is not None:
        plan = [r for r in plan if int(r["prompt_index"]) in set(prompts)]
    state = root / "state"
    (state / "ledger").mkdir(parents=True, exist_ok=True)
    scores = root / "scores"
    completed = []
    for r in plan:
        arm = r["arm"]; i = int(r["prompt_index"]); j = int(r["candidate_index"])
        seed = int(r["seed"])
        h = sha(f"flac:{arm}:{r['slot_id']}")
        completed.append({
            "arm": arm, "slot_id": r["slot_id"], "prompt_index": i,
            "candidate_index": j, "seed": seed, "status": "success",
            "flac_pcm24_sha256": h, "audio": {"flac_sha256": h, "frames": 96000},
            "runtime_identity": {"int8_enabled": arm == "B"},
        })
    if mutate == "duplicate_gen":
        completed.append(dict(completed[0]))
    (state / "ledger" / "completed.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in completed))
    for arm in ("A", "B"):
        ad = scores / arm
        ad.mkdir(parents=True, exist_ok=True)
        rows = []
        manifests = []
        for r in plan:
            if r["arm"] != arm:
                continue
            i = int(r["prompt_index"]); j = int(r["candidate_index"])
            seed = int(r["seed"])
            prepared = sha(f"prepared:{arm}:{r['slot_id']}")
            reps = [{"repeat": k, "per": 0.1, "edits": 10, "phonemes": ["x"] * 100}
                    for k in range(4)]
            metrics = {
                "per": {"status": "complete", "reference_phonemes": 100,
                        "edits": 10, "per": 0.1, "asr_repeats": reps},
                "songbench": {"status": "complete", "scores": {"Global Avg": 6.0}},
                "mulan": {"status": "complete", "scores": {"mulan": 0.5}},
                "allmusiccaps": {"status": "complete", "scores": {"allmusiccaps": 0.4}},
            }
            row = {"prompt_index": i, "candidate_index": j, "seed": seed,
                   "audio_sha256": prepared, "metrics": metrics}
            man = {"prompt_index": i, "candidate_index": j, "seed": seed,
                   "audio_sha256": prepared}
            if mutate == "wrong_seed" and i == 0 and j == 0:
                row["seed"] = seed + 1
            if mutate == "wrong_audio" and i == 0 and j == 0:
                man["audio_sha256"] = sha("other-audio")
            if mutate == "nonfinite" and i == 4 and j == 0:
                metrics["mulan"]["scores"]["mulan"] = float("nan")
            if mutate == "duplicate_row" and i == 0 and j == 0:
                rows.append(row)
            if mutate == "unknown" and i == 0 and j == 0:
                row["prompt_index"] = 999
            rows.append(row)
            manifests.append(man)
        (ad / "per_song.jsonl").write_text("".join(
            json.dumps(x, allow_nan=True) + "\n" for x in rows))
        (ad / "audio_manifest.jsonl").write_text("".join(
            json.dumps(x) + "\n" for x in manifests))
    return state, scores


def run_collect(state: Path, scores: Path, out: Path):
    return subprocess.run(
        [sys.executable, str(Q / "scripts" / "collect_scores.py"),
         "--state-root", str(state), "--scores-root", str(scores),
         "--out-root", str(out)], capture_output=True, text=True)


def test_collect_scores_three_digit_padding_and_768_roundtrip(tmp_path):
    state, scores = make_collect_fixture(tmp_path)
    out = tmp_path / "out"
    p = run_collect(state, scores, out)
    assert p.returncode == 0, p.stderr + p.stdout[-1000:]
    rows = list(csv.DictReader((out / "candidate_scores.csv").open()))
    plan = plan_rows()
    assert len(rows) == 768
    assert len({r["slot_id"] for r in rows}) == 768
    expected = {r["slot_id"] for r in plan}
    assert {r["slot_id"] for r in rows} == expected
    for i in (0, 4, 59, 99, 100, 191):
        assert any(r["slot_id"] == f"A_p{i:03d}_c0" for r in rows)
        assert any(r["slot_id"] == f"B_p{i:03d}_c1" for r in rows)
    # four completed metrics, no Q3O: candidate must remain partial, never 5/5
    assert all(r["status"] == "partial" for r in rows)
    assert all(r["q3o"] == "" for r in rows)
    # independent best-of-2 selection tie goes to candidate 0
    sel = list(csv.DictReader((out / "selected_192_A.csv").open()))
    assert len(sel) == 192
    assert {int(r["candidate_index"]) for r in sel} == {0}
    cov = list(csv.DictReader((out / "coverage.csv").open()))
    q = [r for r in cov if r["metric"] == "Q3O"]
    assert q and all(int(r["completed"]) == 0 and r["status"] == "PARTIAL" for r in q)


@pytest.mark.parametrize("mutation,needle", [
    ("duplicate_row", "duplicate scoring row"),
    ("unknown", "unknown plan row"),
    ("wrong_seed", "seed mismatch"),
    ("wrong_audio", "prepared audio hash mismatch"),
    ("nonfinite", "non-finite"),
])
def test_collect_scores_rejects_invalid_inputs(tmp_path, mutation, needle):
    state, scores = make_collect_fixture(tmp_path, prompts=range(192), mutate=mutation)
    out = tmp_path / "out"
    out.mkdir(parents=True, exist_ok=True)
    old = out / "candidate_scores.csv"
    old.write_text("OLD-VALID-TABLE\n")
    p = run_collect(state, scores, out)
    assert p.returncode != 0, mutation
    assert needle in (p.stderr + p.stdout), (mutation, p.stderr[-1000:])
    # invalid input must not replace an existing table
    assert old.read_text() == "OLD-VALID-TABLE\n"


def test_score_and_collect_nonzero_exit_writes_failure_and_fails(tmp_path):
    state = tmp_path / "state"
    cand = state / "candidates" / "A" / "A_p000_c0"
    cand.mkdir(parents=True)
    (cand / "result.json").write_text(json.dumps({"status": "complete"}))
    (cand / "request.json").write_text(json.dumps({"seed": 831001}))
    (cand / "audio.flac").write_bytes(b"fake-audio")
    fake = tmp_path / "fake_eval"
    fake.mkdir()
    (fake / "wsb_eval.py").write_text("import sys\nsys.exit(1)\n")
    scores = tmp_path / "scores"
    p = subprocess.run([
        sys.executable, str(Q / "scripts" / "score_and_collect.py"),
        "--state-root", str(state), "--scores-root", str(scores),
        "--eval-root", str(fake), "--arms", "A", "--no-collect",
        "--per-python", sys.executable, "--eval-python", sys.executable],
        capture_output=True, text=True)
    assert p.returncode != 0
    hist = [json.loads(x) for x in (scores / "scoring_failures.jsonl").read_text().splitlines() if x]
    reasons = {x["reason"] for x in hist}
    assert "nonzero_exit" in reasons
    assert "missing_or_empty_per_song" in reasons
    assert (scores / "run_failures.jsonl").is_file()


def test_score_and_collect_zero_exit_without_output_fails(tmp_path):
    state = tmp_path / "state"
    cand = state / "candidates" / "A" / "A_p000_c0"
    cand.mkdir(parents=True)
    (cand / "result.json").write_text(json.dumps({"status": "complete"}))
    (cand / "request.json").write_text(json.dumps({"seed": 831001}))
    (cand / "audio.flac").write_bytes(b"fake-audio")
    fake = tmp_path / "fake_eval"
    fake.mkdir()
    (fake / "wsb_eval.py").write_text("print('pretend success')\n")
    scores = tmp_path / "scores"
    p = subprocess.run([
        sys.executable, str(Q / "scripts" / "score_and_collect.py"),
        "--state-root", str(state), "--scores-root", str(scores),
        "--eval-root", str(fake), "--arms", "A", "--no-collect",
        "--per-python", sys.executable, "--eval-python", sys.executable],
        capture_output=True, text=True)
    assert p.returncode != 0
    hist = [json.loads(x) for x in (scores / "scoring_failures.jsonl").read_text().splitlines() if x]
    assert any(x["reason"] == "missing_or_empty_per_song" for x in hist)


def test_bootstrap_q3o_single_pair_cannot_joint_pass(tmp_path):
    targets = json.loads((Q / "protocol" / "targets_languages.json").read_text())
    langs = {int(r["prompt_index"]): r["lang"] for r in targets}
    rows = []
    for arm in ("A", "B"):
        for i in range(192):
            for j in (0, 1):
                q3o = 0.8 if (i == 0 and j == 0) else ""
                rows.append({
                    "arm": arm, "prompt_index": i, "candidate_index": j,
                    "seed": (831001, 831019)[j] + i,
                    "slot_id": f"{arm}_p{i:03d}_c{j}",
                    "audio_sha256": sha(f"audio:{arm}:{i}:{j}"),
                    "per": 0.1, "asr_edits": 10, "asr_ref_phonemes": 100,
                    "songbench": 6.0, "mulan": 0.5, "allmusiccaps": 0.4,
                    "q3o": q3o, "selected": "True" if j == 0 else "False",
                    "status": "complete" if q3o != "" else "partial",
                })
    scores = tmp_path / "scores"; scores.mkdir()
    cols = list(rows[0])
    with (scores / "candidate_scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    out = tmp_path / "boot.json"
    p = subprocess.run([
        sys.executable, str(Q / "analysis" / "bootstrap_paired.py"),
        "--scoring-root", str(scores), "--out", str(out),
        "--resamples", "200", "--seed", "74074"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    d = json.loads(out.read_text())
    assert d["metrics"]["q3o"]["paired_prompt_count"] == 1
    assert d["metrics"]["songbench"]["paired_prompt_count"] == 192
    assert d["noninferiority_reference"]["q3o"]["complete"] is False
    assert d["noninferiority_reference"]["q3o"]["passed"] is None
    assert d["all_five_joint_pass"] is False
    assert d["all_five_joint_status"] == "INCOMPLETE"


def test_wsb_reconcile_promotes_partial_and_appends_missing_ledger(tmp_path):
    mod = load_script("run_wsb_full.py")
    state = tmp_path / "state"; ledger = state / "ledger"
    ledger.mkdir(parents=True)
    def write_cand(d, arm, slot, i, j, seed):
        d.mkdir(parents=True, exist_ok=True)
        (d / "result.json").write_text(json.dumps({"status": "complete"}))
        (d / "public_record.json").write_text(json.dumps({
            "schema": "yue2-qual-wsb-generation-record/1", "status": "success",
            "arm": arm, "slot_id": slot, "prompt_index": i, "candidate_index": j,
            "seed": seed, "audio": {"flac_sha256": sha(slot)},
            "flac_pcm24_sha256": sha(slot)}))
    write_cand(state / "candidates" / "A" / "A_p000_c0", "A", "A_p000_c0", 0, 0, 831001)
    write_cand(state / "candidates" / "B" / "B_p000_c1.partial", "B", "B_p000_c1", 0, 1, 831020)
    n = mod.reconcile_completed(state, ledger)
    assert n == 2
    assert not (state / "candidates" / "B" / "B_p000_c1.partial").exists()
    assert (state / "candidates" / "B" / "B_p000_c1" / "public_record.json").is_file()
    lines = [json.loads(x) for x in (ledger / "completed.jsonl").read_text().splitlines()]
    assert len(lines) == 2
    assert mod.reconcile_completed(state, ledger) == 2
    assert len((ledger / "completed.jsonl").read_text().splitlines()) == 2


def test_int8_isa_classifier_real_disassembly_and_synthetic_controls():
    mod = load_script("inspect_int8_isa.py")
    static = json.loads((Q / "evidence/isa/static_isa.json").read_text())
    b = (Q / "evidence/isa/B_int8_gemv.disasm.txt").read_text()
    rec = mod.classify(b, static["B_int8_gemv"]["symbol"])
    assert rec["static_dot4"] == 16
    assert rec["static_wmma_int8"] == 0
    assert rec["histogram"] == {"v_dot4_i32_i8": 16}
    w = (Q / "evidence/isa/wmma_probe_gfx1100.disasm.txt").read_text()
    sym = "_ZN12_GLOBAL__N_122probe_wmma_gemv_kernelEPKaS1_PKfS3_P14__hip_bfloat16ii"
    wrec = mod.classify(w, sym)
    assert wrec["static_dot4"] == 0
    assert wrec["static_wmma_int8"] == 8
    assert wrec["histogram"].get("v_wmma_i32_16x16x16_iu8") == 8
    # Synthetic minimal controls (not device evidence).
    dot = "0000000000001000 <sym>:\n  1000: v_dot4_i32_i8 v1, v2, v3, v4\n"
    assert mod.classify(dot, "sym")["static_dot4"] == 1
    wm = "0000000000001000 <sym>:\n  1000: v_wmma_i32_16x16x16_iu8 v[0:7], v[8:11], v[12:15], v[0:7]\n"
    assert mod.classify(wm, "sym")["static_wmma_int8"] == 1
    with pytest.raises(ValueError):
        mod.classify("0000000000001000 <sym>:\n  1000: <unknown>\n", "sym")


def test_mechanism_entry_accepts_resume_flag():
    p = subprocess.run([sys.executable, str(Q / "scripts" / "run_mechanism.py"), "--help"],
                       capture_output=True, text=True)
    assert p.returncode == 0
    assert "--resume" in p.stdout


def test_publisher_local_remote_offline_and_crash_recovery(tmp_path):
    pubmod = load_script("publisher.py")
    origin = tmp_path / "origin.git"
    work = tmp_path / "work"
    subprocess.run(["git", "init", "--bare", "-q", str(origin)], check=True)
    subprocess.run(["git", "init", "-q", str(work)], check=True)
    for k, v in (("user.name", "test"), ("user.email", "test@example.invalid")):
        subprocess.run(["git", "config", k, v], cwd=work, check=True)
    q = work / "research/yue2-int8-blog/qualification-v1.1"
    q.mkdir(parents=True)
    for name, text in (("STATUS.json", "{}\n"), ("SCOREBOARD.md", "# board\n"),
                       ("SCOREBOARD.csv", "arm\nA\n")):
        (q / name).write_text(text)
    subprocess.run(["git", "add", "."], cwd=work, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=work, check=True)
    subprocess.run(["git", "remote", "add", "origin", str(origin)], cwd=work, check=True)
    subprocess.run(["git", "push", "-q", "-u", "origin", "HEAD:refs/heads/test"],
                   cwd=work, check=True)
    state = tmp_path / "state"
    pub = pubmod.Publisher(state, repo=work, branch="test", title="test publish")
    # durable outbox deduplicates the same request
    ledger = state / "wsb" / "ledger"; ledger.mkdir(parents=True)
    (ledger / "publish_requests.jsonl").write_text(json.dumps({"reason": "first"}) + "\n")
    assert pub.enqueue_new_requests() == 1
    assert pub.enqueue_new_requests() == 0
    assert len(pub._state()["pending_outbox"]) == 1
    # commit, then simulate offline push failure
    (q / "NEW.md").write_text("new evidence\n")
    subprocess.run(["git", "add", "."], cwd=work, check=True)
    subprocess.run(["git", "commit", "-qm", "add new"], cwd=work, check=True)
    head = pub.current_head()
    subprocess.run(["git", "remote", "set-url", "origin", str(tmp_path / "offline.git")],
                   cwd=work, check=True)
    try:
        pub.push_and_verify(head)
        raise AssertionError("expected offline failure")
    except Exception:
        pass
    assert not pub.receipts.is_file()
    # restore network -> push and verify actual remote bytes
    subprocess.run(["git", "remote", "set-url", "origin", str(origin)], cwd=work, check=True)
    rec = pub.push_and_verify(head)
    assert rec["pushed"] is True and rec["all_files_match"] is True
    assert pub.remote_head() == head
    # simulate crash after successful push but before readback receipt
    (q / "NEW2.md").write_text("second\n")
    subprocess.run(["git", "add", "."], cwd=work, check=True)
    subprocess.run(["git", "commit", "-qm", "second"], cwd=work, check=True)
    head2 = pub.current_head()
    pub.retry_push(head2)  # pushed, then imagined process death before readback
    rec_before = pub.receipts.read_text()
    rec2 = pub.push_and_verify(head2)
    assert rec2["pushed"] is False and rec2["all_files_match"] is True
    assert pub.receipts.read_text().count("\n") > rec_before.count("\n")


def test_validator_final_rejects_single_q3o_pair(tmp_path):
    spec_t = importlib.util.spec_from_file_location("tqv", Q / "tests" / "test_q_validation.py")
    tqv = importlib.util.module_from_spec(spec_t); spec_t.loader.exec_module(tqv)
    f = tqv.base_fixture()
    write_fixture = tqv.write_fixture
    # keep Q3O only for arm A candidate 0, remove all other Q3O metric rows
    f["mres"] = [r for r in f["mres"]
                 if r["metric"] != "Q3O" or (r["arm"] == "A" and r["candidate_index"] == 0)]
    for r in f["mres"]:
        if r["metric"] == "Q3O" and r["arm"] == "B":
            r["value"] = None; r["status"] = "pending"
    root = tmp_path / "q3o"; write_fixture(root, f)
    spec = importlib.util.spec_from_file_location("vp2", Q / "scripts" / "validate_public.py")
    v = importlib.util.module_from_spec(spec); spec.loader.exec_module(v)
    res = v.validate(root, "PARTIAL")
    assert not res["passed"]
    assert res["counts"]["paired_selected_Q3O"] == 0
    assert res["counts"]["metric_Q3O"] == 1
