"""Public evidence must not contain raw lyrics or ASR transcriptions."""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("public_evidence_guard", ROOT / "scripts" / "public_evidence_guard.py")
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def test_detects_nested_reference_lyrics_without_values():
    obj = {"metrics": {"per": {"reference_lyrics": "private", "per": 0.12}}}
    issues = list(guard.sensitive_paths(obj))
    assert issues == ["metrics.per.reference_lyrics"]
    assert "private" not in repr(issues)


def test_detects_asr_raw_chunks():
    obj = {"metrics": {"per": {"asr_repeats": [{"raw_chunks": [{"text": "private"}]}]}}}
    assert list(guard.sensitive_paths(obj)) == ["metrics.per.asr_repeats[0].raw_chunks"]


def test_allows_numeric_receipts(tmp_path):
    p = tmp_path / "test.jsonl"
    p.write_text(json.dumps({"id": "wsb_001", "metrics": {"per": {"per": 0.12, "edits": 12}}}) + "\n")
    assert list(guard.inspect_file(p)) == []


def test_hardware_target_and_numeric_phoneme_count_are_not_lyrics():
    obj = {"target": "gfx1100 (AMD Radeon PRO W7900)", "phonemes": 240}
    assert list(guard.sensitive_paths(obj)) == []


def test_target_object_and_text_phonemes_are_rejected():
    obj = {"target": {"reference_lyrics": "private"},
           "phonemes": ["p", "r", "i", "v", "a", "t", "e"]}
    assert list(guard.sensitive_paths(obj)) == ["target", "phonemes"]


def test_text_raw_and_case_variants():
    assert list(guard.sensitive_paths({"asr_repeats": [{"text_raw": "synthetic"}]})) == ["asr_repeats[0].text_raw"]
    assert list(guard.sensitive_paths({"Reference_Lyrics": "synthetic"})) == ["Reference_Lyrics"]


def test_all_tracked_directories_and_unknown_directory(tmp_path, capsys):
    import subprocess
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for directory in ("evidence", "reports/rc74", "overnight/rc74-x/cause", "overn", "research", "new-location"):
        p = tmp_path / directory / "receipt.JSONL"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"asr_repeats": [{"text_raw": "SYNTHETIC_DO_NOT_PRINT"}]}) + "\n")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    assert guard.main(tmp_path) == 1
    out = capsys.readouterr().err
    for directory in ("evidence", "reports/rc74", "overnight/rc74-x/cause", "overn", "research", "new-location"):
        assert directory + "/receipt.JSONL" in out
    assert "SYNTHETIC_DO_NOT_PRINT" not in out


def test_numeric_receipts_and_metadata_outside_evidence(tmp_path):
    import subprocess
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    p = tmp_path / "reports" / "receipt.json"
    p.parent.mkdir()
    p.write_text(json.dumps({"target": 180, "title": "experiment label", "per": 0.2,
                             "phonemes": 151, "edits": 30, "audio_sha256": "a"*64}))
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    assert guard.main(tmp_path) == 0
    assert list(guard.sensitive_paths({"target": {"reference_lyrics": "synthetic"}}, legacy=False)) == ["target"]


def test_duplicate_json_keys_and_missing_file_fail_closed(tmp_path):
    import subprocess
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    p = tmp_path / "duplicate.json"
    p.write_text('{"per": 1, "per": 2}')
    q = tmp_path / "missing.json"
    q.write_text("{}")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    q.unlink()
    findings = dict(guard.scan(tmp_path))
    assert "duplicate.json" in findings
    assert "missing.json" in findings


def test_symlink_receipt_refused(tmp_path):
    import os
    import subprocess
    import pytest
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    p = tmp_path / "link.json"
    try:
        os.symlink("missing", p)
    except OSError:
        pytest.skip("symlink unavailable")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    assert "link.json" in dict(guard.scan(tmp_path))


def test_rc807r_numeric_projection_and_mutations():
    import copy
    import pytest
    path = ROOT / "scripts" / "rc807r_evidence_verify.py"
    module_spec = importlib.util.spec_from_file_location("rc807r_evidence_verify", path)
    v = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(v)
    assert v.verify()["verdict"] == "PASS_NUMERIC_PROJECTION"
    p = json.loads((v.DIRECTORY / "G03_PER_NUMERIC.json").read_text())
    bad = copy.deepcopy(p)
    bad["rows"][0]["reference_lyrics"] = "synthetic must not be published"
    with pytest.raises(ValueError, match="allowlist"):
        v.verify_pilot(bad)
    bad = copy.deepcopy(p)
    bad["selected_ids"][0] = p["rows"][1]["id"]
    with pytest.raises(ValueError, match="selection"):
        v.verify_pilot(bad)
    t = json.loads((v.DIRECTORY / "TRACE_AGGREGATE_CORRECTION.json").read_text())
    bad = copy.deepcopy(t)
    bad["arms"][0]["steps"] = 6360
    with pytest.raises(ValueError, match="token"):
        v.verify_trace(bad)
    s = json.loads((v.DIRECTORY / "SONG_ATTEMPT_RECONCILIATION.json").read_text())
    bad = copy.deepcopy(s)
    bad["attempts"].pop()
    with pytest.raises(ValueError, match="attempt"):
        v.verify_song(bad)
    c = json.loads((v.DIRECTORY / "CAUSE_PER_NUMERIC.json").read_text())
    bad = copy.deepcopy(c)
    bad["historical_control_expected_per"] = 0
    with pytest.raises(ValueError, match="historical"):
        v.verify_cause(bad)


def test_rc807r_atomic_no_clobber_and_process_lease(tmp_path):
    import concurrent.futures
    import subprocess
    import sys
    import threading
    import pytest
    if sys.platform != "linux":
        pytest.skip("Linux research primitive")
    sys.path.insert(0, str(ROOT / "scripts"))
    import rc807r_atomic_quarantine as q
    left, right, dest = [tmp_path / x for x in ("left", "right", "dest")]
    left.mkdir(); right.mkdir()
    (left/"payload").write_text("left")
    (right/"payload").write_text("right")
    barrier = threading.Barrier(2)
    def race(src):
        barrier.wait(timeout=5)
        try:
            q.rename_noreplace(src, dest)
            return True
        except FileExistsError:
            return False
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.submit(race,left), pool.submit(race,right)
        assert sorted([a.result(timeout=10), b.result(timeout=10)]) == [False, True]
    assert (dest/"payload").read_text() in {"left","right"}
    assert sum(p.exists() for p in (left,right)) == 1
    # Even an empty destination directory must not be replaced.
    empty = tmp_path/"empty"; empty.mkdir()
    survivor = left if left.exists() else right
    with pytest.raises(FileExistsError):
        q.rename_noreplace(survivor, empty)
    assert (survivor/"payload").is_file()
    with q.slot_lease(tmp_path, "song") as lease:
        code = ("import sys; sys.path.insert(0, sys.argv[1]); "
                "from rc807r_atomic_quarantine import slot_lease\n"
                "try:\n with slot_lease(sys.argv[2], 'song'): pass\n"
                "except BlockingIOError: sys.exit(23)\n")
        child = subprocess.run([sys.executable,"-c",code,str(ROOT/"scripts"),str(tmp_path)], timeout=10, capture_output=True)
        assert child.returncode == 23
        partial = tmp_path/"song.partial"; partial.mkdir()
        (partial/"payload").write_text("new")
        lease.promote()
        assert (tmp_path/"song"/"payload").read_text() == "new"
    with pytest.raises(ValueError, match="active"):
        lease.quarantine_existing(tmp_path/"song")
    with q.slot_lease(tmp_path, "song") as new:
        saved = new.quarantine_existing(tmp_path/"song")
        assert (saved/"payload").read_text() == "new"


def test_rc807r_trace_interval_union_and_identity(tmp_path):
    import sys
    import hashlib
    import pytest
    sys.path.insert(0, str(ROOT/"scripts"))
    import rc74x_perf02_analyze as t
    def dispatch(start,end,agent=1,kernel=2):
        return {"start_timestamp":start,"end_timestamp":end,
                "dispatch_info":{"agent_id":agent,"kernel_id":kernel}}
    rows=[dispatch(0,20),dispatch(15,50),dispatch(70,90),dispatch(0,100,agent=9)]
    s=t.summarize_dispatches(rows,[10,100],1,4)
    assert s["summed_kernel_ns"] == 65
    assert s["kernel_busy_union_ns"] == 60
    assert s["inter_kernel_gap_union_ns"] == 20
    assert s["edge_idle_ns"] == 10
    assert s["device_busy_including_copies"] is None
    with pytest.raises(ValueError, match="timestamps"):
        t.summarize_dispatches([dispatch(30,20)],[10,100],1,4)
    raw=tmp_path/"trace.json"; raw.write_text(json.dumps({"rocprofiler-sdk-tool":[{"buffer_records":{"kernel_dispatch":rows}}]}))
    receipt=tmp_path/"receipt.json"; receipt.write_text(json.dumps({"arm":"B3","id":"synthetic","counts":{"abc":3,"semantic":7}}))
    manifest={"arm":"B3","request_id":"synthetic","receipt_fields":{"arm":["arm"],"request_id":["id"],"abc_tokens":["counts","abc"],"semantic_tokens":["counts","semantic"]},"window_trace_ns":[10,100],"agent_id":1,"window_basis":"verified_gpu_trace_clock","window_provenance":"synthetic test","trace_sha256":hashlib.sha256(raw.read_bytes()).hexdigest(),"receipt_sha256":hashlib.sha256(receipt.read_bytes()).hexdigest()}
    assert t.analyze(manifest,raw,receipt)["identity"]["steps"] == 10
    manifest["arm"]="A0"
    with pytest.raises(ValueError,match="arm/request"):
        t.analyze(manifest,raw,receipt)


def test_rc807r_song_denominators_costs_and_eos():
    import sys
    import pytest
    sys.path.insert(0, str(ROOT/"scripts"))
    import rc74x_song04_final as s
    plan={"slots":[{"slot":"a","seed":1,"target":40,"tol":2},{"slot":"b","seed":2,"target":40,"tol":2}],
          "targets":[{"target":40,"tol":2,"max_total_requests":1}]}
    def attempt(i,abc=True,trim=False,cost=5):
        return {"slot":"a","attempt":i,"seed":1+100*i,"status":"complete","duration_seconds":40,
                "abc_eos":abc,"semantic_eos":True,"truncated":trim,
                "server_inference_seconds":cost,"client_e2e_seconds":None}
    x=s.analyze(plan,[attempt(0,abc=False),attempt(1)])["targets"][0]
    assert x["registered_slots"] == 2 and x["missing_slots"] == 1
    assert x["first_attempt_hits"] == 0 and x["any_attempt_hits"] == 1
    assert x["any_attempt_hit_rate"] == .5 and x["budget_exceeded"]
    assert x["cost"]["server_inference_seconds"]["complete_sum"] is None
    assert x["cost"]["server_inference_seconds"]["partial_sum"] == 10
    assert s.analyze(plan,[attempt(0,trim=True)])["targets"][0]["any_attempt_hits"] == 0
    with pytest.raises(ValueError,match="duplicate attempt"):
        s.analyze(plan,[attempt(0),attempt(0)])


def test_rc807r_historical_science_and_engineering_projection():
    import math
    directory = ROOT / "reports/rc807-r"
    engineering = json.loads((directory/"RC806_HISTORICAL_ADMISSION_NUMERIC.json").read_text())
    assert len(engineering["profiles"]) == 2
    assert engineering["frozen_entries"]["regular"] + engineering["frozen_entries"]["symlinks"] == engineering["frozen_entries"]["verified"] == 83390
    for profile in engineering["profiles"]:
        rows = profile["rows"]
        assert len(rows) == profile["n"] == 4
        assert all(r["abc_eos"] and r["semantic_eos"] and not r["truncated"] and r["ode_steps"] == 32 for r in rows)
        audio = sum(r["audio_seconds"] for r in rows)
        assert math.isclose(profile["server_rtf"], sum(r["server_seconds"] for r in rows)/audio)
        assert math.isclose(profile["client_rtf"], sum(r["client_seconds"] for r in rows)/audio)
        assert profile["peak_vram_bytes"] is None
    s = json.loads((directory/"RC73C1_SCIENCE_NUMERIC.json").read_text())
    assert sum(s["q3o"]["flips"].values()) == s["q3o"]["n_pairs"] == 192
    assert all(r["ci95"][0] > 0 for r in s["q3o"]["intervals"])
    assert all(r["ci95"][0] <= 0 <= r["ci95"][1] for r in s["per"]["intervals"])
    assert math.isclose(s["per"]["micro_per"], s["per"]["micro_edits"]/s["per"]["micro_reference_phonemes"])
    for arm in s["processor"]:
        case = next(v for v in arm["single_audio_default"] if v["requested_seconds"] == 355)
        assert case["effective_seconds"] == (30 if arm["version"] == "4.57.6" else 355)
    current = next(a for a in s["processor"] if a["version"] == "5.24.0")
    assert current["multi_audio"]["default"]["status"] == "EXCEPTION"
    assert current["multi_audio"]["explicit_no_truncation"]["valid_frames"] == 3000
    assert current["empty_input_default"]["exception_class"] == "RuntimeError"
    ledger = json.loads((directory/"RC807_R_GATE_LEDGER.json").read_text())
    assert len(ledger["original_prs"]) == 8 and not any(r["close_authorized"] for r in ledger["original_prs"])
    assert ledger["RC75"] == "NOT_READY" and ledger["G57"] == "BLOCKED"


def test_public_projection_aliases_and_binary_tokens(tmp_path):
    import gzip
    import zipfile
    for field in ("token_ids", "llm_token_ids", "text_tail", "first_ids", "last_ids", "fallback_texts", "loop_block_text", "tokens_fed"):
        assert list(guard.sensitive_paths({field: [31, 32]})) == [field]
    compressed = tmp_path / "events.jsonl.gz"
    with gzip.open(compressed, "wt", encoding="utf-8") as handle:
        handle.write('{"asr_text":"DO_NOT_PRINT"}\n')
    issues = list(guard.inspect_file(compressed))
    assert issues and "DO_NOT_PRINT" not in repr(issues)
    archive = tmp_path / "tokens.npz"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("tokens::private.npy", b"no payload inspection needed")
    assert list(guard.inspect_file(archive)) == ["private ASR token array"]


def test_transcripts_and_rank_columns_do_not_reappear(tmp_path):
    import zipfile
    for field in ("texts", "top_rows", "top5_ids", "top1_sequence"):
        assert list(guard.sensitive_paths({field: [1, 2]})) == [field]
    p = tmp_path / "ranks.csv"
    p.write_text("row,REF_TOP1,cand_top1\n1,123,456\n")
    assert list(guard.inspect_file(p)) == ["private CSV column ref_top1", "private CSV column cand_top1"]
    z = tmp_path / "ranks.npz"
    with zipfile.ZipFile(z, "w") as archive:
        archive.writestr("sr.npy", b"fixture")
    assert list(guard.inspect_file(z)) == ["private ASR token array"]
