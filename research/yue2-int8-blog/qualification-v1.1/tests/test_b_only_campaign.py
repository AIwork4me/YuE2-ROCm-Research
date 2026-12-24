"""Regression tests for the persistent B-only execution-v1.2/int8-only campaign."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

Q = Path(__file__).resolve().parents[1]
D = Q / "execution-v1.2" / "int8-only"


@pytest.fixture(autouse=True)
def _clean_b_only_env(monkeypatch):
    keys = ("YUE2_CAMPAIGN_MODE_FILE", "YUE2_ARMS", "YUE2_SCORE_METRICS", "YUE2_QUAL_STATE")
    for k in keys:
        monkeypatch.delenv(k, raising=False)
    yield
    for k in keys:
        os.environ.pop(k, None)


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def load_script(name: str):
    path = Q / "scripts" / name
    spec = importlib.util.spec_from_file_location("bo_" + name.replace(".", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def wjsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def wcsv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def make_d_fixture(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    (root / "protocol").mkdir(parents=True, exist_ok=True)
    roster = (D / "protocol" / "wsb_slots_B_384.csv").read_bytes()
    (root / "protocol" / "wsb_slots_B_384.csv").write_bytes(roster)
    (root / "protocol" / "roster_projection.json").write_bytes((D / "protocol" / "roster_projection.json").read_bytes())
    (root / "protocol" / "targets_languages.json").write_bytes((D / "protocol" / "targets_languages.json").read_bytes())
    plan = list(csv.DictReader((root / "protocol" / "wsb_slots_B_384.csv").open()))
    plan_by = {(int(r["prompt_index"]), int(r["candidate_index"])): r for r in plan}
    gen, cand, asr, mres = [], [], [], []
    completed = {(0, 0): 0.1, (0, 1): 0.2}
    for (i, j), per in completed.items():
        p = plan_by[(i, j)]
        sid = p["slot_id"]; seed = int(p["seed"])
        audio = sha(f"audio:{sid}")
        gen.append({"arm": "B", "slot_id": sid, "prompt_index": i, "candidate_index": j,
                    "seed": seed, "status": "success",
                    "audio": {"source_wav_subtype": "FLOAT", "pcm24_subtype": "PCM_24",
                              "flac_sha256": audio, "pcm24_int32_samples_sha256": sha("pcm:" + sid)},
                    "flac_pcm24_sha256": audio, "pcm24_samples_sha256": sha("pcm:" + sid),
                    "runtime_identity": {"int8_enabled": True, "quant_dispatch": {"fused": True},
                                         "patch_info": {"patched_modules": 165}}})
        edits = 10 if j == 0 else 20
        for k in range(4):
            asr.append({"arm": "B", "slot_id": sid, "prompt_index": i, "candidate_index": j,
                        "seed": seed, "repeat_index": k, "status": "complete",
                        "audio_sha256": audio, "prepared_mp3_sha256": sha(f"mp3:{sid}"),
                        "asr_backend": "transformers-rocm-fallback",
                        "reference_phonemes": 100, "hyp_phonemes": 100, "edits": edits,
                        "per": edits / 100})
        for m, col, v, unit in (("PER", "per", per, "fraction"), ("SongBench", "songbench", 6.0, "0-10"),
                                ("MuQ-MuLan", "mulan", 0.5, "cosine"),
                                ("AllMusicCaps", "allmusiccaps", 0.4, "cosine"),
                                ("Q3O", "q3o", 4.0, "0-5")):
            mr = {"arm": "B", "slot_id": sid, "prompt_index": i, "candidate_index": j,
                  "seed": seed, "metric": m, "value": v, "unit": unit, "status": "complete",
                  "audio_sha256": audio}
            if m == "PER":
                mr.update({"numerator": edits, "denominator": 100,
                           "asr_backend": "transformers-rocm-fallback"})
            if m == "Q3O":
                mr["sub_scores"] = {"audio_seconds": 100.0}
            mres.append(mr)
        cand.append({"arm": "B", "slot_id": sid, "prompt_index": i, "candidate_index": j,
                     "seed": seed, "audio_sha256": audio, "asr_best_repeat": 0,
                     "asr_edits": edits, "asr_ref_phonemes": 100, "asr_hyp_phonemes": 100,
                     "per": per, "songbench": 6.0, "mulan": 0.5, "allmusiccaps": 0.4,
                     "q3o": 4.0, "status": "complete", "missing_reason": ""})
    for p in plan:
        i, j = int(p["prompt_index"]), int(p["candidate_index"])
        if (i, j) in completed:
            continue
        cand.append({"arm": "B", "slot_id": p["slot_id"], "prompt_index": i, "candidate_index": j,
                     "seed": int(p["seed"]), "audio_sha256": "", "asr_best_repeat": "",
                     "asr_edits": "", "asr_ref_phonemes": "", "asr_hyp_phonemes": "",
                     "per": "PENDING", "songbench": "PENDING", "mulan": "PENDING",
                     "allmusiccaps": "PENDING", "q3o": "PENDING",
                     "status": "PENDING_GENERATION", "missing_reason": "generation_missing"})
    cand.sort(key=lambda r: (int(r["prompt_index"]), int(r["candidate_index"])))
    wjsonl(root / "generation_runs_B.jsonl", gen)
    wjsonl(root / "asr_repeats_B.jsonl", asr)
    wjsonl(root / "metric_results_B.jsonl", mres)
    wcsv(root / "candidate_scores_B.csv", cand)
    c0 = cand[0]
    sel = [{"arm": "B", "prompt_index": 0, "candidate_index": 0, "winner_candidate_index": 0,
            "seed": c0["seed"], "slot_id": c0["slot_id"], "audio_sha256": c0["audio_sha256"],
            "per": 0.1, "songbench": 6.0, "mulan": 0.5, "allmusiccaps": 0.4, "q3o": 4.0,
            "evaluator_id": "e", "config_id": "c"}]
    wcsv(root / "selected_192_B.csv", sel)
    return root


def test_b_only_mode_overrides_old_env_and_works_without_A_data(tmp_path, monkeypatch):
    mod = load_script("b_only.py")
    state = tmp_path / "state"
    monkeypatch.setenv("YUE2_ARMS", "A,B")
    monkeypatch.setenv("YUE2_SCORE_METRICS", "per,songbench,mulan,allmusiccaps")
    mf, mode = mod.ensure_mode_file(state, Q)
    assert mf == state / "campaign_mode.json"
    assert mode["allowed_arms"] == ["B"]
    mod.enforce_environment(mf, state)
    assert os.environ["YUE2_ARMS"] == "B"
    assert os.environ["YUE2_SCORE_METRICS"] == "per,songbench,mulan,allmusiccaps,q3o"
    with pytest.raises(ValueError):
        mod.assert_slots([{"arm": "A", "slot_id": "A_p000_c0"}])
    with pytest.raises(ValueError):
        mod.assert_arm("A", "server")
    # corruption of mode file fails closed
    mf.write_text(json.dumps({**mode, "allowed_arms": ["A", "B"]}))
    with pytest.raises(ValueError):
        mod.ensure_mode_file(state, Q)


def test_supervisor_is_b_only_ignores_a_and_corrupt_audio(tmp_path, monkeypatch):
    mod = load_script("full_campaign_supervisor.py")
    state = tmp_path / "state"
    monkeypatch.setenv("YUE2_ARMS", "A,B")
    sup = mod.Supervisor(SimpleNamespace(state_root=state, batch_size=1, port=30099))
    assert sup.target_arms == ("B",)
    assert sup.score_metrics == mod.b_only.METRICS
    assert any("YUE2_ARMS" in x for x in sup.mode_conflicts)
    # Put an A candidate and a valid B candidate plus a corrupt B candidate.
    for arm, sid in (("A", "A_p000_c0"), ("B", "B_p000_c0"), ("B", "B_p000_c1")):
        d = state / "wsb" / "candidates" / arm / sid
        d.mkdir(parents=True)
        audio = b"f" * 32
        h = hashlib.sha256(audio).hexdigest()
        res = {"status": "complete", "identity": "x", "audio": {"flac_sha256": h, "flac_bytes": len(audio), "pcm24_subtype": "PCM_24"}}
        (d / "result.json").write_text(json.dumps(res))
        (d / "public_record.json").write_text(json.dumps({"status": "success", "arm": arm, "slot_id": sid, "flac_pcm24_sha256": h}))
        (d / "audio.flac").write_bytes(audio)
        if sid == "B_p000_c1":
            (d / "audio.flac").write_bytes(b"x" * 32)  # ledger/dir present, bytes corrupt
    wjsonl(state / "wsb" / "ledger" / "completed.jsonl", [
        {"arm": "A", "slot_id": "A_p000_c0", "status": "success"},
        {"arm": "B", "slot_id": "B_p000_c0", "status": "success"},
        {"arm": "B", "slot_id": "B_p000_c0", "status": "success"},  # duplicate
        {"arm": "B", "slot_id": "B_p000_c1", "status": "success"},  # corrupt bytes
    ])
    keys = sup.local_completed_keys()
    assert keys == {("B", "B_p000_c0")}
    assert ("A", "A_p000_c0") not in keys
    # missing list excludes corrupt B_p000_c1 (must regenerate) and all A
    missing = sup.missing_slots()
    ids = [r["slot_id"] for r in missing]
    assert "B_p000_c1" in ids and all(x.startswith("B_") for x in ids)
    # scoring pending detects missing Q3O even if other four metrics exist
    q = tmp_path / "q"
    wjsonl(q / "evidence" / "scoring" / "metric_results.jsonl", [
        {"arm": "B", "prompt_index": 0, "candidate_index": 0, "metric": m, "status": "complete", "value": 1.0}
        for m in ("PER", "SongBench", "MuQ-MuLan", "AllMusicCaps")])
    sup.q = q
    assert sup.scoring_pending() == [("B_p000_c0", 0, 0, "Q3O")]  # missing five metrics triggers


def test_failure_isolation_quarantine_after_three_attempts(tmp_path, monkeypatch):
    mod = load_script("full_campaign_supervisor.py")
    state = tmp_path / "state"
    sup = mod.Supervisor(SimpleNamespace(state_root=state, batch_size=1, port=30099))
    q = tmp_path / "q"
    (q / "execution-v1.2").mkdir(parents=True)
    (q / "execution-v1.2" / "int8-only").mkdir(parents=True)
    sup.q = q
    sup.repo = tmp_path
    (q / "execution-v1.2" / "int8-only" / "campaign_mode.json").write_text((D / "campaign_mode.json").read_text())
    (q / "execution-v1.2" / "int8-only" / "EVIDENCE_INDEX.md").write_text("x")
    (q / "execution-v1.2" / "int8-only" / "SCOPE.md").write_text("x")
    monkeypatch.setattr(sup, "_child_worker", lambda *a, **k: 1)
    slot = next(r for r in sup.all_slots if r["arm"] == "B")
    for attempt in range(3):
        ok = sup._run_generation_batch_locked([slot])
        assert ok is False
    assert slot["slot_id"] in sup.quarantined
    assert sup.slot_attempts[slot["slot_id"]] == 3
    assert slot["slot_id"] not in [r["slot_id"] for r in sup.missing_slots()]


def test_recompute_b_only_partial_and_fault_injections(tmp_path):
    root = make_d_fixture(tmp_path / "d")
    rec = load_script("../analysis/recompute_public_B.py") if False else None
    script = Q / "analysis" / "recompute_public_B.py"
    p = subprocess.run([sys.executable, str(script), "--root", str(root), "--mode", "PARTIAL"],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    out = json.loads(p.stdout)
    assert out["passed"] and out["counts"]["new_A_jobs"] == 0
    assert out["counts"]["selected_B"] == 1
    # FINAL must fail on incomplete denominators
    p2 = subprocess.run([sys.executable, str(script), "--root", str(root), "--mode", "FINAL"],
                        capture_output=True, text=True)
    assert p2.returncode != 0
    # same slot, changed audio hash in one metric result -> fail
    root2 = make_d_fixture(tmp_path / "d2")
    m = [json.loads(x) for x in (root2 / "metric_results_B.jsonl").read_text().splitlines() if x]
    m[0]["audio_sha256"] = "0" * 64
    wjsonl(root2 / "metric_results_B.jsonl", m)
    p3 = subprocess.run([sys.executable, str(script), "--root", str(root2), "--mode", "PARTIAL"],
                        capture_output=True, text=True)
    assert p3.returncode != 0 and "audio binding" in p3.stdout
    # cross-backend mixing -> fail
    root3 = make_d_fixture(tmp_path / "d3")
    a = [json.loads(x) for x in (root3 / "asr_repeats_B.jsonl").read_text().splitlines() if x]
    a[0]["asr_backend"] = "native_vllm_rocm_0.19.1"
    wjsonl(root3 / "asr_repeats_B.jsonl", a)
    p4 = subprocess.run([sys.executable, str(script), "--root", str(root3), "--mode", "PARTIAL"],
                        capture_output=True, text=True)
    assert p4.returncode != 0 and "cross-backend" in p4.stdout
    # forged/duplicated ASR repeat -> fail
    root4 = make_d_fixture(tmp_path / "d4")
    a = [json.loads(x) for x in (root4 / "asr_repeats_B.jsonl").read_text().splitlines() if x]
    a[1]["repeat_index"] = 0
    wjsonl(root4 / "asr_repeats_B.jsonl", a)
    p5 = subprocess.run([sys.executable, str(script), "--root", str(root4), "--mode", "PARTIAL"],
                        capture_output=True, text=True)
    assert p5.returncode != 0 and "0..3" in p5.stdout
    # missing Q3O from candidate row should not be complete
    root5 = make_d_fixture(tmp_path / "d5")
    c = list(csv.DictReader((root5 / "candidate_scores_B.csv").open()))
    c[0]["q3o"] = "PENDING"
    wcsv(root5 / "candidate_scores_B.csv", c)
    p6 = subprocess.run([sys.executable, str(script), "--root", str(root5), "--mode", "PARTIAL"],
                        capture_output=True, text=True)
    assert p6.returncode != 0


def test_report_projection_is_b_only_and_preserves_pending(tmp_path):
    # Synthetic Q fixture with an A row deliberately inserted; report must drop it.
    q = tmp_path / "q"
    (q / "protocol").mkdir(parents=True)
    (q / "protocol" / "wsb_slots.csv").write_text((Q / "protocol" / "wsb_slots.csv").read_text())
    (q / "protocol" / "targets_languages.json").write_text((Q / "protocol" / "targets_languages.json").read_text())
    (q / "evidence" / "generation").mkdir(parents=True)
    (q / "evidence" / "scoring").mkdir(parents=True)
    wjsonl(q / "evidence" / "generation" / "runs.jsonl", [
        {"arm": "A", "slot_id": "A_p000_c0", "status": "success"},
        {"arm": "B", "slot_id": "B_p000_c0", "status": "success",
         "audio": {"flac_sha256": sha("b")}, "flac_pcm24_sha256": sha("b"),
         "label": "b"},
    ])
    wjsonl(q / "evidence" / "scoring" / "metric_results.jsonl", [])
    wjsonl(q / "evidence" / "scoring" / "asr_repeats.jsonl", [])
    wcsv(q / "evidence" / "scoring" / "candidate_scores.csv", [
        {"arm": "A", "slot_id": "A_p000_c0", "prompt_index": 0, "candidate_index": 0,
         "seed": 831001, "per": 0.1},
    ])
    out = tmp_path / "d"
    p = subprocess.run([sys.executable, str(Q / "scripts" / "b_only_report.py"),
                        "--root", str(q), "--out", str(out)],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    rows = list(csv.DictReader((out / "candidate_scores_B.csv").open()))
    assert len(rows) == 384 and all(r["arm"] == "B" for r in rows)
    assert rows[0]["per"] == "PENDING"
    gen = [json.loads(x) for x in (out / "generation_runs_B.jsonl").read_text().splitlines() if x]
    assert len(gen) == 1 and gen[0]["arm"] == "B"
    st = json.loads((out / "STATUS.json").read_text())
    assert st["coverage"]["new_A_jobs"] == 0
    assert st["gates"]["BLOG_READY"] == "BLOCKED"
