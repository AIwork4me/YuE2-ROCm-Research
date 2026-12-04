"""RC7.3-B B03.2 — real-execution mutation-harness semantics tests.

Supplements tests/test_rc72_audit_and_parity.py::test_harness_exception_is_not_killed,
which only constructs a HARNESS_ERROR dictionary. These tests drive the REAL
harness execution path (build_template / run_one / main) on a miniature
synthetic fixture and prove:

  * a controlled exception inside the real inject path classifies
    HARNESS_ERROR, never KILLED, with traceback recorded;
  * an audit failure whose codes do not include the expected codes is
    SURVIVED (no false KILLED from unrelated codes);
  * a mutation that changes nothing is INVALID_TEST;
  * a broken pristine control blocks the whole harness (exit 2, schema
    HARNESS_INVALID_PRISTINE_FAIL);
  * an incomplete template copy (RC7.1 D06/D07 defect class) fails the
    pristine control instead of producing zero-discrimination detections;
  * original-evidence modification is actually detected by the frozen-hash
    protection check (original_evidence_unchanged False propagates).

CPU-only; no real evidence is touched — all trees are synthetic fixtures.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


AUD = _load("rc72_independent_audit")
HARNESS = _load("rc72_mutation_harness")

ROOT = {
    "contract": {"n_prompts": 2},
    "campaign": {
        "run_id": "run_test", "generation_identity_sha256": "g" * 64,
        "runtime_tree_sha256": "t" * 40, "model_sha256": "m" * 64,
        "gpu_uuid": "u" * 36,
    },
    "per": {"scoring_identity": AUD.object_hash({"schema": "test"})},
    "metrics": {},
    "q3o": {"identity_sha256": "q" * 64},
    "selection": {"manifest_sha256": "0" * 64},
}


def _build_fixture(base: Path):
    """Miniature 2x2 campaign/eval fixture that passes the pristine audit."""
    camp = base / "campaign"
    ev = base / "eval"
    for p in range(2):
        for ci, seed in ((0, 831001 + p), (1, 831019 + p)):
            cid = f"wsb_{p:03d}_r{ci}_s{seed}"
            sd = camp / "songs" / cid
            sd.mkdir(parents=True)
            (sd / "audio.flac").write_bytes(f"flac-{cid}".encode())
            (sd / "result.json").write_text(json.dumps({
                "truncated": False,
                "timing": {"semantic": {"termination_reason": "eos"},
                           "abc": {"termination_reason": "eos"}}}))
            (sd / "request.json").write_text(json.dumps({"cot": "full", "seed": seed}))
            (camp / "receipts").mkdir(parents=True, exist_ok=True)
            (camp / "receipts" / f"{cid}.json").write_text(json.dumps({
                "run_id": "run_test", "candidate_id": cid, "prompt_index": p,
                "candidate_index": ci, "seed": seed, "status": "complete",
                "generation_identity_sha256": "g" * 64,
                "runtime_tree_sha256": "t" * 40, "model_sha256": "m" * 64,
                "gpu_uuid": "u" * 36, "prompt_sha256": "p" * 64,
                "ode_steps_executed": 32, "truncated": False,
                "abc_eos": True, "semantic_eos": True,
                "semantic_termination_reason": "eos",
                "abc_termination_reason": "eos",
                "audio_sha256": AUD.sha256_file(sd / "audio.flac"),
                "sample_rate": 48000, "channels": 2, "audio_seconds": 40.0,
            }))
    rows = []
    for p in range(2):
        for ci, seed in ((0, 831001 + p), (1, 831019 + p)):
            cid = f"wsb_{p:03d}_r{ci}_s{seed}"
            ad = ev / "audio" / cid
            ad.mkdir(parents=True)
            (ad / "audio.mp3").write_bytes(f"mp3-{cid}".encode())
            (ad / "encoding.json").write_text(json.dumps({
                "mp3_sha256": AUD.sha256_file(ad / "audio.mp3"),
                "source_flac_sha256": AUD.sha256_file(
                    camp / "songs" / cid / "audio.flac")}))
            rows.append({
                "id": cid, "prompt_index": p, "candidate_index": ci,
                "lang": "zh", "status": "complete", "edits": 10 + ci,
                "reference_phonemes": 100, "hypothesis_phonemes": 95,
                "per": (10 + ci) / 100, "repeat_count": 4,
                "scoring_identity": {"schema": "test"},
                "audio_sha256": AUD.sha256_file(ad / "audio.mp3"),
            })
    (ev / "per_full").mkdir(parents=True)
    (ev / "per_full" / "rows.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n")
    (ev / "per_full" / "transcripts.jsonl").write_text(
        "\n".join(json.dumps({"id": r["id"], "audio_sha256": r["audio_sha256"],
                              "repeat_count": 4}) for r in rows) + "\n")
    cands = []
    for p in range(2):
        w = min([r for r in rows if r["id"].startswith(f"wsb_{p:03d}_")],
                key=lambda r: (r["per"], r["edits"]))
        cands.append({"id": w["id"], "prompt_index": p,
                      "audio_sha256": w["audio_sha256"]})
    (ev / "rc7_1_selected_192_manifest.json").write_text(json.dumps(
        {"schema": "t", "candidates": cands}))
    ROOT["selection"]["manifest_sha256"] = AUD.sha256_file(
        ev / "rc7_1_selected_192_manifest.json")
    for c in cands:
        rd = ev / "receipts" / c["id"]
        rd.mkdir(parents=True)
        for metric, val in (("songbench", 7.0), ("mulan", 0.5),
                            ("allmusiccaps", 0.4)):
            res = {"status": "complete", "scores": (
                {"Melody": 7, "Arrangement": 7, "Musicality": 7, "Vocal": 7,
                 "Instrumental": 7, "Mixing": 7, "Structure": 7}
                if metric == "songbench" else {metric: val})}
            (rd / f"{metric}.json").write_text(json.dumps({
                "identity": "a" * 64,
                "result_sha256": AUD.object_hash(res), "result": res}))
        qd = ev / "q3o" / "receipts" / c["id"]
        qd.mkdir(parents=True)
        wj = {"judgement": {"mood": {"weight": 5}}}
        (qd / "q3o.json").write_text(json.dumps({
            "status": "complete", "identity_sha256": "q" * 64,
            "judge_identity": {"judge_source_sha256": "s" * 64},
            "weight_judgement": wj,
            "frozen_weight_identity": AUD.object_hash(wj["judgement"]),
            "audio_sha256": "z" * 64,
            "q3o": {"overall_0_5": 4.0, "invalid_score_count": 0,
                    "weight_sum": 5.0,
                    "dimensions": {d: {"weight": 5 if d == "mood" else 0,
                                       "score": 4 if d == "mood" else None}
                                   for d in ("vocal_timbre", "vocal_gender",
                                             "genre", "mood", "inst", "tempo",
                                             "key")}}}))
    (ev / "summary_selected.json").write_text(json.dumps({"groups": {"all": {
        "songbench": {"means": {"Global Avg": 7.0}},
        "mulan": {"means": {"mulan": 0.5}},
        "allmusiccaps": {"means": {"allmusiccaps": 0.4}}}}}))
    return camp, ev


@pytest.fixture()
def real_harness_env(tmp_path: Path):
    camp, ev = _build_fixture(tmp_path / "orig")
    template = tmp_path / "work" / "_template"
    ctrl = HARNESS.build_template(camp, ev, template, ROOT)
    assert ctrl["pristine_verdict"] == "PASS"
    assert ctrl["pristine_problems"] == 0
    return {"campaign": camp, "eval": ev, "template": template,
            "ctrl": ctrl, "work": tmp_path / "work",
            "frozen_table": HARNESS._frozen_lookup(_fake_frozen_manifest(camp, ev),
                                                   camp, ev)}


def _fake_frozen_manifest(camp: Path, ev: Path) -> dict:
    """Frozen-manifest-shaped table built from the CURRENT synthetic tree so
    the original-protection check has real pinned hashes to compare against."""
    def entry(path: Path):
        return {"sha256": AUD.sha256_file(path), "size": path.stat().st_size}
    camp_files, eval_files = {}, {}
    for f in (camp / "receipts").glob("wsb_*.json"):
        camp_files[f"receipts/{f.name}"] = entry(f)
    for sd in (camp / "songs").iterdir():
        camp_files[f"songs/{sd.name}/audio.flac"] = entry(sd / "audio.flac")
        camp_files[f"songs/{sd.name}/request.json"] = entry(sd / "request.json")
    for cd_ in (ev / "audio").iterdir():
        eval_files[f"audio/{cd_.name}/audio.mp3"] = entry(cd_ / "audio.mp3")
    for rd in (ev / "q3o" / "receipts").iterdir():
        eval_files[f"q3o/receipts/{rd.name}/q3o.json"] = entry(rd / "q3o.json")
    for rd in (ev / "receipts").iterdir():
        if rd.is_dir():
            eval_files[f"receipts/{rd.name}/songbench.json"] = entry(rd / "songbench.json")
            eval_files[f"receipts/{rd.name}/mulan.json"] = entry(rd / "mulan.json")
    eval_files["per_full/rows.jsonl"] = entry(ev / "per_full" / "rows.jsonl")
    eval_files["per_full/transcripts.jsonl"] = entry(ev / "per_full" / "transcripts.jsonl")
    eval_files["rc7_1_selected_192_manifest.json"] = entry(
        ev / "rc7_1_selected_192_manifest.json")
    eval_files["summary_selected.json"] = entry(ev / "summary_selected.json")
    return {"roots": [
        {"root": str(camp), "exists": True, "file_manifest": camp_files},
        {"root": str(ev), "exists": True, "file_manifest": eval_files}]}


def _mut(inject, expected):
    return {"inject": inject, "expected": expected}


def _mod_seed(c: Path, e: Path):
    cid = HARNESS._first_receipt(c)
    p = HARNESS._receipt_path(c, cid)
    v = json.loads(p.read_text())
    v["seed"] = 999999
    p.write_text(json.dumps(v))


def _touch_nothing(c: Path, e: Path):
    pass


def _raise_controlled(c: Path, e: Path):
    raise RuntimeError("controlled B03.2 exception injection")


def test_real_exception_path_is_harness_error(real_harness_env):
    """A controlled exception inside the REAL run_one path must classify
    HARNESS_ERROR, never KILLED, and record the traceback."""
    env = real_harness_env
    res = HARNESS.run_one("X_controlled_exception", _mut(_raise_controlled, ["ANY"]),
                          env["template"], env["work"], ROOT,
                          env["campaign"], env["eval"], env["frozen_table"])
    assert res["status"] == "HARNESS_ERROR"
    assert "KILLED" not in res.get("status", "")
    assert "controlled B03.2 exception injection" in res.get("reason", "")
    assert "RuntimeError" in res.get("traceback", "")
    assert "matched" not in res


def test_real_unexpected_violation_code_is_survived(real_harness_env):
    """Audit FAILs with codes that do NOT include the declared expected
    codes -> SURVIVED (no false KILLED from unrelated violations)."""
    env = real_harness_env
    res = HARNESS.run_one("X_wrong_expected", _mut(_mod_seed, ["Q3O_WEIGHT_TAMPERED"]),
                          env["template"], env["work"], ROOT,
                          env["campaign"], env["eval"], env["frozen_table"])
    assert res["status"] == "SURVIVED"
    assert "INVALID_SEED" in res.get("observed_codes", [])
    assert res.get("matched") is None or "Q3O_WEIGHT_TAMPERED" not in res["matched"]
    assert res["changed_fingerprints"]


def test_real_injection_verification_missing_change_is_invalid_test(real_harness_env):
    env = real_harness_env
    res = HARNESS.run_one("X_noop", _mut(_touch_nothing, ["ANY"]),
                          env["template"], env["work"], ROOT,
                          env["campaign"], env["eval"], env["frozen_table"])
    assert res["status"] == "INVALID_TEST"
    assert "no measurable change" in res.get("reason", "")


def test_real_expected_code_produces_killed(real_harness_env):
    env = real_harness_env
    res = HARNESS.run_one("X_seed", _mut(_mod_seed, ["INVALID_SEED"]),
                          env["template"], env["work"], ROOT,
                          env["campaign"], env["eval"], env["frozen_table"])
    assert res["status"] == "KILLED"
    assert res["matched"] == ["INVALID_SEED"]
    assert res["original_evidence_unchanged"] is True


def test_original_modification_is_detected(real_harness_env):
    """Mutating the ORIGINAL tree (here: synthetic stand-in) after the frozen
    table is built must flip original_evidence_unchanged to False."""
    env = real_harness_env
    cid = HARNESS._first_receipt(env["campaign"])
    orig = env["campaign"] / "receipts" / f"{cid}.json"
    keep = orig.read_bytes()
    try:
        v = json.loads(keep)
        v["seed"] = 123456
        orig.write_text(json.dumps(v))
        res = HARNESS.run_one("X_seed", _mut(_mod_seed, ["INVALID_SEED"]),
                              env["template"], env["work"], ROOT,
                              env["campaign"], env["eval"], env["frozen_table"])
        assert res["status"] == "KILLED"
        assert res["original_evidence_unchanged"] is False
    finally:
        orig.write_bytes(keep)


def test_broken_pristine_control_blocks_harness(tmp_path: Path, monkeypatch):
    """A fixture whose pristine audit FAILS must stop the harness with
    exit code 2 and schema HARNESS_INVALID_PRISTINE_FAIL (never run
    mutations on a zero-discrimination template)."""
    base = tmp_path / "orig"
    camp, ev = _build_fixture(base)
    # break one receipt so the pristine audit cannot pass
    cid = HARNESS._first_receipt(camp)
    p = camp / "receipts" / f"{cid}.json"
    v = json.loads(p.read_text())
    v["seed"] = 1  # INVALID_SEED on the pristine control
    p.write_text(json.dumps(v))
    template = tmp_path / "work" / "_template"
    ctrl = HARNESS.build_template(camp, ev, template, ROOT)
    assert ctrl["pristine_verdict"] == "FAIL"
    assert ctrl["pristine_problems"] > 0
    out = tmp_path / "out.json"
    argv = ["rc72_mutation_harness.py",
            "--campaign", str(camp), "--eval", str(ev),
            "--trusted-root", str(_write_root(tmp_path)),
            "--workdir", str(tmp_path / "work"),
            "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    rc = HARNESS.main()
    assert rc == 2
    data = json.loads(out.read_text())
    assert data["schema"] == "rc72/mutation_results/2"
    assert data["verdict"] == "HARNESS_INVALID_PRISTINE_FAIL"
    assert data["pristine_control"]["pristine_verdict"] == "FAIL"
    assert "results" not in data


def test_incomplete_template_copy_fails_pristine(tmp_path: Path):
    """RC7.1 D06/D07 defect class: a template missing request.json and the
    MP3/audio tree fails the pristine control instead of silently producing
    false detections on every row."""
    base = tmp_path / "orig"
    camp, ev = _build_fixture(base)
    template = tmp_path / "incomplete_template"
    (template / "campaign").mkdir(parents=True)
    (template / "eval").mkdir(parents=True)
    shutil.copytree(camp / "receipts", template / "campaign" / "receipts")
    for sd in (camp / "songs").iterdir():
        dst = template / "campaign" / "songs" / sd.name
        dst.mkdir(parents=True)
        shutil.copy2(sd / "audio.flac", dst / "audio.flac")
        shutil.copy2(sd / "result.json", dst / "result.json")
        # request.json deliberately NOT copied (D06)
    shutil.copytree(ev / "per_full", template / "eval" / "per_full")
    shutil.copy2(ev / "rc7_1_selected_192_manifest.json",
                 template / "eval" / "rc7_1_selected_192_manifest.json")
    shutil.copytree(ev / "receipts", template / "eval" / "receipts")
    shutil.copytree(ev / "q3o", template / "eval" / "q3o")
    # audio/ MP3+encoding tree deliberately NOT copied (D07)
    aud = AUD.full_audit(template / "campaign", template / "eval", ROOT)
    assert not AUD.audit_ok(aud)
    codes = set()
    for v in aud.values():
        if isinstance(v, dict):
            codes.update(v.get("codes") or [])
    assert "COT_CONTRACT_VIOLATION" in codes or "REQUEST_JSON_MISSING" in codes
    assert "MISSING_ACTUAL_MP3" in codes or "CROSS_JOIN_RECEIPT_MISSING" in codes


def _write_root(tmp_path: Path) -> Path:
    p = tmp_path / "root.json"
    p.write_text(json.dumps(ROOT))
    return p
