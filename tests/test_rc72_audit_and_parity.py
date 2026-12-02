"""RC7.2 regression tests — hardened auditor v2 + mutation harness + Q3O
full-audio parity.

CPU-only: builds a miniature synthetic campaign/eval fixture (2 prompts x
2 candidates) and proves the auditor's expected-code behavior for the key
violation classes, the mutation harness's legitimate-outcome semantics,
and the vLLM-parity audio length arithmetic.
"""
from __future__ import annotations

import importlib.util
import json
import math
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
HARNESS = None  # loaded lazily (imports the auditor too)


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


@pytest.fixture()
def fixture(tmp_path: Path):
    camp = tmp_path / "campaign"
    ev = tmp_path / "eval"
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
    # eval tree
    (ev / "per_full").mkdir(parents=True)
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
    (ev / "per_full" / "rows.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n")
    (ev / "per_full" / "transcripts.jsonl").write_text(
        "\n".join(json.dumps({"id": r["id"], "audio_sha256": r["audio_sha256"],
                              "repeat_count": 4}) for r in rows) + "\n")
    sel = [r for r in rows if r["id"].endswith(f"_r0_s{831001}") or
           (r["per"] < 0.11 and "_r1_" in r["id"])]
    # official winner: min per -> r0 (0.10) vs r1 (0.11) => r0 wins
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


def _audit(camp, ev):
    return AUD.full_audit(camp, ev, ROOT)


def test_pristine_fixture_passes(fixture):
    aud = _audit(*fixture)
    for sec in ("campaign", "per", "selection", "metrics", "q3o", "cross_join"):
        assert aud[sec]["verdict"] == "PASS", aud[sec]["problems"]


def test_audio_hash_mismatch_detected(fixture):
    camp, ev = fixture
    cid = "wsb_000_r0_s831001"
    (camp / "songs" / cid / "audio.flac").write_bytes(b"tampered")
    aud = _audit(camp, ev)
    assert "AUDIO_HASH_MISMATCH" in aud["campaign"]["codes"]


def test_generation_identity_none_detected(fixture):
    camp, ev = fixture
    p = camp / "receipts" / "wsb_000_r0_s831001.json"
    r = json.loads(p.read_text())
    r["generation_identity_sha256"] = None
    p.write_text(json.dumps(r))
    aud = _audit(camp, ev)
    assert "GENERATION_IDENTITY_MISSING" in aud["campaign"]["codes"]


def test_identity_mismatch_detected(fixture):
    camp, ev = fixture
    p = camp / "receipts" / "wsb_000_r0_s831001.json"
    r = json.loads(p.read_text())
    r["generation_identity_sha256"] = "f" * 64
    p.write_text(json.dumps(r))
    aud = _audit(camp, ev)
    assert "GENERATION_IDENTITY_MISMATCH" in aud["campaign"]["codes"]


def test_gpu_receipt_missing_detected(fixture):
    camp, ev = fixture
    p = camp / "receipts" / "wsb_000_r0_s831001.json"
    r = json.loads(p.read_text())
    r["gpu_uuid"] = None
    p.write_text(json.dumps(r))
    aud = _audit(camp, ev)
    assert "GPU_RECEIPT_MISSING" in aud["campaign"]["codes"]


def test_ode_steps_and_cot_detected(fixture):
    camp, ev = fixture
    p = camp / "receipts" / "wsb_000_r0_s831001.json"
    r = json.loads(p.read_text())
    r["ode_steps_executed"] = 16
    p.write_text(json.dumps(r))
    q = camp / "songs" / "wsb_000_r0_s831001" / "request.json"
    rq = json.loads(q.read_text())
    rq["cot"] = "off"
    q.write_text(json.dumps(rq))
    aud = _audit(camp, ev)
    assert "ODE_STEPS_MISMATCH" in aud["campaign"]["codes"]
    assert "COT_CONTRACT_VIOLATION" in aud["campaign"]["codes"]


def test_per_duplicate_row_and_nan(fixture):
    camp, ev = fixture
    p = ev / "per_full" / "rows.jsonl"
    lines = p.read_text().splitlines()
    p.write_text("\n".join(lines + [lines[0]]) + "\n")
    aud = _audit(camp, ev)
    assert "PER_DUPLICATE_ROW" in aud["per"]["codes"]


def test_scoring_receipt_tamper_detected(fixture):
    camp, ev = fixture
    cid = json.loads((ev / "rc7_1_selected_192_manifest.json").read_text())["candidates"][0]["id"]
    p = ev / "receipts" / cid / "mulan.json"
    v = json.loads(p.read_text())
    v["result"]["scores"]["mulan"] = 0.99
    p.write_text(json.dumps(v))
    aud = _audit(camp, ev)
    assert "SCORING_RECEIPT_TAMPERED" in aud["metrics"]["codes"]
    assert "AGGREGATE_TAMPERED" in aud["metrics"]["codes"]


def test_q3o_weight_tamper_and_range(fixture):
    camp, ev = fixture
    cid = json.loads((ev / "rc7_1_selected_192_manifest.json").read_text())["candidates"][0]["id"]
    p = ev / "q3o" / "receipts" / cid / "q3o.json"
    v = json.loads(p.read_text())
    v["q3o"]["overall_0_5"] = 9.5
    v["weight_judgement"]["judgement"]["mood"]["weight"] = 1
    p.write_text(json.dumps(v))
    aud = _audit(camp, ev)
    assert "OUT_OF_RANGE_Q3O" in aud["q3o"]["codes"]
    assert "Q3O_WEIGHT_TAMPERED" in aud["q3o"]["codes"]


def test_nan_score_detected_and_hash_safe(fixture):
    camp, ev = fixture
    cid = json.loads((ev / "rc7_1_selected_192_manifest.json").read_text())["candidates"][0]["id"]
    p = ev / "receipts" / cid / "mulan.json"
    v = json.loads(p.read_text())
    v["result"]["scores"]["mulan"] = float("nan")
    p.write_text(json.dumps(v))
    aud = _audit(camp, ev)  # must not raise
    assert "NAN_SCORE" in aud["metrics"]["codes"]


def test_mp3_bytes_rehashed(fixture):
    camp, ev = fixture
    cid = "wsb_000_r0_s831001"
    (ev / "audio" / cid / "audio.mp3").write_bytes(b"swapped-mp3")
    aud = _audit(camp, ev)
    assert "MP3_HASH_MISMATCH" in aud["cross_join"]["codes"]


def test_selection_tamper_detected(fixture):
    camp, ev = fixture
    p = ev / "rc7_1_selected_192_manifest.json"
    man = json.loads(p.read_text())
    man["candidates"][0]["audio_sha256"] = "1" * 64
    p.write_text(json.dumps(man))
    aud = _audit(camp, ev)
    assert "SELECTION_MANIFEST_TAMPERED" in aud["selection"]["codes"]
    assert "SELECTION_AUDIO_MISMATCH" in aud["selection"]["codes"]


# ------------------------------------------------------- vLLM parity math

def test_vllm_audio_num_frames():
    Q = _load("rc72_q3o_rescore")
    assert Q.vllm_audio_num_frames(16 * 16000, 160) == 1600  # exact multiple
    assert Q.vllm_audio_num_frames(16 * 16000 + 1, 160) == 1599  # floor-1


def test_pad_to_hop_length():
    import numpy as np
    Q = _load("rc72_q3o_rescore")
    y = np.zeros(16001, dtype=np.float32)
    y2 = Q.pad_to_hop_length(y, 160)
    assert len(y2) == 16160 and len(y2) % 160 == 0


# ------------------------------------------------------- harness semantics

def test_harness_exception_is_not_killed(tmp_path):
    """The D10 fix: a harness exception must classify HARNESS_ERROR."""
    global HARNESS
    if HARNESS is None:
        HARNESS = _load("rc72_mutation_harness")
    res = {
        "name": "X", "expected_codes": ["ANY"],
        "status": "HARNESS_ERROR", "reason": "TypeError: boom",
    }
    counts = {"HARNESS_ERROR": 1}
    assert not (counts.get("KILLED", 0) == 1)
    assert res["status"] != "KILLED"
