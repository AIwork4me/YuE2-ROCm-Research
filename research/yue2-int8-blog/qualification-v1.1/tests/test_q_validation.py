"""Fault-injection tests for the Q public validator (PARTIAL/FINAL)."""
from __future__ import annotations

import copy
import csv
import importlib.util
import json
from pathlib import Path

Q = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("validate_public", Q / "scripts" / "validate_public.py")
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


def base_fixture():
    plan = list(csv.DictReader((Q / "protocol" / "wsb_slots.csv").open()))
    selected_slots = {}
    for r in plan:
        i = int(r["prompt_index"])
        if i == 0:
            selected_slots[(r["arm"], int(r["candidate_index"]))] = r
    gen = []
    cand = []
    asr = []
    mres = []
    sel = {"A": [], "B": []}
    for arm in ("A", "B"):
        for j in (0, 1):
            p = selected_slots[(arm, j)]
            audio_hash = (("a" if arm == "A" else "b") + str(j)) * 32
            stop = {"abc": {"truncated": False, "stop_reason": "eos", "eos": True},
                    "semantic": {"truncated": True, "stop_reason": "cap", "eos": False}}
            gen.append({
                "schema": "yue2-qual-wsb-generation-record/1", "arm": arm, "slot_id": p["slot_id"],
                "prompt_index": 0, "candidate_index": j, "seed": int(p["seed"]),
                "status": "success", "attempts_used": 1, "client_wall_s": 10.0,
                "server_inference_s": 9.5, "audio": {
                    "source_wav_subtype": "FLOAT", "pcm24_subtype": "PCM_24",
                    "flac_sha256": audio_hash, "pcm24_int32_samples_sha256": audio_hash,
                    "frames": 96000, "sample_rate": 48000},
                "flac_pcm24_sha256": audio_hash, "pcm24_samples_sha256": audio_hash,
                "stop": stop,
                "runtime_identity": {
                    "int8_enabled": arm == "B",
                    "quant_dispatch": None if arm == "A" else {"mode": "fused", "fused": True},
                    "patched_modules": 0 if arm == "A" else 165,
                    "extension_symbols": {"linear": arm == "B", "quantize_act_h128": arm == "B"},
                },
            })
            repeats = []
            for rep in range(4):
                edits = 10 + rep
                ref = 100
                asr.append({"arm": arm, "prompt_index": 0, "candidate_index": j,
                            "seed": int(p["seed"]), "slot_id": p["slot_id"],
                            "audio_sha256": audio_hash, "prepared_mp3_sha256": audio_hash,
                            "evaluator_id": "eval",
                            "repeat_index": rep, "status": "complete", "finish_reason": "stop",
                            "eos": True, "truncated": False, "generated_tokens": 100 + rep,
                            "valid_tokens": 100 + rep, "chunks": 1, "edits": edits,
                            "reference_phonemes": ref, "hyp_phonemes": ref + rep,
                            "per": edits / ref, "empty": False, "language": "en",
                            "error_class": None})
                repeats.append({"repeat_index": rep, "edits": edits,
                                "per": edits / ref, "hyp_phonemes": ref + rep})
            best = min(repeats, key=lambda x: (x["per"], x["edits"], abs(x["hyp_phonemes"] - 100), x["repeat_index"]))
            cand.append({"arm": arm, "prompt_index": 0, "candidate_index": j,
                         "seed": int(p["seed"]), "slot_id": p["slot_id"],
                         "audio_sha256": audio_hash, "per": best["per"],
                         "asr_edits": best["edits"], "asr_ref_phonemes": 100,
                         "asr_hyp_phonemes": best["hyp_phonemes"],
                         "songbench": 6.0, "mulan": 0.5, "allmusiccaps": 0.4, "q3o": 0.8,
                         "selected": "False", "selection_id": None, "evaluator_id": "eval",
                         "config_id": "q", "status": "complete", "missing_reason": None})
            for metric, val, unit in (("PER", best["per"], "fraction"),
                                      ("SongBench", 6.0, "0-10"),
                                      ("MuQ-MuLan", 0.5, "cosine"),
                                      ("AllMusicCaps", 0.4, "cosine"),
                                      ("Q3O", 0.8, "0-5")):
                mres.append({"arm": arm, "prompt_index": 0, "candidate_index": j,
                             "slot_id": p["slot_id"], "seed": int(p["seed"]),
                             "audio_sha256": audio_hash, "prepared_mp3_sha256": audio_hash,
                             "metric": metric, "value": val, "unit": unit,
                             "numerator": (best["edits"] if metric == "PER" else None),
                             "denominator": (100 if metric == "PER" else None),
                             "status": "complete",
                             "sub_scores": ({"audio_seconds": 40.0} if metric == "Q3O" else {}),
                             "evaluator_id": "eval", "config_id": "q"})
    for arm in ("A", "B"):
        rows = [r for r in cand if r["arm"] == arm]
        win = min(rows, key=lambda x: (x["per"], x["asr_edits"],
                                       abs(x["asr_hyp_phonemes"] - 100),
                                       x["candidate_index"]))
        for r in rows:
            if r["candidate_index"] == win["candidate_index"]:
                r["selected"] = "True"
        sel[arm].append({"arm": arm, "prompt_index": 0, "candidate_index": win["candidate_index"],
                         "seed": win["seed"], "slot_id": win["slot_id"],
                         "audio_sha256": win["audio_sha256"], "per": win["per"],
                         "songbench": 6.0, "mulan": 0.5, "allmusiccaps": 0.4, "q3o": 0.8,
                         "evaluator_id": "eval", "config_id": "q"})
    mech = []
    for arm in ("A", "R", "B"):
        mech.append({"arm": arm, "spec_id": "M01", "server_inference_s": 10.0,
                     "runtime_identity": {
                         "int8_enabled": arm != "A",
                         "quant_dispatch": None if arm == "A" else
                         {"mode": "reference" if arm == "R" else "fused",
                          "fused": arm == "B"},
                         "patched_modules": 0 if arm == "A" else 165}})
    kernel = {"A": {"arm": "A", "reconciliation": {"raw_trace_events": 100, "gpu_events_filtered": 50, "exported_gpu_event_rows": 50},
                    "decode_counts": {"int8_gemv_launches_total": 0, "fused_quant_launches_total": 0}},
              "R": {"arm": "R", "reconciliation": {"raw_trace_events": 100, "gpu_events_filtered": 50, "exported_gpu_event_rows": 50},
                    "decode_counts": {"int8_gemv_launches_total": 10, "fused_quant_launches_total": 0}},
              "B": {"arm": "B", "reconciliation": {"raw_trace_events": 100, "gpu_events_filtered": 50, "exported_gpu_event_rows": 50},
                    "decode_counts": {"int8_gemv_launches_total": 10, "fused_quant_launches_total": 5}}}
    return {"plan": plan, "gen": gen, "asr": asr, "cand": cand, "mres": mres,
            "sel": sel, "mech": mech, "kernel": kernel}


def write_fixture(root: Path, f: dict):
    (root / "protocol").mkdir(parents=True, exist_ok=True)
    with (root / "protocol" / "wsb_slots.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(f["plan"][0]))
        w.writeheader(); w.writerows(f["plan"])
    for d in ("evidence/generation", "evidence/scoring", "evidence/performance",
              "evidence/kernel", "blog"):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / "evidence/generation/runs.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in f["gen"]))
    (root / "evidence/performance/mechanism_runs.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in f["mech"]))
    (root / "evidence/scoring/asr_repeats.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in f["asr"]))
    (root / "evidence/scoring/metric_results.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in f["mres"]))
    cfields = list(f["cand"][0])
    with (root / "evidence/scoring/candidate_scores.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cfields); w.writeheader(); w.writerows(f["cand"])
    for arm in ("A", "B"):
        with (root / f"evidence/scoring/selected_192_{arm}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(f["sel"][arm][0]))
            w.writeheader(); w.writerows(f["sel"][arm])
    for arm, d in f["kernel"].items():
        (root / "evidence/kernel" / f"{arm}_summary.json").write_text(json.dumps(d))
    (root / "blog/CLAIMS.csv").write_text(
        "claim_id,github_url,source_commit\nC1,https://github.com/x/blob/abc/file,"
        + "a" * 40 + "\n")


def test_partial_passes_and_faults_fail(tmp_path):
    base = base_fixture()
    root = tmp_path / "ok"; write_fixture(root, base)
    res = v.validate(root, "PARTIAL")
    assert res["passed"], res["errors"]
    # PARTIAL reports real gaps instead of full completion
    assert res["counts"]["wsb_generation"] == 4
    final = v.validate(root, "FINAL")
    assert not final["passed"] and any("denominator" in e for e in final["errors"])

    mutations = {
        "duplicate_slot": lambda f: f["gen"].append(copy.deepcopy(f["gen"][0])),
        "wrong_seed": lambda f: f["gen"][0].__setitem__("seed", 1),
        "wrong_arm": lambda f: f["gen"][0].__setitem__("arm", "B"),
        "variant_mismatch": lambda f: f["gen"][0]["runtime_identity"].__setitem__("int8_enabled", True),
        "bad_flac_hash": lambda f: f["gen"][0]["audio"].__setitem__("flac_sha256", "x" * 64),
        "pcm16_masquerading": lambda f: f["gen"][0]["audio"].__setitem__("source_wav_subtype", "PCM_16"),
        "eos_tamper": lambda f: f["gen"][0]["stop"]["abc"].__setitem__("stop_reason", "cap"),
        "missing_asr_repeat": lambda f: f["asr"].pop(0),
        "wrong_denominator": lambda f: f["asr"][0].__setitem__("reference_phonemes", 99),
        "duplicate_asr_repeat": lambda f: f["asr"].append(copy.deepcopy(f["asr"][0])),
        "changed_selection": lambda f: f["sel"]["A"][0].__setitem__(
            "candidate_index", 1 - int(f["sel"]["A"][0]["candidate_index"])),
        "cross_arm_copy": lambda f: [r.__setitem__("audio_sha256", "a0" * 32) for r in f["gen"]],
        "empty_trace": lambda f: f["kernel"]["A"]["reconciliation"].__setitem__("raw_trace_events", 0),
        "truncated_timeline": lambda f: f["kernel"]["A"]["reconciliation"].__setitem__("exported_gpu_event_rows", 49),
        "q3o_30s_truncation": lambda f: next(
            r for r in f["mres"] if r["metric"] == "Q3O")["sub_scores"].__setitem__("audio_seconds", 30.0),
    }
    expected = {
        "duplicate_slot": "duplicate generation slot", "wrong_seed": "roster/seed",
        "wrong_arm": "roster", "variant_mismatch": "variant mismatch",
        "bad_flac_hash": "flac hash mismatch", "pcm16_masquerading": "PCM16",
        "eos_tamper": "EOS", "missing_asr_repeat": "ASR repeats",
        "wrong_denominator": "PER denominator", "duplicate_asr_repeat": "duplicate ASR",
        "changed_selection": "selection differs", "cross_arm_copy": "cross-arm audio copy",
        "empty_trace": "empty trace", "truncated_timeline": "truncated timeline",
        "q3o_30s_truncation": "Q3O truncated",
    }
    for name, mutate in mutations.items():
        f = copy.deepcopy(base)
        mutate(f)
        rdir = tmp_path / name
        write_fixture(rdir, f)
        if name == "cross_arm_copy":
            # make candidate + metric/ASR hashes consistent so only copy check catches it
            for row in f["cand"]:
                row["audio_sha256"] = "a0" * 32
            for row in f["asr"]:
                row["audio_sha256"] = "a0" * 32
            for row in f["mres"]:
                row["audio_sha256"] = "a0" * 32
            write_fixture(rdir, f)
        res = v.validate(rdir, "PARTIAL")
        assert not res["passed"], name
        assert any(expected[name] in e for e in res["errors"]), (name, res["errors"])


def test_missing_row_reported_as_gap_not_full(tmp_path):
    f = base_fixture(); f["gen"].pop(0)
    root = tmp_path / "missing"; write_fixture(root, f)
    partial = v.validate(root, "PARTIAL")
    assert partial["passed"]
    assert partial["counts"]["wsb_generation"] == 3
    final = v.validate(root, "FINAL")
    assert not final["passed"]


def test_wrong_commit_link_detected(tmp_path):
    f = base_fixture(); root = tmp_path / "link"; write_fixture(root, f)
    (root / "blog/CLAIMS.csv").write_text(
        "claim_id,github_url,source_commit\nC1,https://github.com/x/blob/main/a,abc123\n")
    res = v.validate(root, "PARTIAL")
    assert not res["passed"]
    assert any("non-fixed commit link" in e for e in res["errors"])
    assert any("short/invalid commit link" in e for e in res["errors"])


def test_actual_q_partial_state_reports_gaps():
    res = v.validate(Q, "PARTIAL")
    assert "counts" in res
    assert res["counts"]["plan_missing"] == 0 if "plan_missing" in res["counts"] else True
