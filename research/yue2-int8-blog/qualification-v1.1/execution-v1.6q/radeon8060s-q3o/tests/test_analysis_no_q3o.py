#!/usr/bin/env python3
"""CPU regression tests: with NO valid Q3O data the statistics must report null + PENDING and never
NaN / Infinity / a fake [0, 0] interval; with Q3O rows present they complete. Also checks the Q3O join
refuses non-valid rows (not_applicable / failed / truncated / out of range) in both scripts."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
F = HERE.parent
ANALYSIS = F / "analysis"
PY = sys.executable


def _write_jsonl(p: Path, rows):
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def e_dir(tmp_path: Path):
    """Minimal but schema-faithful v1.5 E dir: 2 prompts x 2 candidates, 4 ASR repeats each, 4 metrics."""
    slots = []
    for pi, lang in ((0, "zh"), (1, "en")):
        for ci in (0, 1):
            slot = f"B_p{pi:03d}_c{ci}"
            slots.append({"slot_id": slot, "prompt_index": pi, "candidate_index": ci, "seed": 831001 + pi * 2 + ci, "lang": lang,
                          "flac": f"{pi}{ci}" * 32, "mp3": f"{ci}{pi}" * 32})
    reps = []
    for s in slots:
        for r in range(4):
            edits = (3 - r) if s["candidate_index"] == 0 else (9 - r)
            reps.append({"slot_id": s["slot_id"], "prompt_index": s["prompt_index"], "candidate_index": s["candidate_index"], "seed": s["seed"], "repeat_index": r,
                         "per": edits * 0.01, "edits": edits, "reference_phonemes": 1000, "hyp_phonemes": 1000 + (r - 2), "audio_sha256": s["flac"], "truncated": False, "status": "complete"})
    _write_jsonl(tmp_path / "asr_repeats_native_B.jsonl", reps)
    mr = []
    for s in slots:
        best_edits = 0 if s["candidate_index"] == 0 else 6  # repeats r=3 -> edits 0 / 6
        for metric, val in (("PER", best_edits * 0.01), ("SongBench", 6.5 + s["candidate_index"]), ("MuQ-MuLan", 0.5), ("AllMusicCaps", 0.4)):
            mr.append({"slot_id": s["slot_id"], "metric": metric, "status": "complete", "value": val, "audio_sha256": s["flac"],
                       "prompt_index": s["prompt_index"], "candidate_index": s["candidate_index"], "seed": s["seed"]})
    _write_jsonl(tmp_path / "metric_results_B.jsonl", mr)
    man = tmp_path / "Q3O_AUDIO_TRANSFER_MANIFEST.csv"
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["slot_id", "prompt_index", "candidate_index", "seed", "lang", "flac_sha256", "q3o_audio_sha256", "same_audio_h_ref", "h_ref_slot_id"])
        for s in slots:
            w.writerow([s["slot_id"], s["prompt_index"], s["candidate_index"], s["seed"], s["lang"], s["flac"], s["mp3"], 0, ""])
    return tmp_path, man, slots


def _q3o_row(s, **over):
    row = {"slot_id": s["slot_id"], "prompt_index": s["prompt_index"], "candidate_index": s["candidate_index"], "seed": s["seed"], "language": s["lang"],
           "flac_sha256": s["flac"], "audio_sha256_mp3": s["mp3"], "status": "complete", "score": 4.0, "finish_reason": "stop", "invalid_score_count": 0,
           "truncated": False, "model_identity": "Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822fb6be9555850f06dfe95f2d7e695", "evaluator_id": "wsb_metrics-2026.09.09.2-rocm101-patched-v14",
           "generated_tokens": 100, "prompt_tokens": 2000}
    row.update(over)
    return row


def _run_five(e: Path, man: Path, q3o: Path, out: Path):
    return subprocess.run([PY, str(ANALYSIS / "wsb_five_metrics.py"), "--e", str(e), "--manifest", str(man), "--q3o-results", str(q3o), "--out", str(out)],
                          capture_output=True, text=True)


def test_no_q3o_gives_null_pending_not_nan(tmp_path, e_dir):
    e, man, slots = e_dir
    q3o = tmp_path / "Q3O_RESULTS_B.jsonl"; q3o.write_text("", encoding="utf-8")
    out = tmp_path / "out5"
    r = _run_five(e, man, q3o, out)
    assert r.returncode == 0, r.stderr[-800:]
    text = (out / "WSB_FIVE_METRICS_SUMMARY.json").read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text, "statistics leaked NaN/Infinity"
    summ = json.loads(text)
    for pop in ("all_384", "selected_192"):
        t = summ[pop]
        assert t["q3o_mean"] is None and t["q3o_ci95_low"] is None and t["q3o_ci95_high"] is None
        assert t["q3o_status"] == "PENDING" and t["q3o_ci95_status"] == "PENDING"
        # the other four metrics are still complete with real CIs
        assert t["per_micro_percent"] is not None and t["per_ci95_low"] is not None and t["songbench_mean"] is not None
    dist = json.loads((out / "Q3O_DISTRIBUTION.json").read_text(encoding="utf-8"))
    assert dist["all_384"]["n"] == 0 and dist["all_384"]["mean"] is None and dist["all_384"]["status"] == "PENDING"
    ci_csv = (out / "WSB_BOOTSTRAP_CI.csv").read_text(encoding="utf-8")
    assert "nan" not in ci_csv.lower() and "inf" not in ci_csv.lower()
    assert summ["q3o_joined"] == 0


def test_q3o_rows_complete_and_non_valid_rows_are_refused(tmp_path, e_dir):
    e, man, slots = e_dir
    good = [_q3o_row(s) for s in slots[:2]]
    bad = [_q3o_row(slots[2], status="not_applicable", score=None), _q3o_row(slots[3], finish_reason="length"),
           _q3o_row(slots[3], score=5.5), _q3o_row(slots[3], invalid_score_count=1), _q3o_row(slots[3], truncated=True)]
    q3o = tmp_path / "Q3O_RESULTS_B.jsonl"; _write_jsonl(q3o, good + bad)
    out = tmp_path / "out5b"
    r = _run_five(e, man, q3o, out)
    assert r.returncode == 0, r.stderr[-800:]
    summ = json.loads((out / "WSB_FIVE_METRICS_SUMMARY.json").read_text(encoding="utf-8"))
    assert summ["q3o_joined"] == 2  # only the two valid rows joined
    assert summ["all_384"]["q3o_status"] == "PARTIAL 2/4" and summ["all_384"]["q3o_mean"] == 4.0
    audit = json.loads((out / "WSB_SELECTION_AUDIT.json").read_text(encoding="utf-8"))
    assert audit["q3o_participates_in_selection"] is False


def test_cross_device_no_data_is_pending_without_nan(tmp_path, e_dir):
    e, man, slots = e_dir
    v13 = tmp_path / "v13.jsonl"
    _write_jsonl(v13, [{"slot_id": s["slot_id"], "metric": "Q3O", "status": "complete", "value": 4.0, "audio_sha256": s["flac"], "seed": s["seed"],
                        "prompt_index": s["prompt_index"], "candidate_index": s["candidate_index"], "sub_scores": {"model_identity": "Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822fb6be9555850f06dfe95f2d7e695"}} for s in slots])
    q3o = tmp_path / "Q3O_RESULTS_B.jsonl"; q3o.write_text("", encoding="utf-8")
    out = tmp_path / "outx"
    r = subprocess.run([PY, str(ANALYSIS / "q3o_cross_device.py"), "--q3o-results", str(q3o), "--v13-metric-results", str(v13), "--manifest", str(man), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    text = (out / "Q3O_CROSS_DEVICE_COMPARISON.json").read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    st = json.loads(text)
    assert st["comparable_n"] == 0 and st["status"] == "PENDING" and st["paired_mean_diff_ci95"] is None and st["pearson"] is None


def test_cross_device_excludes_mixed_model_audio_target(tmp_path, e_dir):
    e, man, slots = e_dir
    v13 = [{"slot_id": s["slot_id"], "metric": "Q3O", "status": "complete", "value": 4.0, "audio_sha256": s["flac"], "seed": s["seed"],
            "prompt_index": s["prompt_index"], "candidate_index": s["candidate_index"],
            "sub_scores": {"model_identity": "Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822fb6be9555850f06dfe95f2d7e695"}} for s in slots]
    # make slots comparable via the manifest (h_ref = itself)
    with open(man, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["same_audio_h_ref"] = "1"; r["h_ref_slot_id"] = r["slot_id"]
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    v13p = tmp_path / "v13.jsonl"; _write_jsonl(v13p, v13)
    q = [_q3o_row(slots[0], score=4.5),                        # comparable
         _q3o_row(slots[1], score=4.0, flac_sha256="ff" * 32),  # different audio (schema mismatch) -> excluded
         _q3o_row(slots[2], score=4.0, model_identity="Qwen/Other@0000"),  # different model -> excluded
         _q3o_row(slots[3], status="not_applicable", score=None)]  # not valid -> excluded
    q3o = tmp_path / "Q3O_RESULTS_B.jsonl"; _write_jsonl(q3o, q)
    out = tmp_path / "outx2"
    r = subprocess.run([PY, str(ANALYSIS / "q3o_cross_device.py"), "--q3o-results", str(q3o), "--v13-metric-results", str(v13p), "--manifest", str(man), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    st = json.loads((out / "Q3O_CROSS_DEVICE_COMPARISON.json").read_text(encoding="utf-8"))
    assert st["comparable_n"] == 1 and st["excluded"].get("local_flac_sha_mismatch_or_missing") == 1
    assert st["excluded"].get("model_identity_differs") == 1 and st["excluded"].get("local_not_complete") == 1
    assert st["status"] == "COMPLETE" and st["score_max_abs_diff"] == 0.5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
