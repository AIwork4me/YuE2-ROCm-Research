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
