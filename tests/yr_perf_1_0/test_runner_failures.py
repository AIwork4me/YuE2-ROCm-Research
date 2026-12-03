import json
from pathlib import Path
import sys

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "yr_perf_1_0"))

from export_baseline import export
import server_baseline


def test_started_without_terminal_receipt_is_preserved(tmp_path):
    marker = tmp_path / "started.json"
    record = {"mission_id": "YR-PERF-1.0", "experiment_id": "WP01-cold-cli", "run_id": "a" * 32,
              "attempt_id": "a" * 32, "roster_slot_id": "A1-en", "thermals": "fresh_process", "status": "STARTED",
              "command": ["private/lyrics.json"]}
    marker.write_text(json.dumps(record), encoding="utf-8")
    published = export(marker)
    assert published["status"] == "INTERRUPTED_OR_UNFINISHED"
    assert "command" not in published
    record["roster_slot_id"] = "sensitive arbitrary text"
    marker.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="roster_slot_id"):
        export(marker)


def test_server_start_failure_preserves_every_repeat(tmp_path, monkeypatch):
    engine = tmp_path / "engine.exe"
    engine.write_bytes(b"fixture")
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"cot": "full", "steps": 32, "solver": "midpoint", "duration": 360,
                                   "output_format": "wav16", "lm_seed": 1, "seed": 1,
                                   "lm_batch_size": 1, "synth_batch_size": 1}), encoding="utf-8")

    def failed_launch(*args, **kwargs):
        raise OSError("test launch failure")

    out = tmp_path / "out"
    monkeypatch.setattr(server_baseline.subprocess, "Popen", failed_launch)
    monkeypatch.setattr(sys, "argv", ["server_baseline.py", "--engine", str(engine), "--model", str(engine),
                                     "--vae", str(engine), "--request", str(request), "--output-root", str(out),
                                     "--slot", "test", "--ad-hoc", "--repeats", "3"])
    assert server_baseline.main() == 1
    receipts = [json.loads(p.read_text(encoding="utf-8")) for p in out.rglob("receipt.json")]
    assert len(receipts) == 3
    assert len({r["attempt_id"] for r in receipts}) == 3
    assert {r["status"] for r in receipts} == {"FAILED"}
