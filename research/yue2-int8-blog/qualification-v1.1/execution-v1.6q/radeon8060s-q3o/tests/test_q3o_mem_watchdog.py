#!/usr/bin/env python3
"""CPU regression tests for the independent memory watchdog (q3o_mem_watchdog.py): the stage follower keeps
an operator open until its exit event (even across polls with no new events), survives bad/partial lines,
and the sampler row never raises when no operator/event exists (the crash that silenced the external
sampler in the first full-model runs)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import q3o_mem_watchdog as wd  # noqa: E402


def _ev(ev, op, **kw):
    return json.dumps({"ev": ev, "op": op, "elapsed_s": 1.0, "alloc": 100, "reserved": 200, **kw}) + "\n"


def test_operator_stays_open_across_polls_without_new_events(tmp_path):
    f = tmp_path / "STAGES.jsonl"
    f.write_text(_ev("meta", "start") + _ev("enter", "conv2d1"), encoding="utf-8")
    off, stack, last = wd.read_last_stage(f, 0)
    assert [e["op"] for e in stack] == ["conv2d1"] and last["op"] == "conv2d1"
    # three polls with NO new events: still open (this was the lost-open-operator bug)
    for _ in range(3):
        off, stack, last = wd.read_last_stage(f, off, stack, last)
        assert [e["op"] for e in stack] == ["conv2d1"]
    with open(f, "a", encoding="utf-8") as fh:
        fh.write(_ev("enter", "conv2d2") + _ev("exit", "conv2d2"))
    off, stack, last = wd.read_last_stage(f, off, stack, last)
    assert [e["op"] for e in stack] == ["conv2d1"] and last["ev"] == "exit"
    with open(f, "a", encoding="utf-8") as fh:
        fh.write(_ev("exit", "conv2d1"))
    off, stack, last = wd.read_last_stage(f, off, stack, last)
    assert stack == []


def test_partial_line_is_re_read_next_time_and_bad_lines_skipped(tmp_path):
    f = tmp_path / "STAGES.jsonl"
    # four complete lines (one of them garbage), then a PARTIAL line: the writer was interrupted after
    # emitting the exit event without its closing brace and newline
    complete = [json.dumps({"ev": "enter", "op": "a"}), "not json", json.dumps({"ev": "exit", "op": "a"}), json.dumps({"ev": "enter", "op": "b"})]
    partial = json.dumps({"ev": "exit", "op": "b"})[:-1]
    f.write_bytes(("\n".join(complete) + "\n" + partial).encode("utf-8"))
    off, stack, last = wd.read_last_stage(f, 0)
    assert [e["op"] for e in stack] == ["b"] and last["op"] == "b"  # partial line not consumed, bad line skipped
    with open(f, "ab") as fh:
        fh.write(b"}\n")  # the writer finishes the line
    off, stack, last = wd.read_last_stage(f, off, stack, last)
    assert stack == [] and last["ev"] == "exit" and last["op"] == "b"


def test_missing_stage_file_is_not_fatal(tmp_path):
    off, stack, last = wd.read_last_stage(tmp_path / "nope.jsonl", 0)
    assert off == 0 and stack == [] and last is None


def test_build_rec_never_raises_without_operator_or_event():
    st = {"State": "R", "VmRSS": 100, "RssAnon": 90, "VmSwap": 0}
    rec = wd.build_rec(None, None, st, {}, 1000.0, now=1002.0)
    assert rec["open_operator"] is None and rec["gpu_allocated_bytes"] is None and rec["last_event"] is None
    assert rec["VmRSS_kB"] == 100 and rec["elapsed_s"] == 2.0 and rec["worker_state"] == "R"
    rec2 = wd.build_rec(None, {"op": "x", "alloc": 7}, st, {"wsl_MemAvailable_kB": 5}, 1000.0, now=1001.0)
    assert rec2["gpu_allocated_bytes"] == 7 and rec2["wsl_MemAvailable_kB"] == 5
    rec3 = wd.build_rec({"op": "conv2d1", "elapsed_s": 0.5, "alloc": 11, "reserved": 22}, None, st, {}, 1000.0, now=1010.0)
    assert rec3["open_operator"] == "conv2d1" and rec3["open_operator_age_s"] == 9.5 and rec3["gpu_allocated_bytes"] == 11


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
