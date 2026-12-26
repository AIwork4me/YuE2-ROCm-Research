"""R3/execution-v1.2 regression tests: backlog draining and remote set-difference
publishing.

Covers 32/64/100-record backlogs, <=16-row immutable shards, canonical unique
views, superseding a slot while preserving immutable shard history, and the
publisher refusing to clear pending state when local-minus-remote is non-empty.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

Q = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = Q / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _init_fixture(tmp_path: Path):
    repo = tmp_path / "repo"
    q = repo / "research/yue2-int8-blog/qualification-v1.1"
    (q / "evidence/shards").mkdir(parents=True)
    (q / "evidence/generation").mkdir(parents=True)
    (q / "STATUS.json").write_text(json.dumps({
        "updated_utc": None,
        "generation": {"wsb_completed_slots": 0, "wsb_arm_A_completed": 0,
                       "wsb_arm_B_completed": 0, "wsb_pairs_completed": 0,
                       "shards_completed": 0},
        "remote": {},
    }))
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    for k, v in (("user.name", "test"), ("user.email", "test@example.invalid")):
        subprocess.run(["git", "config", k, v], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)
    return repo, q


def _records(n: int):
    rows = []
    for k in range(n):
        arm = "A" if k % 2 == 0 else "B"
        i, c = divmod(k // 2, 2)
        sid = f"{arm}_p{i:03d}_c{c}"
        rows.append({
            "schema": "yue2-qual-wsb-generation-record/1", "arm": arm, "slot_id": sid,
            "block": 1, "slot_ordinal": k + 1, "prompt_index": i,
            "candidate_index": c, "seed": 831001 + i, "pair_id": f"p{i:03d}_c{c}",
            "status": "success", "attempts_used": 1,
            "client_wall_s": 100.0 + k, "flac_pcm24_sha256": f"{k:064x}",
            "config_hash": "cfg", "identity_digest": "id",
        })
    return rows


def _run_publish(monkeypatch, module, repo, q, ledger):
    monkeypatch.setattr(module, "REPO", repo)
    monkeypatch.setattr(module, "Q", q)
    monkeypatch.setenv("YUE2_QUAL_LEDGER", str(ledger))
    monkeypatch.setattr(sys, "argv", ["publish_shard.py", "--no-push", "--force"])
    return module.main()


def test_backlog_32_64_100_published_completely_in_immutable_shards(tmp_path, monkeypatch):
    mod = load_script("publish_shard.py")
    for n in (32, 64, 100):
        sub = tmp_path / f"case_{n}"
        repo, q = _init_fixture(sub)
        ledger = sub / "state/wsb/ledger"
        ledger.mkdir(parents=True)
        rows = _records(n)
        (ledger / "completed.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows))
        rc = _run_publish(monkeypatch, mod, repo, q, ledger)
        assert rc == 0
        index = json.loads((q / "evidence/shards/shard_index.json").read_text())
        expected_shards = (n + 15) // 16
        assert len(index["shards"]) == expected_shards
        assert all(sh["rows"] <= 16 for sh in index["shards"])
        assert len(index["published_slot_ids"]) == n
        assert len(index["published_record_hashes"]) == n
        runs = [json.loads(x) for x in
                (q / "evidence/generation/runs.jsonl").read_text().splitlines() if x.strip()]
        assert len(runs) == n
        assert len({(r["arm"], r["slot_id"]) for r in runs}) == n
        # no-op rerun must not create shards
        rc2 = _run_publish(monkeypatch, mod, repo, q, ledger)
        assert rc2 == 0
        index2 = json.loads((q / "evidence/shards/shard_index.json").read_text())
        assert len(index2["shards"]) == expected_shards


def test_supersede_keeps_old_shard_and_canonical_view_unique(tmp_path, monkeypatch):
    mod = load_script("publish_shard.py")
    repo, q = _init_fixture(tmp_path)
    ledger = tmp_path / "state/wsb/ledger"
    ledger.mkdir(parents=True)
    rows = _records(8)
    (ledger / "completed.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert _run_publish(monkeypatch, mod, repo, q, ledger) == 0
    old_shard = q / "evidence/shards/shard_index.json"
    idx1 = json.loads(old_shard.read_text())
    old_bytes = (q / "evidence/shards" / idx1["shards"][0]["shard"]).read_bytes()
    changed = _records(8)
    changed[0]["flac_pcm24_sha256"] = "f" * 64
    (ledger / "completed.jsonl").write_text("".join(json.dumps(r) + "\n" for r in changed))
    assert _run_publish(monkeypatch, mod, repo, q, ledger) == 0
    idx2 = json.loads(old_shard.read_text())
    assert len(idx2["shards"]) == 2
    assert (q / "evidence/shards" / idx1["shards"][0]["shard"]).read_bytes() == old_bytes
    runs = [json.loads(x) for x in
            (q / "evidence/generation/runs.jsonl").read_text().splitlines() if x.strip()]
    assert len(runs) == 8
    by_key = {(r["arm"], r["slot_id"]): r for r in runs}
    assert by_key[("A", "A_p000_c0")]["flac_pcm24_sha256"] == "f" * 64


def test_publisher_keeps_pending_when_local_minus_remote_non_empty(tmp_path, monkeypatch):
    pubmod = load_script("publisher.py")
    repo, q = _init_fixture(tmp_path)
    state = tmp_path / "state"
    ledger = state / "wsb/ledger"
    ledger.mkdir(parents=True)
    rows = _records(32)
    (ledger / "completed.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (ledger / "publish_requests.jsonl").write_text(json.dumps({"reason": "backlog32"}) + "\n")
    pub = pubmod.Publisher(state, repo=repo, branch="test", title="t")
    monkeypatch.setattr(pub, "update_public_views", lambda: None)
    monkeypatch.setattr(pub, "stage_reviewed", lambda: None)
    calls = {"n": 0}

    def fake_push_and_verify(head, allow_noop=True, base_commit=None):
        calls["n"] += 1
        return {"verified_utc": "2026-01-01T00:00:00Z", "commit": head,
                "files": [], "pushed": False}

    monkeypatch.setattr(pub, "push_and_verify", fake_push_and_verify)
    # remote reports only 16 verified of 32 local -> pending must remain, no clear
    monkeypatch.setattr(pub, "remote_read", lambda sub, ref: json.dumps({
        "published_record_hashes": {f"{r['arm']}:{r['slot_id']}": "x" for r in rows[:16]},
    }).encode())
    res = pub.drain(force=False)
    assert res["pending_remaining"] == 16
    st = pub._state()
    assert st["consumed_requests"] == 0
    assert len(st["pending_outbox"]) == 1
    # remote catches up -> pending is cleared only after zero difference
    monkeypatch.setattr(pub, "remote_read", lambda sub, ref: json.dumps({
        "published_record_hashes": {f"{r['arm']}:{r['slot_id']}": "x" for r in rows},
    }).encode())
    res2 = pub.drain(force=False)
    assert res2["pending_remaining"] == 0
    st2 = pub._state()
    assert st2["consumed_requests"] == 1
    assert st2["pending_outbox"] == []
