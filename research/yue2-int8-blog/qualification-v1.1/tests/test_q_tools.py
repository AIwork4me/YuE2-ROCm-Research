"""CPU-only regression tests for Q protocol, plans, redaction and safety tools."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

Q = Path(__file__).resolve().parents[1]
REPO = Q.parents[2]


def load_script(name: str):
    path = Q / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_wsb_plan_self_test_and_counts():
    out = subprocess.check_output(
        [sys.executable, str(Q / "scripts" / "build_wsb_plan.py"), "--self-test"],
        text=True)
    assert "PLAN SELF-TEST PASS" in out
    rows = list(csv.DictReader((Q / "protocol" / "wsb_slots.csv").open()))
    assert len(rows) == 768
    assert len({r["slot_id"] for r in rows}) == 768
    assert sum(1 for r in rows if r["arm"] == "A") == 384
    assert sum(1 for r in rows if r["arm"] == "B") == 384
    assert len({(r["prompt_index"], r["candidate_index"]) for r in rows}) == 384
    assert hashlib.sha256((Q / "protocol" / "wsb_slots.csv").read_bytes()).hexdigest() == \
        "83c9fc709e5b4b45e7db51b0427efb94f9f0b15374b1e0ec18ce8fa8220d7c37"


def test_mechanism_roster_and_preregistration():
    proto = json.loads((Q / "protocol" / "PREREGISTRATION.json").read_text())
    assert len(proto["mechanism_specs"]) == 31
    rows = list(csv.DictReader((Q / "protocol" / "mechanism_slots.csv").open()))
    assert len(rows) == 93
    assert {r["arm"] for r in rows} == {"A", "R", "B"}
    for arm in ("A", "R", "B"):
        assert sum(1 for r in rows if r["arm"] == arm) == 31
    # every AB/BA pair keeps R in the middle
    by_spec = {}
    for r in rows:
        by_spec.setdefault(r["spec_id"], []).append(r["arm"])
    assert all(v in (["A", "R", "B"], ["B", "R", "A"]) for v in by_spec.values())
    assert proto["wsb_generation"]["slots"] == 768
    assert proto["evaluation"]["budgets"]["metric_results_target"] == 3840


def test_public_guard_and_safety_scan():
    out = subprocess.check_output(
        [sys.executable, str(REPO / "scripts" / "public_evidence_guard.py")],
        text=True)
    assert "PASS" in out
    qfiles = sorted(str(p.relative_to(REPO)) for p in Q.rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts)
    out = subprocess.check_output(
        [sys.executable, str(Q / "scripts" / "scan_publish_safety.py"),
         "--root", str(REPO), "--paths", *[f for f in qfiles if f]],
        text=True)
    assert "PASS" in out


def test_scanner_detects_leaks_and_archive_manifest_is_anonymous(tmp_path):
    scanner = load_script("scan_publish_safety.py")
    bad = tmp_path / "bad.json"
    mount_src = "host" + ":/export on " + "/work" + "space type nfs4"
    host_path = "/work" + "space/secret"
    vol_id = "pvc-" + "0123456789abcdef"
    bad.write_text(json.dumps({"mount": mount_src, "path": host_path, "id": vol_id}))
    issues = scanner.scan_text(bad, bad.read_text())
    assert len(issues) == 3
    good = tmp_path / "good.json"
    good.write_text('{"volume_alias": "volume_archive", "sha256": "abc", "bytes": 12}')
    assert scanner.scan_text(good, good.read_text()) == []

    # Build archive manifest against synthetic tree and assert no private data.
    import shutil
    root = tmp_path / "archive"
    (root / "restricted" / "asr").mkdir(parents=True)
    (root / "raw" / "traces").mkdir(parents=True)
    (root / "restricted" / "asr" / "a.txt").write_text("private transcript")
    (root / "raw" / "traces" / "t.json").write_text("{}")
    out = tmp_path / "public.json"
    script = REPO / "research" / "yue2-int8-blog" / "scripts" / "archive_raw_manifest.py"
    subprocess.run([sys.executable, str(script), "--persistent-root", str(root),
                    "--out-public", str(out)], check=True, capture_output=True)
    pub = json.loads(out.read_text())
    text = out.read_text()
    assert "nfs_mount" not in pub and "persistent_root" not in pub
    assert str(tmp_path) not in text
    assert pub["volume_alias"] == "volume_archive"
    assert len(pub["restricted_asr_transcripts"]) == 1
    assert "private transcript" not in text


def test_redaction_rules_preserve_numeric_claims():
    mod = load_script("redact_public_evidence.py")
    old_env = {
        "gpu_gcn_arch": "gfx1100", "torch": "2.14.0+rocm10.1.0",
        "workspace_mount": "host" + ":/x on " + "/work" + "space type nfs4",
        "nfs_persistent_dir": "/work" + "space/persistent",
        "workspace_free_bytes": 123,
    }
    new = mod.redact_environment(old_env)
    assert new["gpu_gcn_arch"] == "gfx1100"
    assert new["torch"] == "2.14.0+rocm10.1.0"
    assert new["volume_free_bytes_at_capture"] == 123
    assert "workspace_mount" not in new and "nfs_persistent_dir" not in new
    nfs = mod.redact_nfs({"roundtrip_sha256_match": True,
                          "nfs_mount": "host" + ":/x on /y",
                          "persistent_root": "/work" + "space/p", "free_bytes": 9})
    assert nfs["roundtrip_sha256_match"] is True
    assert "nfs_mount" not in nfs and "persistent_root" not in nfs


def test_old_package_manifests_exclude_q_and_verify_claims():
    # Old package claims and hashes must still verify after redaction.
    out = subprocess.check_output(
        [sys.executable, str(Q.parent / "scripts" / "verify_public_package.py"),
         "--package", str(Q.parent)], text=True)
    assert "VERIFY PASS" in out
    old_manifest = json.loads(
        (Q.parent / "evidence/manifests/PUBLIC_FILES_SHA256.json").read_text())
    assert not any(k.startswith("qualification-v1.1/") for k in old_manifest["files"])
    for rel, ent in old_manifest["files"].items():
        p = Q.parent / rel
        if p.is_file():
            assert hashlib.sha256(p.read_bytes()).hexdigest() == ent["sha256"], rel
