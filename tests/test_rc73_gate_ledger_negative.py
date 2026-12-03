"""RC7.3-B B10.1 — negative-control battery for the release-gate generator.

Proves the generator REJECTS false PASS outcomes when evidence is missing,
corrupted, tampered, stale, or self-asserted. Each case copies the real
evidence tree, applies ONE tamper, rebuilds the ledger, and asserts the
targeted gate degrades (and that unrelated gates are unaffected where
specified).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import rc73_gate_ledger as GL  # noqa: E402

EVIDENCE = REPO / "reports"
B = "w7900_rc7_3_b"


def fresh_root(tmp_path: Path) -> Path:
    root = tmp_path / "reports"
    root.mkdir()
    for sub in ("w7900_rc7_3_b", "w7900_rc7_2"):
        shutil.copytree(EVIDENCE / sub, root / sub, symlinks=True)
    return root


def build_ledger(root: Path, ci=None):
    return GL.build(root, ci)


def gate(ledger, gid):
    return ledger.gates[gid] if hasattr(ledger, "gates") else \
        next(r for r in ledger.rows if r["gate"] == gid)["status"]


def status_of(ledger, gid):
    return next(r for r in ledger.rows if r["gate"] == gid)["status"]


def load(root, rel):
    return json.loads((root / rel).read_text())


def save(root, rel, data):
    (root / rel).write_text(json.dumps(data, indent=2))


# ---------------------------------------------------------------- baseline
def test_baseline_ledger_reasonable():
    L = build_ledger(fresh_root(Path("/tmp")) if False else EVIDENCE)
    assert status_of(L, "G01") == "PASS"
    assert status_of(L, "G04") == "PASS"
    assert status_of(L, "G22") == "PASS"
    assert status_of(L, "G46") == "FAIL"
    assert "CONDITIONAL" in status_of(L, "G57")


# 1. missing evidence file
def test_missing_evidence_file(tmp_path):
    root = fresh_root(tmp_path)
    (root / B / "B01_FULL_FROZEN_VERIFICATION.json").unlink()
    L = build_ledger(root)
    assert status_of(L, "G01") == "NOT_RUN"


# 2. corrupted evidence file
def test_corrupted_evidence_file(tmp_path):
    root = fresh_root(tmp_path)
    (root / B / "B01_FULL_FROZEN_VERIFICATION.json").write_text("{corrupted")
    L = build_ledger(root)
    assert status_of(L, "G01") == "FAIL"


# 3. wrong manifest identity
def test_wrong_manifest_identity(tmp_path):
    root = fresh_root(tmp_path)
    d = load(root, f"{B}/B01_FULL_FROZEN_VERIFICATION.json")
    d["manifest"]["git_blob"] = "0" * 40
    save(root, f"{B}/B01_FULL_FROZEN_VERIFICATION.json", d)
    L = build_ledger(root)
    assert status_of(L, "G01") == "FAIL"


# 4. partial rehash presented as full
def test_partial_rehash_as_full(tmp_path):
    root = fresh_root(tmp_path)
    d = load(root, f"{B}/B01_FULL_FROZEN_VERIFICATION.json")
    d["conclusion"]["verified_entries"] = 80074
    save(root, f"{B}/B01_FULL_FROZEN_VERIFICATION.json", d)
    L = build_ledger(root)
    assert status_of(L, "G01") == "FAIL"


# 5. mutation harness error presented as KILLED
def test_harness_error_not_killed(tmp_path):
    root = fresh_root(tmp_path)
    d = load(root, f"{B}/B03_MUTATION_EXECUTION_MATRIX.json")
    for r in d["results"]:
        if r["name"] == "M01_inject_historical_audio":
            r["status"] = "HARNESS_ERROR"
    save(root, f"{B}/B03_MUTATION_EXECUTION_MATRIX.json", d)
    L = build_ledger(root)
    assert status_of(L, "G04") == "FAIL"


# 6. incorrect Q3O scored count / aggregate
def test_wrong_q3o_scored_aggregate(tmp_path):
    root = fresh_root(tmp_path)
    d = load(root, f"{B}/B02_RAW_EVALUATOR_REAUDIT.json")
    d["q3o"]["corrected_mean_0_5"] = 4.69
    save(root, f"{B}/B02_RAW_EVALUATOR_REAUDIT.json", d)
    L = build_ledger(root)
    assert status_of(L, "G22") == "FAIL"


# 7. missing Q3O candidate receipt (flip count wrong)
def test_missing_q3o_receipt_effect(tmp_path):
    root = fresh_root(tmp_path)
    d = load(root, f"{B}/B02_RAW_EVALUATOR_REAUDIT.json")
    d["q3o"]["flips"]["up"] = 72
    save(root, f"{B}/B02_RAW_EVALUATOR_REAUDIT.json", d)
    L = build_ledger(root)
    assert status_of(L, "G22") == "FAIL"


# 8. different audio identity binding
def test_q3o_audio_binding_violation(tmp_path):
    root = fresh_root(tmp_path)
    d = load(root, f"{B}/B02_RAW_EVALUATOR_REAUDIT.json")
    d["q3o"]["corrected_audio_binding_mismatches"] = ["wsb_000_r1_s831019"]
    save(root, f"{B}/B02_RAW_EVALUATOR_REAUDIT.json", d)
    L = build_ledger(root)
    assert status_of(L, "G22") == "FAIL"


# 9. wrong evaluator arm identity
def test_wrong_evaluator_arm(tmp_path):
    root = fresh_root(tmp_path)
    d = load(root, f"{B}/B02_RAW_EVALUATOR_REAUDIT.json")
    d["q3o"]["corrected_identity_sha256_set"] = ["e1f616505045e7d8c8ffc010034bc0caab8bef21df726cc0fb7ce1cc9c442286"]
    save(root, f"{B}/B02_RAW_EVALUATOR_REAUDIT.json", d)
    L = build_ledger(root)
    assert status_of(L, "G22") == "FAIL"


# 10. GPU receipt from another run/device
def test_foreign_gpu_identity(tmp_path):
    root = fresh_root(tmp_path)
    d = load(root, f"{B}/B02_RAW_GENERATION_REAUDIT.json")
    d["contract_bindings_from_fresh_audit"]["gpu_uuid"] = "foreign-uuid-1234"
    save(root, f"{B}/B02_RAW_GENERATION_REAUDIT.json", d)
    L = build_ledger(root)
    assert status_of(L, "G08") == "FAIL"


# 11. stale fresh-workspace result
def test_stale_fresh_workspace_result(tmp_path):
    root = fresh_root(tmp_path)
    d = load(root, f"{B}/B06_FIVE_METRIC_PHYSICAL_RECEIPTS.json")
    d["verdict"] = "STALE"
    save(root, f"{B}/B06_FIVE_METRIC_PHYSICAL_RECEIPTS.json", d)
    L = build_ledger(root)
    assert status_of(L, "G41") == "FAIL"


# 12. same-host result presented as independent-host (self-asserted)
def test_same_host_cannot_self_assert_independence(tmp_path):
    root = fresh_root(tmp_path)
    d = load(root, f"{B}/B06_FIVE_METRIC_PHYSICAL_RECEIPTS.json")
    d["independent_host"] = True
    d["second_host_gpu_uuid"] = "1111-2222"
    save(root, f"{B}/B06_FIVE_METRIC_PHYSICAL_RECEIPTS.json", d)
    L = build_ledger(root)
    assert status_of(L, "G47") == "NOT_RUN"  # self-assertion ignored


# 13. missing/self-asserted author acceptance
def test_author_acceptance_requires_external_record(tmp_path):
    root = fresh_root(tmp_path)
    forged = {"accepted": True, "note": "trust me"}
    (root / B / "B10_EXTERNAL_ACCEPTANCE_AUTHOR.json").write_text(json.dumps(forged))
    L = build_ledger(root)
    assert status_of(L, "G53") == "NOT_RUN"  # missing signed_by + external URL


def test_author_acceptance_valid_external_record_passes(tmp_path):
    root = fresh_root(tmp_path)
    rec = {"accepted": True, "signed_by": "YuE2 author",
           "external_record_url": "https://example/acceptance"}
    (root / B / "B10_EXTERNAL_ACCEPTANCE_AUTHOR.json").write_text(json.dumps(rec))
    L = build_ledger(root)
    assert status_of(L, "G53") == "PASS"


# 14. historical CI reused for a new commit
def test_stale_ci_receipt_rejected(tmp_path):
    root = fresh_root(tmp_path)
    ci = {"head_sha": "0" * 40,
          "check_runs": [{"name": "cpu", "conclusion": "success"},
                          {"name": "q3o", "conclusion": "success"}]}
    L = build_ledger(root, ci)
    assert status_of(L, "G56") == "FAIL"  # receipt not bound to HEAD


def test_valid_ci_receipt_passes_only_when_bound(tmp_path):
    root = fresh_root(tmp_path)
    head = GL.git_head()
    ci = {"head_sha": head,
          "check_runs": [{"name": "cpu", "conclusion": "success"},
                          {"name": "q3o-moe-cpu-numerics", "conclusion": "success"}]}
    L = build_ledger(root, ci)
    assert status_of(L, "G56") == "PASS"


def test_failing_ci_receipt(tmp_path):
    root = fresh_root(tmp_path)
    ci = {"head_sha": GL.git_head(),
          "check_runs": [{"name": "cpu", "conclusion": "failure"}]}
    L = build_ledger(root, ci)
    assert status_of(L, "G56") == "PENDING"


# 15. duration FAIL cannot be hidden in the combined verdict
def test_duration_fail_not_hidden_in_g57(tmp_path):
    L = build_ledger(fresh_root(tmp_path))
    g46 = next(r for r in L.rows if r["gate"] == "G46")
    g57 = next(r for r in L.rows if r["gate"] == "G57")
    assert g46["status"] == "FAIL"
    assert "READY" not in g57["status"].split(" ")[0] + "READY" or "CONDITIONAL" in g57["status"]
    assert "READY" in g57["status"] and "CONDITIONAL" in g57["status"]


def test_mandatory_failure_blocks_release(tmp_path):
    root = fresh_root(tmp_path)
    d = load(root, f"{B}/B03_MUTATION_EXECUTION_MATRIX.json")
    for r in d["results"]:
        r["status"] = "SURVIVED"
    save(root, f"{B}/B03_MUTATION_EXECUTION_MATRIX.json", d)
    L = build_ledger(root)
    assert status_of(L, "G57") == "BLOCKED"


def test_cancel_resume_gate_requires_actual_evidence(tmp_path):
    root = fresh_root(tmp_path)
    d = load(root, f"{B}/B09_GENERATION_CANCEL_RESUME_RECEIPTS.json")
    d["verdicts"]["ACTIVE_CANCELLATION_PASS"] = False
    save(root, f"{B}/B09_GENERATION_CANCEL_RESUME_RECEIPTS.json", d)
    L = build_ledger(root)
    assert status_of(L, "G42") == "FAIL"
