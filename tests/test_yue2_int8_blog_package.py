"""CPU-only checks for the YuE2 INT8 W7900 blog evidence package."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "research" / "yue2-int8-blog"


def test_verify_public_package_passes():
    out = subprocess.check_output(
        [sys.executable, str(PKG / "scripts" / "verify_public_package.py"),
         "--package", str(PKG)], text=True)
    assert "VERIFY PASS" in out


def test_public_evidence_guard_passes():
    out = subprocess.check_output([sys.executable, str(ROOT / "scripts" / "public_evidence_guard.py")], text=True)
    assert "PASS" in out


def test_claim_ledger_and_formal_counts():
    with (PKG / "blog" / "CLAIMS.csv").open(encoding="utf-8") as f:
        claims = list(csv.DictReader(f))
    assert len(claims) >= 150
    assert all(c["claim_id"].startswith("C") for c in claims)
    rows = [json.loads(x) for x in (PKG / "evidence/formal/formal_requests_public.jsonl").read_text().splitlines() if x.strip()]
    assert len(rows) == 62
    assert sum(1 for r in rows if r["variant"] == "bf16") == 31
    assert sum(1 for r in rows if r["variant"] == "int8") == 31
    assert len({r["spec_id"] for r in rows}) == 31
