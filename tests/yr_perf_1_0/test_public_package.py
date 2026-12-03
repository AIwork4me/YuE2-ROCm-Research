from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from public_evidence_guard import inspect_file


def test_public_mission_fields():
    paths = [ROOT / "reports/windows_gfx1151_yr_perf_1_0", ROOT / "research/windows_gfx1151/yr_perf_1_0"]
    findings = []
    for directory in paths:
        for file in directory.iterdir():
            if file.suffix in {".json", ".jsonl"}:
                findings.extend((file.name, key) for key in inspect_file(file))
    assert not findings
