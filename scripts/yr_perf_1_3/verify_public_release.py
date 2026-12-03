"""Check YR-PERF-1.3 report hashes, text-bearing fields, and staged file types."""

import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

from scripts.public_evidence_guard import inspect_file

REPORTS = Path("reports/windows_gfx1151/yr_perf_1_3")
RESEARCH = Path("research/windows_gfx1151/yr_perf_1_3")
PATHS = (REPORTS, RESEARCH, Path("scripts/yr_perf_1_3"), Path("patches/yr_perf_1_3"), Path("tests/yr_perf_1_3"))
TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".md", ".py", ".ps1", ".sh", ".cpp", ".hip", ".patch"}
PRIVATE_PATH = re.compile(r"(?i)(?:[a-z]:[/\\]users[/\\]|/mnt/[a-z]/users/|/root/" r"yue2-research/)")


def verify():
    names = subprocess.check_output(["git", "ls-files", "-z", "--", *map(str, PATHS)]).decode().split("\0")
    errors = []
    for name in filter(None, names):
        path = Path(name)
        if path.suffix not in TEXT_SUFFIXES or path.stat().st_size > 1024 * 1024:
            errors.append(f"{path}: unexpected file type or size")
            continue
        content = path.read_text(encoding="utf-8")
        if PRIVATE_PATH.search(content):
            errors.append(f"{path}: private absolute path")
        if path.is_relative_to(REPORTS) or path.is_relative_to(RESEARCH):
            errors.extend(f"{path}: restricted field {field}" for field in inspect_file(path))
        if path.suffix == ".csv":
            with path.open(encoding="utf-8", newline="") as stream:
                reader = csv.reader(stream)
                header = next(reader)
                if any(len(row) != len(header) for row in reader):
                    errors.append(f"{path}: ragged CSV")
    index = json.loads((RESEARCH / "EVIDENCE_INDEX.json").read_text(encoding="utf-8"))
    indexed = {row["filename"]: row["sha256"] for row in index}
    observed = {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in REPORTS.iterdir()
                if p.suffix in {".json", ".jsonl", ".csv"}}
    if indexed != observed:
        errors.append("Evidence index disagrees with report files")
    return errors


def main():
    errors = verify()
    if errors:
        print("\n".join(errors))
        return 1
    print("YR-PERF-1.3 public evidence and index verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
