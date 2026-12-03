"""Inject defects into isolated copies of captured native AR and NAR evidence."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .audit_fixed import bundle_digest, digest, read_csv


def fingerprints(path):
    files = list(path.glob("*.bin")) + [path.with_suffix(s) for s in (".csv", ".log")]
    return bundle_digest({p.name: digest(p) for p in files})


def change_text(file, before, after):
    data = file.read_text(encoding="utf-8")
    if before not in data:
        raise RuntimeError("Missing injection site")
    file.write_text(data.replace(before, after, 1), encoding="utf-8")


def change_rows(file, change):
    rows = read_csv(file)
    fieldnames = list(rows[0])
    with file.open("w", encoding="utf-8", newline="") as stream:
        author = csv.DictWriter(stream, fieldnames, lineterminator="\n")
        author.writeheader()
        author.writerows(change(rows))


def replace_element(path, name, offset=0):
    data = bytearray((path / name).read_bytes())
    data[offset] ^= 1
    (path / name).write_bytes(data)


def edit_cell(rows, key, value):
    rows[0][key] = str(value)
    return rows


def execute(mode, *paths, match=False):
    cmd = [sys.executable, "-m", "scripts.yr_perf_1_2.audit_fixed", mode, *(str(p) for p in paths)]
    if match:
        cmd.append("--require-match")
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ar", type=Path)
    parser.add_argument("nar", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pristine = {mode: fingerprints(path) for mode, path in (("ar", args.ar), ("nar", args.nar))}
    checks = {mode: execute(mode, path).returncode for mode, path in (("ar", args.ar), ("nar", args.nar))}
    if any(checks.values()):
        raise RuntimeError(f"Pristine control failed: {checks}")

    experiments = (
        ("M01", "ar", "E_DEVICE", lambda p: change_text(p.with_suffix(".log"), "gfx1151", "gfx1100")),
        ("M02", "ar", "E_BACKEND", lambda p: change_rows(p.with_suffix(".csv"), lambda r: edit_cell(r, "direct", 0))),
        ("M06", "ar", "E_PAYLOAD_MISMATCH", lambda p: replace_element(p, "kv-0-0.bin")),
        ("M07", "ar", "E_PAYLOAD_MISMATCH", lambda p: replace_element(p, "logits-0.bin", 32)),
        ("M08", "ar", "E_TRANSFORMER_LAYERS", lambda p: change_text(p.with_suffix(".log"), "28L", "27L")),
        ("M09", "ar", "E_DECODE_COUNT", lambda p: change_rows(p.with_suffix(".csv"), lambda r: r[:-1])),
        ("M10", "ar", "E_CONTEXT", lambda p: change_rows(p.with_suffix(".csv"), lambda r: edit_cell(r, "context", 132))),
        ("M11", "nar", "E_MIDPOINT_STEPS", lambda p: change_rows(p.with_suffix(".csv"), lambda r: edit_cell(r, "step", 16))),
        ("M12", "nar", "E_VELOCITY_COUNT", lambda p: change_rows(p.with_suffix(".csv"), lambda r: r[:-1])),
        ("M13", "nar", "E_NAR_NOISE", lambda p: replace_element(p, "noise.bin")),
        ("M14", "nar", "E_MIDPOINT_TIME", lambda p: change_rows(p.with_suffix(".csv"), lambda r: edit_cell(r, "t", 0.95))),
        ("M30", "nar", "E_DEVICE", lambda p: change_text(p.with_suffix(".log"), "gfx1151", "gfx1100")),
    )
    results = []
    for ident, mode, expected, injection in experiments:
        original = args.ar if mode == "ar" else args.nar
        with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
            modified = Path(temp) / "mutated"
            shutil.copytree(original, modified)
            for suffix in (".csv", ".log"):
                shutil.copyfile(original.with_suffix(suffix), modified.with_suffix(suffix))
            before = fingerprints(modified)
            injection(modified)
            after = fingerprints(modified)
            check = (execute(mode, original, modified, match=True) if expected == "E_PAYLOAD_MISMATCH"
                     else execute(mode, modified))
            actual = check.stderr.strip()
            results.append({"mutation_id": ident, "before_sha256": before, "after_sha256": after,
                            "expected_violation": expected, "actual_violation": actual, "exit_status": check.returncode,
                            "original_preserved": fingerprints(original) == pristine[mode],
                            "killed": before != after and actual == expected and check.returncode == 1})
    args.output.write_text(json.dumps({"pristine_exit_status": checks, "mutations": results}, indent=2) + "\n",
                           encoding="utf-8", newline="\n")
    if not all(row["killed"] and row["original_preserved"] for row in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
