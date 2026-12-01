#!/usr/bin/env python3
"""RC7.1 M1/M14 — CI: the published RC7 runtime patch series is complete,
hash-gated and structurally sound (no GPU needed: file-level verification).

Guards: every manifest series entry exists with the exact sha256; the
auxiliary reference-tree patch is hash-gated too; the series applies to the
documented base (headers parse, base/dependency chain consistent); the
frozen expected tree hash is recorded; no patch file is empty.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PD = REPO / "patches/rc7"


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads((PD / "manifest.json").read_text())


def test_series_files_match_manifest_hashes(manifest):
    for entry in manifest["patches"]:
        f = PD / entry["file"]
        assert f.is_file(), f"missing patch {entry['file']}"
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        assert digest == entry["sha256"], f"hash drift in {entry['file']}"


def test_auxiliary_patch_hash_gated(manifest):
    for entry in manifest.get("auxiliary_patches", []):
        f = PD / entry["file"]
        assert f.is_file()
        assert hashlib.sha256(f.read_bytes()).hexdigest() == entry["sha256"]


def test_series_order_and_naming(manifest):
    names = [e["file"] for e in manifest["patches"]]
    assert all(re.match(r"000[1-9]-.*\.patch", n) for n in names)
    assert names == sorted(names)


def test_dependency_chain(manifest):
    for i, entry in enumerate(manifest["patches"]):
        deps = entry.get("dependencies", [])
        for d in deps:
            idx = int(re.match(r"(\d{4})", d).group(1)) - 1
            assert 0 <= idx < i, f"{entry['file']} depends on a later patch"


def test_tree_hash_recorded(manifest):
    trees = manifest["result_tree_hashes"]
    assert re.fullmatch(r"[0-9a-f]{40}", trees["after_0007_full_series"])
    assert re.fullmatch(r"[0-9a-f]{40}", trees["after_0006_full_series"])
    assert re.fullmatch(r"[0-9a-f]{40}", trees["after_0005_commits_only"])


def test_patches_nonempty_and_apply_header(manifest):
    for entry in manifest["patches"]:
        text = (PD / entry["file"]).read_text()
        assert len(text) > 200, f"{entry['file']} suspiciously small"
        assert "diff --git" in text, f"{entry['file']} not a git diff"


def test_author_attribution_preserved(manifest):
    author_patched = [e for e in manifest["patches"]
                      if e["file"].startswith("0002-")]
    assert author_patched, "author PR#5 cherry-pick patch missing"
    assert "yiakwy" in author_patched[0].get("author", "")


def test_installer_profile_gates_the_tree():
    src = (REPO / "scripts/reference_cli.py").read_text()
    assert "RC7_SERIES_EXPECTED_TREE" in src
    assert "performance-rc7" in src
    assert "apply_patch_series" in src
