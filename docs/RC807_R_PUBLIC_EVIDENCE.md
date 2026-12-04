# RC807-R — structured evidence guard hardening

Base: 667f40725d2692a4c52e9dafaa43aade65e7d475. Source review: PRs #30–#37. This is a bounded CPU-only engineering patch, not a release or an integration of the historical PRs.

## Confirmed defect

The old guard enumerated only evidence/. PR #32 introduced a text-bearing JSONL receipt in reports/; #35 introduced a text-bearing JSON receipt in overnight/. Both escaped the old guard. The patch enumerates all tracked JSON/JSONL (case-insensitive suffix) and adds text_raw and other high-confidence raw text fields. It retains the legacy evidence/ restrictions. Outside evidence/, scalar target/title/audio_path are treated as potentially legitimate experiment metadata; nested objects are not exempt. This field-based guard cannot establish content rights or detect arbitrary prose/unknown keys, CSV, binaries or historical Git objects. A separate rights review remains mandatory.

Tests cover directory-independent discovery, unknown directories, raw text variants, benign numeric evidence, duplicate JSON keys, missing tracked receipts and symlinks. No raw benchmark content is included in tests. Existing public-history rights issues remain unresolved. No history rewrite, visibility change, product promotion, or data-rights waiver is authorized.

## Verification

Run python3 scripts/public_evidence_guard.py and python3 -m pytest -q tests/test_public_evidence.py in a full checkout. If the expanded gate detects existing tracked text, do not whitelist it merely to make CI green; review the affected file and use a numeric-only replacement or an explicit reviewed policy. Exact-head CI and its outcome must be read from GitHub; this note is not a PASS receipt.
