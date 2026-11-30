#!/usr/bin/env python3
"""RC7 public-evidence security gate: redact the RC6.1 Q3O selection manifest.

The RC6.1 branch (PR #20 head 54072b1) committed
``reports/developer_reference/rc6_1/04_Q3O_CORRECTED_SELECTION_MANIFEST.json``
with the full ``candidates[N].target`` dicts (control_prompt,
reference_lyrics, tags_full, style_target, ...).  The public evidence
lyrics detector therefore fails CI (key-scan tier) on that head — the
mission's Public Evidence Security Gate.

This script redacts every text leaf under a forbidden key with a content
hash (``text-sha256:<hex>``), exactly the pattern the owner-approved
redaction of the WSB evidence used on ``main`` (PR #7, commit 5f1e892).
Numeric leaves, enums and existing hashes are preserved verbatim so the
manifest keeps its verifiable numeric identity (192 candidates, seeds,
audio hashes, selection identity).  Idempotent and fail-closed: refuses
to touch anything else, refuses a non-conforming manifest, and refuses
to run twice with different content.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "reports/developer_reference/rc6_1/04_Q3O_CORRECTED_SELECTION_MANIFEST.json"

FORBIDDEN_KEYS = {
    "target", "reference_lyrics", "reference_tokens", "control_prompt",
    "style_target", "tags_full", "genre_raw", "raw_chunks", "phonemes",
}
HASH_PREFIXES = ("text-sha256:", "lyric-sha256:", "phonemes-sha256:")
_HEX = re.compile(r"[0-9a-f]{6,64}")


def _safe_leaf(v) -> bool:
    if isinstance(v, bool) or v is None or isinstance(v, (int, float)):
        return True
    if isinstance(v, str):
        s = v.strip()
        return (s == "" or s.startswith(HASH_PREFIXES)
                or _HEX.fullmatch(s) is not None)
    return False


def redact(value, key: str | None = None, inside_forbidden: bool = False):
    """Return a redacted copy of ``value``.

    A leaf is hashed when its own key is forbidden OR it sits anywhere inside
    a forbidden-key container (e.g. ``source`` inside ``target``).
    """
    if key in FORBIDDEN_KEYS or inside_forbidden:
        if _safe_leaf(value):
            return value
        if isinstance(value, dict):
            return {k: redact(v, k, True) for k, v in value.items()}
        if isinstance(value, list):
            return [redact(v, key, True) for v in value]
        if isinstance(value, str):
            digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
            return f"text-sha256:{digest}"
        raise RuntimeError(f"unexpected leaf type under forbidden key {key!r}: {type(value)}")
    if isinstance(value, dict):
        return {k: redact(v, k, False) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v, key, False) for v in value]
    return value


def _keys_used(data) -> set:
    used = set()
    def walk(v):
        if isinstance(v, dict):
            for k, x in v.items():
                used.add(k)
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
    walk(data)
    return used


def main() -> int:
    if not MANIFEST.is_file():
        print(f"FATAL: manifest missing: {MANIFEST}", file=sys.stderr)
        return 2
    original = MANIFEST.read_text(encoding="utf-8")
    data = json.loads(original)
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        print("FATAL: manifest has no candidates list", file=sys.stderr)
        return 2
    redacted = redact(data)
    if isinstance(redacted, dict) and "redaction" not in redacted:
        redacted["redaction"] = {
            "policy": "RC7 public-evidence security gate (mission M0); every text "
                      "leaf under a forbidden key is replaced by its sha256 "
                      "content hash (text-sha256:<hex>), following the owner-"
                      "approved WSB redaction precedent on main (5f1e892). "
                      "Numeric identity (192 candidates, seeds, audio hashes) "
                      "is preserved verbatim.",
            "redacted_keys": sorted(FORBIDDEN_KEYS & _keys_used(redacted)),
            "applied_by": "scripts/rc7_redact_q3o_manifest.py",
        }
    text = json.dumps(redacted, ensure_ascii=False, indent=1) + "\n"
    if text == original:
        print("already redacted (no-op)")
        return 0
    # Verify the redaction is sufficient for the detector's leaf contract.
    for cand in redacted["candidates"]:
        t = cand.get("target")
        if isinstance(t, dict):
            for k, v in t.items():
                if not _safe_leaf(v):
                    print(f"FATAL: leaf still unsafe: {k!r}", file=sys.stderr)
                    return 2
    MANIFEST.write_text(text, encoding="utf-8")
    print(f"redacted {len(candidates)} candidates -> {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
