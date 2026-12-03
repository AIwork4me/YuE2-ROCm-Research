# A01 — Integrated CI failures RCA (RC806)

Status: CLOSED_WITH_FIX — three failures were STALE STRUCTURAL ASSERTIONS, not
functional regressions. Behavior re-proven by real filesystem execution of
the actual worker code; structural tests updated (not deleted).

## The three failures

Historical RC805 exact-head CPU CI (run 47096441004 / job 144218561669):
735 passed / 3 failed / 48 skipped.

| test | file | failure |
|---|---|---|
| test_symlinked_partial_refused_by_worker_source | tests/test_c1_fault_injection.py | AST count `assert len(matches) == 1` → got 3 |
| test_worker_has_no_recursive_delete_of_partials | tests/test_c1_fault_injection.py | `'.partial.quarantine-' in GEN_WORKER` literal missing |
| test_worker_quarantines_partial_dirs | tests/test_fresh_image_hardening.py | same literal + `'shutil.move' in GEN_WORKER` missing |

## Root cause (source-level)

RC805 (commit 3a22b24 → merge 18f4f8e) extracted the PR#10-era inline
quarantine branches of GEN_WORKER into a `quarantine_existing(path)` helper:

```python
def quarantine_existing(path):
    if path.is_symlink():
        raise RuntimeError("Refusing symlink output paths")
    if not path.exists():
        return None
    target = path.with_name(path.name + ".quarantine-" + uuid.uuid4().hex)
    if target.exists() or target.is_symlink():
        raise RuntimeError("Quarantine destination already exists")
    path.rename(target)
    return target
```

The legacy tests asserted the OLD inline structure:
1. exactly ONE `is_symlink` If-node in the whole worker source (the refactor
   legitimately has three: helper entry guard, `main()` tmp/out guard, and the
   destination-TOCTOU guard);
2. the literal substring `.partial.quarantine-` in source (now composed at
   runtime as `path.name + ".quarantine-"` where `path.name` already ends in
   `.partial` — the RUNTIME name is byte-identical to the historical one and
   still matches the `*.partial.quarantine-*` glob that
   scripts/verify_wsb_artifacts.py:270 relies on);
3. `shutil.move` in source (now an atomic `Path.rename` — strictly safer:
   same-filesystem atomic rename, no cross-device fallback, no delete).

## Functional parity matrix (old 59c349d vs new 18f4f8e) — executed, not read

Verified by tests/test_worker_quarantine_behavior.py (new, 11 tests) which
AST-extracts the REAL `quarantine_existing` from GEN_WORKER and executes it
against real filesystem fixtures:

| # | Safety semantic | OLD (59c349d) | NEW (18f4f8e) | Verdict |
|---|---|---|---|---|
| 1 | Non-empty partial dir protection | `if tmp.exists(): shutil.move → .partial.quarantine-<uuid>` | `quarantine_existing(tmp)` → rename to same runtime name | EQUIVALENT (rename is atomic; move is not) |
| 2 | Symlink rejection (real dir) | `tmp.is_symlink() or out.is_symlink()` → raise | same check in main + helper guard | EQUIVALENT |
| 3 | Dangling symlink | `is_symlink()` true → raise | same | EQUIVALENT |
| 4 | Symlink pointing outside workspace | caught by `is_symlink` | same | EQUIVALENT |
| 5 | TOCTOU on quarantine destination | none (uuid collision theoretical) | explicit `target.exists()/is_symlink()` refusal | NEW STRICTER |
| 6 | Same-name quarantine under rapid retry | uuid4 hex names | uuid4 hex names | EQUIVALENT |
| 7 | Concurrent workers (same candidate) | last-writer-wins, loser's partial quarantined | identical semantics | EQUIVALENT |
| 8 | Formal artifact no-clobber (`out`) | quarantine `out` before generation; `os.replace` atomic promote | identical order (`quarantine_existing(out)` after `mkdir`) | EQUIVALENT |
| 9 | Original content preservation | move preserves | rename preserves (hash-verified in test) | EQUIVALENT |
| 10 | Process kill / crash recovery | `mkdir(exist_ok=False)` slot contract + journal | identical | EQUIVALENT (covered by existing TestRealCrashInjection) |

Runtime name compatibility: quarantine names are IDENTICAL
(`<id>.partial.quarantine-<uuid>` / `<id>.quarantine-<uuid>`), so
verify_wsb_artifacts.py's `songs.glob("*.partial.quarantine-*")` and every
historical resume/audit path keep working.

## Fix applied (fail-closed preserved, no test deleted)

* NEW tests/test_worker_quarantine_behavior.py — behavior tests first
  (extract-and-execute the real helper): non-empty partial preserved with
  content hash; symlink refusal (real / dangling / outside); destination
  collision refusal (forced uuid collision via patched uuid); uniqueness
  under 8 rapid retries; missing-path no-op; rename-only source contract;
  main() wiring for tmp AND out; concurrent-worker preservation.
* tests/test_c1_fault_injection.py::test_symlinked_partial_refused_by_worker_source
  — now asserts >=1 guards AND executes the real helper on a real symlink
  (RuntimeError). PR8 port intent preserved.
* tests/test_c1_fault_injection.py::test_worker_has_no_recursive_delete_of_partials
  — keeps `rmtree`/`shutil.move` absence assertions, adds execution of the
  real helper on a `.partial` fixture proving the runtime name + evidence
  survival.
* tests/test_fresh_image_hardening.py::test_worker_quarantines_partial_dirs —
  literal substrings replaced by executing the real helper (name pattern +
  content intact).
* tests/test_fresh_image_hardening.py::test_partial_dir_survives_regeneration
  — the inline re-implementation of the old branch (which had drifted: it
  used a timestamp name) now executes the ACTUAL extracted helper.

Local result: 49/49 passed across the three files (including the previously
failing three). Full-suite result: see A02 section of the RC806 final report.

## Verdict

* RCA classification: STALE_STRUCTURAL_ASSERTION_VS_REFACTOR (no functional
  regression; one strictness improvement).
* PR #8 FUNCTIONAL_PARITY: PRESERVED (matrix above, machine-checked in
  A01_PR8_FUNCTIONAL_PARITY_MATRIX.json).
