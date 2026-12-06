# RC7.4-Y Y02 — Production Worker Integration

## What changed

The Atomic Worker lifecycle (PR #46 lineage) is now wired into the **real
generation entry**, `scripts/run_wsb.py`, not left as a standalone tool:

```
slot_lease(parent, slot)                      # flock, cross-process, fail-closed
  -> quarantine_existing(final)               # never delete evidence
  -> quarantine_existing(partial)             # crash/partial recovery
  -> partial.mkdir(exist_ok=False)            # race-free creation
  -> POST /v1/audio/generations               # real production endpoint
     artifacts_dir = partial
  -> finalize_candidate(partial)              # official WSB artifact schema
  -> verify_result(partial)                   # hashes, identity, completeness
  -> promote(lease)                           # capability-based publication
  -> append fsynced manifest record
```

Also integrated into `scripts/rc807r1_gen_worker_atomic.py` (`run_slot` now
uses the same capability-based promotion).

## Filesystem finding (real target, not a temp dir)

The campaign target is `/workspace` on an NFSv4.1 mount. Real tests show:

* `flock` cross-process exclusion: PASS.
* `fsync` 1 MiB round-trip: PASS.
* `renameat2(RENAME_NOREPLACE)`: **EINVAL — not implemented by the Linux NFS
  client**. The original worker therefore failed on the actual target.
* `mkdir(2)` is atomic/exclusive and `link(2)` works.

Fix: `scripts/rc74y_atomic_promote.py` selects

* `ATOMIC_RENAME_NOREPLACE` on filesystems that support it, else
* `TWO_PHASE_COMMIT_NFS`: exclusive `mkdir(final)`, hardlink/copy payload,
  fsync each file and the parent, then atomically publish
  `PROMOTION_COMMIT.json`; readers/verifiers fail closed without/invalid
  marker; failed publication leaves no final slot; a crash-partial is
  quarantined (never deleted) by the next lease holder.

Quarantine renames use a UUID-suffixed destination; on NFS the fallback is a
plain same-directory rename after an existence check **inside the slot
flock**, never for promotion.

## Quarantine not delete

Every pre-existing final/partial is renamed to
`<slot>.quarantine-<uuidhex>`; no `rmtree` exists in the lifecycle. Failure
paths keep the partial bundle as evidence.

## Verification

* Unit lifecycle suite (11 cases): `tests/test_rc74y_worker_lifecycle.py` —
  ALL_PASS (normal, real two-process contention, crash recovery, existing
  output, dangling symlink refusal, hash mismatch, stale partial, missing
  renameat2 capability, publication failure fail-closed, invalid slots, lease
  inode persistence).
* Real NFS qualification:
  `/workspace/rc74y_evidence/qualification/WORKER_FILESYSTEM_QUALIFICATION.json`
  — all checks PASS on NFSv4.1 with the receipted two-phase primitive.
* 12-request production soak uses this integrated path in `run_wsb.py`.

## Limits

* The two-phase commit is not a single-syscall rename. It provides no-clobber
  (mkdir EEXIST), crash recovery and reader fail-closed semantics, but a
  reader that ignores the commit marker could observe a partially populated
  directory. The production verifier must check the marker (it does when the
  marker exists).
* The 100-request extended soak was not completed in this session; see
  `BASIC_SOAK_RESULTS.json` / `EXTENDED_SOAK_RESULTS.json`.
