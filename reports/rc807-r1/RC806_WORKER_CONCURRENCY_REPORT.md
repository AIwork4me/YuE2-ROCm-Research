# RC806_WORKER_CONCURRENCY_REPORT (RC807-R.1 R1-03.2)

The #40 lease/quarantine primitive (`scripts/rc807r_atomic_quarantine.py`,
CPU-CI-merged) is now INTEGRATED into the RC806 GEN_WORKER lifecycle as
`scripts/rc807r1_gen_worker_atomic.py`, with the RC806 WSB generation body
preserved verbatim (`wsb_generate_body`) and only the filesystem lifecycle
moved into the leased `run_slot` flow:

    slot_lease(parent, slot)          # 1. flock lease (LOCK_EX|LOCK_NB)
      -> quarantine_existing(final)   # 2. existing-output validation
      -> quarantine_existing(partial) # 3. quarantine (renameat2 NOREPLACE)
      -> mkdir partial                # 4. no check-then-mkdir race
      -> generate(partial)            # 5. RC806 body (pipeline + contract assert)
      -> verify(partial)              # 6. verify_result
      -> lease.promote()              # 7. atomic no-clobber promotion
                                      # 8. lease release on context exit

## Physical concurrency test results (Linux, real subprocesses)

`tests/test_rc807r1_worker_concurrency.py` — 12/12 PASS
(ALL_PASS, receipts: WORKER_CONCURRENCY_RESULTS.json):

| Case | Result |
|---|---|
| two real processes, same slot | contender fails (lease exclusive); holder completes; final = holder's bundle |
| same slot regeneration after release | allowed; prior output quarantined intact |
| existing output never clobbered | original files live on in the quarantine copy; new bundle promoted |
| empty-directory collision | quarantined; regeneration succeeds |
| dangling symlink slot | refused fail-closed (rc=1) |
| out-of-root path | refused by SlotLease path validation |
| crash recovery (SIGKILL mid-generation) | next worker succeeds; stale partial quarantined |
| interrupted worker (SIGTERM) | next worker succeeds |
| stale partial | quarantined, not deleted |
| verification failure (hash mismatch semantics) | no promotion, no final, partial retained as evidence |
| lease inode persistence | same inode across workers (never unlinked) |
| platform guard | non-Linux fails closed (NotImplementedError); no silent Windows emulation |

## Applicability and remaining limits

- Validated on this host's Linux filesystem (renameat2 + flock available).
- The historical RC806 shared store (NFS) does not guarantee renameat2
  semantics; production use on NFS requires the same fail-closed check this
  integration performs (NotImplementedError propagates; the worker never
  falls back to check-then-rename).
- Windows: NOT_RUN (no physical Windows host in this session; the Linux
  "Windows-compatible" tests do not substitute for real Windows validation).
- No check-then-rename window remains anywhere in the promoted lifecycle.
