# DELIVERY_INSTRUCTIONS — GitHub push for the owner

The continuation session could not push: this host has no GitHub credentials
(`git push` fails with exit 128 "could not read Username" (confirmed 2026-12-05T15:05Z); `gh` CLI absent; no token
in the environment). Fetch works via the configured proxy remote. Everything
is committed locally and verified by the public evidence guard.

## Branch state (verified 2026-12-05T15:00Z)

- Repo: /workspace/YuE2-SGLang-ROCm
- Branch: `mission/rc74-perf2-dense-graph-acceleration`
- Base: origin/main @ 97f8bbebc169fbfaf431636ff5ebe6495930e2a9 (unchanged upstream)
- Commits on branch (oldest first):
  1. e56e584 — RC7.4-PERF.2: topk admission, GEMV replay, D2 qualification, harnesses, runtime patch rc74p2-0001
  2. 4c410ad — RC807-R.1: trace/SONG/worker/C.1/Q3O/disposition/supersession
  3. (this session) PERF.2 continuation: sealed Level-B receipt + independent re-verification + RCA-HIP-SHFL
  4. (this session) RC807-R.1 continuation: /data loss incident RCA + evidence-tiered gate ledger
  5. (this session) campaign closure: B4 identity manifest, numerical gate ledger, shfl regression test, final verdict

## Push commands

```bash
cd /workspace/YuE2-SGLang-ROCm
git push origin mission/rc74-perf2-dense-graph-acceleration
```

(Afterwards, refresh the overnight state copies and the final verdict's
GITHUB_DELIVERY block with the exact HEAD and PR URLs.)

## Suggested PR structure (single branch, commit-range based)

- PR A (RC7.4-PERF.2): commits e56e584 + session-continuation commits 3 and 5
  (reports/rc74p2/*, patches/rc74p2-0001, scripts/rc74p2_*)
- PR B (RC7.4-CAUSE.2): content lives inside commit e56e584 (toolkit +
  counterfactual script) and the closure commit; recommend reviewing
  reports/rc74-cause2/* as its own section of the single PR — NOT_RUN
  verdicts are the honest state
- PR C (RC807-R.1): commit 4c410ad + session commits 4 and 5
  (reports/rc807-r1/*, scripts/rc807r1_*)
- PR D (Integrated B4 candidate): closure commit; title must say
  PARTIAL / PERFORMANCE_PASS_QUALITY_PENDING — it is NOT a qualified runtime

Note: commit 4c410ad edits patches/rc74p2-0001 (created by e56e584), so the
PRs are not cleanly separable by branch; a single draft PR with the four
sections, or owner-executed cherry-pick splits, are the honest options.
Nothing was pushed, merged, closed, or released autonomously.

## CI expectations

- CPU-runnable suites (all green locally this session):
  `python tests/test_rc807r1_worker_concurrency.py` (12/12),
  `python tests/test_rc74p2_hip_shfl_overload.py` (static control on CI;
  GPU probes skip without a GPU),
  `python scripts/public_evidence_guard.py` (PASS)
- GPU-required scripts (topk readmission, GEMV standalone) are physical-host
  tools; CPU CI must not be described as GPU validation.
