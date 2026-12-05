# INTEGRATED_CPU_REGRESSION_REPORT (RC807-R.1 R1-03.6)

Clean integration candidate: branch mission/rc807-r1-local-evidence-integration
(base: main 97f8bbe). All executions below ran on this host (Linux, gfx1100).

## Linux CPU regression (executed tonight)

| Suite | Result | Evidence |
|---|---|---|
| Worker atomic lifecycle + concurrency (real subprocesses) | 12/12 PASS | WORKER_CONCURRENCY_RESULTS.json |
| C.1 corrected paired bootstrap replay (Q3O) | PASS (frozen aggregates verified; corrected P2.5/P97.5 CI) | C11_Q3O_REPLAY_R807R1.json |
| C.1 PER paired replay | BLOCKED_MISSING_SOURCE (input CSV not located; no new claim) | RC73C1_STATISTICAL_REPLAY_REPORT.md |
| Q3O processor multi-audio closure (5.24.0) | PASS (erratum root-caused; fail-loud preserved) | Q3O_MULTI_AUDIO_CLOSURE.json |
| Raw GPU trace reconciliation (A0 + B3, streaming) | PASS_WITH_LIMITATIONS | RAW_TRACE_RECONCILIATION_VERDICT.json |
| SONG all-22 audit | PASS (dual EOS 22/22; full cost recovered) | SONG_RECONCILIATION_VERDICT.json |
| Public structured-evidence guard | PASS (all tracked JSON/JSONL scanned) | guard output in PR CI logs |
| Script import/syntax regression (all new scripts) | PASS | executed during the campaign |

## Windows-compatible paths

- `rc807r_atomic_quarantine.py` / `rc807r1_gen_worker_atomic.py`: platform
  guard raises NotImplementedError on non-Linux (fail-closed). Windows
  physical validation: **NOT_RUN** (no Windows host available tonight; the
  Linux run does not substitute).

## Exact-head GitHub CI

Recorded per PR at push time (PR heads carry their own CI runs; no CI result
is inherited from a different head).

## Negative and mutation controls present

- Worker: verification-failure (hash mismatch) case refuses promotion.
- Processor: placeholder-count mismatch must fail loudly (it does).
- Statistics: frozen-aggregate mismatches raise; historical interval must
  replay bit-exactly.
- Trace: window without dispatches raises (no silent empty claims).
- Guard: blocked structured fields cause FAIL (scan of FORBIDDEN keys).
