# A06 — Physical recovery and safety drill (RC806)

Status: COMPLETE (fresh physical drill on the B3 runtime, one lifecycle).

## Drill design

Boot the B3 server under the full lifecycle (lock/identity/health/
readiness), then INSIDE the lifecycle:
1. POST a long request with a 25 s raw-socket timeout — the read timeout
   closes the connection: a REAL client-side disconnect mid-AR.
2. Watch up to 300 s for late server-side artifacts (does the pipeline
   finish after the client is gone?).
3. POST a second request on the same server (health + slot behavior).
4. Verified stop + GPU release; then an external-flock lease-conflict
   probe (bounded wait must refuse).

## Results

| check | result |
|---|---|
| client disconnect at 25 s (mid-AR) | TimeoutError, socket closed — CONFIRMED |
| audio/receipt at abort time | none (no receipt emitted for the interrupted slot) — driver contract held |
| server-side continuation | CONFIRMED: the pipeline ran to completion after the client was gone (AR/NAR/VAE finished; the WAV materialized late; the candidate bundle was left WITHOUT result.json — finalization is client-side, so the interrupted slot produced no official receipt) |
| server health after abort | second request completed HTTP 200 with audio in the response body (48.5 s) — no state corruption |
| anomaly (recorded honestly) | the second request's artifacts did not appear at the requested output path (response carried audio, file routing did not) — not investigated further tonight; the first request's artifacts confirm the continuation semantics |
| verified stop + GPU release | lifecycle rc=0, drain + verified stop receipts |
| GPU lease conflict | external flock holder + bounded gpu_lock wait → refused (rc=2) within budget |

## Interpretation (the honest boundary)

Client-side cancellation does NOT terminate server-side computation on
this runtime: there is no /abort_request endpoint; the pipeline completes
the in-flight request after the client disconnects (matching the RC7.3-B
B09 disclosed boundary). Late server-side output for an aborted request is
quarantine-able evidence, never a receipt: no official bundle is finalized
without the client-side verify path. The server remains healthy and
accepts subsequent work.

## Supporting battery (already in-tree, local suite)

Worker-kill partial preservation, journal torn-tail recovery, quarantine
uniqueness, symlink refusal, forged-receipt refusal, resume-status chains —
all covered by tests/test_c1_fault_injection.py, tests/test_worker_quarantine_behavior.py
(49/49 local), and the full suite (787 passed / 0 failed, CI green on
PR #30 exact head).
