# B09 — Runtime Lifecycle Root Cause & Semantics (RC7.3-B)

## B09.1 — Source-level investigation

### Generation path (outer → inner → server)

```
rc73/rc71 campaign driver (outer main)
  └─ scripts/campaign_ops/run_with_server.sh
       └─ scripts/gpu_lifecycle.py            (GPU lock owner, server supervisor)
            ├─ serve_yue2_gfx1100.sh → sglang serve (YuE2-3B, port 31200)
            └─ campaign driver --inner         (request loop)
                 └─ POST /v1/audio/generations  (long-poll, timeout 3600 s)
```

- **rc71 inner driver** (`scripts/rc71_campaign_driver.py:182-185`): SIGINT/
  SIGTERM handlers set a STOP event — *graceful drain*: the in-flight HTTP
  request runs to completion, its receipt is finalized, then the loop breaks.
  **Intentional semantics**; there is no in-flight abort.
- **gpu_lifecycle** (`scripts/gpu_lifecycle.py:172-194, 418-443`): forwards
  signals to the wrapped command; after `--drain-s` (600 s default) it
  SIGKILLs *the driver process group only* (server untouched); the server is
  stopped by the verified `stop_server()` path during cleanup, then the GPU
  lock is released.
- **Why the RC7.2 drill showed "driver exit -9":** the inner driver was
  blocked inside the long-poll request; SIGINT only set STOP between
  requests, so the 600 s drain deadline expired and the lifecycle SIGKILLed
  the driver. That is the precise gap the mission asked to close.

### The custom YuE2 endpoint and abort

`experimental/yue2/http_api.py` (`/v1/audio/generations`) drives generation
through the multimodal scheduler client; the srt `/abort_request` API targets
the tokenizer manager and **does not cover this endpoint**. Server-side
request abortion is therefore not available for this workload; the honest
cancellation boundary is CLIENT-side.

### POSIX async-job SIGINT finding (evaluator path, B09.3)

The evaluator drill initially used `kill -INT` against a background-launched
python and observed **no interruption at all** (the process ran to
completion): POSIX sets SIGINT/SIGQUIT to SIG_IGN for asynchronously launched
jobs of non-interactive shells, and Python preserves an inherited SIG_IGN
instead of installing its default handler. This is a genuine operator-facing
lifecycle finding: **backgrounded evaluator processes ignore SIGINT; SIGTERM
is the effective interruption signal** (default action, 4 s exit measured).

## Implemented controlled semantics

`scripts/rc73_campaign_driver_active_cancel.py` (versioned successor; the
historical driver is untouched):

1. SIGINT/SIGTERM during an in-flight request now performs an **active
   client-side cancellation**: the HTTP socket is force-closed
   (`shutdown(SHUT_RDWR)`), the slot is recorded in the durable journal as
   `interrupted(active-cancel)` with the abort latency, **no receipt is
   written** (the slot stays resumable), and the driver exits within seconds.
2. `--manifest` allows drill manifests with newly authored synthetic lyrics
   (the frozen WSB binding remains the default).
3. Disclosed boundary: server-side generation may run to completion after the
   client abort; any late server output is quarantined on resume by the
   existing partial-candidate logic (observed live in the drill).

Evaluator side: no code change was needed — SIGTERM interrupts the rescore
within seconds; completed receipts are preserved; unfinished slots lack
receipts (no partial output is ever accepted); resume is identity-bound
(`receipt_reusable` + startup identity-drift check) and rejects
stale/incompatible receipts.
