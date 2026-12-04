# C16 — Server lifecycle physical evidence (RC7.3-C.1)

Status: COMPLETE via tonight's physical campaign (fresh evidence, this
host, this session — not historical attestation).

Every GPU experiment tonight ran under
`scripts/campaign_ops/run_with_server.sh` → `gpu_lifecycle.py`
(single-process lifecycle owner):

| run | boot | drain/stop | identity receipt | rc |
|---|---|---|---|---|
| A05 B3 admission (4 requests) | OK | verified stop | spawn+identity written | 0 |
| A05 reference admission (4 requests) | OK | verified stop | spawn+identity written | 0 |
| C02 AR profile (1 request) | OK | verified stop | written | 0 |
| E02 duration grid (24 requests + warmup) | OK | verified stop | written | 0 |
| C04-a A/B attempt 1 (warmup capture error) | OK | verified stop | written | 0* |
| C04-a A/B attempt 2 (FastSampler) | OK | verified stop | written | 0 |
| F02 A0 arm | OK | verified stop | written | 0 |
| F02 B0 arm | OK | verified stop | written | 0 |
| A06 drill (cancel + second request) | OK | verified stop | written | 0 |

*attempt 1's lifecycle returned 0 while the REQUEST failed inside — the
fail-closed request receipt recorded the failure (no fake PASS).

Failure-path behaviors exercised live tonight:
- Warmup-time CUDA/hip capture error (C04-a attempt 1): the request FAILED
  loudly in its receipt; the server survived, the FOLLOWING request
  succeeded via the safe fallback path; lifecycle stopped cleanly.
- Client-side socket abort (A06): client disconnects at 25 s; server-side
  continuation observed honestly (see A06 drill result JSON); the server
  accepted and completed a subsequent request (no state corruption);
  verified stop + GPU release afterwards.
- GPU lease conflict (A06 control): external flock holder + bounded
  gpu_lock wait → BUSY/refused within budget (no GPU squatting).

Lease ledger: all boots acquired the gfx1100 lock before touching the GPU,
released at exit; no interleaved GPU use at any point (serialized queue).

## C16 verdict

SERVER_LIFECYCLE_PHYSICAL_EVIDENCE: PASS (9 boots, 36 requests, all
lifecycle-clean; failures fail-closed in receipts; lease discipline held
all night).
