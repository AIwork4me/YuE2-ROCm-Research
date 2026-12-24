# YuE2 INT8 1.3 — RECOVERY LOG (execution-v1.3/rocm101-int8-only)

- `2026-12-24 22:26:55 +08:00` — ROCm 10.1.0 environment preflight PASS
- `2026-12-24 22:26:55 +08:00` — supervisor started pid=418574 mode=B-only metrics=all_five
- `2026-12-24 22:39:17 +08:00` — incremental scoring rc=0 for 4 local candidates (per,songbench,mulan,allmusiccaps,q3o)
- `2026-12-24 22:40:20 +08:00` — signal 15 received; graceful stop requested
- `2026-12-24 22:43:46 +08:00` — ROCm 10.1.0 environment preflight PASS
- `2026-12-24 22:43:47 +08:00` — supervisor started pid=438842 mode=B-only metrics=all_five
- `2026-12-24 22:41:00 +08:00` — evaluator isolation fix: installed pyarrow==26.0.1 + multiprocess==0.70.19 into isolated metrics venv (previously leaked from old /opt/venv pth); first 4 B candidates completed five metrics (20/20) with PER 4 real ASR repeats each; published.
