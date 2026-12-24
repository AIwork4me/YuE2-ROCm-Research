# YuE2 INT8 1.3 — RECOVERY LOG (execution-v1.3/rocm101-int8-only)

- `2026-12-24 22:26:55 +08:00` — ROCm 10.1.0 environment preflight PASS
- `2026-12-24 22:26:55 +08:00` — supervisor started pid=418574 mode=B-only metrics=all_five
- `2026-12-24 22:39:17 +08:00` — incremental scoring rc=0 for 4 local candidates (per,songbench,mulan,allmusiccaps,q3o)
- `2026-12-24 22:40:20 +08:00` — signal 15 received; graceful stop requested
- `2026-12-24 22:43:46 +08:00` — ROCm 10.1.0 environment preflight PASS
- `2026-12-24 22:43:47 +08:00` — supervisor started pid=438842 mode=B-only metrics=all_five
- `2026-12-24 22:41:00 +08:00` — evaluator isolation fix: installed pyarrow==26.0.1 + multiprocess==0.70.19 into isolated metrics venv (previously leaked from old /opt/venv pth); first 4 B candidates completed five metrics (20/20) with PER 4 real ASR repeats each; published.
- `2026-12-24 22:45:00 +08:00` — fixed campaign-aware `publish_scoring.py`/`publisher.py` issues (missing `os` import on isolated campaign view; publisher drain head tracking) and forced first-scoring publication; remote partial verification (93 public files clean checkout, validate+recompute) PASS at commit `89853b3c…`.
- `2026-12-24 22:46:00 +08:00` — fresh restored-runtime activation numerics recorded (`evidence/performance/activation_numerics.json`): 165 modules, 2,310 real calls, GEMV exact 1.0, dequant L2 max 0.00232 (threshold not met; NUMERICS honestly FAIL).
- `2026-12-24 23:18:34 +08:00` — generation batch finished rc=0, +8 B slots, total=12
- `2026-12-24 23:19:58 +08:00` — published and read back verified; local=12 remote=12
- `2026-12-24 23:39:11 +08:00` — incremental scoring rc=0 for 12 local candidates (per,songbench,mulan,allmusiccaps,q3o)
- `2026-12-24 23:40:34 +08:00` — published and read back verified; local=12 remote=12
- `2026-12-24 23:41:44 +08:00` — published and read back verified; local=12 remote=12
- `2026-12-25 00:24:12 +08:00` — generation batch finished rc=0, +8 B slots, total=20
- `2026-12-25 00:25:06 +08:00` — published and read back verified; local=20 remote=20
- `2026-12-25 00:44:02 +08:00` — incremental scoring rc=0 for 20 local candidates (per,songbench,mulan,allmusiccaps,q3o)
- `2026-12-25 00:45:09 +08:00` — published and read back verified; local=20 remote=20
