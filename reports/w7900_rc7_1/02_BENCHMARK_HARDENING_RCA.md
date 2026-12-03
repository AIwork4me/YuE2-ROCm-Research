# RC7.1 M2 — Benchmark Fail-Closed Hardening RCA

## 1. Scope audited

- `scripts/rc7_perf_benchmark.py` (RC7 driver) — full read
- `scripts/rc7_aggregate_e2e.py` (aggregation) — reviewed; superseded by
  per-request receipts + recomputing aggregation
- `scripts/campaign_ops/run_with_server.sh` + `scripts/gpu_lifecycle.py`
  (lifecycle) — preserved unchanged (RC4.1/RC5-hardened, exit-code contract
  already correct: command rc propagates, lifecycle failure => 1, never a
  hidden zero)

## 2. Defects found in the RC7 driver and their fixes

Every defect was reproduced or verified by source read BEFORE the fix
(reproduce-first). The hardened driver is `scripts/rc71_perf_benchmark.py`
(invoker) + `scripts/rc71_request_exec.py` (per-request executor inside the
lifecycle). The RC7 driver is preserved untouched as historical provenance of
the RC7 numbers.

| ID | RC7 defect (verified) | RC7.1 fix | Negative test |
|---|---|---|---|
| D01 | `truncated = sem_n >= 1000` — hard-coded budget, ignores real EOS | server-side termination evidence (`termination_reason`/`eos`/`truncated` per phase, added by runtime patch 0007); token count NEVER used for truncation | `test_truncation_from_server_eos_not_token_count` (500 tokens + max_tokens => truncated TRUE; 1000 tokens + eos => truncated FALSE) |
| D02 | three `except Exception: pass` (response parse, artifacts, audio) | missing/unparsable evidence => receipt FAIL + nonzero exit; receipt-count gate (expected N receipts) | `test_missing_result_json_fails` |
| D03 | `main()` returned 0 unconditionally | driver returns 1 on any non-PASS arm; executor returns 1 on any non-PASS request | all executor tests assert rc |
| D04 | `mkdir(exist_ok=True)` reused output dirs (stale audio could masquerade) | unique run-id root (refuse existing), per-(arm,seed) dir must be EMPTY, audio mtime must be >= request start (epoch clock) | `test_run_arm_refuses_non_empty_dir`, `test_stale_historical_audio_fails` |
| D05 | `env = dict(os.environ)` inherited everything (an exported MIOPEN_FIND_MODE would silently pollute A0) | explicit whitelist: base vars + arm vars only; optimization vars cannot leak; localhost no_proxy forced | `test_a0_whitelist_has_no_optimization_env`, `test_b3_whitelist_carries_only_declared_optimization` |
| D06 | curl rc==0 on HTTP 500; HTTP 200 == success | urllib executor separates transport rc / HTTP status / business status (`status: complete`) / audio presence | `test_http_500_fails`, `test_http_200_no_audio_fails` |
| D07 | `date +%s.%N` wall-clock markers (NTP jumps; mixed clocks) | `time.perf_counter()` monotonic for ALL durations; epoch `time.time()` only for file-mtime binding (the RC7.1 executor initially mixed the two — caught by the stale-audio negative test and fixed: perf_counter is not comparable to st_mtime) | `test_stale_historical_audio_fails` |
| D08 | only the REQUESTED ode_steps recorded (result.json had no executed-step evidence) | runtime patch 0007 records `ode_steps_executed` at the NAR stage; executor requires executed == requested | `test_ode_steps_mismatch_fails` (16 vs 32 => FAIL) |
| D09 | runtime identity = venv path only | every receipt binds upstream commit + tree hash + patch-series sha256 + series expected tree + venv + arm env whitelist | `test_runtime_identity_binds_commit_tree_series` |
| D10 | cold/warm mixed: warmup request shared the measured out dir and receipt | per-request receipt files with independent audio sha256, mtime, and wall time; warmup kept separate; measured set explicit | executor PASS test asserts per-request receipts |

## 3. Additional same-class defects checked and closed

- **curl error swallowed by `;`-chained shell**: eliminated — the inner
  command is now a python process whose exit code is the lifecycle command's
  rc (single source of truth).
- **shell quoting / path injection**: eliminated (no shell string
  interpolation of paths; JSON files + argv).
- **proxy affecting localhost**: `no_proxy`/`NO_PROXY` forced to include
  127.0.0.1/localhost in every arm env.
- **server boot/shutdown failure hidden**: run_with_server.sh exit contract
  (already fail-closed) now actually gates the driver result (exec_rc
  recorded; subprocess timeout => rc -9 => FAIL).
- **duplicate request ids**: request id embeds run_id + arm + seed + index
  (unique per run).
- **WAV integrity**: full read (not just `sf.info`): 48 kHz, stereo, finite,
  non-silent (rms > 1e-4), max_abs > 1e-3.
- **audio write completion**: response body complete AND file mtime bound
  AND sha256 recorded.
- **input/output identity binding**: request sha256 + audio sha256 +
  runtime identity in every receipt.
- **re-aggregation trust**: aggregation recomputes from per-request
  receipts (never from the summary); rtf/audio consistency re-derivable
  (mutation control in `TestReceiptIntegrity`).

## 4. Verification

- `tests/test_rc71_benchmark_fail_closed.py`: **15/15 PASS** (2026-11-30,
  CPU) covering D01-D09 red controls + the honest PASS path (full evidence =>
  PASS with complete receipt).
- Runtime patch 0007 (telemetry-only) supplies the server-side evidence the
  executor demands; tree-hash-gated into the performance-rc7 install profile
  (series 0001-0007, tree `a6bfc249…`).
- Physical smoke: M3 Mode F re-verification runs the full hardened path on
  the real server (the first physical PASS of this driver).

## 5. Honest limitations

- The executor trusts the candidate bundle's `result.json` server receipt
  for termination evidence; a compromised SERVER could lie. The independent
  audit (M13) re-derives truncation from raw token arrays + EOS token
  positions, so the final gate does not depend on this trust.
- GPU execution identity (who actually ran) is bound at the lifecycle level
  (`rws_gpu_identity` receipts); the per-request receipt references the
  runtime identity, and the campaign audit joins both.
