# ADAPTATION_PLAN — Q scripts to execution-v1.4 (WSL2 / RX 7900 XTX 24 GB)

**Status: DRAFT for lead review, 2026-12-25. No code change is landed by this document; it is the work order for the v1.4 implementation.**
**Campaign:** `YUE2-INT8-1.4-RX7900XTX-WSL2-B` · `execution-v1.4/rx7900xtx-wsl2-int8-only`
**Inputs read:** Q `scripts/*`, `analysis/recompute_public_B.py`, Q `protocol/*`, Q `environment/*`, Q `patches/evaluator/EVALUATOR_CONTRACT.md`, H `SCOPE/ACCELERATION_AUDIT/NUMERICAL_QUALIFICATION/RTF_RECOVERY_REPORT/RUNTIME_FINGERPRINT/env_v13.sh/...`; mission section 3 table is treated as mandatory minimum.

The heredoc `Q=.../qualification-v1.1`, `H=$Q/execution-v1.3/rocm101-int8-only`, `D=$Q/execution-v1.4/rx7900xtx-wsl2-int8-only` is used below.

## 0. Invariants (must stay true after every change)

- `YUE2_CAMPAIGN_REL=execution-v1.4/rx7900xtx-wsl2-int8-only`, `YUE2_CAMPAIGN_ID=YUE2-INT8-1.4-RX7900XTX-WSL2-B`, `YUE2_ARMS=B`, five score metrics; `allowed_arms == ['B']`.
- Roster = the 384 B rows from H `protocol/wsb_slots_B_384.csv` sha `aa360305…` (192 prompts, 210 seeds, 94 zh / 98 en, 12 blocks x 32). Never read the 768-row `Q/protocol/wsb_slots.csv` as a plan for v1.4.
- One GPU: one shared flock + one GPU task at a time + exit-and-VRAM-drop handoff. No pure-24 GB residence claim.
- Same configuration digest and full runtime fingerprint validated at service start, generation accept, scoring, validator and publisher. Unknown / missing identity = fail closed, never a W7900D default.
- Old data isolation: v1.2 and v1.3 rows never enter any v1.4 ledger table or denominator; H is calibration only. No `--merge-existing`; no `historical_slots` ordering; no cross-platform rows.
- No A / R / mechanism job. No `run_mechanism.py` main; helpers only after extraction. `A` must not be reachable by any arm argument, env value or default.
- Frozen math: Q sampling/budget/inclusion/selection/bootstrap + H legacy VAE V1, ROCm 10.1.0, fused INT8 flags. No threshold relaxation; no score-, length- or quality-based exclusion.

## 1. Platform delta and consequences

| Delta | H (W7900D) | v1.4 (RX 7900 XTX 24 GB / WSL2) | Consequence |
|---|---|---|---|
| GPU | W7900D, 48 GB | RX 7900 XTX, 24 GB, gfx1100 | new identity gate; all VRAM budgets halved-ish |
| Memory | host 540 GB + large container | host 31.77 GiB, WSL 23.47 GiB, swap 16 GiB, commit 27.7 GiB | Q3O cannot be CPU-offloaded by RAM; needs disk-backed staged loading |
| Lockable | not limiting | soft 10 MiB / **hard 64 MiB** (`ulimit -l/-Hl`) | Q3O `hybrid` pin_memory buffers (tens of GiB) are infeasible → use `layered`/disk-mapped staging; do not silently raise system limits |
| GPU access | `/dev/kfd`, amdgpu, sysfs, rocm-smi | `/dev/dxg`+DXCore only, no `/dev/kfd`, no `/sys/class/drm`, no rocm-smi | `active_vram_path()` and `gpu_status()` return nothing; new WSL probes needed |
| Memory semantics | HBM | WDDM dedicated + shared | report dedicated and shared separately; shared migration not pure VRAM |
| Kernel | Ubuntu 24.04, 6.8.0-79 | Windows 11 26300 + WSL2 Ubuntu 24.04.3, 6.18.58.1-microsoft-standard-WSL2, WSL 3.0.5.0 | no KFD/profiling; GPU queries in timeout child; avoid amd-smi events |
| Driver | amdgpu 7.1.3 | Windows 32.0.32029.2010 (2026-11-18) | add to fingerprint and hardware receipt |
| Host RAM/CPU | 128 threads | i7-13700K, 24 logical | thread settings unchanged, but memory for evaluator + Q3O is tighter |

Exact values: `DRAFT_PREREGISTRATION_WSL2.json.hardware`; host probe raw values: `design/SOURCE_PROTOCOL_HASHES.json`.

## 2. Change matrix (quick view)

| Area | Q file(s) | Blocking defect in Q/H state | v1.4 change |
|---|---|---|---|
| campaign gate | `scripts/b_only.py` | default rel = v1.2; no campaign_id check | pin 1.4 constants, no default, campaign_id+hardware gate |
| server launch | `scripts/serve_yue2_qual.sh` | accepts A/R; default VAE non-legacy; no VELOCITY_GRAPH; flags defaultable | B-only, legacy VAE, hard flags, delta-link verification |
| WSB generator | `scripts/run_wsb_full.py` | 768-row roster, A/B loops, v1.3 fingerprint fallback, pid-file lock | 384 B roster, B-only reconcile, 1.4 fingerprint, shared flock |
| preflight | `scripts/preflight_rocm101.py` | only gfx1100; old roots; no campaign_id; no WSL/24GB | new `preflight_v14.py`: exact GPU name+24GB, /dev/dxg, env, mode, hashes |
| fingerprint | `scripts/runtime_fingerprint.py` | W7900D defaults on missing fields; v1.3 default; claims hardcoded | require real identity, add platform/VRAM/capacity/patch/extension, no defaults |
| ownership | `scripts/run_mechanism.py`, supervisor | `/sys/class/drm`, pgrep, rocm-smi, kills by cmdline; 93-slot main | extract helpers; ownership record; verify via /proc starttime+env+port+run_id; flock only |
| supervisor | `scripts/full_campaign_supervisor.py` | v1.2 default; historical_slots from v1.2 evidence; 1.3 headers; rocm-smi | 1.4 mode; drop historical ordering; 384 B roster; WSL probes; new ownership |
| scoring | `score_and_collect.py`, `collect_scores.py`, `build_eval_inputs.py` | no mode unless present; v1.2 default; 768 plan; --merge-existing; no 24GB receipts | require mode; B 384 roster; forbid merge; identity binding; 24GB receipts |
| Q3O | `q3o_rocm_engine.py`, `q3o_rocm_runner.py` | 48 GB defaults/reserve; hybrid pinned; no external lock in worker; large model retention | 24GB placement re-probe; disk staging; lock; receipts; per-song cleanup |
| validators | `validate_public_B.py`, `analysis/recompute_public_B.py` | hardcoded 1.3 campaign_id; no full fingerprint; v1.2 default; no cross-platform guard | 1.4 campaign + full fingerprint positive check; audio/backend/cross-platform rejects |
| publisher | `publisher.py`, `publish_scoring.py`, `github_api_sync.py`, `update_pr_B.py`, `publish_shard.py`, `b_only_report.py` | default v1.2; branch w7900; whole-repo API sync; auto PR #55; 1.3 reports; no allowlist | new branch, D-only allowlist, dry-run default, no PR update; v1.4 reports |
| tests | `tests/` | v1.3/v1.2 assertions and paths | new `tests_v14/` or `tests/test_v14_*.py`; old files untouched |

## 3. Detailed changes


### 3.1 `scripts/b_only.py` — kill the old campaign default; add campaign_id + hardware gate

Observed: `campaign_rel()` returns `os.environ.get('YUE2_CAMPAIGN_REL', 'execution-v1.2/int8-only')` (line 20); `validate_mode()` checks schema/campaign/allowed_arms/metrics/counts only (lines 32-63) and never `campaign_id`; `ensure_mode_file()` copies `q/<campaign_rel>/campaign_mode.json` (lines 83-89); `enforce_environment()` does not set `YUE2_CAMPAIGN_ID` (96-103).

Required:
1. Hard-code module constants `V14_CAMPAIGN_REL='execution-v1.4/rx7900xtx-wsl2-int8-only'`, `V14_CAMPAIGN_ID='YUE2-INT8-1.4-RX7900XTX-WSL2-B'`. `campaign_rel()` must raise when `YUE2_CAMPAIGN_REL` is unset or not equal to the v1.4 constant (no default; v1.2/v1.3 rel values raise).
2. `validate_mode()` add: `mode['campaign_id'] == V14_CAMPAIGN_ID`; `mode['require_hardware_identity'] is True`; `mode['forbid_historical_scoring_merge'] is True`; `mode['require_24gb_receipts'] is True`; `mode['b_roster_sha256'] == aa3603…`; optional hardware_gate object shape validation. Keep the Q schema `yue2-qual-campaign-mode/1` values already required (all existing tests must still pass).
3. `enforce_environment()` also sets `YUE2_CAMPAIGN_ID`; after setting, assert `os.environ['YUE2_CAMPAIGN_REL'] == V14_CAMPAIGN_REL`; raise on any conflict (no silent override).
4. Add `assert_campaign_record(rec)` requiring `rec['campaign_id']==V14_CAMPAIGN_ID` and `rec['runtime_fingerprint']==frozen_fingerprint`; add `assert_metrics_complete(metrics)` requiring the exact five-metric set for formal scoring/validation.
5. Add a `check` CLI option `--campaign-id`, default to V14; keep old CLI calls working only with explicit mode file.
6. Tests (`tests/test_v14_campaign_gate.py`): unset YUE2_CAMPAIGN_REL raises; v1.3 mode file rejected; allowed_arms ['A','B'] rejected; missing campaign_id rejected; valid DRAFT->promoted mode passes; inherited YUE2_ARMS=A cannot leak; old v1.2 behavior tests in `tests/test_b_only_campaign.py` remain green (legacy mode path only via explicit fixture, not v1.4 default).

### 3.2 `scripts/serve_yue2_qual.sh` — B-only server; legacy VAE; fixed flags; delta link

Observed: `case "$ARM" in A|R|B` (25-28); A branch sets `SGLANG_YUE2_INT8=0` (52-56); R branch `SGLANG_YUE2_INT8_FUSED_QUANT=0` (67-71); default `SGLANG_YUE2_VAE_DIR="${MODEL_ROOT}/YuE2-Vae"` (34); all SGLANG flags use `${VAR:-default}` so an inherited wrong value is accepted (36-51); no `SGLANG_YUE2_VELOCITY_GRAPH`; symlink is silently created from `${INT8_MODEL_PATH:-...}` without verifying target/hash (58-61); ROCm check only torch version/hip (78-80).

Required:
1. Accept only `B`; any other argument (including A, R, empty) exits 2 before any env mutation. Delete the A/R branches entirely (not just hide them).
2. Hard-assign the full fixed env from mission §5/`env_fixed`: `USE_INT8=1 SGLANG_YUE2_INT8=1 ... SGLANG_YUE2_VELOCITY_GRAPH=1 ...` (`=`, not `${:-}`). Assert afterwards every one equals the expected literal; fail if not.
3. `SGLANG_YUE2_VAE_DIR` default/only allowed value = `$MODEL_ROOT/YuE2-Vae-legacy`; assert `config.json.release_variant == 'legacy'` and weight sha `b6d28362…` (via preflight helper).
4. Before exec: require `YUE2_CAMPAIGN_REL/ID` exact and `YUE2_CAMPAIGN_MODE_FILE` readable+valid (call `b_only validate`); call `preflight_v14.py` (or equivalent) in the child env; record a `server_start_receipt` (port, out_dir, token, pid, starttime).
5. Delta link: do not silently `ln -sfn`; require existing `$INT8_LINK_ROOT/yue2-3b` -> real path under `MODEL_ROOT/YuE2-3B-int8-h128`; verify `quant_config.json` + `ar_int8.safetensors` sha `20a95c25…`; fail closed otherwise (no online quant fallback).
6. Extra GPU identity check: name exactly `AMD Radeon RX 7900 XTX`, `gcnArchName.startswith('gfx1100')`, total_memory in 24 GB band; never accept W7900D.
7. Pass `YUE2_CAMPAIGN_MODE_FILE`, `YUE2_CAMPAIGN_REL`, `YUE2_CAMPAIGN_ID`, `YUE2_RUN_ID` into the server process; record `PORT`, `OUT_DIR` ownership.

### 3.3 `scripts/run_wsb_full.py` — B-only 384 roster, no old defaults, shared lock

Observed: reads `Q/protocol/wsb_slots.csv` (768 rows) and filters; `for arm in ('A','B')` in `reconcile_completed` (95) and its repair loop (109); `candidate_valid` has the `arm=='A'` branch (179); `campaign_rel` default `'execution-v1.3/…'` (314); block loop iterates all 768 (265-324); pid-file `state/gpu.lock` without flock (248-256); `--vae-dir` default legacy (199) but no hash check in default path; `--manifest`/`--upstream-song` default relative paths (200-203); `public_run_record` carries `campaign_id` but does not reject null; no 24GB receipt; warmup per block per arm (OK, separate ledger).

Required:
1. Load `D/protocol/wsb_slots_B_384.csv` (or `--roster`); assert 384 rows, all arm B, slot set equals expected projection, exact seeds `(831001,831019)[j]+i`; reject any A/R row. Keep optional `--slot-list-file` whitelist subset of that roster.
2. Replace all `('A','B')` loops with `('B',)` or the function's single arm; `reconcile_completed` must raise if a ledger/dir contains non-B; `candidate_valid` requires `quantization == 'int8_h128'`; assert `campaign_id` is the 1.4 ID in every record read back.
3. `runtime_fingerprint.build(...)` call: use `mode['campaign']`/`mode['campaign_id']` only; remove v1.3 fallback. Before any server start require the frozen fingerprint sha equals D `RUNTIME_FINGERPRINT.json` (or record candidate new fingerprint only before freeze; after freeze drift → exit).
4. Lock: use shared `YUE2_GPU_LOCK` flock for the whole invocation. Since the supervisor already holds the flock around the child, pass an explicit `--lock-token`/env `YUE2_GPU_LOCK_TOKEN` from supervisor and verify (owner record + token + ppid) instead of re-acquiring; direct standalone invocation without token must acquire flock itself. Never use the bare PID file.
5. Enforce `YUE2_ARMS=B`, all five score metrics, exact `env_fixed` (call `preflight_v14` at start; it already runs a separate process — keep that). Abort on `YUE2_ARMS != B` even if mode says B.
6. After each accept: write/append `24gb_receipt` (see §5) with torch allocated/reserved peaks (if server returns them), Windows GPU sampler, peak vram source, placement. `public_run_record` must include `campaign_id`, `runtime_fingerprint`, and a `capacity_receipt_id`; refuse records missing these.
7. On failure/retry: same slot+seed+params max 3 attempts; quarantine; no seed changes. Ensure `max_slots` exit path still commits the ledger (it does) and stops the server in `finally`.
8. Add `--roster`, `--campaign-mode-file`, `--fingerprint-file` args; remove relative default paths in favour of `$YUE2_QUAL_STATE` / env.

### 3.4 `scripts/preflight_rocm101.py` — new `preflight_v14.py` (fail-closed)

Observed: `root=os.environ.get('YUE2_ROCM101_ROOT') or ~/yue2-rocm101` (27); GPU check only `p.gcnArchName.startswith('gfx1100')` (33-34); default mode path `~/qualification-state/qualification-v1.3` (52) and `YUE2_CAMPAIGN_REL` fallback v1.3 (56); no `YUE2_CAMPAIGN_ID`; env list lacks `USE_INT8`, `VELOCITY_GRAPH` (41-51); rejects `/opt/rocm` in LD_LIBRARY_PATH but not in maps until 72-74; base/delta from `MODEL_ROOT/YuE2-3B` and `YuE2-3B-int8-h128`; no delta link test, no WSL checks, no lockable memory check, no VRAM identity.

Required `preflight_v14.py` (new D script; can import b_only):
1. `sys.executable` and `sys.prefix` inside the v1.4 runtime root (env `YUE2_ROCM101_ROOT`, default must be v1.4 path, no `~/yue2-rocm101`); require `torch==2.14.0+rocm10.1.0`, hip starts 7.16, `torch.version.cuda is None`, `torch.cuda.is_available()`; `torch.cuda.get_device_properties(0)`: name == `AMD Radeon RX 7900 XTX`, `gcnArchName` starts gfx1100, `total_memory` in 24 GB band (record exact bytes), count=1; reject W7900/W7900D even though gfx1100.
2. Host/WSL identity: `/dev/dxg` exists, `/dev/kfd` absent; `/proc/version` contains `microsoft-standard-WSL2`; WSL kernel; `/usr/lib/wsl/lib/libdxcore.so` exists; `librocdxg` loaded in `/proc/self/maps` or `_rocm_sdk_core`; zero `/opt/rocm*`, `/opt/venv` maps. Record Windows driver (via registry/PnP if callable with timeout, else from frozen `HOST_PROBE.json`).
3. Env: all `env_fixed` literals (incl. `YUE2_CAMPAIGN_REL/ID`, `USE_INT8=1`, `SGLANG_YUE2_VELOCITY_GRAPH=1`); `SGLANG_YUE2_VAE_DIR` legacy; `YUE2_PYTHON` inside runtime; no `HSA_OVERRIDE_GFX_VERSION`; `LD_LIBRARY_PATH` clean.
4. Mode: read `YUE2_CAMPAIGN_MODE_FILE` (must exist); validate via `b_only.validate_mode` (1.4 campaign, allowed_arms B, all five metrics, counts, campaign_id=1.4). Missing mode file = fail.
5. Weights: base sha, delta sha and `quant_config.json`, VAE legacy config/sha; `$INT8_LINK_ROOT/yue2-3b` exists, resolves (realpath) to the pinned delta dir, not missing; `ar_int8.safetensors` exists; reject online-quant fallback indicators.
6. SGLang source: clean pinned commit; patch sha `7c7de790…`/`c22aa711…` applied exactly (git apply reverse check), no dirty files; source digest; `cuda_graph.py` contains `seqused_k=used_lengths`, no `flash_sliced`; `fast_topk_amdgpu` importable; NAR backend must be recorded (`triton_fallback`) not assumed.
7. Capacity/limits: record `memlock` soft/hard, WSL RAM, commit limit, `max_map_count`; do not fail on low memlock alone but emit it and require the frozen capacity policy file to acknowledge it (e.g. Q3O not in hybrid pinned mode).
8. Emit JSON receipt with all observed values + `preflight_sha256` and exit 2 on any missing/failure. Never substitute defaults for missing fields.

### 3.5 `scripts/runtime_fingerprint.py` — real identity only; new v1.4 schema

Observed: fallbacks `identity.get('torch') or '2.14.0+rocm10.1.0'`, `hip_v or '7.16.26385'`, `dev.get('name') or 'AMD Radeon Pro W7900D'`, `gcn or 'gfx1100'` (68-73), `gpu_name or 'W7900D'` (101); `campaign_rel` default v1.3 (94-95); `rocm_sdk_v` default `10.1.0` (79); `patch_digests()` reads Q patches and an optional 0003 (40-48) → wrong directory for v1.4; `nar_backend` guess from find_spec (85-89); acceleration fields asserted by constants without evidence (114-131); no platform/VRAM/capacity.

Required:
1. Build a new schema (`yue2-runtime-fingerprint/2`) with: campaign id/rel; hardware `{gpu_name, gcn_arch, gpu_count, vram_bytes, driver_version, windows_build, wsl_kernel, wsl_version}`; runtime versions; pins; `sources` = D patch digests + source tree digest manifest + extension object sha256 list + hipcc/compiler version + build flags; `models` shas; `evaluator_identity`; `acceleration` derived from the actual worker identity + preflight/audit receipts (attention backend, seqused_k evidence, graph capture/replay counts, sampler backend, int8 fields, nar backend, vae); `capacity` `{policy_id, q3o_placement_mode, q3o_reserve_gib, ...}`; `config_digest` (see §4).
2. **No `.get(...) or <constant>` fallbacks for identity fields.** Missing `device.name`, `gcn_arch`, vram, torch/hip version, worker dispatch, etc. → raise `FingerprintError`; do not default to W7900D/gfx1100.
3. `acceleration` claims must be booleans derived from evidence-only (e.g. attention_backend from response/timing identity; seqused_k from audit JSON); absent evidence → `null`/raise for formal, not `True` by default.
4. `patch_digests()` must enumerate D's frozen patch set (`D/patches/…`): 0001 sha 7c7de790…, 0002 sha c22aa711…, plus any v1.4-only patch with its own sha; assert exact expected sha (hard fail on mismatch); no Q path fallback.
5. Include the 24 GB capacity policy id (from `D/design/CAPACITY_POLICY_24GB.json`, after probe) and its sha; change of policy → new fingerprint → re-collect.
6. Compute `fingerprint_sha256` over canonical JSON; the frozen digest is written to `D/RUNTIME_FINGERPRINT.json` after full qualification and before formal runs. Validators and every accept path must compare exact equality to the frozen digest.
7. Unit tests: missing device → raises; W7900D name → raises; gfx1100-only (wrong name) → raises; missing worker field → raises; fingerprint stable across PID/time/cwd; change any env/capacity value → digest changes.


### 3.6 Ownership, WSL VRAM sampling, and helper extraction (`run_mechanism.py` + supervisor)

Observed: `active_vram_path()` only looks at `/sys/class/drm/card*/device/mem_info_vram_used` (36-55) → in WSL there are none → `VramSampler.path=None` → `peak_vram_bytes=0, available=False` silently; supervisor `gpu_status()` calls `rocm-smi` (486-496) → `'GPU status unavailable'`; `gpu_other_owner()` uses global `pgrep -af 'sglang_entry.py serve'` (498-507) → any other WSL task/server (any port) counts; `cleanup_orphan_servers()` (273-317) kills every `sglang_entry.py` argv on our port without checking owner; `recover_orphans()` deletes `wsb/gpu.lock` from a plain pid file (319-327); `run_wsb_full` and `run_mechanism` also use pid-file `state/gpu.lock` (run_wsb 248-256, run_mech 349-357); `run_mechanism.main` is the 93-slot A/R/B matrix (375) and must not be executed.

Required:
1. **Extract** `start_server`, `identity_checks`, `http_json`, `parse_prompt`, `sha256_file`, `atomic_json`, `append_jsonl`, `stop_process` into a new v1.4 module (e.g. `D/scripts/v14_common.py`); `run_wsb_full` imports that; `run_mechanism.py` is not imported by any v1.4 entrypoint. (If importing old helpers is kept for regression only, guard by an explicit audit flag and never reachable from main campaign.)
2. **Ownership record**: before/at server start write `$YUE2_QUAL_STATE/runtime/ownership/<run_id>.json` with `{schema, campaign_id, run_id, role, pid, pgid, starttime_ticks, port, server_identity_path, token, started_utc}`. Verify ownership by: `/proc/<pid>/stat` starttime == record; `/proc/<pid>/environ` contains `YUE2_RUN_ID`; cmdline contains our port & `sglang_entry.py serve`; `os.getpgid(pid)==pgid`; token matches. Any mismatch → not owner → do NOT kill.
3. Replace `gpu_other_owner()`: do not use pgrep. Determine contention by (a) shared flock acquire/test and (b) Windows GPU dedicated-use counters; if GPU memory is held without our lock/ownership record → WAITING_FOR_GPU (never kill). Verify only our own process tree.
4. Replace `cleanup_orphan_servers()`: only kill a PID that matches an ownership record for this campaign/state and is not our current child (verify starttime first); SIGTERM own pgid, wait, SIGKILL as last resort; log receipt. Never kill by generic cmdline match.
5. **WSL VRAM sampler**: in-worker: sample `torch.cuda.memory_allocated()`, `max_memory_allocated()`, `memory_reserved()`, `mem_get_info()` via a separate lightweight thread (safe, no GPU sync) + record `source='torch'`. Outside-worker: a Windows-side probe (PowerShell `Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage'` + `\GPU Process Memory(*)` and `\GPU Adapter Memory(*)\Shared Usage`; adapter identified by LUID not by count) run in a timeout child from WSL (e.g. `powershell.exe -NoProfile -Command …`), parse, record samples/timeouts. `peak_vram` receipt must state `{source, available, samples, peak_dedicated_bytes, peak_shared_bytes}` and never report 0 as if measured. If neither is available → explicit `unavailable` + `N/A` in report.
6. **Locking**: only `YUE2_GPU_LOCK` flock. `gpu_lock.py` must point to it; supervisor holds it around generation and scoring; child gets token; standalone tools use same flock; implement wait with timeout + owner receipt; remove pid-file locks from `run_wsb_full` and `run_mechanism` (or ignore legacy only).
7. Add tests: fake process with same argv on another port is not killed; stale ownership record with reused PID is not owner; our record with matching starttime is; lock is released after crash; two concurrent jobs never both hold the lock.

### 3.7 `scripts/full_campaign_supervisor.py` — v1.4 mode, roster, ownership, no historical leak

Observed: `D_REL` default v1.2 (36), `IS_V12` (37), many v1.3 strings (655, 717, 1131); `historical_slots` loaded from `Q/evidence/generation/runs.jsonl` v1.2 (170-175) and used to prefer non-historical slots in `next_batch_slots()` (407-417) → a v1.2-era ordering leak; `all_slots` = Q 768-row plan (170); `scoring_pending` keyed only by (i,j,metric) (450-469); `scoring_counts`/`focus_scoring_progress` read `evidence/scoring/metric_results.jsonl` and ignore audio/backend identity; `_score_locked` passes `--merge-existing` only for v1.2 (939-940) but else nothing prevents; `gpu_status` rocm-smi (486-496); pgrep ownership (498-507); cleanup (273-330); `maybe_score` 300 s throttle (903-905) can defer scoring; `_score_locked` doesn't pass fingerprint/roster flags; supervisor never checks `campaign_id` equals 1.4 except mode.

Required:
1. Replace module-level D_REL default with the v1.4 constant and require env equality (or import `b_only`); `IS_V12=False` branch stays but v1.4 code path must not rely on v1.2 paths. Update every header path to v1.4; use `self.d` for all outputs (failure/recovery/live/status).
2. Remove `historical_slots` (set empty) and the historical-first ordering: `next_batch_slots` = roster order (block 1→12) over pending B slots. `all_slots` = D B roster (384), not 768. No v1.2 evidence read at all.
3. `scoring_pending()`: key must include current audio sha + metric identity (evaluator id, ASR backend). Add `scoring_pending_v14()`: scan local candidates (valid `result.json`, `campaign_id==v1.4`, fingerprint==frozen, audio sha) and compare to `metric_results` rows whose `audio_sha256` matches and `status=='complete'` and evaluator identity matches. So a changed audio/backend invalidates old score → pending again.
4. `_score_locked`: call `score_and_collect.py` with explicit `--mode-file`, `--roster`, `--fingerprint-file`, `--arms B`, all five metrics; never `--merge-existing`; add startup/recovery full rescan of scoring gaps (already line 1033; ensure it runs even when pending==0 via force); after last batch and completion loop call scoring with `force=True` and loop until `scoring_pending_v14` is empty or genuine failure (don't rely solely on 300 s throttle). Add explicit last-batch test: after final candidate appears, scoring is invoked and the last candidate's 5 values + 4 ASR appear; repeated run no duplicates.
5. `gpu_status`/`gpu_other_owner`/`cleanup_orphan_servers`/`recover_orphans` use the §3.6 ownership + WSL probes; no pgrep, no rocm-smi, no blind PID-file unlink.
6. Add preflight `preflight_v14.py` and mode/campaign identity check before any child; check frozen fingerprint file exists; fail closed if missing. On startup confirm no old state (`state/wsb/candidates` etc. must be new empty for v1.4); if old rows present, refuse or quarantine under v1.3 prefix.
7. `write_live_progress`/`write_runtime_state`/`CAMPAIGN_STATE`: use new schema names for v1.4 (e.g. `yue2-qual-execution-v14-runtime-B-only/1`); record `campaign_id` non-empty (currently `os.environ.get(...)` may be empty). Don't publish/report before mode validated.
8. Remove `update_pr_B.py` call from any v1.4 default path (publisher section).
9. Unit/regression tests: old v1.3 mode rejected; a leftover v1.2 evidence/generation file must not alter batch order or scoring; a v1.3 ledger in an old state path never counted; last batch scoring; interrupted scoring → resume only missing; quarantine after 3.

### 3.8 Scoring + Q3O: 24 GB receipts, incremental identity, lock, last batch

Observed in `score_and_collect.py`: `D_REL` default v1.2 (22), `IS_V12` (23); mode enforcement only if a mode candidate exists (170-180) → v1.4 must require; `--arms` allows A/B (165-167); `--merge-existing` accepted (150-151); `run_group` validation is by (i,j) only → no audio hash/backend/fingerprint binding (213-247); out_root = Q/D_REL/evidence/scoring (377); merged Q3O rows only copy `q3o.json` receipt (350-369); no 24GB receipts; `make_q3o_launcher` sets `Q3O_RESERVE_GIB=4.5` default from H 48GB (119-120) → must be policy-driven; Q3O worker runs inside supervisor's flock but `q3o_rocm_runner.worker_main` never takes its own lock; `q3o_rocm_runner` `build_placement` reads `torch.cuda.mem_get_info()` (good) but default reserve hybrid 4.5/layered 4.0 (48GB-tuned); `q3o_rocm_engine` hybrid uses `pin_memory=True`; `generate()` clears `thinker._cache` and empties cache after each song (400-407) → good, but "large model over-residency" must be validated for CPU offload/disk staging.

Required:
1. `D_REL` v1.4 constant; require explicit mode (never fall back silently) for all v1.4 invocations; forbid `--arms` other than B; `--metrics` must be all five for formal; forbid `--merge-existing` in v1.4 (raise if passed); default `--eval-root`/paths from env not relative.
2. Review `build_eval_inputs.py` to filter/validate: only B candidate dirs whose `result.json` has `campaign_id==1.4` and fingerprint==frozen and `audio_flac_sha256` matches generation public record; reject extra/probe dirs (probes live in separate state roots); assert set ⊆ B roster and seeds. `score_and_collect` validates `expected_keys` against roster and campaign identity.
3. Validate outputs with identity: each per_song row must carry `audio_sha256` equal to the current generation audio hash and `evaluator_identity`; reject stale per_song (mtime) as today; record `--run-id`/date in log.
4. **24 GB receipts**: new `D/scripts/capture_24gb_receipt.py` (or in score_and_collect) writes `scores_root/<arm>/receipts_24gb/<slot_id>.<metric>.json` (schema `yue2-qual-24gb-receipt/1`, see §5). Generation-side receipt appended to 24gb receipts ledger; Q3O worker embeds placement receipt fields in q3o sub_scores (already `engine_metrics`), plus a separate file with full placement/reserve/pinned/free-before-after. Never merge budget receipts across sources; include source for each number.
5. **Q3O policy**: default placement and reserve come from frozen `CAPACITY_POLICY_24GB.json`; do not default 4.5/4.0; for 24GB likely `layered` or disk-backed staged (see §6). `Q3O_PLACEMENT_MODE`/`Q3O_RESERVE_GIB` must be set explicitly; record `device_map`, `resident_layers`, `streamed_layers`, `free_vram_bytes`, `reserve_bytes`, `pinned_bytes`, `vram_peak_alloc_gib`, `input_samples`, `audio_seconds`, `feature_frames`, `finish_reason`, `full_audio_no_truncation`, `invalid_score_count`, `generated_tokens`. `build_placement` already uses live free VRAM; record the values.
6. **Pinned-memory/disk staging**: on WSL, `pin_memory=True` (hybrid) fails to exceed 64 MiB lock; decide from probe. If layered naive CPU offload exceeds 23.5 GiB RAM, implement disk-backed mmap sharded load / bounded cache (pure precision) in `q3o_rocm_engine.py` with a *new engine variant string*, not silently mixed; record it in metric identity. `install_judge_patch` / `worker_main` must handle worker crash and preserve `q3o_journal`.
7. **Lock**: `q3o_rocm_runner.worker_main` should assert it runs under the shared GPU lock (env token from supervisor; or acquire flock itself). Add `gpu_ownership` to `worker_main` or accept inherited token; ensure no two Q3O workers. In `score_and_collect`, acquire the shared lock once for the whole scoring group (supervisor already does); record lock holder and verify free VRAM before/after.
8. **Over-residency / retention**: after each Q3O scored row, verify freed memory (`torch.cuda.mem_get_info`), clear KV/cache, `gc.collect()`, `empty_cache()` (present 400-407); also clear between metric stages and after final batch; write receipt; if peak exceeds threshold abort with recorded failure instead of OOM-killing generation. Never keep multiple Q3O model instances; `--jobs 1` for Q3O on 24GB; output each candidate/metric immediately so a crash doesn't lose prior work.
9. **Last batch**: after a new candidate is scored, persist per-candidate results incrementally (per_song write in run_group) and call collect_scores to update metric_results; rescan gaps at every loop; ensure when the final generation batch ends (no new candidates) `scoring_pending` still forced; test: fill 383, generate last one, make sure its 4 ASR + 5 metrics are collected and selected; kill scoring mid-way then resume → no duplicates/no lost candidate; `--merge-existing` disabled.
10. Add `--require-complete` formal mode: return nonzero if any of 5 metric values per local candidate is missing (already fail-loud on failures; keep).

### 3.9 `collect_scores.py`, `build_eval_inputs.py`, `finalize_wsb_candidate.py`

- `collect_scores.py`: lines 21-22 default campaign ID 1.3; plan loads Q 768 rows + loops `for arm in ('A','B')` (155-163, 179); `merge-existing` code path (473-575) is a historical by-path merge — must be **removed or hard-disabled** for v1.4; `out_root` default Q/evidence/scoring; config-id default qualification-v1.1; also writes A files; must use D roster (384 B), `campaign_id` v1.4, `config_id` e.g. `qualification-v1.4-wsl2`, and require both `campaign_id` and `runtime_fingerprint` non-null on each record. Add `24gb_receipt_id` or reference; after collect, run `validate_public_B.py`-like in-memory check.
- `build_eval_inputs.py`: no roster/campaign/fingerprint filtering (lines 39-64); add B roster/slot-id validation, campaign_id + runtime_fingerprint + audio hash check via generation records; reject probe dirs.
- `finalize_wsb_candidate.py`: `--campaign-id` defaults env (line 143); ensure it is required and equals v1.4; verify `run_id`, `worker identity` hashes; canonical_config_fingerprint must include v1.4 config digest. (Need read fully when implementing; no v1.3 hardcode seen, but args must be mandatory.)

### 3.10 Validators: positive v1.4 binding, full fingerprint, cross-platform reject

Observed: `validate_public_B.py` default D v1.2 (19); its required files still include only old names; delegates to recompute; no fingerprint check itself. `analysis/recompute_public_B.py`: default D v1.2 (20); hardcoded `campaign_id != "MISSION YuE2 INT8 1.3 …"` (127-130) — with v1.4 rows the check is **skipped** if no ENVIRONMENT_MANIFEST.json (the condition has `and (root/'ENVIRONMENT_MANIFEST.json').is_file()`), and otherwise would reject v1.4; fingerprint check only compares `r['runtime_fingerprint']` to `RUNTIME_FINGERPRINT.json.fingerprint_sha256` if present (131-136) and does not compare full fingerprint content; no rejection of cross-platform records beyond generation fields; no campaign/hardware gate; `recompute` accepts any `/protocol` from root; `validate_public_B` checks non-B arms and forbidden text (good).

Required:
1. Replace hardcoded v1.3 campaign string with v1.4 constant; require `campaign_id == 'YUE2-INT8-1.4-RX7900XTX-WSL2-B'` for every generation row regardless of file presence. Add `hardware/platform` block check (`runtime_fingerprint ==` the frozen 1.4 sha; `RUNTIME_FINGERPRINT.json` sha == `fingerprint_sha256` in its contents; compare full canonical fields to `D/RUNTIME_FINGERPRINT.json` maybe recompute from `--fingerprint`).
2. Add dedicated `--fingerprint-file` and `--roster`; assert roster sha `aa360305…`, 384 rows; assert all slot ids match; seed rules; no duplicates; selected winners; metric arithmetic; coverage exactly as currently.
3. Reject cross-platform: any generation/ASR/metric row whose `runtime_fingerprint` absent/mismatch or whose `campaign_id` differs; any `campaign_id`/`runtime_fingerprint` mismatch in ASR/metric identity; any backend switch across rows; any per_song/per-repeat `audio_sha256` mismatch; any Q3O audio_seconds ≤ 30 (existing) plus full-length fields (`full_audio_no_truncation is True`, `input_audio_seconds`≈`audio_seconds` tolerance) and missing 24GB receipt fields.
4. Require `24gb receipts` presence for 384 candidates (all five metrics) and that their identity matches. Add violations for pure-residency language? no; not in data.
5. Keep strength: final counts 384/1536/1920/192/960; slices all/selected/zh/en; bootstrap optional; print JSON with `passed`, `errors`, `counts`. Add tests for wrong campaign, wrong fingerprint, cross-platform row, wrong audio, cross-backend, missing Q3O, 24GB receipt missing, stale v1.3 row → all must fail.

### 3.11 Publisher — allowlist, new branch, dry-run default, no PR #55

Observed: `publisher.py` D_REL default v1.2 (27); `Publisher` default `branch=BRANCH` imported from `remote_readback` (likely w7900 branch); `github_api_sync.REPO='AIwork4me/YuE2-ROCm-Research'` (16) and `diff()` scans **the whole repo** and pushes every changed file (93-157) → v1.4 must allowlist D paths; `publisher.update_public_views` invokes b_only_report + `generate_reports_v13.py` (150-156); `push_and_verify` uses GitHub API sync for non-v1.2; `main()` auto-runs `update_pr_B.py` after publish (478-487) → touches PR #55; `publish_scoring.py` branch `validation/yue2-int8-blog-w7900` (52); `publish_shard.py` defaults v1.2 (29); `update_pr_B.py` edits PR #55 title/body and hardcodes 1.3 (50,75); `b_only_report.py` campaign_id default 1.3 (25-26, 539 header); `update_status.py`, `update_scoreboard.py`, `analysis/build_reports.py` hardcode W7900D 1.1/1.3 paths (e.g. build_reports 253,337,535,736) — not usable for v1.4.

Required:
1. **New v1.4 publisher** (`D/scripts/publish_v14.py`) or parameterized fork. Default **dry-run**: no commit/push unless `--push` + explicit `--allow-branch validation/yue2-int8-blog-rx7900xtx-wsl2` + `--confirm-sha` etc. Never call `update_pr_B.py`; no PR #55 writes; no default remote.
2. **Allowlist**: only files under `research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only/`; allowed extensions `.md .json .jsonl .csv .py .sh .txt .svg .png`; deny `__pycache__`, `.pytest_cache`, `.tmp`, `.pyc`, `.wav`, `.flac`, `.safetensors`, `.git*`; max size; new-file only allowlist; secret scan + forbidden text scan (lyrics/transcript/phoneme) + scan_publish_safety; path length; no symlinks; enforce branch exact, repo exact; refuse if diff contains anything outside allowlist (fail closed).
3. Reuse `github_api_sync` only after scoping its `diff()` to *only* the allowlist: pass an explicit path set and do not push everything else (`diff` currently returns all repo changes). Add a local `--dry-run` report of changed paths/hashes before any push; require lead-signed commit.
4. New branch `validation/yue2-int8-blog-rx7900xtx-wsl2`; update `remote_readback.BRANCH` default (check; currently old branch) via explicit parameter; do not write v1.3/v1.2 paths. `publish_scoring.py` branch must be v1.4 branch; update `publish_shard.py`/`update_status.py` to v1.4 paths or skip them.
5. New reports generator `generate_reports_v14.py` (fork `generate_reports_v13.py` from H/scripts) reading D and writing D; replace W7900D/1.3 text with v1.4; use `b_only_report` v1.4 if kept. `analysis/build_reports.py` old 1.1 generator must not run for v1.4.
6. Remote readback must verify by fixed SHA with per-file sha256 and compare to local; per v1.4 paths only; store receipt in D/READBACK_RECEIPTS.jsonl. If no push authorization: remain local, `REMOTE_VERIFIED` = not executed — document.
7. Tests: dry-run yields no push; a file outside allowlist blocks; touched PR API is never called (monkeypatch); branch wrong → fail; old SHA readback fails; path conflict fails; `.csv` with forbidden text fails.

### 3.12 Entry scripts, env, tests

- `env_v14.sh` (DRAFT) is the fixed template; source after runtime activate. Add `D/scripts/start_v14.sh`, `resume_v14.sh`, `status_v14.sh` (forks of Q `start_full_campaign.sh`, `resume_full_campaign.sh`, `full_campaign_status.sh`) that set env_v14, verify b_only mode and preflight before launching supervisor, and delete any v1.3 state path references. Do not use old `resume.sh`/`run_all.sh` (Q root; v1.2/v1.3 assumptions).
- `activate_rocm101.sh` (from H) is parameterized by `YUE2_ROCM101_ROOT`; v1.4 uses `/home/rocm/yue2-int8-blog-1.4/runtime-rocm101`; keep a v1.4 copy with the new default and `install_rocm101.sh` review. `verify_rocm101_runtime.py` needs v1.4 hardware gate (name/VRAM) and WSL checks; output `D/evidence/ENVIRONMENT_VERIFICATION.json`.
- Tests: create `tests/test_v14_regressions.py` and run with a stub/mock GPU; must include: wrong GPU (same gfx1100, name W7900D), missing hardware field, old campaign leak, env A/B mis-set, same seed different slot, missing delta, cache cross-shape, generation interrupted, scoring interrupted, missing Q3O, same slot different audio, cross ASR backend, last batch failure, duplicate resume, corrupted audio, publish path conflict, old SHA readback, plus `b_only` mode load, roster exactness and fingerprint drift.

## 4. New v1.4 artifacts to add (before formal freeze)

| Path | Content |
|---|---|
| `D/scripts/preflight_v14.py` | exact hardware/identity/mode/env/weights/preflight receipt (replaces Q preflight for v1.4) |
| `D/scripts/v14_common.py` | start_server, identity_checks, WSL VRAM sampler, ownership records, locks |
| `D/scripts/capture_24gb_receipt.py` | 24 GB receipt writer + host GPU probe (timeout child) |
| `D/scripts/score_v14.py` / adapted `score_and_collect.py` | 24GB receipts, identity-bound incremental scoring, no merge |
| `D/scripts/validate_v14.py` / adapted validators | v1.4 campaign + fingerprint positive validation |
| `D/scripts/publish_v14.py` | allowlisted dry-run publisher, new branch |
| `D/scripts/generate_reports_v14.py` | v1.4 reports (fork v13) |
| `D/protocol/…`, `D/environment/…` | hash-verified copies (see SOURCE_PROTOCOL_HASHES required list) |
| `D/design/PROTOCOL_FREEZE.json` | sha256 of frozen protocol/mode/env/capacity/fingerprint + date + lead review record |
| `D/design/24GB_PROBE_REPORT.md` | measured capacity probes before freeze |
| `D/RUNTIME_FINGERPRINT.json` | final v1.4 fingerprint (after qualification) |

## 5. 24 GB receipt — concrete schema (`yue2-qual-24gb-receipt/1`)

One record per (run_id, slot_id, stage/metric) plus generation-level. Required fields:

```json
{
  "schema": "yue2-qual-24gb-receipt/1",
  "receipt_id": "<sha256 or run:slot:metric>",
  "utc": "...", "run_id": "...", "campaign_id": "YUE2-INT8-1.4-RX7900XTX-WSL2-B",
  "runtime_fingerprint": "<frozen fp sha>", "capacity_policy_id": "v14-cap-<n>-<hash>",
  "role": "generation|per|songbench|mulan|allmusiccaps|q3o",
  "slot_id": "B_pNNN_cN", "audio_sha256": "...", "metric": "...",
  "backend": "...", "evaluator_identity": "wsb_metrics-2026.09.09.2-rocm-patched",
  "torch": {"max_memory_allocated_bytes": 0, "max_memory_reserved_bytes": 0,
            "mem_get_info_free_before_bytes": 0, "mem_get_info_free_after_bytes": 0,
            "mem_get_info_total_bytes": 0},
  "windows": {"gpu_dedicated_bytes_peak": 0, "gpu_shared_bytes_peak": 0,
              "system_ram_used_bytes": 0, "samples": 0, "source": "powershell Get-Counter …"},
  "vram_peak_alloc_gib": 0.0,
  "placement": {"mode": "...", "reserve_gib": 0.0, "resident_layers": 0,
                "streamed_layers": [], "pinned_bytes": 0, "device_map_sha256": "..."},
  "notes": "..."
}
```

Rules: never sum allocated+reserved or Windows dedicated+torch allocated (different accounting); always label the source; missing value = `null`/`unavailable`, never 0; a receipt is bound to audio hash + fingerprint, so a re-generated audio invalidates it.


## 6. Unresolved points / decisions needed before freeze

1. **Paths from task-1/task-2 not final**: `SGLANG_REPO`, `FLASH_FLOAT_REPO`, runtime root, evaluator root, WSB manifest/upstream_song, model dirs. DRAFT env uses `/home/rocm/yue2-int8-blog-1.4/{runtime-rocm101,src/sglang,src/flash-float,assets/wsb_eval_rocm,models}` and state `/home/rocm/yue2-int8-blog-1.4/state-v14`; reconcile before freeze. (Candidate source layout in task-1 may put them under different names.)
2. **Hardware confirmation**: torch.cuda.get_device_properties name/total_memory exact bytes must equal RX 7900 XTX 24 GB before freeze; the values in the DRAFT are from Windows PnP (driver 32.0.32029.2010) and nominal 24 GB, not from a WSL HIP probe yet. `gfx1100` alone is not enough.
3. **Q3O on 24 GB is the main capacity risk**: H's hybrid 34/14 needs 44.21 GiB torch peak; WSL RAM 23.47 GiB and memlock hard 64 MiB → hybrid pinned infeasible and pure CPU offload likely too small. Need a probe-backed placement: `layered` may also exceed RAM. May need disk-backed mmap/sharded staging with bounded cache, a new `engine_variant` string and full numeric/frame re-validation (no truncation, no substitute model). If it cannot be made to fit, Q3O stays PENDING and the rest is delivered (as mission allows) — freeze must say so explicitly. **Do not silently keep 4.5/4.0 reserves.**
4. **PER backend**: native ROCm vLLM 0.19.1 viability unknown here; if only Transformers ROCm fallback works, the decision must be recorded before any ASR and all 384 x 4 repeats must use that one backend (`transformers-rocm-fallback`); never call it native vLLM.
5. **NAR/AR capacity settings**: 24 GB may require NAR velocity-graph pool max active shapes=1 / release policy, AR graph session changes, query chunk/session changes; must be probed and frozen in capacity policy before formal. Current DRAFT leaves them null.
6. **Whether any v1.4-only source patch is needed** (e.g., v1.4 WSL fixes, capacity knobs) — none exists yet; if added, patch hash/doc and fingerprint digest must be frozen; the H 0001/0002 patches are the only ones assumed now. Also note H's 0001 includes `SGLANG_YUE2_VELOCITY_GRAPH`? Q env no; assignment expects the source supports it already from SGLang commit — verify import path exists; if unsupported, this is a source change to freeze.
7. **Ownership/lock design has not been implemented**; if the lead prefers a simpler design at least the pgrep/rocm-smi/sysfs/cross-task kills must be removed, and the new `YUE2_GPU_LOCK` must cover all GPU stages (including Q3O worker).
8. **Publish authorization**: whether a remote branch may be pushed; default must be local + dry-run; no PR #55 updates. Branch name proposed `validation/yue2-int8-blog-rx7900xtx-wsl2` (confirm not existing).
9. **Whether `--merge-existing` or v1.3 evidence leftovers are present in v1.4 state root** must be zero; any old state must be isolated. New state root is empty (not yet created).
10. **DRAFT naming**: these files are DRAFT_ and not referenced by code until lead promotes (DRAFT_campaign_mode.json → D/campaign_mode.json, DRAFT_env_v14.sh → env_v14.sh, etc.). Promotion + sha record is a lead action.
11. **WSL2 specifics**: `/dev/kfd` absent, no `/sys/class/drm`, rocprofiler unavailable, amd-smi events disabled, no TDR changes, no system driver changes. Whether Windows-side counters are readable from WSL (powershell.exe) must be tested before relying on them; fallback = torch-only sampler with explicit scope/limitations.
12. **Timing/claims**: no cross-platform speed claim; per-machine RTF only; historical 1.117601 / 1.022771 references are calibration only.

## 7. Required order of work (gate sequence)

1. Lead freezes names: promote DRAFT_* → canonical; record `design/PROTOCOL_FREEZE.json`; create D/protocol + D/environment from hashes.
2. Implement §3.1-3.5 + §3.12 env/preflight/fingerprint; unit tests; `preflight_v14` PASS with real hardware (task-1).
3. Implement §3.6 ownership/WSL VRAM + §3.7 supervisor; tests (fake wrong owner etc.).
4. Capacity probes: single-song peaks; 8-request cache growth; Q3O placement; write `design/CAPACITY_POLICY_24GB.json` and `design/24GB_PROBE_REPORT.md`; update PREREGISTRATION + fingerprint; freeze.
5. Implement §3.8-3.11 scoring/validation/publisher; tests incl. last batch and 24GB receipts.
6. P0 demo → P1 probes → P2 closed loop → P3 full 384 (only after all gates); P4 stability; etc.
7. Validate `validate_public_B_v14` FINAL; independent recompute; publish dry-run; report.

## 8. Regression test checklist (mapped to mission §8.2.5)

wrong GPU same gfx1100 (W7900D name) · missing hardware field · old campaign id leak (v1.3 mode) · env mis-set A/B · same seed different slot · missing delta / bad link · cache cross-shape (NAR graph) · generation interrupted · scoring interrupted · missing Q3O · same slot changed audio → old scores invalid · cross ASR backend · last batch failure/last candidate scoring · duplicate resume · corrupted audio hash · publish path conflict · old SHA readback · 24GB receipt missing/mismatched · cross-platform fingerprint row · roster not exactly 384 · historical_slots leak.
