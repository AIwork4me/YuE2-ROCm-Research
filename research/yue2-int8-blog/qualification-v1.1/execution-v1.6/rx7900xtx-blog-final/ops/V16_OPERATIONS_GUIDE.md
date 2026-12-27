# YuE2 INT8 1.6 — shared operations guide (read before acting)

## Canonical paths

- Repo (WSL): `/home/rocm/yue2-int8-blog-1.4/repo`
- Branch: `validation/yue2-int8-v16-blog-final` (base `452b5c3ce5d098576ff98f460c84f54272be03f5`).
- F (new v1.6 qualification tree): `/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final`
- E (v1.5 read-only baseline): same parent, `execution-v1.5/rx7900xtx-final-qualification`
- D (v1.4): same parent, `execution-v1.4/rx7900xtx-wsl2-int8-only`
- State: `/home/rocm/yue2-int8-blog-1.4/state-v16`
- v1.6 ops scratch (Windows): `C:\Users\Rocm\Desktop\YuE2\v16ops`
- Windows UNC to F: `\\wsl.localhost\Ubuntu-24.04\home\rocm\yue2-int8-blog-1.4\repo\research\yue2-int8-blog\qualification-v1.1\execution-v1.6\rx7900xtx-blog-final`

Shell access from Windows: `wsl.exe -e bash -lc '...'` or `wsl.exe -e bash /mnt/c/Users/Rocm/Desktop/YuE2/v16ops/your_script.sh`.
Activate ROCm 10.1 user-space in any GPU script: `source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh`.
Also source `/home/rocm/yue2-int8-blog-1.4/ops/env_build/activate_rocm101_wsl.sh` when you need SGLang/Flash-Float PYTHONPATH (adds `src/sglang/python` and `src/flash-float`).

## Hard rules (from the user mission)
- Q3O is CANCELLED_BY_USER and OUT OF SCOPE: do not run/download/test/plan Q3O.
- Do NOT modify v1.4/v1.5 evidence in E or D. Do NOT change frozen thresholds. Do not edit production sources for diagnostics without an isolated copy.
- No BF16 full-model generation/scoring; no new demo; no WMDD shared memory as dedicated VRAM.
- Every GPU experiment goes through the single-GPU queue. Never run a GPU command directly.
- Separate program exit code from scientific verdict. A 0 exit is NOT a PASS.
- Freeze the design/prereg before you look at new outcomes. Never add pairs to chase significance.
- Do not upload transcripts, lyrics, audio, weights, tokens, secrets. Public evidence only.

## GPU queue (mandatory)

`/home/rocm/yue2-int8-blog-1.4/state-v16/bin/v16q` wraps `F/ops/gpu_queue.py`.

```
v16q submit --id f07_1024_a01 --name f07_1024_a01 --priority 300 --script /abs/path/job.sh --timeout 3600
v16q wait --id f07_1024_a01 --timeout 7200
v16q status
```

- Lower priority number = higher priority. Lead/F01 uses 1000; F04 500; F05 600; F06 650; F07 300; F08 800.
- The persistent daemon is already running and owns `state-v16/gpu.lock`. Job records: `state-v16/queue/{pending,running,done}/<id>.json`; logs: `state-v16/queue/logs/<id>.log`; ledger: `state-v16/gpu_jobs.jsonl`.
- `submit` prints job id. `wait` prints the done JSON, exit code 0 only means the wrapper waited successfully; inspect the JSON's `exit_code`, then inspect your result files and evaluate the science yourself.
- Job scripts should be idempotent/resumable: write results to temp then rename; skip completed items on re-run.
- If you need a job's scientific verdict recorded, write `state-v16/verdicts/<job_id>.json` (e.g. {"verdict":"PASS|FAIL|..."}) before the script exits.
- One queue worker processes one job at a time; queue wait is normal. Do not kill other jobs.

## Write ownership (avoid conflicts)
- Lead: F00 files, F/analysis/f01*, F/analysis/f02*, final top-level docs, git.
- F10 metrics: `F/analysis/f10_v16/`, `F/tests/`, `F/scripts/v16_f10*`, `F/V16_F10_REPORT.md`.
- F04 VAE: `F/analysis/f04_vae_v16/`, `F/scripts/v16_vae*`, `F/V16_F04_VAE_REPORT.md`.
- F05 ASR: `F/analysis/f05_v16/`, `F/scripts/v16_asr*`, `F/V16_F05_ASR_REPORT.md`.
- F06 Native: `F/analysis/f06_v16/`, `F/scripts/v16_native*`, `F/V16_F06_NATIVE_REPORT.md`.
- F07 ablation: `F/analysis/f07_v16/`, `F/scripts/v16_f07*`, `F/V16_F07_ABLATION_REPORT.md`.
- Oracle/ref: `F/analysis/f01_ref_v16/`, `F/V16_F01_REFERENCE_REPORT.md`.
- If you must use an existing file, copy it into your own directory and edit there. Do not edit E, D, or v1.5 top-level docs.

## Known inherited facts (short)
- B0 production extension: `yue2_int8_block_gemv_12c4e7fc6b19df56`, source `src/sglang/python/sglang/srt/models/yue2/csrc/block_int8_gemv.cu` sha `07270eb5...`.
- v1.5 E has full numerical RCA, forced replay R/B (B_p187_c0, 9435 steps), F04 VAE 11-latent partial pair validation, F06 1536 native PER records, F10 R/B ablation (10×1024, 5×2048, 8 natural).
- v1.6 must fix the incomplete VAE pairing (7 prompts ×2 candidates, extend ≥24 prompts/48 latents), ASR batch 1/2/4/8+env isolation, Native anomaly revalidation, expanded ablation (≥20×1024, ≥20×2048, ≥12×4096, ≥24 natural, ≥8 trajectories), and F10 data repairs.
- v1.6 branch starts from `452b5c3...` = PR #57 head; origin/main equals that commit. Do not merge.

## Reporting
Write a concise markdown report plus machine-readable JSON/CSV in your area. Include: prereg path, exact input hashes, commands, sample sizes, raw result files, statistical method, verdicts, and what remains undone. Never claim anything you did not run. Report back to lead with: status, key numbers, files, blockers, GPU budget.
