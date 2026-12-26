# YuE2 INT8 1.5 — RUNBOOK / recovery

## Locations
- WSL repo: /home/rocm/yue2-int8-blog-1.4/repo (branch validation/yue2-int8-v15-final-qualification)
- Q: /home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1
- D (v1.4, read-only): Q/execution-v1.4/rx7900xtx-wsl2-int8-only
- H (v1.3, read-only): Q/execution-v1.3/rocm101-int8-only
- E (v1.5, write): Q/execution-v1.5/rx7900xtx-final-qualification
- State: /home/rocm/yue2-int8-blog-1.4/state-v15 (gpu.lock, gpu_jobs.jsonl)
- Env: source /home/rocm/yue2-int8-blog-1.4/runtime-rocm101/activate_rocm101.sh; source D/env_v14.sh
- Windows helper dir: C:\Users\Rocm\Desktop\YuE2\v15ops (bash scripts run via wsl.exe -e bash /mnt/c/Users/Rocm/Desktop/YuE2/v15ops/<name>.sh)

## GPU discipline
- One heavy GPU job at a time. Wrap any GPU process:
  `E/scripts/v15_gpu_run.sh <name> <cmd...>` (flock on state-v15/gpu.lock; wait up to 2 h).
- No ROCm 7.2.4, no old ROCm libs, no fake /dev/kfd (WSL uses /dev/dxg), no WDDM shared counted as dedicated VRAM.
- v1.3/v1.4 data are read-only. Never overwrite old ledgers/manifests.
- Record failures to E/FAILURE_LEDGER.jsonl (JSON lines). Keep ledgers append-only.
- Long jobs: run in background (nohup ... > log 2>&1 &) and poll; write progress files under state-v15/.

## Publish
- Branch: validation/yue2-int8-v15-final-qualification. GitHub CLI: '/mnt/c/Program Files/GitHub CLI/gh.exe' auth token.
- Push via GIT_ASKPASS with the gh token (see v15ops/github push helper pattern). Never force push, never merge main.

## Current state (start of v15)
- Anchor 2e3b348 (PR #56, v1.4 RX 7900 XTX) on PR #55 d09fc2a (v1.3 W7900D). main 97f8bbe.
- v1.4: 384/384 B generation, 1536 ASR repeats (transformers-rocm-fallback), 4/5 metrics 1536/1920, selected 192 (768/960), Q3O 0/384; NUMERICS FAIL (dequant rel L2 0.00151846 > 1e-4); VAE fresh qualification missing; AR replay hooks missing; R/B ablation missing; NATIVE_PER missing.
- Phase 0 snapshot: E/audit/PHASE0_SNAPSHOT.json; PREREGISTRATION_V15.json; MISSION.md.
