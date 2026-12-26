# F01 — ENVIRONMENT & HISTORY AUDIT (v1.5)

Audit time: 2026-12-26T21:59:39Z. Branch: `validation/yue2-int8-v15-final-qualification`.
Base / anchor commit: `2e3b34817af7a717ad1c84b81440eb70cf425c8a` (PR #56 head, v1.4). Parent anchor PR #55 `d09fc2a2fa4bee129b5c9b1243ccd59e6dd6204f` (v1.3).

## 1. Pre-v15 state captured (read-only snapshot)

- Snapshot: `audit/PHASE0_SNAPSHOT.json` (git state, disk, locks, counts, key file SHA-256).
- Git: HEAD `2e3b34817af7a717ad1c84b81440eb70cf425c8a`, branch at audit `validation/yue2-int8-blog-rx7900xtx-wsl2-v14`, working tree clean, no stash, no unpushed commits; remote v1.4 branch = same SHA; remote main = `97f8bbe`.
- Remote branches fetched (`git fetch origin --prune`): many historical mission branches exist, but none has a commit newer than 2e3b348 on the v1.4 branch; PR #55/#56 are OPEN with 0 review comments / 0 issue comments / 0 reviews; #56 base = validation/yue2-int8-blog-w7900.
- GPU process state: no python/sglang/vllm/supervisor processes at audit; `state-v14/supervisor.lock` retains stale pid `547269` (not alive); v1.4 supervisor phase=exited.
- Devices: /dev/dxg present (WSL DXCore), /dev/kfd absent (expected on WSL2; never faked).
- Disk: `/` 1007G total / 675G avail; `/mnt/c` 931G / 199G avail. state-v14 20G, assets 105G, models 8.6G, runtime-rocm101 13G.
- Memory: WSL MemTotal 25,198,284,800 B (23.47 GiB), Swap 17,179,869,184 B; Windows host 34,115,710,976 B physical.
- v1.4 counts: generation_runs_B.jsonl 384 lines; asr_repeats_B.jsonl 1536 lines; metric_results_B.jsonl 1536 rows (AllMusicCaps 384, MuQ-MuLan 384, PER 384, SongBench 384; Q3O 0); v1.3 has Q3O 384 (W7900D only; not reusable for v1.5).
- Key file SHA-256 (full list in snapshot): generation_runs_B `5d2bfb541f635661349d55c2c0f8bf75c791dc76f9508957b17271c6f2d624c9`, metric_results_B `e1e5f3b3a923da9f046d7201ce10b2bfeb571d036d8acbbaaf27143f252e9e58`, asr_repeats_B `6464c6fba76da485dbbbf481bc0a7d4e7a1a96c8c63c19fea8946cb9419ec80e`, candidate_scores_B `70aa37886e1f29818d87732653df99a1e74df5911d6bbceaa4ab85cc30b1b483`, selected_192_B `aa38276f4916d085816ce16c32366c2165ba4a210c8d63cc578611b2240e5c47`.

## 2. Environment re-verification after WSL restart (2026-12-27 06:03 UTC)

`evidence/v15_environment_verification.json` (from D/scripts/verify_rocm101_runtime_v14.py under the isolated v1.4 env): **result PASS** — 8/8 checks PASS:

- dynamic_library_provenance — PASS
- fresh_hip_compilation — PASS
- gpu_allocation_and_matmul — PASS
- hip_graph_capture_replay — PASS
- identity_and_gfx1100 — PASS
- miopen_convolution — PASS
- native_flash_attention_seqused_k — PASS
- triton_compile_execute — PASS

Identity: python 3.12.3 in `runtime-rocm101/venv`; torch 2.14.0+rocm10.1.0; HIP 7.16.26385; torch.version.cuda None;
torchvision 0.29.0a0+rocm10.1.0; torchaudio 2.11.0.3+rocm10.1.0; triton 3.8.0+git669b31ac.rocm10.1.0;
GPU `AMD Radeon RX 7900 XTX`, gcnArchName gfx1100, 25,728,102,400 B VRAM, 48 CU; WSL kernel 6.18.58.1-microsoft-standard-WSL2.
Dynamic library provenance: 135 unique loaded .so, 0 old-env libraries, 102 from the new runtime; libamdhip64 / libhsa-runtime64 /
librocblas / libhipblaslt / libMIOpen / libtorch_hip / libaotriton all resolve inside runtime-rocm101.
Fresh HIP compilation, Triton compile/execute, MIOpen conv, native ATen FlashAttention with non-null seqused_k (max diff vs
reference, tail-poison leak) and HIP graph capture/replay (3 replays, values changed) all PASS.

## 3. Frozen v1.4 inputs for v1.5

All frozen input hashes are in `PREREGISTRATION_V15.json::frozen_inputs` (14 files: thresholds, protocol slots,
v1.4 generation/ASR/metric/candidate/selected, v1.3 comparison ledgers, runtime fingerprint, preregistration).

## 4. Conclusions (F01)

- Remote GitHub had no newer valid work at audit time; anchor 2e3b348 is the latest valid state containing #55 + #56.
- Independent branch `validation/yue2-int8-v15-final-qualification` created from 2e3b348; all v1.5 outputs live under
  `execution-v1.5/rx7900xtx-final-qualification/`; v1.3/v1.4 evidence was not modified.
- The v1.4 isolated ROCm 10.1.0 environment reproduces 8/8 runtime checks after the WSL restart.
- **F01 verdict: PASS.**
