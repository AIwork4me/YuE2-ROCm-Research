# ENV_BUILD — task-1 result: ROCm 10.1.0 WSL2 generator runtime + pinned sources

**RESULT: PASS** (env-rocm101, 2026-12-25T00:30Z). No model server was started and no formal generation was run.

## Host / GPU identity (observed)

- Windows 11 Pro 10.0.26300 (BuildNumber 26300); AMD Radeon RX 7900 XTX driver 32.0.32029.2010 (2026-11-18); WSL 3.0.5.0 / kernel 6.18.58.1-1.
- WSL2 Ubuntu 24.04.3 LTS, kernel `6.18.58.1-microsoft-standard-WSL2`, `/dev/dxg` present, `/dev/kfd` absent (expected for WSL GPU-PV).
- `torch.cuda.get_device_properties(0)`: **AMD Radeon RX 7900 XTX**, `gcnArchName=gfx1100`, `total_memory=25,728,102,400` bytes (23.96 GiB), `multi_processor_count=48`.
- `torch.cuda.mem_get_info()` free at probe: 23,221.8 MiB (idle; WDDM shared-memory accounting is NOT measured by this task).
- `torch.version.cuda is None`, `torch.version.hip=7.16.26385`, torch 2.14.0+rocm10.1.0 (HIP API is exposed through torch.cuda).

## Runtime: `/home/rocm/yue2-int8-blog-1.4/runtime-rocm101`

Installed by lead from stable.repo.amd.com whl-next + pinned `requirements-generator.lock` extras (`install_rocm101_lead.sh`, `install_rocm101_extras_v2.sh`); `rocm-sdk init` expanded `_rocm_sdk_devel` (log: `runtime-rocm101/logs/rocm_sdk_init.log`).

- Python 3.12.3 in an isolated venv (no system-site-packages); `rocm-sdk version` = 10.1.0; `hipcc --version` = HIP 7.16.26385, AMD clang 24.0.0git (d6f6cb691863e9258034ab48c1dfce21689d5606).
- Versions: torch 2.14.0+rocm10.1.0; torchvision 0.29.0a0+rocm10.1.0; torchaudio 2.11.0.3+rocm10.1.0; triton 3.8.0+git669b31ac.rocm10.1.0; transformers 5.17.0; numpy 2.5.3; apache-tvm-ffi 0.1.16; safetensors 0.8.0; soundfile 0.14.0; librosa 1.0.1; accelerate 1.16.0; yue2-infer 0.1.5 (local wheel `models/YuE2-3B/yue2_infer-0.1.5-py3-none-any.whl`).
- Device wheels present: amd-torch-device-gfx1100 + amd-torch-device-gfx110x 2.14.0+rocm10.1.0 (gfx110x carries the AOTriton gfx11xx FlashAttention images), amd-torchvision-device-gfx1100.
- **WSL2 loader fix (critical):** the SDK ships only versioned `librocdxg.so.1`; ld.so asks for unversioned `librocdxg.so` and otherwise falls back through ldconfig to `/opt/rocm` 7.2.4 → `undefined symbol: hsaKmtSetPersistingCacheSize` → segfault. `runtime-rocm101/sdk_links/` now holds `librocdxg.so→_rocm_sdk_core/lib/librocdxg.so.1`, `libamdhip64.so→…so.7`, `libhsa-runtime64.so→…so.1`, `libhiprtc.so→…so.7`; `LD_LIBRARY_PATH` puts `sdk_links` first, then `_rocm_sdk_core/lib`, `_rocm_sdk_libraries/lib`.
- Loaded-library audit: 135 shared objects, 102 from the isolated root, **0** from `/opt/rocm`, `/opt/venv` or `/home/rocm/qir` (old 10.2 venv). `librocdxg.so.1` loaded from `runtime-rocm101/…/_rocm_sdk_core/lib/librocdxg.so.1`.
- Activation: lead's `runtime-rocm101/activate_rocm101.sh`; wrapper `ops/env_build/activate_rocm101_wsl.sh` sources it, fail-closed checks the sdk_links resolve into `runtime-rocm101`, and adds `PYTHONPATH=src/sglang/python:src/flash-float`.
- `pip check`: rc=1 due only to `yue2-infer 0.1.5` metadata pins (torch==2.10.0, transformers==4.57.6, numpy==2.2.6, …; the frozen v1.3 lock also pins these newer versions, so the local wheel metadata is overridden by design). After excluding the 8 yue2-infer lines, `pip check` has 0 findings (`pip_check.txt`).

## Runtime verification — 8/8 PASS (`runtime_verification_wsl2.json`)

Adapted from H `verify_rocm101_runtime.py` for RX 7900 XTX (identity: 7900 XTX/48 CU/24 GiB, 120 s signal alarm per check, librocdxg+no-qir checks). `result=PASS`; checks:

| check | status | key evidence |
|---|---|---|
| identity_and_gfx1100 | PASS | torch 2.14.0+rocm10.1.0, HIP 7.16.26385, gfx1100, RX 7900 XTX, 25728102400 B, 48 CU, triton 3.8.0+git669b31ac, torchvision/torchaudio exact |
| dynamic_library_provenance | PASS | 135 loaded .so, 102 from root, old_env_libs=[]; libamdhip64/libhsa-runtime64/librocblas/libhipblaslt/libMIOpen/libtorch_hip/libaotriton/librocdxg all under runtime-rocm101 |
| gpu_allocation_and_matmul | PASS | fp32 max_abs 0.00013; bf16 0.248657; fp16 0.031082 (64×64 check vs CPU) |
| fresh_hip_compilation | PASS | `_rocm_sdk_devel/bin/hipcc`, source compiled fresh with `--offload-arch=gfx1100`; .so sha256 f86e3323…; build.ninja old-path hits 0 |
| hip_graph_capture_replay | PASS | capture + 3 replays, values change between replays, graph matmul replay matches |
| triton_compile_execute | PASS | n=4096 add kernel, 2 .hsaco in runtime-rocm101/triton_cache |
| miopen_convolution | PASS | fp32 max_abs 1.526e-05; fp16 finite |
| native_flash_attention_seqused_k | PASS | non-null seqused_k [5,11], max diff 0.004307, mean 0.000723, tail-poison leak 0.0; backend = native ATen _flash_attention_forward (AOTriton) |

`gpu_identity_probe.json` (separate 120 s-timeout identity probe) also confirmed: ok=true, torch 2.14.0+rocm10.1.0, gfx1100, 7900 XTX, 23.96 GiB, 48 CU, small tensor + 1024×1024 matmul OK, librocdxg/hip/hsa loaded from root, old_rocm_libs_loaded=[].

Preflight: `preflight_result.json` ok=true (00:29:34Z): versions, GPU identity, sdk_links inside root, no old libs, source baseline ancestry, spot checks (`seqused_k=used_lengths` present, `flash_sliced` absent, `quantize_act_h128` present). Lead's independent `preflight_full.json` also ok=true and `verify_runtime_v14.log` also shows 8/8 PASS.

## Pinned sources

### SGLang — `/home/rocm/yue2-int8-blog-1.4/src/sglang`

- Pinned: yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork @ `5a105f03787dd0e6cea184fcff3353afa9857534`; GitHub commit.tree = `abae946d2a1becaff7401771ec06d63f8e4b0126`.
- Source: lead's codeload archive `/home/rocm/yue2-int8-blog-1.4/audit_src/sglang_ref.tar.gz` sha256 `156df0820196077745486b093f4935c69a66cf24ef76f254c907bb4c8c930ecb` (36,676,976 B); extracted tree copied to `src/sglang`; git-init + commit.
- Clean commit `d0acbf10c905c6915f31ce9844110869fe5c2dbc`; **clean tree equals GitHub commit.tree** (`abae946d…`, 10153 blobs). Note 62 tracked files are matched by `.gitignore`; `git add -A -f` was required (tree SHA equality after force-add is the proof all 10153 blobs match the GitHub API list).
- Patch 0001 sha256 `7c7de7906ca5588b9b63d66e6425666d37d6cdf9f303e4467b330c87a8f1bf2f` ✓; `git apply --check --index` PASS on a detached clean worktree at `d0acbf10`; applied commit `2bd1256954774ac5f78d41c037f5f62061bdbce1`, patched tree `9d48bb9f509d5bc04173efc598d5fda2c355927a`; 9 files +595/−27; `git diff` text == patch text; reverse apply check OK.
- Current HEAD is a **descendant** of the baseline: `169e03ccba5af964ba833bb466d4ecab1c3f17c6` (vram-24gb-applied v1.4 commit: 24GB VRAM pool controls, lossless query-tile fallback fix, memory telemetry; 9 files) — baseline `2bd12569` remains an ancestor; working tree clean. This is expected v1.4 work; record its diff separately from qualification patch 0001.

### Flash Float — `/home/rocm/yue2-int8-blog-1.4/src/flash-float`

- Pinned: yiakwy-xpu-ml-framework-team/flash-float-jit-kernels @ `ce4bdb51fa4361591cbd7c6a3552cfe352c2d5e0`; GitHub commit.tree = `f9fe4dfe7e1ffd0b97892530cf1bed9388a263c7`.
- Source: codeload archive `ops/env_build/downloads/flash-float-ce4bdb51…tar.gz`, sha256 `c0521de4f92cda62d306d95f15c1acbcd4f21d12c0e63931e1e63bf808e44183` (5,412,609 B).
- Clean commit `dc516c4e1127120e8e703949787cbdf27bc7432c`; **clean tree equals GitHub commit.tree** `f9fe4dfe…` (149 blobs, after `git add -A -f` for 7 tracked PNGs ignored by .gitignore).
- Patch 0002 sha256 `c22aa71173845b5b8231e28ef5c2397a23a6e682350b3993565d9b54b9fa49f2` ✓; `git apply --check --index` PASS; applied commit `70a28e2439005d0a5b0458af8c2d2680ec90993e`; patched tree `f6edf10d4abf4972b0058db591aa140f548fa26f`; 2 files +25/−16; diff text == patch text; reverse apply check OK.
- Process note: an in-place 0002 had been applied by another agent before I committed the clean tree; I re-extracted the archive, recreated the clean commit and re-applied 0002 with `git apply --index` so clean→patched history is valid. Final content is identical.

## Evidence map (all under `/home/rocm/yue2-int8-blog-1.4/ops/env_build/`)

- `runtime_verification_wsl2.json` (sha256 2a91caa5…; `logs/runtime_verification.log`) — 8/8 PASS
- `gpu_identity_probe.json` (+ `logs/gpu_identity_probe.log`) — separate timeout-bounded identity probe
- `preflight_result.json` (+ `logs/preflight.log`) + `preflight_rocm101_wsl.py`; lead: `preflight_full.json`, `verify_runtime_v14.log`
- `source_verification.json`, `source_manifest.json`, `github_commit_identity.json` — trees/patches/commit identities
- `sglang_0001_applied_gitdiff.patch`, `sglang_0001_worktree.diff`, `sglang_0001_stat.txt`, `sglang_0001_clean_apply_check.log`; `flash_float_0002_applied_gitdiff.patch`, `flash_float_0002_apply_check.log`
- `activation_env.txt`, `version_snapshot.json`, `pip_freeze.txt`, `pip_check.txt`, `system_snapshot.txt`, `windows_host.txt`, `build_artifact_hashes.txt`, `build_ninja_audit.txt`
- Scripts: `activate_rocm101_wsl.sh`, `verify_rocm101_wsl.py`, `probe_gpu_identity.py`, `preflight_rocm101_wsl.py`, `verify_sources.py`, `setup_sources.sh`, `setup_flash_float.sh`

## Exact commands (from Windows; use `/mnt/c` paths for scripts)

```powershell
wsl.exe -d Ubuntu-24.04 -- bash -lc 'source /home/rocm/yue2-int8-blog-1.4/ops/env_build/activate_rocm101_wsl.sh && python /home/rocm/yue2-int8-blog-1.4/ops/env_build/probe_gpu_identity.py --out /home/rocm/yue2-int8-blog-1.4/ops/env_build/gpu_identity_probe.json'
wsl.exe -d Ubuntu-24.04 -- bash -lc 'source /home/rocm/yue2-int8-blog-1.4/ops/env_build/activate_rocm101_wsl.sh && timeout 900 python /home/rocm/yue2-int8-blog-1.4/ops/env_build/verify_rocm101_wsl.py --out /home/rocm/yue2-int8-blog-1.4/ops/env_build/runtime_verification_wsl2.json'
wsl.exe -d Ubuntu-24.04 -- bash -lc 'source /home/rocm/yue2-int8-blog-1.4/ops/env_build/activate_rocm101_wsl.sh && python /home/rocm/yue2-int8-blog-1.4/ops/env_build/preflight_rocm101_wsl.py --out /home/rocm/yue2-int8-blog-1.4/ops/env_build/preflight_result.json'
wsl.exe -d Ubuntu-24.04 -- bash -lc 'cd /home/rocm/yue2-int8-blog-1.4/ops/env_build && python3 verify_sources.py'   # baseline check (expects baseline HEADs; see caveat)
```

## Caveats / next blockers (not failures of this task)

- `verify_sources.py` and `source_verification.json` were captured at 00:22:39Z against the baseline (`2bd12569`). After that, vram-24gb-engineer committed v1.4 changes (`169e03cc`). `preflight_result.json` now checks baseline ancestry: sglang baseline_is_ancestor=true, commits_since_baseline=1, working tree clean. `verify_sources.py` should be run against a worktree/immutable copy if a re-check of baseline blobs is needed.
- `pip check` rc=1 only for `yue2-infer 0.1.5` metadata pin conflicts (expected; 8 lines); 0 other issues.
- Not covered here (lead's next steps): SGLang server startup, `/health`, `/v1/audio/identity`, model load, real `/v1/audio/generations`, model/asset SHA verification (assets-fetcher), v1.4 source review/fingerprint, Q3O/evaluator environments.
- WSL2 shared-memory/WDDM accounting and `amd-smi`/profiling are not tested (ROCm 10.1 WSL2 is technical preview; no /dev/kfd).
- No model server or formal generation was started by this task.
