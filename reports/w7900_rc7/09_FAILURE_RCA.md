# RC7 M8 — Failure & Root Cause Ledger

Every failure below followed Reproduce → Isolate → Root Cause → Minimal Fix →
Regression → GPU re-test. All fixes are committed with failing-case tests or
with re-run evidence.

## RCA-1 TopK wrapper silently returns wrong top-k for spans > 255
- **Before**: `fast_topk_amdgpu.topk` maps `x → clamp(x − hi + 255, 0, 255)`;
  every value below hi−255 collapses into radix bucket 0 where the 3 residual
  rounds cannot separate values. Reproducer: `randn×500`, k=64, V=4096 returns
  e.g. 1380.0686 where the true 64th value is 1384.9561 (values wrong, set
  wrong, no error raised).
- **Root cause**: shift-only normalization domain vs kernel key domain.
- **Fix**: span guard (min+max per row; non-finite or >255-span rows take the
  torch.topk reference path). `SGLANG_YUE2_AMD_TOPK_GUARD=trust` opts out for
  callers with proven spans. Red test: `test_negative_and_wide_dynamic_range`
  (fails before, passes after; 15/15 suite green).
- **Relation to upstream**: raw kernel also misorders when the boundary bucket
  is 255 with raw v>255 (standalone use); documented for the PR #38 handoff.

## RCA-2 VAE decode takes 213 s for a 130 s song (cold ~91.5 s per shape)
- **Before**: A0 first-song run: Yue2VAEDecodeStage 213.31 s.
- **Isolation**: torch profiler on the first 1040-frame tile: 96
  hipEventSynchronize (83.8 s host), 89.7 s device — dominated by MIOpen's
  **DYNAMIC_HYBRID(5) per-process solver evaluation storm** (ConvDirectNaive
  alone 436 ms per evaluation; the naive solver cannot be skipped; the user
  find-db does not prevent re-timing; each distinct tile shape re-searches).
  Actual conv execution is only 8.4 s/tile in default mode.
- **Fix**: `MIOPEN_FIND_MODE=2` (self-identifies FAST). Cold 91.5→2.0 s; warm
  8.4→0.47 s; full song 213.3→3.69 s (57.8×). PCM diff vs default 1.58 LSB16
  (solver FP32 noise). 20-decode stability flat VRAM.
- **AUTHOR_CONFIG_NOT_ESTABLISHED resolved independently**: the author's PR #5
  text claims "improved MIOpen configuration" with no code/env; the verified
  config above is derived from this host's MIOpen 7.14 (venv) behavior.

## RCA-3 venv `cp -a` copy silently activates the ORIGINAL venv
- **Before**: every B-arm server run imported sglang from sglang-latest
  (reference tree) — B2/B3's GEMV/attention changes never executed, while B1's
  MIOpen env var (tree-independent) DID work, masking the issue.
- **Root cause**: copied venv keeps absolute shebangs AND the activate script
  of the original (`VIRTUAL_ENV=/data/yue2/environments/generation`), so
  `source .../generation-rc7/bin/activate` activates the reference venv. Also
  bit pip earlier: `pip install` in the copy wrote into the reference venv.
- **Fix**: rewritten shebangs + activate paths in `generation-rc7`; serve
  script now logs `sglang.__file__` (origin marker) at every boot — the
  receipts prove the correct tree per arm from then on.
- **Lesson**: a venv is not safely copyable without rewriting both
  `bin/*` shebangs and `bin/activate` path lines.

## RCA-4 server-side GEMV JIT build fails: `thrust/complex.h` not found, then
`-lamdhip64` link failure
- **Root cause**: venv-local ROCm SDK ships clang + runtime but not thrust
  headers; torch cpp_extension's link line uses `-L<venv>/lib` where no
  `libamdhip64.so` exists (only versioned `.so.7` inside `_rocm_sdk_core`).
  Local interactive builds worked only because the login shell exported
  `LD_LIBRARY_PATH=/opt/rocm/lib` (a difference the server env does not have).
- **Fix**: arm env adds `CPATH=/opt/rocm/include` (header-only thrust) and the
  venv lib dir got a `libamdhip64.so` symlink to the versioned one. Server
  boots then compiled/loaded the GEMV extension from the shared cache.

## RCA-5 benchmark curl hits the environment egress proxy
- **Before**: matrix v1 requests returned in 0.03 s with "Access Denied ...
  squid/6.14" pages.
- **Root cause**: the inner `bash -c` string lost the quoting around
  `-H "Content-Type: application/json"`, so curl treated `application/json`
  as a second URL (routed through the squid egress proxy, denied).
- **Fix**: proper quoting + REQ_START/REQ_END time markers. Matrix re-ran
  clean (12/12, 0 crashes).

## RCA-6 PR #5 forces masked-SDPA decode on ALL HIP GPUs (gfx1151 assumption)
- **Before**: sglang-rc7 initially ran the author's sliced-eager-SDPA path on
  gfx1100 — equal-to-slower vs the RC6.1-validated ATen varlen flash + HIP
  graph path (19.8–22.5 vs 21.1 ms/step measured at real prefix lengths).
- **Root cause**: the PR comment "gfx1151: variable-length flash/cuDNN paths
  are not validated" was generalized to every HIP device, disabling the
  already-validated W7900 flash path.
- **Fix**: RC7 keeps flash as the HIP default with
  `SGLANG_YUE2_ATTN_BACKEND=sdpa` for ablation. The sliced path remains
  available and fully correctness-tested (RCA in 03_AR_ATTENTION_RESULTS.json).

## RCA-7 telemetry mislabels dispatch (mission-predicted, confirmed)
- `song.py` labelled every looped run `cuda_graph` even when eager;
  `sampling.py` labelled every fast sampler `deepselect` even when the
  AMDGPU radix topk was in use. Both fixed; receipts now name the real
  backend (see 01_UPSTREAM_OPTIMIZATION_AUDIT.md §4.8).

## RCA-8 historical FA3 capability gate excludes SM 10.x
- `fa3.py` `return major in (9)` — Blackwell GPUs would silently lose the FA3
  shared wrapper. Minimal fix `major in (9, 10)` + dispatch unit tests
  (CPU-safe). **No impact on W7900 results** (HIP returns False before the
  gate). CUDA physical validation: NOT_RUN (no NVIDIA GPU here); dispatch
  tests PASS.

## Non-issues closed with evidence
- **VAE "memory leak" (author claim)**: reserved 4.59→14.46 GiB then FLAT
  across 20 decodes = torch caching allocator peak reuse, not a leak.
- **TopK wrapper shared buffers**: returned tensors are views into per-shape
  process buffers; second same-shape call overwrites (pinned by test;
  request-serial serving is safe; documented for upstream).
- **A0 cold VAE 91.5 s vs warm 8.4 s**: planning, not execution (RCA-2).
