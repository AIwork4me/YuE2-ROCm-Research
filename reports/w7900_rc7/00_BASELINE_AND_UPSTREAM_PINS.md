# RC7 M0 — Baseline Freeze & Safe Workspace

Mission: YuE2 high-performance generation on Radeon PRO W7900 (gfx1100).
This report freezes the physical identity, software pins, git provenance and
the public-evidence security gate state that every RC7 experiment builds on.

## 1. Physical GPU identity (live receipt, 2026-11-30)

| Field | Value |
|---|---|
| Device | AMD Radeon PRO W7900D (Device ID `0x744b`, rev `0x00`, Subsystem `0x0e0c`) |
| Arch | `gfx1100` (RDNA3, per rocm-smi + rocminfo + torch `gcnArchName`) |
| UUID | `GPU-14588db1c8f9ccba` |
| Compute Units | 96 |
| VRAM | 51,522,830,336 B (48 GiB), idle-used 26,759,168 B |
| PCIe | Gen4 x16 (16.0 GT/s) |
| Idle state | edge 27°C / junction 33°C / 21 W / sclk 10 MHz (deep idle) |
| Occupancy | GPU lock `/data/yue2/gpu.lock` NOT held, no other GPU processes |

## 2. Host

- CPU: 2× AMD EPYC 9334 32-Core (128 threads), 2 NUMA nodes.
- RAM: 503 GiB (243 free at freeze).
- Disks: `/` overlay 3.5T (1.8T free) — all RC7 data lives on `/data/yue2`;
  `/workspace` (NFS PVC, 25G, 97% full) is NOT used for RC7 artifacts.
- Kernel driver: amdgpu (rocm-smi + rocminfo + /dev/kfd healthy).
- Host ROCm userspace: 7.2.4 (hipcc 22.0.0git, HIP 7.2.53211) — used ONLY as
  the JIT compiler toolchain; the serving runtime is venv-local (below).

## 3. Frozen software stack (RC6.1 reference, preserved)

Built by `reference_cli.py install` into `/data/yue2/environments/generation`
(legacy alias `yue2-gfx1100`), idempotent, hash-gated:

| Component | Pin | Verified |
|---|---|---|
| torch | `2.12.0+rocm7.14.1` (AMD multi-arch index, venv-local ROCm userspace 7.14.60850) | import + bf16 matmul on GPU PASS |
| torchvision / torchaudio | `0.27.0+rocm7.14.1` / `2.11.0+rocm7.14.1` | install guard PASS |
| triton | `3.8.0+git4cff872c.rocm7.14.1` | installed |
| SGLang | upstream PR #42106 head `c67d541a40f8bf851e9fc1e925f5316638838cd6` (unmerged snapshot) | runtime manifest + import from `/data/yue2/upstream/sglang-latest` PASS |
| patches | `rc5-0001-0003-0008-rocm-import-guards.patch` only | applied (idempotent replay OK) |
| YuE2-3B | `m-a-p/YuE2-3B@1a96eca6`, `model.safetensors` sha256 `1d55c42c1a9875c34f5d736e15078449992b044e807ce2a138e6cf289a1e59e9` (7,261,441,640 B) | manifest match=true |
| YuE2-Vae-legacy | `m-a-p/YuE2-Vae-legacy@b54118f`, `model.safetensors` sha256 `b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044` (530,512,720 B) | manifest match=true |
| WildSongBench | `m-a-p/WildSongBench@e361b85a` (prompts/metrics/code) | all manifest match=true |

Download endpoint used: `hf-mirror.com` (huggingface.co unreachable from
this host for bulk downloads; all hashes re-verified against the pinned
expected values — see `/data/yue2/logs/phase3_download_manifest.json`).

## 4. Git provenance & upstream pins

Main engineering repo: `AIwork4me/YuE2-SGLang-ROCm` (fetch via gh-proxy.org,
push via github.com, gh CLI authenticated as AIwork4me).

| Item | SHA | State at freeze |
|---|---|---|
| RC5.1 (PR #19) | `57e81c2ccb664a4a5eedf9a9526d0709647ba9aa` | OPEN, CI green (cpu pass, q3o-moe-cpu-numerics pass) |
| RC6/RC6.1 (PR #20) | `54072b1ca71d0210dc40c12d8350ffbe6a613746` | OPEN, head re-verified = mission SHA; **CI cpu job FAILING** (see §5) |
| Author SGLang perf PR #5 | `3ec259fc297582d343d5791060aa64b9441e6c51` (branch `impr_amd_perf`, base `add_yue2` = `c67d541a`) | OPEN, single commit, 10 files +558/−46; cloned to `/data/yue2/upstream/sglang-perf-fork` |
| Author Flash Float JIT PR #38 | `f475f82c27c120d11f1f58e0123a5bce030246e7` (branch `add_amd_support`, base `main`) | OPEN, 11 files +1313/−40; cloned to `/data/yue2/upstream/flash-float-jit` |
| RC7 branch | `mission/rc7-w7900-yue2-high-performance-generation` from `54072b1` | worktree `/data/yue2/rc7/repo`; first commit `15fc2cd` (security redaction, §5) |

Local pre-existing state (preserved untouched): repo checked out on local
`mission/w7900-q3o-rocm-48g-full-scoring` (4 commits after rc4.1 `6f1b7f7`,
NOT pushed) with 2 dirty files — stashed as `rc7-m0-preserve-q3o-wip`
(stash@{0}) on that branch. It is NOT the RC6.1 lineage; RC7 is based on the
remote-verified RC6.1 head instead.

## 5. Public Evidence Security Gate — status and action

Reproduced locally on `54072b1`: `scripts/evidence_lyrics_detector.py`
(key-scan tier) FAILS with 192 errors, all on
`reports/developer_reference/rc6_1/04_Q3O_CORRECTED_SELECTION_MANIFEST.json`
`candidates[N].target` (control_prompt / reference_lyrics / tags_full /
style_target). This is the PR #20 CPU CI failure root cause — **NOT fixed on
the remote head** (CI still red at freeze time).

Actions taken on the RC7 branch (commit `15fc2cd`, following the
owner-approved WSB redaction precedent on main, commit `5f1e892`):

1. Every text leaf under a forbidden key in the manifest replaced by
   `text-sha256:<hex>` content hashes; numeric identity (192 candidates,
   seeds, audio hashes, expected/recomputed) preserved verbatim.
2. Idempotent script `scripts/rc7_redact_q3o_manifest.py` + no history
   rewrite, no force-push, no field renaming to bypass detection.
3. Gate re-run: `evidence_lyrics_detector.py` PASS, `public_evidence_guard.py`
   PASS, `verify_numeric_receipt_integrity.py` PASS (numeric leaves
   identical), full CPU suite `590 passed / 31 honest skips / 0 failed`.
4. No restricted text is copied into any new RC7 artifact; RC7 public reports
   use original test text, stable IDs, numbers and hashes only.

RC6.1 integration plan: the same one-commit redaction applies cleanly on
`54072b1`; the owner can cherry-pick `15fc2cd` (or its script) into PR #20 to
turn its CI green without touching history.

## 6. GPU lock domain

- RC6.1 physical BDF-keyed lock domain honored: lock file `/data/yue2/gpu.lock`
  (as reported by `scripts/gpu_lock.py status`), single physical GPU, shared
  across workspaces.
- At freeze: lock not held, no running GPU tasks. All RC7 GPU work will
  acquire this lock (single-owner lifecycle supervisor pattern preserved).

## 7. RC7 workspace layout (independent from historical workspaces)

```
/data/yue2/
  environments/generation      # RC6.1 frozen venv (torch 2.12.0+rocm7.14.1)
  models/{YuE2-3B,YuE2-Vae-legacy}
  upstream/sglang-latest       # c67d541a + import guards (serving runtime)
  upstream/sglang-perf-fork    # author PR #5 @ 3ec259f (audit + port source)
  upstream/flash-float-jit     # author PR #38 @ f475f82 (kernel source)
  rc7/repo                     # RC7 branch worktree (reports/scripts/tests)
  rc7/jit-cache                # dedicated JIT cache (separate from defaults)
  logs/                        # install + experiment logs
```

JIT caches for RC7 kernels are isolated via `TORCH_EXTENSIONS_DIR` /
`FLASH_FLOAT_*` env pointing under `/data/yue2/rc7/jit-cache` so a stale
wrong-arch binary can never be reused (M2 requirement).

## 8. Mission baseline decisions

- **Keep the RC6.1 frozen stack** (torch 2.12.0+rocm7.14.1 venv-local, SGLang
  c67d541a + guards, fixed model/VAE hashes). The host ROCm 7.2.4 hipcc
  remains the JIT compiler for author kernels; no environment downgrade, no
  host driver changes.
- Author PR #5 and PR #38 are UNMERGED snapshots: all RC7 porting is tracked
  as snapshot provenance with the exact SHAs above, never claimed as
  official upstream releases.
- Author's MIOpen VAE optimization has NO code or config in PR #5 (text claim
  only) → marked `AUTHOR_CONFIG_NOT_ESTABLISHED`; M5 will derive reproducible
  tuning from this host's MIOpen version + official docs instead.
- Author performance claims (gfx1151 numbers, 500 s→70 s e2e) are hypotheses
  to be tested on gfx1100, never to be reported as W7900 results.

## 9. Open items carried into M1

- PR #20 CI red (root-caused and fixed on the RC7 branch; PR #20 itself stays
  untouched per the no-upstream-modification rule).
- YuE2-3B `config.json` vocab width must be confirmed from the checkpoint
  before TopK workload design (M2.3).
- `FLASH_FLOAT_JIT_ROOT` in the author wrapper hardcodes
  `/home/yiakwy/workspace/Github/...` — must be overridden with the real path.
