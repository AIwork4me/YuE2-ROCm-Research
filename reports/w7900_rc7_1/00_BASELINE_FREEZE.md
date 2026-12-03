# RC7.1 M0 — Baseline Freeze & Execution Safety

Mission: Performance Reproducibility, Complete-Song & Quality Closure on
Radeon PRO W7900D 48GB (gfx1100). This report freezes the exact physical,
software and git identity every RC7.1 experiment builds on. All checks below
were re-verified live on this host at freeze time (2026-11-30T11:00Z), not
copied from RC7 reports.

## 1. Physical GPU identity (live receipt, re-verified)

| Field | Value (RC7.1 re-verification) | RC7 value | Match |
|---|---|---|---|
| Device | AMD Radeon PRO W7900D, Device ID `0x744b`, rev `0x00`, Subsystem `0x0e0c` | same | YES |
| Arch | `gfx1100` (rocm-smi + rocminfo + torch gcnArchName) | gfx1100 | YES |
| UUID | `GPU-14588db1c8f9ccba` | same | YES |
| PCI BDF | `0000:03:00.0` (renderD128) | same | YES |
| VRAM | 51,522,830,336 B (47.98 GiB), idle-used ~26.8 MB | same | YES |
| Occupancy | GPU lock not held, no other GPU processes | same | YES |

Receipts: `scripts/gpu_identity.py verify` PASS (arch gfx1100, BDF
0000:03:00.0); lock domain `/var/lock/yue2-gpu/gpu-0000:03:00.0.lock`
(BDF-keyed physical domain shared across workspaces, RC6.1 discipline),
`held: false` at freeze.

## 2. Host

- CPU: 2x AMD EPYC 9334 32-Core (128 threads), 2 NUMA nodes.
- RAM: 503 GiB total.
- Disks: `/` overlay 3.5T (1.8T free) — all RC7.1 artifacts live under
  `/data/yue2`; `/workspace` (NFS PVC 25G, 97% full) is NOT used for RC7.1
  artifacts (constraint preserved from RC7).
- Host ROCm userspace: 7.2.4 (HIP 7.2.53211) — JIT compiler toolchain only;
  the serving runtime is venv-local ROCm 7.14.1 (below).
- Network: github.com reachable (git push path verified via `git ls-remote`
  and `gh` auth); huggingface.co 200/307; hf-mirror.com 200 (historical bulk
  download endpoint, used for evaluator weights).

## 3. Frozen generation stack (RC7 runtime, physically re-verified)

Venv `/data/yue2/environments/generation-rc7` (python 3.12.11):

| Component | Pin | Verified now |
|---|---|---|
| torch | `2.12.0+rocm7.14.1` (venv-local ROCm userspace 7.14.60850) | import OK |
| torchvision / torchaudio | `0.27.0+rocm7.14.1` / `2.11.0+rocm7.14.1` | installed |
| triton | `3.8.0+git4cff872c.rocm7.14.1` | installed |
| transformers | `5.17.0` | installed |
| sglang | editable `0.0.0` -> `/data/yue2/upstream/sglang-rc7/python` | import OK |

Runtime tree `/data/yue2/upstream/sglang-rc7`:

- Base: SGLang YuE2 PR #42106 head `c67d541a40f8bf851e9fc1e925f5316638838cd6`
- RC7 commits (5, all reachable, full SHAs):
  1. `8fcd58a0a31a6882705035d2fd4dbeeea82dbfd1` RC6.1 ROCm import guards
  2. `4a7d1cfa6c33db6dbbb5197e27a12d4464a68efd` author PR #5 cherry-pick ("optimize amd performance", author attribution preserved)
  3. `6110fa33910acd3fb5799af487b9ae543f4156b1` TopK span>255 correctness guard
  4. `17b68802b865abe2e5c3dbbd22f0db870c6143ad` SDPA slice switch + telemetry fixes
  5. `d1fea72cc2563688b6f5e907a7ad0725db4982ca` ATen varlen flash as HIP default
- HEAD: `d1fea72cc2563688b6f5e907a7ad0725db4982ca`, tree hash
  `84155037d042aa090711fd82063c2f75a2da7a72` (with one dirty file, below)
- **Uncommitted modification (must be captured by M1 patch series)**:
  `python/sglang/srt/models/yue2/fa3.py` — FA3 shared-wrapper capability gate
  `major in (9)` -> `major in (9, 10)` (SM100 Blackwell). CUDA-only code path;
  on gfx1100 `get_device_capability()` reports major 11, so this change has
  ZERO effect on ROCm runtime behavior, but it changes the tree hash. RC7
  report section I item 8 documents this as the "FA3 SM10 gate" fix. It is
  the only dirty file in the tree.
- Diff stat vs base: 17 files, +868/-91.

JIT artifacts (RC7, preserved under `/data/yue2/rc7/jit-cache`):
- `torch-ext/yue2_gemv_amdgpu/yue2_gemv_amdgpu.so` — code object
  `hipv4-amdgcn-amd-amdhsa--gfx1100` (roc-obj-ls re-verified now) PLUS
  host-x86_64 fatbin section. Native gfx1100, no arch impersonation.
- `tvm-ffi/topk_indexer_radix_tvmffi.so` (TopK path, negative-result kernel,
  not used by the production config).

## 4. Model & dataset pins (byte re-verified now)

| Asset | Expected sha256 | Re-computed now | Size | Verdict |
|---|---|---|---|---|
| YuE2-3B `model.safetensors` | `1d55c42c1a9875c34f5d736e15078449992b044e807ce2a138e6cf289a1e59e9` | identical | 7,261,441,640 B | MATCH |
| YuE2-Vae-legacy `model.safetensors` | `b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044` | identical | 530,512,720 B | MATCH |

WildSongBench `/data/yue2/benchmark/WildSongBench` (`sha256sum -c`):
13/14 OK. Only `README.md` FAILED — the HuggingFace-rendered dataset card
drifted from the frozen hash; it is not part of the generation/scoring
protocol (prompts.jsonl, code, evaluation bundle all MATCH, notably
`prompts.jsonl` = `1b554a824eba8e02eabe02299e48ed2215764931b8f05535cf8c6d250ddf8326`
and `evaluation/wsb_metrics.tar.gz` MATCH). Recorded as cosmetic drift; no
action beyond this disclosure (the frozen bundle content itself is used, and
its internal release.json is verified below).

Official evaluator bundle
`/data/yue2/benchmark/WildSongBench/evaluation/wsb_metrics`:
104/104 code files re-hashed now == `release.json` pins (bundle version
`2026.09.09.2`). **Evaluator model weights are NOT downloaded** (hub blob
dirs contain metadata only) — M5 must fetch and hash-verify all pinned
public weights (Qwen3-ASR-1.7B, Qwen3-Omni-30B-A3B-Instruct, MuQ-MuLan,
MuQ-large-msd-iter, allmusiccaps_te_trained_sigreg, clap_omarrq,
all-mpnet-base-v2, xlm-roberta-base).

## 5. Git provenance (re-queried from remotes at freeze)

Main repo `AIwork4me/YuE2-SGLang-ROCm` (fetch gh-proxy.org, push github.com,
gh authenticated):

| Item | SHA | Live state (gh pr view) |
|---|---|---|
| RC7 (PR #21) head | `14c73242d84925d32ab592d4b0ac6afac2e638cc` | OPEN, DRAFT, MERGEABLE, headRefOid == this SHA (verified) |
| origin/main | `ba99c4d046304f8dca2ca13c28eac507429bab52` | — |
| RC6.1 (PR #20) | `54072b1ca71d0210dc40c12d8350ffbe6a613746` | ancestor of RC7 head |
| **RC7.1 start (this mission)** | branch `mission/rc7-1-performance-quality-closure` from `14c73242` | worktree `/data/yue2/rc71/repo` (clean) |

Author upstreams (fetched now, update check):
- `sglang-perf-fork` (author PR #5): still `3ec259fc297582d343d5791060aa64b9441e6c51`
  — no new commits on `impr_amd_perf` (only an irrelevant bot branch
  `bot/update-est-time-20261130` appeared). No update to fold in.
- `flash-float-jit` (PR #38): still `f475f82c27c120d11f1f58e0123a5bce030246e7`.
- SGLang upstream PR #42106: c67d541a (frozen; per RC7 audit unmerged).

## 6. RC7 physical results carried as REFERENCE ONLY (to be re-proven in M3)

- 40s fixed-budget warm P50 54.21s (B3: MIOpen FAST + GEMV JIT), A0 67.0s.
- Cold first request 60.76s (B3) vs 145.52s (A0).
- Full-song VAE 130.3s audio: 213.3s -> 3.69s (MIOPEN_FIND_MODE=2).
- AR per-token 23.3ms -> 18.95ms; GEMV lm_head bandwidth 731 GB/s.
- Negative results preserved: TopK wrapper 0.59-0.74x (torch.topk kept);
  sliced SDPA not selected; GEMV changes sampling trajectories for some
  seeds (ABC token count 1989 vs 1115) — quality impact NOT yet measured
  (RC7 five-metric NOT_RUN) — this is precisely RC7.1's M5-M9 job.
- RC7 Mode C did NOT prove natural-EOS complete-song: semantic budget 1250
  was hit (cap), audio 50.0s. RC7.1 M3 must close this with shorter lyrics
  and true EOS verification.

## 7. Historical-data contamination risks identified at freeze (P0.1 guards)

This host carries historical artifacts that MUST NOT be reused as RC7.1
results (documented so the M7 campaign and M13 audit can prove non-reuse):

- `/workspace/armA_state_20261116T1145Z.tar.gz` — RC5-era armA campaign state
  (384-candidate song bundles). Sealed; not extracted.
- `/workspace/armB_full_20261119T015756Z/` — 384 historical WAVs
  (wsb_XXX_rY_sZZZZZ.wav naming, RC5-era seeds 831001+idx family).
- `/data/yue2/rc7/e2e_40s*`, `e2e_modeC`, `baseline_song` — RC7 benchmark
  outputs (12 requests + Mode C); kept as RC7 evidence, not RC7.1 input.

The RC7.1 full campaign (M7) uses a NEW run id, NEW output root
(`/data/yue2/rc71/runs/<run_id>`), must prove the directory is empty before
start, and the M13 mutation audit explicitly tests rejection of these
historical audio hashes.

## 8. Evaluator environment status at freeze (M5 admission targets)

- PER (vLLM ROCm Qwen3-ASR): venv ABSENT on this host. Historical recipe
  (RC6.1 receipts): vLLM 0.19.1 native Qwen3ASRForConditionalGeneration,
  torch 2.10.0+rocm7.12.0, RocmPlatform, bf16, seed 0, gpu_mem 0.85,
  max_new_tokens 4096. To rebuild in M5.1 (fail-closed, no substitute model).
- SongBench / MuLan / AllMusicCaps: frozen wsb_metrics bundle present and
  byte-verified; `prepare --install` venvs and model downloads NOT yet done
  on this host. Bundle supports `rocm_torch_override` (RC6.1 precedent).
- Q3O: historical RC6.1 success (192/192) used a hybrid GPU/CPU placement
  (thinker-only BF16, ~34 layers GPU + ~14 CPU, VRAM peak ~42.41 GiB) with
  deterministic MoE routing. The `mission/w7900-q3o-rocm-48g-full-scoring`
  branch in `/workspace` (4 commits after rc4.1, unpushed, preserved
  untouched) carries ROCm-native Q3O engine tooling (q3o_rocm_engine.py,
  q3o_rocm_runner.py, deterministic MoE routing RCA-D1) — available as a
  starting point for M5.5, to be re-validated from scratch. Qwen3-Omni
  weights must be downloaded (~60GB) and hash-verified.
- Strict separation: historical receipts (any metric) are NEVER reused as
  RC7.1 scores even for byte-identical audio (P0.2); all five metrics will
  be re-run on this round's fresh candidates.

## 9. Safety decisions

- RC7.1 runs in an independent worktree `/data/yue2/rc71/repo` + experiment
  root `/data/yue2/rc71/` — no historical working directory is overwritten.
- The local `/workspace` checkout (q3o mission branch) is left untouched.
- Single-owner GPU lifecycle (lock + supervisor + verified stop) is reused
  from RC6.1/RC7 (`scripts/gpu_lifecycle.py`, `run_with_server.sh`).
- The uncommitted `fa3.py` modification is frozen as-is for experiments
  (zero ROCm behavior change) and will be captured as a numbered patch in
  M1 (patch series + tree hash recorded exactly as physically present).

## 10. Open items carried forward

- M1: publish the 6-patch runtime series (5 commits + fa3.py dirty diff) +
  installer profile `performance-rc7` + fresh-clone rebuild.
- M2: harden `rc7_perf_benchmark.py` (D01-D10) with negative tests.
- M3: Mode C natural-EOS complete-song test set (20 original prompts,
  zh/en x 2 seeds), Mode F re-verification.
- M5: evaluator downloads (~70GB) and admission smokes — longest lead-time
  item, started first.
