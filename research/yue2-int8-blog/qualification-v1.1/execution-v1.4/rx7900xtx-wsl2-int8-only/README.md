# YuE2 INT8 H128 v1.4 — Windows 11 + WSL2 + RX 7900 XTX 24 GB

**Campaign:** `YUE2-INT8-1.4-RX7900XTX-WSL2-B`  
**Scope:** B only — YuE2-3B base + published H128 INT8 delta + fused HIP activation quantization + v1.4 24 GB pool controls.  
**Status (2026-12-26T20:55Z):** environment verified; generation in progress (**384/384** formal B valid); four of five metrics scored for these 384 and independently recomputed (SCORING_RESULTS_LATEST.md); Q3O still pending; not full WSB.

## 1. What is here

This directory is the v1.4 audit bundle, independent of H (W7900D / ROCm 10.1 execution-v1.3, read-only historical calibration).

| Path | Content |
|---|---|
| `PREREGISTRATION_WSL2.json`, `SCOPE.md` | frozen protocol before first formal run (sha in `design/PROTOCOL_FREEZE.json`) |
| `runtime-rocm101` (outside repo, /home/rocm/yue2-int8-blog-1.4) | isolated ROCm 10.1.0 / torch 2.14.0+rocm10.1.0 runtime |
| `src/sglang`, `src/flash-float` | pinned clean sources + patches 0001/0002/0003 (source hashes in `evidence/source_verification.json`; hashes under repo? see QUICKSTART) |
| `generation_runs_B.jsonl` | valid formal B generation rows (public-safe projection; audio kept locally) |
| `asr_repeats_B.jsonl`, `metric_results_B.jsonl`, `candidate_scores_B.csv`, `selected_192_B.csv` | scoring ledgers / projections (initially empty until scoring completes; see `STATUS.json`) |
| `VRAM_24GB.md`, `ACCELERATION_AUDIT.md`, `NUMERICS.md`, `RUNTIME_FINGERPRINT.json` | verified capacity, acceleration and numeric evidence |
| `EVIDENCE_INDEX.md` | index of every claim → artifact → hash |
| `FINAL_REPORT_ZH.md`, `TECHNICAL_BRIEF_EN.md` | final report / 1-page brief |
| `BLOG_ZH.md`, `BLOG_EN.md`, `BLOG_CLAIMS.md`, `AUTHOR_REVIEW.md` | bilingual review drafts, claim ledger, questions for YuE2 authors |
| `figures/`, `listening/` | figures + local listening package (public page uses permitted material only) |
| `design/` | frozen capacity policy, protocol freeze, evaluator plan, adaptation and VRAM design |
| `evidence/` | environment, probes, ISA, performance, scoring evidence |
| `patches/` | source patch chain 0001/0002/0003 + evaluator patch copies |

Everything private (raw lyrics, WAV/FLAC audio, ASR transcripts, hidden audio paths) stays under `/home/rocm/yue2-int8-blog-1.4/state-v14` outside Git. Public rows carry hashes/counts only.

## 2. Measured machine (identity gate)

- Windows 11 Pro 26300 + WSL2 Ubuntu-24.04 (kernel 6.18.58.1-microsoft-standard-WSL2, WSL 3.0.5.0), 24 logical CPU, 32 GiB host RAM, 23.47 GiB WSL RAM, 16 GiB swap, memlock hard 64 MiB.
- **AMD Radeon RX 7900 XTX**, gfx1100, **25,728,102,400 B (23.96 GiB)**, 48 CU, Windows display driver 32.0.32029.2010 (2026-11-18); only `/dev/dxg`, no `/dev/kfd`, no sysfs GPU DRM/rocm-smi.
- ROCm 10.1.0 / HIP 7.16.26385 / PyTorch `2.14.0+rocm10.1.0` / Triton `3.8.0+git669b31ac.rocm10.1.0` / Transformers 5.17.0 / NumPy 2.5.3. No ROCm 7.2.4 library mapped.
- Hard identity gate rejects W7900/W7900D and gfx1100-only; GPU name + VRAM + WSL checks are enforced in `scripts/preflight_rocm101.py` and `env_v14.sh`.

## 3. From Windows PowerShell — quickest path

```powershell
# 1) open a shell in the prepared WSL distro
wsl.exe -d Ubuntu-24.04

# (inside WSL; these commands can also be wrapped as: wsl.exe -d Ubuntu-24.04 -- bash -lc '...')
ROOT=/home/rocm/yue2-int8-blog-1.4
D=$ROOT/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only
cd "$D"

# 2) activate the isolated ROCm 10.1 runtime and the frozen v1.4 env
source "$ROOT/runtime-rocm101/activate_rocm101.sh"
source "$D/env_v14.sh"

# 3) fail-closed preflight (GPU identity, WSL, weights, source, capacity gate)
python3 scripts/preflight_rocm101.py --require-idle

# 4) one small real generation (P0, non-formal; ~3 min total incl. server load+warmup)
python3 scripts/probe_p0.py --tag local_demo --requests 1 --port 30085

# 5) status / heartbeat (works from any shell, no GPU call)
python3 -c 'import json; print(json.load(open("STATUS.json")))'
```

The P0 probe writes `state-v14/probes/local_demo/requests/r0/audio.wav` (48 kHz stereo FLOAT); play with any player that reads WSL paths or copy it to Windows. A production batch is serialised by the detached supervisor:

```bash
# start or idempotently resume the generation supervisor (one GPU task at a time)
bash /home/rocm/yue2-int8-blog-1.4/ops/start_supervisor_v14.sh
# temporary pause between batches (the supervisor finishes its current batch and pauses)
touch /home/rocm/yue2-int8-blog-1.4/state-v14/SUPERVISOR_PAUSE
rm -f  /home/rocm/yue2-int8-blog-1.4/state-v14/SUPERVISOR_PAUSE
# one-line progress
cat "$D/LIVE_PROGRESS.md"
```

For a single formal prompt pair (e.g. the pre-registered P2 slots):

```bash
printf '%s\n' '["B_p187_c0","B_p187_c1"]' > /tmp/v14_slots.json
bash /home/rocm/yue2-int8-blog-1.4/ops/run_formal_batch_v14.sh manual_b187 /tmp/v14_slots.json 2
```

## 4. What is actually measured (do not overclaim)

- 24 GB capacity fix: `patches/0003-v14-24gb-memory-controls.patch`; `SGLANG_YUE2_CAPACITY_24GB=1`, max 1 velocity shape, global idle AR session limit 1. `VRAM_24GB.md` records P0 steady/shape-switch and the first formal pair.
- Formal pair B_p187_c0/c1 both succeeded EOS/EOS (279.92 s / 309.56 s audio). B_p187_c1 reached **25,790 MiB torch max reserved** and **5.885 GiB Windows shared memory**; this is **WDDM shared-memory spill**, not pure 24 GB residency. Report it as such.
- `NUMERICS.md`: fresh activation numerics — dequant relative L2 max **0.00151846 > 1e-4 → NUMERICS gate FAIL**; same-quant-input GEMV is bit-exact 1.0 on 165/165 modules. No “lossless INT8” claim.
- `ACCELERATION_AUDIT.md`: 165 modules, 165 weights+165 scales, 16 × `v_dot4_i32_i8`, native flash attention with non-null seqused_k (0.004307 max diff, tail poison 0.0), fast NAR path, VAE identity. Pending: direct AR replay-hook counts, fresh VAE tolerance, and the rest of scoring.
- No same-machine BF16 baseline, no cross-platform speed/noninferiority claim; H numbers are calibration only.

## 5. Scoring (when evaluator env is ready)

See `design/EVALUATOR_PLAN.md`. Four metrics via the frozen WildSongBench 2026.09.09.2 evaluator (rebuilt with audited patches; release.json sha recorded), using `WSB_ROCM_TORCH_OVERRIDE=1` and the frozen evaluator transformers ROCm ASR backend for all repeats. Q3O is a separate 24 GB capacity question and is **not** yet frozen/claimed; do not truncate or substitute. Incremental command:

```bash
source "$ROOT/runtime-rocm101/activate_rocm101.sh"; source "$D/env_v14.sh"
export WSB_ROCM_TORCH_OVERRIDE=1 YUE2_ASR_BACKEND=transformers-rocm-fallback
export PATH="$WSB_EVAL_ROOT/bin:$PATH"
python3 "$D/scripts/score_and_collect.py" --state-root "$YUE2_QUAL_STATE/wsb" \
  --scores-root "$YUE2_QUAL_STATE/wsb/scores" --eval-root "$WSB_EVAL_ROOT" \
  --mode-file "$YUE2_QUAL_STATE/campaign_mode.json" --arms B --mode shard \
  --metrics per,songbench,mulan,allmusiccaps
```

## 6. Status, resume, independent CPU acceptance

- `STATUS.json`, `LIVE_PROGRESS.md`, `SCOREBOARD.md`, `RECOVERY_LOG.md` are updated ≤10 s by the supervisor.
- Resume: `bash /home/rocm/yue2-int8-blog-1.4/ops/start_supervisor_v14.sh` (idempotent single-instance).
- CPU-only acceptance (no GPU): `python3 scripts/validate_v14_cpu.py` (once scoring tables exist; see `EVIDENCE_INDEX.md` for the exact final command).
- Independent recomputation: `python3 analysis/recompute_public_B.py --root "$D"` (v1.4-adapted; see EVIDENCE_INDEX).

## 7. Licensing and publication status

- YuE2 weights: CC BY-NC 4.0 (per model card); code/licences of SGLang, Flash Float, WildSongBench and evaluator assets retain their own terms. Cite them separately. The local listening package uses separately generated original prompts and is excluded from WSB; no restricted dataset lyrics, transcripts or raw audio are published.
- This is a **draft for YuE2 authors / AMD review**, not a published blog, not an upstream PR, not an AMD endorsement. Branch: `validation/yue2-int8-blog-rx7900xtx-wsl2` (local worktree; remote verification is explicitly NOT_EXECUTED unless a later receipt says otherwise).
