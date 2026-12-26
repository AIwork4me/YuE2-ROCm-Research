# SCOPE — execution-v1.4 / rx7900xtx-wsl2-int8-only

**Status: FROZEN before the first formal run (2026-12-25T00:38:22Z).**
**Campaign ID:** `YUE2-INT8-1.4-RX7900XTX-WSL2-B`
**Campaign path:** `research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only` (D)

## Platform and hardware (differences from H)

| Item | H (execution-v1.3, read-only) | v1.4 (this campaign) |
|---|---|---|
| GPU | AMD Radeon PRO W7900D, gfx1100, 48 GB | **AMD Radeon RX 7900 XTX, gfx1100, 24 GB** |
| Host | Ubuntu 24.04, kernel 6.8.0-79, bare Linux | **Windows 11 Pro 10.0.26300 + WSL2 Ubuntu 24.04.3, kernel 6.18.58.1-microsoft-standard-WSL2, WSL 3.0.5.0** |
| GPU access | /dev/kfd, amdgpu, rocm-smi, /sys/class/drm | **/dev/dxg + DXCore only; no /dev/kfd, no /sys/class/drm, no rocm-smi** |
| Host driver | platform amdgpu 7.1.3 | Windows display driver 32.0.32029.2010 (2026-11-18) |
| CPU / RAM | 128 threads, 540 GB host RAM | 24 logical (i7-13700K), 31.77 GiB host RAM, **23.47 GiB WSL RAM**, 16 GiB swap |
| Lockable memory | not limiting | **soft 10 MiB, hard 64 MiB** (ulimit -l/-Hl) |
| Memory model | HBM residency | **WDDM shared memory**; dedicated vs shared counters reported separately; never claim pure 24 GB residency |
| Validated runtime | ROCm 10.1.0 isolated | same pins (ROCm 10.1.0 / HIP 7.16.26385 / torch 2.14.0+rocm10.1.0 / Triton 3.8.0+git669b31ac / Transformers 5.17.0) in a new isolated runtime tree |

Exact host probe facts and hashes are in `PREREGISTRATION_WSL2.json` and `design/SOURCE_PROTOCOL_HASHES.json`.
The GPU identity gate requires the **name `AMD Radeon RX 7900 XTX`**, gfx1100, gpu_count=1 and VRAM in the 24 GB band
(24,000,000,000–26,000,000,000 bytes); `gfx1100` alone is not an identity gate. `W7900`/`W7900D` names are forbidden.
VRAM bytes must be confirmed by the task-1 hardware probe before freeze.

## Single arm — B only

- **B** = YuE2-3B base (`8f24312f…`) + published INT8 H128 delta (`039ec60a…`, 165 quantized modules) + AMD HIP fused H128 activation quantization (`quantize_act_h128`, `gemv_int8_block_kernel`, gfx1100 `v_dot4_i32_i8`) + only companion optimizations verified on this machine.
- **New A (BF16) jobs: 0. New R (non-fused) jobs: 0. Mechanism (93-slot) jobs: 0.**
- No same-machine BF16 baseline; no cross-platform speed or non-inferiority claims; historical H/W7900D data is calibration only.
- B may run BF16/FP32 modules, component reference arithmetic on the same B inputs, capacity probes and audit probes as specified in the mission.

## Frozen protocol (inherits Q; unchanged)

- 192 prompts (94 zh, 98 en) x 2 candidates = **384 unique B slots** from `protocol/wsb_slots_B_384.csv` (sha256 `aa360305…`), 210 unique seeds: c0 = `831001+i`, c1 = `831019+i`; never deduplicate by seed.
- cot=full, CFG=1.0, ODE32 midpoint, context 24576, ABC ≤ 4096, semantic ≤ 9000, seeds reset per phase (abc/semantic/nar).
- legacy VAE V1 FP32, core 1024, halo 16, MIOPEN_FIND_MODE=FAST, benchmark=0; 48 kHz stereo; FLOAT source -> protocol clamp -> PCM24 FLAC (no PCM16 intermediate).
- B env fixed: `SGLANG_YUE2_INT8=1`, `SCOPE=all`, `LM_HEAD=0`, `KEEP_BF16='*.v,17.down,9.down,16.down'`, `FUSED_QUANT=1`, `JIT_GEMV=1`, `FAST_SAMPLER=1`, `STEP_GRAPH=1`, `EAGER_DECODE=auto`, `FAST_NAR=1`, `SESSION=1`, `NAR_QUERY_CHUNK=auto`, **`SGLANG_YUE2_VELOCITY_GRAPH=1`**.
- Sampling: ABC temp 0.7/top_p 0.9/top_k 30/rp 1.005/window 100/min 32; semantic temp 1.0/top_p 0.95/top_k 100/rp 1.2/window 50/min 200.
- No budget reduction, no seed or prompt change, no truncation, no quality-based deletion. Early EOS retained.
- BS=1, concurrency=1; initial supervisor scheduling batch = 2; warmups excluded from the 384 denominator but recorded.

## Evaluation (frozen WildSongBench 2026.09.09.2)

- Five metrics for all 384 candidates = **1,920 values**: PER, SongBench, MuQ-MuLan, AllMusicCaps, Q3O.
- ASR: Qwen3-ASR-1.7B, **4 real independent repeats per candidate = 1,536 repeats**. Native ROCm vLLM 0.19.1 preferred; if only the frozen evaluator's Transformers ROCm backend is available it is disclosed as `transformers-rocm-fallback` and never mixed with another backend.
- Q3O: Qwen3-Omni-30B-A3B-Instruct, full-length audio only; placement mode and reserve must be re-frozen on 24 GB after capacity probes. H's 34/14 hybrid placement and 44.21 GiB peak are **not inherited**.
- Selection: per candidate min `(PER, edits, |hyp-ref|, repeat_index)`; per prompt min `(PER, edits, |hyp-ref|, candidate_index)`; winner carries all five metrics -> **192 selected, 960 selected values**.
- PER micro = `100 × Σedits / Σreference_phonemes`; other four arithmetic mean; missing = PENDING, never 0.
- Bootstrap (descriptive only): prompt unit, language-stratified paired, 20,000 resamples, seed 74074, two-sided 95%.

## 24 GB capacity scope

- One physical GPU: one shared `YUE2_GPU_LOCK` flock spans generation, PER, other four metrics and Q3O. One GPU task at a time; the previous worker must exit and VRAM must fall back before the next owner.
- Two capacity experiments first: (1) full-song generation VRAM at each phase and 8-request cache growth (NAR VelocityGraphPool, AR GraphSessionPool, single-song peak); (2) full-length Q3O placement under 24 GB.
- Every capacity decision is an evidence-backed policy, not a silent fallback; changing the arithmetic path creates a new version and the affected claims are limited.
- 24 GB deployment receipts (`yue2-qual-24gb-receipt/1`) are recorded for each scoring/generation run: torch allocated/reserved peak, mem_get_info, Windows GPU dedicated/shared counters, placement mode/reserve, run_id/fingerprint/audio/metric identity.
- WSL2 caveats: no rocprof/KFD/sysfs reliance; GPU queries run in a timeout child; amd-smi event disabled; WDDM shared-memory migrations must be reported, not written as pure 24 GB VRAM.

## Isolation and exclusions

- All H (execution-v1.3) and v1.2 generation/ASR/metric/timing rows are **excluded from all v1.4 denominators**; H is calibration/reference only (H had 76 generation rows, 304 ASR repeats, 380 metric values, 37 pairs; none are v1.4 results).
- All probes/warmups/audits use separate ledgers and are excluded from the 384; a probe cannot be counted as formal unless pre-registered as formal in the frozen protocol.
- New campaign state root, ledgers, caches, server output, scoring roots and publishing queue; no old state is resumed.
- No A/R/mechanism jobs; no old scores merged; no cross-platform rows; no use of /opt/rocm 7.2.4 for generation or evaluation.

## Pre-registered probe order

1. P0 developer demo on the pinned `upstream_song.json` (sha `6b590f…`), author shape, first request + ≥3 steady-state, independent audit, excluded from WSB.
2. P1 migration probes: p059 c0/c1, p183 c0/c1, English, p164, B_p086_c1 (~344.32 s), B_p118_c0 (~339.92 s), B_p035_c1; compare seeds/hashes/duration/stages; byte equality not required.
3. P2 one prompt, two B candidates -> 8 ASR repeats, 10 metric values, 1 selection, independently recomputable receipt.
4. P3 full 384 B slots in roster order (12 blocks).
5. P4 stability: cold start, short↔long switching, ≥8 consecutive requests, restart policy; P5/P6 capacity-only signals (not scored).

## Deliverables (to be produced; this scaffold does not claim them)

`README.md`, `QUICKSTART_WSL2.md`, env locks and source patches; `VRAM_24GB.md`, `ACCELERATION_AUDIT.md`, `NUMERICS.md`, `RUNTIME_FINGERPRINT.json`; `generation_runs_B.jsonl`, `asr_repeats_B.jsonl`, `metric_results_B.jsonl`, `candidate_scores_B.csv`, `selected_192_B.csv`; `FINAL_REPORT_ZH.md`, `TECHNICAL_BRIEF_EN.md`, `EVIDENCE_INDEX.md`; `BLOG_ZH.md`, `BLOG_EN.md`, `BLOG_CLAIMS.md`, `AUTHOR_REVIEW.md`; `figures/`, `listening/`.

## Claim boundaries

- Measured-only statements. No same-machine BF16->INT8 speedup, no audio-quality non-inferiority, no lossless claim, no native-vLLM claim unless separately verified, no pure-VRAM-residency claim, no real-time streaming claim, no upstream-support claim.
- Historical H numerical results (e.g. dequant relative L2 0.002320 > 1e-4, forced replay top-1 0.9489 < 0.99) are not inherited as PASS or FAIL; re-verify on this machine with the same thresholds not relaxed.

## Draft / open decisions for lead

See `design/ADAPTATION_PLAN.md` §6 (unresolved) and `design/CAPACITY_POLICY_24GB.json` (template, to be filled after probes).
This SCOPE is frozen; its sha256 is recorded in design/PROTOCOL_FREEZE.json.
