# MISSION YuE2 INT8 1.5 — AMD Joint Blog Final Qualification

> Campaign: `YUE2-INT8-1.5-RX7900XTX-FINAL-QUALIFICATION`
> Working branch: `validation/yue2-int8-v15-final-qualification`
> Execution root: `research/yue2-int8-blog/qualification-v1.1/execution-v1.5/rx7900xtx-final-qualification/` (E)
> Anchor: PR #55 `d09fc2a2fa4bee129b5c9b1243ccd59e6dd6204f` (v1.3, W7900D) + PR #56 `2e3b34817af7a717ad1c84b81440eb70cf425c8a` (v1.4, RX 7900 XTX / WSL2).
> Parent branch at start: `validation/yue2-int8-blog-rx7900xtx-wsl2-v14` @ 2e3b348.
> Repo: https://github.com/AIwork4me/YuE2-ROCm-Research
> INT8 model: https://huggingface.co/yiakwy-xpu-team/YuE2-3B-INT8-H128
> Author code: https://github.com/yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork/blob/impr_amd_perf/experimental/yue2/yue2_int8.md
> Official listening demo (author's, NOT an RX 7900 XTX measurement): https://yiakwy-xpu-ml-framework-team.github.io/AMD-sglang-yue2/

## 0. Goal

Finish the remaining RX 7900 XTX 24 GB technical validation for the AMD × YuE2 author joint blog,
fix issues that affect scientific conclusions, assemble the joint-blog technical evidence, and
publish all public artifacts to GitHub. No fabrication, no lowered gates, no partial results
described as passed.

## 1. Required gates

| ID | Item | Acceptance |
|---|---|---|
| F01 | Environment & history audit | PASS |
| F02 | HIP Graph actual execution verification | PASS |
| F03 | Optimized VAE numerics & performance re-verification | PASS |
| F04 | INT8 numeric error RCA & fix | original thresholds |
| F05 | Native ROCm vLLM PER | 1536/1536 |
| F06 | Cross-platform ASR consistency | attribution + retest |
| F07 | Q3O full scoring | 384/384 |
| F08 | WildSongBench five metrics | 1920/1920 |
| F09 | Best-of-2 re-selection | 192/192 |
| F10 | HIP fused quantization performance attribution | dedicated R/B ablation |
| F11 | Blog technical conclusion audit | every claim evidenced |
| F12 | GitHub publication & remote verification | PASS |

Explicitly out of scope: new BF16 full generation; new BF16 quality scoring; new listening demo;
website development or human listening; full-duplex / ACE-V1-Flash / new GPU architectures;
restarting the old 384-line full generation; ROCm upgrade/downgrade to 7.2.4.
The listening demo reference is the author's official demo only and must be marked as such.

## 2. Phase 0 — audit and protect inherited work

Read latest GitHub state, all relevant branches and PRs (PR #55 anchor d09fc2a2..., PR #56 anchor
2e3b3481...). Check whether remotes contain newer work. Establish the independent branch
`validation/yue2-int8-v15-final-qualification` on the latest valid version containing #55 + #56.
All new experiments, fixes, ledgers and reports go in E. Preserve the git HEAD/branch/uncommitted
changes, GPU processes and locks, audio/latent/token/model/cache locations, free disk space,
384 generation results + hashes, scoring records + evaluator versions, v1.3/v1.4 quality and
performance summaries, dependency/patch/weight/runtime fingerprints. Historical data is read-only.
Never delete old data or overwrite old ledgers. Do not stop because a default path is short on space.

## 3. Phase 1 — lock the correct environment

AMD Radeon RX 7900 XTX, 24 GB, gfx1100, Windows 11 + WSL2 Ubuntu, ROCm 10.1.0,
PyTorch 2.14.0+rocm10.1.0, HIP 7.16.26385. Read D/SCOPE.md, D/PREREGISTRATION_WSL2.json,
D/RUNTIME_FINGERPRINT.json, D/QUICKSTART_WSL2.md, D/env_v14.sh,
D/scripts/verify_rocm101_runtime_v14.py. No ROCm 7.2.4 generation/scoring; no old ROCm libs;
never fake /dev/kfd; do not confuse the CUDA compatibility API with NVIDIA; never count WDDM
shared memory as dedicated VRAM; never present W7900D numbers as RX 7900 XTX.

Freeze criteria, inputs, versions and test order in `PREREGISTRATION_V15.json` before executing.

## 4. F02 — HIP Graph actual execution verification

The v1.4 evidence has component-level graph capability and NAR velocity replay counts, but no
independent per-request AR main-graph replay counter. Add reliable audit hooks in the real
generation service: capture start/end; graph instance + unique ID; ABC-stage replay; semantic-stage
replay; NAR Velocity Graph replay; cache hit/miss; recapture; eager fallback; graph eviction;
DeepSelect/TopK execution evidence; request id, token counts, stage timing; GPU allocated/reserved
and dedicated/shared memory. Confirm the hook is actually installed in the real worker and never
silently continues after a hook install exception. Cover: fixed short request; full Chinese song;
full English song; long song; length switching; ≥8 consecutive requests. Reconcile per request with
actual execution. Never derive replay count from token counts. Never quote W7900D's 1154/64.
Keep instrumentation separate from performance measurement and record whether it changed output,
tokens, timing or path.

Deliverables: HIP_GRAPH_VERIFICATION.json/.md, GRAPH_REPLAY_EVENTS.jsonl,
GRAPH_REQUEST_RECONCILIATION.csv, DEEPSELECT_VERIFICATION.md.

## 5. F03 — Optimized VAE numerics & performance re-verification

Use the formal experiment's legacy VAE V1: FP32, core=1024, halo=16, MIOPEN_FIND_MODE=FAST,
benchmark=0, 48 kHz stereo, PCM24 FLAC, same weights/config as v1.4.
V0: original reference implementation; V1: production FAST implementation. Same weights/inputs/
precision/core/halo. ≥8 real song latents; Chinese and English; short/medium/long; 1023/1024/1025
frame boundary; long multi-tile; first compile and steady state. Per scheme ≥2 independent
processes, per input ≥5 steady-state measurements.

Thresholds: max_abs_error ≤ 5e-4, NRMSE ≤ 1e-5, SNR ≥ 80 dB, multires_logmag_nrmse ≤ 1e-4,
peak_relative_diff ≤ 1e-4, rms_relative_diff ≤ 1e-4, silence_fraction_abs_diff ≤ 1e-4,
clip_fraction_abs_diff ≤ 1e-4. Verify all outputs finite, shape, sample rate, channels, length,
PCM24 samples and FLAC hash. Prefer proof of PCM24 bit-identical. If not, follow the original
vae_tolerance.json supplementary rules (score anomaly / selection change beyond V0's own noise).
Report cold start, GPU decode latency, GPU-synced steady state, audio write time, peak VRAM,
WDDM shared memory, V0/V1 speedup, whole-song RTF contribution.

Deliverables: VAE_NUMERICS.json, VAE_QUALIFICATION.md, VAE_TIMING_RAW.csv,
VAE_PCM24_COMPARISON.csv, VAE_BOUNDARY_TESTS.json.

## 6. F04 — INT8 numeric error RCA and fix

v1.4 state: 165/165 same-quantized-input GEMV bit-identical; quant code agreement 0.99989164;
max code diff 1; dequant relative L2 max 0.00151846 vs threshold 1e-4 → FAIL.
Do source-level RCA and best-effort fix. Check: Hadamard-128 order; BF16↔FP32 intermediates; amax
reduction precision/order; scale and inverse-scale calculation; RNE ties; clamp/saturation; FMA,
compiler options, fast-math; stride/alignment/tiling/cache-reuse/sync; Python reference vs HIP
kernel quant semantics; whether the verification script itself is wrong. Save the first real
divergence input and a minimal reproducer. Analyze K=2048, 6144 and real decode activations per
layer/module/step. Add retests over different requests/languages/lengths/random boundary inputs on
top of the existing 2310 real calls.

Original thresholds (not to be changed): scale_relative_diff_max ≤1e-6; quant_code_exact_agreement
≥0.999; quant_code_max_abs_diff ≤1; dequant_relative_l2_max ≤1e-4; gemv_bf16_output_exact_agreement
≥0.99; gemv_relative_l2_max ≤1e-3. On the same B generation trajectory, forced replay R/B:
top1 agreement ≥0.99; relative L2 max ≤0.01. R = Python activation quantization reference;
B = HIP fused activation quantization. This is a scoped numeric reference check only.
Never average away max error; never relax thresholds; never edit reference to follow an erroneous
implementation; never disable INT8/fused quant or revert to BF16 to pass; never substitute the
same-quant-input GEMV check for the whole numeric check; never call tolerance passing "lossless".

If the production kernel changes: save B0 and B1, do not overwrite B0 evidence, rebuild and verify
ISA/dispatch/runtime fingerprint, verify end-to-end output and performance before/after, decide
B1 applicability to the 384 old results. Only with sufficient per-row output equivalence evidence
may old audio/scoring be linked to the new implementation. If B1 changes outputs: separate version
+ ledger; old 384 keeps its original quality validation; if a formal quality conclusion for B1 is
needed, launch B1-only generation+scoring; never mix B0 and B1.

Deliverables: INT8_NUMERICS_RCA.md, INT8_NUMERICS_BEFORE_AFTER.json, INT8_LAYER_ERROR.csv,
INT8_FIRST_DIVERGENCE.json, FORCED_REPLAY_R_B.json, KERNEL_PATCH.diff, INT8_ISA_VERIFICATION.json,
NUMERICAL_QUALIFICATION.md, RESULT_APPLICABILITY.md.

## 7. F05 & F06 — native ROCm vLLM PER and ASR consistency (highest priority)

Frozen protocol WildSongBench 2026.09.09.2, Qwen3-ASR-1.7B. Target native ROCm vLLM 0.19.1 path,
prefer RX 7900 XTX WSL2 + ROCm 10.1.0. Check historical vLLM solutions/patches; never import old
rocm724 binaries. If no matching wheel: build from source; fix gfx1100 compile/runtime, WSL2 device
detection, deps, model loading, attention backend; validate in an isolated eval env; save patches,
build params, lock files. If a different native vLLM version is needed: preregister separately and
explain version difference and equivalence; never claim the specified version passed.
Proof required: actual vLLM engine, Qwen3ASRForConditionalGeneration, ROCm GPU worker, model really
loaded, real audio inference, real decoding, runtime backend and model fingerprint. Importing vllm
is not proof. If WSL2 has an unfixable limit, an authorized native Linux + ROCm environment may
evaluate the RX 7900 XTX audio — marked NATIVE_VLLM_EXTERNAL_EVALUATOR, never counted as local.
Do not label transformers fallback as vLLM.

Recheck the cross-platform anomaly independently from GitHub raw records: 223/384 candidates have
identical FLAC, PCM24 and ASR input hash; 31 have different PER; 12 differ by >1 pp; max ~72.39 pp.
57 prompts have both candidates audio-identical; 2 Best-of-2 choices flip. Focus B_p075_c0/c1,
B_p114_c0/c1, B_p085_c1. Compare audio SHA, PCM24 SHA, prepared_mp3_sha256, ASR weights/tokenizer,
revision, inference precision, batch size, sampling, seed, max tokens, audio chunks, text norm,
phonemes, edit distance, evaluator patch, truncation/EOS, GPU backend/operators. Design same-audio,
same-config, fixed-input repeats to separate generation difference from evaluator difference.
Also re-check: W7900D 15 all-4-truncated candidates; RX 7900 XTX 20 all-4-truncated candidates;
all empty/abnormally high/low PER records; 4096 token truncation. New decoding policy = separate
sensitivity experiment; never replace frozen protocol results.

After native vLLM is validated: 384 candidates × 4 real independent ASR calls = 1536 raw details.
No copied old ASR, no fake repeats, no cached returns, no mixing backends, no deleting high-PER or
truncated samples. Record each call input, output summary, edits, reference phonemes, finish reason,
runtime identity. If native vLLM can never complete within authorization: complete the other four
metrics and independent fallback review, keep NATIVE_PER=FAIL/BLOCKED, do not stop other work.

Deliverables: VLLM_ROCM_BUILD.md, VLLM_RUNTIME_VERIFICATION.json, ASR_CROSS_PLATFORM_AUDIT.csv,
ASR_DIFFERENCE_RCA.md, ASR_TRUNCATION_ANALYSIS.csv, asr_repeats_native_B.jsonl,
PER_REPRODUCIBILITY.md, NATIVE_PER_QUALIFICATION.json.

## 8. F07 — Q3O full 384 scoring

Current v1.4 blocker: 23.26 GiB usable VRAM; WSL host 23.47 GiB RAM; frozen Q3O engine needs
39.38 GiB streamed expert host buffers. Path A: local exact execution (better placement, per-layer
load/release, bounded pinned buffers, mmap/NVMe-backed expert streaming, async prefetch/double
buffering, host/VRAM lifecycle, redundant copies). Do not change the Q3O model, weight precision,
audio truncation or scoring math; verify numeric equivalence for any new placement. Path B: existing
authorized Linux scoring resources (W7900D 48GB, AMD Radeon Cloud, other capable node). Transfer only
needed inputs with SHA verification; use Qwen3-Omni-30B-A3B-Instruct; same WildSongBench semantics;
do not reuse W7900D scores; distinguish generation_device / evaluation_device / audio_sha256 /
evaluation_runtime_fingerprint. Missing values must not be zero-filled.

Deliverables: Q3O_CAPACITY_RCA.md, Q3O_EXECUTION_PLAN.json, Q3O_PLACEMENT_VERIFICATION.json,
Q3O_AUDIO_TRANSFER_MANIFEST.csv, Q3O_RESULTS_B.jsonl, Q3O_COVERAGE.json.

## 9. F08 & F09 — full WildSongBench five metrics

192 prompts (94 zh, 98 en), 2 candidates → 384 slots (D/protocol/wsb_slots_B_384.csv; never dedupe
by seed). Metrics: PER, SongBench, MuQ-MuLan, AllMusicCaps, Q3O → 384×5=1920 values. Reuse
SongBench/MuQ-MuLan/AllMusicCaps only after identity/hash/version/scope check; PER is recomputed
with this round's validated backend; redo Best-of-2 selection when PER changes.
Selection: per candidate: min(PER, edits, abs(hyp-ref), repeat_index); per prompt: min(PER, edits,
abs(hyp-ref), candidate_index); winner carries all five metrics. Never per-metric winner.
Report all 384 and selected 192 (zh 94, en 98), truncation, empty output, outliers, flips vs
fallback, winner changes. Bootstrap: prompt as unit, language-stratified, 20000 resamples,
seed 74074, two-sided 95% CI, paired only when legitimate. Build an independent CPU recompute
from raw rows: identity, hashes, five metrics, 4-ASR selection, 2-candidate selection.
Final: Generation 384/384; ASR 1536/1536; PER 384/384; SongBench 384/384; MuQ-MuLan 384/384;
AllMusicCaps 384/384; Q3O 384/384; candidate metric values 1920/1920; selected prompts 192/192;
selected metric values 960/960.

Deliverables: candidate_scores_B.csv, metric_results_B.jsonl, selected_192_B.csv,
winner_changes.csv, WSB_FULL_RESULTS.md, WSB_STATISTICS.json, WSB_BOOTSTRAP_CI.csv,
INDEPENDENT_RECOMPUTE.json.

## 10. F10 — HIP fused quantization performance attribution

B-only quality remains the formal evaluation. Add a small R/B performance ablation only:
R = author INT8 H128 + Python activation quantization; B = same INT8 H128 + HIP fused activation
quantization. Same GPU/ROCm/model/weights/input/seed/ODE32/Graph/Attention/Sampler/NAR/VAE/generation
budget; only target activation quantization implementation changes.
≥10 interleaved pairs at fixed 1024 semantic-token budget; ≥5 pairs at fixed 2048 budget;
≥8 naturally-ending full song pairs (zh/en/different lengths). Additionally use fixed-trajectory
replay to isolate output length and sampling divergence. Record quantization kernel, INT8 GEMV,
AR prefill, ABC, Semantic, NAR, VAE, server inference, client wall time, audio duration, RTF,
dedicated/shared memory, temperature/frequency if available. Instrumentation separate from timing.
speedup = sum(T_R)/sum(T_B); time_reduction = 1 - sum(T_B)/sum(T_R). Report paired median, total
ratio, 95% bootstrap CI, absolute seconds saved. Historical W7900D numbers are reference only
(1.2326× fixed short; 1.1217× natural). Do not require a preset speedup; keep true conclusions.
Recompute RTF from the 384 formal B candidates: RTF = sum(client_wall_s)/sum(audio_seconds). Also
disclose successful-request timing vs total wall clock including starts, retries, restarts. Never
describe offline RTF as full-duplex/streaming.

Deliverables: PERFORMANCE_ABLATION_R_B.md, PERFORMANCE_PAIRS.csv, PERFORMANCE_RAW.jsonl,
PERFORMANCE_CI.json, RTF_FULL_384.csv, PERFORMANCE_BREAKDOWN.md.

## 11. F11 — Blog technical conclusion audit

Fix in v1.3/v1.4 docs: mixed 4/384, 6/384, 8/384, 384/384 snapshots; outdated missing-score status;
PR #55 vs #56 B4-Safe Rows=1 contradiction; INT8 DOT4 vs WMMA misattribution; 24GB vs WDDM shared
memory; HIP Graph runtime config vs actual replay; fixed-request speedup vs whole-song claim;
numeric tolerance pass vs lossless/non-inferior; alternate evaluator vs official native evaluator;
W7900D vs RX 7900 XTX; author demo vs this run. Check real source/objects/runtime. INT8 GEMV is
kRowsPerWarp=4 (not BF16 B4-Safe rows=1). State author/AMD contribution boundary with source+commit.
Check model license and citation requirements; list items needing author/AMD confirmation.

Deliverables: BLOG_ZH.md, BLOG_EN.md, BLOG_CLAIMS.md, AUTHOR_REVIEW.md, EVIDENCE_INDEX.md,
TECHNICAL_BRIEF_EN.md, FINAL_REPORT_ZH.md, LIMITATIONS.md, REPRODUCE.md.
Every number traces to experiment ID → raw data → recompute code → fixed GitHub SHA.
Every claim is VERIFIED / VERIFIED_WITH_SCOPE / UNVERIFIED / FAILED / BLOCKED; only the first two
may enter public technical claims.

## 12. F12 — GitHub publication and per-file remote verification

Publish to https://github.com/AIwork4me/YuE2-ROCm-Research: this MISSION.md, preregistration,
execution scripts, patches, env locks, build instructions, GPU runtime evidence, per-kernel audit,
numeric raw results, per-candidate scores, raw ASR details, final selection, performance raw data,
statistics code, figures, ZH/EN reports, BLOG_CLAIMS, failures, limitations, evidence index.
Scan for secrets; never publish tokens, private keys, credentials, unauthorized weights/audio/lyrics,
giant caches. Local-only large raw files: keep, list redacted names, SHA256, reproduction method.
Commit incrementally; build MANIFEST_SHA256.txt, PUBLICATION_MANIFEST.json, REMOTE_VERIFICATION.json.
Push the branch, create a PR against the right parent (avoid duplicating #55/#56 history), no
force-push, no overwriting others' commits, no merging main. In a fresh directory clone the fixed
SHA from GitHub and verify manifest, per-file SHA256, path depth, independent CPU recompute, all
denominators, candidate identity/duplicates, doc links/numbers, all gates vs raw data, receipt.

## 13. Continuous execution & failure recovery

Maintain MISSION_STATUS.json, SCOREBOARD.md, LIVE_PROGRESS.md, RECOVERY_CHECKPOINT.json,
FAILURE_LEDGER.jsonl, RUNBOOK.md. Each item: PENDING / RUNNING / PASS / FAIL / BLOCKED. Update
progress about every 15 minutes; commit public evidence after major stages. Record counts/goals,
current GPU job, elapsed, throughput, ETA, blockers, fixes tried, next automatic action, latest
commit. One heavy GPU task at a time. CPU audit/docs/compiles/transfers may overlap. Long tasks must
be resumable with a supervisor heartbeats. On resume verify the true ledger, GPU state and latest
checkpoint before repeating work.

## 14. Final acceptance

Build FINAL_ACCEPTANCE.json with independent gate judgements:
ENVIRONMENT_PASS, DATA_INTEGRITY_PASS, HIP_GRAPH_PASS, DEEPSELECT_PASS, VAE_NUMERICS_PASS,
VAE_PERFORMANCE_MEASURED, INT8_HARDWARE_PASS, INT8_NUMERICS_PASS, FORCED_REPLAY_PASS,
NATIVE_PER_PASS, ASR_REPRODUCIBILITY_RESOLVED, Q3O_FULL_PASS, WSB_1920_PASS, SELECTED_960_PASS,
PERFORMANCE_ATTRIBUTION_COMPLETE, BLOG_CLAIMS_AUDITED, GITHUB_PUBLISHED, REMOTE_VERIFIED.
Independent final judgements: A. ENGINEERING_BLOG_READY; B. FULL_SCIENTIFIC_QUALIFICATION;
C. AMD_PUBLICATION_REVIEW_READY. Never lower a scientific gate to make BLOG_READY.
For failed gates, say which blog claims are usable and which must be deleted or scoped.

## 15. Final report questions

1. Was HIP Graph actually enabled on RX 7900 XTX? Real replay count?
2. Did optimized VAE pass numeric qualification? Bit-identical? Speedup?
3. INT8 numeric error root cause? Fixed? Passed original thresholds?
4. Were AMD INT8 DOT4 hardware instructions really used?
5. HIP fused activation quantization speedup vs original INT8 on fixed requests and full songs?
6. 384-song weighted RTF, P50, P95?
7. Was native ROCm vLLM PER actually completed, on which machine?
8. Root cause of same-audio different PER? Are the 31 diffs and 2 winner flips resolved?
9. Q3O 384/384?
10. Five WildSongBench final scores: all-384 and selected-192 tables?
11. Which numeric/performance conclusions can go directly into the AMD blog?
12. What evidence is still missing? What is its impact on publication?
13. GitHub PR URL, final commit SHA, evidence index, remote verification result?
14. Recommend starting formal joint drafting and publication review?
