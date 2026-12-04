# RC7.4-X CAUSE — GEMV–PER Causal Closure Report (G30)

## What was measured tonight (CAUSE-02, official PER cross-evaluation)

The two sealed F02 audio (same request: synthetic 8-line EN lyrics, seed
831001, cot=full, ode32, budget 3000; ONLY the linear kernel differs) were
scored with the official PER evaluator (vLLM 0.19.1 native Qwen3-ASR +
frozen phoneme scorer, official 4 repeats, batch-1 AND the matched
batch-2 window):

| arm | kernel | trajectory | audio | PER | edits / ref |
|---|---|---|---|---:|---|
| A0 | rocBLAS GEMV | 1033 tokens | 41.319 s | **1.32%** | 2 / 151 |
| B0 | JIT `yue2_gemv_amdgpu` | 1539 tokens | 61.559 s | **13.91%** | 21 / 151 |

Batch-2 (both in one batch): identical values — batch-context insensitive
for this pair.

**Control (engine requalification)**: the historical frozen WSB audio
wsb_000_r0_s831001 rescored tonight reproduced the RC7.4 G03 PER **exactly**
(0.031545741324921134) — deterministic engine, same venv family, same
scorer. The A0/B0 difference is therefore a real property of the audio,
not an evaluator artifact.

Scope: synthetic-lyrics audio — a valid PER measurement under the official
scorer contract, but not a WildSongBench official score (disclosed).

## G30 verdict (updated)

| causal edge | before (RC7.4) | now | evidence |
|---|---|---|---|
| Kernel → numeric difference | CONFIRMED | CONFIRMED (unchanged) | F02: 1 bf16 ulp, real lm_head |
| Numeric → logits | CONFIRMED | CONFIRMED (unchanged) | F02 |
| Logits → sampling | PARTIAL | **PARTIAL (unchanged — exact first-flip step still not instrumented)** | F02 compound divergence; no per-step tracer tonight |
| Sampling → trajectory | CONFIRMED | CONFIRMED (reproduced inside the PERF traces too: A0 6360 vs B3 5314 tokens, same seed) | F02 + PERF-01 |
| Trajectory → audio | CONFIRMED | CONFIRMED (unchanged) | F02 sha256/duration |
| Audio → ASR/PER | **NOT_ESTABLISHED** | **CONFIRMED (for this pair)** | A0 1.32% vs B0 13.91%, exact-reproduction control |

**G30 closure status: 5/6 edges CONFIRMED; the logit→sampling edge remains
PARTIAL** (the exact first token-flip step would need the CAUSE-03
per-step tracer, not built tonight — the remaining known gap, honestly
recorded). Note the honest epistemics: with n=1 pair, "audio → PER
difference" is confirmed as *an occurrence* (the two audio produce very
different PER); it does NOT establish that GEMV-swap *usually* moves PER
by this much (one draw of a chaotic process; the 41s vs 61s song lengths
alone could drive most of the 2-vs-21-edit difference).

## Environment RCA encountered during CAUSE-02 (recorded)

The vLLM 0.19.1 ROCm platform probe needs the venv-local amdsmi
(`_rocm_sdk_core/share/amd_smi`) on sys.path; the `/usr/local/...` path the
Dec-3 G03 driver used no longer exists on this host (host state changed
between sessions — the G03 driver no longer runs unmodified). Tonight's
driver pins the venv-local path (see CAUSE02_PER_RECEIPT.json note).

## Numerical Qualification Toolkit (CAUSE-06, reusable pieces delivered)

Tonight's reusable assets: the matched-interpreter rocprofv3 recipe (kernel
dispatch + GPU timestamps for any torch process), the teacher-forced
in-process A/B harness pattern (`rc74x_perf07_nar_ab.py`: one real AR
decode feeding two solver arms), the deterministic PER control protocol
(rescore a frozen historical audio; exact reproduction = engine valid),
and the trace-repair tooling (record-boundary truncation for interrupted
JSON flushes).
