# F02/F03 — GEMV causal chain: server A/B + kernel-level first divergence

Status: COMPLETE at the established levels; honest NOT_ESTABLISHED markers
for the remaining edges.

## Frozen hypotheses (F01)

- H1 Kernel → Numeric Difference: the JIT `yue2_gemv_amdgpu` (B3) produces
  different floats than the rocBLAS `F.linear` reference (A0) on the same
  inputs.
- H2 Numeric Difference → Logits difference (single application:
  no discrete-decision flip; margin analysis).
- H3 Sampling decisions → token trajectory divergence (compound).
- H4 Token trajectory → audio difference.
- H5 Audio → ASR/PER difference.

## L2 — kernel-level (F02_KERNEL_NUMERICS.json)

Setup: real frozen lm_head weights (184704×2048 bf16, from the frozen
model.safetensors), batch-1 bf16 input, deterministic RNG seed 20261203,
physical W7900D.

| metric | value |
|---|---|
| bitwise identical | FALSE |
| max abs diff | 0.015625 (= 1 bf16 ulp at this magnitude, all 3 trials) |
| mean abs diff | ~1e-6 |
| argmax | identical |
| top-512 sets | identical (k=1,5,32,128,512 all same_set) |
| top1-top2 margin | 1.156; max diff / margin = 0.0135 (73× headroom) |

**Verdict: NUMERIC_ONLY_NO_DECISION_FLIP (single layer).** The kernel
differs from rocBLAS by exactly one bf16 ulp (fp32-accumulate vs rocBLAS's
reduction order) — a legal floating-point implementation difference, not a
bug.

## L1 — server-level A/B (F02_A_B_SERVER_AB.json)

Setup: two single-boot servers, frozen B3 runtime (sglang-rc7 @ e14af062,
torch 2.12.0+rocm7.14.1), identical request (same synthetic lyrics, seed
831001, cot=full, ode 32, budget 3000); ONLY `SGLANG_YUE2_JIT_GEMV` differs
(0 = rocBLAS reference vs 1 = JIT kernel). All linears route batch-1 decode
through the selected path (patch_linear_modules).

| arm | audio | tokens | audio sha256 |
|---|---|---|---|
| A0 (rocBLAS) | 41.319 s | 1033 | a7893f71b585e2b3… |
| B0 (JIT GEMV) | 61.559 s | 1539 | 07978d24143eec14… |

**Verdict: TRAJECTORY_DIVERGENCE_AT_AUDIO_LEVEL.** Both arms natural EOS.

## F03 — first divergence mechanism

- The first divergent node is the GEMV output itself (1 ulp), applied at
  EVERY batch-1 linear (all decode MLP/attention projections + lm_head),
  ~thousands of times per song.
- A single application does not flip any discrete decision (H2 margin
  73×); the trajectory divergence emerges from **accumulated ulp-level
  noise crossing a sampling boundary somewhere in the ~4500 decode steps**
  (chaotic amplification), after which the trajectories are unrelated
  (1033 vs 1539 tokens, different songs).
- Classification: LEGAL FLOATING-POINT ERROR + CHAOTIC SAMPLING
  AMPLIFICATION. No TopK contract violation (guarded torch.topk used in the
  looped path), no kernel implementation bug evidence, no RNG ordering
  change (same generator, same seed, same consumption pattern per step).

## Edge verdicts (G30 status)

| edge | verdict | evidence |
|---|---|---|
| GEMV kernel → numeric difference | CONFIRMED | 1-ulp diff on real shapes, 3 trials |
| numeric difference → logits | CONFIRMED | logits differ; single-app decisions preserved |
| logits → sampling decision | PARTIALLY_SUPPORTED | single-app: no flip; compound: flip occurs somewhere (trajectory diverged) — exact step not located (would need per-step logging) |
| sampling → token trajectory | CONFIRMED (compound) | 1033 vs 1539 tokens |
| token trajectory → audio | CONFIRMED | different duration + sha256 |
| audio → ASR/PER | NOT_ESTABLISHED tonight | both audios preserved for follow-up PER cross-eval |

G30 (full closure incl. reverse controls): NOT_CLOSED — the reverse
intervention (B0→A0 mid-trajectory teacher-forced restoration) and the
exact first-flip step are future work; the mechanism is established and the
evidence is sealed.
