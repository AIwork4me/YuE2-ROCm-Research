# B4-Safe — frozen scope, runtime profile, dispatch identity

## Candidate

`B4-SAFE-RC74` = **rows=1 GEMV + fused QKV + fused gate/up projections**, on the
official YuE2-3B + VAE, with the reference sampler and the original GraphAR
session path. **No step graph, no new top-k backend, no RNG changes, no
quantization, no fast NAR, no ODE reduction.**

## Arm definitions (isolated by env, not by directory name)

| Arm | `JIT_GEMV_ROWS1` | `FUSED_GEMV` | Meaning |
|---|---|---|---|
| S0 | 0 | 0 | frozen B3 layout: rows=4, unfused, reference sampler |
| S1 | 1 | 0 | rows=1 only |
| S2 | 0 | 1 | fused projections only (rows=4) |
| S3 | 1 | 1 | **B4-Safe** |

Fixed contract for every arm: same weights, same runtime source, same ROCm
environment, same GPU, bf16, same requests/seeds, `cot=full`, `ode_steps=32`,
natural EOS, reference top-k/sampling.

## Critical default fix

The historical research patch set `SGLANG_YUE2_JIT_GEMV_ROWS1` default to `"1"`,
which silently enabled rows1 in every fresh process and would contaminate the
frozen rows=4 baseline. The RC7.4-SAFE patch changes the default to `"0"`;
B4-Safe and S1 opt in explicitly (`scripts/rc74safe_profile.sh`).

## Actual dispatch receipts (from the natural-song receipts)

`en_short`, same seed, same trajectory:

| Arm | rows4 GEMV calls | rows1 GEMV calls | fused-projection GEMV calls |
|---|---:|---:|---:|
| S0 | 532,690 | 0 | 0 |
| S1 | 0 | 532,690 | 0 |
| S2 | 305,554 | 0 | 151,424 |
| S3 | 0 | 305,554 | 151,424 |

This proves the configured path actually executed; it is not inferred from env.

## Source identity

- runtime commit: `9bab0899e1f909d874ba0ed06392cd82a9e5d426`
  (reconstructed PR5 base `875fecf…` + patches)
- exported patch: `patches/rc74safe-0001-rows1-fused-projections.patch`
  sha256 `8a95f6ae47e5fad20e5a185df45a87ca7be50b5d780b067ec76e9632ec8a4310`
- model `1d55c42c…e59e9`, VAE `b6d28362…5044` (official pins)
- GPU `0xb06d0be3ca5604d6` (same physical W7900D as the historical receipt)

## Fallback contract

- GEMV falls back to `F.linear` for non-batch-1 / non-bf16 / non-contiguous or
  `K % 8 != 0` inputs. Fallback count is reported in the dispatch stats.
- Fusion only applies when `SGLANG_YUE2_FUSED_GEMV=1` AND JIT GEMV is enabled
  AND the lane is batch-1 bf16; CFG (branches>1) stays on `F.linear`.
- Step graph remains disabled in every B4-Safe arm.
