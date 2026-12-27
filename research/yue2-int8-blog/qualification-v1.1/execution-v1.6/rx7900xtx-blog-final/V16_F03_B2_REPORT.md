# V16 F03 — B2 true single-RNE fp64-butterfly INT8 activation quantization candidate

**Status:** COMPLETE (task-8) · **Recommendation: NOT ADOPTED** · **Production: keep B0**

**Owner:** f03-b2 · **Frozen prereg:** F/analysis/f03_v16/PREREGISTRATION_V16_F03_B2.json (sha256 1de5b21f56a2f8f7ada7925dd5f24ee5be81324f1eb7f1b870ffdf7e5b2237c6, frozen_utc 2026-12-27T04:18:10Z, before any B2 measurement) · **Report:** F/V16_F03_B2_REPORT.md

F = /home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final

## 0. Bottom line

- B2 fixes ONLY the B1 double-rounding statement: the fp64 Hadamard result is rounded to bf16 by a TRUE single RNE directly from the binary64 value (never via float32). Everything else is unchanged (fp64 butterfly order, hcoeff 181/2048, scale, RNE int, clamp, GEMV kernel, launcher).
- **B2 is exact against the independent mathematical oracle R_oracle**: 0 code mismatches / 0 scale diff / 0 dequant diff on 6,164,480 captured codes (2,310 calls / 48,160 blocks), 0 rotated-bf16 diff on all 6,164,480 values, 0 diff on the 126-case synthetic matrix (403,968 codes / 3,156 blocks; 126/126 cases pass all measured thresholds). Audit dispatch counts are exact (48,160 blocks / 2,310 launches; 3,156 / 126).
- **B2 FAILS the frozen thresholds against R_exact**: 25 code mismatches / 10 calls (agreement 0.9999959445, max abs 1), scale max rel 0.0053191464 (> 1e-6), dequant rel L2 max 0.0007684970 (> 1e-4). This is exactly the R_oracle-vs-R_exact discrepancy set (F01: R_exact's torch float64->bfloat16 goes through float32, i.e. double rounding).
- **B2 9435-step forced replay vs R_exact FAILS** (frozen f02 thresholds): top1 agreement 0.9730789613 (< 0.99), relative_l2_max 0.0613188970 (> 0.01), first nonzero logit diff at step 4, first top1 divergence at step 258, 254 top1 mismatches, greedy sequence changed (sha 6e352d83... vs a456b7aa...). B1 vs R_exact remains bit-identical (9435/9435, 0 diff).
- **Performance: no measurable regression.** Interleaved CUDA-event medians: K=2048 B0 5.888, B1 5.906, B2 5.815 us; K=6144 B0 5.950, B1 5.998, B2 5.634 us (B2/B1 0.985 / 0.939; launch-overhead dominated, noisy). AR step median 0.0192105 s (B2) vs 0.0192085 s (B1).
- **Verdict / decision input: NOT ADOPTED.** B1 is the best candidate vs R_exact (bit-identical), B2 is the mathematically exact R_oracle candidate. No candidate passes both reference semantics; lead decision is to keep B0 production and report the Pareto trade-off. Adopting B2 would additionally require a full new B-only 384-candidate generation and all four metrics (F09 rule).

## 1. Candidate definition and prereg

- Base: B1 clean source F/analysis/f01_v16/csrc/block_int8_gemv_b1.cu (sha256 f4036ff93eb2f8d8ef3f34c1ac0f5acdf41148dd4cdff7eba89187a4d14531a3), unchanged.
- Only statement delta: B1 computes rotated_bf16 = float(bf16(float(buf[cur][t] * double(hcoeff)))) (double -> float32 -> bf16);
  B2 computes rot64 = buf[cur][t] * double(hcoeff); rot_bits = f64_to_bf16_rne_bits(rot64); rotated_bf16 = bf16_bits_to_float(rot_bits).
- f64_to_bf16_rne_bits (device, both builds): binary64 sign/exp/frac; inf preserved, NaN->quiet NaN, signed zero preserved; normal path keeps the top 8 significant bits and rounds RNE at bit 45 (carry 256->128 increments E; E>127 -> inf); bf16 subnormal path rounds in units of 2^-133 with RNE (round up to 128 units -> 0x0080 smallest normal; sh>=64 -> 0). This is the same rule as F01 r_oracle._f64_magnitude_to_bf16_u16, extended to bf16 subnormal/underflow/overflow.
- Unchanged: Sylvester H128 butterfly order and doubles (8 strides, double buffer); hcoeff = float(bf16(1/sqrt(128))) = 181/2048 = 0.08837890625; amax = max|rot_bf16|; scale = fmaxf(amax,1e-8f)/127.0f; qf = rotated_bf16/scale; __float2int_rn; clamp [-127,127]; GEMV int8 dp4a kernel (source-identical to B1); same launcher and smem.
- Audit build adds: device counters [quant_blocks, quant_launches, gemv_blocks, gemv_launches] (b2_audit_reset/b2_audit_read) and a validation-only binding b2_quantize_act_h128_rot (same kernel plus rotated bf16 uint16 output; does not touch counters).
- Preregistration frozen before measurement (F/analysis/f03_v16/PREREGISTRATION_V16_F03_B2.json), thresholds inherited verbatim from the v1.4 kernel_tolerance.json (sha256 c5624b49...) and F02 replay gates (top1 >= 0.99, relative_l2_max <= 0.01).

## 2. Build (distinct extension names, no B0/B1 source or binary modified)

Manifest: F/analysis/f03_v16/B2_BUILD_MANIFEST.json (sha256 277c8a8dfd28f3d1a172fc3950752e41c4210b96d962f446d61ea0dc9868aa0e).
torch 2.14.0+rocm10.1.0, HIP 7.16.26385, AMD Radeon RX 7900 XTX, gfx1100; flags -O3 -D__HIP_PLATFORM_AMD__=1 --offload-arch=gfx1100, cflags -O2.

| kind | name | source sha256 | .so sha256 | .so bytes | build s |
|---|---|---|---|---|---|
| clean | yue2_int8_block_gemv_b2_clean_bcd9ba18 | bcd9ba185ab3fa24749886e1529cc92ee945b96c89e09bd269f066157416c162 | 1407056d9a83e53660dd41e31b8cfc5023d8288d3c2c3d8b5703706d2278b47c | 281184 | 27.4 |
| audit | yue2_int8_block_gemv_b2_audit_a4f5d11d | a4f5d11d5069c6f0c36e913c55112b31fc5fe3f23d60912e9a83b1affc6c06be | 85ef4f155c48974155749c15968cc82bc8d0b6118c5cdd92057a00ea0ade79e6 | 306984 | 21.7 |

- csrc: F/analysis/f03_v16/csrc/block_int8_gemv_b2.cu, block_int8_gemv_b2_audit.cu, hip_compat.h (copied verbatim from F01; sha256 b49f2d37cd4c...). The .hip files listed in the manifest are torch's hipify outputs of those .cu files.
- Build job: v16q f03_b2_build (exit 0, 50.6 s, log state-v16/queue/logs/f03_b2_build.log).
- B1 integrity re-checked after build: all four B1 source/.so hashes still equal B1_BUILD_MANIFEST.json. B0 .so sha 37dacb4bc4c345754d175af375fcc2f125370a7f6dbaed28563a42d75b90452a unchanged.
- Loading is by importlib from the manifest .so (no production path changed). Replay asserts _m._MODULE was None before explicit B2 injection and /proc/self/maps has no B0 extension.

## 3. Validation on the 2310-call captured activations

Inputs: F/analysis/f04/captured_x_u16.npy sha256 34a0cf8f... (identical to E v1.5), per_activation2.jsonl sha256 d3a51197..., oracle_2310_reference.npz sha256 bd3b02a6.... Harness: F/analysis/f03_v16/b2_quant_verify.py → B2_QUANT_VERIFY.json (sha256 7e4365c379f248f0...). v16q job f03_b2_validation (exit 0, 19.6 s).

| comparison (ref vs test) | code mismatch | agreement | max abs | scale max rel | dequant rel L2 max | frozen activation thresholds |
|---|---|---|---|---|---|---|
| R_oracle vs B2 | 0 | 1.0 | 0 | 0.0 | 0.0 | PASS 4/4 (exact equality) |
| R_exact vs B2 | 25 | 0.999995944508 | 1 | 0.005319146366 | 0.000768497048 | FAIL: scale, dequant |
| R_oracle vs B1 | 25 | 0.999995944508 | 1 | 0.005347590985 | 0.000768508058 | FAIL: scale, dequant |
| R_exact vs B1 | 0 | 1.0 | 0 | 0.0 | 0.0 | PASS 4/4 |
| B0 vs B1 | 0 | 1.0 | 0 | 0.0 | 0.0 | PASS |
| B0 vs B2 | 25 | 0.999995944508 | 1 | 0.005319146366 | 0.000768497048 | same as R_exact vs B2 |

- R_oracle vs B2 threshold details: scale_relative_diff 0.0 <= 1e-6 PASS; quant_code_exact_agreement 1.0 >= 0.999 PASS; quant_code_max_abs_diff 0 <= 1 PASS; dequant_relative_l2 0.0 <= 1e-4 PASS.
- R_exact vs B2 threshold details: agreement 0.9999959445 PASS, max abs 1 PASS; scale 0.0053191464 FAIL; dequant 0.0007684970 FAIL.
- The 25 B2-vs-R_exact code mismatches are exactly the F01 oracle-vs-exact set: calls [512, 620, 983, 1043, 1084, 1523, 1644, 1645, 1903, 2138], blocks [10676, 12907, 20509, 21770, 22635, 31765, 34281, 34297, 39697, 44565] (10 calls / 10 blocks). First sample: seq 512, key 2.down, block 10676, exact_code -59 vs B2_code -58 (oracle -58), same scale.
- By phase (R_exact vs B2): abc 5 mismatches (dequant 3.1127e-4), transition 18 (dequant 7.6850e-4, scale 0.0053191), semantic 2 (dequant 3.4429e-4). R_oracle vs B2 is 0 in every phase.

### 3a. Rotated-bf16 exactness (required "rot_u16 diff = 0")

From audit-only b2_quantize_act_h128_rot (same kernel plus rot output; q/scale equal to the clean call checked per call): all 6,164,480 rotated-bf16 values equal R_oracle rot_u16 — diff_elements 0, diff_blocks 0, diff_calls []. (B1/R_exact had 64 differing rot values.) B2 rot bits were also checked equal to the oracle rot bits on all 403,968 matrix values (0 diff).

### 3b. Dispatch audit

- Capture: reset [0,0,0,0]; end [48160, 2310, 0, 0]; expected blocks 48160, launches 2310 → exact dispatch match true; audit-vs-clean mismatch 0, max scale diff 0.
- Matrix: reset [0,0,0,0]; end [3156, 126, 0, 0] → exact.
- Replay: [24000096, 1028306, 317586176, 1556610] = byte-for-byte the B1 replay counter values (same dispatch sequence); b0_extension_in_proc_maps false, b2_extension_in_proc_maps true.

## 4. Synthetic matrix (126 cases, actual B2 GPU outputs)

Harness F/analysis/f03_v16/b2_synthetic_matrix_verify.py → B2_SYNTHETIC_MATRIX_VERIFY.json (sha256 872930d1ffd5e8ca...). Inputs: F/analysis/f01_ref_v16/results/matrix_reference_outputs.npz (sha256 7303b6efccaca7099c940d75387c9dbd2bd4dea24f2636ae8117b68b01abb787; 126 cases, 403,968 codes, 3,156 blocks; categories extremes, quant_boundary, random_stress, rounding_tie, structural, tiny_clamp).

- B2 == oracle exactly: code_mismatch 0, scale bit mismatch 0, rot_u16 diff 0, in every category.
- Aggregate R_oracle vs B2: scale_max_rel_diff 0.0, code_exact_agreement 1.0, code_max_abs_diff 0, dequant_relative_l2_max 0.0 → all 4 thresholds PASS; 126/126 cases pass all measured thresholds; failing [].
- B2 vs R_exact: 2 code mismatches (same two cases as oracle-vs-exact), scale 0.0, dequant max 0.000580438083 → FAIL dequant 1e-4 only. (R_oracle vs R_exact: 2 mismatches, 0.000580449523.)

## 5. Full 9435-step forced replay (B_p187_c0) vs R_exact

- Worker: F/analysis/f03_v16/b2_forced_replay_worker_v16.py; only B2 audit extension loaded as _m._MODULE; env identical to the B1 replay (fused quant, exact ref, scope all, KEEP_BF16 *.v,17.down,9.down,16.down, LM_HEAD=0).
- Outputs: F/analysis/f03_v16/forced_replay/B2_audit/{worker_result.json,logits.npy (6,970,729,088 bytes)}. Job f03_b2_replay_primary exit 0, wall 215.5 s.
- Sequence: 9,435 tokens (ABC 2,435; semantic 6,998; full official true), sequence_sha256 d2df21dbecb3d6c7f2c370b5a45e86974f9600bd25bb260bb6f1a75e4672c71f, prefix_sha256 a8c732be..., seed 831188, vocab 184704. Same as R_exact/B1 replays.
- Dispatch audit (above) exact; step median 0.0192105 s (B1 0.0192085 s; B0 0.0191125 s), mean 0.0192252 s (B1 0.0192402 s).
- Comparison vs F/analysis/f04/forced_replay/R (R_exact): F/analysis/f03_v16/B2_REPLAY_VS_REXACT.json (sha256 1e185ca5d49ad1e8...) + per-step CSV (sha256 caa8fb5731404718...), produced with F02's compare_v16.py (copied as b2_compare_replay.py, definitions unchanged).

| metric | B2 vs R_exact | frozen gate |
|---|---|---|
| top1 agreement | 0.9730789613 (254 mismatches / 9435) | FAIL (<0.99) |
| top5 overlap mean | 0.9703868574 | - |
| relative L2 mean / median | 0.00826796 / 0.00678273 | - |
| relative L2 p95 / max | 0.01815546 / 0.06131890 (step 68) | FAIL (max > 0.01) |
| max abs diff | 0.68530273 (step 1301) | - |
| first nonzero logit diff | step 4 | - |
| first top1 divergence | step 258 | - |
| greedy sequence equal | false (6e352d83... vs a456b7aa...) | - |

By phase: abc n=2435 top1 0.997125, rel L2 max 0.061319; transition n=2 top1 1.0, rel L2 max 0.016724; semantic n=6998 top1 0.964704, rel L2 max 0.051861. Top1 mismatches by phase: abc 7, semantic 247. Top1 mismatch first10: [258, 544, 728, 731, 837, 977, 1224, 2441, 2443, 2444]. At step 258 ref top1 23 (margin 0.125) vs B2 top1 19 (margin 0.0), rel L2 0.0212, max abs 0.1875.

Context (same F02 harness, numbers from F/analysis/f02_v16): R_exact vs B1: top1 1.0, relative_l2_max 0.0, all 9435 zero. R_exact vs B0: top1 0.977424, relative_l2_max 0.059733, first nonzero 27, first top1 728, 213 top1 mismatches. So the one-rounding correction changes the replay at roughly the same magnitude as the v1.5 B0-vs-R_exact gap: the tiny quantization differences amplify through the recurrent state.

Interpretation: the first B2 replay difference appears at logit index 4, which is where the first oracle-vs-exact capture discrepancy (seq 512 = step group 3 in the 14-step x 165-call capture) would first enter; all 9,431 steps from index 4 onward are nonzero. This confirms that the replay divergence is the direct consequence of the pre-registered B2 single-RNE correction, not a separate change.

## 6. Quant-kernel microbenchmark

F/analysis/f03_v16/b2_microbench.py → B2_MICROBENCH.json (sequential order, one 20x100-launch series per kernel);
F/analysis/f03_v16/b2_microbench_interleaved.py → B2_MICROBENCH_INTERLEAVED.json (45 rounds, randomized order per round, 100 launches/batch, 200 warmup; CUDA-event us per launch).

| K | run | B0 median | B1 median | B2 median | B2/B1 |
|---|---|---|---|---|---|
| 2048 | sequential | 7.026 | 5.868 | 6.616 | 1.127 |
| 2048 | interleaved | 5.888 | 5.906 | 5.815 | 0.985 |
| 6144 | sequential | 6.506 | 6.679 | 6.410 | 0.960 |
| 6144 | interleaved | 5.950 | 5.998 | 5.634 | 0.939 |

Both inputs are captured activations (K=2048 seq 0, 0.q; K=6144 seq 5, 0.down). The kernels are launch-overhead dominated (~5-7 us per launch for 16 or 48 blocks). The non-interleaved series is order/clock biased (B2 measured last at K=2048) and is superseded by the randomized interleaved run: B2 is not slower than B1 (point estimate -1.5% at K=2048, -6.1% at K=6144; within noise). Host wall per call ~49 us for all three (dominated by Python/launch). AR step medians are indistinguishable (B2 0.0192105 s vs B1 0.0192085 s). No performance-based reason to prefer or reject B2.

## 7. F03 decision input (machine-readable: B2_DECISION_INPUT.json)

1. Numerics vs R_oracle: PASS exactly (all four activation thresholds, rot_u16 0 diff, 126/126 matrix cases).
2. Numerics vs R_exact: FAIL (same discrepancy as R_oracle vs R_exact: 25 codes, 10 calls; scale 0.00531915, dequant 7.68497e-4 on capture; 2 codes, dequant 5.80438e-4 on matrix). B1 remains 0 diff vs R_exact.
3. Forced replay vs R_exact: FAIL (top1 0.973079, rel L2 max 0.061319, first nz 4, first top1 258, 254 mismatches, greedy changed). No B2 independent-trajectory or repeatability runs were done.
4. Performance: no regression (see section 6).
5. Reference-semantics conflict: the frozen v16 text describes R_exact as "one RNE bf16 round" but its v1.5 implementation rounds via float32 (F01 finding); R_oracle implements the written contract. B1 matches the R_exact implementation bit-exactly; B2 matches the R_oracle math exactly. No candidate passes both semantics.
6. Recommendation: NOT ADOPTED. B1 is the best candidate vs R_exact; B2 is the math-oracle-exact candidate. Lead decision (after F03 input): keep B0 as production and report the Pareto trade-off. If B2 were ever adopted, F09 requires a new full B-only 384-candidate generation and all four metrics (do not transfer B0/B1 scores), plus a reference-semantics amendment and re-run of the replay/validation arms.

## 8. Not done / limitations

- Optional independent torch single-RNE reference replay was not run (lead requested no more long GPU jobs after the B2 replay result); the oracle equivalence already covers 6.16M captured values and 404k matrix values.
- B2 independent trajectories (B_p185_c1, B_p042_c0, B_p090_c0) and repeatability arms were not run; only the primary B_p187_c0 replay was compared.
- B2 was not run on the F01 extended capture (4 slots, 9,240 calls); the frozen 2,310 capture + 126-case matrix were the required and executed validation.
- B2-specific GEMV numeric measurement was not repeated. The GEMV kernel source is identical to B1; F01 B1_GEMV_VERIFY (165 modules, 16 rows each) is bit-exact vs the blockwise f64 reference (agreement 1.0, rel L2 0.0, thresholds PASS). B2 only changes quantized inputs, which were validated against R_oracle.
- No production source/binary was changed; no 384 regeneration was performed.

## 9. Reproduction

    # all GPU jobs via state-v16/bin/v16q (priority 1000)
    v16q submit --id f03_b2_build --priority 1000 --script $F/analysis/f03_v16/job_build_b2.sh --timeout 600
    v16q submit --id f03_b2_validation --priority 1000 --script $F/analysis/f03_v16/job_b2_validation.sh --timeout 900
    v16q submit --id f03_b2_replay_primary --priority 1000 --script $F/analysis/f03_v16/job_b2_replay_primary.sh --timeout 900
    v16q submit --id f03_b2_microbench_interleaved --priority 1000 --script $F/analysis/f03_v16/job_b2_microbench_interleaved.sh --timeout 300
    # CPU: compare B2 replay to R_exact (no GPU)
    bash $F/analysis/f03_v16/job_b2_compare_replay.sh

Scripts: build_b2.py, b2_quant_verify.py, b2_synthetic_matrix_verify.py, b2_microbench.py, b2_microbench_interleaved.py, b2_forced_replay_worker_v16.py, b2_compare_replay.py. CPU sanity: an independent numpy emulation of f64_to_bf16_rne_bits matched oracle rot_u16 on all 6,164,480 captured values (0 diff).

## 10. Evidence files (F/analysis/f03_v16/)

- PREREGISTRATION_V16_F03_B2.json, B2_BUILD_MANIFEST.json, B2_DECISION_INPUT.json, F03_FILES_SHA256.json
- B2_QUANT_VERIFY.json, B2_SYNTHETIC_MATRIX_VERIFY.json, B2_MICROBENCH.json, B2_MICROBENCH_INTERLEAVED.json
- B2_REPLAY_VS_REXACT.json, B2_REPLAY_VS_REXACT.csv, forced_replay/B2_audit/worker_result.json, forced_replay/B2_audit/logits.npy
- csrc/{block_int8_gemv_b2.cu, block_int8_gemv_b2_audit.cu, hip_compat.h}, build/* (objects, .so), csrc/*.hip, job_*.sh, *.py

Queue logs: state-v16/queue/logs/{f03_b2_build,f03_b2_validation,f03_b2_replay_primary,f03_b2_microbench_interleaved}.log