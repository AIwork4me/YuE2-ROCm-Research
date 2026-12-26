# B4-Safe review — PR #54 snapshot 3e8e4d51 against the locked INT8 source

- Task: shared task-3, *Audit PR #55 delta since REF and H acceleration claims*; companion to `PR55_DIFF_AUDIT.md`.
- Date: **2026-12-25** (Asia/Shanghai ~08:10–08:45; UTC 00:10–00:45). Read-only source/document review; **no GPU run was performed for this review**.
- Snapshot under review: PR #54 head `3e8e4d519c784c6d4fefa43d9afd99b702fa4f4b` (commit date 2026-12-06T12:47:31Z; title `RC7.5: capacity-bounded official quality alignment, evaluator equivalence and PER RCA`; PR state open).
- Locked source: SGLang `5a105f03787dd0e6cea184fcff3353afa9857534` (tarball sha256 `156df0820196077745486b093f4935c69a66cf24ef76f254c907bb4c8c930ecb`, extracted at `[A]/sglang_5a105f03_src/AMD-sglang-benchmark-fork-5a105f03…/`). [A] = `/home/rocm/yue2-int8-blog-1.4/audit`.
- H = `…/qualification-v1.1/execution-v1.3/rocm101-int8-only` (read-only).

## 0. Bottom line

1. **B4-Safe is a BF16-only optimization result, not an INT8 result.** Its own scope document defines it on the *official YuE2-3B + VAE, bf16*: `rows=1 GEMV + fused QKV + fused gate/up projections`, with the reference sampler and the original GraphAR session path; **no quantization, no step graph, no new top-k backend, no RNG change, no fast NAR, no ODE reduction**. It was measured on a W7900D (gfx1100), torch 2.12.0+rocm7.14.1, HIP 7.14.60850 — a different stack from v1.4's ROCm 10.1.0 WSL2 target.
2. **H's sentence that the B4-Safe `rows=1` GEMV is 'the INT8 gemv_int8_block_kernel path already active' is not supported by the locked source and must not be copied.** B4-Safe `rows=1` is a template instantiation `gemv_bf16_kernel<ROWS_PER_WARP=1>` of the **BF16** JIT kernel (`gemv_amdgpu.cu`, exposed as `linear_rows1`, env `SGLANG_YUE2_JIT_GEMV_ROWS1`). The locked INT8 kernel `block_int8_gemv.cu` has `constexpr int kRowsPerWarp = 4;` (line 13); the locked BF16 kernel `gemv.cu` also has `kRowsPerWarp = 4` (line 31). The locked 5a105f03 tree contains **no** `SGLANG_YUE2_JIT_GEMV_ROWS1`, no `SGLANG_YUE2_FUSED_GEMV`, no `linear_rows1`, no `gemv_amdgpu.cu` at all (it has `gemv.cu`). H's `env_v13.sh` sets neither env var. So the B4-Safe rows=1/fused path was **not applied** in execution-v1.3; calling the active INT8 kernel 'rows=1' is a mislabel.
3. **What B4-Safe evidence actually establishes is narrow and historical:** 4-request S3-vs-S0 matched benchmark (decode 1.2001×, client RTF 1.148846→0.988725, server 68.714→59.135 s), 8/8 paired sample identity (tokens/PCM/FLAC; still 8 pairs), 96-step × 2-request fixed-trajectory bitwise, 12 natural songs (11 in final roster), a 3-request soak, one HTTP request per arm. **Quality is 0/5 / NOT_RUN (evaluator blocked), stability is PARTIAL, and B4-Safe was `not_promoted`.** RC7.5 explicitly says **no new performance campaign** and **full-campaign performance not rerun**; the 768-song campaign was not admitted.
4. **v1.4 cannot inherit any B4-Safe number or gate, and cannot treat it as evidence of INT8 acceleration.** Only the idea could be re-tested: port BF16-only rows1/fused projections to *retained-BF16* AR paths (see §3: 32 of 197 AR linear modules stay BF16) on the locked 5a105f03+Q0001 base, on the RX 7900 XTX WSL2 stack, with new dispatch receipts and same-input checks. It must never touch the 165 quantized modules or bypass the delta; if the quantized path is bypassed, the arm is no longer B and requires a new version/fingerprint and re-qualification.
5. Two further source-level corrections: the `sampler: "deepselect_step_graph"` value in H's response timing is a **hard-coded literal** in `song.py` (not an independent measurement), and the short `attention`/`execution` fields are likewise labels set by the code path. H did add independent HIP graph replay hooks and a topk_backend record, but any v1.4 claim must re-establish those on the new host.

## 1. Sources and checksums

Fetched from raw.githubusercontent.com at PR #54 snapshot `3e8e4d51…` (all local copies under `[A]/b4safe/`):

| PR #54 file | local audit copy | sha256 |
|---|---|---|
| `reports/rc74-safe/B4_SAFE_SCOPE_AND_PROFILE.md` | `reports__rc74-safe__B4_SAFE_SCOPE_AND_PROFILE.md` | `d17af5fde36e1aaa26e3bc148cbd9fab21af45363f667c6fa49cc26c7b5c942f` |
| `patches/rc74safe-0001-rows1-fused-projections.patch` | `patches__rc74safe-0001-rows1-fused-projections.patch` | `8a95f6ae47e5fad20e5a185df45a87ca7be50b5d780b067ec76e9632ec8a4310` |
| `reports/rc75/PERFORMANCE_CONFIRMATION.md` | `reports__rc75__PERFORMANCE_CONFIRMATION.md` | `79b72845149a51be721ef31a7106eb7032a49297d2492ff91770e7c382777162` |
| `reports/rc74-safe/B4_SAFE_PERFORMANCE_VERDICT.json` | `reports__rc74-safe__B4_SAFE_PERFORMANCE_VERDICT.json` | `08fcd5dd707bcf23e0373ce4c90145926057ba0ed5743cf9d32fa364ed05db32` |
| `reports/rc74-safe/B4_SAFE_FREEZE_MANIFEST.json` | `reports__rc74-safe__B4_SAFE_FREEZE_MANIFEST.json` | `3090a4c64acc91fc36b7db5b75bc04d3cd067edec6a1b90a3c63a2f79f50b7c4` |
| `reports/rc74-safe/B4_SAFE_REAL_WEIGHT_NUMERICAL_GATE.json` | same | `a696cb3961c7180e57651b08c61353fdba3896432b6fc5c1e2107fa12048a64d` |

Also read from that snapshot (not hashed in this table): `B4_SAFE_ADMISSION_MATRIX.json`, `B4_SAFE_KERNEL_PERFORMANCE.json`, `B4_SAFE_FIXED_TRAJECTORY_REPLAY.json`, `B4_SAFE_SOAK.json`, `B4_SAFE_STABILITY_REPORT.md`, `B4_SAFE_QUALITY_VERDICT.json`, `B3_B4_SAFE_MATCHED_BENCHMARK.json`, `SERVER_CLIENT_E2E.json`, `FULL_E2E_TIMING_LEDGER.jsonl`, `reports/rc75/B3_B4_SAFE_PAIRED_ANALYSIS.json`, `reports/rc75/FINAL_VERDICT.json`, `reports/rc75/EXECUTIVE_SUMMARY_EN.md`, plus scripts `rc74safe_kernel_gate.py`, `rc74safe_kernel_perf.py`, `rc74safe_trajectory.py`.

`B4_SAFE_SCOPE_AND_PROFILE.md` source identity: runtime commit `9bab0899e1f909d874ba0ed06392cd82a9e5d426` (`base_commit 875fecf5018cc09517f2b7b81a399b9bb73b967d` reconstructed from tarball sha `6b0a829c…`), patch sha `8a95f6ae…`, model `1d55c42c…e59e9`, VAE `b6d28362…5044`, GPU W7900D unique_id `0xb06d0be3ca5604d6`. **This runtime base is not SGLang 5a105f03 and this patch is not Q patch 0001/0002; its hashes do not match the v1.4 pins.**

H audit files cited (execution-v1.3/rocm101-int8-only): `ACCELERATION_AUDIT.md` sha `54253b35…cfaef`, `ACCELERATION_AUDIT.json` sha `af6a187a…833d`, `HIP_GRAPH_VERIFICATION.json` sha `8d1a1a1c…0433`, `evidence/isa/INT8_ISA_VERIFICATION.json` sha `e4b2a5ef…e2eb`, `evidence/performance/activation_numerics.json` sha `39cb184c…2850`, `NUMERICAL_QUALIFICATION.md` sha `66ef468e…b190`; Q patch 0001 sha `7c7de790…f2f`, Q verifier sha `70fa6d79…18c4`; tolerance files `c5624b49…bfd2` and `87a29db3…cc7`.

## 2. What B4-Safe is (verbatim scope) and what it is not

From `B4_SAFE_SCOPE_AND_PROFILE.md` (lines 5–21):

> `B4-SAFE-RC74` = **rows=1 GEMV + fused QKV + fused gate/up projections**, on the official YuE2-3B + VAE, with the reference sampler and the original GraphAR session path. **No step graph, no new top-k backend, no RNG changes, no quantization, no fast NAR, no ODE reduction.**

Arms: S0 (rows4, unfused), S1 (rows1 only), S2 (fused projections only), S3 (both, = B4-Safe). Fixed contract: same weights, runtime source, ROCm environment, GPU, bf16, same requests/seeds, cot=full, ode_steps=32, natural EOS, reference top-k/sampling. Dispatch receipts (natural `en_short`): S0 532,690 rows4 GEMV / 0 rows1 / 0 fused; S1 0 / 532,690 / 0; S2 305,554 / 0 / 151,424; S3 0 / 305,554 / 151,424. (`305,554` is the total GEMV call count after fusion; `151,424` is the fused-projection subset, not additive: 28 fused_qkv + 28 fused_gate_up per token equals 56 of the 113 calls/token.)

Because it is bf16 without quantization and keeps the reference sampler and session path, **B4-Safe is not an arm of the v1.4 B definition** (B = published INT8 H128 delta + Q0001 fused activation quantization + legacy VAE, on RX 7900 XTX WSL2). Its performance deltas cannot be transferred to an INT8 model, to another GPU, or to a different ROCm/PyTorch stack.

One more provenance note: the pre-B4 research patch set defaulted `SGLANG_YUE2_JIT_GEMV_ROWS1` to `"1"`; the RC7.4-SAFE patch changed the default to `"0"` so the frozen rows4 baseline would be clean, and S1/S3 opt in explicitly (`scripts/rc74safe_profile.sh`). That 'critical default fix' applies to that reconstructed BF16 runtime only. **The locked 5a105f03 source has no such env var at all.**

## 3. Source-level findings (requested claims)

### 3.1 `rows=1` is a BF16 kernel change, not the locked INT8 kernel

- The B4-Safe patch (`patches/rc74safe-0001…patch`, lines 235–324 / 387–490) templates `gemv_bf16_kernel<ROWS_PER_WARP>` and adds `gemv_bf16_rows1`/`linear_rows1` in `python/sglang/srt/models/yue2/csrc/gemv_amdgpu.cu` (and a generated `.hip`). `gemv_amdgpu.py` adds `rows1_enabled()` reading `SGLANG_YUE2_JIT_GEMV_ROWS1` (default `"0"`) and calls `_module().linear_rows1` only from the bf16 `linear()` path (patch lines 633–672). These files are not in the locked 5a105f03 tree (it has `gemv.cu`, not `gemv_amdgpu.cu`).
- Locked `block_int8_gemv.cu` line 13: `constexpr int kRowsPerWarp = 4;`, used for `row0 = (blockIdx.x * kWarps + warp) * kRowsPerWarp` and a 4-row `acc[kRowsPerWarp]` loop (lines 37–65). Locked `gemv.cu` line 31: `constexpr int kRowsPerWarp = 4;` (same 4-row structure). There is no rows1 template, symbol or env switch in either locked kernel or anywhere in 5a105f03 (`grep` over the extracted tree for `SGLANG_YUE2_JIT_GEMV_ROWS1|SGLANG_YUE2_FUSED_GEMV|linear_rows1|gemv_amdgpu.cu` → no relevant hits).
- H `env_v13.sh` lines 28–34 sets `SGLANG_YUE2_INT8=1`, `…_FUSED_QUANT=1`, `SGLANG_YUE2_JIT_GEMV=1`, `…_FAST_SAMPLER=1`, `…_STEP_GRAPH=1`, `…_FAST_NAR=1`, etc. It sets **no** `SGLANG_YUE2_JIT_GEMV_ROWS1` and **no** `SGLANG_YUE2_FUSED_GEMV`. H `ACCELERATION_AUDIT.json`'s only rows1 field is `b4_safe_review.rows1_gemv = "INT8 gemv_int8_block_kernel active"`; no rows1 dispatch counter exists for the H INT8 run.
- Therefore: **do not write that B4-Safe rows=1 was active in H, and do not call the INT8 GEMV rows=1.** 'A single input vector' is not the same as 'one row per warp': in the locked INT8 kernel one 32-lane warp cooperatively produces **4** output rows (`row0..row0+3`) from the shared x; `kRowsPerWarp=4` is the correct description. The same is true of the locked BF16 `gemv.cu` (rows4).
- H did enable `SGLANG_YUE2_JIT_GEMV=1`. In locked source this runs `yue2_loader.py:68–72` → `patch_linear_modules()` (`gemv_amdgpu.py:98–109`, only `type(module) is torch.nn.Linear`) before `patch_ar_int8_from_delta()` replaces 165 modules with `Int8H128Linear`. With 28 layers × 7 linears + lm_head = 197 AR linears and 165 quantized, the **32 retained-BF16 linears** (28 `.v`, `9.down`, `16.down`, `17.down`, and lm_head) remain `GEMVLinear` and use the locked BF16 `gemv.cu` **rows=4** JIT kernel. This is the only concrete 'retained BF16' GEMV path, and it is not B4-Safe rows1. H's audit does not publish a separate BF16-GEMV dispatch counter for those 32 modules; it is a code-path inference that v1.4 must verify with own counters.

### 3.2 Fused QKV / gate-up projections cannot be applied to the INT8 delta

- The patch adds `_proj_linear()` (patch lines 504–510, 537, 549, 559) which calls `gemv_amdgpu.linear` on concatenated **BF16** `fused_weights` (`cuda_graph.py` builds `self.fused_weights` from `q/k/v` and `gate/up` weights at lines 164–167). It is enabled only when `SGLANG_YUE2_FUSED_GEMV=1` and `gemv_amdgpu.enabled()` (patch line 537). H never sets that env.
- If enabled on an INT8 model, `q_proj`/`k_proj`/`v_proj`/`gate_proj`/`up_proj` would read the concatenated BF16 weights instead of the `Int8H128Linear._qw/_sw` delta — i.e. it would **bypass the delta**. H's decision not to apply this is correct. Applying it would create a new arm, not B.
- H's JSON wording `fused_qkv_bf16: '… NAR/decoder only'` is not supported by this patch: the patch touches only `GraphAR._decode` (AR); NAR has its own pre-existing `model_fused_nar_weights` path in `nar_fast.py`, unrelated to B4-Safe. The decoder-side `SGLANG_YUE2_FUSED_DECODE` (`sgl_kernel`) path is separately disabled on ROCm (`cuda_graph.py:171–178` requires `torch.version.hip is None`), so it is inactive for H regardless of whether sgl_kernel is present.
- The B4-Safe QKV/gate-up fusion and shared activation quantization (Q0001 `_act_cache`, keyed by input tensor identity + data_ptr + dispatch mode, reused by q/k/v and gate/up at `int8_h128.py:117–134`; Q0001 adds the dispatch-mode key) are three independent mechanisms. v1.4's `ACCELERATION_AUDIT` must record them separately: (i) shared activation quantization (Q0001, active), (ii) QKV projection fusion (B4-Safe, BF16-only, not applied), (iii) gate/up fusion (same).

### 3.3 What the numerical gate actually proves

- `B4_SAFE_REAL_WEIGHT_NUMERICAL_GATE.json` (timestamp 2026-12-05T23:32:44Z) reports `all_rows1_rows4_bitwise=true` over **8 unfused shapes × 11 input families** (q/k/v/o/gate/up/down/lm_head; `expected_shapes` also lists the two fused shapes) and `all_fused_bitwise=true` for QKV/gate-up on layers 0, 13, 27 (4 activation rows each). The gate script defines 'fused' as **concatenated GEMV vs separate GEMV outputs** (both via the same BF16 GEMV kernel), not vs `F.linear`. Its own `production_proj_linear` field shows `_proj_linear` vs separate `F.linear` is **not** bitwise: max abs 0.000244140625 (1 bf16 ULP), `bitwise_vs_separate_Flinear=false`. So 'bitwise' means equality to the S0 GEMV path, not to an exact FP32/F.linear reference.
- `B4_SAFE_FIXED_TRAJECTORY_REPLAY.json`: 96 steps × 2 requests (en_short, zh_short), all arms bitwise vs S0. That is one trajectory family, not a distribution.
- Sample preservation: 8/8 S0-vs-Sx pairs identical ABC tokens, semantic tokens, WAV and PCM (scope doc; B3_B4_SAFE_MATCHED_BENCHMARK `pairs: 8`, `all_tokens_pcm_identical: true`); RC7.5 `B3_B4_SAFE_PAIRED_ANALYSIS` says 8/8 pilot FLAC byte-identical and every pilot metric delta 0 'by audio identity'. These 8 pairs (and 16/16 natural dual-EOS) are the **only** paired support; there was no 768 fresh paired campaign and no full-population inference (RC7.5 limitations; `PERFORMANCE_CONFIRMATION.md` lines 13–20).
- Quality: `B4_SAFE_QUALITY_VERDICT.json` = `QUALITY_NOT_RUN__BLOCKED_MISSING_EVALUATOR`, five-metric completeness `0/5`, all metrics `BLOCKED_MISSING_SOURCE`, `quality_acceptance: NOT_ESTABLISHED`; admission matrix gate verdict `B4_SAFE_PERFORMANCE_PASS_QUALITY_PENDING`, `not_promoted: true`. No quality claim from B4-Safe is available to inherit.
- Stability: `B4_SAFE_STABILITY_REPORT.md` lines 45–51 lists **not run**: cancellation/timeout recovery, long-context graph recapture, concurrent serving, cold/throttled soak, 12-request sustained soak (only 3 consecutive requests ran). Admission `Runtime stability: PARTIAL`.
- Minor PR #54 inconsistency: `B4_SAFE_PERFORMANCE_VERDICT.json` says `final_roster_songs: 12, complete_with_natural_dual_eos: 12, failures: 0`, while `B4_SAFE_STABILITY_REPORT.md` says 12 songs, **11 in final roster** plus one excluded ABC-cap protocol run. Do not quote a single roster count without checking the source table; either way it is a pilot, not a population.

### 3.4 Performance numbers and their exact scope

| claim | value | scope (quoted from the evidence) |
|---|---|---|
| fixed-workload decode speedup | 1.2001× | 4 natural requests, token-weighted AR ms/token, S3 vs S0 |
| client RTF improvement | 0.1394; 1.148846 → 0.988725 | one HTTP request per arm, one server boot, same request/seed (client time.monotonic) |
| server inference **speedup** | 1.162×; 68.714 → 59.135 s | same single request pair |
| kernel-weighted GEMV speedup | 1.1345 (unfused) / 1.3504 (fused) | real weights, 10 production shapes, cold L2-flushed logical bandwidth; counters not read |
| RC7.5 frozen receipt | client RTF 0.977990; 1.022× realtime; 1.1366× vs B3 reconstruction | frozen historical B4-Safe receipt only |

`PERFORMANCE_CONFIRMATION.md` line 3: **'No new performance campaign was run'**; line 20: `PERFORMANCE_MAINTAINED_HISTORICALLY`, `FULL_CAMPAIGN_PERFORMANCE_NOT_RERUN`; line 17: the 768 generation campaign was not admitted (NFS capacity), so **no RC7.5 full-campaign RTF/P50/P95/peak-VRAM statistics exist**. These numbers are from a W7900D 48 GB-class card and the old torch/HIP stack; they cannot be transferred to the 24 GB RX 7900 XTX WSL2 target, to INT8, or to a 384-song denominator.

### 3.5 Other H acceleration claims checked against locked source

| H claim (ACCELERATION_AUDIT) | source check in 5a105f03 | status for v1.4 |
|---|---|---|
| 165 patched modules, 165 delta weight tensors, 165 weight scales | independently: `ar_int8.safetensors` header has 330 tensors = 165 `weight_int8` + 165 `weight_scale`, no other; names equal `quant_config.json`'s 165 (`28×5` q/k/o/gate/up + `25 down` = 165; 28 v + down 9/16/17 + lm_head kept BF16) | structure confirmed; re-count from own downloaded delta |
| fused H128 activation quantization, symbol `quantize_act_h128`, extension version `12c4e7fc6b19df56` | Q0001 adds `quantize_act_h128_kernel` + `quantize_act_h128` binding (patch lines 497–560); scale `max(amax,1e-8)/127`, bf16-rounded 1/sqrt(128) coefficient; caches keyed by input tensor + data_ptr + dispatch mode | code path exists; compiled .so/symbol/dispatch must be re-verified on this host |
| 16 × `v_dot4_i32_i8`, `gemv_int8_block_kernel` present | H `INT8_ISA_VERIFICATION.json` reports object/sha/disassembly; source uses `gpu::dp4a`; requires fresh gfx1100 compile on ROCm 10.1 | re-disassemble own build; do not copy H's count/sha |
| native ATen `_flash_attention_forward` with non-null GPU `seqused_k` | `cuda_graph.py:118–135` chooses flash on ROCm when the ATen schema has `seqused_k`; `_decode` sets `used_lengths=(positions+1).to(int32)` (228–229) and calls `varlen_attention(..., seqused_k=used_lengths)` (253–260); `fa3.py:69–83` falls to `torch.ops.aten._flash_attention_forward(... seqused_k=...)` on ROCm | source path is correct; H probe (max abs 0.004307, tail poisoning 0.0) is H only — rerun with new tail-poison probe |
| HIP graph capture 1; replay 1154 main + 64 NAR = 1218 | `cuda_graph.py` captures when capture & max_tokens>1 & step_mode (sampler present), `EAGER_DECODE=auto` resolves false only when attention is flash; H measured with PyTorch replay hooks in `HIP_GRAPH_VERIFICATION.json` | mechanism exists; replay counts are H only. Counts equal ABC 128 + semantic 1024 + 2 transition = 1154, consistent — re-measure yourself |
| fast sampler: `fast_topk_amdgpu` loaded, sampling in graph, both phases `deepselect_step_graph` | `fastpath.py:32–61` loads `sglang.kernels.ops.fast_topk_amdgpu` on ROCm; `deepselect_runnable()` 65–81; `fast_topk_amdgpu.is_deepselect_supported()` 62–75 checks gfx and builds the JIT kernel; step-graph function only runs after those checks (`song.py:86–89`). **But `song.py:202,208` hard-code `"sampler": "deepselect_step_graph"`** | label alone is NOT evidence; re-record `topk_backend`/`is_deepselect_supported` and capture/replay evidence. H's own instrumentation did record them, H only |
| Fast NAR backend `triton_fallback`; no AOT | `setup_rocm.py:78–82` calls `sys.exit(1)` for targets outside gfx942/950/1250/1151 → gfx1100 unsupported; `nar_fast.py:25–42` `_sgl_kernel()` falls back to `_TorchNARKernels` (45–111: `F.rms_norm`, Triton `fused_qk_norm_rope_`, native SiLU-mul); fast path is `nar.py:138–159` `synthesize_from_session`, `yue2_nar_fast` true; `SGLANG_YUE2_VELOCITY_GRAPH` default 1 at `nar_fast.py:575`; query tile auto=1024 only for frames≥2048 on ROCm (`nar.py:27–42`) | source supports the classification, but 'triton_fallback' is H's label, not a source string. Say 'in-tree `_TorchNARKernels` fallback (ATen rmsnorm + Triton QK-norm/RoPE + native SiLU-mul)'; re-verify NAR timings/ODE count |
| VAE legacy V1 FP32 core=1024 halo=16 MIOPEN_FIND_MODE=FAST benchmark=0 | `vae.py:25–31` default core 1024 / halo 16; `vae.py:73–79` `decode_tiled(..., dtype=float32)`; `modeling_vae.py:297–332,541–561` exposes `release_variant/decode_core_frames/decode_halo_frames`; `env_v13.sh:33` sets MIOPEN_FIND_MODE=FAST and `SGLANG_USE_ROCM_CUDNN_BENCHMARK=0` | config values correct; fixed-latent numerics/PCM24/timing must be re-measured on WSL2; threshold file `vae_tolerance.json` (`max_abs_error 5e-4`, nrmse 1e-5, SNR ≥80 dB, PCM24 rule) is the contract |
| `SGLANG_YUE2_EAGER_DECODE=auto` resolves false because flash active | `cuda_graph.py:139–142`: eager only when env=1 or (auto and HIP and attention==sdpa) | consistent; verify own resolved value |
| NUMERICS FAIL | H `activation_numerics.json`: 2,310 real decode calls, 165 modules, K=2048 (140) / 6144 (25), code agreement 0.999882 (726/6,164,480), scale rel diff 1.06e-7, GEMV exact 1.0, **dequant_rel_l2_max 0.00231958 > 1e-4 → false**; forced replay R/B top1 .9489 < .99, rel L2 .0735 > .01 | H only. Re-run Q verifier with legacy VAE; thresholds unchanged; do not inherit PASS **or** FAIL |

## 4. Required corrections to H's B4-Safe text (for the lead / blog claim ledger)

- Replace `ACCELERATION_AUDIT.md` line 11 / `ACCELERATION_AUDIT.json.b4_safe_review.rows1_gemv` with something like: *'B4-Safe (PR #54) is a BF16-only, non-quantized experiment (separate runtime 9bab0899, torch 2.12/HIP 7.14, W7900D, 8 paired pilot songs, quality 0/5 blocked, not promoted). Its rows=1 template and fused QKV/gate-up projections were NOT applied in execution-v1.3. Locked INT8 `block_int8_gemv.cu` and locked BF16 `gemv.cu` both use kRowsPerWarp=4. No B4-Safe acceleration claim is made.'*
- Replace `b4_safe_review.fused_qkv_bf16` value '…NAR/decoder only' with 'not applied to INT8 weights (would bypass the delta); the patch touches GraphAR AR decode only; NAR has separate fused weights'.
- If H's report says 'no new INT8 fusion algorithm was required for restoration', keep only as 'B4-Safe was not applied; no B4-Safe benefit is claimed'. Do not let it imply the historical BF16 1.2×/1.162× gains describe the INT8 path.
- The response label `deepselect_step_graph` is hard-coded in `song.py` — cite the independent HIP_GRAPH_VERIFICATION fields (topk_backend, replay hooks) as the actual proof, not the label; and redo those on v1.4.

## 5. v1.4 implications — what must be re-verified, what cannot be inherited

### 5.1 Must be re-verified on RX 7900 XTX 24 GB / WSL2 / ROCm 10.1 (own evidence)

1. **Pin and count:** apply Q0001 (`7c7de790…`) to clean SGLang `5a105f03`; verify clean `git apply --check`; re-count the delta header (165/165), layers (28), BF16 remainder (32: 28 v + down 9/16/17 + lm_head) and `keep_bf16` exactly. Record extension source digest, `.so`/object hashes, gfx1100 disassembly (`quantize_act_h128_kernel` + 16 dot4 count etc.).
2. **H128 fused quant:** confirm `quantize_act_h128` exported and actually dispatched in the live worker; prefill/BF16 path and lm_head/V/down-9/16/17/lm_head stay BF16; compare `_quantize_activation` vs fused on real B activations with Q's verifier and the same `kernel_tolerance.json`; record `dequant_relative_l2_max` (H: 0.00232 → fail), code agreement, GEMV exactness. Do not inherit H PASS or FAIL.
3. **Flash attention:** confirm `_flash_attention_forward` schema has `seqused_k`, probe non-null GPU seqused_k with non-zero tails and tail-poison invariance (H 0.004307 max abs diff, 0.0 leak), and confirm actual `attention=flash` in session/timing (not only a field).
4. **Graph capture/replay:** capture hooks on own host; confirm main graph replay count == ABC content + semantic content + 2 transition, secondary NAR replays, capture_count; record capture/replay evidence. Do not quote H 1154/64/1218 as v1.4.
5. **Sampler:** verify `fast_topk_amdgpu` import, `is_deepselect_supported()` on this gfx1100, `deepselect_runnable()`, in-graph sampling; do not rely on the hard-coded sampler label; record actual kernel path and replay evidence.
6. **Fast NAR:** verify `yue2_nar_fast=true`, `synthesize_from_session` path, ODE 32 midpoint, query tile `auto` (1024 for ≥2048 frames on ROCm), velocity graph, and whether sgl_kernel/AOT is truly absent (gfx1100 unsupported) → fallback backend description. H's name is 'triton_fallback'; describe exact ops.
7. **VAE:** legacy V1 FP32, core=1024, halo=16, MIOPEN_FIND_MODE=FAST, benchmark=0; fixed real-latent compare to V0 within `vae_tolerance.json`, record FP32 output hash, PCM24 hash, error, speed, boundary frames 1023/1024/1025.
8. **B4-Safe options, only if pursued:** port rows1/fused-projection ideas to the 32 retained-BF16 paths (or NAR) on top of 5a105f03+Q0001, with own dispatch counters (rows4 vs rows1, fused vs separate), same-input bitwise/ULP checks, and explicit separation from the INT8 delta. These are new v1.4 changes (new fingerprint; no inherited 1.2×/13.94%/8-8 numbers). They must never bypass the delta for the 165 quantized modules. If not pursued, record `not applied` for each of shared activation quantization, QKV fusion, gate/up fusion separately.

### 5.2 Cannot be inherited

- Any B4-Safe performance delta (1.2001× AR, 1.162× server, 13.94% client RTF, kernel 1.1345/1.3504×, 0.977990 RTF / 1.022× realtime) or its 8-pair/96-step/12-song/3-request stability and identity results.
- Its quality result (none: 0/5, NOT_RUN) and `PERFORMANCE_PASS_QUALITY_PENDING` gate state (not promoted).
- H's `rows=1 already active` statement, its 165/165/165 counts and its NUMERICS FAIL/PASS gate states (recompute).
- The H replay counts, dot4 count, extension hash, timing, VRAM peaks, or any old W7900D number; the 48GB-frame memory claims say nothing about 24 GB.
- The old BF16 8/8 identity, fixed-trajectory bitwise or quality deltas: they apply only to those exact paired samples on the old host; not to INT8 and not to a 384-song population.
- B4-Safe's runtime (torch 2.12.0+rocm7.14.1 / HIP 7.14.60850) and reconstructed source base `9bab0899` / patch `8a95f6ae`; not the v1.4 pins.

## 6. Limitations of this review

- No GPU execution: every numeric claim above is quoted from PR #54/H artifacts, not re-measured. No raw PR #54 audio or ephemeral `/data` receipts are in the snapshot, so those claims cannot be independently recomputed here; they are cited as claims with their stated scope, not certified as v1.4 evidence.
- PR #55 was still moving while this was written (head `4dd93498…` at 00:27Z); recheck head again before citing.
- The `candidate_scores_B.csv.selected` defect and public-state lag noted in `PR55_DIFF_AUDIT.md` were observed at this snapshot; recheck after any new publish.

## 7. Citation anchors

- PR #54 snapshot: https://github.com/AIwork4me/YuE2-ROCm-Research/tree/3e8e4d519c784c6d4fefa43d9afd99b702fa4f4b
- `B4_SAFE_SCOPE_AND_PROFILE.md`: https://raw.githubusercontent.com/AIwork4me/YuE2-ROCm-Research/3e8e4d519c784c6d4fefa43d9afd99b702fa4f4b/reports/rc74-safe/B4_SAFE_SCOPE_AND_PROFILE.md
- `rc74safe-0001-rows1-fused-projections.patch`: https://raw.githubusercontent.com/AIwork4me/YuE2-ROCm-Research/3e8e4d519c784c6d4fefa43d9afd99b702fa4f4b/patches/rc74safe-0001-rows1-fused-projections.patch
- `PERFORMANCE_CONFIRMATION.md`: https://raw.githubusercontent.com/AIwork4me/YuE2-ROCm-Research/3e8e4d519c784c6d4fefa43d9afd99b702fa4f4b/reports/rc75/PERFORMANCE_CONFIRMATION.md
- Locked SGLang: https://github.com/yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork/tree/5a105f03787dd0e6cea184fcff3353afa9857534
- Q patch 0001: `Q/patches/0001-sglang-gfx1100-compat-fused-int8-quant-server-identity.patch` (sha `7c7de790…f2f`); Q verifier: `Q/scripts/verify_int8_activation_numerics.py`; tolerances: `Q/environment/kernel_tolerance.json`, `vae_tolerance.json`.
- H: `execution-v1.3/rocm101-int8-only/ACCELERATION_AUDIT.md`/`.json`, `HIP_GRAPH_VERIFICATION.json`, `evidence/isa/INT8_ISA_VERIFICATION.json`, `evidence/performance/activation_numerics.json`, `NUMERICAL_QUALIFICATION.md`, `env_v13.sh`.
- Delta header check: `[A]/delta_safetensors_header.json` (from `https://hf-mirror.com/yiakwy-xpu-team/YuE2-3B-INT8-H128/resolve/039ec60a…/ar_int8.safetensors`, HTTP Range 0–37295 + 8-byte length; 330 entries; matches `quant_config.json`'s 165 module set exactly).
