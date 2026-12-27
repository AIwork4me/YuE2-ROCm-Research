# V16_F07_ABLATION_REPORT — F07: expanded R/B HIP fused-activation-quantization performance ablation (RX 7900 XTX, v1.6)

**Campaign:** YUE2-INT8-1.6-RX7900XTX-BLOG-FINAL · **Item:** F07 · **Hardware:** AMD Radeon RX 7900 XTX 24 GB (gfx1100), Windows 11 + WSL2, ROCm 10.1.0, PyTorch 2.14.0+rocm10.1.0, HIP 7.16.26385

**Preregistration (frozen before any v1.6 F07 timing):** analysis/f07_v16/PREREGISTRATION_V16_F07.json (sha256 8aeed0f8d1361302f3e3d4909dda21d19c30927a09c2580a479ddde89fee9a06); slot plan analysis/f07_v16/slot_plan.json (sha256 be1477949fdb22b092a36c89cdd34458e0cdabed15454f125fc697decc77a3f9).

**Data:** analysis/f07_v16/V16_F07_PAIRS.csv (76 complete pairs), V16_F07_RAW.jsonl (152 raw rows), V16_F07_CI.json, V16_F07_REPLAY.json; supporting analysis/f07_v16/**, state-v16/f07/**.

## 0. Result in one paragraph

Under identical settings (INT8 H128, ODE32, graph + flash attention + deepselect sampler, NAR, VAE, warmup, same prompt/seed per pair), the only change between arms is the activation-quantization implementation: **R_legacy** = author original Python activation quantization (bf16 Hadamard matmul rotation + torch scalar division), **B** = HIP fused activation quantization (quantize_act_h128, B0 production kernel).

- fixed_1024 n=20: speedup 1.1632x (prompt-clustered 95% CI [1.1305, 1.1807]), time reduction 14.03%, saved 76.47 s, paired median ratio 1.1793
- fixed_2048 n=20: speedup 1.1817x (prompt-clustered 95% CI [1.1608, 1.2225]), time reduction 15.38%, saved 173.86 s, paired median ratio 1.1643
- fixed_4096 n=12: speedup 1.2006x (prompt-clustered 95% CI [1.1259, 1.3238]), time reduction 16.71%, saved 213.59 s, paired median ratio 1.1538
- natural n=24: speedup 1.0784x (prompt-clustered 95% CI [0.9403, 1.1999]), time reduction 7.27%, saved 358.14 s, paired median ratio 1.1268

**Overall stratified (76 pairs): speedup 1.1164x, prompt-clustered 95% CI [1.0190, 1.1967], time reduction 10.43%, saved 822.06 s; paired median ratio 1.1681.**

CI reading (pre-registered rule): the primary interval is the prompt-clustered bootstrap (20000 resamples, seed 160726) of the ratio of sums; pair-level bootstrap is reported as sensitivity only. If a group's primary 95% CI includes 1.0, no clear speedup is demonstrated for that group.

## 1. Arms and controlled settings

| arm | activation quantization (the only changed implementation) | server env | per-row quant_dispatch proof | role |
|---|---|---|---|---|
| **R_legacy** | author original Python reference: bf16 matmul Hadamard rotation + torch scalar amax/127 division (pre-F04 semantics) | SGLANG_YUE2_INT8_FUSED_QUANT=0, SGLANG_YUE2_INT8_QUANT_REF=legacy | mode=reference, fused=false, quant_ref=legacy, symbol=null | **PRIMARY baseline** |
| **B** | HIP fused activation quantization kernel quantize_act_h128 (B0 kernel, unchanged from v1.5) | SGLANG_YUE2_INT8_FUSED_QUANT=1 | mode=fused, fused=true, quant_ref=exact, symbol=quantize_act_h128, extver=12c4e7fc6b19df56 | primary comparison arm |

R_exact (v1.5 corrected Python reference) is **not** part of the v1.6 F07 timing design and is never mixed into the performance baseline; the corrected numeric reference is owned by F01/F02. R_exact was not timed here.

**Held constant between arms:** the v1.4 frozen B flags (INT8 H128 scope=all, keep-BF16 *.v,17.down,9.down,16.down, LM head bf16, JIT GEMV=1, fast sampler, step graph, eager decode auto, fast NAR, session=1, NAR query chunk auto, velocity graph, capacity-24GB flags, MIOPEN FIND_MODE=FAST, benchmark 0); flash attention; cuda_graph execution; deepselect_step_graph sampler; ODE32; cfg_scale=1.0; cot=full; abc=null; vae_core_frames=1024; vae_halo_frames=16; same model/delta/VAE sha256; same prompt and seed per pair; same server launcher.

Source pins (driver fails closed on mismatch): int8_h128.py sha256 27b2da842329cc33b8e18e499c9b922e3913e54b04d5730db68938015fb764e5; block_int8_gemv.cu sha256 07270eb53e9748ca61272629e8f9ffc977b8bd1d35502ac017bdfd872427638a; extension version 12c4e7fc6b19df56.

## 2. Preregistered design (frozen before any v1.6 F07 timing)

| group | pairs | distinct prompts | languages | seeds | semantic budget | abc budget | blocks |
|---|---:|---:|---|---:|---:|---:|---|
| fixed_1024 | 20 | 10 | 2 | 20 | 1024 | 128 | 4 |
| fixed_2048 | 20 | 10 | 2 | 20 | 2048 | 128 | 4 |
| fixed_4096 | 12 | 10 | 2 | 12 | 4096 | 128 | 3 |
| natural | 24 | 12 | 2 | 24 | 9000 | 4096 | 8 |

- **Sampling (seeded, deterministic; prior v1.4 evidence used as design input only):** fixed-budget panel = 10 prompts (5 zh / 5 en) stratified across lyric-char context terciles (zh 2 short/2 medium/1 long; en 1 short/2 medium/2 long); fixed_1024 and fixed_2048 use both official v1.4 seeds (c0/c1) for all 10 prompts; fixed_4096 uses c0 for all 10 plus c1 for one zh (p184) and one en (p117) prompt (12 pairs, 10 distinct prompts, 12 distinct seeds). Natural panel = 12 prompts: 2 zh + 2 en in each prior-v1.4-audio-duration class (short <150 s, medium 150-240 s, long >=240 s), both official seeds -> 24 pairs.
- **Block design:** pairs grouped into blocks (1024 4x5, 2048 4x5, 4096 3x4, natural 8x3); within a block all pairs use the same arm order (AB = R_legacy then B, or BA = B then R_legacy); block arm order is a seeded balanced random assignment; block membership/order is seeded random. Each (block, arm) is one fresh server session (fresh process, one warmup, then the block's members in block order); no cross-block server reuse. 38 sessions in total.
- **Warmup exclusion:** exactly one warmup request per session before formal members: fixed upstream_song prompt, seed 999001, ode_steps 32, abc_max_tokens 128, semantic_max_tokens 1024, vae 1024/16 (v1.4/v1.5 parity; NOT group-shaped). Warmup excluded from all analyses. Warmup dispatch must match; failed warmup fails the session.
- **Failure handling:** row valid only if HTTP 200 + response gates + identity gates + artifacts exist. Request attempts max 3 (1 + 2 retries); a permanently failed member makes its pair incomplete and it is excluded without replacement. Session-level failures may be retried by re-invoking the same chunk (resume; valid ledger rows skipped) at most twice. No valid rows deleted.
- **No optional stopping:** n fixed by prereg; all valid pairs analysed; no interim additions/replacements; no post-hoc endpoint switching.
- **Separate comparability:** fixed-budget groups (1024/2048/4096); equal-actual-token subset; equal-actual-sequence subset; natural-length songs; fixed-trajectory replay. The four are reported separately and never pooled into one primary estimate. v1.5 F10 pairs are NOT pooled into v1.6 primary tables (all v1.6 tables are new data).

## 3. Identity, per-row dispatch proof and server cache state

- Primary rows with SUCCESS: **152**; complete primary pairs: **76**; every row's dispatch proof ok: **True** (152/152 rows).
- Dispatch variants observed (count):
  - B|mode=fused|fused=True|quant_ref=exact|symbol=quantize_act_h128|requested=1|extver=12c4e7fc6b19df56 x 76
  - R_legacy|mode=reference|fused=False|quant_ref=legacy|symbol=None|requested=0|extver=12c4e7fc6b19df56 x 76
- Server identity checks per session: device AMD Radeon RX 7900 XTX/gfx1100, total memory 25728102400, torch 2.14.0+rocm10.1.0, HIP 7.16.*, base/delta/VAE sha256, patched_modules=165, model_path_is_symlink, all frozen env flags, per-arm quant_dispatch. Identity ledger: state-v16/f07/ledger/identities.jsonl (validation=PASS required for every session).
- **Server cache state** (recorded per row from the server YuE2_MEM24GB memory log, not forced): ar_session_acquired capacity/prefix_tokens, after_abc/after_semantic path, nar_velocity_pool captures/hits/evictions/shapes. Rows with ar cache-hit inferred (same capacity as previous request in the same server session; pool idle limit 1): 40/152; capacity distribution: {"2304": 4, "1792": 24, "2048": 8, "1536": 4, "2816": 24, "2560": 4, "3072": 8, "3328": 4, "4864": 16, "4608": 2, "5376": 2, "5120": 4, "13824": 28, "13568": 20}; semantic step path: {"step_graph": 152}; rows with zero memory-log events: 0.
- Server cache state is recorded, not equalised: graph-session capacity buckets depend on prompt prefix tokens plus generation budget and therefore vary by prompt (and, for natural, by generated ABC token count). The per-row records are in V16_F07_RAW.jsonl (cache_state, ar_cache_hit_inferred) and the per-session sequences in V16_F07_CI.json.cache_state.

## 4. Primary paired timing results (client_wall_s, ratio of sums)

| group | n pairs | sum T_R (s) | sum T_B (s) | speedup (ratio of sums) | prompt-clustered 95% CI | pair-bootstrap CI (sensitivity) | time reduction | saved (s) | paired median ratio |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| fixed_1024 | 20 | 544.96 | 468.49 | **1.1632** | [1.1305, 1.1807] | [1.1294, 1.1812] | 14.03% | 76.47 | 1.1793 |
| fixed_2048 | 20 | 1130.53 | 956.66 | **1.1817** | [1.1608, 1.2225] | [1.1610, 1.2238] | 15.38% | 173.86 | 1.1643 |
| fixed_4096 | 12 | 1278.59 | 1064.99 | **1.2006** | [1.1259, 1.3238] | [1.1161, 1.3234] | 16.71% | 213.59 | 1.1538 |
| natural | 24 | 4928.46 | 4570.32 | **1.0784** | [0.9403, 1.1999] | [0.9431, 1.1990] | 7.27% | 358.14 | 1.1268 |
| overall | 76 | 7882.53 | 7060.47 | **1.1164** | [1.0190, 1.1967] | [1.0227, 1.1959] | 10.43% | 822.06 | 1.1681 |

| group | time reduction CI (prompt-clustered) | saved s CI (prompt-clustered) | paired median ratio CI | pairs ratio>1 | per-pair ratio range |
|---|---|---|---|---:|---|
| fixed_1024 | [0.1155, 0.1530] | [60.5133, 85.0213] | [1.1768, 1.1808] | 19/20 | 0.8357 - 1.1882 |
| fixed_2048 | [0.1385, 0.1820] | [158.2630, 202.4117] | [1.1611, 1.1682] | 20/20 | 1.1470 - 1.8826 |
| fixed_4096 | [0.1118, 0.2446] | [132.4983, 314.6484] | [1.1034, 1.2680] | 11/12 | 0.9976 - 1.9807 |
| natural | [-0.0635, 0.1666] | [-309.8768, 825.4611] | [1.0427, 1.2504] | 19/24 | 0.4565 - 1.5170 |
| overall | [0.0187, 0.1644] | [144.9205, 1303.7601] | [1.1628, 1.1747] | 69/76 | 0.4565 - 1.9807 |

CI interpretation (pre-registered rule, verbatim):
- **fixed_1024:** 1.1632x, CI [1.1305, 1.1807] -> excludes 1.0 -> clear speedup.
- **fixed_2048:** 1.1817x, CI [1.1608, 1.2225] -> excludes 1.0 -> clear speedup.
- **fixed_4096:** 1.2006x, CI [1.1259, 1.3238] -> excludes 1.0 -> clear speedup.
- **natural:** 1.0784x, CI [0.9403, 1.1999] -> includes 1.0 -> no clear speedup demonstrated.
- **overall (stratified):** 1.1164x, CI [1.0190, 1.1967] -> excludes 1.0.

Bootstrap definition: 20000 resamples, seed 160726 (numpy SeedSequence): per-group prompt-clustered bootstrap (cluster = prompt_index, carrying all its pair/seed observations) is the primary interval; pair-level bootstrap within group is reported as sensitivity only; overall is stratified by group using the same per-group resampling.

## 5. Stage decomposition (ratio of sums R_legacy/B; point estimates)

| endpoint | fixed_1024 | fixed_2048 | fixed_4096 | natural | overall |
|---|---:|---:|---:|---:|---:|
| client_wall_s | 1.1632 | 1.1817 | 1.2006 | 1.0784 | 1.1164 |
| server_inference_s | 1.1633 | 1.1818 | 1.2008 | 1.0784 | 1.1165 |
| abc_seconds | 1.2684 | 1.2662 | 1.2765 | 1.1629 | 1.1748 |
| semantic_seconds | 1.2315 | 1.2656 | 1.2794 | 1.1296 | 1.1826 |
| ar_seconds | 1.2356 | 1.2657 | 1.2793 | 1.1374 | 1.1813 |
| nar_seconds | 0.9927 | 1.0231 | 1.0511 | 0.9465 | 0.9779 |
| vae_decode_seconds | 1.0716 | 1.0489 | 1.0689 | 0.9439 | 0.9827 |
| vae_seconds | 1.0578 | 1.0331 | 1.0724 | 0.9445 | 0.9826 |
| audio_seconds | 0.9798 | 1.0154 | 1.0343 | 0.9722 | 0.9923 |

Stage seconds are the server's own counters. prefill_seconds is reported 0.0 by the serving interface for both arms (not separately instrumented; included in phase seconds). Stage ratios for 2048/4096/natural are length-confounded where R and B token counts/audio lengths differ; the fixed-trajectory replay (Section 7) is the length-controlled isolation.

## 6. Token divergence, equal-token / equal-sequence subsets, natural lengths and RTF

| group | pairs | tokens_equal | abc_equal | sem_equal | equal token counts | R total tokens | B total tokens | mean R audio s | mean B audio s | mean delta tokens (B-R) | mean delta audio s (B-R) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_1024 | 20 | 0 | 6 | 0 | 19 | 22626 | 23040 | 40.13 | 40.96 | 20.7 | 0.828 |
| fixed_2048 | 20 | 0 | 8 | 0 | 19 | 43150 | 42535 | 81.18 | 79.95 | -30.8 | -1.230 |
| fixed_4096 | 12 | 0 | 5 | 0 | 2 | 45764 | 44298 | 147.43 | 142.54 | -122.2 | -4.887 |
| natural | 24 | 0 | 0 | 0 | 0 | 166398 | 172754 | 198.07 | 203.74 | 264.8 | 5.672 |

**Equal actual tokens subset** (pre-specified screen: R and B have equal abc and semantic content token counts): n = **40**; ratio-of-sums 1.1657; paired median 1.1702. **Equal actual sequence subset** (identical abc+semantic token ids): n = **0**.

Natural-length song RTF (client_wall_s / audio_seconds) and lengths:

| group | R mean RTF | B mean RTF | R median RTF | B median RTF | R mean audio s | B mean audio s |
|---|---:|---:|---:|---:|---:|---:|
| fixed_1024 | 0.6805 | 0.5719 | 0.6753 | 0.5713 | 40.13 | 40.96 |
| fixed_2048 | 0.6963 | 0.5980 | 0.6954 | 0.5964 | 81.18 | 79.95 |
| fixed_4096 | 0.7222 | 0.6217 | 0.7192 | 0.6198 | 147.43 | 142.54 |
| natural | 1.0167 | 0.9022 | 1.0155 | 0.8868 | 198.07 | 203.74 |

Note: fixed-budget groups cap semantic tokens, so token counts are equal at the cap (e.g. 1024) while sampled token sequences may still differ; 2048/4096 and natural can diverge in token counts and audio duration because the quantization arithmetic differs. All divergences are disclosed per pair in V16_F07_PAIRS.csv (tokens_equal, abc_tokens_equal, semantic_tokens_equal, tokens, audio).

## 7. Fixed-trajectory replay (length-controlled; separate from the primary CI)

- **Trajectories:** 8 independent real v1.4 WSB candidate c0 token sequences (T01:p020(lang=zh,short), T02:p032(lang=zh,medium), T03:p054(lang=zh,short), T04:p058(lang=zh,long), T05:p079(lang=en,short), T06:p115(lang=en,short), T07:p163(lang=en,medium), T08:p176(lang=en,long)); total sequence tokens 49024.
- **Sequence identity:** sequence sha256 equal between arms and to plan: True; prefix sha256 equal between arms: True; step counts equal and equal to plan: True.
- **Timed pass:** per-step CUDA-synchronized perf_counter around GraphAR.step; the first 16 decode steps of each (trajectory, arm) were warmup and excluded; prefill excluded; the remaining 48888 timed steps are analysed. No instrumentation is inside the timed pass.

| trajectory | prompt | lang | seq tokens | timed steps | R P50 ms | R P95 ms | B P50 ms | B P95 ms | R total s | B total s | ratio of sums | paired median step ratio |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T01 | 20 | zh | 5252 | 5235 | 19.55 | 22.53 | 16.00 | 19.01 | 102.2 | 83.6 | 1.2230 | 1.2218 |
| T02 | 32 | zh | 6378 | 6361 | 20.55 | 24.17 | 16.87 | 20.51 | 130.5 | 107.2 | 1.2170 | 1.2176 |
| T03 | 54 | zh | 3887 | 3870 | 18.97 | 21.20 | 15.39 | 17.58 | 73.4 | 59.4 | 1.2342 | 1.2336 |
| T04 | 58 | zh | 9244 | 9227 | 22.28 | 27.62 | 18.68 | 24.08 | 205.6 | 172.5 | 1.1920 | 1.1920 |
| T05 | 79 | en | 4779 | 4762 | 19.33 | 22.01 | 15.65 | 18.38 | 91.9 | 74.4 | 1.2352 | 1.2357 |
| T06 | 115 | en | 2921 | 2904 | 18.10 | 19.76 | 14.49 | 16.18 | 52.5 | 42.0 | 1.2491 | 1.2486 |
| T07 | 163 | en | 7297 | 7280 | 21.35 | 25.51 | 17.63 | 21.81 | 155.3 | 128.4 | 1.2098 | 1.2108 |
| T08 | 176 | en | 9266 | 9249 | 22.44 | 27.75 | 18.78 | 23.94 | 207.4 | 173.4 | 1.1963 | 1.1946 |

**Pooled fixed-trajectory result:** ratio of sums (sum step time R / sum step time B) = **1.2115**; time reduction 17.46%; saved 177.9 s over 48888 timed steps across 8 trajectories; R P50/P95 = 20.37/26.68 ms, B P50/P95 = 16.74/23.04 ms; paired median step ratio 1.2172. Trajectory-cluster bootstrap sensitivity (descriptive, 20000 resamples): 95% CI [1.2014886327981593, 1.2268047615979005].

### Instrumented sub-stage pass (separate pass; never used for timed latencies)

CUDA-event pairs around (a) the activation-quantization call region and (b) each int8 linear GEMV call, on timed window steps [16,48) of every trajectory (separate second pass). Device elapsed = cuda.Event.elapsed_time; after each step synchronized and accumulated.

| arm | n steps | quant step mean ms | quant call mean ms | quant call P95 ms | int8 GEMV step mean ms | GEMV call mean ms | GEMV call P95 ms | quant calls/step | GEMV calls/step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R_legacy | 256 | 11.804 | 0.1083 | 0.1722 | 5.959 | 0.0361 | 0.0549 | 109.0 | 165.0 |
| B | 256 | 1.773 | 0.0163 | 0.0305 | 5.802 | 0.0352 | 0.0536 | 109.0 | 165.0 |

Sub-stage ratios R_legacy/B: quantization latency (step mean) **6.6567**; int8 GEMV latency (step mean) **1.0271**; per-call quant latency 6.6558; per-call GEMV latency 1.0273.

Interpretation: the int8 GEMV kernel path is the same in both arms (same weights, same gemv_int8_block_kernel); its ratio is expected near 1.0. The quantization sub-stage is the only implementation difference: R_legacy's Python op chain vs B's fused quantize_act_h128 kernel. Kernel latency reporting: quant_call_ms_* is the CUDA-event latency of one quantization call (R_legacy: whole Python quantization op chain; B: fused quantize_act_h128 kernel call); gemv_call_ms_* is one gemv_int8_block_kernel call; calls per step: about 109 quant and 165 GEMV calls per decode step.

Approximate residual (timed P50 ms minus instrumented-pass quant+gemv step means; different passes, descriptive only): R_legacy 2.60 ms, B 9.17 ms.

Greedy top1 agreement between arms over the forced sequences (diagnostic only; numerics owned by F01/F02): 47892/49024 = 0.9769. First-divergence positions (per trajectory): T01:112, T02:1194, T03:897, T04:343, T05:609, T06:107, T07:2531, T08:479.


## 8. Memory, temperature/frequency

Server-reported peak_memory_mb (torch peak allocated) by group (mean, max):

| group | R mean MB | R max MB | B mean MB | B max MB |
|---|---:|---:|---:|---:|
| fixed_1024 | 18333 | 18744 | 18365 | 18552 |
| fixed_2048 | 19244 | 20074 | 19101 | 19978 |
| fixed_4096 | 22662 | 23494 | 22507 | 23360 |
| natural | 23967 | 25892 | 23767 | 26436 |
| overall | 21035 | 25892 | 20919 | 26436 |

Windows GPU counters (1 s external PowerShell sampler; max over samples in [started_utc, finished_utc]): coverage 142/152 rows; adapter luid_0x00000000_0x00013AF9_phys_0. Dedicated and shared are reported separately; **WDDM shared memory is system memory and is never counted as dedicated VRAM**. Dedicated peak means: R_legacy 21.02 GB, B 20.93 GB; shared peak max: 4.78 GB.

- Temperature/frequency: **NOT AVAILABLE** (WSL2 exposes no GPU hwmon/rocm-smi; Windows GPU perf counters expose no temperature/clock counters) -> null, never fabricated. See analysis/f07_v16/TEMP_FREQ_AVAILABILITY.json.
- WSL2 sysfs VRAM is unavailable -> null, not zero. Windows counters are coarse (1 s).

## 9. Instrumentation separation and wall accounting

- client_wall_s = time.perf_counter() around the HTTP call in the driver (includes HTTP transport; excludes server start, warmup, load). Server-reported server_inference_s and stage seconds come from the serving response; the only extra concurrent instrumentation is the read-only 1 s Windows GPU-memory sampler (not used for timing). Identity/hash checks happen before/after sessions. No profiler or CUDA event was used inside the timed path; the replay instrumented sub-stage pass is separate and never contributes to timed step latencies.
- Successful-request timing sum = 14943.0 s; session wall sum = 17248.7 s (excludes queue wait); warmups n=38, sum 1064.8 s (excluded); attempts=152, failed attempts=0; session errors=0; driver invocations=11.

## 10. Caveats and limitations

1. single GPU, single host; interleaved paired block design; association not causal beyond identical-settings comparison
2. fixed-budget pairs can diverge in generated tokens and (for 2048/4096/natural) lengths; disclosed per pair; equal-token/equal-sequence subsets are descriptive; fixed-trajectory replay is the length-controlled experiment
3. prefill_seconds reported 0.0 by interface; included in phase seconds
4. no GPU temperature/clock counters in WSL2 -> null
5. Windows GPU memory counters are 1s-sampled (coarse); server peak is torch peak only
6. graph-cache capacity buckets vary by prompt prefix; per-row cache state recorded but not forced/equalised
7. R_exact timing not measured in v1.6 F07; only R_legacy vs B are in the performance design
8. warmup is 1024-shape for all sessions (v1.4 parity), not group-shaped
9. v1.5 F10 23-pair data not pooled into v1.6 primary tables; v1.6 tables are new data only
10. Per-pair token/length divergence is disclosed; fixed-budget ratios are not token-matched except the equal-token subset (descriptive); the fixed-trajectory replay is the length-controlled isolation.
11. The warmup is 1024-shape for all sessions (v1.4 parity), not group-shaped; graph-cache capacity buckets depend on prompt prefix+budget and are recorded but not forced.
12. R_exact timing was not measured in v1.6 F07; only R_legacy vs B are in the performance design.

## 11. Deviations, incidents and data exclusions (all recorded; no design change)

- **Design / scope deviations: none.** All 76 preregistered pairs / 152 rows are valid and analysed; 0 pairs excluded, 0 rows excluded, 0 failed attempts, 0 session errors. No pairs added, replaced or dropped; no optional stopping. Preregistration and slot plan sha256 are unchanged from the frozen files.
- **INC-F07-01 (first launch, 2026-12-27T15:39:44Z):** all 15 first-submission F07 jobs (11 chunk + 4 replay) exited 1/2 in 0.1-0.27 s and produced zero rows: the three shared shell scripts (v16_f07_run_perf.sh, v16_f07_run_replay.sh, v16_f07_serve_yue2_perf.sh) contained literal backslash-escaped dollar-brace placeholders (generation escaping bug) and were invoked by the queue via /bin/bash <script> with no argv. Fixed (placeholders normalized), bash -n passed; all 15 jobs resubmitted as <id>_r2 at priority 300. Record: analysis/f07_v16/LAUNCH_ERROR_20261227T1539Z.json. No timing data existed before the fix.
- **INC-F07-02 (bootstrap bug, found after fixed_4096):** the prompt-clustered bootstrap implementation assumed equal-size clusters and raised ValueError for fixed_4096 (2 prompts x2 pairs + 8 prompts x1 pair = 10 clusters / 12 pairs). Fixed to resample clusters with replacement and compute per-replicate medians from variable-size draws; cluster sums for ratio-of-sums unchanged; same seed 160726; analysis re-ran. The frozen estimand/resampling definition did not change.
- **INC-F07-03 (memory sampler gap):** the first Windows GPU memory sampler (started 04:13Z, 8h cap) stopped 12:13Z before F07 GPU runs (15:40Z). A new sampler started 15:47:54Z; 10 rows (fixed_1024 block0) have no Windows counter samples; coverage 142/152, missing values null (not zero-filled). Server peak_memory_mb is complete for all 152 rows.
- **INC-F07-04 (replay instrumented pass R_a_r2):** with GraphAR capture=True the CUDA-graph replay never invokes Python quant/GEMV wrappers -> q_calls=0/g_calls=0 for T01-T04. The timed pass was valid. The zero instrumented files were deleted and R_a_r3 reran T01-T04 with the instrumented pass using capture=False (eager decode); R_a_r3 timed pass reproduced the same step latencies (T01 19.55 ms vs 19.59 ms, T02 20.55 vs 20.52, T04 22.28 vs 22.25). Only final R_a_r3 instrumented values are reported; R_b/B_a/B_b already used capture=False.
- **INC-F07-05 (host while waiting):** C: filled to ~1.4 GB -> WSL I/O errors about 06:00Z; WSL restart + host VHDX maintenance; queue daemon restarted; later VHDX regrowth handled by lead (runtime-vllm101 removed, fstrim). F07 had 0 rows then; wall time only.
- Full machine-readable record: analysis/f07_v16/V16_F07_DEVIATIONS_AND_INCIDENTS.json (31 F07 queue jobs were executed: 15 first-attempt failures + 15 *_r2 successes + 1 *_r3 instrumented rerun).

## 12. Files and reproduction

- V16_F07_ABLATION_REPORT.md — this report
- analysis/f07_v16/PREREGISTRATION_V16_F07.json — frozen preregistration
- analysis/f07_v16/slot_plan.json — full pair/block/session/chunk plan; trajectories.json, prompt_catalog.json
- analysis/f07_v16/V16_F07_PAIRS.csv — one row per pair (timings, ratio, saved, stages, tokens, audio, memory, dispatch/cache)
- analysis/f07_v16/V16_F07_RAW.jsonl — one row per generation (request settings, timings, tokens, memory, dispatch, cache_state, identity)
- analysis/f07_v16/V16_F07_CI.json — bootstrap stats per group and overall, by-endpoint ratios, token equality, dispatch proof, cache state, wall accounting, memory
- analysis/f07_v16/V16_F07_REPLAY.json, V16_F07_REPLAY.csv — fixed-trajectory replay verification, timed and instrumented results
- analysis/f07_v16/V16_F07_VERDICT.json — gate evidence / machine-readable verdict; V16_F07_DEVIATIONS_AND_INCIDENTS.json — incidents and job accounting; LAUNCH_ERROR_20261227T1539Z.json
- analysis/f07_v16/replay/<arm>/<trajectory>/{timed,instrumented}.json — per-trajectory replay raw results with per-step times and event timings
- analysis/f07_v16/TEMP_FREQ_AVAILABILITY.json, windows_gpu_mem.jsonl (pre-F07 sampler), windows_gpu_mem_f07.jsonl (F07 sample window)
- scripts: scripts/v16_f07_ablation_driver.py, v16_f07_analysis.py, v16_f07_serve_yue2_perf.sh, v16_f07_run_perf.sh, v16_f07_replay_runner.py, v16_f07_replay_analysis.py, v16_f07_report.py, job scripts scripts/v16_f07_job_*.sh
- local ledgers (not published): state-v16/f07/ledger/*.jsonl, state-v16/f07/{server,members,warmups,replay}, state-v16/queue/logs/f07_*.log

Reproduce: submit each chunk job through state-v16/bin/v16q (priority 300), then run the pure-CPU analysis: python3 scripts/v16_f07_analysis.py, python3 scripts/v16_f07_replay_analysis.py, python3 scripts/v16_f07_report.py. Bootstrap is deterministic (seed 160726).

## 13. Status against F07 acceptance

- **F07 verdict: PASS** (gate R_B_PERFORMANCE_ABLATION) — machine-readable: analysis/f07_v16/V16_F07_VERDICT.json. Basis: the pre-registered primary design was executed with valid per-row dispatch proof and cache-state records; required counts met (fixed_1024 20, fixed_2048 20, fixed_4096 12 at >=8 distinct prompts each; natural 24 pairs at 12 prompts; 8 verified trajectories); all deliverables exist and statistics recomputed.
- Complete pairs: 76 / 76 (fixed_1024 20, fixed_2048 20, fixed_4096 12, natural 24); rows 152; dispatch proof 152/152. Fixed-trajectory trajectories verified: 8/8.
- **Inconclusive result (pre-registered rule):** natural-length group CI includes 1.0 -> no clear speedup demonstrated at natural length; fixed 1024/2048/4096 CIs exclude 1.0 (clear speedup); overall stratified CI excludes 1.0.
- F07 PASS definition: design executed with valid dispatch proof and deliverables; the sign/magnitude of speedup is a result, not a pass criterion.

